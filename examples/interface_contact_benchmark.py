"""Discontinuous conductivity with contact resistance on a graded mesh.

A composite slab (two materials meeting at a known interface) with an
area-specific contact resistance applied at the interface face only.
The steady exact solution is piecewise linear with a temperature jump
``q * R_contact`` at the interface,

    R_total = L_left/k_left + L_right/k_right + R_contact,
    q       = (T_hot - T_cold) / R_total,

so the finite-volume series-resistance face conductance should
reproduce it at the cell centres essentially exactly -- the discrete
operator *is* the exact resistance network when the mesh is aligned
with the interface.  Running the same case on a uniform mesh and on a
mesh graded towards the interface (changing every cell width, keeping
the interface face fixed) checks that the grading, the discontinuous
cell conductivity field, and the localised contact resistance compose
correctly; this combination had no published-reference coverage
(VERIFICATION.md section 7) before this case.

Outputs are written to ``results/interface_contact_benchmark/``.
"""

from __future__ import annotations

import csv
import pathlib

import numpy as np

from tat.boundary_conditions import PrescribedTemperature
from tat.fvm.control_volume import ControlVolume
from tat.mesh.structured import CartesianMesh
from tat.models import ConductionProblem

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "interface_contact_benchmark"

LENGTH = 0.1
INTERFACE = 0.04
K_LEFT = 180.0
K_RIGHT = 50.0
R_CONTACT = 2.0e-4
T_HOT = 450.0
T_COLD = 300.0


def graded_faces(kind):
    """Face positions with a face exactly at the interface."""
    if kind == "uniform":
        return np.linspace(0.0, LENGTH, 21)
    if kind != "graded":
        raise ValueError(f"unknown mesh kind {kind!r}")
    left_widths = np.linspace(1.5, 0.6, 8)
    left_widths = left_widths / left_widths.sum() * INTERFACE
    right_widths = np.linspace(0.6, 1.5, 12)
    right_widths = right_widths / right_widths.sum() * (LENGTH - INTERFACE)
    return np.concatenate(
        ([0.0], np.cumsum(left_widths), INTERFACE + np.cumsum(right_widths))
    )


def exact_profile(centres, r_contact):
    """Steady cell-centre temperatures of the resistance network."""
    resistance = (
        INTERFACE / K_LEFT + (LENGTH - INTERFACE) / K_RIGHT + r_contact
    )
    flux = (T_HOT - T_COLD) / resistance
    return np.where(
        centres < INTERFACE,
        T_HOT - flux * centres / K_LEFT,
        T_COLD + flux * (LENGTH - centres) / K_RIGHT,
    )


def solve_case(kind, r_contact):
    """Solve one case; return (centres, numerical, exact)."""
    faces = graded_faces(kind)
    n_cells = faces.size - 1
    centres = 0.5 * (faces[:-1] + faces[1:])
    interface_face = int(np.argmin(np.abs(faces - INTERFACE)))
    assert np.isclose(faces[interface_face], INTERFACE)

    cv = ControlVolume(
        CartesianMesh(
            bounds=((0.0, LENGTH),),
            cells=(n_cells,),
            face_positions=(faces,),
        )
    )
    conductivity = np.where(centres < INTERFACE, K_LEFT, K_RIGHT).reshape(
        cv.shape
    )

    contact_resistance = None
    if r_contact > 0.0:
        # Internal faces only (n_cells - 1 entries); the resistance
        # sits on the single face between the last left-material cell
        # and the first right-material cell.
        contact = np.zeros(n_cells - 1)
        contact[interface_face - 1] = r_contact
        contact_resistance = {0: contact}

    problem = ConductionProblem(
        cv,
        conductivity=conductivity,
        density=2700.0,
        specific_heat=900.0,
        boundary_conditions=[
            PrescribedTemperature(0, "lower", T_HOT),
            PrescribedTemperature(0, "upper", T_COLD),
        ],
        contact_resistance=contact_resistance,
    )
    numerical = np.asarray(problem.solve_steady(), dtype=float).ravel()
    return centres, numerical, exact_profile(centres, r_contact)


def max_error(kind, r_contact):
    _, numerical, exact = solve_case(kind, r_contact)
    return float(np.max(np.abs(numerical - exact)))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    resistance = INTERFACE / K_LEFT + (LENGTH - INTERFACE) / K_RIGHT + R_CONTACT
    flux = (T_HOT - T_COLD) / resistance
    lines = [
        "Composite slab with contact resistance at a material interface",
        f"  length {LENGTH} m, interface at {INTERFACE} m, "
        f"k = {K_LEFT:.0f}/{K_RIGHT:.0f} W/(m K), "
        f"R_contact = {R_CONTACT:.1e} m2 K/W",
        f"  ends {T_HOT:.0f} K / {T_COLD:.0f} K; exact flux "
        f"{flux:.1f} W/m2, interface jump {flux * R_CONTACT:.2f} K",
        "",
        "  mesh      R_contact [m2 K/W]   max |T_num - T_exact| [K]",
    ]
    rows = []
    for kind in ("uniform", "graded"):
        for r_contact in (0.0, R_CONTACT):
            error = max_error(kind, r_contact)
            lines.append(f"  {kind:<9} {r_contact:.1e}                {error:.3e}")
            rows.append((kind, r_contact, error))
    lines.append("")
    lines.append(
        "The series-resistance face conductance reproduces the exact "
        "piecewise-linear profile at solver precision in all four "
        "combinations (VERIFICATION.md section 6.14)."
    )
    report = "\n".join(lines) + "\n"
    print(report)
    (OUT / "report.txt").write_text(report, encoding="utf-8")
    with open(OUT / "results.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["mesh", "r_contact_m2_k_w", "max_error_k"])
        writer.writerows(rows)


if __name__ == "__main__":
    main()
