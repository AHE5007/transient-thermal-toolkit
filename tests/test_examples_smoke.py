"""Smoke tests: every demonstration/benchmark script must run cleanly.

The study-style examples (cold plate, GCI, adaptive estimator,
scalability, mortar) are exercised through ``tests/verification`` and
``tests/benchmarks``.  The guided demos and the plate/Heisler
benchmarks are plain scripts with no importable entry point, so they
are run as subprocesses and only required to exit cleanly - a broken
example is the most common way a code release embarrasses itself in
review, and these tests make that a CI failure instead.
"""

from __future__ import annotations

import os
import pathlib
import subprocess
import sys

import pytest

pytest.importorskip("matplotlib")

ROOT = pathlib.Path(__file__).resolve().parents[1]

SCRIPTS = [
    "rod_1D.py",
    "plate_2D.py",
    "solid_3D.py",
    "visualization_1D.py",
    "diagnostics.py",
    "validation_plate_2d.py",
    "heisler_sphere_cooling.py",
]


@pytest.mark.parametrize("script", SCRIPTS)
def test_example_script_runs(script):
    env = dict(os.environ)
    env["MPLBACKEND"] = "Agg"
    # Scripts print/write non-ASCII (e.g. "∞" in the Heisler study);
    # on Windows the child otherwise defaults to cp1252 stdio and
    # crashes with UnicodeEncodeError.
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    src = str(ROOT / "src")
    env["PYTHONPATH"] = src + os.pathsep + env.get("PYTHONPATH", "")

    proc = subprocess.run(
        [sys.executable, str(ROOT / "examples" / script)],
        cwd=ROOT,
        env=env,
        capture_output=True,
        # Scripts print non-ASCII (e.g. the infinity symbol in the
        # Heisler chart labels); decode as UTF-8 explicitly instead of
        # inheriting the platform locale (cp1252 on Windows).
        encoding="utf-8",
        errors="replace",
        timeout=300,
    )

    assert proc.returncode == 0, (
        f"{script} exited {proc.returncode}\n{proc.stderr[-2000:]}"
    )
