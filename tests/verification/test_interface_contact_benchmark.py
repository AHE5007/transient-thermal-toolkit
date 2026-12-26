"""Interface benchmark: discontinuous k + contact resistance (section 6.14).

The steady exact solution is the resistance network of the composite
slab, so the discrete solution must match it at cell-centre precision
on both a uniform mesh and a mesh graded towards the interface.  The
contact resistance is applied at the interface face only.
"""

import numpy as np

from examples.interface_contact_benchmark import (
    R_CONTACT,
    exact_profile,
    graded_faces,
    max_error,
    solve_case,
)


def test_discontinuous_conductivity_is_exact_on_a_graded_mesh():
    assert max_error("graded", 0.0) < 1e-8


def test_contact_resistance_jump_is_exact_on_uniform_and_graded_meshes():
    assert max_error("uniform", R_CONTACT) < 1e-8
    assert max_error("graded", R_CONTACT) < 1e-8


def test_graded_solution_matches_the_exact_jump_across_the_interface():
    centres, numerical, _ = solve_case("graded", R_CONTACT)
    faces = graded_faces("graded")
    interface = int(np.argmin(np.abs(faces - 0.04))) - 1  # last left cell
    exact_left = exact_profile(centres, R_CONTACT)[interface]
    exact_right = exact_profile(centres, R_CONTACT)[interface + 1]
    np.testing.assert_allclose(
        numerical[interface : interface + 2],
        [exact_left, exact_right],
        rtol=0.0,
        atol=1e-8,
    )
    # The two cells straddling the interface already differ by more
    # than the conductive drop alone: the contact jump is in there.
    assert numerical[interface] - numerical[interface + 1] > 20.0
