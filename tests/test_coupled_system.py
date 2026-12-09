"""The guards :class:`SimulationController` checks at construction.

That values actually cross through the controller is gate 5, in
``tests/test_round_trip.py``.
"""

import warnings

from mpi4py import MPI

import dolfinx
import pytest

from simcardemsx.backends import GeneratedActivation
from simcardemsx.controller import SimulationController


def _unit_cube(n: int) -> dolfinx.mesh.Mesh:
    return dolfinx.mesh.create_unit_cube(MPI.COMM_WORLD, n, n, n)


def test_quadrature_degree_mismatch_raises(split_modules, make_ep_solver, make_mechanics):
    modules = split_modules["caisplit"]
    ep_solver = make_ep_solver(modules.ep, _unit_cube(1))
    problem, backend = make_mechanics(
        modules.mechanics,
        _unit_cube(1),
        quadrature_degree=2,
        backend_quadrature_degree=4,
    )
    with pytest.raises(ValueError, match="4.*2|2.*4"):
        SimulationController(problem, ep_solver, backend, modules, 1.0, 0.1)


def test_backend_must_be_the_one_in_the_problem(split_modules, make_ep_solver, make_mechanics):
    modules = split_modules["caisplit"]
    ep_solver = make_ep_solver(modules.ep, _unit_cube(1))
    mesh = _unit_cube(1)
    problem, backend = make_mechanics(modules.mechanics, mesh)
    other = GeneratedActivation(
        modules.mechanics,
        mesh,
        backend.f0,
        quadrature_degree=backend.quadrature_degree,
    )
    with pytest.raises(ValueError, match="model.active"):
        SimulationController(problem, ep_solver, other, modules, 1.0, 0.1)


@pytest.mark.parametrize("dt_mech, dt_ep", [(1.0, 0.3), (0.05, 0.1)])
def test_dt_mech_must_be_a_multiple_of_dt_ep(
    split_modules,
    make_ep_solver,
    make_mechanics,
    dt_mech,
    dt_ep,
):
    modules = split_modules["caisplit"]
    ep_solver = make_ep_solver(modules.ep, _unit_cube(1))
    problem, backend = make_mechanics(modules.mechanics, _unit_cube(1))
    with pytest.raises(ValueError, match="multiple"):
        SimulationController(problem, ep_solver, backend, modules, dt_mech, dt_ep)


def test_dt_mech_a_multiple_of_dt_ep_up_to_round_off_is_accepted(
    split_modules,
    make_ep_solver,
    make_mechanics,
):
    """0.7 / 0.1 is 6.999... and 0.7 % 0.1 is 0.0999... in floating point; 0.7 is
    still seven steps of 0.1, and the check must say so."""
    modules = split_modules["caisplit"]
    ep_solver = make_ep_solver(modules.ep, _unit_cube(1))
    problem, backend = make_mechanics(modules.mechanics, _unit_cube(1))
    controller = SimulationController(problem, ep_solver, backend, modules, 0.7, 0.1)
    assert controller.ep_steps_per_mech == 7


def test_ep_ode_solver_must_be_a_dolfin_ode_solver(split_modules, make_ep_solver, make_mechanics):
    modules = split_modules["caisplit"]
    ep_solver = make_ep_solver(modules.ep, _unit_cube(1))
    ep_solver.ode = object()
    problem, backend = make_mechanics(modules.mechanics, _unit_cube(1))
    with pytest.raises(TypeError, match="DolfinODESolver"):
        SimulationController(problem, ep_solver, backend, modules, 1.0, 0.1)


def test_dynamic_problem_dt_must_equal_dt_mech(
    split_modules,
    make_ep_solver,
    make_dynamic_mechanics,
):
    modules = split_modules["caisplit"]
    ep_solver = make_ep_solver(modules.ep, _unit_cube(1))
    problem, backend = make_dynamic_mechanics(modules.mechanics, dt_ms=2.0)
    with pytest.raises(ValueError, match="2.*1|1.*2"):
        SimulationController(problem, ep_solver, backend, modules, 1.0, 0.1)


def test_dynamic_problem_dt_matching_dt_mech_is_accepted(
    split_modules,
    make_ep_solver,
    make_dynamic_mechanics,
):
    modules = split_modules["caisplit"]
    ep_solver = make_ep_solver(modules.ep, _unit_cube(1))
    problem, backend = make_dynamic_mechanics(modules.mechanics, dt_ms=1.0)
    controller = SimulationController(problem, ep_solver, backend, modules, 1.0, 0.1)
    assert controller.mechanics.problem is problem


@pytest.mark.parametrize("mode", ["monodomain", "re+", "re-"])
def test_fixture_ep_solvers_use_strang_without_deprecated_api(
    split_modules,
    make_ep_solver,
    make_re_ep_solver,
    mode,
):
    """The EP fixtures build ``beat.SplittingSolver`` with ``splitting="strang"``.

    beat's ``theta=`` and its ``MonodomainSplittingSolver`` alias warn with a
    ``stacklevel`` that attributes the warning to the caller, so the filter matches the
    message, not the module; dolfinx's own DeprecationWarnings are left alone.
    """
    modules = split_modules["caisplit"]
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "error",
            category=DeprecationWarning,
            message=r".*(theta|MonodomainSplittingSolver).*",
        )
        if mode == "monodomain":
            solver = make_ep_solver(modules.ep, _unit_cube(1))
        else:
            solver = make_re_ep_solver(modules.ep, _unit_cube(1), mode)
    assert solver.splitting == "strang"


def test_ep_fixture_solves_with_cg_amg(split_modules, make_ep_solver):
    """beat 0.17 defaults its PDE to CG + BoomerAMG; the fixtures must take that default.

    The KSP is read as beat's own tests read it (``pde._solver.solver``). Under beat 0.15
    the default is LU, so this fails there, which is why the floor is raised.
    """
    modules = split_modules["caisplit"]
    solver = make_ep_solver(modules.ep, _unit_cube(1))
    ksp = solver.pde._solver.solver
    assert ksp.getType() == "cg"
    assert ksp.getPC().getType() == "hypre"
