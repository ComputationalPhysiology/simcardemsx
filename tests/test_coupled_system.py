"""The guards :class:`SimulationController` checks at construction.

That values actually cross through the controller is gate 5, in
``tests/test_round_trip.py``.
"""

import warnings

from mpi4py import MPI

import dolfinx
import numpy as np
import pytest
from conftest import _assert_same_values

from simcardemsx.backends import GeneratedActivation
from simcardemsx.conductivity import ReferenceConductivity
from simcardemsx.controller import SimulationController


def _unit_cube(n: int) -> dolfinx.mesh.Mesh:
    return dolfinx.mesh.create_unit_cube(MPI.COMM_WORLD, n, n, n)


def test_quadrature_degree_mismatch_raises(split_modules, make_ep_solver, make_mechanics):
    modules = split_modules["caisplit"]
    ep_solver, conductivity = make_ep_solver(modules.ep, _unit_cube(1))
    problem, backend = make_mechanics(
        modules.mechanics,
        _unit_cube(1),
        quadrature_degree=2,
        backend_quadrature_degree=4,
    )
    with pytest.raises(ValueError, match="4.*2|2.*4"):
        SimulationController(
            problem,
            ep_solver,
            backend,
            modules,
            1.0,
            0.1,
            conductivity=conductivity,
        )


def test_backend_must_be_the_one_in_the_problem(split_modules, make_ep_solver, make_mechanics):
    modules = split_modules["caisplit"]
    ep_solver, conductivity = make_ep_solver(modules.ep, _unit_cube(1))
    mesh = _unit_cube(1)
    problem, backend = make_mechanics(modules.mechanics, mesh)
    other = GeneratedActivation(
        modules.mechanics,
        mesh,
        backend.f0,
        quadrature_degree=backend.quadrature_degree,
    )
    with pytest.raises(ValueError, match="model.active"):
        SimulationController(
            problem,
            ep_solver,
            other,
            modules,
            1.0,
            0.1,
            conductivity=conductivity,
        )


@pytest.mark.parametrize("dt_mech, dt_ep", [(1.0, 0.3), (0.05, 0.1)])
def test_dt_mech_must_be_a_multiple_of_dt_ep(
    split_modules,
    make_ep_solver,
    make_mechanics,
    dt_mech,
    dt_ep,
):
    modules = split_modules["caisplit"]
    ep_solver, conductivity = make_ep_solver(modules.ep, _unit_cube(1))
    problem, backend = make_mechanics(modules.mechanics, _unit_cube(1))
    with pytest.raises(ValueError, match="multiple"):
        SimulationController(
            problem,
            ep_solver,
            backend,
            modules,
            dt_mech,
            dt_ep,
            conductivity=conductivity,
        )


def test_dt_mech_a_multiple_of_dt_ep_up_to_round_off_is_accepted(
    split_modules,
    make_ep_solver,
    make_mechanics,
):
    """0.7 / 0.1 is 6.999... and 0.7 % 0.1 is 0.0999... in floating point; 0.7 is
    still seven steps of 0.1, and the check must say so."""
    modules = split_modules["caisplit"]
    ep_solver, conductivity = make_ep_solver(modules.ep, _unit_cube(1))
    problem, backend = make_mechanics(modules.mechanics, _unit_cube(1))
    controller = SimulationController(
        problem,
        ep_solver,
        backend,
        modules,
        0.7,
        0.1,
        conductivity=conductivity,
    )
    assert controller.ep_steps_per_mech == 7


def test_ep_ode_solver_must_be_a_dolfin_ode_solver(split_modules, make_ep_solver, make_mechanics):
    modules = split_modules["caisplit"]
    ep_solver, conductivity = make_ep_solver(modules.ep, _unit_cube(1))
    ep_solver.ode = object()
    problem, backend = make_mechanics(modules.mechanics, _unit_cube(1))
    with pytest.raises(TypeError, match="DolfinODESolver"):
        SimulationController(
            problem,
            ep_solver,
            backend,
            modules,
            1.0,
            0.1,
            conductivity=conductivity,
        )


def test_dynamic_problem_dt_must_equal_dt_mech(
    split_modules,
    make_ep_solver,
    make_dynamic_mechanics,
):
    modules = split_modules["caisplit"]
    ep_solver, conductivity = make_ep_solver(modules.ep, _unit_cube(1))
    problem, backend = make_dynamic_mechanics(modules.mechanics, dt_ms=2.0)
    with pytest.raises(ValueError, match="2.*1|1.*2"):
        SimulationController(
            problem,
            ep_solver,
            backend,
            modules,
            1.0,
            0.1,
            conductivity=conductivity,
        )


def test_dynamic_problem_dt_matching_dt_mech_is_accepted(
    split_modules,
    make_ep_solver,
    make_dynamic_mechanics,
):
    modules = split_modules["caisplit"]
    ep_solver, conductivity = make_ep_solver(modules.ep, _unit_cube(1))
    problem, backend = make_dynamic_mechanics(modules.mechanics, dt_ms=1.0)
    controller = SimulationController(
        problem,
        ep_solver,
        backend,
        modules,
        1.0,
        0.1,
        conductivity=conductivity,
    )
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
            solver, _ = make_ep_solver(modules.ep, _unit_cube(1))
        else:
            solver, _ = make_re_ep_solver(modules.ep, _unit_cube(1), mode)
    assert solver.splitting == "strang"


def test_ep_fixture_solves_with_cg_amg(split_modules, make_ep_solver):
    """beat 0.17 defaults its PDE to CG + BoomerAMG; the fixtures must take that default.

    The KSP is read as beat's own tests read it (``pde._solver.solver``). Under beat 0.15
    the default is LU, so this fails there, which is why the floor is raised.
    """
    modules = split_modules["caisplit"]
    solver, _ = make_ep_solver(modules.ep, _unit_cube(1))
    ksp = solver.pde._solver.solver
    assert ksp.getType() == "cg"
    assert ksp.getPC().getType() == "hypre"


def _controller(
    split_modules,
    make_ep_solver,
    make_mechanics,
    *,
    affine=None,
    conductivity_kind="pulled_back",
    **kw,
):
    """``(controller, ep_solver, conductivity, problem)`` on the caisplit, a 3 x 3 x 3 EP
    mesh over a one-element mechanics mesh; ``affine`` sets ``problem.u = affine @ x``
    before the controller is built, and ``conductivity_kind`` is ``make_ep_solver``'s
    ``conductivity``."""
    modules = split_modules["caisplit"]
    ep_solver, conductivity = make_ep_solver(
        modules.ep,
        _unit_cube(3),
        conductivity=conductivity_kind,
    )
    problem, backend = make_mechanics(modules.mechanics, _unit_cube(1), quadrature_degree=2)
    if affine is not None:
        problem.u.interpolate(lambda x: (affine @ x).astype(dolfinx.default_scalar_type))
    controller = SimulationController(
        problem,
        ep_solver,
        backend,
        modules,
        1.0,
        0.1,
        conductivity=conductivity,
        **kw,
    )
    return controller, ep_solver, conductivity, problem


def test_conductivity_is_required_with_a_pde(split_modules, make_ep_solver, make_mechanics):
    modules = split_modules["caisplit"]
    ep_solver, _ = make_ep_solver(modules.ep, _unit_cube(1))
    problem, backend = make_mechanics(modules.mechanics, _unit_cube(1), quadrature_degree=2)
    with pytest.raises(ValueError, match="PulledBackConductivity"):
        SimulationController(problem, ep_solver, backend, modules, 1.0, 0.1)


def test_conductivity_is_refused_without_a_pde(
    split_modules,
    make_ep_solver,
    make_re_ep_solver,
    make_mechanics,
):
    modules = split_modules["caisplit"]
    mesh = _unit_cube(1)
    ep_solver, conductivity = make_re_ep_solver(modules.ep, mesh, "re-")
    assert ep_solver.pde is None
    assert conductivity is None
    _, other = make_ep_solver(modules.ep, mesh)
    problem, backend = make_mechanics(modules.mechanics, _unit_cube(1), quadrature_degree=2)
    with pytest.raises(ValueError, match="PulledBackConductivity"):
        SimulationController(
            problem,
            ep_solver,
            backend,
            modules,
            1.0,
            0.1,
            conductivity=other,
        )


def test_conductivity_on_another_mesh_is_refused(split_modules, make_ep_solver, make_mechanics):
    modules = split_modules["caisplit"]
    ep_solver, _ = make_ep_solver(modules.ep, _unit_cube(1))
    _, other = make_ep_solver(modules.ep, _unit_cube(2))
    problem, backend = make_mechanics(modules.mechanics, _unit_cube(1), quadrature_degree=2)
    with pytest.raises(ValueError, match="PulledBackConductivity"):
        SimulationController(
            problem,
            ep_solver,
            backend,
            modules,
            1.0,
            0.1,
            conductivity=other,
        )


@pytest.mark.parametrize("refusal", ["dt_ratio", "missing", "no_pde", "other_mesh"])
def test_a_refused_construction_does_not_touch_the_pde(
    refusal,
    split_modules,
    make_ep_solver,
    make_re_ep_solver,
    make_mechanics,
    monkeypatch,
):
    """Every guard, the conductivity's own included, runs before ``bind`` and ``update``."""
    modules = split_modules["caisplit"]
    mesh = _unit_cube(1)
    ep_solver, conductivity = make_ep_solver(modules.ep, mesh)
    _, other = make_ep_solver(modules.ep, _unit_cube(2))
    problem, backend = make_mechanics(modules.mechanics, _unit_cube(1), quadrature_degree=2)
    dt_ep, given = 0.1, conductivity
    if refusal == "dt_ratio":
        dt_ep = 0.3
    elif refusal == "missing":
        given = None
    elif refusal == "no_pde":
        ep_solver, _ = make_re_ep_solver(modules.ep, mesh, "re-")
    else:
        given = other
    touched = []
    cls = type(conductivity)
    monkeypatch.setattr(cls, "update", lambda self: touched.append("update"))
    monkeypatch.setattr(cls, "bind", lambda self, u, pde: touched.append("bind"))
    with pytest.raises(ValueError):
        SimulationController(problem, ep_solver, backend, modules, 1.0, dt_ep, conductivity=given)
    assert touched == []
    assert conductivity._pde is None


def _diffuse_one_step(ep_solver):
    """One EP step from a non-uniform ``v``, so that the diffusion matrix matters; returns
    the potential."""
    ep_solver.pde.state.interpolate(lambda x: -80.0 + 40.0 * x[0] ** 2)
    ep_solver.ode.pde_to_ode()
    ep_solver.ode.from_dolfin()
    ep_solver.step((0.0, 0.1))
    return ep_solver.pde.state.x.array.copy()


def test_a_deformed_start_is_followed_at_construction(
    split_modules,
    make_ep_solver,
    make_mechanics,
):
    """Review Focus 1: a problem that starts deformed gives a nonzero displacement and a
    matrix assembled from it, with no step taken. One EP step equals that of a model whose
    displacement was set by hand, bit for bit (in serial), and differs from the undeformed
    one."""
    affine = np.array([[0.2, 0.05, 0.0], [0.0, -0.1, 0.0], [0.0, 0.0, 0.1]])
    _, ep_solver, conductivity, _ = _controller(
        split_modules,
        make_ep_solver,
        make_mechanics,
        affine=affine,
    )
    d = conductivity.displacement.x.array
    assert np.max(np.abs(d)) > 0.0
    followed = _diffuse_one_step(ep_solver)

    modules = split_modules["caisplit"]
    by_hand, hand_conductivity = make_ep_solver(modules.ep, _unit_cube(3))
    hand_conductivity.displacement.x.array[:] = d
    by_hand.pde.update_matrix()
    _assert_same_values(_diffuse_one_step(by_hand), followed)

    undeformed, _ = make_ep_solver(modules.ep, _unit_cube(3))
    assert not np.array_equal(_diffuse_one_step(undeformed), followed)


def test_a_reference_conductivity_ignores_the_deformation(
    split_modules,
    make_ep_solver,
    make_mechanics,
):
    """The same deformed start under a ReferenceConductivity: one EP step equals the
    undeformed one bit for bit, and the controller steps, saves and restores it as it
    does the pulled-back one."""
    affine = np.array([[0.2, 0.05, 0.0], [0.0, -0.1, 0.0], [0.0, 0.0, 0.1]])
    controller, ep_solver, conductivity, _ = _controller(
        split_modules,
        make_ep_solver,
        make_mechanics,
        affine=affine,
        conductivity_kind="reference",
    )
    assert isinstance(conductivity, ReferenceConductivity)
    assert conductivity in controller.components()
    snapshot = controller.snapshot()
    controller.restore(snapshot)
    ignored = _diffuse_one_step(ep_solver)

    modules = split_modules["caisplit"]
    undeformed, _ = make_ep_solver(modules.ep, _unit_cube(3), conductivity="reference")
    _assert_same_values(_diffuse_one_step(undeformed), ignored)
    pulled_back, _, _, _ = _controller(
        split_modules,
        make_ep_solver,
        make_mechanics,
        affine=affine,
    )
    assert not np.array_equal(_diffuse_one_step(pulled_back.ep_solver), ignored)

    controller.step()
    assert controller.mech_step_idx == 1


def test_step_updates_the_conductivity_after_the_backward_transfer(
    split_modules,
    make_ep_solver,
    make_mechanics,
    monkeypatch,
):
    """``update`` is called once per step, directly after ``plan.backward``."""
    controller, _, conductivity, _ = _controller(split_modules, make_ep_solver, make_mechanics)
    calls = []
    monkeypatch.setattr(
        type(controller.plan),
        "backward",
        lambda self: calls.append("backward"),
    )
    monkeypatch.setattr(type(conductivity), "update", lambda self: calls.append("update"))
    controller.step()
    assert calls == ["backward", "update"]
    controller.step()
    assert calls == ["backward", "update"] * 2


def test_a_failure_in_the_conductivity_update_rolls_the_step_back(
    split_modules,
    make_ep_solver,
    make_mechanics,
    monkeypatch,
):
    controller, _, conductivity, _ = _controller(split_modules, make_ep_solver, make_mechanics)

    real = type(conductivity).update
    calls = []

    def boom(self):
        # The step's own call fails; the restore's call, which follows, works.
        calls.append(1)
        if len(calls) == 1:
            raise RuntimeError("update failed")
        real(self)

    monkeypatch.setattr(type(conductivity), "update", boom)
    with pytest.raises(RuntimeError, match="update failed"):
        controller.step()
    assert len(calls) == 2
    assert controller.t == 0.0
    assert controller.mech_step_idx == 0
