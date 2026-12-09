"""PulledBackConductivity: J F^-1 M F^-T from the mechanics displacement."""

from mpi4py import MPI

import beat
import dolfinx
import numpy as np
import pytest
import ufl

from simcardemsx.checkpoint import Checkpointable
from simcardemsx.conductivity import PulledBackConductivity
from simcardemsx.interpolation import TransferOperator

F_AFFINE = np.array([[1.2, 0.3, 0.0], [0.0, 0.9, 0.0], [0.0, 0.0, 1.1]])


def _cube(n=4):
    return dolfinx.mesh.create_unit_cube(MPI.COMM_WORLD, n, n, n)


def _reference_M(mesh):
    a = np.pi / 6
    f0 = dolfinx.fem.Constant(mesh, np.array([np.cos(a), np.sin(a), 0.0]))
    return beat.conductivities.conductivity_tensor(0.3, 0.1, f0), f0


def _u(mesh, F=F_AFFINE):
    V = dolfinx.fem.functionspace(mesh, ("Lagrange", 2, (3,)))
    u = dolfinx.fem.Function(V)
    u.interpolate(lambda x: (F - np.eye(3)) @ x)
    return u


def _set_displacement(pc, u):
    """Fill ``pc.displacement`` from ``u`` by the transfer ``update`` uses, so that
    the bits agree (an interpolation of the affine field directly differs at round-off)."""
    TransferOperator(u.function_space, pc.displacement.function_space).interpolate(
        u,
        pc.displacement,
    )


def _pde(mesh, pc, params=None):
    time = dolfinx.fem.Constant(mesh, 0.0)
    pde = beat.MonodomainModel(time=time, mesh=mesh, M=pc.M, params=params)
    pde.v_.interpolate(lambda x: np.sin(3 * x[0]) * np.cos(2 * x[1]) + x[2] ** 2)
    return pde


def _stiffness(mesh, M):
    V = dolfinx.fem.functionspace(mesh, ("Lagrange", 1))
    v, w = ufl.TrialFunction(V), ufl.TestFunction(V)
    form = dolfinx.fem.form(ufl.inner(M * ufl.grad(v), ufl.grad(w)) * ufl.dx)
    return dolfinx.fem.assemble_matrix(form).to_dense()


def test_tensor_is_the_reference_at_zero_displacement():
    mesh = _cube()
    M, _ = _reference_M(mesh)
    pc = PulledBackConductivity(mesh, M)
    A, B = _stiffness(mesh, pc.M), _stiffness(mesh, M)
    assert np.abs(A - B).max() <= 1e-15 * np.abs(B).max()


def test_tensor_under_a_uniform_deformation():
    mesh = _cube(2)
    M, f0 = _reference_M(mesh)
    pc = PulledBackConductivity(mesh, M)
    pc.bind(_u(mesh), _pde(mesh, pc))
    pc.update()
    tdim = mesh.topology.dim
    ncells = mesh.topology.index_map(tdim).size_local
    mid = dolfinx.mesh.compute_midpoints(mesh, tdim, np.arange(ncells, dtype=np.int32))
    T = dolfinx.fem.functionspace(mesh, ("DG", 0, (3, 3)))
    expr = dolfinx.fem.Expression(pc.M, T.element.interpolation_points)
    out = dolfinx.fem.Function(T)
    out.interpolate(expr)
    f = f0.value
    M0 = 0.1 * np.eye(3) + (0.3 - 0.1) * np.outer(f, f)
    expected = np.linalg.det(F_AFFINE) * np.linalg.inv(F_AFFINE) @ M0 @ np.linalg.inv(F_AFFINE).T
    got = out.x.array.reshape(ncells, 3, 3)
    assert mid.shape[0] == ncells
    np.testing.assert_allclose(got, np.broadcast_to(expected, got.shape), rtol=1e-12, atol=1e-15)


@pytest.mark.parametrize("solver", ["direct", "iterative"])
def test_the_matrix_follows_the_displacement(solver):
    mesh = _cube()
    M, _ = _reference_M(mesh)
    params = None
    if solver == "direct":
        params = {
            "petsc_options": beat.base_model.BaseModel.default_parameters("direct")[
                "petsc_options"
            ],
        }
    dt = 0.1

    def run(update):
        pcA = PulledBackConductivity(mesh, M)
        A = _pde(mesh, pcA, params)
        u = _u(mesh, np.eye(3))
        pcA.bind(u, A)
        A.step((0.0, dt))
        A.assign_previous()
        u.interpolate(lambda x: (F_AFFINE - np.eye(3)) @ x)
        if update:
            pcA.update()
        v1 = A.v.x.array.copy()
        A.step((dt, 2 * dt))

        pcB = PulledBackConductivity(mesh, M)
        _set_displacement(pcB, u)
        B = _pde(mesh, pcB, params)
        B.v.x.array[:] = v1
        B.v_.x.array[:] = v1
        B.step((dt, 2 * dt))
        return A.v.x.array.copy(), B.v.x.array.copy()

    a, b = run(True)
    assert np.array_equal(a, b)
    a0, b0 = run(False)
    assert np.abs(a0 - b0).max() > 1e-12


def test_nested_displacement_is_exact_for_an_affine_field():
    coarse = _cube(2)
    coarse.topology.create_entities(1)
    fine, _, _ = dolfinx.mesh.refine(
        coarse,
        option=dolfinx.mesh.RefinementOption.parent_cell,
    )
    M, _ = _reference_M(fine)
    pc = PulledBackConductivity(fine, M)
    pc.bind(_u(coarse), _pde(fine, pc))
    pc.update()
    V = pc.displacement.function_space
    expected = dolfinx.fem.Function(V)
    expected.interpolate(lambda x: (F_AFFINE - np.eye(3)) @ x)
    assert np.abs(pc.displacement.x.array - expected.x.array).max() < 1e-14


def test_update_before_bind_raises():
    mesh = _cube(2)
    pc = PulledBackConductivity(mesh, _reference_M(mesh)[0])
    with pytest.raises(RuntimeError):
        pc.update()


def test_bind_refuses_another_mesh_or_a_scalar_u():
    mesh = _cube(2)
    pc = PulledBackConductivity(mesh, _reference_M(mesh)[0])
    other = _cube(2)
    with pytest.raises(ValueError):
        pc.bind(_u(other), _pde(other, PulledBackConductivity(other, 0.1)))
    scalar = dolfinx.fem.Function(dolfinx.fem.functionspace(mesh, ("Lagrange", 1)))
    with pytest.raises(ValueError):
        pc.bind(scalar, _pde(mesh, pc))


def test_restart_contract():
    mesh = _cube()
    M, _ = _reference_M(mesh)
    pc = PulledBackConductivity(mesh, M)
    assert isinstance(pc, Checkpointable)
    assert pc.namespace == "conductivity"
    assert pc.restart_functions() == []
    assert pc.restart_metadata() == {"kind": "pulled_back"}

    dt = 0.1
    A = _pde(mesh, pc)
    u = _u(mesh)
    pc.bind(u, A)
    pc.load_restart([], {"kind": "pulled_back"})
    A.step((0.0, dt))

    pcB = PulledBackConductivity(mesh, M)
    _set_displacement(pcB, u)
    B = _pde(mesh, pcB)
    B.step((0.0, dt))
    assert np.array_equal(A.v.x.array, B.v.x.array)

    with pytest.raises(ValueError):
        pc.load_restart([], {"kind": "reference"})
