"""PulledBackConductivity: J F^-1 M F^-T from the mechanics displacement; and
ReferenceConductivity, the reference M with the same interface."""

from mpi4py import MPI

import beat
import dolfinx
import numpy as np
import pytest
import ufl

from simcardemsx.checkpoint import Checkpointable
from simcardemsx.conductivity import PulledBackConductivity, ReferenceConductivity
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
    # DG0 interpolation points are the cell midpoints, where the Expression is evaluated.
    T = dolfinx.fem.functionspace(mesh, ("DG", 0, (3, 3)))
    expr = dolfinx.fem.Expression(pc.M, T.element.interpolation_points)
    out = dolfinx.fem.Function(T)
    out.interpolate(expr)
    f = f0.value
    M0 = 0.1 * np.eye(3) + (0.3 - 0.1) * np.outer(f, f)
    expected = np.linalg.det(F_AFFINE) * np.linalg.inv(F_AFFINE) @ M0 @ np.linalg.inv(F_AFFINE).T
    got = out.x.array.reshape(ncells, 3, 3)
    np.testing.assert_allclose(got, np.broadcast_to(expected, got.shape), rtol=1e-12, atol=1e-15)


def _cell_tensors(mesh, M):
    """``M`` at each cell's midpoint, shape ``(cells, 3, 3)``."""
    T = dolfinx.fem.functionspace(mesh, ("DG", 0, (3, 3)))
    out = dolfinx.fem.Function(T)
    out.interpolate(dolfinx.fem.Expression(M, T.element.interpolation_points))
    ncells = mesh.topology.index_map(mesh.topology.dim).size_local
    return out.x.array[: ncells * 9].reshape(ncells, 3, 3)


def _mask(mesh, where):
    """DG0: 1 in the cells whose midpoint satisfies ``where``, 0 elsewhere."""
    mask = dolfinx.fem.Function(dolfinx.fem.functionspace(mesh, ("DG", 0)))
    mask.interpolate(lambda x: where(x).astype(float))
    return mask


def test_a_mask_keeps_the_reference_where_it_is_zero():
    """Under a uniform deformation, the cells of mask 1 (x < 1/2) get ``J F^-1 M F^-T`` and
    those of mask 0 the reference ``M``; a mask of 1 everywhere is no mask at all."""
    mesh = _cube(2)
    M, f0 = _reference_M(mesh)
    f = f0.value
    M0 = 0.1 * np.eye(3) + (0.3 - 0.1) * np.outer(f, f)
    invF = np.linalg.inv(F_AFFINE)
    pulled = np.linalg.det(F_AFFINE) * invF @ M0 @ invF.T

    def deformed(pc):
        pc.bind(_u(mesh), _pde(mesh, pc))
        pc.update()
        return _cell_tensors(mesh, pc.M)

    mask = _mask(mesh, lambda x: x[0] < 0.5)
    got = deformed(PulledBackConductivity(mesh, M, mask=mask))
    ncells = got.shape[0]
    inside = mask.x.array[:ncells] == 1.0
    assert 0 < inside.sum() < ncells
    np.testing.assert_allclose(
        got[inside],
        np.broadcast_to(pulled, got[inside].shape),
        rtol=1e-12,
        atol=1e-15,
    )
    np.testing.assert_allclose(
        got[~inside],
        np.broadcast_to(M0, got[~inside].shape),
        rtol=1e-12,
        atol=1e-15,
    )

    everywhere = deformed(PulledBackConductivity(mesh, M, mask=_mask(mesh, lambda x: x[0] > -1)))
    np.testing.assert_allclose(
        everywhere,
        deformed(PulledBackConductivity(mesh, M)),
        rtol=1e-14,
        atol=1e-15,
    )


def test_a_mask_must_be_a_scalar_on_the_ep_mesh():
    mesh = _cube(2)
    M, _ = _reference_M(mesh)
    with pytest.raises(ValueError, match="not on the EP mesh"):
        PulledBackConductivity(mesh, M, mask=_mask(_cube(2), lambda x: x[0] < 0.5))
    vector = dolfinx.fem.Function(dolfinx.fem.functionspace(mesh, ("DG", 0, (3,))))
    with pytest.raises(ValueError, match="scalar"):
        PulledBackConductivity(mesh, M, mask=vector)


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


def test_reference_tensor_is_the_given_M():
    mesh = _cube(2)
    M, _ = _reference_M(mesh)
    rc = ReferenceConductivity(mesh, M)
    assert rc.M is M
    assert rc.reference is M


def test_reference_update_leaves_the_matrix_alone(monkeypatch):
    """A deformed ``u`` and an ``update`` change nothing: one PDE step equals that of a
    PDE that never saw a displacement, bit for bit, and ``update_matrix`` is not called."""
    mesh = _cube()
    M, _ = _reference_M(mesh)
    dt = 0.1

    rc = ReferenceConductivity(mesh, M)
    A = _pde(mesh, rc)
    rc.bind(_u(mesh), A)
    calls = []
    monkeypatch.setattr(A, "update_matrix", lambda: calls.append(1))
    rc.update()
    assert calls == []
    A.step((0.0, dt))

    B = _pde(mesh, ReferenceConductivity(mesh, M))
    B.step((0.0, dt))
    assert np.array_equal(A.v.x.array, B.v.x.array)


def test_reference_update_before_bind_raises():
    mesh = _cube(2)
    rc = ReferenceConductivity(mesh, 0.1)
    with pytest.raises(RuntimeError):
        rc.update()


def test_reference_bind_refuses_another_mesh_or_a_scalar_u():
    mesh = _cube(2)
    rc = ReferenceConductivity(mesh, 0.1)
    other = _cube(2)
    with pytest.raises(ValueError):
        rc.bind(_u(other), _pde(other, ReferenceConductivity(other, 0.1)))
    scalar = dolfinx.fem.Function(dolfinx.fem.functionspace(mesh, ("Lagrange", 1)))
    with pytest.raises(ValueError):
        rc.bind(scalar, _pde(mesh, rc))


def test_reference_restart_contract():
    """The same namespace as the pulled-back conductivity, and each refuses the other's
    checkpoint by its ``kind``."""
    mesh = _cube(2)
    rc = ReferenceConductivity(mesh, 0.1)
    assert isinstance(rc, Checkpointable)
    assert rc.namespace == PulledBackConductivity.namespace == "conductivity"
    assert rc.restart_functions() == []
    assert rc.restart_metadata() == {"kind": "reference"}
    rc.load_restart([], {"kind": "reference"})
    with pytest.raises(ValueError, match="reference"):
        rc.load_restart([], {"kind": "pulled_back"})
    pc = PulledBackConductivity(mesh, 0.1)
    with pytest.raises(ValueError, match="pulled-back"):
        pc.load_restart([], rc.restart_metadata())
