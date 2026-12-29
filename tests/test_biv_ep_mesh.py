"""The BiV's EP mesh (``circulation_biv.ep_mesh``): the nested refinement with its tags,
the cache round trip and its refusals, on a small cube. LDRB itself is not run here."""

import builtins
import importlib
import sys
from pathlib import Path

from mpi4py import MPI

import dolfinx
import numpy as np
import pytest

from simcardemsx.interpolation import TransferOperator

#: Run by one process: it starts processes, writes files or reads caches of its own.
pytestmark = pytest.mark.serial

EXAMPLES = Path(__file__).parent.parent / "examples"
sys.path.insert(0, str(EXAMPLES))
try:
    ep_mesh = importlib.import_module("circulation_biv.ep_mesh")
finally:
    sys.path.remove(str(EXAMPLES))


def _cube():
    """A 2x2x2 cube with facet tags 1 to 4 on four faces and one cell tag, 5."""
    mesh = dolfinx.mesh.create_unit_cube(MPI.COMM_WORLD, 2, 2, 2)
    tdim = mesh.topology.dim
    mesh.topology.create_entities(tdim - 1)
    mesh.topology.create_connectivity(tdim - 1, tdim)
    faces = [
        lambda x: np.isclose(x[0], 0.0),
        lambda x: np.isclose(x[0], 1.0),
        lambda x: np.isclose(x[1], 0.0),
        lambda x: np.isclose(x[1], 1.0),
    ]
    entities, values = [], []
    for tag, marker in enumerate(faces, start=1):
        f = dolfinx.mesh.locate_entities_boundary(mesh, tdim - 1, marker)
        entities.append(f)
        values.append(np.full(len(f), tag, dtype=np.int32))
    entities = np.concatenate(entities)
    values = np.concatenate(values)
    order = np.argsort(entities)
    ft = dolfinx.mesh.meshtags(mesh, tdim - 1, entities[order], values[order])
    cells = np.arange(mesh.topology.index_map(tdim).size_local, dtype=np.int32)
    ct = dolfinx.mesh.meshtags(mesh, tdim, cells, np.full(len(cells), 5, dtype=np.int32))
    return mesh, ft, ct


@pytest.mark.parametrize("levels", [1, 2])
def test_refine_nested_keeps_markers_and_nests(levels):
    mesh, ft, ct = _cube()
    fine, fft, fct = ep_mesh.refine_nested(mesh, ft, ct, levels)
    assert set(np.unique(fft.values)) == set(np.unique(ft.values))
    assert len(fft.values) == 4**levels * len(ft.values)
    for tag in (1, 2, 3, 4):
        assert (fft.values == tag).sum() == 4**levels * (ft.values == tag).sum()
    assert len(fct.values) == fine.topology.index_map(3).size_local
    assert np.all(fct.values == 5)

    coarse_space = dolfinx.fem.functionspace(mesh, ("Lagrange", 1, (3,)))
    fine_space = dolfinx.fem.functionspace(fine, ("Lagrange", 1, (3,)))
    coarse_x = dolfinx.fem.Function(coarse_space)
    coarse_x.interpolate(lambda x: x)
    fine_x = dolfinx.fem.Function(fine_space)
    TransferOperator(coarse_space, fine_space).interpolate(coarse_x, fine_x)
    expected = dolfinx.fem.Function(fine_space)
    expected.interpolate(lambda x: x)
    np.testing.assert_allclose(fine_x.x.array, expected.x.array, atol=1e-14)


def test_refine_zero_levels_is_the_mesh():
    mesh, ft, ct = _cube()
    same, sft, sct = ep_mesh.refine_nested(mesh, ft, ct, 0)
    assert same.topology.index_map(3).size_local == mesh.topology.index_map(3).size_local
    np.testing.assert_array_equal(sft.values, ft.values)
    np.testing.assert_array_equal(sct.values, ct.values)


def _ep(levels=1):
    mesh, ft, ct = _cube()
    fine, fft, fct = ep_mesh.refine_nested(mesh, ft, ct, levels)
    vector = dolfinx.fem.functionspace(fine, ("DG", 0, (3,)))
    p1 = dolfinx.fem.functionspace(fine, ("Lagrange", 1))
    rng = np.random.default_rng(0)
    fields = {}
    for name in ("f0", "s0", "n0"):
        f = dolfinx.fem.Function(vector, name=name)
        f.interpolate(
            lambda x, k=len(name) + rng.integers(1, 5): np.array([x[0] + k, x[1], x[2] * k]),
        )
        fields[name] = f
    celltype = dolfinx.fem.Function(p1, name="celltype")
    celltype.interpolate(lambda x: np.floor(3 * x[2] * 0.999))
    return ep_mesh.EPMesh(
        mesh=fine,
        facet_tags=fft,
        cell_tags=fct,
        markers={"LV": (1, 2), "EPI": (3, 2)},
        celltype=celltype,
        metadata={
            "levels": levels,
            "nodes": 7,
            "cells": 9,
            "h_mm": 1.5,
            "ldrb_angles": {"a": 1.0, "b": -2.0},
            "layer_sizes": [0.3, 0.3],
        },
        **fields,
    )


def _by_midpoint(mesh, values, bs=1):
    n = mesh.topology.index_map(3).size_local
    mid = dolfinx.mesh.compute_midpoints(mesh, 3, np.arange(n, dtype=np.int32))
    values = values.reshape(n, bs)
    return {tuple(np.round(m, 10)): v for m, v in zip(mid, values)}


def test_ep_mesh_round_trip(tmp_path):
    ep = _ep()
    ep_mesh.write_ep_mesh(tmp_path, ep)
    back = ep_mesh.read_ep_mesh(tmp_path, MPI.COMM_WORLD, levels=1)
    assert back.metadata == ep.metadata
    assert back.markers == ep.markers

    # cell-wise fields: compare cell by cell, keyed by the cell's midpoint, which survives
    # the reordering a read (and dolfinx nightly) does
    for name in ("f0", "s0", "n0"):
        a = _by_midpoint(ep.mesh, getattr(ep, name).x.array, 3)
        b = _by_midpoint(back.mesh, getattr(back, name).x.array, 3)
        assert a.keys() == b.keys()
        for k in a:
            np.testing.assert_array_equal(a[k], b[k])

    # P1 celltype: by node coordinates
    def nodes(e):
        x = e.celltype.function_space.tabulate_dof_coordinates()
        return {tuple(np.round(p, 10)): v for p, v in zip(x, e.celltype.x.array)}

    assert nodes(ep) == nodes(back)

    # tags: as sets of (midpoint of the entity, value)
    def tagged(e, tags, dim):
        mid = dolfinx.mesh.compute_midpoints(e.mesh, dim, tags.indices)
        return {(tuple(np.round(m, 10)), int(v)) for m, v in zip(mid, tags.values)}

    assert tagged(ep, ep.facet_tags, 2) == tagged(back, back.facet_tags, 2)
    assert tagged(ep, ep.cell_tags, 3) == tagged(back, back.cell_tags, 3)


def test_read_refuses_another_level(tmp_path):
    ep_mesh.write_ep_mesh(tmp_path, _ep(levels=1))
    with pytest.raises(ValueError, match=r"refined 1 times.*2 were asked"):
        ep_mesh.read_ep_mesh(tmp_path, MPI.COMM_WORLD, levels=2)


def test_read_without_cache_is_file_not_found(tmp_path):
    with pytest.raises(FileNotFoundError):
        ep_mesh.read_ep_mesh(tmp_path, MPI.COMM_WORLD, levels=1)


def test_read_refuses_a_json_without_its_mesh(tmp_path):
    ep_mesh.write_ep_mesh(tmp_path, _ep())
    (tmp_path / ep_mesh.MESH_FILE).unlink()
    with pytest.raises(FileNotFoundError, match=r"no ep_mesh\.h5.*delete"):
        ep_mesh.read_ep_mesh(tmp_path, MPI.COMM_WORLD, levels=1)


def _read_checked(folder, **changes):
    """``read_ep_mesh`` with the recipe ``_ep`` records and the cube it was refined from,
    each replaced by ``changes``."""
    kwargs = {
        "ldrb_angles": {"a": 1.0, "b": -2.0},
        "layer_sizes": (0.3, 0.3),
        "parent": _cube()[0],
        **changes,
    }
    return ep_mesh.read_ep_mesh(folder, MPI.COMM_WORLD, levels=1, **kwargs)


def test_read_accepts_the_run_recipe_and_its_parent(tmp_path):
    """The recipe the cache recorded, and the mesh it was refined from (another object of
    the same coordinates), are accepted: every parent vertex is an EP mesh vertex."""
    ep_mesh.write_ep_mesh(tmp_path, _ep())
    back = _read_checked(tmp_path)
    assert back.metadata["layer_sizes"] == [0.3, 0.3]


def test_read_refuses_another_ldrb_angle(tmp_path):
    ep_mesh.write_ep_mesh(tmp_path, _ep())
    with pytest.raises(ValueError, match=r"ldrb_angles\['b'\] is -2\.0, the run's -3\.0") as e:
        _read_checked(tmp_path, ldrb_angles={"a": 1.0, "b": -3.0})
    assert f"Delete {tmp_path}" in str(e.value)
    with pytest.raises(ValueError, match=r"ldrb_angles\['c'\] is None"):
        _read_checked(tmp_path, ldrb_angles={"a": 1.0, "b": -2.0, "c": 0.0})


def test_read_refuses_another_layer_size(tmp_path):
    ep_mesh.write_ep_mesh(tmp_path, _ep())
    expected = r"layer_sizes are \[0\.3, 0\.3\], the run's \[0\.3, 0\.25\]"
    with pytest.raises(ValueError, match=expected):
        _read_checked(tmp_path, layer_sizes=(0.3, 0.25))


def test_read_refuses_a_parent_it_is_not_nested_in(tmp_path):
    """A parent that moved since the refinement (a shifted cube here; another prestress in
    the BiV) is refused, naming the folder to delete."""
    ep_mesh.write_ep_mesh(tmp_path, _ep())
    shifted, _, _ = _cube()
    shifted.geometry.x[:, 0] += 1e-6
    with pytest.raises(ValueError, match=r"not nested.*27 of its 27 vertices") as e:
        _read_checked(tmp_path, parent=shifted)
    assert f"delete {tmp_path}" in str(e.value)
    # a parent a little coarser than the cube's vertices, still on them, is nested
    coarse = dolfinx.mesh.create_unit_cube(MPI.COMM_WORLD, 1, 1, 1)
    _read_checked(tmp_path, parent=coarse)


def test_mean_edge_length_of_a_cube():
    mesh = dolfinx.mesh.create_unit_cube(MPI.COMM_WORLD, 1, 1, 1)
    h = ep_mesh.mean_edge_length(mesh)
    assert 0.5 < h < 1.8


def test_ldrb_missing_names_numba(monkeypatch):
    real = builtins.__import__

    def refuse(name, *args, **kwargs):
        if name == "ldrb":
            raise ImportError("numba refuses this numpy")
        return real(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", refuse)
    reason = ep_mesh.ldrb_missing()
    assert reason is not None and "numba" in reason


@pytest.mark.skipif(ep_mesh.ldrb_missing() is not None, reason="needs ldrb")
def test_build_ep_mesh_on_a_cube(tmp_path):
    """LDRB and the layers run end to end on the cube's four tagged faces, and the cache
    reads back with unit fibres and ToR-ORd's three cell types."""
    mesh, ft, ct = _cube()
    angles = {
        "alpha_endo_lv": 60,
        "alpha_epi_lv": -60,
        "alpha_endo_rv": 90,
        "alpha_epi_rv": -25,
        "beta_endo_lv": -20,
        "beta_epi_lv": 20,
        "beta_endo_rv": 0,
        "beta_epi_rv": 20,
    }
    markers = {"LV": (1, 2), "RV": (2, 2), "EPI": (3, 2), "BASE": (4, 2)}
    ep_mesh.build_ep_mesh(
        tmp_path,
        mesh,
        ft,
        ct,
        markers,
        levels=1,
        ldrb_angles=angles,
        layer_sizes=(0.3, 0.3),
    )
    ep = ep_mesh.read_ep_mesh(tmp_path, MPI.COMM_WORLD, levels=1)
    assert ep.metadata["cells"] == 8 * mesh.topology.index_map(3).size_global
    assert set(np.unique(ep.celltype.x.array)) == {0.0, 1.0, 2.0}
    for name in ("f0", "s0", "n0"):
        length = np.linalg.norm(getattr(ep, name).x.array.reshape(-1, 3), axis=1)
        np.testing.assert_allclose(length, 1.0, atol=1e-10)


def test_backward_transfer_conserves_the_mean_on_nested_meshes():
    """What ``TransferPlan.backward`` does (average onto coarse P1, interpolate onto fine
    P1) keeps the volume integral, on a nested pair."""
    import basix.ufl
    import ufl

    from simcardemsx.averaging import make_averager

    coarse, ft, ct = _cube()
    fine, _, _ = ep_mesh.refine_nested(coarse, ft, ct, 1)
    degree = 6
    Q = dolfinx.fem.functionspace(
        coarse,
        basix.ufl.quadrature_element(coarse.basix_cell(), value_shape=(), degree=degree),
    )
    q = dolfinx.fem.Function(Q)
    x = ufl.SpatialCoordinate(coarse)
    expr = dolfinx.fem.Expression(1 + x[0] + x[1] ** 2, Q.element.interpolation_points)
    q.interpolate(expr)

    P1c = dolfinx.fem.functionspace(coarse, ("Lagrange", 1))
    P1f = dolfinx.fem.functionspace(fine, ("Lagrange", 1))
    averaged = dolfinx.fem.Function(P1c)
    make_averager(q, averaged)()
    received = dolfinx.fem.Function(P1f)
    TransferOperator(V_source=P1c, V_target=P1f).interpolate(averaged, received)

    dxq = ufl.Measure("dx", domain=coarse, metadata={"quadrature_degree": degree})
    expected = dolfinx.fem.assemble_scalar(dolfinx.fem.form(q * dxq))
    got = dolfinx.fem.assemble_scalar(dolfinx.fem.form(received * ufl.dx))
    assert got == pytest.approx(expected, rel=1e-12)
