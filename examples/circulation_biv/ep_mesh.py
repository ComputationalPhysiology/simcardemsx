"""The BiV's EP mesh: a nested refinement of the unloaded mechanics mesh, with LDRB
fibres on DG0 and ToR-ORd's endo/mid/epi layers, cached through io4dolfinx.

EP runs on a finer mesh than the mechanics, and the transfer between them is exact only
when the two are nested, so the EP mesh is the *unloaded* mechanics mesh refined
``levels`` times (refining the end-diastolic mesh and then moving the nodes would put the
new edge midpoints off the coarse edges). ``dolfinx.mesh.refine`` carries the facet and
cell tags to the children. The fibres are LDRB on this mesh, one unit vector per cell
(``DG_0``, which is unit by construction, as the conductivity tensor needs), with the
angles of the mechanics' fibres; the mechanics' own are LDRB on the end-diastolic mesh,
pushed forward by the unloading, so the two differ slightly. The layers are
``beat.utils.expand_layer_biv``, written as ToR-ORd's ``celltype`` (0 endo, 1 epi, 2 mid).

Everything is written to ``ep_mesh.h5`` (io4dolfinx, h5py) and ``ep_mesh.json``, the
latter last, and read back by ``main.py`` and ``post.py`` alike, a fresh build included,
so every process sees one cell and node numbering. The JSON records the refinement level,
the LDRB angles and the layer sizes, and :func:`read_ep_mesh` refuses a cache whose
recipe differs from the run's, or which is not nested in the mesh it should have been
refined from (after a new prestress, say), naming the folder to delete.
"""

from __future__ import annotations

import dataclasses
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from mpi4py import MPI

import basix.ufl
import beat.utils
import dolfinx
import io4dolfinx
import numpy as np

import cardiac_geometries.mesh
from simcardemsx.checkpoint import IO_BACKEND

MESH_FILE = "ep_mesh.h5"
METADATA_FILE = "ep_mesh.json"


@dataclasses.dataclass(frozen=True)
class EPMesh:
    """The EP mesh and what lives on it. The fibres are unit vectors, ``DG_0``;
    ``celltype`` is P1 with ToR-ORd's numbering (0 endo, 1 epi, 2 mid)."""

    mesh: dolfinx.mesh.Mesh
    facet_tags: dolfinx.mesh.MeshTags
    cell_tags: dolfinx.mesh.MeshTags
    markers: dict[str, tuple[int, int]]
    f0: dolfinx.fem.Function
    s0: dolfinx.fem.Function
    n0: dolfinx.fem.Function
    celltype: dolfinx.fem.Function
    metadata: dict[str, Any]


def ldrb_missing() -> str | None:
    """None if ``import ldrb`` works, else why not, with the numba install note."""
    try:
        import ldrb  # type: ignore[import-untyped,import-not-found]  # noqa: F401
    except ImportError as e:
        return (
            f"ldrb cannot be imported ({e}). It needs fenicsx-ldrb and a numba that accepts "
            "the installed numpy: `python3 -m pip install fenicsx-ldrb`, which pulls in numba "
            "and may downgrade numpy (numba requires numpy < 2.5 unless it is >= 0.68)."
        )
    return None


def mean_edge_length(mesh: dolfinx.mesh.Mesh) -> float:
    """The mean edge length, in mesh units."""
    mesh.topology.create_entities(1)
    mesh.topology.create_connectivity(1, 3)
    n = mesh.topology.index_map(1).size_local
    nodes = dolfinx.mesh.entities_to_geometry(mesh, 1, np.arange(n, dtype=np.int32))
    x = mesh.geometry.x
    length = np.linalg.norm(x[nodes[:, 0]] - x[nodes[:, 1]], axis=1)
    return float(mesh.comm.allreduce(length.sum(), op=MPI.SUM) / mesh.comm.allreduce(n, op=MPI.SUM))


def refine_nested(
    mesh: dolfinx.mesh.Mesh,
    facet_tags: dolfinx.mesh.MeshTags,
    cell_tags: dolfinx.mesh.MeshTags,
    levels: int,
) -> tuple[dolfinx.mesh.Mesh, dolfinx.mesh.MeshTags, dolfinx.mesh.MeshTags]:
    """``mesh`` refined uniformly ``levels`` times, with both tags carried to the children.

    Each level splits every tetrahedron in eight and every triangle in four, so the
    refined mesh is nested in ``mesh`` and keeps its faceted boundary. ``levels=0``
    returns the inputs.
    """
    if levels < 0:
        raise ValueError(f"levels must be at least 0, got {levels}")
    for _ in range(levels):
        tdim = mesh.topology.dim
        mesh.topology.create_entities(1)
        mesh.topology.create_entities(tdim - 1)
        mesh.topology.create_connectivity(tdim - 1, tdim)
        fine, parent_cell, parent_facet = dolfinx.mesh.refine(
            mesh,
            option=dolfinx.mesh.RefinementOption.parent_cell_and_facet,
        )
        # parent_cell_and_facet returns both maps
        assert parent_cell is not None and parent_facet is not None
        fine.topology.create_entities(1)
        fine.topology.create_entities(tdim - 1)
        fine.topology.create_connectivity(tdim - 1, tdim)
        facet_tags = dolfinx.mesh.transfer_meshtag(facet_tags, fine, parent_cell, parent_facet)
        cell_tags = dolfinx.mesh.transfer_meshtag(cell_tags, fine, parent_cell)
        mesh = fine
    return mesh, facet_tags, cell_tags


def build_ep_mesh(
    folder: Path,
    mesh: dolfinx.mesh.Mesh,
    facet_tags: dolfinx.mesh.MeshTags,
    cell_tags: dolfinx.mesh.MeshTags,
    markers: Mapping[str, tuple[int, int]],
    *,
    levels: int,
    ldrb_angles: Mapping[str, float],
    layer_sizes: tuple[float, float],
) -> None:
    """Refine ``mesh`` ``levels`` times, run LDRB (``DG_0``) and the layers on the result
    and write the cache into ``folder``, which :func:`read_ep_mesh` reads.

    ``layer_sizes`` is the relative thickness of the endo and epi layers, the first and
    the second. ldrb is imported here, so a missing one fails only a build.
    """
    import ldrb  # type: ignore[import-untyped,import-not-found]

    fine, ffun, ctags = refine_nested(mesh, facet_tags, cell_tags, levels)
    system = ldrb.dolfinx_ldrb(
        mesh=fine,
        ffun=ffun,
        markers=cardiac_geometries.mesh.transform_markers(dict(markers), clipped=True),
        **ldrb_angles,
        fiber_space="DG_0",
    )
    layers = beat.utils.expand_layer_biv(
        dolfinx.fem.functionspace(fine, ("Lagrange", 1)),
        ffun,
        endo_lv_marker=markers["LV"][0],
        endo_rv_marker=markers["RV"][0],
        epi_marker=markers["EPI"][0],
        endo_size=layer_sizes[0],
        epi_size=layer_sizes[1],
        output_mid_marker=2,
        output_endo_marker=0,
        output_epi_marker=1,
    )
    celltype = dolfinx.fem.Function(layers.function_space, name="celltype")
    celltype.x.array[:] = np.rint(layers.x.array)
    ep = EPMesh(
        mesh=fine,
        facet_tags=ffun,
        cell_tags=ctags,
        markers={k: (int(v[0]), int(v[1])) for k, v in markers.items()},
        f0=system.f0,
        s0=system.s0,
        n0=system.n0,
        celltype=celltype,
        metadata={
            "levels": int(levels),
            "nodes": int(fine.topology.index_map(0).size_global),
            "cells": int(fine.topology.index_map(fine.topology.dim).size_global),
            "h_mm": mean_edge_length(fine) * 1e3,
            "ldrb_angles": {k: float(v) for k, v in ldrb_angles.items()},
            "layer_sizes": [float(s) for s in layer_sizes],
        },
    )
    write_ep_mesh(folder, ep)


def write_ep_mesh(folder: Path, ep: EPMesh) -> None:
    """``folder/ep_mesh.h5`` (mesh, tags ``facet_tags`` and ``cell_tags``, functions ``f0``,
    ``s0``, ``n0`` and ``celltype``), then ``ep_mesh.json`` (markers and metadata), last."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / MESH_FILE
    # a stale file would make io4dolfinx refuse names it already holds
    if ep.mesh.comm.rank == 0:
        path.unlink(missing_ok=True)
        (folder / METADATA_FILE).unlink(missing_ok=True)
    ep.mesh.comm.Barrier()
    io4dolfinx.write_mesh(path, ep.mesh, backend=IO_BACKEND)
    io4dolfinx.write_meshtags(
        path,
        ep.mesh,
        ep.facet_tags,
        meshtag_name="facet_tags",
        backend=IO_BACKEND,
    )
    io4dolfinx.write_meshtags(
        path,
        ep.mesh,
        ep.cell_tags,
        meshtag_name="cell_tags",
        backend=IO_BACKEND,
    )
    for name, f in (("f0", ep.f0), ("s0", ep.s0), ("n0", ep.n0), ("celltype", ep.celltype)):
        # not write_function_on_input_mesh: that pairs a function with a mesh file in the
        # *input* order, and write_mesh above stores this mesh's own cell order
        io4dolfinx.write_function(path, f, time=0.0, name=name, backend=IO_BACKEND)
    if ep.mesh.comm.rank == 0:
        text = json.dumps(
            {"markers": {k: list(v) for k, v in ep.markers.items()}, "metadata": ep.metadata},
            indent=2,
        )
        tmp = folder / f".{METADATA_FILE}.tmp"
        tmp.write_text(text)
        tmp.replace(folder / METADATA_FILE)
    ep.mesh.comm.Barrier()


def recipe_mismatch(
    metadata: Mapping[str, Any],
    *,
    ldrb_angles: Mapping[str, float],
    layer_sizes: tuple[float, float] | list[float],
) -> list[str]:
    """What differs between a cache's recorded ``metadata`` and the run's LDRB angles and
    layer sizes, one entry per setting, empty when nothing does."""
    differences = []
    stored = {k: float(v) for k, v in metadata.get("ldrb_angles", {}).items()}
    wanted = {k: float(v) for k, v in ldrb_angles.items()}
    for name in sorted(set(stored) | set(wanted)):
        if stored.get(name) != wanted.get(name):
            differences.append(
                f"ldrb_angles[{name!r}] is {stored.get(name)}, the run's {wanted.get(name)}",
            )
    stored_sizes = [float(x) for x in metadata.get("layer_sizes", [])]
    wanted_sizes = [float(x) for x in layer_sizes]
    if stored_sizes != wanted_sizes:
        differences.append(f"layer_sizes are {stored_sizes}, the run's {wanted_sizes}")
    return differences


def check_nested(
    mesh: dolfinx.mesh.Mesh,
    parent: dolfinx.mesh.Mesh,
    folder: Path,
    *,
    tol: float = 1e-9,
) -> None:
    """``ValueError``, naming ``folder``, unless every vertex of ``parent`` is a vertex of
    ``mesh`` to within ``tol`` (in mesh units). Refinement keeps every parent vertex, so a
    parent that moved (another prestress, a translated mesh) or another mesh fails this."""
    from scipy.spatial import cKDTree

    points = np.vstack(mesh.comm.allgather(mesh.geometry.x))
    parent_points = np.vstack(parent.comm.allgather(parent.geometry.x))
    distance, _ = cKDTree(points).query(parent_points)
    off = distance > tol
    if off.any():
        raise ValueError(
            f"The EP mesh in {folder} is not nested in the unloaded mechanics mesh: "
            f"{int(off.sum())} of its {len(parent_points)} vertices are not EP mesh vertices "
            f"(the farthest {distance.max():.3g} m away), so the mechanics mesh or its "
            f"prestress changed after the EP mesh was built; delete {folder} to rebuild it",
        )


def read_ep_mesh(
    folder: Path,
    comm: MPI.Intracomm,
    *,
    levels: int,
    ldrb_angles: Mapping[str, float] | None = None,
    layer_sizes: tuple[float, float] | list[float] | None = None,
    parent: dolfinx.mesh.Mesh | None = None,
) -> EPMesh:
    """The cache in ``folder``. ``FileNotFoundError`` without its JSON, or with the JSON
    but not ``ep_mesh.h5``, and ``ValueError`` naming both levels when the cache was built
    at another one.

    Given ``ldrb_angles`` and ``layer_sizes``, the run's recipe, a cache that recorded
    others is refused (``ValueError`` naming each, :func:`recipe_mismatch`). Given
    ``parent``, the unloaded mechanics mesh, a cache not nested in it is refused
    (:func:`check_nested`). Each refusal names the folder to delete.
    """
    folder = Path(folder)
    meta_path = folder / METADATA_FILE
    if not meta_path.exists():
        raise FileNotFoundError(f"No EP mesh cache: {meta_path} is missing")
    stored = json.loads(meta_path.read_text())
    cached = stored["metadata"]["levels"]
    if cached != levels:
        raise ValueError(
            f"The EP mesh in {folder} was refined {cached} times, but {levels} were asked for; "
            "delete the folder to rebuild it",
        )
    if ldrb_angles is not None and layer_sizes is not None:
        differences = recipe_mismatch(
            stored["metadata"],
            ldrb_angles=ldrb_angles,
            layer_sizes=layer_sizes,
        )
        if differences:
            raise ValueError(
                f"The EP mesh in {folder} was built with another recipe: "
                f"{'; '.join(differences)}. Delete {folder} to rebuild it",
            )
    path = folder / MESH_FILE
    if not path.exists():
        raise FileNotFoundError(
            f"The EP mesh cache {folder} has {METADATA_FILE} but no {MESH_FILE}; "
            f"delete {folder} to rebuild it",
        )
    mesh = io4dolfinx.read_mesh(path, comm, backend=IO_BACKEND)
    if parent is not None:
        check_nested(mesh, parent, folder)
    ffun = io4dolfinx.read_meshtags(path, mesh, meshtag_name="facet_tags", backend=IO_BACKEND)
    ctags = io4dolfinx.read_meshtags(path, mesh, meshtag_name="cell_tags", backend=IO_BACKEND)
    p1 = dolfinx.fem.functionspace(mesh, ("Lagrange", 1))
    vector = dolfinx.fem.functionspace(
        mesh,
        basix.ufl.element("DG", mesh.basix_cell(), 0, shape=(mesh.geometry.dim,)),
    )
    functions = {}
    for name, space in (("f0", vector), ("s0", vector), ("n0", vector), ("celltype", p1)):
        f = dolfinx.fem.Function(space, name=name)
        io4dolfinx.read_function(path, f, time=0.0, name=name, backend=IO_BACKEND)
        f.x.scatter_forward()
        functions[name] = f
    return EPMesh(
        mesh=mesh,
        facet_tags=ffun,
        cell_tags=ctags,
        markers={k: (int(v[0]), int(v[1])) for k, v in stored["markers"].items()},
        metadata=stored["metadata"],
        **functions,
    )
