"""The BiV example's end-diastolic mesh cache, where its geometry is read: skipped
without the cache (``examples/circulation_biv/meshes/ukb_mean_ed_clipped``)."""

import importlib
import json
import sys
from pathlib import Path

from mpi4py import MPI

import numpy as np
import pytest

EXAMPLES = Path(__file__).parent.parent / "examples"
sys.path.insert(0, str(EXAMPLES))
try:
    biv = importlib.import_module("circulation_biv.main")
finally:
    sys.path.remove(str(EXAMPLES))

GEODIR = biv.GEODIR
pytestmark = pytest.mark.skipif(
    biv.cached_mesh(GEODIR) is None or not (GEODIR / "PV_ED.stl").exists(),
    reason="needs the BiV mesh cache",
)


@pytest.mark.serial  # it searches the whole mesh for the nearest node
def test_pv_point_is_in_the_run_frame():
    """The cached mesh is already in the run's frame (``load_geometry`` reads it
    rotated: "Geometry already aligned"), and the STLs are the atlas's, in mm. R maps
    them onto it: the ventricular surfaces, rotated by R and scaled to metres, lie close
    to the run's mesh (the median distance to its nearest node is within its 10 mm
    edges), much closer than unrotated, and the valve lies just past the clipped base."""
    from scipy.spatial import cKDTree

    R = np.array(json.loads((GEODIR / "info_geometry.json").read_text())["rotation_matrix"])
    _, geometry = biv.load_geometry(GEODIR, MPI.COMM_WORLD, biv.model_settings())
    tree = cKDTree(geometry.mesh.geometry.x)

    def vertices(name):
        lines = (GEODIR / name).read_text().splitlines()
        return np.array([[float(c) for c in x.split()[1:4]] for x in lines if "vertex" in x])

    for name in ("LV_ED.stl", "RV_ED.stl", "EPI_ED.stl"):
        points = vertices(name)
        rotated = np.median(tree.query(points @ R.T * 1e-3)[0])
        unrotated = np.median(tree.query(points * 1e-3)[0])
        assert rotated < 5e-3, name
        assert rotated < 0.75 * unrotated, name
    assert tree.query(biv.pv_point(GEODIR))[0] < 20e-3


def test_durrer_frame_is_oriented():
    """The anterior direction points at the pulmonary valve, not away from it: the valve
    lies 30 to 150 degrees from the septal direction (the V3 failure mode that
    ``rodero_05`` guards against, where a wrong anterior swapped the LV's anterior and
    posterior paraseptal sites)."""
    from beat.activation_sequence import HeartFrame

    _, geometry = biv.load_geometry(GEODIR, MPI.COMM_WORLD, biv.model_settings())
    markers = geometry.markers
    point = biv.pv_point(GEODIR)
    frame = HeartFrame.from_facet_tags(
        geometry.mesh,
        geometry.facet_tags,
        lv=markers["LV"][0],
        rv=markers["RV"][0],
        epi=markers["EPI"][0],
        base=markers["BASE"][0],
        anterior_point=point,
    )
    _, angle, _ = frame.coordinates(point[None])
    assert 30.0 < angle[0] < 150.0
