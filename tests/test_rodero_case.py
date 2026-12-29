"""Loading the ``rodero_05`` case of the worked example (``examples/rodero_05``).

``case.py`` reads physcardems' ``cases/rodero_05`` as it is, with no data copied into
this repository, and shrinks the imaged geometry by 0.9 about its centroid, as
physcardems does to approximate the unloaded heart.

- **Review Focus 5**: a case directory missing any of the files the example reads
  raises ``FileNotFoundError`` naming every one of them, before io4dolfinx is reached.
- The loaded case matches physcardems' numbers (cells, myocardium cells, LAT range),
  and has the two properties the example's mechanics rests on:

  - every cell's fibre, sheet and normal vectors are unit vectors, since the backend's
    stretch and Holzapfel-Ogden's invariants scale with their lengths (the lesson of
    ruling R25, where interpolated fibres were 0.32 to 0.95 long);
  - the LV and RV cavity surfaces are closed: the case has no base condition, so only
    a closed cavity makes the multiplier a wall pressure (CLAUDE.md §4). A surface is
    closed exactly when its net (vector) area, the integral of its unit normal, is
    zero; pulse (>= 0.12) takes a surface with a net area for a cavity open at a lid
    of that area and closes it with one. An origin shift no longer tells the two apart,
    since pulse's volume of an open cavity is now independent of the origin too, so the
    test compares net areas, with the open epicardium as the control.

``case.py`` is imported by path, from ``examples/``: the examples are not
part of the installed package.
"""

import importlib
import sys
from pathlib import Path

from mpi4py import MPI

import numpy as np
import pytest

#: Run by one process: it starts processes, writes files or reads caches of its own.
pytestmark = pytest.mark.serial

ROOT = Path(__file__).parent.parent
EXAMPLES = ROOT / "examples"
PHYSCARDEMS_CASE = ROOT / "third-party" / "physcardems" / "cases" / "rodero_05"

#: physcardems' reference scaling (``run_rodero_em_tref7.py``, ``REFERENCE_SCALE``).
REFERENCE_SCALE = 0.9

#: The number of cells tagged LV (1) and RV (2) myocardium, and of all cells; 7-10 are
#: the valve plugs. The tags are named in ``rodero_05_dolfinx_v2/info.json``; the counts
#: are read off the mesh's own cell tags (``cfun``), not from that file.
LV_MYOCARDIUM_CELLS = 13775
RV_MYOCARDIUM_CELLS = 9252
NUM_CELLS = 24811

#: The largest net area of a closed surface, as a fraction of its area: pulse's
#: ``CLOSED_CAVITY_TOLERANCE``, below which it finds no opening.
CLOSED_TOLERANCE = 1e-10


@pytest.fixture(scope="module")
def case_module():
    sys.path.insert(0, str(EXAMPLES))
    try:
        return importlib.import_module("rodero_05.case")
    finally:
        sys.path.remove(str(EXAMPLES))


def test_load_case_reports_missing_files(case_module, tmp_path):
    (tmp_path / "rodero_05_dolfinx_v2").mkdir()
    required = case_module.required_files(tmp_path)
    # geometry.bp, ep_node_fields.bp and markers.json, and one steady-state JSON per
    # ToR-ORd cell type.
    assert len(required) == 6

    with pytest.raises(FileNotFoundError) as raised:
        case_module.load_case(tmp_path)

    message = str(raised.value)
    for path in required:
        assert str(path) in message


@pytest.mark.skipif(
    not PHYSCARDEMS_CASE.exists(),
    reason="needs physcardems' rodero_05 case in third-party/physcardems",
)
def test_load_case_matches_physcardems_geometry(case_module):
    import dolfinx
    import pulse
    import ufl

    import cardiac_geometries.geometry

    case = case_module.load_case(PHYSCARDEMS_CASE)
    geometry = case.geometry
    mesh = geometry.mesh
    num_cells = mesh.topology.index_map(mesh.topology.dim).size_local
    assert num_cells == NUM_CELLS

    # The imaged geometry, read independently of load_case.
    imaged = pulse.HeartGeometry.from_cardiac_geometries(
        cardiac_geometries.geometry.Geometry.from_file(
            comm=MPI.COMM_WORLD,
            path=PHYSCARDEMS_CASE / "rodero_05_dolfinx_v2" / "geometry.bp",
        ),
    )
    volume = {c: geometry.volume(c) for c in ("LV", "RV")}
    for c in ("LV", "RV"):
        assert volume[c] == pytest.approx(REFERENCE_SCALE**3 * imaged.volume(c), rel=1e-10)

    def net_area_fraction(marker: str) -> float:
        ds = geometry.ds(geometry.markers[marker][0])
        N = ufl.FacetNormal(mesh)
        area = dolfinx.fem.assemble_scalar(dolfinx.fem.form(1.0 * ds))
        net = [dolfinx.fem.assemble_scalar(dolfinx.fem.form(N[i] * ds)) for i in range(3)]
        return float(np.linalg.norm(net) / area)

    for c in ("LV", "RV"):
        assert net_area_fraction(c) < CLOSED_TOLERANCE
    # The control: the epicardium is open at the base.
    assert net_area_fraction("EPI") > 1e-2

    for name in ("f0", "s0", "n0"):
        field = getattr(case, name)
        if field is None:
            continue
        # One vector per cell: DG0.
        assert field.function_space.element.basix_element.degree == 0
        vectors = field.x.array.reshape(-1, 3)
        assert vectors.shape[0] == num_cells
        np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), 1.0, rtol=1e-10)

    mask = case.myocardium_mask.x.array
    assert mask.sum() == LV_MYOCARDIUM_CELLS + RV_MYOCARDIUM_CELLS
    assert set(np.unique(mask)) == {0.0, 1.0}
    stiffness = case.stiffness_scale.x.array
    np.testing.assert_array_equal(stiffness, np.where(mask == 1.0, 1.0, 3.0))

    assert case.lat_ms.min() == pytest.approx(130.0)
    assert case.lat_ms.max() == pytest.approx(181.66, abs=0.01)
    assert set(np.unique(case.celltype)) == {0, 1, 2}
    assert sorted(case.initial_states) == [0, 1, 2]

    # Tref x 7 of physcardems' 120 kPa; kws x 3.86; the eLife cat50_ref.
    assert case.land["Tref"] == pytest.approx(840.0)
    assert case.land["kws"] == pytest.approx(0.012 * 3.86)
    assert case.land["cat50_ref"] == 0.534
    assert case.ep_scales == {"PCa_b": 2.0}


def test_electrodes_report_a_missing_file(case_module, tmp_path):
    """Only ``post.py`` reads the electrodes, so ``required_files`` does not list them;
    a case without them is refused when they are read, naming the file."""
    assert all(path.name != case_module.ELECTRODES for path in case_module.required_files(tmp_path))
    with pytest.raises(FileNotFoundError) as raised:
        case_module.electrodes(tmp_path)
    assert str(tmp_path / case_module.ELECTRODES) in str(raised.value)


@pytest.mark.skipif(
    not PHYSCARDEMS_CASE.exists(),
    reason="needs physcardems' rodero_05 case in third-party/physcardems",
)
def test_electrodes_are_read_in_metres(case_module):
    """physcardems' electrode file is in cm, one row per electrode in the order of its
    ``ecg.py``: LA, RA, LL, RL, V1..V6. ``electrodes`` gives them in metres, by name."""
    electrodes = case_module.electrodes(PHYSCARDEMS_CASE)
    assert list(electrodes) == ["LA", "RA", "LL", "RL", "V1", "V2", "V3", "V4", "V5", "V6"]
    for position in electrodes.values():
        assert position.shape == (3,)

    rows = np.loadtxt(PHYSCARDEMS_CASE / case_module.ELECTRODES, delimiter=",")
    np.testing.assert_array_equal(electrodes["RA"], 0.01 * rows[1])


def _main():
    sys.path.insert(0, str(EXAMPLES))
    try:
        return importlib.import_module("rodero_05.main")
    finally:
        sys.path.remove(str(EXAMPLES))


@pytest.mark.skipif(
    not PHYSCARDEMS_CASE.exists(),
    reason="needs physcardems' rodero_05 case in third-party/physcardems",
)
def test_durrer_activation_spans_the_case_lat(case_module):
    """``CV_F`` is tuned (``tune_cv.py``; see its comment in ``main.py``) so that the
    Durrer activation times span the case's LAT map over the myocardium's vertices, and
    they start at its earliest time. The vertices only valve plugs share are left out."""
    main = _main()
    case = case_module.load_case(PHYSCARDEMS_CASE)
    lat_min, lat_max = main.myocardium_range(case, case.lat_ms)
    t_min, t_max = main.myocardium_range(case, main.durrer_activation_times(case).x.array)
    assert lat_min == pytest.approx(130.0)
    assert t_min == pytest.approx(lat_min, abs=1e-6)
    assert t_max - t_min == pytest.approx(lat_max - lat_min, rel=0.01)


@pytest.mark.skipif(
    not PHYSCARDEMS_CASE.exists(),
    reason="needs physcardems' rodero_05 case in third-party/physcardems",
)
def test_durrer_frame_is_oriented_as_the_anatomy(case_module):
    """beat's heart frame on the case is oriented as the anatomy says.

    Its anterior direction points towards the pulmonary-valve plug (tag 10) by
    construction, so the first assertion is only that the plug lies well inside the
    anterior half-plane, 30 to 150 degrees from the septum, where the sign test is well
    conditioned (electrode V3, 5 degrees off the septal direction, was not). The
    anatomical check is the second: the LV anterior paraseptal root site lies superior of
    the posterior paraseptal one along the case's +z, which the limb electrodes give as the
    body's superior direction to within 9 degrees. It is 45 mm higher; with the anterior
    direction reversed, as V3 set it, it was 25 mm lower."""
    main = _main()
    case = case_module.load_case(PHYSCARDEMS_CASE)
    activation = main.durrer_activation(case)
    _, angle, _ = activation.frame.coordinates(main.pulmonary_valve_centroid(case)[None])
    assert 30.0 < angle[0] < 150.0
    roots = activation.roots
    rise = roots["LV anterior paraseptal"]["x"][2] - roots["LV posterior paraseptal"]["x"][2]
    assert rise > 0.01  # metres
