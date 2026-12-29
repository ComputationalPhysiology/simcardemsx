"""The BiV example (``examples/circulation_biv``) without its mesh: what its
physics hash holds, its refusals before anything is built, and its summary.

Importing ``circulation_biv.main`` builds nothing, and none of these tests reaches the
mesh cache, the code generation or the problem: the refusals are checked with the
builders replaced by ones that fail if called. Nor do they reach odezoo or the network:
every test reads a stand-in for the composed cell model's ``.ode`` file
(:func:`offline_cell_model`).
"""

import copy
import dataclasses
import hashlib
import importlib
import json
import sys
import types
from pathlib import Path

import numpy as np
import pytest

from simcardemsx.checkpoint import physics_hash
from simcardemsx.conductivity import PulledBackConductivity

#: Run by one process: it starts processes, writes files or reads caches of its own.
pytestmark = pytest.mark.serial

EXAMPLES = Path(__file__).parent.parent / "examples"
sys.path.insert(0, str(EXAMPLES))
try:
    biv = importlib.import_module("circulation_biv.main")
    post = importlib.import_module("circulation_biv.post")
    composed = importlib.import_module("odefiles.composed")
finally:
    sys.path.remove(str(EXAMPLES))


@pytest.fixture(autouse=True)
def offline_cell_model(tmp_path_factory, monkeypatch):
    """The composed zeta split's ``.ode`` file is a stand-in, so no test fetches the cell
    models from odezoo, and the file passes offline and without odezoo installed. The
    physics hold the file by name and sha256 only, and nothing here generates code from
    it. A test that sets ``composed.odezoo`` to ``None`` sees the real refusal."""
    fake = tmp_path_factory.mktemp("offline") / "torord_land_zeta.ode"
    fake.write_text("# stand-in for the composed ToR-ORd + Land zeta split\n")
    monkeypatch.setattr(composed, "torord_land", lambda split, folder=None: fake)
    monkeypatch.setattr(composed, "odezoo", types.SimpleNamespace(__name__="odezoo"))
    return fake


def _physics(*argv: str) -> dict:
    return biv.physics(biv.parse_args(list(argv)))


#: The options that define the physics; every other option must be in ``NOT_PHYSICS``.
PHYSICS_OPTIONS = {"tref", "scheme", "dt_mech", "ep_mode", "ep_refine"}


def test_every_option_is_physics_or_not():
    """Each option ``parse_args`` defines is either one of :data:`PHYSICS_OPTIONS`, and
    in the physics, or named in ``NOT_PHYSICS``, and not in them. ``physics`` keeps every
    option ``NOT_PHYSICS`` does not name, so an option added without a decision lands in
    the hash, where it would refuse restarts: this test fails until it is placed here or
    in ``NOT_PHYSICS``."""
    options = set(vars(biv.parse_args([])))
    physics = _physics()
    not_physics = set(biv.NOT_PHYSICS)

    assert not_physics <= options, f"NOT_PHYSICS names no option: {sorted(not_physics - options)}"
    assert not (not_physics & set(physics)), sorted(not_physics & set(physics))
    assert options & set(physics) == PHYSICS_OPTIONS, (
        f"options in the physics: {sorted(options & set(physics))}; an output option belongs "
        "in NOT_PHYSICS, a physics option in PHYSICS_OPTIONS"
    )
    unplaced = options - not_physics - PHYSICS_OPTIONS
    assert not unplaced, f"options neither physics nor in NOT_PHYSICS: {sorted(unplaced)}"


@pytest.mark.parametrize(
    "argv",
    [
        ("--tref", "5"),
        ("--scheme", "stabilized"),
        ("--dt-mech", "1"),
        ("--ep", "re-"),
        ("--ep", "synchronous"),
    ],
    ids=lambda argv: argv[0],
)
def test_physics_options_change_the_hash(argv):
    # The value given is not the default, or the comparison would be vacuous.
    assert biv.parse_args(list(argv)) != biv.parse_args([])
    assert physics_hash(_physics(*argv)) != physics_hash(_physics())


@pytest.mark.parametrize(
    "argv",
    [
        ("--t-end", "4"),
        ("--save-every", "4"),
        ("--save-every-ep", "2"),
        ("--checkpoint-every", "10"),
        ("--outdir", "/elsewhere"),
        ("--snapshot-every", "2"),
    ],
    ids=lambda argv: argv[0],
)
def test_output_options_leave_the_hash(argv):
    assert physics_hash(_physics(*argv)) == physics_hash(_physics())


def test_physics_holds_the_material_pulse_is_given():
    """The material in the physics is :func:`material_parameters` (what
    ``cardiac_model`` passes to pulse) in SI base units."""
    material = _physics()["mechanics"]["material"]
    expected = {
        model: {name: float(value.to_base_units()) for name, value in values.items()}
        for model, values in biv.material_parameters().items()
    }
    assert {key: value for key, value in material.items() if key != "units"} == expected
    assert material["HolzapfelOgden"]["a"] == 2280.0  # Pa
    assert material["Viscous"]["eta"] == 100.0  # Pa s


def test_circuit_period_goes_in_before_flattening():
    """The circuit's ``RR`` is the beat's period: the heart rate is set before
    ``flat_ode_parameters`` derives ``RR`` from it (Regazzoni's default ``RR`` is
    0.8 s, which overriding the flat ``HR`` afterwards would leave)."""
    parameters = _physics()["circulation"]["parameters"]
    assert parameters["RR"] == biv.PERIOD / 1000.0
    assert biv.circuit_parameters(500.0)["RR"] == 0.5


#: End-diastolic volumes (m^3) of the order of the BiV's.
EDV = {"LV": 123.49e-6, "RV": 97.40e-6}
#: A mesh digest (:func:`main.mesh_digest`) for the fingerprint tests
MESH = "0" * 64


def test_physics_records_how_pulse_unloads():
    """:data:`UNLOADING` is in the physics, so a checkpoint written under a pulse that
    measured the cavities from the origin, or prestressed with the fibres as the
    reference's, is refused."""
    assert _physics()["initial_state"]["unloading"] == biv.UNLOADING


def test_operating_point_fingerprint_survives_the_resolved_settings(tmp_path):
    """``main`` fingerprints the operating point from :func:`settings`, ``post.py`` from
    ``config.resolved.toml``: the TOML's round trip must not change it."""
    from simcardemsx.results import read_resolved_settings, write_resolved_settings

    run_settings = biv.settings(biv.parse_args([]))
    write_resolved_settings(tmp_path / "config.resolved.toml", run_settings)
    read_back = read_resolved_settings(tmp_path / "config.resolved.toml")
    assert biv.operating_point_fingerprint(EDV, read_back, MESH) == biv.operating_point_fingerprint(
        EDV,
        run_settings,
        MESH,
    )


def test_operating_point_fingerprint_moves_with_its_inputs(monkeypatch):
    """The end-diastolic volumes, the mesh, :data:`UNLOADING` and the material move the
    fingerprint; ``--tref``, which neither the circuit alone nor the passive prestress
    reads, does not, so the ``Tref`` sweep shares one operating point."""
    run_settings = biv.settings(biv.parse_args([]))
    fingerprint = biv.operating_point_fingerprint(EDV, run_settings, MESH)
    assert (
        biv.operating_point_fingerprint({**EDV, "LV": 108.9e-6}, run_settings, MESH) != fingerprint
    )
    assert (
        biv.operating_point_fingerprint(EDV, biv.settings(biv.parse_args(["--tref", "6"])), MESH)
        == fingerprint
    )

    stiffer = copy.deepcopy(run_settings)
    stiffer["mechanics"]["material"]["HolzapfelOgden"]["a_f"] *= 2
    assert biv.operating_point_fingerprint(EDV, stiffer, MESH) != fingerprint

    assert biv.operating_point_fingerprint(EDV, run_settings, "1" * 64) != fingerprint

    monkeypatch.setattr(biv, "UNLOADING", {**biv.UNLOADING, "fibres": "as the reference's"})
    assert (
        biv.operating_point_fingerprint(EDV, biv.settings(biv.parse_args([])), MESH) != fingerprint
    )


def test_mesh_digest_sees_a_turned_mesh():
    """The same coordinates give the same digest, whatever the local order of the nodes;
    the mesh turned half a revolution about z, as cardiac-geometriesx 0.25.0's ``rotate``
    turned the BiV, has the same volumes but another digest, and so does a shift of
    1e-6 m."""
    from mpi4py import MPI

    import dolfinx

    def box():
        return dolfinx.mesh.create_box(
            MPI.COMM_WORLD,
            [np.array([0.0, 0.0, 0.0]), np.array([0.03, 0.02, 0.01])],
            [3, 2, 1],
        )

    mesh = box()
    digest = biv.mesh_digest(mesh)
    assert biv.mesh_digest(box()) == digest

    turned = box()
    turned.geometry.x[:, :2] *= -1.0
    assert biv.mesh_digest(turned) != digest

    shifted = box()
    shifted.geometry.x[:, 0] += 1e-6
    assert biv.mesh_digest(shifted) != digest


@pytest.mark.parametrize("suffix", ["", "_ENDO"])
def test_the_chambers_are_lv_and_rv_whatever_the_atlas_calls_them(tmp_path, suffix):
    """ukb-atlas 2 marks the endocardia ``LV_ENDO``/``RV_ENDO``, before that ``LV``/``RV``.
    The example looks up the latter, which also name the cavities, so a mesh of either is
    read with them."""
    from mpi4py import MPI

    import dolfinx

    import cardiac_geometries

    settings = biv.model_settings()
    mesh = dolfinx.mesh.create_unit_cube(MPI.COMM_WORLD, 2, 2, 2)
    boundary = dolfinx.mesh.locate_entities_boundary(mesh, 2, lambda x: np.full(x.shape[1], True))
    x, y, _ = dolfinx.mesh.compute_midpoints(mesh, 2, boundary).T
    tags = np.select([np.isclose(x, 1), np.isclose(x, 0), np.isclose(y, 0)], [4, 1, 2], 3)
    space = settings["geometry"]["fibres"]["space"]
    V = cardiac_geometries.utils.space_from_string(space, mesh, dim=3)
    fibres = {name: dolfinx.fem.Function(V) for name in ("f0", "s0", "n0")}
    for axis, fibre in enumerate(fibres.values()):
        fibre.x.array[axis::3] = 1.0
    others = {"EPI": (3, 2), "BASE": (4, 2)}
    cardiac_geometries.geometry.save_geometry(
        path=tmp_path / "geometry.h5",
        mesh=mesh,
        ffun=dolfinx.mesh.meshtags(mesh, 2, boundary, tags.astype(np.int32)),
        markers={f"LV{suffix}": (1, 2), f"RV{suffix}": (2, 2), **others},
        **fibres,
        unit="mm",
    )

    geo, geometry = biv.load_geometry(tmp_path, MPI.COMM_WORLD, settings)

    expected = {"LV": (1, 2), "RV": (2, 2), **others}
    for markers in (geo.markers, geometry.markers):
        assert {name: tuple(marker) for name, marker in markers.items()} == expected


def test_a_stale_operating_point_is_discarded(tmp_path):
    """A cache without the record (one written by pulse 0.11.1, say) or with another
    fingerprint loses the circuit's state, its standalone output and the prestress, and
    nothing else; one with the run's fingerprint is kept."""

    def populate():
        (tmp_path / "circ_state.json").write_text("{}")
        (tmp_path / biv.PRESTRESS_FILE).write_bytes(b"not read")
        (tmp_path / "regazzoni_standalone").mkdir(exist_ok=True)
        (tmp_path / "steady_states").mkdir(exist_ok=True)

    populate()
    assert biv.discard_stale_operating_point(tmp_path, "run")
    assert [path.name for path in tmp_path.iterdir()] == ["steady_states"]

    populate()
    biv.write_operating_point(tmp_path, "run")
    assert not biv.discard_stale_operating_point(tmp_path, "run")
    assert (tmp_path / biv.PRESTRESS_FILE).exists()

    assert biv.discard_stale_operating_point(tmp_path, "another run")
    assert [path.name for path in tmp_path.iterdir()] == ["steady_states"]
    # Nothing left to discard.
    assert not biv.discard_stale_operating_point(tmp_path, "another run")


def test_post_refuses_an_operating_point_that_is_not_the_runs(tmp_path):
    """``post.py`` never recomputes the cache, so it refuses one without the record or
    with another fingerprint, which ``post.main`` turns into ``SystemExit``."""
    with pytest.raises(FileNotFoundError, match=biv.OPERATING_POINT_FILE):
        biv.check_operating_point(tmp_path, "run")
    biv.write_operating_point(tmp_path, "run")
    biv.check_operating_point(tmp_path, "run")
    with pytest.raises(ValueError, match="other inputs"):
        biv.check_operating_point(tmp_path, "another run")


def test_log_volumes_are_closed_by_the_lid_not_measured_from_the_origin():
    """``log.csv``'s cavity volumes (:func:`cavity_volume_forms`) are pulse's volumes of
    the cavities it couples, closed by a flat lid. Here a unit box open at its top, at
    z = 2: closed by the lid its volume is 1, measured from the origin 1/3 (the
    deprecated ``volume_form`` without a marker, which the log used under pulse 0.11.1's
    convention)."""
    from mpi4py import MPI

    import dolfinx
    import pulse

    mesh = dolfinx.mesh.create_unit_cube(MPI.COMM_WORLD, 2, 2, 2)
    mesh.geometry.x[:, 2] += 1.0
    # Every boundary facet but the top's (a facet is the top's if its midpoint is).
    boundary = dolfinx.mesh.locate_entities_boundary(mesh, 2, lambda x: np.full(x.shape[1], True))
    midpoints = dolfinx.mesh.compute_midpoints(mesh, 2, boundary)
    facets = boundary[~np.isclose(midpoints[:, 2], 2.0)]
    facet_tags = dolfinx.mesh.meshtags(mesh, 2, facets, np.full(len(facets), 1, dtype=np.int32))
    geometry = pulse.HeartGeometry(
        mesh=mesh,
        facet_tags=facet_tags,
        markers={"LV": (1, 2), "RV": (1, 2)},
    )
    u = dolfinx.fem.Function(dolfinx.fem.functionspace(mesh, ("P", 1, (3,))))
    # A rigid translation in the lid's plane, which no cavity volume may see.
    u.interpolate(lambda x: np.vstack([np.full(x.shape[1], 0.1), np.zeros((2, x.shape[1]))]))
    for c, form in biv.cavity_volume_forms(geometry, u).items():
        volume = dolfinx.fem.assemble_scalar(form)
        assert volume == pytest.approx(geometry.volume(c, u=u), rel=1e-12)
        assert abs(volume) == pytest.approx(1.0, rel=1e-12)


@pytest.fixture
def no_build(monkeypatch):
    """Replace the builders main reaches first with ones that fail if called."""

    def fail(*args, **kwargs):
        raise AssertionError("main built something before refusing the run")

    for name in ("load_ode_modules", "generate_mesh", "load_geometry"):
        monkeypatch.setattr(biv, name, fail)


def test_refuses_a_save_interval_off_the_step_before_building(tmp_path, no_build):
    """``--save-every 3`` with the default 2 ms step is refused, naming the option,
    before anything is built or written."""
    outdir = tmp_path / "out"
    outdir.mkdir()
    with pytest.raises(SystemExit) as refusal:
        biv.main(["--t-end", "4", "--save-every", "3", "--outdir", str(outdir)])
    assert "--save-every" in str(refusal.value)
    assert list(outdir.iterdir()) == []


def test_refuses_a_restart_without_a_checkpoint_before_building(
    tmp_path,
    no_build,
    monkeypatch,
):
    """``--restart`` into a folder with no checkpoint is refused before anything is
    built or written."""
    # The EP's own refusals (no cached EP mesh and no ldrb, no compiler) come first and
    # have their own tests; without the BiV cache, as in CI, they would answer here.
    monkeypatch.setattr(biv, "ep_refusal", lambda args, recipe: None)
    with pytest.raises(SystemExit) as refusal:
        biv.main(["--t-end", "4", "--restart", "--outdir", str(tmp_path)])
    assert "No checkpoint to restart from" in str(refusal.value)
    assert list(tmp_path.iterdir()) == []


def test_physics_holds_the_composed_cell_model(tmp_path, monkeypatch):
    """The physics hold the composed zeta split's settings and its ``.ode`` by name and
    sha256, whatever its path (a stand-in file here, so no network)."""
    fake = tmp_path / "torord_land_zeta.ode"
    fake.write_text("# stand-in\n")
    monkeypatch.setattr(composed, "torord_land", lambda split: fake)
    physics = _physics()
    assert physics["cell_model"] == composed.cell_model_settings("zeta")
    assert physics["odefile"] == {
        "name": "torord_land_zeta.ode",
        "sha256": hashlib.sha256(fake.read_bytes()).hexdigest(),
    }


def test_tref_scales_the_land_calibration():
    parameters = biv.land_parameters(3.0)
    assert parameters["Tref"] == 3 * composed.LAND_CALIBRATION["Tref"]
    others = {key: value for key, value in parameters.items() if key != "Tref"}
    assert others == {k: v for k, v in composed.LAND_CALIBRATION.items() if k != "Tref"}


def test_refuses_to_run_without_odezoo_before_building(tmp_path, no_build, monkeypatch):
    """A first run without odezoo ends with the install note before anything is built
    or written (Review Focus 3)."""
    monkeypatch.setattr(composed, "odezoo", None)
    outdir = tmp_path / "out"
    outdir.mkdir()
    with pytest.raises(SystemExit, match="odezoo"):
        biv.main(["--t-end", "4", "--outdir", str(outdir)])
    assert list(outdir.iterdir()) == []


def test_valve_open_intervals():
    """Runs of rows with ``p > p_out``, the volume ejected measured from the row before
    each run to its last row (from the first row if the run starts there)."""
    t = np.array([0.0, 2.0, 4.0, 6.0, 8.0, 10.0])
    V = np.array([100.0, 99.0, 90.0, 80.0, 80.0, 75.0])
    p = np.array([90.0, 50.0, 90.0, 85.0, 40.0, 95.0])
    p_out = np.full_like(t, 80.0)

    assert post.valve_open_intervals(t, V, p, p_out) == [
        {"first_open_ms": 0.0, "last_open_ms": 0.0, "open_at_end": False, "ejected_mL": 0.0},
        {"first_open_ms": 4.0, "last_open_ms": 6.0, "open_at_end": False, "ejected_mL": 19.0},
        {"first_open_ms": 10.0, "last_open_ms": 10.0, "open_at_end": True, "ejected_mL": 5.0},
    ]
    assert post.valve_open_intervals(t, V, np.zeros_like(t), p_out) == []


def test_summarise_synthetic_columns():
    t = np.array([0.0, 2.0, 4.0, 6.0, 8.0])
    columns = {
        "t_ms": t,
        "V_LV_mL": np.array([100.0, 100.0, 90.0, 80.0, 80.0]),
        "p_LV_mmHg": np.array([10.0, 50.0, 90.0, 85.0, 40.0]),
        "circuit_p_AR_SYS": np.full_like(t, 80.0),
        "V_RV_mL": np.array([70.0, 71.0, 72.0, 71.0, 70.0]),
        "p_RV_mmHg": np.array([4.0, 6.0, 8.0, 6.0, 4.0]),
        "circuit_p_AR_PUL": np.full_like(t, 15.0),
        "conservation_drift": np.array([0.0, 1e-16, 3e-16, 2e-16, 1e-16]),
        "Ta_mean_kPa": np.array([0.0, 1.0, 5.0, 3.0, 2.0]),
        "newton_iterations": np.array([0.0, 3.0, 2.0, 4.0, 3.0]),
    }
    summary = post.summarise(columns, failed_at=8.5)

    lv, rv = summary["LV"], summary["RV"]
    assert (lv["EDV_mL"], lv["ESV_mL"], lv["V_range_mL"]) == (100.0, 80.0, 20.0)
    assert lv["V_range_fraction"] == 0.2
    assert (lv["peak_p_mmHg"], lv["t_peak_p_ms"]) == (90.0, 4.0)
    assert lv["outflow_valve_open"] == [
        {"first_open_ms": 4.0, "last_open_ms": 6.0, "open_at_end": False, "ejected_mL": 20.0},
    ]
    assert lv["ejects"] is True
    assert rv["outflow_valve_open"] == []
    assert rv["ejects"] is False
    assert (rv["EDV_mL"], rv["ESV_mL"]) == (72.0, 70.0)
    assert summary["max_conservation_drift"] == 3e-16
    # The row at t = 0 has no solve behind it and is left out of the counts.
    assert summary["newton_iterations"] == {
        "steps": 4,
        "min": 2,
        "mean": 3.0,
        "max": 4,
        "failed_at_ms": 8.5,
    }
    assert summary["peak_Ta_mean_kPa"] == 5.0


def test_eikonal_settings_are_physics():
    """The eikonal's velocities, sources and foot are in the physics, so a change to
    them refuses a restart; CV_F sets the other two."""
    eikonal = _physics()["ep"]["eikonal"]
    assert eikonal["cv_m_per_s"]["fibre"] == biv.CV_F
    assert eikonal["cv_m_per_s"]["sheet"] == pytest.approx(2 * biv.CV_F / 3)
    assert eikonal["cv_m_per_s"]["normal"] == pytest.approx(biv.CV_F / 3)
    assert eikonal["sources"] == ["LV", "RV"]
    assert eikonal["period_ms"] == biv.PERIOD
    assert eikonal["foot"]


def test_durrer_is_the_default_and_physics():
    import inspect

    from beat.activation_sequence import DURRER_ROOT_SITES, EndocardialActivation

    assert biv.EP_MODES == ("durrer", "synchronous", "re+", "re-")
    assert biv.parse_args([]).ep_mode == "durrer"
    assert physics_hash(_physics("--ep", "synchronous")) != physics_hash(_physics())
    durrer = _physics()["ep"]["durrer"]
    assert set(durrer["root_sites"]) == set(DURRER_ROOT_SITES)
    site = durrer["root_sites"]["RV septal"]
    assert site == {"surface": "RV", "height": 0.5, "position": "septal", "delay": 5.0}
    assert durrer["endocardial_cv_mm_per_ms"] == 0.895  # Wang et al. 2021
    assert durrer["max_height"] == 0.85
    assert durrer["anterior_point"] == "centroid of PV_ED.stl"
    parameters = inspect.signature(EndocardialActivation.stimulus).parameters
    assert durrer["stimulus"] == {
        "amplitude": parameters["amplitude"].default,
        "duration": parameters["duration"].default,
    }
    json.dumps(durrer)  # plain values


def test_durrer_zeroes_the_cellular_stimulus():
    values = biv.ep_parameter_values({}, biv.model_settings(), "durrer")
    assert values["i_Stim_Amplitude"] == 0.0
    assert "i_Stim_Amplitude" not in biv.ep_parameter_values(
        {},
        biv.model_settings(),
        "synchronous",
    )


def test_durrer_starts_cover_every_beat():
    """Review Focus 5: one stimulus per beat started before t_end."""
    assert biv.durrer_starts(2500, 1000) == [0, 1000, 2000]
    assert biv.durrer_starts(1000, 1000) == [0]
    assert biv.durrer_starts(1001, 1000) == [0, 1000]
    assert biv.durrer_starts(60, 1000) == [0]


def test_pv_point_reads_an_ascii_stl(tmp_path):
    """Area-weighted centroid of the triangles, rotated by R about the origin, in m."""
    triangles = [
        ((0, 0, 0), (2, 0, 0), (0, 2, 0)),  # area 2, centroid (2/3, 2/3, 0)
        ((0, 0, 4), (6, 0, 4), (0, 6, 4)),  # area 18, centroid (2, 2, 4)
    ]
    lines = ["solid pv"]
    for tri in triangles:
        lines += ["facet normal 0 0 1", " outer loop"]
        lines += [f"  vertex {x} {y} {z}" for x, y, z in tri]
        lines += [" endloop", "endfacet"]
    lines.append("endsolid pv")
    (tmp_path / "PV_ED.stl").write_text("\n".join(lines))
    R = [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]

    centroid = (2 * np.array([2 / 3, 2 / 3, 0]) + 18 * np.array([2, 2, 4])) / 20
    expected = np.array(R) @ centroid * 1e-3
    np.testing.assert_allclose(biv.pv_point(tmp_path, np.array(R)), expected, rtol=1e-12)


@pytest.mark.parametrize("stored", [True, False])
def test_the_recorded_rotation_is_from_the_atlas_frame(stored):
    """The cached mesh may already be rotated, and cardiac-geometriesx records only its last
    rotation. Another version of it turned the cached mesh half a revolution when it was
    read, and the pulmonary valve, placed by the first rotation alone, reversed the anterior
    direction of Durrer's activation."""
    first = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    second = np.diag([-1.0, 1.0, -1.0])

    class Geometry:
        info = {"rotation_matrix": first.tolist()} if stored else {}

        def rotate(self, target_normal, base_marker):
            assert (target_normal, base_marker) == ([1.0, 0.0, 0.0], "BASE")
            self.info["rotation_matrix"] = second.tolist()
            return self

    geo = biv.rotate_base_normal(Geometry(), [1.0, 0.0, 0.0])
    expected = second @ first if stored else second
    np.testing.assert_array_equal(geo.info["rotation_matrix"], expected)


def test_pv_point_refuses_a_missing_or_binary_stl(tmp_path):
    with pytest.raises(FileNotFoundError, match="PV_ED.stl is missing"):
        biv.pv_point(tmp_path, np.eye(3))
    # a binary STL: an 80-byte header, the triangle count and one 50-byte triangle
    (tmp_path / "PV_ED.stl").write_bytes(b"\xff" * 80 + (1).to_bytes(4, "little") + b"\x80" * 50)
    with pytest.raises(ValueError, match="binary STL"):
        biv.pv_point(tmp_path, np.eye(3))


def _post_run(tmp_path, settings):
    """A run folder holding only ``config.resolved.toml``, with ``settings``."""
    from simcardemsx.results import write_resolved_settings

    folder = tmp_path / "run"
    folder.mkdir()
    write_resolved_settings(folder / "config.resolved.toml", settings)
    return folder


def test_post_refuses_a_run_from_before_the_ep_mesh(tmp_path, monkeypatch):
    """A run whose settings have no ``ep_refine`` ends post.py with the reason, before the
    mesh is read."""

    def fail(*args, **kwargs):
        raise AssertionError("post.py read the mesh")

    monkeypatch.setattr(post, "reference_geometry", fail)
    folder = _post_run(tmp_path, {"tref": 3.0})
    with pytest.raises(SystemExit, match="no ep_refine"):
        post.main(["--output-dir", str(folder)])


@pytest.mark.parametrize("stl", ["missing", "binary"])
def test_post_refuses_a_missing_or_binary_pv_stl(tmp_path, monkeypatch, stl):
    """post.py ends with the reason, not a traceback, when ``PV_ED.stl`` is missing or
    binary (the meshes and conductivities stubbed)."""
    monkeypatch.setattr(post, "reference_geometry", lambda settings: (None, None, None))
    monkeypatch.setattr(post, "read_ep", lambda settings, parent: None)
    monkeypatch.setattr(post, "run_conductivities", lambda settings, ep_mesh: {})
    geodir = tmp_path / "geodir"
    geodir.mkdir()
    if stl == "binary":
        (geodir / "PV_ED.stl").write_bytes(b"\xff" * 84 + b"\x80" * 50)
    monkeypatch.setattr(biv, "GEODIR", geodir)
    folder = _post_run(tmp_path, {"ep_refine": 2})
    with pytest.raises(SystemExit, match="PV_ED.stl"):
        post.main(["--output-dir", str(folder)])


def test_post_takes_the_run_conductivities(tmp_path, monkeypatch):
    """The ECG's conductivities are the run's own (``summary.json``'s ``ep_mesh``); the
    shared calibration cache is read only for a run that wrote no summary, and neither
    is ``FileNotFoundError``."""
    monkeypatch.setattr(biv, "GEODIR", tmp_path / "geodir")
    settings = {"ep_refine": 2}
    own = {"g_il": 1.0, "chi": 2.0}
    assert post.run_conductivities(settings, {"conductivities": own, "nodes": 3}) == own
    with pytest.raises(FileNotFoundError, match="calibration.json"):
        post.run_conductivities(settings, {"nodes": 3})
    cached = {"g_il": 5.0, "chi": 2.0}
    folder = biv.ep_mesh_folder(2)
    folder.mkdir(parents=True)
    (folder / biv.CALIBRATION_FILE).write_text(json.dumps({"conductivities": cached}))
    assert post.run_conductivities(settings, None) == cached
    assert post.run_conductivities(settings, {"conductivities": own}) == own


def test_summarise_reports_activation_time():
    t = np.array([0.0, 2.0, 4.0])
    columns = {
        "t_ms": t,
        "V_LV_mL": np.array([100.0, 90.0, 80.0]),
        "p_LV_mmHg": np.array([10.0, 50.0, 90.0]),
        "circuit_p_AR_SYS": np.full_like(t, 80.0),
        "V_RV_mL": np.array([70.0, 71.0, 72.0]),
        "p_RV_mmHg": np.array([4.0, 6.0, 8.0]),
        "circuit_p_AR_PUL": np.full_like(t, 15.0),
        "conservation_drift": np.zeros_like(t),
        "Ta_mean_kPa": np.array([0.0, 1.0, 5.0]),
        "newton_iterations": np.array([0.0, 3.0, 2.0]),
    }
    reaction_eikonal = post.summarise(columns, None, ep="re-", t_a=np.array([5.0, 84.5, 17.0]))
    assert reaction_eikonal["ep"] == "re-"
    assert reaction_eikonal["total_activation_ms"] == 79.5
    synchronous = post.summarise(columns, None, ep="synchronous")
    assert synchronous["ep"] == "synchronous"
    assert "total_activation_ms" not in synchronous
    assert "median_activation_ms" not in synchronous


def test_the_pulled_back_conductivity_is_physics():
    physics = _physics()
    assert physics["ep"]["conductivity"] == "pulled_back"
    without = copy.deepcopy(physics)
    del without["ep"]["conductivity"]
    assert physics_hash(without) != physics_hash(physics)


def test_physics_records_the_ep_numerics():
    ep = _physics()["ep"]
    assert ep["cell_scheme"] == "conservative_rush_larsen_2"
    assert ep["splitting"] == "strang"
    assert "theta" not in ep


def test_ep_refine_is_physics():
    assert biv.parse_args([]).ep_refine == 2
    assert physics_hash(_physics("--ep-refine", "1")) != physics_hash(_physics())
    with pytest.raises(SystemExit):
        biv.parse_args(["--ep-refine", "-1"])


def test_physics_records_the_ep_mesh_and_calibration():
    """The EP mesh's recipe, the calibration's and the steady state's are in the physics;
    the conductivities are not, since they are the calibration's result."""
    ep = biv.model_settings()["ep"]
    assert ep["mesh"]["refine_option"] == "parent_cell_and_facet"
    assert ep["mesh"]["fibres"]["space"] == "DG_0"
    assert ep["mesh"]["layers"] == {"endo_size": 0.3, "epi_size": 0.3}
    assert ep["calibration"]["targets_mm_per_ms"] == {
        "longitudinal": 0.67,
        "transverse": 0.3,
        "normal": 0.17,
    }
    assert ep["calibration"]["start"] == "Niederer"
    assert ep["calibration"]["rtol"] == 0.02
    assert ep["steady_state"]["beats"] == 200
    assert ep["steady_state"]["bcl_ms"] == 1000.0
    assert ep["steady_state"]["dt_ms"] == 0.05
    assert "conductivities_S_per_m" not in ep


def test_refuses_without_ldrb_and_no_cache_before_building(
    tmp_path,
    no_build,
    monkeypatch,
):
    """A first run at a refinement level with no cached EP mesh needs ldrb to build it;
    without it the run ends with the install note, naming numba, before anything is built
    or written (Review Focus 3)."""
    monkeypatch.setattr(biv, "GEODIR", tmp_path / "geodir")
    monkeypatch.setitem(sys.modules, "ldrb", None)  # import ldrb raises ImportError
    outdir = tmp_path / "out"
    outdir.mkdir()
    with pytest.raises(SystemExit, match="numba"):
        biv.main(["--t-end", "4", "--outdir", str(outdir)])
    assert list(outdir.iterdir()) == []
    assert not (tmp_path / "geodir").exists()


def _write_ep_mesh_json(folder, levels, **metadata):
    """An EP mesh cache's JSON alone, recording ``metadata`` over the run's recipe."""
    recipe = biv.model_settings()["ep"]["mesh"]
    folder.mkdir(parents=True)
    stored = {
        "levels": levels,
        "ldrb_angles": dict(recipe["fibres"]["ldrb_angles"]),
        "layer_sizes": [recipe["layers"]["endo_size"], recipe["layers"]["epi_size"]],
        **metadata,
    }
    (folder / biv.ep_mesh.METADATA_FILE).write_text(
        json.dumps({"markers": {}, "metadata": stored}),
    )


@pytest.mark.parametrize(
    "change, named",
    [
        ({"ldrb_angles": {**biv.LDRB_ANGLES, "alpha_endo_lv": 50.0}}, "alpha_endo_lv"),
        ({"layer_sizes": [0.25, 0.3]}, "layer_sizes"),
    ],
    ids=["angle", "layer"],
)
def test_refuses_an_ep_mesh_of_another_recipe_before_building(
    tmp_path,
    no_build,
    monkeypatch,
    change,
    named,
):
    """A cached EP mesh whose recorded LDRB angles or layer sizes are not the run's ends
    the run, naming the setting and the folder to delete, before anything is built or
    written: the physics hash would hold the new recipe while the run used the old mesh."""
    monkeypatch.setattr(biv, "GEODIR", tmp_path / "geodir")
    _write_ep_mesh_json(biv.ep_mesh_folder(2), 2, **change)
    outdir = tmp_path / "out"
    outdir.mkdir()
    with pytest.raises(SystemExit, match=f"another recipe.*{named}") as refusal:
        biv.main(["--t-end", "4", "--outdir", str(outdir)])
    assert f"Delete {biv.ep_mesh_folder(2)}" in str(refusal.value)
    assert list(outdir.iterdir()) == []


def test_load_ep_mesh_refuses_a_cache_not_nested_in_the_mechanics_mesh(tmp_path, monkeypatch):
    """A cached EP mesh is read back only if every vertex of the unloaded mechanics mesh
    is one of its vertices: after another prestress (a shifted mesh here) the run ends,
    naming the folder to delete."""
    from mpi4py import MPI

    import dolfinx

    monkeypatch.setattr(biv, "GEODIR", tmp_path / "geodir")
    recipe = biv.model_settings()["ep"]["mesh"]
    ep = _cube_ep_mesh()
    ep = dataclasses.replace(
        ep,
        metadata={
            "levels": 0,
            "ldrb_angles": dict(recipe["fibres"]["ldrb_angles"]),
            "layer_sizes": [recipe["layers"]["endo_size"], recipe["layers"]["epi_size"]],
        },
    )
    ep.mesh.topology.create_entities(2)  # its (empty) facet tags are written
    biv.ep_mesh.write_ep_mesh(biv.ep_mesh_folder(0), ep)

    def parent(shift):
        mesh = dolfinx.mesh.create_box(
            MPI.COMM_WORLD,
            [[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]],
            [1, 1, 1],
            dolfinx.mesh.CellType.tetrahedron,
        )
        mesh.geometry.x[:, 2] += shift
        return types.SimpleNamespace(mesh=mesh)

    settings = biv.model_settings()
    back = biv.load_ep_mesh(parent(0.0), 0, MPI.COMM_WORLD, settings)
    assert back.metadata == ep.metadata
    with pytest.raises(SystemExit, match="not nested") as refusal:
        biv.load_ep_mesh(parent(1e-3), 0, MPI.COMM_WORLD, settings)
    assert f"delete {biv.ep_mesh_folder(0)}" in str(refusal.value)


def test_ep_backend_and_threads_are_not_physics():
    """The compiled and the numpy step agree to round-off, at every thread count, so
    neither option refuses a restart."""
    args = biv.parse_args([])
    assert (args.ep_backend, args.ep_threads) == ("c", 1)
    assert physics_hash(_physics("--ep-backend", "numpy")) == physics_hash(_physics())
    assert physics_hash(_physics("--ep-threads", "4")) == physics_hash(_physics())
    with pytest.raises(SystemExit):
        biv.parse_args(["--ep-threads", "0"])
    with pytest.raises(SystemExit):
        biv.parse_args(["--ep-backend", "numpy", "--ep-threads", "2"])


def test_refuses_the_c_backend_without_a_compiler_before_building(
    tmp_path,
    no_build,
    monkeypatch,
):
    """Without a C compiler the default compiled step ends the run with the reason,
    naming ``--ep-backend numpy``, before anything is built or written (Review Focus 3);
    with ``--ep-backend numpy`` the run gets past its refusals to the first builder."""
    import beat.c_backend

    def no_compiler(cc):
        raise RuntimeError(f"The C compiler {cc!r} was not found.")

    monkeypatch.setattr(beat.c_backend, "compiler_version", no_compiler)
    # The EP mesh is cached or buildable, so only the compiler can refuse.
    monkeypatch.setattr(biv, "GEODIR", tmp_path / "geodir")
    monkeypatch.setattr(biv.ep_mesh, "ldrb_missing", lambda: None)
    outdir = tmp_path / "out"
    outdir.mkdir()
    with pytest.raises(SystemExit, match="--ep-backend numpy"):
        biv.main(["--t-end", "4", "--outdir", str(outdir)])
    assert list(outdir.iterdir()) == []

    with pytest.raises(AssertionError, match="built something"):
        biv.main(["--t-end", "4", "--outdir", str(outdir), "--ep-backend", "numpy"])


def _fake_ep_module():
    """A stand-in EP module: two states, ToR-ORd's ``celltype`` and stimulus amplitude
    as parameters, and two missing variables."""
    state = {"v": 0, "cai": 1}
    parameter = {"celltype": 0, "i_Stim_Amplitude": 1}

    def init_values(defaults, index):
        def init(**values):
            out = np.array(defaults, dtype=float)
            for name, value in values.items():
                out[index[name]] = value
            return out

        return init

    return types.SimpleNamespace(
        state=state,
        parameter=parameter,
        missing={"Zs": 0, "Zw": 1},
        init_state_values=init_values([-87.0, 1e-4], state),
        init_parameter_values=init_values([0.0, -53.0], parameter),
        state_index=state.__getitem__,
    )


def _cube_ep_mesh():
    """A one-cube ``EPMesh``: cell type 0 at the nodes with x = 0 and 2 at those with
    x = 1, on a P1 space built apart from any solver's, as the EP mesh cache reads it,
    and the fibres along x."""
    from mpi4py import MPI

    import dolfinx

    mesh = dolfinx.mesh.create_box(
        MPI.COMM_WORLD,
        [[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]],
        [1, 1, 1],
        dolfinx.mesh.CellType.tetrahedron,
    )
    celltype = dolfinx.fem.Function(dolfinx.fem.functionspace(mesh, ("Lagrange", 1)))
    celltype.interpolate(lambda x: np.where(x[0] < 0.5, 0.0, 2.0))
    vector = dolfinx.fem.functionspace(mesh, ("DG", 0, (3,)))
    f0, s0, n0 = (dolfinx.fem.Function(vector) for _ in range(3))
    for i, f in enumerate((f0, s0, n0)):
        f.x.array[i::3] = 1.0
    no_tags = np.array([], dtype=np.int32)
    return biv.ep_mesh.EPMesh(
        mesh=mesh,
        facet_tags=dolfinx.mesh.meshtags(mesh, 2, no_tags, no_tags),
        cell_tags=dolfinx.mesh.meshtags(mesh, 3, no_tags, no_tags),
        markers={},
        f0=f0,
        s0=s0,
        n0=n0,
        celltype=celltype,
        metadata={},
    )


#: Each cell type's states in the tests of make_ep_solver, for _fake_ep_module.
CUBE_STATES = {0: np.array([-88.0, 1e-4]), 2: np.array([-86.0, 2e-4])}


def _cube_ep_solver(ep, module, **kwargs):
    from beat.conductivities import default_conductivities

    conductivities = {
        name: float(value.to_base_units().magnitude)
        for name, value in default_conductivities("Niederer").items()
    }
    return biv.make_ep_solver(
        module,
        ep,
        conductivities,
        biv.model_settings(),
        "synchronous",
        fun=lambda *args, **kwargs: None,
        states=biv.node_columns(CUBE_STATES, ep.celltype.x.array),
        parameters=biv.node_columns(
            {t: module.init_parameter_values(celltype=t) for t in CUBE_STATES},
            ep.celltype.x.array,
        ),
        **kwargs,
    )


def test_make_ep_solver_columns_follow_the_cell_type():
    """Each EP node's column of the ODE solver's states and parameters is its own cell
    type's, matched by the node's coordinates, although the cell types live on a P1 space
    built apart from the solver's."""
    module = _fake_ep_module()
    solver, conductivity = _cube_ep_solver(_cube_ep_mesh(), module)
    assert isinstance(conductivity, PulledBackConductivity)

    ode = solver.ode
    x = ode.v_ode.function_space.tabulate_dof_coordinates()
    expected = np.where(x[:, 0] < 0.5, 0, 2)
    assert set(expected) == {0, 2}
    for point, t in enumerate(expected):
        np.testing.assert_array_equal(ode.values[:, point], CUBE_STATES[t])
        assert ode.parameters[module.parameter["celltype"], point] == t
    assert ode.missing_variables.shape == (2, x.shape[0])
    with pytest.raises(KeyError, match="1"):
        biv.node_columns(CUBE_STATES, np.array([0.0, 1.0, 2.0]))


def test_make_ep_solver_stimulates_from_each_start():
    """With an activation, the PDE's stimulus is its stimulus from each start, on the
    PDE's own clock, at EP's step and with chi; without one, it has none."""
    import beat.stimulation
    import ufl

    ep = _cube_ep_mesh()
    calls = []

    class Activation:
        def stimulus(self, time, dt, *, start, chi):
            calls.append((time, dt, start, chi))
            return beat.stimulation.Stimulus(expr=ufl.zero(), dZ=ufl.dx(domain=ep.mesh))

    solver, _ = _cube_ep_solver(ep, _fake_ep_module(), activation=Activation(), starts_ms=(0, 1000))

    assert [start for _, _, start, _ in calls] == [0, 1000]
    assert all(time is solver.pde.time for time, *_ in calls)
    assert {dt for _, dt, _, _ in calls} == {biv.DT_EP}
    assert {str(chi) for *_, chi in calls} == {"140.0 / millimeter"}
    calls.clear()
    _cube_ep_solver(ep, _fake_ep_module())
    assert calls == []


def test_mechanics_states_must_start_at_their_defaults():
    """``GeneratedActivation`` starts from the mechanics half's defaults, so a steady
    state whose mechanics states differ from them by more than 1e-8 is refused, naming
    the state and the cell type."""
    full = types.SimpleNamespace(state={"v": 0, "Zs": 1, "Zw": 2})
    mechanics = types.SimpleNamespace(
        state={"Zs": 0, "Zw": 1},
        init_state_values=lambda: np.zeros(2),
    )
    biv.check_mechanics_at_rest({0: np.array([-88.0, 0.0, 5e-9])}, full, mechanics)
    with pytest.raises(ValueError, match="mid.*Zw"):
        biv.check_mechanics_at_rest(
            {0: np.array([-88.0, 0.0, 0.0]), 2: np.array([-88.0, 0.0, 1e-6])},
            full,
            mechanics,
        )


def test_log_has_the_transfer_columns():
    names = ["S", "W", "Zs", "Zw", "lmbda"]
    fields = biv.log_fields(["V_LA"], names)
    columns = [f"{n}_mean_{side}" for n in names for side in ("ep", "mech")]
    assert [c for c in fields if c in columns] == columns
    assert fields.index("Ta_mean_kPa") < fields.index(columns[0])
    assert fields.index(columns[-1]) < fields.index("newton_iterations")


def _columns(p_lv, p_rv):
    t = np.array([0.0, 2.0, 4.0, 6.0, 8.0])
    return {
        "t_ms": t,
        "V_LV_mL": np.array([100.0, 100.0, 90.0, 80.0, 80.0]),
        "p_LV_mmHg": np.asarray(p_lv, dtype=float),
        "circuit_p_AR_SYS": np.full_like(t, 80.0),
        "V_RV_mL": np.array([70.0, 71.0, 72.0, 71.0, 70.0]),
        "p_RV_mmHg": np.asarray(p_rv, dtype=float),
        "circuit_p_AR_PUL": np.full_like(t, 15.0),
        "conservation_drift": np.zeros_like(t),
        "Ta_mean_kPa": np.array([0.0, 0.25, 5.0, 3.0, 2.0]),
        "newton_iterations": np.array([0.0, 3.0, 2.0, 4.0, 3.0]),
    }


def test_reinflation_error():
    x_ed = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    x_unloaded = np.array([[0.1, 0.0, 0.0], [0.9, 0.0, 0.0]])
    # Row 0 lands at 0.0, row 1 at 1.0015: 1.5 mm off.
    u = np.array([[-0.1, 0.0, 0.0], [0.1, 0.0, 0.0015]])
    assert post.reinflation_error_mm(x_ed, x_unloaded, u) == pytest.approx(
        1.5,
        rel=1e-12,
    )


def test_summarise_reports_margins_rest_tension_and_unloading():
    columns = _columns([10.0, 50.0, 90.0, 85.0, 40.0], [4.0, 6.0, 8.0, 6.0, 4.0])
    unloading = {"reinflation_error_mm": 1.5}
    ep_mesh = {"nodes": 10}
    summary = post.summarise(columns, None, unloading=unloading, ep_mesh=ep_mesh)
    assert summary["LV"]["outflow_margin_mmHg"] == 10.0
    assert summary["RV"]["outflow_margin_mmHg"] == -7.0
    assert summary["Ta_mean_rest_kPa"] == 0.25
    assert summary["unloading"] == unloading
    assert summary["ep_mesh"] == ep_mesh
    bare = post.summarise(columns, None)
    assert "unloading" not in bare
    assert "ep_mesh" not in bare


def test_summarise_never_open_valve_has_a_negative_margin():
    columns = _columns([10.0, 50.0, 90.0, 85.0, 40.0], [4.0, 10.0, 13.0, 9.0, 4.0])
    rv = post.summarise(columns, None)["RV"]
    assert rv["outflow_margin_mmHg"] == -2.0
    assert rv["ejects"] is False


def test_total_activation_is_the_span():
    columns = _columns([10.0, 50.0, 90.0, 85.0, 40.0], [4.0, 6.0, 8.0, 6.0, 4.0])
    summary = post.summarise(columns, None, t_a=np.array([5.0, 85.0, np.inf]))
    assert summary["total_activation_ms"] == 80.0
    assert summary["median_activation_ms"] == 45.0


def test_first_activation_interpolates_and_skips_what_never_crosses():
    times = np.array([0.0, 10.0, 20.0, 1010.0, 1020.0])
    rows = [
        np.array([-80.0, -80.0, -10.0, -80.0, -80.0]),
        np.array([-80.0, -80.0, -10.0, -80.0, -80.0]),
        np.array([-20.0, -80.0, -10.0, -80.0, -80.0]),
        np.array([-80.0, -80.0, -10.0, -80.0, -80.0]),
        np.array([-80.0, 20.0, -10.0, -80.0, 0.0]),
    ]
    # Node 0: -80 at 10 ms to -20 at 20 ms crosses -30 at 10 + 10 * 50/60.
    # Node 1: crosses only after the first beat. Node 2: above at the first save.
    # Node 3: never. Node 4: crosses at 1010-1020, after the first beat.
    got = post.first_activation_ms(times, rows)
    assert got[0] == pytest.approx(10.0 + 10.0 * 50.0 / 60.0, rel=1e-12)
    assert np.isinf(got[1])
    assert got[2] == 0.0
    assert np.isinf(got[3])
    assert np.isinf(got[4])


def test_summarise_without_a_finite_activation_time_or_a_step_omits_those_keys():
    columns = _columns([10.0, 50.0, 90.0, 85.0, 40.0], [4.0, 6.0, 8.0, 6.0, 4.0])
    summary = post.summarise(columns, None, t_a=np.array([np.inf, np.inf]))
    assert "total_activation_ms" not in summary
    assert "median_activation_ms" not in summary
    one = {k: v[:1] for k, v in columns.items()}
    assert "Ta_mean_rest_kPa" not in post.summarise(one, None)


# ---------------------------------------------------------------------------
# post.py: electrodes, the ECG and the figures
# ---------------------------------------------------------------------------


def _hand_frame():
    from beat.activation_sequence import HeartFrame

    return HeartFrame(
        apex=np.zeros(3),
        base_center=np.array([0.09, 0.0, 0.0]),
        lv_center=np.array([0.045, 0.0, 0.0]),
        rv_center=np.array([0.045, 0.03, 0.0]),
        long_axis=np.array([1.0, 0.0, 0.0]),
        septal=np.array([0.0, 1.0, 0.0]),
        anterior=np.array([0.0, 0.0, 1.0]),
        length=0.09,
    )


def test_electrodes_sit_where_the_table_says():
    """Each electrode is at the (height fraction, angle, radius) of ``post.ELECTRODES``,
    read back through the frame's own ``coordinates``."""
    frame = _hand_frame()
    points = post.electrode_points(frame)

    assert set(points) == set(post.ELECTRODES) and len(points) == 10
    for name, (height, angle, radius) in post.ELECTRODES.items():
        z, a, r = frame.coordinates(points[name])
        np.testing.assert_allclose([z[0], a[0], r[0]], [height, angle, radius], atol=1e-9)


def _axis_ep():
    """A unit cube whose fibres, sheets and sheet normals are x, y and z (DG0)."""
    from mpi4py import MPI

    import dolfinx

    mesh = dolfinx.mesh.create_unit_cube(MPI.COMM_WORLD, 2, 2, 2)
    space = dolfinx.fem.functionspace(mesh, ("DG", 0, (3,)))
    fields = []
    for axis in range(3):
        f = dolfinx.fem.Function(space)
        f.interpolate(lambda x, axis=axis: np.eye(3)[:, [axis]] * np.ones(x.shape[1]))
        fields.append(f)
    return types.SimpleNamespace(mesh=mesh, f0=fields[0], s0=fields[1], n0=fields[2])


@pytest.mark.parametrize("orthotropic", [True, False])
def test_ecg_rows_take_the_run_s_tensor(monkeypatch, orthotropic):
    """The ECG's conductivity tensor is orthotropic, along the EP mesh's sheets and sheet
    normals, for a calibration with ``g_in``/``g_en``, and transversely isotropic for one
    without them (a run calibrated before the sheet normal was), as each run's was."""
    from mpi4py import MPI

    import beat.ecg
    import dolfinx
    import ufl

    ep = _axis_ep()
    given = []

    def recording(**kwargs):
        given.append(kwargs["M"])
        raise StopIteration

    monkeypatch.setattr(beat, "ECGRecovery", recording)
    conductivities = {"g_il": 1.0, "g_it": 0.5, "g_el": 4.0, "g_et": 6.0, "chi": 2.0}
    if orthotropic:
        conductivities |= {"g_in": 0.1, "g_en": 0.4}
    with pytest.raises(StopIteration):
        post.ecg_rows([0.0], [np.zeros(1)], ep, conductivities, {}, C_m_uF_per_m2=1.0)

    def diagonal(i):
        form = dolfinx.fem.form(given[0][i, i] * ufl.dx(domain=ep.mesh))
        return ep.mesh.comm.allreduce(dolfinx.fem.assemble_scalar(form), op=MPI.SUM)

    def harmonic(g_i, g_e):
        return g_i * g_e / (g_i + g_e)

    # beat scales M into its own units, so compare each direction with the fibres'
    assert diagonal(1) / diagonal(0) == pytest.approx(harmonic(0.5, 6.0) / harmonic(1.0, 4.0))
    expected = harmonic(0.1, 0.4) if orthotropic else harmonic(0.5, 6.0)
    assert diagonal(2) / diagonal(0) == pytest.approx(expected / harmonic(1.0, 4.0))


def test_ecg_rows_have_the_twelve_leads(monkeypatch):
    """One row per saved time: ``t_ms`` and the twelve leads, in ``twelve_lead()``'s
    order, from the electrodes' potentials (here fixed, in place of beat's solve)."""

    import beat.ecg
    import dolfinx

    ep = _axis_ep()
    names = list(post.ELECTRODES)
    potentials = {name: float(k) for k, name in enumerate(names)}

    class Fixed:
        def __init__(self, recovery, points):
            assert set(points) == set(names)

        def __call__(self):
            return potentials

    monkeypatch.setattr(beat.ecg, "ElectrodePotentials", Fixed)
    given = []
    real = beat.ECGRecovery

    def recording(**kwargs):
        given.append(kwargs["C_m"])
        return real(**kwargs)

    monkeypatch.setattr(beat, "ECGRecovery", recording)
    points = {name: np.array([2.0 + k, 0.0, 0.0]) for k, name in enumerate(names)}
    v = np.zeros(dolfinx.fem.functionspace(ep.mesh, ("P", 1)).dofmap.index_map.size_local)
    conductivities = {"g_il": 1.0, "g_it": 0.5, "g_el": 4.0, "g_et": 6.0, "chi": 140000.0}

    rows = post.ecg_rows(
        [0.0, 1.0],
        [v, v + 1],
        ep,
        conductivities,
        points,
        C_m_uF_per_m2=2.5e3,
    )
    assert given == [2.5e3]

    assert [row["t_ms"] for row in rows] == [0.0, 1.0]
    for row in rows:
        assert list(row) == ["t_ms", *beat.ecg.twelve_lead().names]
    expected = beat.ecg.twelve_lead().leads(potentials)
    assert rows[0]["II"] == pytest.approx(float(expected["II"]))


def test_transfer_png_renders(tmp_path):
    """Four panels, two colour ranges, one small PNG."""
    pytest.importorskip("pyvista")
    pytest.importorskip("imageio")
    import pyvista

    views = importlib.import_module("circulation_biv.views")

    def cube(scale):
        grid = pyvista.ImageData(dimensions=(6, 6, 6), spacing=(0.2, 0.2, 0.2))
        grid.point_data["f"] = scale * np.asarray(grid.points[:, 0])
        return grid

    path = tmp_path / "transfer.png"
    views.transfer_png(
        path,
        [
            ("S, EP", cube(1.0), "f"),
            ("S, mechanics", cube(0.9), "f"),
            ("lmbda, EP", cube(2.0), "f"),
            ("lmbda, mechanics", cube(1.8), "f"),
        ],
        view_up=(0.0, 0.0, 1.0),
        normal=(1.0, 0.0, 0.0),
        origin=(0.5, 0.5, 0.5),
    )

    assert path.exists() and path.stat().st_size < 300_000


# ---------------------------------------------------------------------------------------
# post.py --media: the clipped GIF, the copies and the provenance


def _halves(n_frames=3):
    """Two unit-cube grids as ``clip_gif``'s halves, with random scalars and displacements."""
    pyvista = pytest.importorskip("pyvista")
    rng = np.random.default_rng(0)

    def half(name):
        grid = pyvista.ImageData(dimensions=(5, 5, 5), spacing=(0.25, 0.25, 0.25))
        grid = grid.cast_to_unstructured_grid()
        n = grid.n_points
        values = [rng.random(n) for _ in range(n_frames)]
        us = [0.01 * i * rng.random((n, 3)) for i in range(n_frames)]
        return grid, np.array(grid.points), name, values, us

    return half("v [mV]"), half("|u| [mm]")


def _frame():
    return types.SimpleNamespace(
        long_axis=np.array([0.0, 0.0, 1.0]),
        anterior=np.array([1.0, 0.0, 0.0]),
        lv_center=np.array([0.5, 0.5, 0.5]),
    )


def _fake_run(tmp_path, names=("pv_loops", "ecg", "transfer", "unloading")):
    run = tmp_path / "run"
    (run / "post").mkdir(parents=True)
    (run / "config.resolved.toml").write_text('ep_mode = "durrer"\n')
    for name in names:
        (run / "post" / f"{name}.png").write_bytes(name.encode())
    return run


def test_biv_media_skip_without_pyvista(tmp_path, monkeypatch):
    run, media = _fake_run(tmp_path), tmp_path / "media"
    monkeypatch.setitem(sys.modules, "pyvista", None)
    with pytest.warns(UserWarning, match="pyvista is not available: the media are skipped"):
        post.write_media(media, None, None, [], _frame(), run, ["post.py", "--media"])
    assert not media.exists()


def test_biv_media_takes_the_provenance_first(tmp_path, monkeypatch):
    run, media = _fake_run(tmp_path), tmp_path / "media"
    seen = []

    def drawing_provenance():
        seen.append(sorted(p.name for p in media.glob("*")) if media.exists() else [])
        return {"git_commit": "abc123", "git_dirty": False}

    def clip_gif(path, *args, **kwargs):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"gif")

    views = types.SimpleNamespace(clip_gif=clip_gif)
    monkeypatch.setattr(post, "media_available", lambda: True)
    monkeypatch.setattr(post, "drawing_provenance", drawing_provenance)
    monkeypatch.setattr(post, "_views", lambda: views)
    post.write_media(
        media, ("g", 0, "v", [0, 0], [0, 0]), ("g", 0, "u", [0, 0], [0, 0]), [0.0, 10.0],
        _frame(), run, ["post.py", "--media"],
    )  # fmt: skip
    assert seen == [[]]
    assert (media / "biv_clip.gif").read_bytes() == b"gif"
    for name in ("pv_loops", "ecg", "transfer", "unloading"):
        assert (media / f"biv_{name}.png").read_bytes() == name.encode()
    data = json.loads((media / "provenance.json").read_text())
    assert data["provenance"]["git_commit"] == "abc123"
    assert "circulation_biv" in data["runs"]


def test_biv_media_skips_a_figure_the_run_did_not_draw(tmp_path, monkeypatch):
    run, media = _fake_run(tmp_path, names=("pv_loops",)), tmp_path / "media"
    monkeypatch.setattr(post, "media_available", lambda: True)
    monkeypatch.setattr(post, "_views", lambda: types.SimpleNamespace(clip_gif=lambda *a, **k: 0))
    post.write_media(
        media,
        ("g", 0, "v", [0], [0]),
        ("g", 0, "u", [0], [0]),
        [0.0],
        _frame(),
        run,
        ["p"],
    )
    assert sorted(p.name for p in media.glob("*.png")) == ["biv_pv_loops.png"]


def test_biv_media_at_most_100_frames(tmp_path, monkeypatch):
    run, media = _fake_run(tmp_path), tmp_path / "media"
    shown = []

    def clip_gif(path, ep_frames, mech_frames, caption, **kwargs):
        shown.append((len(ep_frames[3]), len(mech_frames[4]), caption(0)))

    monkeypatch.setattr(post, "media_available", lambda: True)
    monkeypatch.setattr(post, "_views", lambda: types.SimpleNamespace(clip_gif=clip_gif))
    n = 250
    values = [np.zeros(2)] * n
    us = [np.zeros((2, 3))] * n
    post.write_media(
        media,
        ("g", 0, "v", values, us),
        ("g", 0, "u", values, us),
        [10.0 * i for i in range(n)],
        _frame(),
        run,
        ["post.py"],
    )
    assert shown == [(84, 84, "t = 0 ms")]  # a stride of 3 over 250 frames


def test_biv_media_frame_times_are_the_saved_u_times_every_10_ms():
    times = [float(t) for t in range(0, 61, 2)]
    assert post.frame_times(times, 60.0, 10.0) == [0.0, 10.0, 20.0, 30.0, 40.0, 50.0]  # not t_end
    assert post.frame_times([0.0, 3.0, 6.0], 10.0, 10.0) == [0.0]
    assert post.last_at_or_before([0.0, 4.0, 9.0], 8.0) == 4.0


def test_clip_gif_renders(tmp_path):
    """Two unit-cube grids: one small GIF, at most 640 px wide, one frame per input frame."""
    pytest.importorskip("pyvista")
    imageio = pytest.importorskip("imageio")
    views = importlib.import_module("circulation_biv.views")
    ep, mech = _halves(3)
    path = tmp_path / "clip.gif"
    views.clip_gif(
        path,
        ep,
        mech,
        lambda i: f"t = {i} ms",
        view_up=(0.0, 0.0, 1.0),
        normal=(1.0, 0.0, 0.0),
        origin=(0.5, 0.5, 0.5),
        clims=((0.0, 1.0), (0.0, 1.0)),
    )
    assert 0 < path.stat().st_size <= 2_000_000
    shape = imageio.v3.improps(path).shape
    assert shape[0] == 3 and shape[2] <= 640


def test_clip_gif_refuses_a_wide_window(tmp_path):
    pytest.importorskip("pyvista")
    views = importlib.import_module("circulation_biv.views")
    ep, mech = _halves(1)
    with pytest.raises(ValueError, match="640"):
        views.clip_gif(
            tmp_path / "x.gif", ep, mech, None,
            view_up=(0, 0, 1), normal=(1, 0, 0), origin=(0.5, 0.5, 0.5),
            clims=((0, 1), (0, 1)), size=(800, 400),
        )  # fmt: skip


def test_write_gif_shares_one_palette_of_at_most_the_colours(tmp_path):
    """The GIF's frames together hold at most ``colours`` colours (one palette), keep their
    number, order and size, a colour every frame shows, as a colour bar's, is kept, and a
    colour of ``keep`` is kept exactly, though too few pixels show it for the median cut
    to give it an entry (as the background's, which the cut averaged with greys)."""
    pytest.importorskip("pyvista")
    pytest.importorskip("PIL")
    from PIL import Image

    views = importlib.import_module("circulation_biv.views")
    rng = np.random.default_rng(0)
    bar = (253, 231, 37)
    images = []
    for k in range(3):
        image = (rng.random((20, 30, 3)) * 255).astype(np.uint8)
        image[:, :4] = bar
        image[:, -4:] = (80 * k, 0, 0)  # tells the frames apart
        image[0, 10:12] = (0, 0, 255)  # without keep, mapped to (56, 48, 137)
        images.append(image)
    path = tmp_path / "x.gif"
    views.write_gif(path, images, fps=8, colours=16, keep=[(0, 0, 255)])
    with Image.open(path) as gif:
        assert gif.n_frames == 3 and gif.size == (30, 20)
        frames = []
        for k in range(3):
            gif.seek(k)
            frames.append(np.asarray(gif.convert("RGB")).astype(int))
    colours = np.unique(np.concatenate([f.reshape(-1, 3) for f in frames]), axis=0)
    assert len(colours) <= 16
    for frame in frames:
        assert (np.abs(frame[:, :4] - bar) <= 2).all()
        assert (frame[0, 10:12] == (0, 0, 255)).all()
    reds = [frame[:, -4:, 0].mean() for frame in frames]
    assert reds[0] < reds[1] < reds[2]
    with pytest.raises(ValueError, match="frame"):
        views.write_gif(tmp_path / "y.gif", [], fps=8)
    with pytest.raises(ValueError, match="keep"):
        views.write_gif(tmp_path / "y.gif", images, fps=8, colours=2, keep=[(0, 0, 0), (1, 1, 1)])


def test_clip_gif_keeps_the_heart_clear_of_the_colour_bars(tmp_path):
    """In every frame, the window's columns between each colour bar and the scene box hold
    only the background over the bars' height: neither half reaches into a bar, even in
    a frame displaced far outwards."""
    pytest.importorskip("pyvista")
    imageio = pytest.importorskip("imageio")
    views = importlib.import_module("circulation_biv.views")
    ep, mech = _halves(3)
    for half in (ep, mech):  # the last frame moves both halves 0.4 outwards, to the bars
        half[4][2] = half[4][2] + np.array([0.0, -0.4, 0.0])
    path = tmp_path / "clip.gif"
    views.clip_gif(
        path, ep, mech, lambda i: f"t = {i} ms",
        view_up=(0.0, 0.0, 1.0), normal=(1.0, 0.0, 0.0), origin=(0.5, 0.5, 0.5),
        clims=((0.0, 1.0), (0.0, 1.0)),
    )  # fmt: skip
    frames = imageio.v3.imread(path, index=None)[..., :3]
    width, height = views.GIF_SIZE
    box = (0.5 - views.SCENE_HALF[0] / 2, 0.5 + views.SCENE_HALF[0] / 2)
    left_gap = (views.BAR_X[0] + views.BAR_WIDTH, box[0])
    right_gap = (box[1], views.BAR_X[1])
    rows = slice(int(0.15 * height) + 2, int(0.85 * height) - 2)
    for lo, hi in (left_gap, right_gap):
        assert hi - lo >= 0.03  # some white between bar and heart
        columns = slice(int(np.ceil(lo * width)) + 1, int(hi * width) - 1)
        for k, image in enumerate(frames):
            strip = image[rows, columns]
            assert (strip == image[2, 2]).all(), f"frame {k}: something drawn in {lo}..{hi}"


def test_frame_scene_fits_the_points_in_the_box_through_vtk():
    """The camera of :func:`views.frame_scene` puts every point inside the scene box, as
    VTK's own camera projects them, and touches the box."""
    pyvista = pytest.importorskip("pyvista")
    from vtkmodules.vtkRenderingCore import vtkCoordinate

    views = importlib.import_module("circulation_biv.views")
    rng = np.random.default_rng(1)
    normal = np.array([0.3, -0.8, 0.5]) / np.linalg.norm([0.3, -0.8, 0.5])
    sets = [rng.normal(size=(150, 3)) * [3.0, 1.0, 0.5] + [10.0, 0.0, 0.0] for _ in range(3)]
    width, height = views.GIF_SIZE
    position, focal, up = views.frame_scene(sets, normal, (0.0, 0.0, 1.0), aspect=width / height)
    plotter = pyvista.Plotter(off_screen=True, window_size=[width, height])
    try:
        plotter.add_mesh(pyvista.PolyData(np.vstack(sets)))
        plotter.camera.view_angle = views.VIEW_ANGLE
        plotter.camera_position = [tuple(position), tuple(focal), tuple(up)]
        plotter.render()
        coordinate = vtkCoordinate()
        coordinate.SetCoordinateSystemToWorld()
        projected = []
        for p in np.vstack(sets):
            coordinate.SetValue(*p)
            projected.append(coordinate.GetComputedDoubleViewportValue(plotter.renderer))
    finally:
        plotter.close()
    ndc = 2.0 * np.array(projected) / [width, height] - 1.0
    assert (np.abs(ndc) <= np.array(views.SCENE_HALF) + 1e-6).all()
    assert np.isclose(np.abs(ndc / views.SCENE_HALF).max(), 1.0, atol=1e-3)


def test_biv_media_a_1000_ms_beat_gives_100_frames_10_ms_apart():
    saved = [2.0 * i for i in range(501)]  # 0 .. 1000 ms, every 2 ms
    times = post.frame_times(saved, 1000.0)
    assert len(times) == 100
    assert np.allclose(np.diff(times), 10.0) and times[-1] == 990.0
    n = len(times)
    assert -(-n // post.MAX_FRAMES) == 1  # no stride


def test_biv_media_from_results_skips_before_building_frames(tmp_path, monkeypatch):
    """Without pyvista, ``--media`` warns and writes nothing, and builds no frame (which
    would import pyvista)."""
    monkeypatch.setitem(sys.modules, "pyvista", None)

    def fail(*args, **kwargs):
        raise AssertionError("frames were built")

    monkeypatch.setattr(post, "media_frames", fail)
    media = tmp_path / "media"
    with pytest.warns(UserWarning, match="pyvista is not available: the media are skipped"):
        post.media_from_results(
            media, tmp_path, {}, {}, {}, {}, _frame(), ["post.py"], t_end=1000.0,
        )  # fmt: skip
    assert not media.exists()


def test_biv_media_frames_of_a_run_that_stopped_early():
    """The frames run up to the run's ``t_end``, not its last saved time: a 1000 ms run
    that stopped at 440 ms keeps its 440 ms frame."""
    saved = [2.0 * i for i in range(221)]  # 0 .. 440 ms, every 2 ms
    assert post.frame_times(saved, 1000.0) == [10.0 * i for i in range(45)]


def test_biv_media_a_run_that_saved_only_t0_gives_one_frame():
    assert post.frame_times([0.0], 1000.0) == [0.0]


def test_biv_media_from_results_frames_up_to_the_run_end(tmp_path, monkeypatch):
    """``--media`` draws the frames up to the run's ``t_end``: one frame for a run that
    saved ``u`` only at t = 0, rather than saying it saved none."""
    built, written = [], []

    def media_frames(times, *args):
        built.append(list(times))
        return "ep", "mech"

    monkeypatch.setattr(post, "media_available", lambda: True)
    monkeypatch.setattr(post, "media_frames", media_frames)
    monkeypatch.setattr(post, "write_media", lambda *args: written.append(args[3]))
    saved_u = {0.0: np.zeros(3)}
    funcs = {"u": None}
    post.media_from_results(
        tmp_path / "media", tmp_path, {}, {"v": {0.0: 0}}, funcs, {"u": saved_u}, _frame(),
        ["post.py"], t_end=1000.0,
    )  # fmt: skip
    assert built == written == [[0.0]]


def _triangle_ecg(end_ms: float = 150.0) -> list[dict[str, float]]:
    """Two leads with a triangle pulse from 10 to 60 ms (peak at 35), in opposite signs,
    on a 0.5 ms grid, plus a constant offset that the measurement must ignore."""
    rows = []
    for i in range(int(end_ms / 0.5) + 1):
        t = 0.5 * i
        pulse = max(0.0, 1.0 - abs(t - 35.0) / 25.0)
        rows.append({"t_ms": t, "I": 3.0 + pulse, "II": -2.0 - 2.0 * pulse})
    return rows


def test_qrs_duration_is_the_span_above_the_threshold():
    """The RMS over the leads follows the triangle, so it is at least 10 % of its peak
    from 12.5 to 57.5 ms, 45 ms; at 50 % from 22.5 to 47.5 ms."""
    assert post.qrs_duration_ms(_triangle_ecg()) == pytest.approx(45.0)
    assert post.qrs_duration_ms(_triangle_ecg(), threshold=0.5) == pytest.approx(25.0)


def test_qrs_duration_is_none_when_it_cannot_be_measured():
    """No rows, no signal, or a QRS still going at the end of the window."""
    assert post.qrs_duration_ms([]) is None
    flat = [{"t_ms": float(t), "I": 1.0} for t in range(100)]
    assert post.qrs_duration_ms(flat) is None
    assert post.qrs_duration_ms(_triangle_ecg(), window_ms=40.0) is None
