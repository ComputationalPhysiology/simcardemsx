"""The ``rodero_05`` example (``examples/rodero_05``) without its case data:
what its physics hash holds, its refusals before anything is built, and its summary.

Importing ``rodero_05.main`` and ``rodero_05.post`` builds nothing, and none of these
tests reads physcardems' case: the physics hash reads only the case's file names and
contents, so a small fake case directory with the same layout stands in for it, and the
refusals are checked with the builders replaced by ones that fail if called.
"""

import copy
import dataclasses
import importlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from mpi4py import MPI

import dolfinx
import numpy as np
import pytest

from simcardemsx.checkpoint import physics_hash
from simcardemsx.conductivity import PulledBackConductivity
from simcardemsx.results import CsvLog

#: Run by one process: it starts processes, writes files or reads caches of its own.
pytestmark = pytest.mark.serial

EXAMPLES = Path(__file__).parent.parent / "examples"
sys.path.insert(0, str(EXAMPLES))
try:
    rodero = importlib.import_module("rodero_05.main")
    post = importlib.import_module("rodero_05.post")
    case_module = importlib.import_module("rodero_05.case")
finally:
    sys.path.remove(str(EXAMPLES))

#: The options that define the physics; every other option must be in ``NOT_PHYSICS``.
PHYSICS_OPTIONS = {"case_dir", "tref", "ep_mode"}


def _fake_case(folder: Path) -> Path:
    """A directory holding a file at every path ``case.required_files`` names (a
    ``.bp`` directory with one file in it), with no real data."""
    (folder / "steady_state_pcl800_fake").mkdir(parents=True)
    for path in case_module.required_files(folder):
        if path.suffix == ".bp":
            path.mkdir(parents=True)
            (path / "data.0").write_bytes(b"geometry")
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("{}")
    # the electrode file: not required (only post.py's pseudo-ECG reads it), but a case
    # normally has it
    rows = np.arange(30, dtype=float).reshape(len(case_module.ELECTRODE_ORDER), 3)
    np.savetxt(folder / case_module.ELECTRODES, rows, delimiter=",")
    return folder


@pytest.fixture
def fake_case(tmp_path) -> Path:
    return _fake_case(tmp_path / "case")


def _physics(fake_case: Path, *argv: str) -> dict:
    return rodero.physics(rodero.parse_args(["--case-dir", str(fake_case), *argv]))


def test_every_option_is_physics_or_not(fake_case):
    """Each option ``parse_args`` defines is either one of :data:`PHYSICS_OPTIONS`, and in
    the physics, or named in ``NOT_PHYSICS``, and not in them. ``physics`` keeps every
    option ``NOT_PHYSICS`` does not name, so an option added without a decision lands in
    the hash: this test fails until it is placed here or in ``NOT_PHYSICS``."""
    options = set(vars(rodero.parse_args([])))
    physics = _physics(fake_case)
    not_physics = set(rodero.NOT_PHYSICS)

    assert not_physics <= options, f"NOT_PHYSICS names no option: {sorted(not_physics - options)}"
    assert not (not_physics & set(physics)), sorted(not_physics & set(physics))
    assert options & set(physics) == PHYSICS_OPTIONS, (
        f"options in the physics: {sorted(options & set(physics))}; an output option belongs "
        "in NOT_PHYSICS, a physics option in PHYSICS_OPTIONS"
    )
    unplaced = options - not_physics - PHYSICS_OPTIONS
    assert not unplaced, f"options neither physics nor in NOT_PHYSICS: {sorted(unplaced)}"


def test_physics_leaves_out_the_solver_options(fake_case):
    """physcardems' solver options are in the resolved settings, not in the physics: a
    restart may change them, as with the CLIs."""
    args = rodero.parse_args(["--case-dir", str(fake_case)])
    settings = rodero.settings(args)
    assert settings["solver"]["preconditioner_lag"] == rodero.PRECONDITIONER_LAG
    assert settings["solver"]["petsc_options"]["ksp_type"] == "gmres"
    assert "solver" not in rodero.physics(args)


def test_tref_changes_the_hash(fake_case):
    assert physics_hash(_physics(fake_case, "--tref", "5")) != physics_hash(_physics(fake_case))
    # Land's Tref is 120 kPa times --tref, in the hashed Land parameters.
    assert _physics(fake_case, "--tref", "5")["land"]["Tref"] == pytest.approx(600.0)


def test_the_case_directory_changes_the_hash(fake_case, tmp_path):
    """Another directory, or a file the run reads changed in place, is other physics."""
    before = physics_hash(_physics(fake_case))
    other = _fake_case(tmp_path / "other")
    assert physics_hash(_physics(other)) != before

    (case_module.required_files(fake_case)[2]).write_text('{"LV": 30}')  # markers.json
    assert physics_hash(_physics(fake_case)) != before


def test_the_same_case_by_another_path_keeps_the_hash(fake_case, monkeypatch):
    """The case directory is hashed by its resolved path, so a relative path to it, or
    the same path with ``..`` in it, is the same physics."""
    absolute = physics_hash(_physics(fake_case))
    monkeypatch.chdir(fake_case.parent)
    assert physics_hash(_physics(Path(fake_case.name))) == absolute
    assert physics_hash(_physics(fake_case / ".." / fake_case.name)) == absolute


@pytest.mark.parametrize(
    "argv",
    [
        ("--t-end", "4"),
        ("--save-every", "4"),
        ("--save-every-ep", "2"),
        ("--checkpoint-every", "10"),
        ("--output-dir", "/elsewhere"),
        ("--restart",),
        ("--overwrite",),
    ],
    ids=lambda argv: argv[0],
)
def test_output_options_leave_the_hash(fake_case, argv):
    assert physics_hash(_physics(fake_case, *argv)) == physics_hash(_physics(fake_case))


def test_physics_holds_what_case_py_copies_from_physcardems(fake_case):
    """The Land parameters as computed, the cycles as passed to pulse (SI), the tags,
    the valve-plug stiffness and the reference scaling."""
    physics = _physics(fake_case)
    assert physics["land"] == case_module.land_parameters(case_module.TREF_SCALE)
    assert physics["cycle"] == {
        name: dataclasses.asdict(params) for name, params in case_module.cycle_parameters().items()
    }
    assert physics["case"]["tags"] == case_module.TAGS
    assert physics["case"]["valve_stiffness_scale"] == 3.0
    assert physics["case"]["reference_scale"] == 0.9
    assert physics["mechanics"]["quadrature_degree"] == case_module.QUADRATURE_DEGREE
    assert (physics["dt_mech"], physics["dt_ep"]) == (2.0, 0.05)


def _material_in_base_units() -> dict:
    return {
        model: {name: float(value.to_base_units()) for name, value in values.items()}
        for model, values in rodero.material_parameters().items()
    }


def test_physics_holds_the_material_pulse_is_given(fake_case):
    """The material in the physics is :func:`material_parameters` in SI base units, and
    :func:`material` passes pulse exactly those values, each modulus times the case's
    stiffness scale, on a stand-in case of one cube's six cells."""
    material = _physics(fake_case)["mechanics"]["material"]
    assert {k: v for k, v in material.items() if k in rodero.material_parameters()} == (
        _material_in_base_units()
    )
    assert material["HolzapfelOgden"]["a"] == 610.0  # Pa
    assert material["HolzapfelOgden"]["b_f"] == 35.31
    assert material["Compressible2"]["kappa"] == 1e6  # Pa
    assert material["Viscous"]["eta"] == 100.0  # Pa s
    assert material["moduli_scaled_by_stiffness"] == list(rodero.MODULI)

    mesh = dolfinx.mesh.create_unit_cube(MPI.COMM_WORLD, 1, 1, 1)
    scale = dolfinx.fem.Function(dolfinx.fem.functionspace(mesh, ("DG", 0)))
    scale.x.array[:] = [1.0, 3.0, 1.0, 1.0, 3.0, 1.0]
    f0 = dolfinx.fem.Constant(mesh, np.array([1.0, 0.0, 0.0]))
    s0 = dolfinx.fem.Constant(mesh, np.array([0.0, 1.0, 0.0]))
    given = rodero.material(SimpleNamespace(stiffness_scale=scale, f0=f0, s0=s0))

    for name, value in material["HolzapfelOgden"].items():
        variable = getattr(given, name)
        if name in rodero.MODULI:
            # A DG0 field, in kPa: the modulus times the scale, cell by cell.
            np.testing.assert_allclose(
                variable.value.x.array * variable.factor,
                value * scale.x.array,
                rtol=1e-15,
            )
        else:
            assert float(variable.to_base_units()) == value
    assert given.use_heaviside is material["use_heaviside"]
    assert given.use_subplus is material["use_subplus"]


@pytest.fixture
def no_build(monkeypatch):
    """Replace the builders main reaches first with ones that fail if called."""

    def fail(*args, **kwargs):
        raise AssertionError("main built something before refusing the run")

    for name in ("load_ode_modules", "load_case"):
        monkeypatch.setattr(rodero, name, fail)


def test_refuses_a_save_interval_off_the_step_before_building(tmp_path, no_build):
    """``--save-every 3`` with the 2 ms step is refused, naming the option, before
    anything is built or written."""
    outdir = tmp_path / "out"
    outdir.mkdir()
    with pytest.raises(SystemExit) as refusal:
        rodero.main(["--t-end", "4", "--save-every", "3", "--output-dir", str(outdir)])
    assert "--save-every" in str(refusal.value)
    assert list(outdir.iterdir()) == []


def test_refuses_a_restart_without_a_checkpoint_before_building(tmp_path, fake_case, no_build):
    """``--restart`` into a folder with no checkpoint is refused before anything is
    built or written."""
    outdir = tmp_path / "out"
    outdir.mkdir()
    with pytest.raises(SystemExit) as refusal:
        rodero.main(
            [
                "--t-end",
                "4",
                "--restart",
                "--case-dir",
                str(fake_case),
                "--output-dir",
                str(outdir),
            ],
        )
    assert "No checkpoint to restart from" in str(refusal.value)
    assert list(outdir.iterdir()) == []


def test_refuses_a_case_with_files_missing_before_building(tmp_path, no_build):
    """A case directory missing the files the run reads is refused, naming them, before
    anything is built, and no output folder is made."""
    outdir = tmp_path / "out"
    with pytest.raises(SystemExit) as refusal:
        rodero.main(["--t-end", "4", "--case-dir", str(tmp_path), "--output-dir", str(outdir)])
    assert "geometry.bp" in str(refusal.value)
    assert not outdir.exists()


# ---------------------------------------------------------------------------
# The summary, from log.csv alone
# ---------------------------------------------------------------------------

#: A run of five 2 ms steps after the unloaded solve (row 0). Each step's phase is the
#: phase it was solved under, and ``next_phase`` the cycle's phase after it, so a switch
#: is a row whose two differ: the LV goes PRELOAD -> IVC at 2 ms, IVC -> EJECTION at 6
#: ms and EJECTION -> IVR at 10 ms; the RV PRELOAD -> IVC at 8 ms. The step to 6 ms took
#: two solves: the first diverged (reason -3, 50 iterations), the retry converged.
SYNTHETIC: dict[str, list[float]] = {
    "t_ms": [0.0, 2.0, 4.0, 6.0, 8.0, 10.0],
    "phase_LV": [0, 0, 1, 1, 2, 2],
    "next_phase_LV": [0, 1, 1, 2, 2, 3],
    "V_LV_mL": [120.0, 121.0, 121.0, 121.0, 110.0, 100.0],
    "P_LV_kPa": [0.0, 1.0, 5.0, 11.0, 14.0, 12.0],
    "phase_RV": [0, 0, 0, 0, 0, 1],
    "next_phase_RV": [0, 0, 0, 0, 1, 1],
    "V_RV_mL": [150.0, 151.0, 152.0, 152.5, 153.0, 153.0],
    "P_RV_kPa": [0.0, 0.2, 0.3, 0.4, 0.5, 2.0],
    "newton_iterations": [3, 4, 5, 4, 6, 5],
    "snes_reason": [3, 2, 2, 2, 3, 2],
    "linear_iterations": [10, 20, 25, 30, 22, 21],
    "solve_attempts": [1, 1, 1, 2, 1, 1],
    "first_iterations": [3, 4, 5, 50, 6, 5],
    "first_reason": [3, 2, 2, -3, 3, 2],
    "detF_min": [0.99, 0.98, 0.97, 0.95, 0.96, 0.97],
    "n_detF_nonpositive": [0, 0, 0, 0, 0, 0],
    "Ta_min_kPa": [0.0, -0.1, 0.0, 0.0, 0.0, 0.0],
    "Ta_max_kPa": [0.0, 1.0, 30.0, 60.0, 80.0, 70.0],
    "lmbda_min": [0.99, 0.98, 0.95, 0.93, 0.9, 0.88],
    "lmbda_max": [1.01, 1.02, 1.03, 1.04, 1.05, 1.06],
}


@pytest.fixture
def synthetic_log(tmp_path) -> Path:
    """:data:`SYNTHETIC` written as the run writes ``log.csv`` (every other column 0)."""
    path = tmp_path / "log.csv"
    log = CsvLog(path, rodero.LOG_FIELDS)
    log.start()
    for i in range(len(SYNTHETIC["t_ms"])):
        log.append({field: SYNTHETIC.get(field, [0.0] * 6)[i] for field in rodero.LOG_FIELDS})
    return path


def test_log_has_the_columns_the_summary_needs():
    for name in ("first_reason", "first_iterations", "next_phase_LV", "next_phase_RV"):
        assert name in rodero.LOG_FIELDS


def test_summarise_from_log_csv_alone(synthetic_log):
    columns = post.read_columns(synthetic_log)
    placement = {"ep": ["Tref"], "mechanics": ["Tref", "kws"]}
    summary = post.summarise(columns, None, placement, t_end_ms=10.0)

    assert summary["t_end_ms"] == 10.0
    assert summary["failure"] is None
    assert summary["phase_switches"] == [
        {"chamber": "LV", "from": "PRELOAD", "to": "ISOVOLUMIC_CONTRACTION", "t_ms": 2.0},
        {"chamber": "LV", "from": "ISOVOLUMIC_CONTRACTION", "to": "EJECTION", "t_ms": 6.0},
        {"chamber": "RV", "from": "PRELOAD", "to": "ISOVOLUMIC_CONTRACTION", "t_ms": 8.0},
        {"chamber": "LV", "from": "EJECTION", "to": "ISOVOLUMIC_RELAXATION", "t_ms": 10.0},
    ]
    lv = summary["LV"]
    assert lv["phases"] == ["PRELOAD", "ISOVOLUMIC_CONTRACTION", "EJECTION"]
    assert lv["five_phases_in_order"] is False
    # EDV at the row before the first IVC row (the switch), ESV the smallest since.
    assert lv["ejection"] == {
        "EDV_mL": 121.0,
        "ESV_mL": 100.0,
        "EF_percent": pytest.approx(100.0 * 21.0 / 121.0),
    }
    assert (lv["peak_P_kPa"], lv["t_peak_P_ms"]) == (14.0, 8.0)
    assert summary["RV"]["ejection"] == {"EDV_mL": 153.0, "ESV_mL": 153.0, "EF_percent": 0.0}

    # Row 0 is the unloaded solve; the rest are the steps, each by its last solve.
    assert summary["newton"] == {
        "steps": 5,
        "unloaded_solve": {
            "iterations": 3,
            "reason": 3,
            "linear_iterations": 10,
            "converged": True,
        },
        "iterations_min": 4,
        "iterations_mean": 4.8,
        "iterations_max": 6,
        "final_reasons": {"2": 4, "3": 1},
        "retries": 1,
        "steps_with_retry_ms": [6.0],
        "all_attempts_reasons": ["-3", "2", "3"],
    }
    assert (summary["detF_min"], summary["t_detF_min_ms"]) == (0.95, 6.0)
    assert (summary["Ta_min_kPa"], summary["Ta_max_kPa"]) == (-0.1, 80.0)
    assert (summary["lmbda_min"], summary["lmbda_max"]) == (0.88, 1.06)
    assert summary["criteria"] == {
        "reached_t_end": True,
        "newton_converged_every_step": True,
        "detF_positive_every_step": True,
        "LV_five_phases_in_order": False,
        "RV_five_phases_in_order": False,
    }
    assert summary["land_placement"] == placement


def test_summarise_reports_a_failure_and_an_early_end(synthetic_log):
    columns = post.read_columns(synthetic_log)
    summary = post.summarise(columns, "RuntimeError('x')", {}, t_end_ms=20.0)
    assert summary["failure"] == "RuntimeError('x')"
    assert summary["criteria"]["reached_t_end"] is False
    assert summary["criteria"]["newton_converged_every_step"] is False


def test_a_run_that_never_finished_is_not_reported_converged(synthetic_log):
    """A run killed outright leaves ``run.json`` at ``status: running``; post.py's summary
    then reports it as a failure, not as converged at every step."""
    assert post.run_failure(None) is None
    assert post.run_failure({"status": "finished", "failure": None}) is None
    assert post.run_failure({"status": "failed", "failure": "RuntimeError('x')"}) == (
        "RuntimeError('x')"
    )
    failure = post.run_failure({"status": "running", "failure": None})
    assert "did not finish" in failure
    summary = post.summarise(post.read_columns(synthetic_log), failure, {}, t_end_ms=10.0)
    assert summary["criteria"]["newton_converged_every_step"] is False


# ---------------------------------------------------------------------------
# The cell type at a point, for active_stats.csv
# ---------------------------------------------------------------------------


def _one_tetrahedron() -> dolfinx.mesh.Mesh:
    import basix.ufl
    import ufl

    x = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    element = ufl.Mesh(basix.ufl.element("Lagrange", "tetrahedron", 1, shape=(3,)))
    return dolfinx.mesh.create_mesh(MPI.COMM_SELF, np.array([[0, 1, 2, 3]]), element, x)


def test_a_point_between_endo_and_mid_is_never_epi():
    """One tetrahedron with endo (0) vertices at the origin and on the y axis and mid (2)
    vertices on the x and z axes, no epi (1). No quadrature point (degree 4) is labelled
    epi, although the interpolated type number passes through 1 between them, and every
    DG1 point, which sits at a vertex, gets its vertex's type, as physcardems labels its
    DG1 dofs."""
    import basix.ufl

    mesh = _one_tetrahedron()
    P1 = dolfinx.fem.functionspace(mesh, ("Lagrange", 1))
    celltype = dolfinx.fem.Function(P1)
    at_vertex = {(0.0, 0.0, 0.0): 0, (1.0, 0.0, 0.0): 2, (0.0, 1.0, 0.0): 0, (0.0, 0.0, 1.0): 2}

    def vertex_type(point: np.ndarray) -> int:
        # Dof coordinates carry round-off (and -0.0).
        return at_vertex[tuple(float(v) for v in np.round(point, 9) + 0.0)]

    celltype.x.array[:] = [vertex_type(p) for p in P1.tabulate_dof_coordinates()]

    quadrature = dolfinx.fem.functionspace(
        mesh,
        basix.ufl.quadrature_element(mesh.basix_cell(), value_shape=(), degree=4),
    )
    labels = post.celltype_at_points(celltype, quadrature)
    assert labels.size > 1
    assert set(np.unique(labels)) == {0, 2}
    # Not vacuous: rounding the interpolated type number labels some of them epi.
    interpolated = dolfinx.fem.Function(quadrature)
    interpolated.interpolate(
        dolfinx.fem.Expression(celltype, quadrature.element.interpolation_points),
    )
    assert np.any(np.rint(interpolated.x.array) == 1)

    DG1 = dolfinx.fem.functionspace(mesh, ("DG", 1))
    expected = [vertex_type(p) for p in DG1.tabulate_dof_coordinates()]
    np.testing.assert_array_equal(post.celltype_at_points(celltype, DG1), expected)


def test_ep_changes_the_hash(fake_case):
    hashes = {
        mode: physics_hash(_physics(fake_case, "--ep", mode))
        for mode in ("re+", "re-", "lat-stimulus")
    }
    assert len(set(hashes.values())) == 3
    assert physics_hash(_physics(fake_case)) == hashes["re+"]


def test_the_electrode_file_is_neither_required_nor_hashed(fake_case):
    """Durrer's anterior direction is the pulmonary-valve plug's, from the geometry, so
    the electrodes are not physics in any mode: only ``post.py``'s pseudo-ECG reads them."""
    modes = ("re+", "re-", "lat-stimulus")
    before = {mode: physics_hash(_physics(fake_case, "--ep", mode)) for mode in modes}
    electrode_file = fake_case / case_module.ELECTRODES
    np.savetxt(electrode_file, np.ones((10, 3)), delimiter=",")
    assert {mode: physics_hash(_physics(fake_case, "--ep", mode)) for mode in modes} == before
    electrode_file.unlink()
    case_module.check_required_files(fake_case)
    assert {mode: physics_hash(_physics(fake_case, "--ep", mode)) for mode in modes} == before


def test_default_ep_is_durrer_reaction_eikonal(fake_case):
    activation = _physics(fake_case)["ep"]["activation"]
    assert activation["mode"] == "re+" and activation["source"] == "durrer"
    assert activation["offset_ms"] == 130.0 and activation["period_ms"] == 800.0
    assert activation["endocardial_velocity_mm_per_ms"] == 2.0
    assert activation["max_height"] == 0.85
    assert activation["anterior_point"] == "pulmonary-valve plug centroid (cell tag 10)"
    cv = rodero.CV_F
    assert activation["velocities_mm_per_ms"] == [cv, cv * 2 / 3, cv / 3]
    assert {site["surface"] for site in activation["root_sites"].values()} == {"LV", "RV"}
    lat = _physics(fake_case, "--ep", "lat-stimulus")["ep"]["activation"]
    assert lat["source"] == "case LAT"


def _two_tetrahedra_case(cell_values):
    """Two tets sharing a face; one boundary facet of each tagged LV (30), another
    boundary facet of the first tagged EPI (40)."""
    import basix.ufl

    x = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 1]], dtype=float)
    element = basix.ufl.element("Lagrange", "tetrahedron", 1, shape=(3,))
    import ufl

    mesh = dolfinx.mesh.create_mesh(
        MPI.COMM_SELF,
        np.array([[0, 1, 2, 3], [1, 2, 3, 4]]),
        ufl.Mesh(element),
        x,
    )
    tdim = mesh.topology.dim
    mesh.topology.create_connectivity(tdim - 1, tdim)
    mesh.topology.create_connectivity(tdim, tdim - 1)
    f_to_c = mesh.topology.connectivity(tdim - 1, tdim)
    c_to_f = mesh.topology.connectivity(tdim, tdim - 1)
    # dolfinx nightly does not keep the input cell order: index everything by input cell
    local = np.argsort(np.asarray(mesh.topology.original_cell_index))
    boundary = [[f for f in c_to_f.links(local[c]) if len(f_to_c.links(f)) == 1] for c in range(2)]
    assert [len(b) for b in boundary] == [3, 3]
    facets = np.array([boundary[0][0], boundary[1][0], boundary[0][1]], dtype=np.int32)
    values = np.array([30, 30, 40], dtype=np.int32)
    order = np.argsort(facets)
    facet_tags = dolfinx.mesh.meshtags(mesh, tdim - 1, facets[order], values[order])
    cell_order = np.argsort(local)
    cell_tags = dolfinx.mesh.meshtags(
        mesh,
        tdim,
        local[cell_order].astype(np.int32),
        np.array(cell_values, dtype=np.int32)[cell_order],
    )
    geometry = SimpleNamespace(
        mesh=mesh,
        facet_tags=facet_tags,
        markers={"LV": (30, 2), "RV": (20, 2), "EPI": (40, 2), "BASE": (10, 2)},
    )
    return SimpleNamespace(geometry=geometry, cell_tags=cell_tags), facets, boundary


def test_myocardial_facet_tags_drop_plug_facets():
    case, facets, boundary = _two_tetrahedra_case([1, 7])
    tags = rodero.myocardial_facet_tags(case)
    kept = dict(zip(tags.indices.tolist(), tags.values.tolist()))
    # the LV facet of the plug cell (second) is gone, its myocardium one and the EPI
    # facet stay
    assert kept == {int(boundary[0][0]): 30, int(boundary[0][1]): 40}
    assert tags.dim == case.geometry.facet_tags.dim
    # the input is untouched
    assert len(case.geometry.facet_tags.indices) == 3
    # an all-myocardium case keeps everything
    case, _, _ = _two_tetrahedra_case([1, 2])
    assert len(rodero.myocardial_facet_tags(case).indices) == 3


def test_normal_fibres_is_the_cross_product_when_n0_is_missing():
    mesh = dolfinx.mesh.create_unit_cube(MPI.COMM_WORLD, 1, 1, 1)
    V = dolfinx.fem.functionspace(mesh, ("DG", 0, (3,)))

    def field(direction, scale=1.0):
        f = dolfinx.fem.Function(V)
        f.x.array[:] = np.tile(np.array(direction) * scale, f.x.array.size // 3)
        return f

    case = SimpleNamespace(f0=field([1.0, 0, 0]), s0=field([0, 1.0, 0], 2.0), n0=None)
    n = rodero.normal_fibres(case)
    n3 = n.x.array.reshape(-1, 3)
    np.testing.assert_allclose(np.linalg.norm(n3, axis=1), 1.0)  # s0 has length 2
    np.testing.assert_allclose(n3, [[0.0, 0.0, 1.0]] * len(n3))
    given = field([0.0, 0.0, -1.0])
    case.n0 = given
    assert rodero.normal_fibres(case) is given


def _unit_cube_case(plug_tag):
    """A unit cube of 2 x 2 x 2 x 6 tetrahedra: the cells with their centroid at x < 0.5
    tagged ``plug_tag``, the others myocardium (1)."""
    mesh = dolfinx.mesh.create_unit_cube(MPI.COMM_WORLD, 2, 2, 2)
    tdim = mesh.topology.dim
    cells = np.arange(mesh.topology.index_map(tdim).size_local, dtype=np.int32)
    midpoints = dolfinx.mesh.compute_midpoints(mesh, tdim, cells)
    values = np.where(midpoints[:, 0] < 0.5, plug_tag, 1).astype(np.int32)
    cell_tags = dolfinx.mesh.meshtags(mesh, tdim, cells, values)
    return SimpleNamespace(geometry=SimpleNamespace(mesh=mesh), cell_tags=cell_tags)


def test_pulmonary_valve_centroid_is_the_plugs_centroid():
    case = _unit_cube_case(case_module.PULMONARY_VALVE_TAG)
    np.testing.assert_allclose(rodero.pulmonary_valve_centroid(case), [0.25, 0.5, 0.5])
    with pytest.raises(ValueError, match="pulmonary-valve"):
        rodero.pulmonary_valve_centroid(_unit_cube_case(7))


def test_myocardium_range_leaves_out_plug_only_vertices():
    # two tets: the first myocardium, the second a plug, with one vertex, (1, 1, 1), of
    # its own
    case, _, _ = _two_tetrahedra_case([1, 7])
    W = dolfinx.fem.functionspace(case.geometry.mesh, ("Lagrange", 1))
    values = W.tabulate_dof_coordinates().sum(axis=1)  # 3 at the plug's own vertex
    assert rodero.myocardium_range(case, values) == pytest.approx((0.0, 1.0), abs=1e-12)
    case, _, _ = _two_tetrahedra_case([1, 2])
    assert rodero.myocardium_range(case, values) == pytest.approx((0.0, 3.0), abs=1e-12)


@pytest.mark.slow
def test_durrer_activation_times_on_a_biv(tmp_path):
    import cardiac_geometries.geometry
    import cardiac_geometries.mesh

    comm = MPI.COMM_WORLD
    folder = comm.bcast(str(tmp_path) if comm.rank == 0 else None, root=0)
    cardiac_geometries.mesh.biv_ellipsoid(comm=comm, outdir=folder, char_length=0.5)
    geo = cardiac_geometries.geometry.Geometry.from_file(
        comm=comm,
        path=Path(folder) / "geometry.h5",
    )
    mesh = geo.mesh
    mesh.geometry.x[:] *= 1e-2  # cm -> m
    cells = mesh.topology.index_map(3).size_local + mesh.topology.index_map(3).num_ghosts
    cell_tags = dolfinx.mesh.meshtags(
        mesh,
        3,
        np.arange(cells, dtype=np.int32),
        np.ones(cells, dtype=np.int32),
    )
    V = dolfinx.fem.functionspace(mesh, ("DG", 0, (3,)))

    def constant(direction):
        f = dolfinx.fem.Function(V)
        f.x.array[:] = np.tile(direction, f.x.array.size // 3)
        return f

    case = SimpleNamespace(
        geometry=SimpleNamespace(mesh=mesh, facet_tags=geo.ffun, markers=geo.markers),
        cell_tags=cell_tags,
        f0=constant([1.0, 0.0, 0.0]),
        s0=constant([0.0, 1.0, 0.0]),
        n0=constant([0.0, 0.0, 1.0]),
    )
    # this mesh has no valve plugs, and the anterior direction only needs a point on that
    # side of the heart
    t = rodero.durrer_activation_times(case, anterior_point=np.array([0.0, 0.1, 0.0]))
    n = t.function_space.dofmap.index_map.size_local
    values = t.x.array[:n]
    assert np.all(np.isfinite(values))
    # the global minimum, not this rank's
    assert comm.allreduce(float(values.min()), op=MPI.MIN) == pytest.approx(130.0, abs=1e-9)


def _tiny_case(ep_module, lat):
    """A one-element case with the fields ``make_ep_solver`` reads: 8 P1 nodes."""
    mesh = dolfinx.mesh.create_unit_cube(MPI.COMM_WORLD, 1, 1, 1)
    f0 = dolfinx.fem.Function(dolfinx.fem.functionspace(mesh, ("DG", 0, (3,))))
    f0.x.array[:] = np.tile([1.0, 0.0, 0.0], f0.x.array.size // 3)
    myocardium_mask = dolfinx.fem.Function(dolfinx.fem.functionspace(mesh, ("DG", 0)))
    myocardium_mask.x.array[:] = 1.0
    names = {*ep_module.state, *ep_module.missing}
    steady = {
        name: float(ep_module.init_state_values()[ep_module.state[name]])
        if name in ep_module.state
        else 0.0
        for name in names
    }
    return SimpleNamespace(
        geometry=SimpleNamespace(mesh=mesh),
        celltype=np.zeros(lat.size),
        initial_states={c: steady for c in case_module.CELLTYPES},
        lat_ms=lat,
        f0=f0,
        myocardium_mask=myocardium_mask,
        ep_scales={},
    )


def _p1(case, values):
    W = dolfinx.fem.functionspace(case.geometry.mesh, ("Lagrange", 1))
    f = dolfinx.fem.Function(W)
    f.x.array[:] = values
    return f


def test_re_takes_the_given_activation_time(split_modules):
    from beat.reaction_eikonal import FootCurrentODESolver

    from simcardemsx.controller import dolfin_ode_solver

    ep_module = split_modules["zetasplit"].ep
    lat = np.arange(8, dtype=float) * 3.0
    case = _tiny_case(ep_module, lat)
    # the given times, not the case's LAT
    t_a = _p1(case, 100.0 + lat)
    for mode in ("re+", "re-"):
        with pytest.raises(ValueError, match="t_a"):
            rodero.make_ep_solver(case, ep_module, {}, mode)
    solver, no_conductivity = rodero.make_ep_solver(case, ep_module, {}, "re-", t_a=t_a)
    assert isinstance(solver.ode, FootCurrentODESolver)
    assert solver.pde is None
    assert no_conductivity is None
    np.testing.assert_array_equal(solver.ode._t_a, 100.0 + lat)
    ode = dolfin_ode_solver(solver)
    row = ode.parameters[ep_module.parameter_index("i_Stim_Amplitude")]
    assert np.all(row == 0.0)
    # re+ keeps the PDE; lat-stimulus is the plain monodomain solver, with its stimulus
    with_pde, with_conductivity = rodero.make_ep_solver(case, ep_module, {}, "re+", t_a=t_a)
    assert with_pde.pde is not None
    assert isinstance(with_conductivity, PulledBackConductivity)
    # pulled back in the myocardium only: the valve plugs keep the reference M
    assert with_conductivity.mask is case.myocardium_mask
    plain, plain_conductivity = rodero.make_ep_solver(case, ep_module, {}, "lat-stimulus")
    assert isinstance(plain_conductivity, PulledBackConductivity)
    assert not isinstance(plain.ode, FootCurrentODESolver)
    amplitude = plain.ode.parameters[ep_module.parameter_index("i_Stim_Amplitude")]
    assert np.all(amplitude != 0.0)
    start = plain.ode.parameters[ep_module.parameter_index("i_Stim_Start")]
    np.testing.assert_array_equal(start, lat)
    # Every mode is built under Strang splitting, which the physics records
    for built in (solver, with_pde, plain):
        assert built.splitting == "strang"


@pytest.mark.slow
def test_re_fires_again_after_one_period(split_modules):
    """Review Focus 5: with ``period=PCL_MS`` the foot current fires again 800 ms later."""
    ep_module = split_modules["zetasplit"].ep
    case = _tiny_case(ep_module, np.full(8, 10.0))
    solver, _ = rodero.make_ep_solver(case, ep_module, {}, "re-", t_a=_p1(case, np.full(8, 10.0)))
    ode = solver.ode.ode
    v_index = ep_module.state_index("v")
    dt, t, rises = 0.05, 0.0, []
    previous = ode.values[v_index].max()
    while t < 815.0:
        solver.ode.step(t, dt)
        t += dt
        v = ode.values[v_index].max()
        if previous < 0.0 <= v:
            rises.append(t)
        previous = v
    assert len(rises) == 2, rises
    assert abs(rises[0] - 10.0) < 5.0
    assert abs(rises[1] - rises[0] - case_module.PCL_MS) < 2.0


def test_the_pulled_back_conductivity_is_physics(fake_case):
    physics = _physics(fake_case)
    assert physics["ep"]["conductivity"] == "pulled_back"
    assert physics["ep"]["conductivity_mask"] == "myocardium"
    for key in ("conductivity", "conductivity_mask"):
        without = copy.deepcopy(physics)
        del without["ep"][key]
        assert physics_hash(without) != physics_hash(physics)


def test_physics_records_the_ep_numerics(fake_case):
    ep = _physics(fake_case)["ep"]
    assert ep["cell_scheme"] == "conservative_rush_larsen_2"
    assert ep["splitting"] == "strang"
    assert "theta" not in ep


def test_the_ep_physics_holds_no_none(fake_case):
    """A ``None`` setting (the old ``theta`` default) is no setting: the hash would not
    move with it. Only the ``ep`` block is walked, other blocks may hold a legitimate None."""

    def walk(value, path):
        if isinstance(value, dict):
            for key, item in value.items():
                yield from walk(item, f"{path}.{key}")
        elif isinstance(value, (list, tuple)):
            for i, item in enumerate(value):
                yield from walk(item, f"{path}[{i}]")
        elif value is None:
            yield path

    assert list(walk(_physics(fake_case)["ep"], "ep")) == []


# ---------------------------------------------------------------------------
# post.py: the activation time and --media
# ---------------------------------------------------------------------------


def test_summarise_reports_the_ep_mode_and_the_activation_time(synthetic_log):
    columns = post.read_columns(synthetic_log)
    plain = post.summarise(columns, None, {}, t_end_ms=10.0)
    assert plain["ep"] is None
    assert "total_activation_ms" not in plain
    summary = post.summarise(
        columns,
        None,
        {},
        t_end_ms=10.0,
        ep="re+",
        total_activation_ms=81.5,
    )
    assert summary["ep"] == "re+"
    assert summary["total_activation_ms"] == 81.5
    lat = post.summarise(columns, None, {}, t_end_ms=10.0, ep="lat-stimulus")
    assert lat["ep"] == "lat-stimulus"
    assert "total_activation_ms" not in lat


def _tiny_frames(n=3):
    from mpi4py import MPI

    mesh = dolfinx.mesh.create_unit_cube(MPI.COMM_WORLD, 2, 2, 2)
    n_vertices = mesh.geometry.x.shape[0]
    rng = np.random.default_rng(0)
    frames = [
        (2.0 * i, 0.01 * i * rng.random((n_vertices, 3)), -90.0 + 130.0 * rng.random(n_vertices))
        for i in range(n)
    ]
    return mesh, frames


def _run_folder(tmp_path):
    run = tmp_path / "run"
    (run / "post").mkdir(parents=True)
    (run / "config.resolved.toml").write_text('ep_mode = "re+"\n')
    (run / "post" / "pv_loops.png").write_bytes(b"pv")
    (run / "post" / "ecg.png").write_bytes(b"ecg")
    return run


def test_media_skip_without_pyvista(tmp_path, monkeypatch):
    mesh, frames = _tiny_frames()
    run, media = _run_folder(tmp_path), tmp_path / "media"
    monkeypatch.setitem(sys.modules, "pyvista", None)
    with pytest.warns(UserWarning, match="pyvista is not available: the media are skipped"):
        post.write_media(media, mesh, frames, run, ["post.py", "--media"], view_direction=None)
    assert not (media / "rodero_heart.gif").exists()
    assert not media.exists()


def test_media_writes_the_gif_the_copies_and_the_provenance(tmp_path, monkeypatch):
    pytest.importorskip("pyvista")
    imageio = pytest.importorskip("imageio")
    mesh, frames = _tiny_frames(5)
    run, media = _run_folder(tmp_path), tmp_path / "media"
    seen = []

    def drawing_provenance():
        seen.append(sorted(p.name for p in media.glob("*")) if media.exists() else [])
        return {"git_commit": "abc123", "git_dirty": False}

    monkeypatch.setattr(post, "drawing_provenance", drawing_provenance)
    post.write_media(
        media,
        mesh,
        frames,
        run,
        ["post.py", "--media"],
        view_direction=np.array([1.0, 0.0, 0.0]),
    )
    assert seen == [[]]
    gif = media / "rodero_heart.gif"
    assert gif.stat().st_size <= 2_000_000
    shape = imageio.v3.improps(gif).shape
    assert shape[0] == 5
    assert shape[2] <= 640
    assert (media / "rodero_pv_loops.png").read_bytes() == b"pv"
    assert (media / "rodero_ecg.png").read_bytes() == b"ecg"
    data = json.loads((media / "provenance.json").read_text())
    assert data["provenance"]["git_commit"] == "abc123"
    assert "rodero_05" in data["runs"]


def test_media_strides_to_at_most_100_frames(tmp_path, monkeypatch):
    mesh, frames = _tiny_frames(1)
    frames = frames * 250
    run, media = _run_folder(tmp_path), tmp_path / "media"
    shown = []
    monkeypatch.setattr(post, "media_available", lambda: True)
    monkeypatch.setattr(
        post,
        "animate",
        lambda path, meshes, frame, n, **kw: shown.append(n),
    )
    post.write_media(media, mesh, frames, run, ["post.py"], view_direction=None)
    assert shown == [84]  # a stride of 3 over 250 frames


def test_plot_ecg_gives_every_lead_its_own_y_axis(tmp_path):
    pytest.importorskip("matplotlib")
    leads = [lead for row in post.ECG_LAYOUT for lead in row]
    rows = [
        {"t_ms": float(i), **{lead: (k + 1) * float(i) for k, lead in enumerate(leads)}}
        for i in range(5)
    ]
    captured = []
    from matplotlib.figure import Figure

    original = Figure.savefig
    Figure.savefig = lambda self, *a, **k: captured.append(self)  # type: ignore[method-assign]
    try:
        post.plot_ecg(rows, tmp_path / "ecg.png")
    finally:
        Figure.savefig = original  # type: ignore[method-assign]
    tops = [ax.get_ylim()[1] for ax in captured[0].axes]
    assert len(set(round(t, 6) for t in tops)) == len(tops)


def test_settling_reaches_the_static_equilibrium(split_modules):
    """The settled start on the D1/D2 element, under a constant tension at rest:
    repeating the solve at rest, inertia and damping included, ends where a
    ``StaticProblem`` of the same model and inputs lands in one solve, which one dynamic
    solve alone is far from; every solve is accepted, so the backend's stretch is the
    settled one. Settling refuses a backend whose step is not frozen, and gives up after
    ``max_solves``."""
    import pulse
    from conftest import SNES_ATOL, _dynamic_mechanics

    from simcardemsx.backends import GeneratedActivation

    _, mech = split_modules["zetasplit"]
    problem, backend = _dynamic_mechanics(mech, dt_ms=2.0)
    reference = GeneratedActivation(
        mech,
        problem.geometry.mesh,
        problem.model.material.f0,
        quadrature_degree=2,
    )
    petsc_options = pulse.StaticProblem.default_parameters()["petsc_options"]
    petsc_options["snes_atol"] = SNES_ATOL
    static = pulse.StaticProblem(
        model=dataclasses.replace(problem.model, active=reference),
        geometry=problem.geometry,
        bcs=problem.bcs,
        parameters={"petsc_options": petsc_options},
    )
    for b in (backend, reference):
        for name, value in {"XS": 0.01, "XW": 0.005}.items():  # gate 4's peak inputs
            b.inputs[name].x.array[:] = value

    backend.begin_step(0.0, 2.0)
    with pytest.raises(ValueError, match="frozen"):
        rodero.settle_at_rest(problem, backend, rtol=1e-9, window=1, max_solves=10)
    backend.begin_step(0.0, 0.0)
    with pytest.raises(ValueError, match="window"):
        rodero.settle_at_rest(problem, backend, rtol=1e-9, window=0, max_solves=10)

    with pytest.raises(RuntimeError, match="of 1 solves"):
        rodero.settle_at_rest(problem, backend, rtol=1e-9, window=1, max_solves=1)
    one_solve = problem.u.x.array.copy()
    changes = rodero.settle_at_rest(problem, backend, rtol=1e-9, window=10, max_solves=5000)

    assert static.solve()
    reference.post_solve()
    settled = static.u.x.array
    scale = np.abs(settled).max()
    assert scale > 1e-5  # 0.1 % of the 1 cm element: the tension does move it
    assert max(changes[-10:]) <= 1e-9 < changes[0]
    assert np.abs(one_solve - settled).max() > 1e-2 * scale
    np.testing.assert_allclose(problem.u.x.array, settled, rtol=0, atol=1e-7 * scale)
    np.testing.assert_allclose(
        backend.lmbda_prev.x.array,
        reference.lmbda_prev.x.array,
        rtol=1e-7,
    )


def test_the_settling_tolerance_is_physics(fake_case, monkeypatch):
    before = _physics(fake_case)
    assert before["start"] == {
        "settle_rtol": rodero.SETTLE_RTOL,
        "settle_window": rodero.SETTLE_WINDOW,
        "settle_max_solves": rodero.SETTLE_MAX_SOLVES,
    }
    monkeypatch.setattr(rodero, "SETTLE_RTOL", rodero.SETTLE_RTOL / 10)
    assert physics_hash(_physics(fake_case)) != physics_hash(before)


def test_settling_does_not_stop_at_a_turning_point():
    """One solve that barely moves ``u``, as at an oscillation's turning point, is not
    rest: settling stops only after ``window`` such solves in a row."""
    steps = [1.0, 1e-9, 0.5, 1e-9, 1e-9, 1e-9]
    u = SimpleNamespace(x=SimpleNamespace(array=np.array([10.0, -2.0])))

    def solve() -> bool:
        u.x.array = u.x.array + steps.pop(0)
        return True

    problem: Any = SimpleNamespace(u=u, solve=solve)
    backend: Any = SimpleNamespace(dt=SimpleNamespace(value=0.0), post_solve=lambda: None)
    changes = rodero.settle_at_rest(problem, backend, rtol=1e-6, window=3, max_solves=10)
    assert len(changes) == 6
    assert changes[1] < 1e-6 < changes[2]
    assert not steps
