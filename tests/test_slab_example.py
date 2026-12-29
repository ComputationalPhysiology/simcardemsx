"""The slab example (``examples/slab/main.py``) with a
crossbridge contraction model: its output, its restart, and its ``post.py``.

The example runs as a subprocess from its own directory, as it is meant to be run: its
paths (``../odefiles``, ``generated_odes/``) are relative to that directory, and it sets
the root logger and dolfinx's log to DEBUG for the whole process.

Gate R4 is :func:`test_slab_restart_matches_the_uninterrupted_run`: 4 ms straight
against 2 ms followed by ``--restart`` to 4 ms, compared bit for bit.
"""

import csv
import hashlib
import importlib
import inspect
import json
import os
import shutil
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path
from types import ModuleType

import beat
import io4dolfinx
import numpy as np
import pulse
import pytest

from simcardemsx.checkpoint import IO_BACKEND, physics_hash
from simcardemsx.results import RESULTS, read_resolved_settings, read_results

#: Run by one process: it starts processes, writes files or reads caches of its own.
pytestmark = pytest.mark.serial

EXAMPLES = Path(__file__).parent.parent / "examples"
EXAMPLE_DIR = EXAMPLES / "slab"
CAISPLIT = "../odefiles/ToRORd_dynCl_endo_caisplit.ode"
#: The crossbridge path every run below takes, at a mechanics step of 1 ms.
CROSSBRIDGE = (
    "--crossbridge",
    "Land2017",
    "--scheme",
    "stabilized",
    "--odefile",
    CAISPLIT,
    "--dt-mech",
    "1",
)
#: What ``post.py`` writes into ``post/``.
POST_FILES = (
    "fields.bp",
    "traces.csv",
    "ep_volume_averages.png",
    "ep_point_traces.png",
    "mech_volume_averages.png",
    "mech_point_traces.png",
    "log.png",
)
POST_DATA_FILES = ("fields.bp", "traces.csv")
RESULT_NAMES = ("v", "cai", "u", "lmbda", "tension_kPa", "stiffness_kPa")
#: Two hash seeds under which gotranx before 2.2.0 generated the Ca_i split's EP states
#: in different orders. R4 checkpoints under one and restarts under the other, as a
#: user's next process may.
SEED_FIRST, SEED_RESTART = "1", "3"


def _run_example(
    *args: str,
    output_dir: Path,
    seed: str | None = None,
    ranks: str | None = None,
) -> subprocess.CompletedProcess:
    """``main.py`` with ``args``, in the inherited environment, or with ``seed`` as its
    ``PYTHONHASHSEED``, and under ``mpirun -n ranks`` if ``ranks`` is given."""
    launcher = [] if ranks is None else ["mpirun", "-n", ranks]
    return subprocess.run(
        [*launcher, sys.executable, "main.py", *args, "--output-dir", str(output_dir)],
        cwd=EXAMPLE_DIR,
        capture_output=True,
        text=True,
        timeout=900,
        env=None if seed is None else {**os.environ, "PYTHONHASHSEED": seed},
    )


def _run_slab(
    *args: str,
    output_dir: Path,
    seed: str | None = None,
) -> subprocess.CompletedProcess:
    """The crossbridge slab with ``args`` appended (``--t-end``, ``--restart``, ...)."""
    return _run_example(*CROSSBRIDGE, *args, output_dir=output_dir, seed=seed)


def _run_post(
    output_dir: Path,
    *python_args: str,
    post_args: Sequence[str] = (),
) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, *python_args, "post.py", "--output-dir", str(output_dir), *post_args],
        cwd=EXAMPLE_DIR,
        capture_output=True,
        text=True,
        timeout=900,
    )


def _import(name: str) -> ModuleType:
    """``slab.<name>``, imported without running anything."""
    sys.path.insert(0, str(EXAMPLES))
    try:
        return importlib.import_module(f"slab.{name}")
    finally:
        sys.path.remove(str(EXAMPLES))


def _post() -> ModuleType:
    return _import("post")


def _composed() -> ModuleType:
    """``odefiles.composed``, the module the slab's ``main`` imports its cell model from,
    imported as it imports it."""
    sys.path.insert(0, str(EXAMPLES))
    try:
        return importlib.import_module("odefiles.composed")
    finally:
        sys.path.remove(str(EXAMPLES))


def _files(folder: Path) -> dict[str, bytes]:
    """Every file under ``folder``, by its path relative to it, with its bytes."""
    return {
        str(path.relative_to(folder)): path.read_bytes()
        for path in sorted(folder.rglob("*"))
        if path.is_file()
    }


def _raw_times(folder: Path, name: str) -> list[float]:
    """Every time ``results.h5`` holds ``name`` at, as io4dolfinx stores them."""
    from mpi4py import MPI

    times = io4dolfinx.read_timestamps(
        filename=folder / RESULTS,
        comm=MPI.COMM_WORLD,
        function_name=name,
        backend=IO_BACKEND,
    )
    return [float(t) for t in times]


def _ep_state_names(folder: Path) -> list[str]:
    """The EP state names of the process that wrote ``folder``'s checkpoint, in its
    order."""
    return json.loads((folder / "restart.json").read_text())["ep"]["state_names"]


def _results(folder: Path) -> dict[str, dict[float, np.ndarray]]:
    settings = read_resolved_settings(folder / "config.resolved.toml")
    return read_results(folder, _post().result_functions(settings))


@pytest.mark.slow
def test_slab_example_runs_a_crossbridge_model(tmp_path):
    """``--crossbridge Land2017`` on the Ca_i split, stabilized, reaches t_end, records the
    crossbridge backend in ``run.json``, and contracts: the Recorder's ``steps.csv`` has a
    row per mechanics step, and the tension is positive by the last one."""
    output_dir = tmp_path / "out"
    result = _run_slab("--t-end", "2", output_dir=output_dir)
    assert result.returncode == 0, result.stderr[-3000:]

    run = json.loads((output_dir / "run.json").read_text())
    assert run["reached_t_end"] is True
    assert run["failure"] is None
    assert run["backend"] == "crossbridge:Land2017"
    assert run["split"] == "caisplit"
    assert run["scheme"] == "stabilized"
    assert run["restart"] is False
    assert len(run["history"]) == 1

    with (output_dir / "steps.csv").open() as f:
        steps = list(csv.DictReader(f))
    assert [float(step["t_ms"]) for step in steps] == [0.0, 1.0, 2.0]
    assert float(steps[-1]["Ta_mean_kPa"]) > 0.0

    # One log.csv row per mechanics step and one at t = 0, and the CLIs' files.
    with (output_dir / "log.csv").open() as f:
        log = list(csv.reader(f))
    assert log[0] == ["t_ms", "newton_iterations", "lmbda_mean", "Ta_mean_kPa"]
    assert [float(row[0]) for row in log[1:]] == [0.0, 1.0, 2.0]
    for name in ("config.resolved.toml", RESULTS, "restart.h5", "restart.json", "timings.json"):
        assert (output_dir / name).exists(), name
    for name in RESULT_NAMES:
        assert _raw_times(output_dir, name) == [0.0, 1.0, 2.0], name
    # DataCollector's files are gone.
    assert not (output_dir / "lmbda_prev_mean.txt").exists()
    assert not (output_dir / "disp.bp").exists()


def test_slab_example_refuses_monolithic_with_crossbridge(tmp_path):
    """``--crossbridge`` with the default ``--scheme monolithic`` exits with the reason
    before anything is built or written."""
    output_dir = tmp_path / "out"
    result = _run_example("--crossbridge", "Land2017", "--odefile", CAISPLIT, output_dir=output_dir)

    assert result.returncode != 0
    assert "--scheme monolithic is not available with --crossbridge" in result.stderr
    assert not output_dir.exists()


@pytest.mark.slow
def test_slab_restart_matches_the_uninterrupted_run(tmp_path):
    """Gate R4: 4 ms straight, and 2 ms followed by ``--restart`` to 4 ms, give the same
    ``results.h5`` (every name, every time, bit for bit, and no time twice), the same
    ``log.csv`` and ``steps.csv`` byte for byte, and the same ``post/traces.csv``.

    The restart runs under another hash seed than the run it continues, as a user's next
    process may. Before gotranx 2.2.0 that also gave another EP state order; restoring
    states from another order by name is tested in test_checkpoint.py and
    test_checkpoint_backends.py."""
    straight, restarted = tmp_path / "a", tmp_path / "b"
    result = _run_slab("--t-end", "4", output_dir=straight, seed=SEED_RESTART)
    assert result.returncode == 0, result.stderr[-3000:]
    result = _run_slab("--t-end", "2", output_dir=restarted, seed=SEED_FIRST)
    assert result.returncode == 0, result.stderr[-3000:]
    written = _ep_state_names(restarted)
    result = _run_slab("--t-end", "4", "--restart", output_dir=restarted, seed=SEED_RESTART)
    assert result.returncode == 0, result.stderr[-3000:]
    restored = _ep_state_names(restarted)
    assert sorted(written) == sorted(restored)

    for name in RESULT_NAMES:
        assert _raw_times(restarted, name) == _raw_times(straight, name), name
    a, b = _results(straight), _results(restarted)
    assert sorted(a) == sorted(b) == sorted(RESULT_NAMES)
    for name in RESULT_NAMES:
        assert list(a[name]) == list(b[name]), name
        for t in a[name]:
            assert np.array_equal(a[name][t], b[name][t]), (name, t)
    assert a["u"][4.0].any(), "the slab did not move: the comparison is vacuous"

    for name in ("log.csv", "steps.csv"):
        assert (straight / name).read_bytes() == (restarted / name).read_bytes(), name

    run = json.loads((restarted / "run.json").read_text())
    assert run["restart"] is True
    assert run["reached_t_end"] is True
    assert len(run["history"]) == 2

    post = _post()
    post.main(["--output-dir", str(straight)])
    post.main(["--output-dir", str(restarted)])
    assert (straight / "post" / "traces.csv").read_bytes() == (
        restarted / "post" / "traces.csv"
    ).read_bytes()


#: Runs main.py with ``ResultsWriter.write`` failing on the mechanics fields at t = 3 ms:
#: inside mech_callback, after the step is accepted and its log row and recorder row
#: are written. The arguments after ``-c <script>`` are main.py's.
FAIL_IN_OUTPUT = """
import runpy, sys
from simcardemsx.results import ResultsWriter
write = ResultsWriter.write
def failing(self, t_ms, functions):
    if "u" in functions and t_ms == 3.0:
        raise RuntimeError("disk full")
    write(self, t_ms, functions)
ResultsWriter.write = failing
sys.argv = sys.argv[1:]
runpy.run_path("main.py", run_name="__main__")
"""


@pytest.mark.slow
def test_slab_failure_in_a_steps_output_restarts_from_the_last_checkpoint(tmp_path):
    """A failure in a step's output (here ``results.h5``, inside ``mech_callback``)
    follows an accepted step, so the run writes no end checkpoint at that step's end:
    its output is incomplete. The restart continues from the last periodic checkpoint
    and gives the uninterrupted run's files."""
    straight, failed = tmp_path / "a", tmp_path / "b"
    result = _run_slab("--t-end", "4", output_dir=straight)
    assert result.returncode == 0, result.stderr[-3000:]

    result = subprocess.run(
        [
            sys.executable,
            "-c",
            FAIL_IN_OUTPUT,
            "main.py",
            *CROSSBRIDGE,
            "--t-end",
            "4",
            "--checkpoint-every",
            "2",
            "--output-dir",
            str(failed),
        ],
        cwd=EXAMPLE_DIR,
        capture_output=True,
        text=True,
        timeout=900,
    )
    assert result.returncode != 0
    assert "disk full" in result.stderr
    assert json.loads((failed / "restart.json").read_text())["simcardemsx"]["t_ms"] == 2.0
    run = json.loads((failed / "run.json").read_text())
    assert "disk full" in run["failure"]
    assert run["t_fail_ms"] == 3.0

    result = _run_slab("--t-end", "4", "--restart", output_dir=failed)
    assert result.returncode == 0, result.stderr[-3000:]
    for name in RESULT_NAMES:
        assert _raw_times(failed, name) == _raw_times(straight, name), name
    a, b = _results(straight), _results(failed)
    for name in RESULT_NAMES:
        for t in a[name]:
            assert np.array_equal(a[name][t], b[name][t]), (name, t)
    for name in ("log.csv", "steps.csv"):
        assert (straight / name).read_bytes() == (failed / name).read_bytes(), name


def _odefile() -> Path:
    return EXAMPLES / "odefiles" / "ToRORd_dynCl_endo_caisplit.ode"


def test_physics_is_the_inputs_the_run_reads(tmp_path):
    """The physics hold the material pulse is given (in base units), beat's stimulus
    timing, and the ``.ode`` file by name and content, not by path; the run length and
    the output options are not in them."""
    slab = _import("main")
    args = slab.parse_args(["--odefile", str(_odefile()), "--scheme", "stabilized"])
    physics = slab.physics(args)

    material = slab.material_parameters()
    assert physics["mechanics"]["material"] == {
        "model": "HolzapfelOgden",
        "units": "SI base units (Pa)",
        **{name: float(value.to_base_units()) for name, value in material.items()},
    }
    assert physics["mechanics"]["material"]["a"] == 2280.0  # Pa
    defaults = inspect.signature(beat.stimulation.define_stimulus).parameters
    stimulus = physics["ep"]["stimulus"]
    assert stimulus["start_ms"] == defaults["start"].default
    assert stimulus["duration_ms"] == defaults["duration"].default
    assert physics["odefile"] == {
        "name": _odefile().name,
        "sha256": hashlib.sha256(_odefile().read_bytes()).hexdigest(),
    }
    for key in ("t_end", "output_dir", "save_every", "checkpoint_every", "restart"):
        assert key not in physics
    assert "output" not in physics

    # The same file elsewhere, and another run length, have the same physics.
    copy = tmp_path / _odefile().name
    copy.write_bytes(_odefile().read_bytes())
    elsewhere = slab.parse_args(
        ["--odefile", str(copy), "--scheme", "stabilized", "--t-end", "7"],
    )
    assert physics_hash(slab.physics(elsewhere)) == physics_hash(physics)
    other = slab.parse_args(["--odefile", str(_odefile()), "--scheme", "segregated"])
    assert physics_hash(slab.physics(other)) != physics_hash(physics)

    # What config.resolved.toml holds: the same, plus the path and the output options.
    resolved = slab.settings(args)
    assert resolved["odefile"]["path"] == str(_odefile())
    assert {key: value for key, value in resolved.items() if key not in slab.NOT_PHYSICS} == {
        **physics,
        "odefile": {**physics["odefile"], "path": str(_odefile())},
    }


def test_physics_hash_follows_the_material_pulse_is_given(monkeypatch):
    """A change to a material parameter that the run passes to pulse (here pulse's own
    default ``a_f``) changes the physics hash."""
    slab = _import("main")
    args = slab.parse_args(["--odefile", str(_odefile())])
    before = slab.physics(args)

    original = pulse.HolzapfelOgden.transversely_isotropic_parameters()
    changed = {**original, "a_f": pulse.Variable(2.0, "kPa")}
    monkeypatch.setattr(
        pulse.HolzapfelOgden,
        "transversely_isotropic_parameters",
        staticmethod(lambda: dict(changed)),
    )
    after = slab.physics(args)
    assert after["mechanics"]["material"]["a_f"] == 2000.0
    assert before["mechanics"]["material"]["a_f"] == float(original["a_f"].to_base_units())
    assert physics_hash(after) != physics_hash(before)


def _without(module: str) -> str:
    """A ``python -c`` script that runs ``post.py`` (its arguments after the script) with
    ``module`` made unimportable for the whole process."""
    return f"import sys; sys.modules[{module!r}] = None; import runpy; " + (
        "sys.argv = sys.argv[1:]; runpy.run_path('post.py', run_name='__main__')"
    )


@pytest.fixture(scope="module")
def crossbridge_run(tmp_path_factory) -> Path:
    """One 2 ms crossbridge run, shared by the ``post.py`` tests, which each copy it."""
    output_dir = tmp_path_factory.mktemp("crossbridge_run") / "out"
    result = _run_slab("--t-end", "2", output_dir=output_dir)
    assert result.returncode == 0, result.stderr[-3000:]
    return output_dir


@pytest.mark.slow
def test_slab_post_regenerates_the_plots(crossbridge_run, tmp_path):
    """After a 2 ms run, ``post.py`` exits 0 and writes every file of ``post/``, with a
    ``traces.csv`` row per saved time. Without matplotlib it still writes the data files
    and skips the plots with a warning; without pyvista, ``--media`` writes every file of
    ``post/`` and skips the media with a warning (as in CI's test job, which has neither
    pyvista nor imageio)."""
    output_dir = tmp_path / "out"
    shutil.copytree(crossbridge_run, output_dir)

    result = _run_post(output_dir, "-c", _without("matplotlib"))
    assert result.returncode == 0, result.stderr[-3000:]
    assert "the plots are skipped" in result.stderr
    for name in POST_DATA_FILES:
        assert (output_dir / "post" / name).exists(), name
    assert not list((output_dir / "post").glob("*.png"))

    result = _run_post(output_dir, "-c", _without("pyvista"), post_args=["--media"])
    assert result.returncode == 0, result.stderr[-3000:]
    assert "pyvista is not available: the media are skipped" in result.stderr
    for name in POST_FILES:
        assert (output_dir / "post" / name).exists(), name
    assert not (output_dir / "media" / "slab.gif").exists()

    result = _run_post(output_dir)
    assert result.returncode == 0, result.stderr[-3000:]
    for name in POST_FILES:
        assert (output_dir / "post" / name).exists(), name

    with (output_dir / "post" / "traces.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert [float(row["t_ms"]) for row in rows] == [0.0, 1.0, 2.0]
    with (output_dir / "log.csv").open() as f:
        log = list(csv.DictReader(f))
    # The volume averages are the run's own mesh means.
    for row, logged in zip(rows, log):
        assert float(row["lmbda_mean"]) == pytest.approx(float(logged["lmbda_mean"]), rel=1e-12)
        assert float(row["Ta_mean_kPa"]) == pytest.approx(float(logged["Ta_mean_kPa"]), rel=1e-12)
    assert float(rows[-1]["Ta_mean_kPa"]) > 0.0
    # Ca_i is traced and written to fields.bp, from every saved time on.
    for row in rows[1:]:
        for name in ("cai_point", "cai_mean"):
            assert np.isfinite(float(row[name])), (row["t_ms"], name)
    fields = output_dir / "post" / "fields.bp"
    assert any(b"cai" in p.read_bytes() for p in fields.glob("md.*"))


@pytest.mark.slow
def test_slab_post_media(crossbridge_run, tmp_path):
    """``post.py --media`` writes the run's GIF and ``provenance.json`` into
    ``<output-dir>/media`` by default, not into the committed ``examples/slab/media``."""
    pytest.importorskip("pyvista")
    imageio = pytest.importorskip("imageio")
    output_dir = tmp_path / "out"
    shutil.copytree(crossbridge_run, output_dir)
    committed = {path.name: path.read_bytes() for path in (EXAMPLE_DIR / "media").iterdir()}

    result = _run_post(output_dir, post_args=["--media"])
    assert result.returncode == 0, result.stderr[-3000:]
    gif = output_dir / "media" / "slab.gif"
    assert gif.stat().st_size < 2_000_000
    assert imageio.v3.improps(gif).shape[2] <= 640
    assert "slab" in json.loads((output_dir / "media" / "provenance.json").read_text())["runs"]
    for name in POST_FILES:
        assert (output_dir / "post" / name).exists(), name
    assert {path.name: path.read_bytes() for path in (EXAMPLE_DIR / "media").iterdir()} == committed


def _relative_difference(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.abs(a - b).max() / max(np.abs(b).max(), 1e-300))


@pytest.mark.slow
@pytest.mark.skipif(shutil.which("mpirun") is None, reason="needs mpirun")
def test_slab_in_parallel_matches_the_serial_run(tmp_path):
    """2 ms on two ranks followed by ``--restart`` on three to 4 ms give one process's
    ``results.h5``, ``log.csv`` and ``steps.csv`` to round-off of the parallel solves, so
    neither the output nor a checkpoint depends on the number of ranks."""
    args = [*CROSSBRIDGE, "--t-end"]
    serial, parallel = tmp_path / "serial", tmp_path / "parallel"
    result = _run_example(*args, "4", output_dir=serial)
    assert result.returncode == 0, result.stderr[-3000:]
    for ranks, more in (("2", ["2"]), ("3", ["4", "--restart"])):
        result = _run_example(*args, *more, output_dir=parallel, ranks=ranks)
        assert result.returncode == 0, result.stderr[-3000:]

    run = json.loads((parallel / "run.json").read_text())
    assert run["reached_t_end"] is True
    assert [process["n_ranks"] for process in run["history"]] == [2, 3]

    a, b = _results(parallel), _results(serial)
    assert sorted(a) == sorted(b) == sorted(RESULT_NAMES)
    for name in RESULT_NAMES:
        assert list(a[name]) == list(b[name]), name
        for t in a[name]:
            assert _relative_difference(a[name][t], b[name][t]) < 1e-6, (name, t)
    for name in ("log.csv", "steps.csv"):
        rows = [
            np.genfromtxt(folder / name, delimiter=",", names=True) for folder in (parallel, serial)
        ]
        assert rows[0].dtype.names == rows[1].dtype.names
        for column in rows[0].dtype.names:
            assert _relative_difference(rows[0][column], rows[1][column]) < 1e-6, (name, column)


@pytest.mark.slow
def test_slab_restart_at_or_past_t_end_does_nothing(tmp_path):
    """``--restart`` with ``--t-end`` at or before the checkpoint exits 0 without
    stepping: ``results.h5``'s times and ``log.csv`` are unchanged."""
    output_dir = tmp_path / "out"
    result = _run_slab("--t-end", "2", output_dir=output_dir)
    assert result.returncode == 0, result.stderr[-3000:]
    times = {name: _raw_times(output_dir, name) for name in RESULT_NAMES}
    log = (output_dir / "log.csv").read_bytes()
    steps = (output_dir / "steps.csv").read_bytes()

    for t_end in ("2", "1"):
        result = _run_slab("--t-end", t_end, "--restart", output_dir=output_dir)
        assert result.returncode == 0, result.stderr[-3000:]
        assert {name: _raw_times(output_dir, name) for name in RESULT_NAMES} == times
        assert (output_dir / "log.csv").read_bytes() == log
        assert (output_dir / "steps.csv").read_bytes() == steps
        run = json.loads((output_dir / "run.json").read_text())
        assert run["restart"] is True
        assert run["failure"] is None


@pytest.mark.slow
def test_slab_restart_refuses_other_physics(tmp_path):
    """``--restart`` with another ``--scheme`` exits non-zero, says the physics differ,
    and changes no file."""
    output_dir = tmp_path / "out"
    result = _run_slab("--t-end", "2", output_dir=output_dir)
    assert result.returncode == 0, result.stderr[-3000:]
    before = _files(output_dir)

    result = _run_example(
        *CROSSBRIDGE,
        "--t-end",
        "4",
        "--restart",
        "--scheme",
        "segregated",
        output_dir=output_dir,
    )
    assert result.returncode != 0
    assert "physics" in result.stderr
    assert _files(output_dir) == before


@pytest.mark.slow
def test_slab_refuses_existing_results_without_flags(tmp_path):
    """A second plain run into a folder with results is refused and changes no file;
    ``--overwrite`` replaces the results and keeps a file of the user's."""
    output_dir = tmp_path / "out"
    result = _run_slab("--t-end", "1", output_dir=output_dir)
    assert result.returncode == 0, result.stderr[-3000:]
    before = _files(output_dir)

    result = _run_slab("--t-end", "1", output_dir=output_dir)
    assert result.returncode != 0
    assert "--overwrite" in result.stderr
    assert _files(output_dir) == before

    (output_dir / "notes.txt").write_text("mine\n")
    result = _run_slab("--t-end", "2", "--overwrite", output_dir=output_dir)
    assert result.returncode == 0, result.stderr[-3000:]
    assert (output_dir / "notes.txt").read_text() == "mine\n"
    assert _raw_times(output_dir, "u") == [0.0, 1.0, 2.0]
    run = json.loads((output_dir / "run.json").read_text())
    assert run["reached_t_end"] is True
    assert len(run["history"]) == 1


def test_ep_option_is_physics():
    """``--ep`` changes the EP model, so it moves the physics hash (and the setting is
    not hidden behind the ``ep`` key of ``model_settings()``)."""
    slab = _import("main")
    BASE = ["--odefile", str(_odefile())]
    default = physics_hash(slab.physics(slab.parse_args(BASE)))
    assert physics_hash(slab.physics(slab.parse_args([*BASE, "--ep", "monodomain"]))) == default
    for mode in ("re+", "re-"):
        assert physics_hash(slab.physics(slab.parse_args([*BASE, "--ep", mode]))) != default


def test_eikonal_settings_are_physics():
    slab = _import("main")
    BASE = ["--odefile", str(_odefile())]
    eikonal = slab.physics(slab.parse_args(BASE))["ep"]["eikonal"]
    assert eikonal["cv_mm_per_ms"] == {
        "fibre": slab.CV_F,
        "sheet": slab.CV_S,
        "normal": slab.CV_N,
    }
    assert eikonal["delay_ms"] == slab.STIM_DELAY_MS
    assert eikonal["source"] == "stimulus box"
    assert set(eikonal["foot"]) == {"A", "tau_F", "V_th", "duration"}


@pytest.mark.slow
@pytest.mark.parametrize("mode", ["re+", "re-"])
def test_slab_runs_reaction_eikonal(tmp_path, mode):
    result = _run_slab("--ep", mode, "--t-end", "2", output_dir=tmp_path / "o")
    assert result.returncode == 0, result.stderr[-3000:]
    run = json.loads((tmp_path / "o" / "run.json").read_text())
    assert run["reached_t_end"]
    assert run["ep"] == mode
    timings = json.loads((tmp_path / "o" / "timings.json").read_text())
    assert (timings["ep_pde_s"] == 0.0) == (mode == "re-")


def test_physics_records_the_ep_numerics():
    slab = _import("main")
    ep = slab.physics(slab.parse_args(["--odefile", str(_odefile())]))["ep"]
    assert ep["cell_scheme"] == "conservative_rush_larsen_2"
    assert ep["splitting"] == "strang"
    assert "theta" not in ep


def test_the_pulled_back_conductivity_is_physics():
    """The key is in the physics, and removing it moves the hash, so a checkpoint from
    before the pulled-back conductivity is refused."""
    import copy

    from simcardemsx.checkpoint import physics_hash

    slab = _import("main")
    physics = slab.physics(slab.parse_args(["--odefile", str(_odefile())]))
    assert physics["ep"]["conductivity"] == "pulled_back"
    without = copy.deepcopy(physics)
    del without["ep"]["conductivity"]
    assert physics_hash(without) != physics_hash(physics)


def test_the_conductivity_option_is_physics():
    """``--conductivity reference`` moves the hash and is recorded under ``ep``, where the
    run reads it; the default is the pulled-back conductivity."""
    from simcardemsx.checkpoint import physics_hash

    slab = _import("main")
    BASE = ["--odefile", str(_odefile())]
    default = slab.physics(slab.parse_args(BASE))
    explicit = slab.physics(slab.parse_args([*BASE, "--conductivity", "pulled_back"]))
    reference = slab.physics(slab.parse_args([*BASE, "--conductivity", "reference"]))
    assert physics_hash(explicit) == physics_hash(default)
    assert physics_hash(reference) != physics_hash(default)
    assert reference["ep"]["conductivity"] == "reference"


@pytest.mark.slow
def test_slab_runs_with_the_reference_conductivity(tmp_path):
    result = _run_slab("--conductivity", "reference", "--t-end", "2", output_dir=tmp_path / "o")
    assert result.returncode == 0, result.stderr[-3000:]
    run = json.loads((tmp_path / "o" / "run.json").read_text())
    assert run["reached_t_end"]
    restart = json.loads((tmp_path / "o" / "restart.json").read_text())
    assert restart["conductivity"]["kind"] == "reference"


def test_split_and_odefile_are_exclusive():
    slab = _import("main")
    with pytest.raises(SystemExit):
        slab.parse_args(["--split", "cai", "--odefile", str(_odefile())])


def test_the_default_is_the_composed_zeta_split():
    slab = _import("main")
    args = slab.parse_args([])
    assert (args.split, args.odefile, args.dt_mech, args.t_end) == ("zeta", None, 1.0, 400.0)
    assert args.output_dir == Path("output/torord_land_zeta")
    assert slab.parse_args(["--odefile", str(_odefile())]).split is None


@pytest.mark.slow
def test_composed_physics_holds_the_calibration_and_differs_from_the_hand_made_file():
    """Slow: composing the split fetches from odezoo (or its cache)."""
    pytest.importorskip("odezoo")
    slab = _import("main")
    composed = slab.physics(slab.parse_args(["--split", "zeta"]))
    hand_made = slab.physics(slab.parse_args(["--odefile", str(_odefile())]))
    model = composed["cell_model"]
    assert model["source"] == "composed" and model["split"] == "zeta"
    assert model["land_calibration"] == _composed().LAND_CALIBRATION
    assert model["initial_states"] == {"B": 1.0}
    assert hand_made["cell_model"] == {"source": "file"}
    assert physics_hash(composed) != physics_hash(hand_made)


@pytest.mark.parametrize("split", ["zeta", "catrpn", None])
def test_crossbridge_needs_the_cai_split(split, capsys):
    """``--crossbridge`` with a composed split other than ``cai`` (the default ``zeta``
    included, ``None``) is refused by the parser, with the reason."""
    slab = _import("main")
    argv = ["--crossbridge", "Land2017", "--scheme", "stabilized"]
    with pytest.raises(SystemExit):
        slab.parse_args([*argv, *(["--split", split] if split else [])])
    assert "--split cai" in capsys.readouterr().err
    assert slab.parse_args([*argv, "--split", "cai"]).split == "cai"
    assert slab.parse_args([*argv, "--odefile", str(_odefile())]).odefile == _odefile()


def test_composed_split_without_odezoo_exits_with_the_reason(monkeypatch):
    """A composed split with odezoo missing, or unable to fetch (offline), ends the run
    with the reason before anything is built, as ``prepare_run``'s refusals do."""
    slab = _import("main")
    args = slab.parse_args(["--split", "cai"])
    monkeypatch.setattr(_composed(), "odezoo", None)
    with pytest.raises(SystemExit, match="pip install odezoo"):
        slab.physics(args)
    monkeypatch.undo()

    def offline(split):
        raise RuntimeError("odezoo could not fetch the model torord_dyn_cl: no network")

    monkeypatch.setattr(_composed(), "torord_land", offline)
    with pytest.raises(SystemExit, match="Cannot compose the cai split: .*no network"):
        slab.physics(args)


@pytest.mark.slow
@pytest.mark.parametrize("split", ["zeta", "cai", "catrpn"])
def test_slab_runs_each_composed_split(split, tmp_path):
    pytest.importorskip("odezoo")
    result = _run_example("--split", split, "--t-end", "2", output_dir=tmp_path / "o")
    assert result.returncode == 0, result.stderr[-3000:]
    run = json.loads((tmp_path / "o" / "run.json").read_text())
    assert run["reached_t_end"] is True
    rows = list(csv.DictReader((tmp_path / "o" / "log.csv").open()))
    assert np.isfinite(float(rows[-1]["Ta_mean_kPa"]))
    # The slab starts at rest in its reference configuration: λ = 1 at t = 0, in
    # results.h5 as in log.csv, not the zero GeneratedActivation's outputs hold until its
    # first post_solve.
    assert float(rows[0]["lmbda_mean"]) == pytest.approx(1.0, abs=1e-12)
    lmbda = _results(tmp_path / "o")["lmbda"]
    assert lmbda[0.0] == pytest.approx(np.ones_like(lmbda[0.0]), abs=1e-12)


def _compare_splits() -> ModuleType:
    return _import("compare_splits")


def _fabricated_traces(scale: dict[str, float]) -> dict[str, dict[str, np.ndarray]]:
    """Traces of three splits on four times: zeta is a ramp per quantity, the others are
    zeta plus an offset at one time of ``scale[quantity]`` times zeta's range (max − min)."""
    t = np.array([0.0, 1.0, 2.0, 3.0])
    base = {
        "v_mean_mV": np.array([-80.0, -40.0, 20.0, -80.0]),
        "cai_mean": np.array([1.0, 2.0, 4.0, 1.0]),
        "Ta_mean_kPa": np.array([0.0, 5.0, 10.0, 2.0]),
        "lmbda_mean": np.array([1.0, 0.99, 0.9, 1.0]),
    }
    traces = {"zeta": {"t_ms": t, **base}}
    for split, offset in (("cai", 1.0), ("catrpn", 2.0)):
        traces[split] = {"t_ms": t}
        for name, values in base.items():
            shifted = values.copy()
            shifted[2] += offset * scale[name] * (values.max() - values.min())
            traces[split][name] = shifted
    return traces


def test_relative_differences_are_relative_to_the_range_of_the_zeta_split():
    """Each |difference| is divided by the zeta trace's range over the run, not by its
    largest |value|: λ stays near 1, so max|λ| would hide a shortening of 10%."""
    cs = _compare_splits()
    traces = _fabricated_traces(
        {"v_mean_mV": 0.01, "cai_mean": 0.02, "Ta_mean_kPa": 0.03, "lmbda_mean": 0.04},
    )
    diff = cs.relative_differences(traces)
    assert set(diff) == {"cai", "catrpn"}
    assert diff["cai"]["Ta_mean_kPa"] == pytest.approx(0.03)
    assert diff["cai"]["lmbda_mean"] == pytest.approx(0.04)  # 0.004 / range 0.1
    assert diff["cai"]["v_mean_mV"] == pytest.approx(0.01)
    assert diff["catrpn"]["cai_mean"] == pytest.approx(0.04)
    assert diff["catrpn"]["Ta_mean_kPa"] == pytest.approx(0.06)


def test_relative_differences_refuse_a_constant_reference():
    cs = _compare_splits()
    traces = _fabricated_traces(dict.fromkeys(cs.QUANTITIES, 0.01))
    traces["zeta"]["Ta_mean_kPa"] = np.full(4, 2.0)
    with pytest.raises(ValueError, match="Ta_mean_kPa"):
        cs.relative_differences(traces)


def test_relative_difference_series_skips_unsaved_times():
    cs = _compare_splits()
    traces = _fabricated_traces(
        {"v_mean_mV": 0.0, "cai_mean": 0.0, "Ta_mean_kPa": 0.1, "lmbda_mean": 0.0},
    )
    traces["cai"]["Ta_mean_kPa"][0] = np.nan
    traces["zeta"]["lmbda_mean"][1] = np.nan
    series = cs.difference_series(traces)["cai"]["Ta_mean_kPa"]
    assert np.isnan(series[0])
    assert series[2] == pytest.approx(0.1)
    assert cs.relative_differences(traces)["cai"]["Ta_mean_kPa"] == pytest.approx(0.1)
    assert np.isnan(cs.difference_series(traces)["cai"]["lmbda_mean"][1])


def test_compare_splits_figure_tells_the_differences_apart(tmp_path):
    """Five rows; in the last, one line per split and quantity, the colour by split and
    the line style by quantity, with a legend naming each split and each quantity."""
    pytest.importorskip("matplotlib")
    cs = _compare_splits()
    traces = _fabricated_traces(dict.fromkeys(cs.QUANTITIES, 0.01))
    path = tmp_path / "splits.png"
    fig = cs.write_figure(path, traces)
    assert path.stat().st_size > 1000
    assert len(fig.axes) == 5
    lines = fig.axes[4].get_lines()
    assert len(lines) == 2 * len(cs.QUANTITIES)
    styles = {(line.get_color(), line.get_linestyle()) for line in lines}
    assert len(styles) == len(lines)
    legend = {text.get_text() for text in fig.axes[4].get_legend().get_texts()}
    assert {"cai split", "catrpn split", "v", "cai", "Ta", "stretch"} <= legend, legend


def _done_run(folder: Path, t_end: float = 400.0, dt_mech: float = 1.0) -> None:
    folder.mkdir()
    (folder / "run.json").write_text(json.dumps({"failure": None}))
    (folder / "config.resolved.toml").write_text(f"t_end = {t_end!r}\ndt_mech = {dt_mech!r}\n")


def test_compare_splits_skips_the_done_runs_and_redoes_the_rest(tmp_path):
    cs = _compare_splits()
    _done_run(tmp_path / "zeta")
    interrupted = tmp_path / "cai"
    interrupted.mkdir()
    (interrupted / "run.json").write_text(json.dumps({"failure": "KeyboardInterrupt()"}))
    splits = ("zeta", "cai", "catrpn")
    assert cs.pending_splits(tmp_path, splits, t_end=400.0, dt_mech=1.0) == ["cai", "catrpn"]
    assert cs.pending_splits(tmp_path, splits, t_end=400.0, dt_mech=1.0, overwrite=True) == [
        "zeta",
        "cai",
        "catrpn",
    ]


@pytest.mark.parametrize(("t_end", "dt_mech"), [(2.0, 1.0), (400.0, 0.5)])
def test_compare_splits_refuses_a_done_run_of_another_length_or_step(tmp_path, t_end, dt_mech):
    """A finished run of another ``--t-end`` or ``--dt-mech`` is not reused: the comparison
    is refused, naming the run and ``--overwrite``, which redoes it."""
    cs = _compare_splits()
    _done_run(tmp_path / "zeta", t_end=t_end, dt_mech=dt_mech)
    with pytest.raises(ValueError, match="--overwrite") as refusal:
        cs.pending_splits(tmp_path, ("zeta", "cai"), t_end=400.0, dt_mech=1.0)
    assert str(tmp_path / "zeta") in str(refusal.value)
    assert cs.pending_splits(
        tmp_path,
        ("zeta", "cai"),
        t_end=400.0,
        dt_mech=1.0,
        overwrite=True,
    ) == ["zeta", "cai"]


def _demo_io() -> ModuleType:
    sys.path.insert(0, str(EXAMPLES))
    try:
        return importlib.import_module("demo_io")
    finally:
        sys.path.remove(str(EXAMPLES))


def _drawing_recorder(media: Path, monkeypatch, module) -> list[list[str]]:
    """Replace ``module.drawing_provenance`` by one that records which files ``media``
    held when it was called, and returns a clean provenance."""
    seen: list[list[str]] = []

    def drawing_provenance():
        seen.append(sorted(p.name for p in media.glob("*")) if media.exists() else [])
        return {"git_commit": "abc123", "git_dirty": False}

    monkeypatch.setattr(module, "drawing_provenance", drawing_provenance)
    return seen


def test_compare_splits_takes_the_drawing_provenance_before_writing_media(tmp_path, monkeypatch):
    """The media would make the tree dirty themselves, so the provenance of the code that
    draws them is taken before ``splits.png`` is copied (here without pyvista, so only the
    figure and ``provenance.json`` are written)."""
    cs, demo_io = _compare_splits(), _demo_io()
    root, media = tmp_path / "runs", tmp_path / "media"
    root.mkdir()
    (root / "splits.png").write_bytes(b"png")
    for split in ("zeta", "cai"):
        (root / split).mkdir()
        (root / split / "config.resolved.toml").write_text(f'split = "{split}"\n')
    monkeypatch.setattr(cs, "MEDIA", media)
    monkeypatch.setattr(demo_io, "media_available", lambda: False)
    seen = _drawing_recorder(media, monkeypatch, demo_io)
    cs.write_media(root, ("zeta", "cai"), ["compare_splits.py", "--media"])
    assert seen == [[]]
    data = json.loads((media / "provenance.json").read_text())
    assert data["provenance"] == {"git_commit": "abc123", "git_dirty": False}
    assert set(data["runs"]) == {"zeta", "cai"}
    assert (media / "splits.png").read_bytes() == b"png"


def test_post_takes_the_drawing_provenance_before_writing_the_gif(tmp_path, monkeypatch):
    post = _post()
    run, media = tmp_path / "run", tmp_path / "media"
    run.mkdir()
    (run / "config.resolved.toml").write_text('split = "zeta"\n')
    monkeypatch.setattr(post, "media_available", lambda: True)

    def animate(path, *args, **kwargs):  # as demo_io.animate, which makes its folder
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"gif")

    monkeypatch.setattr(post, "animate", animate)
    seen = _drawing_recorder(media, monkeypatch, post)
    frames = [(0.0, np.zeros((1, 3)), np.zeros(1))]
    post.write_media(media, None, frames, run, ["post.py", "--media"])
    assert seen == [[]]
    data = json.loads((media / "provenance.json").read_text())
    assert data["provenance"] == {"git_commit": "abc123", "git_dirty": False}
