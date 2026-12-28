"""What must hold for any number of ranks. Run it with ``mpirun -n 2`` (or 3) as well.

The references are functions of position or of the input mesh, never of a rank's own part.
"""

import importlib
import shutil
import subprocess
import sys
from pathlib import Path

from mpi4py import MPI

import dolfinx
import numpy as np
import pytest
from conftest import _f0

from simcardemsx.backends import GeneratedActivation
from simcardemsx.interpolation import TransferOperator
from simcardemsx.ode_model import EP_SCHEME, load_ode_modules
from simcardemsx.results import RESULTS, CsvLog, ResultsWriter, prepare_output, read_results

COMM = MPI.COMM_WORLD

_TINY_ODE = """
states("ep", v=0)
parameters("ep", a=1)
expressions("ep")
dv_dt = a

states("mechanics", XS=0)
expressions("mechanics")
dXS_dt = v - XS
"""


@pytest.fixture
def ode_file(tmp_path):
    path = tmp_path / "tiny.ode"
    if COMM.rank == 0:
        path.write_text(_TINY_ODE)
    COMM.barrier()
    return path


def test_rank_0_generates_and_every_rank_loads(ode_file, tmp_path, monkeypatch):
    import gotranx

    calls = []
    load_ode = gotranx.load_ode
    monkeypatch.setattr(gotranx, "load_ode", lambda f: calls.append(f) or load_ode(f))
    modules = load_ode_modules(ode_file, tmp_path / "generated")
    assert hasattr(modules.ep, EP_SCHEME)
    assert COMM.allgather(len(calls)) == [1] + [0] * (COMM.size - 1)


def test_a_failed_generation_raises_on_every_rank(ode_file, tmp_path, monkeypatch):
    import gotranx

    def fail(_):
        raise ValueError("cannot parse")

    monkeypatch.setattr(gotranx, "load_ode", fail)
    with pytest.raises(ValueError if COMM.rank == 0 else RuntimeError, match="cannot parse"):
        load_ode_modules(ode_file, tmp_path / "generated")


@pytest.mark.parametrize("source, target", [((3, 3, 3), (5, 4, 6)), ((5, 4, 6), (3, 3, 3))])
def test_transfer_between_independent_partitions_is_exact(source, target):
    """An affine field, between meshes that are not nested and whose parts do not match."""

    def affine(x):
        return 1.0 + 2.0 * x[0] - 3.0 * x[1] + 0.5 * x[2]

    V = dolfinx.fem.functionspace(dolfinx.mesh.create_unit_cube(COMM, *source), ("P", 1))
    W = dolfinx.fem.functionspace(dolfinx.mesh.create_unit_cube(COMM, *target), ("P", 1))
    u, w = dolfinx.fem.Function(V), dolfinx.fem.Function(W)
    u.interpolate(affine)
    TransferOperator(V, W).interpolate(u, w)
    np.testing.assert_allclose(w.x.array, affine(W.tabulate_dof_coordinates().T), atol=1e-12)


def test_recorder_sees_the_whole_mesh(split_modules, tmp_path):
    """Its means, extrema and snapshots are the mesh's, not rank 0's part's."""
    examples = Path(__file__).parents[1] / "examples"
    sys.path.insert(0, str(examples))
    try:
        record = importlib.import_module("scheme_comparison.record")
    finally:
        sys.path.remove(str(examples))
    mesh = dolfinx.mesh.create_unit_cube(COMM, 3, 3, 3)
    backend = GeneratedActivation(
        split_modules["caisplit"].mechanics,
        mesh,
        _f0(mesh),
        quadrature_degree=2,
    )
    regime = dict.fromkeys(record.REQUIRED_REGIME, 1.0)
    info = {**dict.fromkeys(record.REQUIRED_RUN_INFO, 1.0), "regime": regime}
    recorder = record.Recorder(backend, tmp_path, run_info=info, snapshot_every_ms=1.0)
    points = 4  # of the degree-2 rule on a tetrahedron
    assert recorder.weights.size == 6 * 27 * points
    assert recorder.weights.sum() == pytest.approx(1.0)

    backend.lmbda_prev.interpolate(lambda x: 1.0 + x[0])
    recorder.step(1.0, 1)
    _, _, mean, low, high, *_ = recorder.rows[-1]
    x = (5.0 - np.sqrt(5.0)) / 20.0  # the rule's smallest barycentric coordinate
    assert mean == pytest.approx(1.5)
    assert (low, high) == pytest.approx((1.0 + x / 3, 2.0 - x / 3))

    # The points of each input cell stay together: a cell spans at most 1/3 in x.
    cells = recorder.snaps["lmbda"][-1].reshape(-1, points)
    assert np.ptp(cells, axis=1).max() < 1 / 3
    everywhere = COMM.allgather(recorder.snaps["lmbda"][-1])
    assert all(np.array_equal(everywhere[0], other) for other in everywhere)


def test_output_folder_and_log_are_shared(tmp_path):
    folder = tmp_path / "run"
    assert prepare_output(folder, restart=False, overwrite=False, physics={}) == "create"
    log = CsvLog(folder / "log.csv", ["t_ms", "x"])
    log.start()
    log.append({"t_ms": 0.0, "x": 1.0})
    COMM.barrier()
    assert log.read() == [{"t_ms": 0.0, "x": 1.0}]
    with pytest.raises(ValueError, match="overwrite"):
        prepare_output(folder, restart=False, overwrite=False, physics={})
    assert prepare_output(folder, restart=False, overwrite=True, physics={}) == "wipe"
    assert not (folder / "log.csv").exists()


def _linear(comm, degree: int, t: float) -> dolfinx.fem.Function:
    mesh = dolfinx.mesh.create_unit_cube(comm, 3, 3, 3)
    f = dolfinx.fem.Function(dolfinx.fem.functionspace(mesh, ("Lagrange", degree)))
    f.interpolate(lambda x: t + x[0] + 10 * x[1] + 100 * x[2])
    return f


def test_a_results_file_of_another_partition_can_be_continued(tmp_path):
    """Rank 0 alone writes two Functions; every rank continues the file. Without
    :func:`~simcardemsx.checkpoint.adopt_layout`, the appended time reads back scrambled."""
    if COMM.rank == 0:
        alone = ResultsWriter(tmp_path, comm=MPI.COMM_SELF)
        for t in (0.0, 1.0):
            alone.write(t, {"u": _linear(MPI.COMM_SELF, 2, t), "v": _linear(MPI.COMM_SELF, 1, t)})
    COMM.barrier()

    functions = {"u": _linear(COMM, 2, 2.0), "v": _linear(COMM, 1, 2.0)}
    if COMM.size > 1:
        with pytest.raises(ValueError, match="holds .'v'."):
            ResultsWriter(tmp_path).resume({"u": functions["u"]})
    writer = ResultsWriter(tmp_path)
    writer.resume(functions)
    writer.write(2.0, functions)
    assert [p.name for p in sorted(tmp_path.iterdir())] == [RESULTS]

    saved = read_results(tmp_path, functions)
    for name, degree in (("u", 2), ("v", 1)):
        assert list(saved[name]) == [0.0, 1.0, 2.0]
        for t, values in saved[name].items():
            assert np.allclose(values, _linear(COMM, degree, t).x.array, rtol=0, atol=1e-12)


@pytest.mark.serial
@pytest.mark.skipif(shutil.which("mpirun") is None, reason="needs mpirun")
def test_an_error_on_one_rank_ends_every_rank(tmp_path):
    """The other rank waits in a barrier the failed one never reaches."""
    script = tmp_path / "script.py"
    script.write_text(
        "from mpi4py import MPI\n"
        "from simcardemsx.utils import run_collectively\n"
        "def main():\n"
        "    if MPI.COMM_WORLD.rank == 1:\n"
        "        raise ValueError('only here')\n"
        "    MPI.COMM_WORLD.barrier()\n"
        "run_collectively(main)\n",
    )
    result = subprocess.run(
        ["mpirun", "-n", "2", sys.executable, str(script)],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode != 0
    assert "only here" in result.stderr
