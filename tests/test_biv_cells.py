"""The BiV example's cell helpers (``circulation_biv.cells``): one steady state per
ToR-ORd cell type, parameters by name, the states a split half takes from the full
model, and the cached conductivity calibration. A two-state FitzHugh-Nagumo module
stands in for the cell model, so nothing here compiles or paces a real one, apart from
the slow test, which generates the composed model."""

import hashlib
import importlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

#: Run by one process: it starts processes, writes files or reads caches of its own.
pytestmark = pytest.mark.serial

EXAMPLES = Path(__file__).parent.parent / "examples"
sys.path.insert(0, str(EXAMPLES))
try:
    cells = importlib.import_module("circulation_biv.cells")
    composed = importlib.import_module("odefiles.composed")
finally:
    sys.path.remove(str(EXAMPLES))


def _fhn():
    """A FitzHugh-Nagumo stand-in with ToR-ORd's ``celltype`` parameter."""

    def step(states, t, dt, parameters):
        v, w = states
        return np.array([v + dt * (v - v**3 / 3 - w), w + dt * 0.08 * (v + 0.7 - 0.8 * w)])

    def init_state_values(**values):
        out = np.array([-1.0, 1.0])
        for k, x in values.items():
            out[{"v": 0, "cai": 1}[k]] = x
        return out

    def init_parameter_values(**values):
        out = np.array([0.0, 0.0])
        for k, x in values.items():
            out[{"celltype": 0, "i_Stim_Amplitude": 1}[k]] = x
        return out

    return SimpleNamespace(
        **{cells.EP_SCHEME: step},
        init_state_values=init_state_values,
        init_parameter_values=init_parameter_values,
        state={"v": 0, "cai": 1},
        parameter={"celltype": 0, "i_Stim_Amplitude": 1},
        state_index=lambda name: {"v": 0, "cai": 1}[name],
    )


def test_steady_states_one_per_cell_type_cached(monkeypatch, tmp_path):
    calls = []

    def recorder(**kw):
        calls.append(kw)
        return np.array([float(len(calls)), 0.0])

    monkeypatch.setattr(cells.beat.single_cell, "get_steady_state", recorder)
    model = _fhn()
    out = cells.steady_states(model, {}, tmp_path, period_ms=1000.0, dt_ms=0.05, beats=200)
    assert list(out) == list(cells.CELLTYPES.values())
    assert len(calls) == 3
    for (name, celltype), kw in zip(cells.CELLTYPES.items(), calls):
        assert kw["nbeats"] == 200
        assert kw["BCL"] == 1000.0
        assert kw["dt"] == 0.05
        assert kw["outdir"] == tmp_path / name
        assert kw["fun"] is getattr(model, cells.EP_SCHEME)
        assert kw["track_indices"] == [0, 1]
        assert kw["parameters"][model.parameter["celltype"]] == celltype


def test_cell_parameters_refuses_an_unknown_name():
    with pytest.raises(KeyError, match="no_such_parameter"):
        cells.cell_parameters(_fhn(), {"no_such_parameter": 1.0}, 0)


def test_states_by_name_takes_shared_states():
    full = SimpleNamespace(state={"a": 0, "b": 1, "c": 2})
    module = SimpleNamespace(
        state={"c": 0, "x": 1, "a": 2},
        init_state_values=lambda: np.array([10.0, 20.0, 30.0]),
    )
    out = cells.states_by_name(np.array([1.0, 2.0, 3.0]), full, module)
    np.testing.assert_array_equal(out, [3.0, 20.0, 1.0])


#: :func:`cells.calibrate`'s keywords in these tests, the BiV's own settings
CALIBRATION = dict(
    h_mm=2.0,
    dt_ms=0.05,
    targets_mm_per_ms=(0.6, 0.3, 0.17),
    rtol=0.02,
    start="Niederer",
)


def _inputs(values=None, **changes):
    kw = {**CALIBRATION, **changes}
    return cells.calibration_inputs(
        values or {},
        np.zeros(2),
        kw["h_mm"],
        kw["dt_ms"],
        kw["targets_mm_per_ms"],
        rtol=kw["rtol"],
        start=kw["start"],
        slab_dx_mm=cells.calibration_slab_dx(kw["h_mm"]),
    )


@pytest.mark.parametrize("h_mm", [1.0, 2.320491218216898, 3.0])
def test_calibration_slab_has_the_mesh_s_mean_edge(h_mm):
    """beat's slab built at the returned side has the EP mesh's mean edge, not 1.23 times
    it, as a slab of cubes of side h_mm has."""
    from mpi4py import MPI

    from beat.geometry import get_3D_slab_mesh

    ep_mesh = importlib.import_module("circulation_biv.ep_mesh")

    def slab(dx):
        return get_3D_slab_mesh(MPI.COMM_SELF, dx, max(10.0, 10.0 * dx), 2 * dx, 2 * dx)

    dx = cells.calibration_slab_dx(h_mm)
    assert ep_mesh.mean_edge_length(slab(dx)) == pytest.approx(h_mm, rel=1e-3)
    assert ep_mesh.mean_edge_length(slab(h_mm)) > 1.2 * h_mm
    assert dx < h_mm


def test_calibrate_reads_its_cache(monkeypatch, tmp_path):
    path = tmp_path / "calibration.json"
    content = {"conductivities": {"g_il": 1.0}, "velocities_mm_per_ms": {}, "scales": {}, "h_mm": 2}
    inputs = _inputs()
    fingerprint = hashlib.sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest()
    path.write_text(json.dumps({**content, "fingerprint": fingerprint, "inputs": inputs}))

    def boom(*a, **k):
        raise AssertionError("beat must not be called")

    monkeypatch.setattr(cells.calibrate_conductivities, "__call__", boom, raising=False)
    monkeypatch.setattr(cells, "calibrate_conductivities", boom)
    got = cells.calibrate(_fhn(), {}, np.zeros(2), **CALIBRATION, path=path)
    assert {k: got[k] for k in content} == content


@pytest.mark.parametrize("stored", [{"fingerprint": "other"}, {}])
def test_calibrate_recomputes_another_fingerprint(monkeypatch, tmp_path, stored):
    path = tmp_path / "calibration.json"
    path.write_text(json.dumps({"conductivities": {"g_il": 99.0}, **stored}))
    q = SimpleNamespace(to_base_units=lambda: SimpleNamespace(magnitude=2.0))
    calls = []

    def fake(*a, **k):
        calls.append(a)
        return SimpleNamespace(
            conductivities={"g_il": q},
            velocities={"longitudinal": 0.6},
            scales={"longitudinal": 1.0},
        )

    monkeypatch.setattr(cells, "calibrate_conductivities", fake)
    args = (_fhn(), {}, np.zeros(2))
    kw = dict(**CALIBRATION, path=path)
    got = cells.calibrate(*args, **kw)
    assert len(calls) == 1
    assert got["conductivities"] == {"g_il": 2.0}
    assert json.loads(path.read_text())["fingerprint"] == got["fingerprint"]
    cells.calibrate(*args, **kw)  # now the cache
    assert len(calls) == 1
    cells.calibrate(*args, **{**kw, "h_mm": 3.0})
    assert len(calls) == 2


def test_calibration_fingerprint_leaves_out_tref_only():
    """Land's ``Tref`` scales only the tension, which EP does not read, so runs of
    another ``--tref`` share the calibration; any other cell value, ``rtol`` or the start
    moves it."""
    reference = _inputs({"Tref": 120e3, "ca50_ref": 0.805})
    assert _inputs({"Tref": 480e3, "ca50_ref": 0.805}) == reference
    assert "Tref" not in reference["values"]
    assert _inputs({"Tref": 120e3, "ca50_ref": 0.9}) != reference
    assert _inputs({"Tref": 120e3, "ca50_ref": 0.805}, rtol=0.05) != reference
    assert _inputs({"Tref": 120e3, "ca50_ref": 0.805}, start="Bishop") != reference


def test_calibration_fingerprint_moves_with_the_cell_scheme(monkeypatch):
    """The calibration steps the cells with ``EP_SCHEME``, so another scheme is another
    calibration."""
    reference = _inputs({"ca50_ref": 0.805})
    monkeypatch.setattr(cells, "EP_SCHEME", "rush_larsen")
    assert _inputs({"ca50_ref": 0.805}) != reference


def test_full_cell_model_regenerates_for_another_scheme(monkeypatch, tmp_path):
    """The stamp holds the scheme, so a cached module of another scheme is not reused."""
    odefile = tmp_path / "decay.ode"
    odefile.write_text("parameters(k=1.0)\nstates(x=1.0)\ndx_dt = -k*x\n")
    full = cells.full_cell_model(odefile, tmp_path / "full")
    assert hasattr(full, cells.EP_SCHEME)
    monkeypatch.setattr(cells, "EP_SCHEME", "rush_larsen")
    full = cells.full_cell_model(odefile, tmp_path / "full")
    assert hasattr(full, "rush_larsen")


def test_calibrate_takes_rtol_and_start_and_writes_atomically(monkeypatch, tmp_path):
    """beat is given the three targets (fibres, sheets, sheet normal), the settings'
    ``rtol`` and starting conductivities, and the file is renamed into place from a
    temporary file in its own folder, which is gone after."""
    from beat.conductivities import default_conductivities

    seen: dict = {}

    def fake(*a, **k):
        seen.update(k, targets=a)
        return SimpleNamespace(conductivities={}, velocities={}, scales={})

    monkeypatch.setattr(cells, "calibrate_conductivities", fake)
    replaced = []
    real_replace = cells.os.replace

    def recording_replace(src, dst):
        replaced.append((Path(src), Path(dst)))
        real_replace(src, dst)

    monkeypatch.setattr(cells.os, "replace", recording_replace)
    path = tmp_path / "calibration.json"
    settings = {**CALIBRATION, "rtol": 0.05, "start": "Bishop"}
    cells.calibrate(_fhn(), {}, np.zeros(2), **settings, path=path)
    assert seen["targets"] == (0.6, 0.3, 0.17)
    assert seen["dx"] == cells.calibration_slab_dx(settings["h_mm"]) < settings["h_mm"]
    assert seen["rtol"] == 0.05
    assert seen["conductivities"] == default_conductivities("Bishop")
    assert [(src.parent, dst) for src, dst in replaced] == [(tmp_path, path)]
    assert sorted(tmp_path.iterdir()) == [path]


def test_steady_states_start_from_fresh_defaults(monkeypatch, tmp_path):
    seen = []

    def mutating(**kw):
        seen.append(np.array(kw["init_states"]))
        kw["init_states"][:] = 42.0  # beat paces in place
        return kw["init_states"].copy()

    monkeypatch.setattr(cells.beat.single_cell, "get_steady_state", mutating)
    model = _fhn()
    out = cells.steady_states(model, {}, tmp_path, period_ms=1000.0, dt_ms=0.05, beats=1)
    expected = model.init_state_values(**composed.initial_states(model))
    assert len(seen) == 3
    for s in seen:
        np.testing.assert_array_equal(s, expected)
    assert len({id(v) for v in out.values()}) == 3


@pytest.mark.slow
def test_full_cell_model_has_both_halves(tmp_path):
    pytest.importorskip("odezoo")
    from simcardemsx.ode_model import load_ode_modules

    odefile = composed.torord_land("zeta")
    full = cells.full_cell_model(odefile, tmp_path / "full")
    modules = load_ode_modules(odefile, tmp_path / "split")
    assert set(full.state) == set(modules.ep.state) | set(modules.mechanics.state)
    assert not getattr(full, "missing", {})
