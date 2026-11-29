"""The BiV example's cell helpers (``circulation_biv.cells``): one steady state per
ToR-ORd cell type, parameters by name, the states a split half takes from the full
model, and the cached conductivity calibration. A two-state FitzHugh-Nagumo module
stands in for the cell model, so nothing here compiles or paces a real one, apart from
the slow test, which generates the composed model."""

import importlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

EXAMPLES = Path(__file__).parent.parent / "examples"
sys.path.insert(0, str(EXAMPLES))
try:
    cells = importlib.import_module("circulation_biv.cells")
    composed = importlib.import_module("odefiles.composed")
finally:
    sys.path.remove(str(EXAMPLES))


def _fhn():
    """A FitzHugh-Nagumo stand-in with ToR-ORd's ``celltype`` parameter."""

    def rush_larsen_2(states, t, dt, parameters):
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
        rush_larsen_2=rush_larsen_2,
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
        assert kw["fun"] is model.rush_larsen_2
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


def test_calibrate_reads_its_cache(monkeypatch, tmp_path):
    path = tmp_path / "calibration.json"
    content = {"conductivities": {"g_il": 1.0}, "velocities_mm_per_ms": {}, "scales": {}, "h_mm": 2}
    path.write_text(json.dumps(content))

    def boom(*a, **k):
        raise AssertionError("beat must not be called")

    monkeypatch.setattr(cells.calibrate_conductivities, "__call__", boom, raising=False)
    monkeypatch.setattr(cells, "calibrate_conductivities", boom)
    got = cells.calibrate(
        _fhn(),
        {},
        np.zeros(2),
        h_mm=2.0,
        dt_ms=0.05,
        targets_mm_per_ms=(0.6, 0.3),
        path=path,
    )
    assert got == content


@pytest.mark.slow
def test_full_cell_model_has_both_halves(tmp_path):
    pytest.importorskip("odezoo")
    from simcardemsx.ode_model import load_ode_modules

    odefile = composed.torord_land("zeta")
    full = cells.full_cell_model(odefile, tmp_path / "full")
    modules = load_ode_modules(odefile, tmp_path / "split")
    assert set(full.state) == set(modules.ep.state) | set(modules.mechanics.state)
    assert not getattr(full, "missing", {})
