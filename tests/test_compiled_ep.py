"""The EP half's step compiled by beat's C backend (``ode_model.compile_ep_scheme``)."""

import json
import types
from pathlib import Path

from mpi4py import MPI

import beat.c_backend
import dolfinx
import numpy as np
import pytest

from simcardemsx.controller import SimulationController
from simcardemsx.ode_model import EP_SCHEME, compile_ep_scheme

ODEFILE = Path(__file__).parent.parent / "examples" / "odefiles" / "ToRORd_dynCl_endo_zetasplit.ode"
DT = 0.05

#: Its tests edit or watch what is rank 0's under MPI; test_mpi.py has the parallel checks.
pytestmark = pytest.mark.serial


@pytest.fixture(scope="module")
def zeta_ep(split_modules):
    return split_modules["zetasplit"].ep


@pytest.fixture(scope="module")
def c_dir(tmp_path_factory):
    """One cache folder for the module's compiled steps, so each source and library is
    generated and compiled once."""
    return tmp_path_factory.mktemp("c_ep")


@pytest.fixture(scope="module")
def compiled(zeta_ep, c_dir):
    return compile_ep_scheme(ODEFILE, c_dir, zeta_ep)


def _points(ep, n=8):
    states = np.tile(ep.init_state_values()[:, None], (1, n))
    parameters = np.tile(ep.init_parameter_values()[:, None], (1, n))
    missing = np.zeros((len(ep.missing), n))
    missing[ep.missing["Zetas"]] = np.linspace(0, 0.02, n)
    missing[ep.missing["Zetaw"]] = np.linspace(0, 0.01, n)
    return states, parameters, missing


@pytest.mark.slow
def test_compiled_step_matches_numpy(zeta_ep, compiled):
    numpy_step = getattr(zeta_ep, EP_SCHEME)
    y_c, parameters, missing = _points(zeta_ep)
    y_np = y_c.copy()
    for i in range(8000):
        t = i * DT
        y_c = compiled(states=y_c, t=t, parameters=parameters, dt=DT, missing_variables=missing)
        y_np = numpy_step(states=y_np, t=t, parameters=parameters, dt=DT, missing_variables=missing)
        if (i + 1) % 200 == 0:
            scale = np.abs(y_np).max(axis=1)
            scale[scale == 0] = 1.0
            err = np.abs(y_c - y_np).max(axis=1) / scale
            assert err.max() <= 1e-10, (i, err.max())


def test_compiled_source_is_cached(zeta_ep, tmp_path, monkeypatch):
    first = compile_ep_scheme(ODEFILE, tmp_path, zeta_ep)
    states, parameters, missing = _points(zeta_ep, 2)

    def one_step(scheme):
        return scheme(
            states=states.copy(),
            t=0.0,
            parameters=parameters,
            dt=DT,
            missing_variables=missing,
        )

    expected = one_step(first)

    real = beat.c_backend.generate_c_code

    def refuse(*args, **kwargs):
        raise AssertionError("generate_c_code called")

    monkeypatch.setattr(beat.c_backend, "generate_c_code", refuse)
    second = compile_ep_scheme(ODEFILE, tmp_path, zeta_ep)
    np.testing.assert_array_equal(one_step(second), expected)

    stamp_file = tmp_path / "ep_model_c.json"
    stamp = json.loads(stamp_file.read_text())
    stamp["beat"] = "0.0.0"
    stamp_file.write_text(json.dumps(stamp))
    calls = []

    def counting(*args, **kwargs):
        calls.append(1)
        return real(*args, **kwargs)

    monkeypatch.setattr(beat.c_backend, "generate_c_code", counting)
    third = compile_ep_scheme(ODEFILE, tmp_path, zeta_ep)
    assert len(calls) == 1
    np.testing.assert_array_equal(one_step(third), expected)

    # a stamp written before the counts were recorded regenerates the source once (the
    # same source, returned without generating it again)
    source = (tmp_path / "ep_model.c").read_text()
    monkeypatch.setattr(
        beat.c_backend,
        "generate_c_code",
        lambda *args, **kwargs: calls.append(1) or source,
    )
    stamp = json.loads(stamp_file.read_text())
    del stamp["counts"]
    stamp_file.write_text(json.dumps(stamp))
    compile_ep_scheme(ODEFILE, tmp_path, zeta_ep)
    assert len(calls) == 2
    assert "counts" in json.loads(stamp_file.read_text())


def test_compiled_stamp_records_the_counts(zeta_ep, c_dir, compiled):
    """The stamp holds the C source's counts, which are the numpy module's."""
    stamp = json.loads((c_dir / "ep_model_c.json").read_text())
    assert stamp["counts"] == {
        "states": len(zeta_ep.state),
        "parameters": len(zeta_ep.parameter),
        "missing_variables": len(zeta_ep.missing),
    }


@pytest.mark.parametrize("kind", ["state", "parameter", "missing"])
def test_compiled_step_refuses_a_module_of_other_counts(zeta_ep, c_dir, compiled, kind):
    """A module with one name fewer than the source, the rest in the same order, would
    pass the index check and let the library read past its arrays: its count is refused
    (Review Focus 6)."""
    names = {"state": zeta_ep.state, "parameter": zeta_ep.parameter, "missing": zeta_ep.missing}
    last = max(names[kind], key=names[kind].__getitem__)
    names[kind] = {k: v for k, v in names[kind].items() if k != last}
    stand_in = types.SimpleNamespace(**names)
    plural = {"state": "states", "parameter": "parameters", "missing": "missing variables"}
    with pytest.raises(RuntimeError, match=f"{len(names[kind]) + 1} {plural[kind]}"):
        compile_ep_scheme(ODEFILE, c_dir, stand_in)


def test_compiled_step_refuses_a_name_it_lacks(zeta_ep, c_dir, compiled):
    """A module naming a parameter the source does not have is refused with
    ``RuntimeError`` naming it, not the library lookup's ``KeyError``."""
    parameter = {
        ("no_such_parameter" if index == 0 else name): index
        for name, index in zeta_ep.parameter.items()
    }
    stand_in = types.SimpleNamespace(
        state=zeta_ep.state,
        parameter=parameter,
        missing=zeta_ep.missing,
    )
    with pytest.raises(RuntimeError, match="no_such_parameter"):
        compile_ep_scheme(ODEFILE, c_dir, stand_in)


@pytest.mark.skipif(not beat.c_backend.openmp_available(), reason="needs OpenMP")
def test_threads_give_the_same_result_bit_for_bit(zeta_ep, c_dir, compiled):
    """The points are independent, so the OpenMP step on two and three threads gives the
    serial step's states bit for bit, over enough steps for an upstroke."""
    states, parameters, missing = _points(zeta_ep, 64)
    serial = states.copy()
    threaded = {n: states.copy() for n in (2, 3)}
    schemes = {n: compile_ep_scheme(ODEFILE, c_dir, zeta_ep, threads=n) for n in threaded}
    for i in range(400):
        kwargs = dict(t=i * DT, parameters=parameters, dt=DT, missing_variables=missing)
        serial = compiled(states=serial, **kwargs)
        for n, scheme in schemes.items():
            threaded[n] = scheme(states=threaded[n], **kwargs)
    for n in threaded:
        np.testing.assert_array_equal(threaded[n], serial)


def test_compiled_step_refuses_another_order(zeta_ep, c_dir, compiled):
    stand_in = types.SimpleNamespace(
        state=zeta_ep.state,
        parameter=zeta_ep.parameter,
        missing={"Zetas": 1, "Zetaw": 0},
    )
    with pytest.raises(RuntimeError, match="Zetas"):
        compile_ep_scheme(ODEFILE, c_dir, stand_in)


def test_threads_must_be_positive(zeta_ep, tmp_path):
    with pytest.raises(ValueError, match="threads"):
        compile_ep_scheme(ODEFILE, tmp_path, zeta_ep, threads=0)


def test_threads_need_openmp(zeta_ep, tmp_path, monkeypatch):
    monkeypatch.setattr(beat.c_backend, "openmp_available", lambda *a, **k: False)
    with pytest.raises(RuntimeError, match="OpenMP"):
        compile_ep_scheme(ODEFILE, tmp_path, zeta_ep, threads=2)


@pytest.mark.slow
def test_controller_with_compiled_ep_matches_numpy(
    split_modules,
    make_ep_solver,
    make_mechanics,
    compiled,
):
    modules = split_modules["zetasplit"]

    def run(fun):
        ep_solver, conductivity = make_ep_solver(
            modules.ep,
            dolfinx.mesh.create_unit_cube(MPI.COMM_WORLD, 3, 3, 3),
            fun=fun,
        )
        problem, backend = make_mechanics(
            modules.mechanics,
            dolfinx.mesh.create_unit_cube(MPI.COMM_WORLD, 1, 1, 1),
            quadrature_degree=2,
            scheme="monolithic",
        )
        controller = SimulationController(
            problem,
            ep_solver,
            backend,
            modules,
            1.0,
            DT,
            conductivity=conductivity,
        )
        for _ in range(5):
            controller.step()
        ode = ep_solver.ode
        return (
            ode.init_states.copy(),
            ode.missing_variables.copy(),
            ode.parameters.copy(),
            backend.states_prev.x.array.copy(),
        )

    reference = run(None)
    result = run(compiled)
    for a, b in zip(result, reference):
        np.testing.assert_allclose(a, b, rtol=0, atol=1e-9 * np.abs(b).max())
    assert np.abs(reference[1]).max() > 1e-8
