"""The BiV's cell model: the unsplit composed ToR-ORd + Land, its steady state per
ToR-ORd cell type, and the conductivities calibrated against it.

The coupled run steps the two halves of the zeta split, but a steady state and a
conduction velocity are properties of the whole cell, so they are taken from the model
with no split, generated here (:func:`full_cell_model`) and cached beside its stamp.
Each half then takes its states from the full model by name (:func:`states_by_name`).
Both the pacing and the calibration use the numpy step: ``get_steady_state`` compiles it
with numba, and the calibration's slab has about 200 nodes.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import logging
import os
import sys
import time
from collections.abc import Mapping
from pathlib import Path
from types import ModuleType

import beat
import beat.single_cell
import gotranx
import numpy as np
from beat.conduction_velocity import calibrate_conductivities
from beat.conductivities import default_conductivities

from simcardemsx.ode_model import EP_SCHEME
from simcardemsx.utils import load_module_from_path

logger = logging.getLogger(__name__)

# ``examples/`` on the path, as ``main.py`` has it
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from odefiles import composed  # noqa: E402

sys.path.pop(0)

#: ToR-ORd's ``celltype`` parameter, which ``beat.utils.expand_layer_biv`` writes as is
CELLTYPES: dict[str, int] = {"endo": 0, "epi": 1, "mid": 2}

FULL_MODEL_FILE = "full_model.py"
FULL_STAMP_FILE = "full_model.json"


def full_cell_model(odefile: Path, outdir: Path) -> ModuleType:
    """The whole ``.ode`` file as one module, with ``EP_SCHEME``, loaded from ``outdir``.

    Like ``generate_ode_code``'s cache, it regenerates only when the stamp (the file's
    sha256 and gotranx's version) differs, and the stamp is written after the module.
    """
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    module_file = outdir / FULL_MODEL_FILE
    stamp_file = outdir / FULL_STAMP_FILE
    stamp = {
        "ode_sha256": hashlib.sha256(Path(odefile).read_bytes()).hexdigest(),
        "gotranx": importlib.metadata.version("gotranx"),
    }
    try:
        stored = json.loads(stamp_file.read_text())
    except (OSError, ValueError):
        stored = None
    if not (module_file.is_file() and stored == stamp):
        stamp_file.unlink(missing_ok=True)
        ode = gotranx.load_ode(odefile)
        code = gotranx.cli.gotran2py.get_code(ode, scheme=[gotranx.schemes.Scheme[EP_SCHEME]])
        module_file.write_text(code)
        stamp_file.write_text(json.dumps(stamp, indent=2) + "\n")
    return load_module_from_path("full_model", module_file)


def cell_parameters(model, values: Mapping[str, float], celltype: int) -> np.ndarray:
    """The model's parameters with ``values`` and ``celltype`` set, by name."""
    unknown = sorted(set(values) - set(model.parameter))
    if unknown:
        raise KeyError(f"The cell model declares no parameter {unknown}")
    return model.init_parameter_values(**values, celltype=celltype)


def steady_states(
    model,
    values: Mapping[str, float],
    cachedir: Path,
    *,
    period_ms: float,
    dt_ms: float,
    beats: int,
) -> dict[int, np.ndarray]:
    """The limit cycle's state at the end of the last beat, per cell type (by its
    ``celltype`` value), at the model's own stretch (λ = 1).

    Pacing starts from the model's defaults with ``composed.initial_states`` applied, and
    ``get_steady_state`` caches each cell type under ``cachedir/<name>`` by a hash of its
    inputs.
    """
    out: dict[int, np.ndarray] = {}
    for name, celltype in CELLTYPES.items():
        # beat paces ``init_states`` in place, so each type gets a fresh copy of the
        # defaults: the cache key (a hash that includes them) must not depend on what
        # was cached before.
        init = model.init_state_values(**composed.initial_states(model))
        out[celltype] = beat.single_cell.get_steady_state(
            fun=getattr(model, EP_SCHEME),
            init_states=init,
            parameters=cell_parameters(model, values, celltype),
            outdir=Path(cachedir) / name,
            nbeats=beats,
            BCL=period_ms,  # type: ignore[arg-type]  # beat annotates int, takes ms
            dt=dt_ms,
            track_indices=[model.state["v"], model.state["cai"]],
        )
    return out


def states_by_name(full_states: np.ndarray, full_model, module) -> np.ndarray:
    """``module``'s default states, with every state the full model shares overwritten by
    name from ``full_states``."""
    out = np.array(module.init_state_values(), dtype=float)
    for name, i in module.state.items():
        if name in full_model.state:
            out[i] = full_states[full_model.state[name]]
    return out


#: Cell values :func:`calibrate`'s result does not depend on, so its fingerprint leaves
#: them out: Land's ``Tref`` only scales the tension, which no EP state reads (the unsplit
#: model's states are bit for bit the same at any ``Tref``), so runs of every ``--tref``
#: share one calibration.
NOT_READ_BY_EP = ("Tref",)


def calibration_inputs(
    values,
    endo_states,
    h_mm,
    dt_ms,
    targets_mm_per_ms,
    *,
    rtol: float,
    start: str,
) -> dict:
    """What :func:`calibrate`'s result depends on, as plain JSON values: ``values``
    without :data:`NOT_READ_BY_EP`, and the rest as given."""
    return {
        "values": {k: float(v) for k, v in values.items() if k not in NOT_READ_BY_EP},
        "endo_states": [float(x) for x in np.asarray(endo_states).ravel()],
        "h_mm": float(h_mm),
        "dt_ms": float(dt_ms),
        "targets_mm_per_ms": [float(x) for x in targets_mm_per_ms],
        "rtol": float(rtol),
        "start": start,
    }


def calibrate(
    model,
    values: Mapping[str, float],
    endo_states: np.ndarray,
    *,
    h_mm: float,
    dt_ms: float,
    targets_mm_per_ms: tuple[float, float],
    rtol: float,
    start: str,
    path: Path,
) -> dict:
    """Conductivities that give a plane wave the target velocities along and across the
    fibres within ``rtol`` (``beat.conduction_velocity.calibrate_conductivities``, starting
    from ``beat.conductivities.default_conductivities(start)``), measured on a slab of mesh
    size ``h_mm`` with the endocardial cell.

    Written to ``path`` and returned as ``{"conductivities", "velocities_mm_per_ms",
    "scales", "h_mm"}``, the conductivities as floats in SI base units. An existing
    ``path`` holds a ``fingerprint`` of the inputs (:func:`calibration_inputs`: the cell
    values but :data:`NOT_READ_BY_EP`, the endocardial states, ``h_mm``, ``dt_ms``, the
    targets, ``rtol`` and ``start``), beside them under ``inputs``. A ``path`` with the
    same fingerprint is the cache and is returned as it is; one with another fingerprint,
    or none, is recomputed and overwritten, with a log line, and the wall time is logged.
    The file is written to a temporary file of this process's in the same folder and
    renamed, so a concurrent run never reads it half written.
    """
    path = Path(path)
    inputs = calibration_inputs(
        values,
        endo_states,
        h_mm,
        dt_ms,
        targets_mm_per_ms,
        rtol=rtol,
        start=start,
    )
    fingerprint = hashlib.sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest()
    if path.is_file():
        stored = json.loads(path.read_text())
        if stored.get("fingerprint") == fingerprint:
            return stored
        logger.info(f"{path} was calibrated from other inputs, calibrating again")
    started = time.perf_counter()
    parameters = np.array(cell_parameters(model, values, CELLTYPES["endo"]))
    parameters[model.parameter["i_Stim_Amplitude"]] = 0.0
    result = calibrate_conductivities(
        *targets_mm_per_ms,
        conductivities=default_conductivities(start),
        rtol=rtol,
        fun=getattr(model, EP_SCHEME),
        init_states=endo_states,
        parameters=parameters,
        v_index=model.state["v"],
        dx=h_mm,
        dt=dt_ms,
    )
    out = {
        "conductivities": {
            k: float(v.to_base_units().magnitude) for k, v in result.conductivities.items()
        },
        "velocities_mm_per_ms": {k: float(v) for k, v in result.velocities.items()},
        "scales": {k: float(v) for k, v in result.scales.items()},
        "h_mm": float(h_mm),
        "fingerprint": fingerprint,
        "inputs": inputs,
    }
    logger.info(f"Calibrated the conductivities in {time.perf_counter() - started:.1f} s")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        tmp.write_text(json.dumps(out, indent=2) + "\n")
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)
    return out
