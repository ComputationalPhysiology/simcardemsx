"""Replot a BiV run from its output folder: ``python post.py --output-dir <folder>``.

Reads the folder's ``config.resolved.toml``, ``log.csv``, ``results.h5`` and, if they are
there, ``run.json``, ``unloading.json`` and ``summary.json``. Rebuilds only the geometry
and the spaces the run wrote from, not the coupled problem. The run has two meshes. The
mechanics mesh comes from the cache under ``meshes/ukb_mean_ed_clipped/``
(``main.load_geometry``: rotated, in metres), deformed to the unloaded reference by the
cached prestress, as the run deforms it. The EP mesh is its refinement ``ep_refine``
times, read from ``ep_r<n>/`` (:func:`ep_mesh.read_ep_mesh`, which refuses a cache of
another recipe or one not nested in the mechanics mesh), where ``v``, ``cai`` and the
forward crossings ``S`` and ``W`` live. A missing cache is reported, not regenerated:
generating it needs ``ukb-atlas`` and ``fenicsx-ldrb`` (see ``main.py``). So are a run from
before the EP mesh existed (no ``ep_refine``), and a missing or binary ``PV_ED.stl``. Writes
``post/``, replacing it whole:

- ``summary.json`` and ``pv_loops.png``: what the run writes at its end, by the same
  functions (:func:`summarise`, :func:`plot`), from ``log.csv``. ``failed_at_ms`` is
  ``run.json``'s ``t_fail_ms``, and ``tref_scale`` the run's ``--tref``. The activation
  times are measured here, from the saved ``v`` (:func:`first_activation_ms`), so
  ``total_activation_ms`` and ``median_activation_ms`` are this file's.
- ``fields.bp``: VTX on P1, on the mechanics mesh, of ``u`` (interpolated from the run's
  displacement space), and ``lmbda`` and ``Ta`` (the backend's quadrature values of
  ``lmbda`` and ``tension_kPa``, averaged onto P1), at every time any of them was saved.
  A field not saved at a time keeps its last saved value.
- ``fields_ep.bp``: VTX on P1, on the EP mesh, of ``v`` and ``cai`` and of ``u``
  interpolated from the mechanics mesh (the meshes are nested).
- ``stats.csv``: ``t_ms``, then for λ and ``Ta`` (``tension_kPa``) the mean over the
  myocardium (at the mechanics form's quadrature points, as ``steps.csv``'s) and the
  minimum and maximum over those points, one row per time both were saved at.
- ``ecg.csv`` and ``ecg.png``: the twelve-lead pseudo-ECG of the saved ``v``, one row
  per time ``v`` was saved at. ``summary.json``'s ``qrs_duration_ms`` is the first
  beat's QRS on it (:func:`qrs_duration_ms`), absent when it cannot be measured.
  ``beat.ECGRecovery`` on the EP mesh with the run's conductivities (``summary.json``'s
  ``ep_mesh``, or ``ep_r<n>/calibration.json`` for a run that wrote no summary,
  :func:`run_conductivities`) and electrodes placed by beat's heart frame
  (:data:`ELECTRODES`, :func:`electrode_points`). There is no torso: the medium is
  infinite and homogeneous, and motion is ignored.
- ``transfer.png`` (needs pyvista and imageio): at the saved time nearest the median
  activation time, ``S`` on the EP mesh beside ``input_S`` (what the backend received)
  averaged onto the mechanics P1 space, and ``lmbda_ep`` (what EP holds) beside ``lmbda``,
  on the long-axis clipped surface. Skipped, with a warning, when no node activated.
- ``unloading.png`` (needs pyvista and imageio): the end-diastolic surface in grey
  wireframe over the unloaded one.

:func:`summarise` and :func:`plot` live here, and ``main.py`` imports them, so this
module imports ``main`` only inside the functions that use it. Without matplotlib the
PNGs of plots are skipped, with a warning, and the rest is written. Serial only.
"""

import argparse
import csv
import json
import shutil
import sys
import warnings
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, cast

from mpi4py import MPI

import beat
import beat.activation_sequence
import beat.conductivities
import beat.ecg
import beat.units
import dolfinx
import numpy as np
import ufl

from simcardemsx.averaging import make_averager
from simcardemsx.interpolation import TransferOperator
from simcardemsx.results import (
    CsvLog,
    read_resolved_settings,
    read_result_times,
    read_results,
)

HERE = Path(__file__).resolve().parent
# demo_io sits beside this example's directory, not in the installed package.
sys.path.insert(0, str(HERE.parent))
from demo_io import (  # noqa: E402
    drawing_provenance,
    media_available,
    plot_ecg,
    plots_available,
    write_media_provenance,
    write_p1_fields,
)
from demo_io import result_functions as demo_result_functions  # noqa: E402

#: The artery each ventricle ejects into: its outflow valve is open when the
#: ventricle's pressure exceeds this one's.
OUTFLOW = {"LV": "p_AR_SYS", "RV": "p_AR_PUL"}
STATS_FIELDS = (
    "t_ms",
    "lmbda_mean",
    "lmbda_min",
    "lmbda_max",
    "Ta_mean_kPa",
    "Ta_min_kPa",
    "Ta_max_kPa",
)
#: The pseudo-ECG's leads (and ``ecg.csv``'s columns), beat's textbook twelve.
LEADS = beat.ecg.twelve_lead()
ECG_FIELDS = ("t_ms", *LEADS.names)
#: ``ecg.png``'s layout: one row per limb lead, then its augmented lead and two
#: precordial leads.
ECG_LAYOUT: Sequence[Sequence[str]] = LEADS.layout or ()
#: The electrodes, as ``beat.activation_sequence.HeartFrame.point`` takes them: the height
#: as a fraction of the frame's length (0 at the apex, 1 at the base's centre), the angle
#: in degrees (0 septal, 90 anterior) and the distance from the LV axis in metres. Placed
#: in beat's heart frame, not on a torso: the precordial leads sit on an arc around the
#: anterior-left chest wall, 10 to 12 cm from the axis, the limb electrodes 40 cm away.
#: Not physics: they move no result, only the ECG drawn from it.
ELECTRODES: dict[str, tuple[float, float, float]] = {
    "V1": (0.75, 20.0, 0.10),
    "V2": (0.75, 50.0, 0.10),
    "V3": (0.60, 80.0, 0.10),
    "V4": (0.45, 110.0, 0.10),
    "V5": (0.45, 140.0, 0.11),
    "V6": (0.45, 170.0, 0.12),
    "RA": (2.5, 0.0, 0.40),
    "LA": (2.5, 180.0, 0.40),
    "LL": (-2.5, 160.0, 0.40),
    "RL": (-2.5, 20.0, 0.40),
}
#: The names a run's ``results.h5`` may hold of what crosses: on the EP mesh (P1), and on
#: the mechanics mesh (the backend's quadrature space).
CROSSING_EP = ("S", "W", "lmbda_ep")
CROSSING_MECHANICS = ("input_S", "input_W")


# ---------------------------------------------------------------------------
# The run's summary and plot, from log.csv's columns
# ---------------------------------------------------------------------------


def valve_open_intervals(
    t: np.ndarray,
    V: np.ndarray,
    p: np.ndarray,
    p_out: np.ndarray,
) -> list[dict[str, Any]]:
    """The runs of rows where ``p > p_out``, each with the volume ejected over it.

    The valve opens during the step ending at the first row of a run, so the volume
    ejected is measured from the row before it to the last row of the run.
    """
    intervals = []
    is_open = p > p_out
    i = 0
    while i < len(t):
        if not is_open[i]:
            i += 1
            continue
        j = i
        while j + 1 < len(t) and is_open[j + 1]:
            j += 1
        intervals.append(
            {
                "first_open_ms": float(t[i]),
                "last_open_ms": float(t[j]),
                "open_at_end": bool(j == len(t) - 1),
                "ejected_mL": float(V[max(i - 1, 0)] - V[j]),
            },
        )
        i = j + 1
    return intervals


def summarise(
    columns: dict[str, np.ndarray],
    failed_at: float | None,
    ep: str = "durrer",
    t_a: np.ndarray | None = None,
    unloading: Mapping[str, Any] | None = None,
    ep_mesh: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """The run's summary, from ``log.csv``'s ``columns``. ``ep`` is the run's ``--ep``.
    ``t_a`` are the first-beat activation times (ms, ``inf`` for a node that never
    activates; see :func:`first_activation_ms`): the finite ones give
    ``total_activation_ms`` (their span) and ``median_activation_ms``, both omitted if none
    is finite. ``unloading`` and
    ``ep_mesh`` are recorded as given. Per ventricle, ``outflow_margin_mmHg`` is the
    largest ``p - p_out``: negative if the outflow valve never opens."""
    t = columns["t_ms"]
    summary: dict[str, Any] = {"ep": ep}
    if t_a is not None:
        finite = np.asarray(t_a, dtype=float)
        finite = finite[np.isfinite(finite)]
        if finite.size:
            summary["total_activation_ms"] = float(finite.max() - finite.min())
            summary["median_activation_ms"] = float(np.median(finite))
    for c, outflow in OUTFLOW.items():
        V, p = columns[f"V_{c}_mL"], columns[f"p_{c}_mmHg"]
        EDV, ESV = float(V.max()), float(V.min())
        intervals = valve_open_intervals(t, V, p, columns[f"circuit_{outflow}"])
        summary[c] = {
            "EDV_mL": EDV,
            "ESV_mL": ESV,
            # Not a stroke volume and an ejection fraction: the beat is not periodic,
            # and V also changes while the outflow valve is shut. See ejected_mL.
            "V_range_mL": EDV - ESV,
            "V_range_fraction": (EDV - ESV) / EDV,
            "peak_p_mmHg": float(p.max()),
            "t_peak_p_ms": float(t[np.argmax(p)]),
            "outflow_valve_open": intervals,
            "ejects": any(interval["ejected_mL"] > 0 for interval in intervals),
            "outflow_margin_mmHg": float(np.max(p - columns[f"circuit_{outflow}"])),
        }
    iterations = columns["newton_iterations"][1:]
    summary["max_conservation_drift"] = float(np.max(columns["conservation_drift"]))
    summary["newton_iterations"] = {
        "steps": int(iterations.size),
        "min": int(iterations.min()) if iterations.size else None,
        "mean": float(iterations.mean()) if iterations.size else None,
        "max": int(iterations.max()) if iterations.size else None,
        "failed_at_ms": failed_at,
    }
    summary["peak_Ta_mean_kPa"] = float(columns["Ta_mean_kPa"].max())
    # Row 0 precedes the first post_solve, where the tension is still zero: the resting
    # tension is the mean after the first accepted step. Omitted without one.
    if columns["Ta_mean_kPa"].size > 1:
        summary["Ta_mean_rest_kPa"] = float(columns["Ta_mean_kPa"][1])
    if unloading is not None:
        summary["unloading"] = dict(unloading)
    if ep_mesh is not None:
        summary["ep_mesh"] = dict(ep_mesh)
    return summary


def reinflation_error_mm(x_ed: np.ndarray, x_unloaded: np.ndarray, u: np.ndarray) -> float:
    """The largest distance, in mm, between the unloaded points displaced by the
    inflation's ``u`` and the end-diastolic points they came from (all in m, one row per
    point): ``max |x_unloaded + u - x_ed|``."""
    return float(np.max(np.linalg.norm(x_unloaded + u - x_ed, axis=1)) * 1e3)


#: :func:`qrs_duration_ms`: the window after the first saved time, and the fraction of the
#: leads' RMS peak that the QRS spans
QRS_WINDOW_MS = 150.0
QRS_THRESHOLD = 0.1


def qrs_duration_ms(
    rows: Sequence[Mapping[str, float]],
    window_ms: float = QRS_WINDOW_MS,
    threshold: float = QRS_THRESHOLD,
) -> float | None:
    """The first beat's QRS duration (ms) on the pseudo-ECG ``rows`` (``t_ms`` and one
    column per lead).

    Each lead is taken relative to its value at the first time, and the QRS is the span
    over which the RMS over the leads is at least ``threshold`` of its peak within the
    first ``window_ms``. ``threshold`` 0.1 clears the low plateau after the QRS (about
    5 % of the peak here). Returns None without rows, or when the RMS has not fallen
    below ``threshold`` again by the end of the window (a QRS longer than it).
    """
    if not rows:
        return None
    names = [k for k in rows[0] if k != "t_ms"]
    t = np.array([r["t_ms"] for r in rows], dtype=float)
    X = np.array([[r[k] for k in names] for r in rows], dtype=float)
    keep = t <= t[0] + window_ms
    t, X = t[keep], X[keep] - X[0]
    rms = np.sqrt((X**2).mean(axis=1))
    if rms.max() <= 0:
        return None
    above = np.flatnonzero(rms >= threshold * rms.max())
    if above[-1] == len(t) - 1:
        return None
    return float(t[above[-1]] - t[above[0]])


def first_activation_ms(
    times: np.ndarray,
    rows: Sequence[np.ndarray],
    *,
    threshold: float = -30.0,
    # Mirrors main.PERIOD (post cannot import main): change both together.
    before_ms: float = 1000.0,
) -> np.ndarray:
    """Each node's first upward crossing of ``threshold`` (mV) before ``before_ms``,
    linearly interpolated between the two saves that bracket it, from ``rows``, the
    saved ``v`` (one array per time in ``times``, ms, same node order). ``inf`` for a
    node that never crosses; a node already above ``threshold`` at the first save
    gets that save's time."""
    times = np.asarray(times, dtype=float)
    v = np.asarray(rows, dtype=float)
    out = np.full(v.shape[1], np.inf)
    above = v >= threshold
    out[above[0] & (times[0] < before_ms)] = times[0]
    for k in range(1, len(times)):
        new = np.isinf(out) & ~above[k - 1] & above[k]
        if not new.any():
            continue
        frac = (threshold - v[k - 1, new]) / (v[k, new] - v[k - 1, new])
        t_cross = times[k - 1] + frac * (times[k] - times[k - 1])
        out[np.flatnonzero(new)[t_cross < before_ms]] = t_cross[t_cross < before_ms]
    return out


def plot(columns: dict[str, np.ndarray], path: Path) -> None:
    import matplotlib  # type: ignore[import-not-found]

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # type: ignore[import-not-found]

    fig = plt.figure(layout="constrained", figsize=(11, 8))
    grid = fig.add_gridspec(3, 2)
    ax_loop = fig.add_subplot(grid[:, 0])
    ax_p = fig.add_subplot(grid[0, 1])
    ax_v = fig.add_subplot(grid[1, 1])
    ax_ta = fig.add_subplot(grid[2, 1], sharex=ax_p)
    t = columns["t_ms"]
    for c, colour in (("LV", "crimson"), ("RV", "steelblue")):
        V, p = columns[f"V_{c}_mL"], columns[f"p_{c}_mmHg"]
        ax_loop.plot(V, p, color=colour, label=c, linewidth=1.1)
        ax_p.plot(t, p, color=colour, label=f"p_{c}")
        p_out = columns[f"circuit_{OUTFLOW[c]}"]
        ax_p.plot(t, p_out, color=colour, linestyle="--", label=OUTFLOW[c])
        ax_v.plot(t, V, color=colour, label=c)
    ax_loop.set_xlabel("V [mL]")
    ax_loop.set_ylabel("p [mmHg]")
    ax_loop.set_title("Pressure-volume loops")
    ax_loop.legend()
    ax_p.set_ylabel("p [mmHg]")
    ax_p.legend(fontsize="x-small", ncol=2)
    ax_v.set_ylabel("V [mL]")
    ax_v.legend(fontsize="x-small")
    ax_ta.plot(t, columns["Ta_mean_kPa"], color="0.3")
    ax_ta.set_ylabel("mean Ta [kPa]")
    ax_ta.set_xlabel("t [ms]")
    fig.savefig(path, dpi=140)
    plt.close(fig)


# ---------------------------------------------------------------------------
# The run's fields, from results.h5
# ---------------------------------------------------------------------------


def reference_geometry(
    settings: Mapping[str, Any],
) -> tuple[dolfinx.mesh.Mesh, np.ndarray, np.ndarray]:
    """The run's reference configuration and the end-diastolic one: the cached mesh as
    ``main.load_geometry`` gives it (rotated, in metres), deformed to the unloaded
    reference by the cached prestress (``main.read_prestress``), as ``settings`` describe
    the run. Returns that mesh and its P1 dofs' end-diastolic coordinates, shape
    ``(n, 3)``, before the deformation (in the order of the P1 space's dofs, as the
    unloaded ones), and the rotation from the atlas frame to the mesh's.

    Raises ``FileNotFoundError``, naming the cache, if the mesh or the prestress is not
    in it, and ``ValueError`` if the cached operating point is not the run's
    (``main.check_operating_point``).
    """
    from circulation_biv import main as biv

    if biv.cached_mesh(biv.GEODIR) is None:
        raise FileNotFoundError(
            f"The BiV mesh cache {biv.GEODIR} holds no geometry.h5 or geometry.bp. post.py "
            "does not generate it: run main.py once (generating the mesh needs ukb-atlas "
            "and fenicsx-ldrb).",
        )
    comm = MPI.COMM_WORLD
    geo, geometry = biv.load_geometry(biv.GEODIR, comm, settings)
    EDV = {c: geometry.volume(c) for c in biv.CHAMBERS}
    cachedir = biv.GEODIR / "cache"
    biv.check_operating_point(
        cachedir,
        biv.operating_point_fingerprint(EDV, settings, biv.mesh_digest(geometry.mesh)),
    )
    p1 = dolfinx.fem.functionspace(geometry.mesh, ("Lagrange", 1))
    x_ed = p1.tabulate_dof_coordinates().copy()
    geometry.deform(biv.read_prestress(geometry.mesh, cachedir, settings))
    return geometry.mesh, x_ed, np.array(geo.info["rotation_matrix"])


def reference_mesh(settings: Mapping[str, Any]) -> dolfinx.mesh.Mesh:
    """The run's unloaded reference mesh (:func:`reference_geometry`)."""
    return reference_geometry(settings)[0]


def ep_levels(settings: Mapping[str, Any]) -> int:
    """The run's ``--ep-refine``. ``ValueError`` for a run from before the EP mesh existed,
    whose settings have none."""
    if "ep_refine" not in settings:
        raise ValueError(
            "The run's config.resolved.toml has no ep_refine: it was written before the BiV "
            "ran EP on a mesh of its own, and this post.py replots only such runs",
        )
    return int(settings["ep_refine"])


def read_ep(
    settings: Mapping[str, Any],
    parent: dolfinx.mesh.Mesh,
    comm: MPI.Intracomm = MPI.COMM_WORLD,
):
    """The run's EP mesh, read from its cache (``ep_r<ep_refine>/``) and checked against
    the run's recipe and ``parent``, the unloaded mechanics mesh it was refined from
    (:func:`ep_mesh.read_ep_mesh`). ``FileNotFoundError`` names a missing cache, which
    post.py never builds; ``ValueError`` a cache that is not the run's, or a run from
    before the EP mesh existed (:func:`ep_levels`)."""
    from circulation_biv import ep_mesh as ep_mesh_module
    from circulation_biv import main as biv

    levels = ep_levels(settings)
    recipe = settings["ep"]["mesh"]
    return ep_mesh_module.read_ep_mesh(
        biv.ep_mesh_folder(levels),
        comm,
        levels=levels,
        ldrb_angles=recipe["fibres"]["ldrb_angles"],
        layer_sizes=(recipe["layers"]["endo_size"], recipe["layers"]["epi_size"]),
        parent=parent,
    )


def run_conductivities(
    settings: Mapping[str, Any],
    ep_mesh: Mapping[str, Any] | None,
) -> dict[str, float]:
    """The conductivities the run used (S/m, and ``chi`` in 1/m): its ``summary.json``'s
    ``ep_mesh``, else, for a run that wrote no summary, the calibration cache
    (``ep_r<ep_refine>/calibration.json``). ``FileNotFoundError`` if neither has them."""
    if ep_mesh is not None and "conductivities" in ep_mesh:
        return dict(ep_mesh["conductivities"])
    from circulation_biv import main as biv

    path = biv.ep_mesh_folder(ep_levels(settings)) / biv.CALIBRATION_FILE
    if not path.exists():
        raise FileNotFoundError(
            f"The run's summary.json records no conductivities and {path} does not exist",
        )
    return dict(json.loads(path.read_text())["conductivities"])


def result_functions(
    settings: Mapping[str, Any],
    mesh: dolfinx.mesh.Mesh,
) -> dict[str, dolfinx.fem.Function]:
    """One Function per ``results.h5`` name of the mechanics mesh (``u``, ``lmbda``,
    ``tension_kPa``, ``stiffness_kPa``, and ``input_S``, ``input_W`` if the run saved them),
    on the space the run wrote it from, on ``mesh`` (:func:`reference_mesh`), as the run's
    resolved ``settings`` describe it (:func:`demo_io.result_functions`)."""
    functions = demo_result_functions(mesh, settings, ())
    quadrature = functions["lmbda"].function_space
    for name in CROSSING_MECHANICS:
        functions[name] = dolfinx.fem.Function(quadrature, name=name)
    return functions


def ep_functions(
    settings: Mapping[str, Any],
    ep: Any,
) -> dict[str, dolfinx.fem.Function]:
    """One Function per ``results.h5`` name of the EP mesh (``v``, ``cai`` and the
    crossings of :data:`CROSSING_EP`), on EP's ODE space (P1)."""
    space = dolfinx.fem.functionspace(ep.mesh, tuple(settings["ep"]["ode_element"]))
    return {name: dolfinx.fem.Function(space, name=name) for name in ("v", "cai", *CROSSING_EP)}


def saved_names(folder: Path, functions: Mapping[str, dolfinx.fem.Function]) -> dict[str, Any]:
    """The ``functions`` the run's ``results.h5`` holds some time of (an older run has no
    crossings)."""
    return {name: f for name, f in functions.items() if read_result_times(folder, name).size}


def write_fields_and_stats(
    post_dir: Path,
    functions: Mapping[str, dolfinx.fem.Function],
    saved: Mapping[str, Mapping[float, np.ndarray]],
    quadrature_degree: int,
) -> None:
    """Write ``fields.bp`` and ``stats.csv`` into ``post_dir``.

    ``functions`` are :func:`result_functions`'s, and ``saved`` their values by name and
    time, as :func:`~simcardemsx.results.read_results` returns them. The means are
    taken at ``quadrature_degree``, the mechanics form's.
    """
    lmbda, tension = functions["lmbda"], functions["tension_kPa"]
    mesh = lmbda.function_space.mesh
    dx = ufl.Measure("dx", domain=mesh, metadata={"quadrature_degree": quadrature_degree})
    volume = dolfinx.fem.assemble_scalar(dolfinx.fem.form(ufl.as_ufl(1.0) * dx)).real
    integrals = {"lmbda": dolfinx.fem.form(lmbda * dx), "Ta": dolfinx.fem.form(tension * dx)}
    rows: list[dict[str, float]] = []

    def stats(t: float, p1: Mapping[str, dolfinx.fem.Function]) -> None:
        if t not in saved["lmbda"] or t not in saved["tension_kPa"]:
            return
        row = {"t_ms": t}
        for key, f, unit in (("lmbda", lmbda, ""), ("Ta", tension, "_kPa")):
            row[f"{key}_mean{unit}"] = dolfinx.fem.assemble_scalar(integrals[key]).real / volume
            row[f"{key}_min{unit}"] = float(f.x.array.min())
            row[f"{key}_max{unit}"] = float(f.x.array.max())
        rows.append(row)

    write_p1_fields(
        post_dir / "fields.bp",
        functions,
        saved,
        {"u": "u", "lmbda": "lmbda", "Ta": "tension_kPa"},
        stats,
    )
    log = CsvLog(post_dir / "stats.csv", STATS_FIELDS)
    log.start()
    for row in rows:
        log.append(row)


def electrode_points(frame: Any) -> dict[str, np.ndarray]:
    """The electrodes' positions (:data:`ELECTRODES`) in the heart frame ``frame``
    (a ``beat.activation_sequence.HeartFrame``, on the EP mesh), in metres."""
    return {name: frame.point(*place) for name, place in ELECTRODES.items()}


def ecg_rows(
    times: Sequence[float],
    v_series: Sequence[np.ndarray],
    ep: Any,
    conductivities: Mapping[str, float],
    points: Mapping[str, np.ndarray],
    *,
    C_m_uF_per_m2: float,
) -> list[dict[str, float]]:
    """The twelve leads at every one of ``times`` (ms), from ``v_series``, one array of P1
    values on ``ep.mesh`` per time, as ``results.h5`` holds them.

    ``beat.ECGRecovery`` with ``sigma_b`` 1, ``C_m`` ``C_m_uF_per_m2`` (the run's
    ``ep.C_m_uF_per_mm2`` times 1e6, for a mesh in metres) and ``M`` the conductivity
    tensor along ``ep.f0``, ``ep.s0`` and ``ep.n0`` of ``conductivities`` (``g_il``,
    ``g_it``, ``g_el``, ``g_et`` and, if the run's tensor was orthotropic, ``g_in``,
    ``g_en`` in S/m and ``chi`` in 1/m: the run's calibration; without ``g_in`` and
    ``g_en``, as in a run calibrated before the sheet normal was, it is transversely
    isotropic, as that run's was), and ``beat.ecg.ElectrodePotentials`` at ``points``, combined by
    ``beat.ecg.twelve_lead()``. Each row is ``t_ms`` and a column per lead, in that order.
    """
    ureg = beat.units.ureg
    quantities: dict[str, Any] = {
        name: value
        if hasattr(value, "units")
        else ureg.Quantity(value, "1/m" if name == "chi" else "S/m")
        for name, value in conductivities.items()
    }
    M = beat.conductivities.define_conductivity_tensor(
        f0=ep.f0,
        s0=ep.s0,
        n0=ep.n0,
        **quantities,
    )
    v = dolfinx.fem.Function(dolfinx.fem.functionspace(ep.mesh, ("Lagrange", 1)), name="v")
    recovery = beat.ECGRecovery(v=v, sigma_b=1.0, C_m=C_m_uF_per_m2, M=M)
    potentials = beat.ecg.ElectrodePotentials(recovery, points)
    rows = []
    for t, values in zip(times, v_series):
        v.x.array[:] = values
        v.x.scatter_forward()
        leads = LEADS.leads(potentials())
        rows.append({"t_ms": float(t)} | {name: float(value) for name, value in leads.items()})
    return rows


def write_ep_fields(
    path: Path,
    ep_funcs: Mapping[str, dolfinx.fem.Function],
    saved: Mapping[str, Mapping[float, np.ndarray]],
    u: dolfinx.fem.Function,
    saved_u: Mapping[float, np.ndarray],
) -> None:
    """Write VTX at ``path`` on the EP mesh's P1 space, at every time ``v``, ``cai`` or
    ``u`` was saved at: ``v`` and ``cai`` as saved, and ``u`` (the mechanics' displacement
    function ``u``, holding ``saved_u``'s values) interpolated onto it (the meshes are
    nested). A field not saved at a time keeps its last saved value."""
    v, cai = ep_funcs["v"], ep_funcs["cai"]
    mesh = v.function_space.mesh
    u_ep = dolfinx.fem.Function(
        dolfinx.fem.functionspace(mesh, ("Lagrange", 1, (mesh.geometry.dim,))),
        name="u",
    )
    operator = TransferOperator(u.function_space, u_ep.function_space)
    times = sorted({*saved["v"], *saved["cai"], *saved_u})
    writer = dolfinx.io.VTXWriter(mesh.comm, path, [v, cai, u_ep])
    try:
        for t in times:
            for f, by_time in ((v, saved["v"]), (cai, saved["cai"])):
                if t in by_time:
                    f.x.array[:] = by_time[t]
            if t in saved_u:
                u.x.array[:] = saved_u[t]
                operator.interpolate(u, u_ep)
            writer.write(t)
    finally:
        writer.close()


def _grid(f: dolfinx.fem.Function, name: str):
    """A pyvista grid of the P1 Function ``f`` with its values as point data ``name``."""
    import pyvista

    grid = pyvista.UnstructuredGrid(*dolfinx.plot.vtk_mesh(cast(Any, f.function_space)))
    grid.point_data[name] = np.asarray(f.x.array)
    return grid


def write_transfer_png(
    path: Path,
    t_ms: float,
    ep: Any,
    ep_funcs: Mapping[str, dolfinx.fem.Function],
    functions: Mapping[str, dolfinx.fem.Function],
    saved: Mapping[str, Mapping[float, np.ndarray]],
    frame: Any,
) -> bool:
    """Draw ``transfer.png`` at the saved time nearest ``t_ms``: ``S`` (EP mesh) beside
    ``input_S`` and ``lmbda_ep`` beside ``lmbda``, both averaged onto the mechanics P1
    space, on the surface cut by the plane through the LV centre with the heart frame's
    anterior as its normal, seen from that side with the long axis up. Returns whether
    it was drawn: ``False``, with a warning, when the run did not save the crossings."""
    needed = ("S", "lmbda_ep")
    if any(name not in saved or not saved[name] for name in (*needed, "input_S", "lmbda")):
        warnings.warn("transfer.png skipped: the run saved no crossings", stacklevel=2)
        return False
    times = np.array(sorted(saved["S"]))
    t = float(times[np.argmin(np.abs(times - t_ms))])
    for name in ("input_S", "lmbda"):
        if t not in saved[name]:
            warnings.warn(f"transfer.png skipped: {name} was not saved at {t} ms", stacklevel=2)
            return False
    from circulation_biv import views

    mesh = functions["lmbda"].function_space.mesh
    p1 = dolfinx.fem.functionspace(mesh, ("Lagrange", 1))
    panels = []
    crossings = (("S", "input_S", "S", "received"), ("lmbda_ep", "lmbda", "lmbda", "sent"))
    for ep_name, mech_name, label, verb in crossings:
        source = functions[mech_name]
        source.x.array[:] = saved[mech_name][t]
        averaged = dolfinx.fem.Function(p1, name=label)
        make_averager(source, averaged)()
        ep_f = ep_funcs[ep_name]
        ep_f.x.array[:] = saved[ep_name][t]
        panels.append((f"{label} on the EP mesh, t = {t:g} ms", _grid(ep_f, label), label))
        panels.append(
            (f"{label} the mechanics {verb}, averaged on P1", _grid(averaged, label), label),
        )
    views.transfer_png(
        path,
        panels,
        view_up=frame.long_axis,
        normal=frame.anterior,
        origin=frame.lv_center,
    )
    return True


def write_unloading_png(
    path: Path,
    mesh: dolfinx.mesh.Mesh,
    x_ed: np.ndarray,
    frame: Any,
) -> None:
    """Draw ``unloading.png``: the end-diastolic surface (the P1 dofs at ``x_ed``) in grey
    wireframe over the unloaded surface of ``mesh``."""
    import pyvista

    from circulation_biv import views

    space = dolfinx.fem.functionspace(mesh, ("Lagrange", 1))
    unloaded = pyvista.UnstructuredGrid(*dolfinx.plot.vtk_mesh(cast(Any, space)))
    ed = unloaded.copy()
    ed.points = np.asarray(x_ed, dtype=float)
    views.unloading_png(path, ed, unloaded, view_up=frame.long_axis)


#: The GIF has one frame every this many ms, and at most :data:`MAX_FRAMES` of them.
FRAME_EVERY_MS = 10.0
MAX_FRAMES = 100
#: The colour range of ``v`` (mV) in the GIF.
V_RANGE = (-90.0, 40.0)
#: The figures of ``post/`` copied into the media folder as ``biv_<name>.png``.
MEDIA_FIGURES = ("pv_loops", "ecg", "transfer", "unloading")


def _views():
    from circulation_biv import views

    return views


def frame_times(
    saved_times: Sequence[float],
    t_end: float,
    every_ms: float = FRAME_EVERY_MS,
) -> list[float]:
    """The times of ``saved_times`` (ms) that are whole multiples of ``every_ms`` in
    ``[0, t_end)``, ``t_end`` being the run's own end time (its ``--t-end``), not its last
    saved time: a 1000 ms beat gives exactly 100 frames, a 1000 ms run that stopped at
    440 ms its frames up to 440 ms, and one that saved ``u`` only at t = 0 one frame. A
    time ``u`` was not saved at has no frame. :func:`write_media` strides the frames to at
    most :data:`MAX_FRAMES`."""
    return [
        float(t)
        for t in saved_times
        if t < t_end - 1e-9 and abs(t / every_ms - round(t / every_ms)) < 1e-9
    ]


def last_at_or_before(times: Sequence[float], t: float) -> float:
    """The last of ``times`` (sorted) at or before ``t``; ``ValueError`` if there is none."""
    earlier = [x for x in times if x <= t + 1e-9]
    if not earlier:
        raise ValueError(f"nothing was saved at or before t = {t} ms")
    return float(earlier[-1])


def media_frames(
    times: Sequence[float],
    ep_funcs: Mapping[str, dolfinx.fem.Function],
    ep_saved: Mapping[str, Mapping[float, np.ndarray]],
    u: dolfinx.fem.Function,
    saved_u: Mapping[float, np.ndarray],
) -> tuple[tuple, tuple]:
    """The GIF's two halves at ``times`` (each one a time ``u`` was saved at): the EP mesh
    coloured by ``v`` (the last saved at or before the time) and the mechanics mesh
    coloured by ``|u|`` (mm), both warped by ``u``, which the nested EP mesh gets by
    interpolation. Each half is ``(grid, rest_points, scalar_name, values, displacements)``
    (:data:`views.HalfFrames`)."""
    import pyvista

    ep_space = ep_funcs["v"].function_space
    mech_mesh = u.function_space.mesh
    halves = []
    for mesh, space_name in ((ep_space.mesh, "ep"), (mech_mesh, "mech")):
        p1 = dolfinx.fem.functionspace(mesh, ("Lagrange", 1))
        grid = pyvista.UnstructuredGrid(*dolfinx.plot.vtk_mesh(cast(Any, p1)))
        vector = dolfinx.fem.functionspace(mesh, ("Lagrange", 1, (mesh.geometry.dim,)))
        halves.append((grid, vector, space_name))
    v_times = sorted(ep_saved["v"])
    ep_values, ep_u, mech_values, mech_u = [], [], [], []
    (ep_grid, ep_vector, _), (mech_grid, mech_vector, _) = halves
    u_ep, u_mech = dolfinx.fem.Function(ep_vector), dolfinx.fem.Function(mech_vector)
    to_ep = TransferOperator(u.function_space, ep_vector)
    to_mech = TransferOperator(u.function_space, mech_vector)
    for t in times:
        u.x.array[:] = saved_u[t]
        to_ep.interpolate(u, u_ep)
        to_mech.interpolate(u, u_mech)
        ep_u.append(u_ep.x.array.reshape(-1, 3).copy())
        mech_u.append(u_mech.x.array.reshape(-1, 3).copy())
        ep_values.append(np.asarray(ep_saved["v"][last_at_or_before(v_times, t)]).copy())
        mech_values.append(1.0e3 * np.linalg.norm(mech_u[-1], axis=1))
    return (
        (ep_grid, np.array(ep_grid.points), "v [mV]", ep_values, ep_u),
        (mech_grid, np.array(mech_grid.points), "|u| [mm]", mech_values, mech_u),
    )


def write_media(
    media_dir: Path,
    ep_frames: Sequence[Any],
    mech_frames: Sequence[Any],
    times: Sequence[float],
    frame: Any,
    output_dir: Path,
    command: Sequence[str],
) -> None:
    """Write ``biv_clip.gif`` (:func:`views.clip_gif`: the EP half and the mechanics half,
    cut along the heart frame's anterior plane through the LV centre, base up), copies of
    the run's figures in ``output_dir/post`` as ``biv_<name>.png`` (those it drew) and
    ``provenance.json`` into ``media_dir``. ``ep_frames`` and ``mech_frames`` hold a
    frame for each of ``times`` (:func:`media_frames`); at most :data:`MAX_FRAMES` are
    drawn, strided. Nothing is written without pyvista and imageio."""
    if not media_available():
        return
    if not len(times):
        raise SystemExit("--media needs u saved at some time: the run saved none")
    drawn = drawing_provenance()  # before the GIF, which would make the tree dirty itself
    step = -(-len(times) // MAX_FRAMES)
    keep = slice(None, None, step)

    def strided(half: Sequence[Any]) -> tuple:
        return (*half[:3], list(half[3])[keep], list(half[4])[keep])

    shown_times = list(times)[keep]
    mech = strided(mech_frames)
    top = max((float(np.max(x)) for x in mech[3]), default=0.0)
    media_dir.mkdir(parents=True, exist_ok=True)
    _views().clip_gif(
        media_dir / "biv_clip.gif",
        strided(ep_frames),
        mech,
        lambda i: f"t = {shown_times[i]:.0f} ms",
        view_up=frame.long_axis,
        normal=frame.anterior,
        origin=frame.lv_center,
        clims=(V_RANGE, (0.0, top if top > 0.0 else 1.0)),
    )
    for name in MEDIA_FIGURES:
        source = output_dir / "post" / f"{name}.png"
        if source.exists():
            shutil.copyfile(source, media_dir / f"biv_{name}.png")
    write_media_provenance(media_dir, {"circulation_biv": output_dir}, command, drawn=drawn)


def media_from_results(
    media_dir: Path,
    folder: Path,
    ep_funcs: Mapping[str, dolfinx.fem.Function],
    ep_saved: Mapping[str, Mapping[float, np.ndarray]],
    functions: Mapping[str, dolfinx.fem.Function],
    saved: Mapping[str, Mapping[float, np.ndarray]],
    frame: Any,
    command: Sequence[str],
    *,
    t_end: float,
) -> None:
    """What ``--media`` does: nothing, with a warning, without pyvista and imageio (checked
    before any frame is built); otherwise the frames (:func:`media_frames`) at the
    :func:`frame_times` up to the run's ``t_end`` (ms), and :func:`write_media`."""
    if not media_available():
        return
    times = frame_times(sorted(saved.get("u", {})), t_end)
    if not times:
        raise SystemExit(
            f"--media needs u saved at a multiple of {FRAME_EVERY_MS:g} ms before"
            f" t_end = {t_end:g} ms: the run saved none",
        )
    if "v" not in ep_saved:
        raise SystemExit("--media needs v saved at some time: the run saved none")
    ep_half, mech_half = media_frames(times, ep_funcs, ep_saved, functions["u"], saved["u"])
    write_media(media_dir, ep_half, mech_half, times, frame, folder, command)


def read_log(path: Path) -> list[dict[str, float]]:
    """``log.csv``'s rows as floats, by its own header (whose circuit columns are the
    circuit's states)."""
    with open(path, newline="") as f:
        header = next(csv.reader(f))
    return CsvLog(path, header).read()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="The run's output folder (main.py's --outdir).",
    )
    parser.add_argument(
        "--media",
        action="store_true",
        help="Also write the GIF, the figures and provenance.json into --media-dir.",
    )
    parser.add_argument(
        "--media-dir",
        type=Path,
        default=None,
        help="Where --media writes (default: <output-dir>/media).",
    )
    args = parser.parse_args(argv)
    if MPI.COMM_WORLD.size > 1:
        raise SystemExit("post.py runs in serial only")
    folder: Path = args.output_dir

    settings = read_resolved_settings(folder / "config.resolved.toml")
    summary_file = folder / "summary.json"
    ep_mesh = json.loads(summary_file.read_text()).get("ep_mesh") if summary_file.exists() else None
    from circulation_biv import main as biv

    try:
        ep_levels(settings)  # before the mesh is read
        mesh, x_ed, rotation = reference_geometry(settings)
        ep = read_ep(settings, mesh)
        conductivities = run_conductivities(settings, ep_mesh)
        anterior_point = biv.pv_point(biv.GEODIR, rotation)
    except (FileNotFoundError, ValueError) as error:
        raise SystemExit(str(error)) from error
    log = read_log(folder / "log.csv")
    run = folder / "run.json"
    failed_at = json.loads(run.read_text()).get("t_fail_ms") if run.exists() else None
    functions = saved_names(folder, result_functions(settings, mesh))
    saved = read_results(folder, functions)
    ep_funcs = saved_names(folder, ep_functions(settings, ep))
    ep_saved = read_results(folder, ep_funcs)

    frame = beat.activation_sequence.HeartFrame.from_facet_tags(
        ep.mesh,
        ep.facet_tags,
        lv=ep.markers["LV"][0],
        rv=ep.markers["RV"][0],
        epi=ep.markers["EPI"][0],
        base=ep.markers["BASE"][0],
        anterior_point=anterior_point,
    )

    post_dir = folder / "post"
    shutil.rmtree(post_dir, ignore_errors=True)
    post_dir.mkdir()
    columns = {key: np.array([row[key] for row in log]) for key in log[0]}
    unloading_file = folder / "unloading.json"
    unloading = json.loads(unloading_file.read_text()) if unloading_file.exists() else None
    # v is read once: the activation times and the ECG both take it.
    v_times = sorted(ep_saved.get("v", {}))
    v_rows = [ep_saved["v"][t] for t in v_times]
    t_a = first_activation_ms(np.array(v_times), v_rows) if v_times else None
    summary = summarise(
        columns,
        failed_at,
        ep=settings.get("ep_mode", "durrer"),
        t_a=t_a,
        unloading=unloading,
        ep_mesh=ep_mesh,
    )
    summary["tref_scale"] = settings["tref"]
    (post_dir / "summary.json").write_text(json.dumps(summary, indent=4))
    write_fields_and_stats(
        post_dir,
        functions,
        saved,
        settings["mechanics"]["quadrature_degree"],
    )
    if v_times and "cai" in ep_saved:
        write_ep_fields(post_dir / "fields_ep.bp", ep_funcs, ep_saved, functions["u"], saved["u"])
    if v_times:
        c_m = settings["ep"]["C_m_uF_per_mm2"] * 1.0e6  # uF/mm2 -> uF/m2, the mesh being in m
        rows = ecg_rows(
            v_times,
            v_rows,
            ep,
            conductivities,
            electrode_points(frame),
            C_m_uF_per_m2=c_m,
        )
        log_ecg = CsvLog(post_dir / "ecg.csv", ECG_FIELDS)
        log_ecg.start()
        for row in rows:
            log_ecg.append(row)
        qrs = qrs_duration_ms(rows)
        if qrs is not None:
            summary["qrs_duration_ms"] = qrs
            (post_dir / "summary.json").write_text(json.dumps(summary, indent=4))
    else:
        rows = []
    plots = plots_available()
    if plots:
        plot(columns, post_dir / "pv_loops.png")
        if rows:
            plot_ecg(rows, post_dir / "ecg.png", ECG_LAYOUT, title="Pseudo-ECG (sigma_b = 1)")
    if media_available():
        write_unloading_png(post_dir / "unloading.png", mesh, x_ed, frame)
        if "median_activation_ms" in summary:
            write_transfer_png(
                post_dir / "transfer.png",
                summary["median_activation_ms"],
                ep,
                ep_funcs,
                functions,
                {**saved, **ep_saved},
                frame,
            )
        else:
            warnings.warn("transfer.png skipped: no node activated", stacklevel=1)
    if args.media:
        media_from_results(
            folder / "media" if args.media_dir is None else args.media_dir,
            folder,
            ep_funcs,
            ep_saved,
            functions,
            saved,
            frame,
            ["python3", "post.py", *(argv if argv is not None else sys.argv[1:])],
            t_end=settings["t_end"],
        )


if __name__ == "__main__":
    main()
