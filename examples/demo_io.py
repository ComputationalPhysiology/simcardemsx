"""What the demos in ``examples/`` share: their output folder, restart and
post-processing.

Imported as ``import demo_io``, with ``examples/`` on ``sys.path``: each demo
puts it there, as it does for ``scheme_comparison``.

The run side, in the order a demo's ``main`` uses it:

- :func:`prepare_run` makes every refusal before anything expensive is built and before
  any file is written. It checks the strides of the output options, each error naming
  its option, then the physics, then :func:`~simcardemsx.results.prepare_output`. A
  refusal exits through ``SystemExit`` with the reason.
- :func:`start_or_resume`: a fresh run starts ``log.csv`` and writes its rows at t = 0;
  a restart restores the checkpoint and resumes ``log.csv`` and ``results.h5``.
- :func:`steps_to_take` counts the steps left to ``t_end``, none if the checkpoint is at
  or past it.
- :func:`failure_at` gives what ``run.json`` records of an exception from the loop.
- :func:`finish` writes, in order: the end checkpoint (:func:`write_end_checkpoint`),
  the demo's own files, and ``run.json`` last, with the provenance, the checkpoint
  history and whether the run was a restart: through the scheme comparison's
  ``Recorder``, or, for a demo without one, through a ``write_run`` callable.

The post side, for each demo's ``post.py``:

- :func:`result_functions`: one Function per ``results.h5`` name, on the space the run
  wrote it from, as the run's resolved settings describe the spaces.
- :func:`write_p1_fields`: VTX on P1 of a run's ``results.h5`` fields, the quadrature
  and other discontinuous fields averaged and the others interpolated, with a callback
  at each time.
- :class:`Panel` and :func:`figure`: quantities over time, stacked over a shared time
  axis; :func:`plots_available` warns and says so when matplotlib is missing.
- :func:`animate` and :func:`write_media_provenance`: off-screen GIFs of P1 fields on
  warped meshes, and the provenance file beside them; :func:`media_available` warns and
  says so when pyvista or imageio is missing.
- :func:`cell_containing`: the cell holding a point, for point traces.
"""

import datetime
import functools
import json
import logging
import warnings
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, NamedTuple, cast

from mpi4py import MPI

import basix.ufl
import dolfinx
import numpy as np
import ufl
from scheme_comparison.record import Recorder, failure_of, finish_after_artifacts

from simcardemsx.averaging import basix_element, make_averager
from simcardemsx.checkpoint import Checkpointer
from simcardemsx.controller import SimulationController
from simcardemsx.provenance import provenance
from simcardemsx.results import (
    CsvLog,
    ResultsWriter,
    prepare_output,
    read_resolved_settings,
    stride,
)
from simcardemsx.utils import same_on_every_rank

logger = logging.getLogger(__name__)

#: What a demo with a scheme-comparison ``Recorder`` writes besides
#: :data:`simcardemsx.results.ARTIFACTS`, and so what ``--overwrite`` also deletes:
#: ``steps.csv``, ``snapshots.npz`` and the recorder's checkpoint sidecars.
RECORDER_ARTIFACTS = ("steps.csv", "snapshots.npz", "restart_recorder_*.npz")
#: The ``results.h5`` names on the backend's quadrature space, which every demo saves.
ACTIVATION_RESULTS = ("lmbda", "tension_kPa", "stiffness_kPa")
#: How long a process that failed waits for the others to fail too (:func:`finish`).
FAILURE_TIMEOUT_S = 60.0


# ----------------------------------------------------------------------
# The run
# ----------------------------------------------------------------------


def prepare_run(
    outdir: Path,
    *,
    restart: bool,
    overwrite: bool,
    strides: Mapping[str, tuple[float, float]],
    physics: Callable[[], dict[str, Any]],
    artifacts: Sequence[str],
) -> tuple[dict[str, int], dict[str, Any]]:
    """Every refusal of a run, before anything expensive and before any file is written.

    In order: each of ``strides``, ``{option: (every_ms, dt_ms)}``, must be a whole
    number of steps (:func:`~simcardemsx.results.stride`); ``physics()`` is computed,
    and may raise ``FileNotFoundError`` for an input that is missing; and
    :func:`~simcardemsx.results.prepare_output` decides on ``outdir``, which it
    creates, or wipes of ``artifacts`` with ``overwrite``.

    Returns ``(steps, physics)``: the number of steps in each stride, by option, and the
    physics. Raises ``SystemExit`` with the reason for any ``ValueError`` or
    ``FileNotFoundError`` on the way; a stride's names its option.
    """

    def steps(option: str, every: float, dt: float) -> int:
        try:
            return stride(every, dt)
        except ValueError as error:
            raise ValueError(f"{option}: {error}") from error

    try:
        counts = {option: steps(option, every, dt) for option, (every, dt) in strides.items()}
        run_physics = physics()
        prepare_output(
            outdir,
            restart=restart,
            overwrite=overwrite,
            physics=run_physics,
            artifacts=artifacts,
        )
    except (ValueError, FileNotFoundError) as error:
        raise SystemExit(str(error)) from error
    return counts, run_physics


def start_or_resume(
    checkpointer: Checkpointer,
    log: CsvLog,
    results: ResultsWriter,
    *,
    restart: bool,
    result_functions: Mapping[str, dolfinx.fem.Function],
    write_initial: Callable[[], None],
) -> list[dict[str, float]]:
    """Start the run's output, or restore the run and resume its output.

    A fresh run starts ``log`` (its header) and calls ``write_initial()``, which writes
    the rows at t = 0 (``results.h5`` and ``log.csv``); it returns ``[]``. A restart
    restores the checkpoint (``checkpointer.restore()``), keeps the rows of ``log`` up
    to its time (:meth:`~simcardemsx.results.CsvLog.resume`), takes each of
    ``result_functions``' last saved time from ``results.h5``
    (:meth:`~simcardemsx.results.ResultsWriter.resume`), and returns the rows kept, the
    first of them the run's row at t = 0.

    A refused or failed restore raises before any file is written: neither the end
    checkpoint nor ``run.json`` is reached.
    """
    if restart:
        t = checkpointer.restore()
        kept = log.resume(t)
        results.resume(result_functions)
        logger.info(f"Restarted from the checkpoint at t = {t} ms")
        return kept
    log.start()
    write_initial()
    return []


def steps_to_take(controller: SimulationController, t_end_ms: float) -> int:
    """The steps left to ``t_end_ms``: the run takes ``round(t_end_ms / dt_mech)`` steps
    from t = 0, and the controller has taken ``mech_step_idx`` of them. None, logged,
    if a restart's checkpoint is at or past ``t_end_ms``."""
    remaining = round(t_end_ms / controller.dt_mech) - controller.mech_step_idx
    if remaining <= 0:
        logger.info(f"The checkpoint, at t = {controller.t} ms, is at or past t_end: no step")
    return max(remaining, 0)


def failure_at(controller: SimulationController, error: BaseException) -> tuple[str, float]:
    """``run.json``'s ``failure`` and ``t_fail_ms`` for an exception from a demo's loop,
    which is logged with its traceback. Call it in the ``except``.

    A step that raised before its ``mech_callback`` was rolled back: the controller's
    ``t`` is its start, and ``t_failed`` its end, which is ``t_fail_ms``. Anything
    raised after that, in ``mech_callback`` (the log row, ``results.h5``, the recorder)
    or in a periodic checkpoint, follows an accepted step: ``t_failed`` is None, and
    ``t_fail_ms`` is the controller's ``t``, that step's end, whose output may be half
    written.
    """
    t_failed = controller.t_failed
    if t_failed is not None:
        logger.exception(f"The coupled step ending at t = {t_failed} ms failed")
        return failure_of(error), t_failed
    logger.exception(f"Writing the output of the step ending at t = {controller.t} ms failed")
    return failure_of(error), controller.t


def write_end_checkpoint(checkpointer: Checkpointer, failure: str | None) -> None:
    """The checkpoint at the end of a run, at the controller's ``t``.

    Written at the end of a run that finished, or whose last step failed and was rolled
    back to its start (``t_failed`` is set). Not after a failure that followed an
    accepted step (``failure`` is set and ``t_failed`` is None): that step's log row,
    ``results.h5`` fields or recorder row may be missing, and a checkpoint at its end
    would leave them missing for good, so the last periodic checkpoint stays the
    restart point. Not while the backend has a step pending. At a time already
    checkpointed, only ``restart.json`` and the sidecars are new.
    """
    controller = checkpointer.controller
    if failure is not None and controller.t_failed is None:
        logger.warning(
            f"No checkpoint at t = {controller.t} ms: the failure followed an accepted "
            "step, whose output may be incomplete",
        )
        return
    # Both CoupledBackends have step_pending; the protocol does not say so.
    if cast(Any, controller.backend).step_pending:
        logger.warning(f"No checkpoint at t = {controller.t} ms: a step is pending")
        return
    checkpointer.write()


class _WriteRun:
    """:func:`~scheme_comparison.record.finish_after_artifacts`' last step for a demo
    with no ``Recorder``: ``write_run(extra)``. The failure, its time and the timings
    are the demo's own to write, so only the extras are passed on."""

    def __init__(self, write_run: Callable[[dict[str, Any]], None]):
        self.write_run = write_run

    def finish(
        self,
        *,
        failure: str | None,
        t_fail_ms: float | None,
        timings: Mapping[str, float],
        extra: Mapping[str, Any] | None = None,
    ) -> None:
        self.write_run(dict(extra or {}))


def finish(
    recorder: Recorder | None,
    checkpointer: Checkpointer,
    artifacts: Sequence[tuple[str, Callable[[], object]]],
    *,
    failure: str | None,
    t_fail_ms: float | None,
    timings: Mapping[str, float],
    here: Path,
    restart: bool,
    write_run: Callable[[dict[str, Any]], None] | None = None,
) -> None:
    """The end of a run, for the ``finally`` of its loop.

    In order, each guarded so that a failure cannot stop the rest: the end checkpoint
    (:func:`write_end_checkpoint`), then the demo's own ``artifacts`` (``(name, write)``
    pairs). Then ``run.json``, last, through
    :func:`~scheme_comparison.record.finish_after_artifacts`, with the extras
    ``provenance`` (:func:`~simcardemsx.provenance.provenance` taken in ``here``),
    ``history`` (the checkpointer's: every process that wrote the run) and ``restart``.

    ``run.json`` is written by exactly one of ``recorder`` (``Recorder.finish``, with
    the extras merged into its own record) and ``write_run``, which a demo with no
    ``Recorder`` gives: it is called with the extras, as a dict, and writes the rest of
    ``run.json`` itself. As with a recorder, it is not guarded, and an error from an
    artifact is raised after it if the loop did not fail. Raises ``TypeError`` if both
    or neither are given.

    Under MPI all of this is collective, so it is done only if every process finished, or
    every one failed alike. Otherwise nothing is written, ``run.json`` included: a process
    that failed (alone, if the others have not come here in :data:`FAILURE_TIMEOUT_S`)
    returns, so that its error reaches :func:`~simcardemsx.utils.run_collectively`, which
    ends the run, and one that did not fail raises ``RuntimeError``.
    """
    if (recorder is None) == (write_run is None):
        raise TypeError("finish takes exactly one of a recorder and write_run")
    if MPI.COMM_WORLD.size > 1:
        # 0: finished, 1: a step failed and was rolled back, 2: failed after a step
        rolled_back = checkpointer.controller.t_failed is not None
        state = 0 if failure is None else 1 if rolled_back else 2
        timeout = None if failure is None else FAILURE_TIMEOUT_S
        if not same_on_every_rank(MPI.COMM_WORLD, state, timeout):
            if failure is None:
                raise RuntimeError("Another process failed")
            logger.error("Not every process failed: ending the run without its last files")
            return
    finisher = recorder if recorder is not None else _WriteRun(cast(Callable, write_run))
    finish_after_artifacts(
        finisher,
        [("checkpoint", lambda: write_end_checkpoint(checkpointer, failure)), *artifacts],
        failure=failure,
        t_fail_ms=t_fail_ms,
        timings=timings,
        extra={
            "provenance": provenance(here),
            "history": checkpointer.history,
            "restart": restart,
        },
    )


# ----------------------------------------------------------------------
# Post-processing
# ----------------------------------------------------------------------


def result_functions(
    mesh: dolfinx.mesh.Mesh,
    settings: Mapping[str, Any],
    ep_names: Sequence[str],
) -> dict[str, dolfinx.fem.Function]:
    """One Function per ``results.h5`` name, on ``mesh``, on the space the run wrote it
    from, as the run's resolved ``settings`` describe it.

    ``ep_names`` (EP's, ``v`` and ``cai``) are on the EP ODE space
    (``settings["ep"]["ode_element"]``); ``u`` on pulse's displacement space
    (``settings["mechanics"]["u_space"]``, e.g. ``"P_2"``, built as pulse builds it);
    :data:`ACTIVATION_RESULTS` on the backend's scalar quadrature space at
    ``settings["mechanics"]["quadrature_degree"]``, with basix's default scheme, as both
    backends build it.
    """
    cell = mesh.basix_cell()
    ep_space = dolfinx.fem.functionspace(mesh, tuple(settings["ep"]["ode_element"]))
    family, degree = settings["mechanics"]["u_space"].split("_")
    u_space = dolfinx.fem.functionspace(
        mesh,
        basix.ufl.element(family, cell, int(degree), shape=(mesh.topology.dim,)),
    )
    quadrature_space = dolfinx.fem.functionspace(
        mesh,
        basix.ufl.quadrature_element(
            cell,
            value_shape=(),
            degree=settings["mechanics"]["quadrature_degree"],
        ),
    )
    spaces = {
        **dict.fromkeys(ep_names, ep_space),
        "u": u_space,
        **dict.fromkeys(ACTIVATION_RESULTS, quadrature_space),
    }
    return {name: dolfinx.fem.Function(space, name=name) for name, space in spaces.items()}


def _lumped_averager(
    source: dolfinx.fem.Function,
    target: dolfinx.fem.Function,
) -> Callable[[], None]:
    """:func:`~simcardemsx.averaging.make_averager`'s lumped nodal average onto a P1
    ``target``, component by component, for a vector-valued ``source``: each component
    of each node is the volume-weighted mean of that component over the cells around
    it. A quadrature ``source`` is integrated at its own points, as there."""
    space = target.function_space
    element = basix_element(source.function_space)
    quadrature = element.family_name == "quadrature"
    dx = ufl.dx(
        domain=space.mesh,
        metadata={"quadrature_degree": element.degree} if quadrature else None,
    )
    v = ufl.TestFunction(space)
    ones = ufl.as_vector([1.0] * int(np.prod(space.value_shape)))
    numerator = dolfinx.fem.form(ufl.inner(source, v) * dx)
    denominator = dolfinx.fem.assemble_vector(dolfinx.fem.form(ufl.inner(ones, v) * dx))
    denominator.scatter_reverse(dolfinx.la.InsertMode.add)
    denominator.scatter_forward()

    def refresh() -> None:
        values = dolfinx.fem.assemble_vector(numerator)
        values.scatter_reverse(dolfinx.la.InsertMode.add)
        values.scatter_forward()
        target.x.array[:] = values.array / denominator.array
        target.x.scatter_forward()

    return refresh


def write_p1_fields(
    path: Path,
    functions: Mapping[str, dolfinx.fem.Function],
    saved: Mapping[str, Mapping[float, np.ndarray]],
    shown: Mapping[str, str],
    at_each_time: Callable[[float, Mapping[str, dolfinx.fem.Function]], None] | None = None,
) -> None:
    """Write VTX at ``path`` of a run's fields on P1, at every time any of ``functions``
    was saved at.

    ``functions`` are one Function per ``results.h5`` name, all on one mesh, and
    ``saved`` their values by name and time, as
    :func:`~simcardemsx.results.read_results` returns them. ``shown`` maps each name in
    the VTX file to the name it shows: a P1 Function (vector-valued if the field is)
    holds it. A quadrature field, and any other discontinuous one (DG, such as a
    cellwise mask or fibre field), is averaged onto it: the lumped nodal average of
    :func:`~simcardemsx.averaging.make_averager`, the volume-weighted mean over the cells
    around each node, component by component for a vector. A point interpolation of a
    discontinuous field would take each node's value from whichever neighbouring cell it
    visits last. A continuous field is interpolated.

    At each time, in order, every one of ``functions`` saved at it takes its saved
    values (the others keep theirs, so a field not saved at a time keeps its last saved
    value), the P1 Functions are refreshed and written, and ``at_each_time(t, p1)`` is
    called with them, by their VTX names.
    """
    p1: dict[str, dolfinx.fem.Function] = {}
    refresh: list[Callable[[], None]] = []
    for name, source_name in shown.items():
        source = functions[source_name]
        space = source.function_space
        shape = tuple(space.value_shape)
        target = dolfinx.fem.Function(
            dolfinx.fem.functionspace(space.mesh, ("P", 1, shape) if shape else ("P", 1)),
            name=name,
        )
        element = basix_element(space)
        if element.family_name != "quadrature" and not element.discontinuous:
            refresh.append(functools.partial(target.interpolate, source))
        elif shape:
            refresh.append(_lumped_averager(source, target))
        else:
            refresh.append(make_averager(source, target))
        p1[name] = target

    mesh = next(iter(p1.values())).function_space.mesh
    times = sorted({t for by_time in saved.values() for t in by_time})
    writer = dolfinx.io.VTXWriter(mesh.comm, path, list(p1.values()))
    try:
        for t in times:
            for name, f in functions.items():
                if t in saved[name]:
                    f.x.array[:] = saved[name][t]
            for update in refresh:
                update()
            writer.write(t)
            if at_each_time is not None:
                at_each_time(t, p1)
    finally:
        writer.close()


# The plots' colours: one series per panel, so one hue.
SERIES = "#2a78d6"
INK = "#0b0b0b"
INK_SECONDARY = "#52514e"
GRID = "#e4e3df"


class Panel(NamedTuple):
    """One quantity over time: a line, or with ``counts`` a dot per value on an integer
    axis. ``nan`` values (times the quantity was not saved at) are left out."""

    title: str
    t: np.ndarray
    values: np.ndarray
    counts: bool = False


def plots_available() -> bool:
    """Whether matplotlib can be imported; if not, a warning says the plots are skipped."""
    try:
        import matplotlib  # noqa: F401
    except ImportError:
        warnings.warn("matplotlib is not available: the plots are skipped", stacklevel=3)
        return False
    return True


def figure(path: Path, panels: Sequence[Panel]) -> None:
    """The panels stacked over a shared time axis, one series each, saved at ``path``.

    Uses matplotlib's ``Figure`` API, with no pyplot and no global backend.
    """
    from matplotlib.figure import Figure
    from matplotlib.ticker import MaxNLocator

    fig = Figure(figsize=(7.0, 0.6 + 2.2 * len(panels)), layout="constrained")
    axes = fig.subplots(len(panels), 1, sharex=True, squeeze=False)[:, 0]
    for ax, panel in zip(axes, panels):
        keep = np.isfinite(panel.values)
        t, values = panel.t[keep], panel.values[keep]
        if panel.counts:
            ax.plot(t, values, linestyle="none", marker="o", markersize=5, color=SERIES)
            ax.yaxis.set_major_locator(MaxNLocator(integer=True))
            ax.set_ylim(bottom=0)
        else:
            ax.plot(t, values, color=SERIES, linewidth=1.5)
            # Plain tick labels: an offset ("1e-5+9.999e-1") would sit on the title.
            ax.ticklabel_format(axis="y", useOffset=False)
        ax.set_title(panel.title, loc="left", fontsize=10, color=INK)
        ax.grid(True, color=GRID, linewidth=0.6)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(INK_SECONDARY)
        ax.tick_params(colors=INK_SECONDARY, labelcolor=INK_SECONDARY, labelsize=8)
    axes[-1].set_xlabel("t (ms)", color=INK_SECONDARY)
    fig.savefig(path, dpi=150)


def plot_ecg(
    rows: Sequence[Mapping[str, float]],
    path: Path,
    layout: Sequence[Sequence[str]],
    *,
    title: str = "Pseudo-ECG",
) -> None:
    """The leads of ``layout`` (one tuple of lead names per row) over time, from ``rows``
    (``t_ms`` and one column per lead), each on its own y-axis (a shared scale flattens
    the small leads), with a shared time axis. Uses matplotlib's ``Figure`` API, with no
    pyplot."""
    from matplotlib.figure import Figure

    t = np.array([row["t_ms"] for row in rows])
    fig = Figure(figsize=(12.0, 6.5), layout="constrained")
    axes = fig.subplots(len(layout), len(layout[0]), sharex=True, sharey=False)
    for r, leads in enumerate(layout):
        for c, lead in enumerate(leads):
            ax = axes[r, c]
            ax.axhline(0.0, color=GRID, linewidth=1.0)
            ax.plot(t, [row[lead] for row in rows], color=SERIES, linewidth=1.5)
            ax.set_title(lead, loc="left", fontsize=10, color=INK)
            ax.grid(True, color=GRID, linewidth=0.6)
            ax.set_axisbelow(True)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            for side in ("left", "bottom"):
                ax.spines[side].set_color(INK_SECONDARY)
            ax.tick_params(colors=INK_SECONDARY, labelcolor=INK_SECONDARY, labelsize=8)
            if c == 0:
                ax.set_ylabel("potential (scaled)", color=INK_SECONDARY, fontsize=8)
            if r == len(layout) - 1:
                ax.set_xlabel("t (ms)", color=INK_SECONDARY)
    fig.suptitle(title, x=0.0, ha="left", fontsize=11, color=INK)
    fig.savefig(path, dpi=150)


def media_available() -> bool:
    """Whether pyvista and imageio can be imported; if not, a warning says the media are
    skipped."""
    for name in ("pyvista", "imageio"):
        try:
            __import__(name)
        except ImportError:
            warnings.warn(f"{name} is not available: the media are skipped", stacklevel=3)
            return False
    return True


#: The widest GIF :func:`animate` writes, and the size it warns above (bytes).
MAX_GIF_WIDTH = 640
MAX_GIF_BYTES = 2_000_000


def animate(
    path: Path,
    meshes: Sequence[dolfinx.mesh.Mesh],
    frame: Callable[[int], Sequence[tuple[np.ndarray | None, np.ndarray]]],
    n_frames: int,
    *,
    titles: Sequence[str],
    scalar: str,
    clim: tuple[float, float],
    fps: int = 8,
    size: tuple[int, int] = (640, 360),
    caption: Callable[[int], str] | None = None,
    zoom_out: float = 1.0,
    view_direction: Sequence[float] | np.ndarray | None = None,
    view_up: Sequence[float] | np.ndarray | None = None,
    clip: tuple[Sequence[float] | np.ndarray, Sequence[float] | np.ndarray] | None = None,
    scalar_bar: Mapping[str, Any] | None = None,
) -> Path | None:
    """Write a GIF at ``path``: one subplot per mesh, off screen, ``n_frames`` frames.

    ``frame(i)`` gives, for each mesh, a P1 point displacement of shape
    ``(num_vertices, 3)`` (or ``None``) and a P1 scalar of shape ``(num_vertices,)``, in
    the order of ``dolfinx.plot.vtk_mesh`` on a P1 space (the order of the P1 dofs). The
    surface of each mesh is drawn warped by its displacement and coloured by its scalar,
    named ``scalar`` on the one colour bar shared by all, over ``clim``.

    Returns ``None``, after :func:`media_available` has warned, when pyvista or imageio
    is missing. ``size`` is the window in pixels, whose width is at most 640; the
    function warns if the file exceeds 2 MB. ``caption(i)``, if given, is drawn top right
    on frame ``i`` (in the last subplot). ``zoom_out`` scales the camera's distance, for
    narrow subplots. ``view_direction``, if given, is the direction from the mesh's centre
    to the camera (default ``(-0.6, -1.0, 0.8)``, not normalized, since only its direction
    is used), for every subplot. ``view_up`` is the camera's up vector (default +z).
    ``clip``, if given, is a plane ``(normal, origin)`` through which each mesh is cut
    before its surface is extracted: the half the normal points to is removed, so a camera
    on that side (``view_direction`` = the normal) looks at the cut face. The cut keeps
    whole cells (``crinkle``), so the points are still a subset of the P1 dofs and the
    clipped surface is warped and coloured exactly as the unclipped one.
    """
    if size[0] > MAX_GIF_WIDTH:
        raise ValueError(f"a GIF is at most {MAX_GIF_WIDTH} px wide, not {size[0]}")
    if not media_available():
        return None
    import pyvista

    theme = pyvista.themes.DocumentTheme()  # white, with black text
    shading: dict[str, Any] = {"ambient": 0.3, "diffuse": 0.7, "specular": 0.0}
    plotter = pyvista.Plotter(
        off_screen=True,
        shape=(1, len(meshes)),
        window_size=list(size),
        border=False,
        theme=theme,
    )
    surfaces = []
    actor = None
    for i, (mesh, title) in enumerate(zip(meshes, titles)):
        plotter.subplot(0, i)
        space = dolfinx.fem.functionspace(mesh, ("P", 1))
        grid = pyvista.UnstructuredGrid(*dolfinx.plot.vtk_mesh(cast(Any, space)))
        if clip is not None:
            grid.point_data["dof"] = np.arange(grid.n_points)
            normal, origin = (np.asarray(v, dtype=float) for v in clip)
            # invert=True keeps the side opposite the normal; crinkle keeps whole cells
            cut = grid.clip(normal=normal, origin=origin, invert=True, crinkle=True)
            boundary = cut.extract_surface(
                pass_pointid=False,
                pass_cellid=False,
                algorithm="dataset_surface",
            )
            dofs = np.asarray(boundary["dof"]).astype(int)
        else:
            boundary = grid.extract_surface(
                pass_pointid=True,
                pass_cellid=False,
                algorithm="dataset_surface",
            )
            dofs = np.asarray(boundary["vtkOriginalPointIds"])
        boundary[scalar] = np.zeros(len(dofs))
        actor = plotter.add_mesh(
            boundary,
            scalars=scalar,
            clim=clim,
            cmap="viridis",
            show_scalar_bar=False,
            **shading,
        )
        plotter.add_text(title, font_size=9)
        lo, hi = np.array(grid.bounds[::2]), np.array(grid.bounds[1::2])
        centre, diagonal = (lo + hi) / 2, float(np.linalg.norm(hi - lo))
        direction = np.array([-0.6, -1.0, 0.8] if view_direction is None else view_direction)
        direction = direction / np.linalg.norm(direction) * np.linalg.norm([-0.6, -1.0, 0.8])
        plotter.camera_position = [
            tuple(centre + zoom_out * diagonal * direction),
            tuple(centre),
            (0.0, 0.0, 1.0) if view_up is None else tuple(float(v) for v in view_up),
        ]
        surfaces.append((boundary, dofs, np.array(grid.points)))
    plotter.link_views()
    assert actor is not None
    bar: dict[str, Any] = {
        "title": scalar,
        "mapper": actor.mapper,
        "vertical": False,
        "n_labels": 5 if len(meshes) == 1 else 3,
        "fmt": "%.3g",
        "position_x": 0.3,
        "position_y": 0.02,
        "width": 0.4,
        "height": 0.06,
        "title_font_size": 12,
        "label_font_size": 10,
    }
    bar.update(scalar_bar or {})
    plotter.scalar_bars.add_scalar_bar(**bar)
    path.parent.mkdir(parents=True, exist_ok=True)
    plotter.open_gif(str(path), fps=fps)
    try:
        for i in range(n_frames):
            for (boundary, dofs, rest), (u, values) in zip(surfaces, frame(i)):
                boundary.points = (rest if u is None else rest + u)[dofs]
                boundary[scalar] = np.asarray(values)[dofs]
            if caption is not None:
                plotter.subplot(0, len(meshes) - 1)
                plotter.add_text(caption(i), position="upper_right", font_size=9, name="caption")
            plotter.write_frame()
    finally:
        plotter.close()
        del plotter  # now, rather than at exit, where pyvista prints errors freeing it
    if path.stat().st_size > MAX_GIF_BYTES:
        warnings.warn(f"{path} is {path.stat().st_size} bytes, over 2 MB", stacklevel=2)
    return path


#: The repository root: ``provenance.json`` records the paths under it relative to it.
REPOSITORY = Path(__file__).resolve().parent.parent


def _relative_to_repository(value: Any) -> Any:
    """``value`` with every absolute path under :data:`REPOSITORY`, at any depth of dicts
    and lists, made relative to it; other values as they are."""
    if isinstance(value, dict):
        return {key: _relative_to_repository(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_relative_to_repository(item) for item in value]
    if isinstance(value, str) and value.startswith("/"):
        try:
            return Path(value).relative_to(REPOSITORY).as_posix()
        except ValueError:
            return value
    return value


def _run_record(folder: Path) -> dict[str, Any]:
    """A run's settings, from its ``config.resolved.toml``, or from its ``run.json`` for a
    run that has none, and the ``provenance`` and ``history`` of its ``run.json``."""
    toml, run_json = folder / "config.resolved.toml", folder / "run.json"
    run = json.loads(run_json.read_text()) if run_json.exists() else None
    if toml.exists():
        record = read_resolved_settings(toml)
    elif run is not None:
        record = dict(run)
    else:
        raise FileNotFoundError(f"{folder} holds neither config.resolved.toml nor run.json")
    for key in ("provenance", "history"):
        if run is not None and key in run:
            record[key] = run[key]
    return record


def drawing_provenance() -> dict[str, Any]:
    """:func:`~simcardemsx.provenance.provenance` of the repository, for the code that draws
    media. Take it before writing any medium: a medium rewritten in a tracked folder makes
    the tree dirty by itself."""
    return provenance(REPOSITORY / "examples")


def write_media_provenance(
    folder: Path,
    output_dirs: Mapping[str, Path],
    command: Sequence[str],
    drawn: Mapping[str, Any] | None = None,
) -> Path:
    """Write ``folder/provenance.json`` for the media in ``folder``: ``drawn``, the
    :func:`drawing_provenance` the caller took before it wrote any medium, or, if it is
    ``None``, this process's taken now (``provenance``: the commit that drew the media),
    each named run (``runs``: its settings, from its ``config.resolved.toml``, or
    from its ``run.json`` for a run that has none, such as a one-element study, and its
    ``run.json``'s ``provenance`` and ``history``: the commits that ran it), the
    ``command`` line and the UTC ``date``. Paths under the repository are recorded
    relative to its root. Returns the path."""
    folder.mkdir(parents=True, exist_ok=True)
    record = {
        "provenance": dict(drawn) if drawn is not None else drawing_provenance(),
        "runs": {name: _run_record(Path(d)) for name, d in output_dirs.items()},
        "command": list(command),
        "date": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
    }
    path = folder / "provenance.json"
    path.write_text(json.dumps(_relative_to_repository(record), indent=2, default=str) + "\n")
    return path


def cell_containing(mesh: dolfinx.mesh.Mesh, point: np.ndarray) -> int:
    """A local cell of ``mesh`` that holds ``point`` (shape ``(1, 3)``). Raises
    ``ValueError`` if none does."""
    tree = dolfinx.geometry.bb_tree(mesh, mesh.topology.dim)
    candidates = dolfinx.geometry.compute_collisions_points(tree, point)
    cells = dolfinx.geometry.compute_colliding_cells(mesh, candidates, point).links(0)
    if len(cells) == 0:
        raise ValueError(f"The point {point[0].tolist()} is not in the mesh")
    return int(cells[0])
