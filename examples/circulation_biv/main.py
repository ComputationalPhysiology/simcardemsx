"""Stage A: EP-driven contraction of the UKB biventricular mesh in a closed-loop circulation.

This is pulse's ``demo/time_dependent/monolithic_3d0d_biv.py`` with the prescribed
Bestel tension replaced by simcardemsx's activation: beat (EP, monodomain) drives the
``mechanics`` component of the zeta split of ToR-ORd-Land, stepped inside the
mechanics Newton iteration by :class:`~simcardemsx.backends.GeneratedActivation`,
through :class:`~simcardemsx.controller.SimulationController`. The mechanics is a
``pulse.DynamicProblem`` whose two cavities are closed by Regazzoni's circuit
(``pulse.circulation.GotranxCirculation``), with the circuit's states in the same
Newton system as the displacement and both cavity pressures;
:class:`~simcardemsx.mechanics.CirculationClock` sets the circuit's clock on the
controller's.

The set-up follows the demo:

1. the mean UKB shape at end diastole, clipped at the valve plane, in metres, with
   LDRB fibres on ``Quadrature_6``;
2. Regazzoni's circuit, run alone from the mesh's end-diastolic volumes to a limit
   cycle, gives the end-diastolic pressures;
3. the mesh is prestressed to those pressures, to recover the unloaded reference;
4. a volume-controlled inflation takes it back to the end-diastolic volumes;
5. the coupled problem starts from there, with the circuit state of step 2.

EP runs on a mesh of its own (``ep_mesh.py``): the unloaded mechanics mesh refined
``--ep-refine`` times (default 2: about 28.6k nodes and 2.3 mm, against the mechanics'
709 nodes), so the two are nested, with LDRB fibres on DG0 and ToR-ORd's endo, mid and epi
layers. Each node runs its layer's cell type, from that type's steady state, and the
orthotropic conductivities are calibrated so that a plane wave travels at 0.67, 0.30 and
0.17 mm/ms along the fibres, the sheets and the sheet normal (Wang et al. (2021)) on beat's
slab whose mean edge length is the EP mesh's (``cells.py``). The velocities hold on the
slab; the BiV's own are not measured. The monodomain model keeps
beat's consistent mass. EP is on P1 and by default (``--ep durrer``) activated by
Durrer's endocardial sequence (beat's ``EndocardialActivation``, its anterior direction
towards the pulmonary valve's centroid, :func:`pv_point`), which stimulates the PDE once
per beat (1000 ms, the circuit's). The alternatives are ToR-ORd's own cellular stimulus
(``--ep synchronous``: every point fires at ``t = 0``) and reaction-eikonal EP
(``--ep re+``, ``re-``). Mechanics steps are 2 ms, EP steps 0.05 ms. The cell step is
beat's compiled C (``--ep-backend c``, the default, with ``--ep-threads`` OpenMP threads),
or the generated numpy (``--ep-backend numpy``). The two agree to round-off and the points
are independent, so neither option is physics: a restart may change either, and one that
changes the backend agrees with the uninterrupted run at round-off, not bit for bit.

The cell model is ToR-ORd + Land composed from odezoo and split in two at
the zeta states (``examples/odefiles/composed.py``, as the slab's default). Land's
calibration is :data:`odefiles.composed.LAND_CALIBRATION` with ``Tref`` multiplied by
``--tref``, by default 3 (:data:`TREF_SCALE`, which records the sweep that chose it). At
``--tref 1`` the LV's isovolumic peak stays about 2 mmHg below aortic pressure and it does
not eject in the first beat; the RV does (measured with the earlier hand-made model).
The default of 3 is physcardems' eLife scale. Both ventricles eject with it, and their
valves open with a margin of about 5 mmHg under Durrer activation (the README's table).

The first run needs ``fenicsx-ldrb`` (numba 0.68 or later), odezoo and beat 0.16 or later.
The README shows the committed media, drawn by ``post.py --media`` from one run.

Output goes to ``--outdir``, in the upstream CLIs' layout (:mod:`simcardemsx.results`):

- ``config.resolved.toml``: :func:`settings`, rewritten by every run, fresh or restarted.
- ``results.h5``: EP's ``v`` and ``cai`` (P1) every ``--save-every-ep`` ms, and ``u``,
  ``lmbda``, ``tension_kPa`` and ``stiffness_kPa`` (the last three on the backend's
  quadrature points) every ``--save-every`` ms, all from t = 0. Every ``--save-every``
  also saves what crosses: each forward name (``S``, ``W``) on the EP mesh,
  ``input_<name>`` (what the backend received) and ``lmbda_ep`` (the stretch EP holds).
- ``log.csv``: one row at ``t = 0`` and one after each mechanics step, appended as the
  run goes. ``V_*_mL`` are the 3D cavity volumes ``V(u)`` and ``p_*_mmHg`` the cavity
  pressures; the ``circuit_*`` columns are every circuit state in the circuit's own
  units (``V_*`` mL, ``p_*`` mmHg, ``Q_*`` mL/s); ``total_volume_mL`` is the total
  blood volume with the 3D cavity volumes in place of the circuit's ``V_LV``/``V_RV``
  and ``conservation_drift`` its relative change since ``t = 0``; ``Ta_mean_kPa`` is
  the volume mean of the backend's ``active_tension``; ``<name>_mean_ep`` and
  ``<name>_mean_mech`` are each crossing's volume mean on the EP mesh and on the
  mechanics mesh (the transfer's evidence); at ``t = 0`` the forward crossings'
  ``S_mean_mech`` and ``W_mean_mech`` are 0, since they are the backend's inputs, which
  the first forward transfer writes after that row; ``newton_iterations`` is 0 at
  ``t = 0``, where nothing is solved.
- ``restart.h5`` and ``restart.json``: a checkpoint every ``--checkpoint-every`` ms and
  at the end of the run, with the scheme comparison's ``restart_recorder_<t>.npz``.
- ``pv_loops.png``: pressure-volume loops, and pressures, volumes and tension in time.
- ``summary.json``: per ventricle, ``EDV_mL`` and ``ESV_mL``, the largest and
  smallest ``V`` over the run, with ``V_range_mL``, their difference, and
  ``V_range_fraction``, that over ``EDV_mL``. These are not a stroke volume and an
  ejection fraction: the run is not a periodic beat, and ``V`` also changes while the
  outflow valve is shut. Then the peak pressure, and the intervals in which the
  outflow valve is open (``p_LV > p_AR_SYS``, ``p_RV > p_AR_PUL``: exactly where the
  circuit's smooth-diode flows ``Q_AV``/``Q_PV`` are positive), each with the volume
  ejected over it (``ejected_mL``, the volume actually ejected), and ``ejects``,
  whether any was. Then the largest conservation drift, and the Newton iteration
  counts with ``failed_at_ms``, the controller's time when the loop raised, if it did,
  and ``tref_scale``, the ``--tref`` the run used. After a restart, both cover the
  whole run, from ``log.csv``. ``summary.json`` also records ``ep_mesh``, the EP mesh's
  metadata with the calibrated conductivities and the velocities they give, and
  ``ep_step``, the backend and threads of this process's cell step. Per ventricle it
  also has ``outflow_margin_mmHg``, the largest ``p - p_out`` (negative if the valve
  never opens), and at the top level ``Ta_mean_rest_kPa``, the mean ``Ta`` after the
  first step, before the activation's tension rises. ``post.py``'s ``post/summary.json``
  adds the activation span and median from the saved ``v``, and ``unloading``.
- ``unloading.json`` (a fresh run only): the unloaded and end-diastolic volumes, the
  end-diastolic and inflated pressures, and ``reinflation_error_mm``, the largest
  distance between the unloaded mesh displaced by the inflation's ``u`` and the
  end-diastolic mesh, at the P1 dofs. The volumes are pulse's, each cavity closed by a
  flat lid over its opening at the base (:data:`UNLOADING`). The re-inflation error and
  the gap between the inflated and the end-diastolic pressures are what is left of the
  prestress's round trip: the P2 displacement on the linear mesh, whose reference
  ``geometry.deform`` straightens between the vertices (the README).
- ``timings.json``: this process's wall time in the EP ODE step, the EP PDE step and
  the mechanics solve (as in ``slab``), plus the loop and the
  whole run, ``setup_s`` (the start of ``main`` to the start of the loop) and
  ``newton_its``, the total of Newton iterations (after a restart, only the part it
  ran).
- ``steps.csv``, ``run.json`` (last, with the provenance of every process that wrote
  the run) and, with ``--snapshot-every``, ``snapshots.npz``: the scheme comparison's
  record of the run (``scheme_comparison/record.py``).

``post.py`` writes ``summary.json`` and ``pv_loops.png`` again from these, by the same
functions, with VTX fields and λ and ``Ta`` statistics, into ``post/``.

The folder rules are the CLIs'. A run refuses a folder that holds any of these files,
unless ``--overwrite`` (which deletes only them) or ``--restart`` is given. The default
folder may hold the results of a run from before these rules, so a plain re-run into it
is refused too. ``--restart`` continues from the checkpoint, and refuses one written
with other physics (:func:`physics`): it may change ``--t-end`` and the output options,
nothing else. If the checkpoint is at or past ``--t-end`` it takes no step. A restart
still builds the problem, and reads the circuit's operating point and the prestress
from the cache, but skips the inflation and the initial state of the problem and the
backend, which the checkpoint replaces.

It runs under MPI too (``mpirun -n <n> python3 main.py``), writing the same files, which
``post.py`` reads in serial. Rank 0 alone builds whatever is not cached yet
(:func:`prepare_caches`, the steady states and the calibration), so the caches do not
depend on the number of processes.

The mesh, the circuit's operating point and the prestressed displacement are cached
under ``meshes/``. The mesh is keyed only by whether it exists; delete that directory
after changing its size. The operating point (``cache/circ_state.json`` and the
prestress) records the fingerprint of its inputs in ``cache/operating_point.json``
(:func:`operating_point_fingerprint`: the end-diastolic volumes, the mesh's coordinates
as solved on, the period, the geometry, mechanics, circuit and initial-state settings,
:data:`UNLOADING` among them),
and a run that finds another fingerprint, or none, computes it again, so it needs no
deleting; ``post.py`` refuses it instead. The EP mesh of each refinement level with its
calibrated conductivities (``ep_r<n>/``) and the steady states (``cache/steady_states/``,
keyed by beat's hash of their inputs) are cached there too. The EP mesh records its LDRB
angles and layer sizes, and a run refuses a cached one whose recipe is not its own, or
which is not nested in the unloaded mechanics mesh (after a new prestress, say), naming
the folder to delete: delete ``ep_r<n>/`` after changing the LDRB angles, the layer
sizes or the unloaded mesh. The calibration
(``calibration.json``) is keyed by a fingerprint of its inputs, all but Land's ``Tref``,
which EP does not read, and recomputes itself when they change (:func:`cells.calibrate`),
so it needs no deleting.

Generating the mesh needs ``ukb-atlas`` (with pyvista, for the clipping) and
``fenicsx-ldrb``, and building an EP mesh needs ``fenicsx-ldrb``; install them by hand
when you need them, ``python3 -m pip install ukb-atlas fenicsx-ldrb pyvista`` (the first
two are also in the ``demo`` extra). Mind numpy: ``fenicsx-ldrb`` depends
on numba, which before 0.68 requires numpy < 2.5, so installing it may downgrade a
newer numpy -- in the dev container 2.5.3 became 2.4.6 -- and putting that numpy back
afterwards leaves numba, and with it ``ldrb``, unimportable; numba 0.68 accepts numpy
2.5. Running from cached meshes needs none of them, and a run that would need ldrb
without it ends before anything is built. The compiled cell step needs a C compiler
(``$CC``, else ``cc``, which dolfinx needs anyway) and, with ``--ep-threads`` above 1,
OpenMP; without them the run ends at once, naming ``--ep-backend numpy`` or
``--ep-threads 1``.
"""

import argparse
import dataclasses
import functools
import hashlib
import inspect
import json
import logging
import os
import shutil
import sys
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Callable

from mpi4py import MPI

import beat
import beat.units
import dolfinx
import io4dolfinx
import numpy as np
import pint
import pulse
import ufl
from beat.activation_sequence import DURRER_ROOT_SITES, EndocardialActivation
from beat.eikonal import Source, solve_eikonal
from beat.reaction_eikonal import ExponentialFoot, FootCurrentODESolver
from circulation import base, regazzoni2020
from circulation.units import mmHg_to_kPa
from pulse.circulation import ChamberCoupling, GotranxCirculation, mL, mmHg

import cardiac_geometries
import cardiac_geometries.geometry
from simcardemsx.averaging import basix_element
from simcardemsx.backends import GeneratedActivation
from simcardemsx.checkpoint import IO_BACKEND, Checkpointer
from simcardemsx.conductivity import PulledBackConductivity
from simcardemsx.controller import SimulationController, dolfin_ode_solver
from simcardemsx.mechanics import CirculationClock
from simcardemsx.ode_model import EP_SCHEME, compile_ep_scheme, load_ode_modules
from simcardemsx.results import ARTIFACTS, CsvLog, ResultsWriter, write_resolved_settings
from simcardemsx.utils import on_rank0, run_collectively

logger = logging.getLogger(__name__)

HERE = Path(__file__).resolve().parent
# scheme_comparison, demo_io and this example's post sit next to this example, not in
# the installed package.
sys.path.insert(0, str(HERE.parent))
import demo_io  # noqa: E402
from odefiles.composed import (  # noqa: E402
    LAND_CALIBRATION,
    cell_model_settings,
    composed_odefile,
    place,
)
from scheme_comparison.record import Recorder  # noqa: E402

from circulation_biv import cells, ep_mesh  # noqa: E402
from circulation_biv.post import plot, reinflation_error_mm, summarise  # noqa: E402

GEODIR = HERE / "meshes" / "ukb_mean_ed_clipped"
PRESTRESS_FILE = "prestress_biv.h5"
#: The record of what the cached operating point (``circ_state.json`` and
#: :data:`PRESTRESS_FILE`) was computed from (:func:`operating_point_fingerprint`).
OPERATING_POINT_FILE = "operating_point.json"
#: How pulse measures and unloads the cavities, from the release ``pyproject.toml``
#: requires: a cavity open at the base is closed by a flat lid over its opening, wherever
#: the origin is (pulse 0.12.0), and ``PrestressProblem`` takes the fibres as the
#: end-diastolic mesh's and pulls them back itself, so the forward problem's are mapped
#: before ``geometry.deform`` (pulse 0.13.1). Part of the physics and of the operating
#: point's fingerprint, so neither a checkpoint nor a cache from an earlier pulse is used.
UNLOADING = {
    "cavity_volume": "closed by a flat lid over the opening (pulse >= 0.12.0)",
    "fibres": "end-diastolic, pulled back by PrestressProblem, mapped before deform "
    "(pulse >= 0.13.1)",
}

CHAMBERS = ("LV", "RV")

CHAR_LENGTH = 10.0  # mm; the demo's: the atlas is smooth, so a coarse mesh suffices
#: LDRB's angles (degrees), of the mechanics' fibres and of EP's alike.
LDRB_ANGLES = {
    "alpha_endo_lv": 60,
    "alpha_epi_lv": -60,
    "alpha_endo_rv": 90,
    "alpha_epi_rv": -25,
    "beta_endo_lv": -20,
    "beta_epi_lv": 20,
    "beta_endo_rv": 0,
    "beta_epi_rv": 20,
}
#: The demo's quadrature degree, for the geometry, its ``Quadrature_6`` fibres and the
#: backend's states alike: FFCx evaluates a whole integral at a quadrature-element
#: coefficient's own degree, so all three must agree.
QUAD_DEGREE = 6

PERIOD = 1000.0  # ms: one beat, the circuit's RR = 1 / HR and ToR-ORd's pacing period

#: The default ``--tref``, the scale of Land's ``Tref`` in ``LAND_CALIBRATION``:
#: physcardems' eLife scale. It was chosen as the smallest of 3, 4, 5 and 6 under which both
#: ventricles' ``outflow_margin_mmHg`` (the largest ``p - p_out``) reached 5 mmHg in the
#: first beat. At f273df4, with the current cell scheme and the corrected Durrer direction,
#: 3 gives 4.99 / 5.15 and both still eject, so it was kept. Swept on 2026-11-30 at 081336d
#: (pulse 0.13.1's lid-closed cavity volumes and fibre pull-back), 500 ms each, with the
#: defaults (``durrer``, ``--ep-refine 2``, the composed model), as ``--tref``: LV / RV
#: margin in mmHg, LV / RV peak pressure in mmHg.
#:
#: - 3: 5.187 / 5.423, 110.2 / 25.4 (physcardems' eLife scale, ``LAND_SCALES``)
#: - 4: 5.917 / 5.958, 114.3 / 26.0
#: - 5: 6.446 / 6.336, 116.7 / 26.4
#: - 6: 6.848 / 6.624, 118.3 / 26.7
#:
#: Both ventricles eject under all four. The sweep at fa23b9b, under pulse 0.11.1's cavity
#: volumes about the origin, chose 4 (3 gave 4.999 / 4.756). Earlier, with the hand-made
#: model and synchronous activation, the LV's aortic valve did not open in the first beat at
#: ``--tref 1``.
TREF_SCALE = 3.0
DT_MECH = 2.0  # ms, the demo's; the default of --dt-mech
SCHEMES = ("monolithic", "segregated", "stabilized")
#: ``durrer``: Durrer's endocardial activation sequence (beat's ``EndocardialActivation``)
#: stimulates the monodomain PDE once per beat. ``synchronous``: every point fires at
#: t = 0 (ToR-ORd's own stimulus), with beat's monodomain PDE. ``re+``, ``re-``:
#: reaction-eikonal EP, activated from the whole LV and RV endocardium at t = 0 (Petras
#: et al. 2023), with (``re+``) or without (``re-``) the PDE.
EP_MODES = ("durrer", "synchronous", "re+", "re-")
#: Fibre conduction velocity (m/s) of the eikonal solve under ``--ep re+`` and ``re-``,
#: tuned on 2026-11-24 so that total activation takes about 80 ms: at a fibre CV of 1 m/s
#: (sheet 2/3, normal 1/3, sources the whole LV and RV endocardium) the largest activation
#: time of this geometry is 23.2 ms and t_a is proportional to 1/CV, so CV_F = 23.2 / 80 =
#: 0.29 m/s (max t_a 79.99 ms). The mesh is the atlas mean at end diastole, clipped, with
#: char_length 10 mm (2186 cells), as cached by numerical_experiments/circulation_biv, the
#: geometry only (not the prestressed one the run activates). The sheet and normal
#: velocities are 2/3 and 1/3 of it. The run activated on the unloaded (prestressed-back)
#: geometry, where a hand run measured total_activation_ms = 81.5 ms (79.99 ms on the
#: tuning mesh), within the literature's 75-100 ms. Since then the eikonal runs on the EP
#: mesh, along its own LDRB fibres rather than the mechanics' cell averages, so the span
#: differs; post.py measures the one it gets (``total_activation_ms``).
CV_F = 0.29
#: ``--ep durrer``: the speed of the fast endocardial layer (mm/ms) and the height of the
#: heart frame (0 at the apex, 1 at the base) up to which the endocardium is stimulated.
#: The speed is Wang et al. (2021, Europace 23:i143)'s 89.5 cm/s, which they calibrated to
#: a simulated QRS of 100 ms with ToR-ORd + Land; beat's default, 2 mm/ms, gave a pseudo-ECG
#: QRS of about 50 ms here. The height is beat's default.
ENDOCARDIAL_CV = 0.895
ENDOCARDIAL_MAX_HEIGHT = 0.85
DT_EP = 0.05  # ms
EP_REFINE = 2  # the default of --ep-refine
#: ``c``: beat's compiled C cell step (``ode_model.compile_ep_scheme``); ``numpy``: the
#: generated module's own.
EP_BACKENDS = ("c", "numpy")
CALIBRATION_FILE = "calibration.json"

#: Absolute Newton tolerance of the coupled problem, tightened from pulse's default
#: 1e-6 as in every coupled problem of this package. The cavity constraint rows are
#: ``V_state - V(u)`` in m^3, so 1e-6 would allow volume errors of up to a millilitre.
SNES_ATOL = 1e-9

EP_RESULTS = ("v", "cai")
#: Everything a run writes into its output folder, and so what --overwrite deletes.
OUTPUT_ARTIFACTS = (
    *ARTIFACTS,
    *demo_io.RECORDER_ARTIFACTS,
    "summary.json",
    "pv_loops.png",
    "unloading.json",
)
#: The arguments that do not define the physics: the run's length, its output, and how
#: the cell step is computed, which changes its results only at round-off.
NOT_PHYSICS = (
    "ep_backend",
    "ep_threads",
    "t_end",
    "outdir",
    "snapshot_every",
    "save_every",
    "save_every_ep",
    "checkpoint_every",
    "restart",
    "overwrite",
)


def accumulate_time(fn: Callable, totals: dict[str, float], key: str) -> Callable:
    """Wrap ``fn`` so that the wall time spent in it is added to ``totals[key]``."""

    @functools.wraps(fn)
    def timed(*args, **kwargs):
        start = time.perf_counter()
        try:
            return fn(*args, **kwargs)
        finally:
            totals[key] += time.perf_counter() - start

    return timed


def _at_least(minimum: int) -> Callable[[str], int]:
    """An argparse ``type``: an integer of at least ``minimum``."""

    def parse(text: str) -> int:
        value = int(text)
        if value < minimum:
            raise argparse.ArgumentTypeError(f"must be at least {minimum}, got {value}")
        return value

    return parse


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """The command line, with ``save_every`` resolved from its default. More than one
    ``--ep-threads`` is refused with ``--ep-backend numpy``, which has none."""
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--t-end",
        type=float,
        default=PERIOD,
        help="End time in ms (default: %(default)s, one beat). "
        "Rounded to a whole number of mechanics steps.",
    )
    parser.add_argument(
        "--scheme",
        choices=SCHEMES,
        default="monolithic",
        help="Coupling scheme of the mechanics (default: %(default)s).",
    )
    parser.add_argument(
        "--ep",
        dest="ep_mode",
        choices=EP_MODES,
        default=EP_MODES[0],
        help="EP model (default: %(default)s: Durrer's endocardial activation sequence "
        "stimulates the monodomain PDE once per beat, the anterior direction towards the "
        "pulmonary valve). synchronous: every point fires at t = 0. re+ and re-: "
        "reaction-eikonal, activated from the LV and RV endocardium at t = 0, with (re+) "
        "or without (re-) the monodomain PDE. The choice is physics.",
    )
    parser.add_argument(
        "--ep-refine",
        type=_at_least(0),
        default=EP_REFINE,
        help="How many times the unloaded mechanics mesh is refined into EP's (default: "
        "%(default)s; 0 runs EP on the mechanics mesh itself). The choice is physics.",
    )
    parser.add_argument(
        "--ep-backend",
        choices=EP_BACKENDS,
        default=EP_BACKENDS[0],
        help="The EP cell step: beat's compiled C (needs a C compiler) or the generated "
        "numpy (default: %(default)s). They agree to round-off, so a restart may change it.",
    )
    parser.add_argument(
        "--ep-threads",
        type=_at_least(1),
        default=1,
        help="OpenMP threads of the compiled cell step (default: %(default)s; more needs "
        "OpenMP). The result does not depend on it.",
    )
    parser.add_argument(
        "--dt-mech",
        type=float,
        default=DT_MECH,
        help="Mechanics time step in ms, a whole multiple of the EP step "
        f"({DT_EP} ms) (default: %(default)s).",
    )
    parser.add_argument(
        "--snapshot-every",
        type=float,
        default=None,
        help="Save per-point snapshots of the stretch, tension and stiffness every this "
        "many ms, to snapshots.npz (default: off).",
    )
    parser.add_argument(
        "--outdir",
        type=Path,
        default=HERE / "output",
        help="Output directory (default: %(default)s). It must hold no results of an "
        "earlier run, unless --overwrite or --restart is given.",
    )
    parser.add_argument(
        "--tref",
        type=float,
        default=TREF_SCALE,
        help="Scale of Land's Tref in the composed model's calibration, 120 kPa (default: "
        "%(default)s, physcardems' eLife scale, under which both ventricles eject).",
    )
    parser.add_argument(
        "--save-every",
        type=float,
        default=None,
        help="Save u, lmbda, tension_kPa and stiffness_kPa to results.h5 every this many "
        "ms, a whole multiple of --dt-mech (default: --dt-mech).",
    )
    parser.add_argument(
        "--save-every-ep",
        type=float,
        default=1.0,
        help=f"Save EP's v and cai to results.h5 every this many ms, a whole multiple of "
        f"the {DT_EP} ms EP step (default: %(default)s).",
    )
    parser.add_argument(
        "--checkpoint-every",
        type=float,
        default=50.0,
        help="Write a checkpoint (restart.h5, restart.json) every this many ms, a whole "
        "multiple of --dt-mech, and at the end of the run (default: %(default)s).",
    )
    flags = parser.add_mutually_exclusive_group()
    flags.add_argument(
        "--restart",
        action="store_true",
        help="Continue the run in the output directory from its checkpoint. Refused if "
        "the physics differ from the checkpoint's; --t-end and the output options may.",
    )
    flags.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace the results in the output directory. Only this example's own files "
        "are deleted.",
    )
    args = parser.parse_args(argv)
    if args.ep_backend == "numpy" and args.ep_threads > 1:
        parser.error("--ep-threads above 1 needs --ep-backend c")
    if args.save_every is None:
        args.save_every = args.dt_mech
    return args


# ---------------------------------------------------------------------------
# The model, as the run reads it
# ---------------------------------------------------------------------------


def _file(path: Path) -> dict[str, str]:
    """``path``'s file name and sha256. Raises ``FileNotFoundError`` if it is missing."""
    return {"name": path.name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def model_odefile() -> Path:
    """The ``.ode`` file the run reads: the composed ToR-ORd + Land zeta split, written
    into ``examples/odefiles/composed/``. Raises ``SystemExit`` with the reason if odezoo
    is missing or cannot fetch the models."""
    return composed_odefile("zeta")


def land_parameters(tref: float) -> dict[str, float]:
    """Land's calibration for ToR-ORd (:data:`odefiles.composed.LAND_CALIBRATION`) with
    ``Tref`` multiplied by ``tref`` (the ``--tref`` scale)."""
    return {**LAND_CALIBRATION, "Tref": tref * LAND_CALIBRATION["Tref"]}


def material_parameters() -> dict[str, dict[str, Any]]:
    """The mechanics' material as :func:`cardiac_model` gives it to pulse, as
    ``pulse.Variable``s: Holzapfel-Ogden's transversely isotropic parameters, the
    compressibility's ``kappa`` and the viscosity's ``eta``, all pulse's defaults."""
    return {
        "HolzapfelOgden": dict(pulse.HolzapfelOgden.transversely_isotropic_parameters()),
        "Compressible": {"kappa": pulse.Compressible().kappa},
        "Viscous": {"eta": pulse.viscoelasticity.Viscous().eta},
    }


def circuit_parameters(period_ms: float) -> dict[str, float]:
    """Regazzoni's parameters at one beat per ``period_ms``. The heart rate goes in
    before flattening: ``flat_ode_parameters`` derives ``RR`` and the chambers'
    activation offsets from it, which overriding the flat ``HR`` would not."""
    nested = base.remove_units(regazzoni2020.Regazzoni2020.default_parameters())
    flat = regazzoni2020.flat_ode_parameters(nested | {"HR": 1000.0 / period_ms})
    return {name: float(value) for name, value in flat.items()}


def model_settings() -> dict[str, Any]:
    """The model as the run reads it, as plain values: the cell model
    (:func:`odefiles.composed.cell_model_settings`), EP's time step, the beat's period,
    the geometry (the atlas shape, mesh size, base normal, fibres and units),
    EP (its ODE space and parameters, its mesh's recipe, the steady states, the
    conductivity calibration, the eikonal, the numerics, chi and C_m), the mechanics
    (spaces, quadrature degree, material in SI base units, boundary conditions and
    density), the circuit (its ``.ode`` file by name and sha256, the components
    dropped, its time scheme and parameters), and how the initial state is reached
    (the circuit's limit cycle, the prestress and the inflation).

    The material is read off pulse and the circuit's parameters off ``circulation``, so
    a change to either library's defaults changes these too. Raises
    ``FileNotFoundError`` if the circuit's ``.ode`` file is missing.
    """
    material = material_parameters()
    return {
        "cell_model": cell_model_settings("zeta"),
        "dt_ep": DT_EP,
        "period_ms": PERIOD,
        "geometry": {
            "atlas": {"mode": -1, "std": 0, "case": "ED", "clipped": True},
            "char_length_mm": CHAR_LENGTH,
            # Rotated so the base normal is this axis: the sliding base holds u_x.
            "base_normal": [1.0, 0.0, 0.0],
            # The atlas is in mm; the mesh is scaled to metres, as the chamber coupling
            # assumes.
            "mesh_unit": "m",
            "fibres": {
                "space": f"Quadrature_{QUAD_DEGREE}",
                "ldrb_angles": dict(LDRB_ANGLES),
            },
        },
        "ep": {
            "ode_element": ["P", 1],
            # ToR-ORd's own stimulus, with its period set to the beat. Only --ep synchronous
            # fires it: every other mode sets its amplitude to 0 (ep_parameter_values), and
            # durrer stimulates the PDE instead.
            "ode_parameters": {"i_Stim_Period": PERIOD},
            # The unloaded mechanics mesh refined --ep-refine times (ep_mesh.py), with LDRB
            # fibres of its own, one unit vector per cell (the mechanics' are LDRB on the
            # end-diastolic mesh, pulled back by the unloading), and ToR-ORd's layers
            # (beat.utils.expand_layer_biv's relative thicknesses) as each node's celltype.
            "mesh": {
                "refine_option": dolfinx.mesh.RefinementOption.parent_cell_and_facet.name,
                "fibres": {"space": "DG_0", "ldrb_angles": dict(LDRB_ANGLES)},
                "layers": {"endo_size": 0.3, "epi_size": 0.3},
            },
            # Each cell type's state at the end of this many beats of the unsplit composed
            # model at lambda = 1, from its initial states (cells.steady_states).
            "steady_state": {"beats": 200, "bcl_ms": PERIOD, "dt_ms": DT_EP},
            # Orthotropic conductivities scaled from Niederer's (the sheet normal's starting
            # from the sheets') until plane waves travel at Wang et al. (2021)'s velocities
            # along the fibres, the sheets and the sheet normal (67, 30 and 17 cm/s) within
            # rtol, on a slab whose mean edge length is the EP mesh's
            # (cells.calibration_slab_dx: its cubes are smaller than that edge, since their
            # diagonals lengthen the slab's mean edge), with the endocardial cell's steady
            # state and the run's dt
            # (cells.calibrate). Its chi and C_m are Niederer's 1400 /cm and beat's
            # 1 uF/cm^2, the chi and C_m below.
            "calibration": {
                "slab": "mean edge of the EP mesh",
                "targets_mm_per_ms": {"longitudinal": 0.67, "transverse": 0.3, "normal": 0.17},
                "start": "Niederer",
                "rtol": 0.02,
            },
            # Durrer's activation (--ep durrer): beat's EndocardialActivation, with its
            # defaults, stimulates the PDE once per beat. Its heart frame's anterior
            # direction points at the pulmonary valve's centroid (pv_point).
            "durrer": {
                "root_sites": {
                    name: dataclasses.asdict(site) for name, site in DURRER_ROOT_SITES.items()
                },
                "endocardial_cv_mm_per_ms": ENDOCARDIAL_CV,
                "max_height": ENDOCARDIAL_MAX_HEIGHT,
                "anterior_point": "centroid of PV_ED.stl",
                "stimulus": {
                    name: inspect.signature(EndocardialActivation.stimulus).parameters[name].default
                    for name in ("amplitude", "duration")
                },
            },
            # Reaction-eikonal EP (--ep re+, re-): the endocardium of both ventricles fires at
            # t = 0 (Petras et al. 2023), every beat. Conduction velocities along the fibre,
            # sheet and normal directions; CV_F is tuned so that total activation takes
            # about 80 ms.
            "eikonal": {
                "cv_m_per_s": {"fibre": CV_F, "sheet": 2 * CV_F / 3, "normal": CV_F / 3},
                "sources": list(CHAMBERS),
                "t0_ms": 0.0,
                "foot": dataclasses.asdict(ExponentialFoot()),
                "period_ms": PERIOD,
            },
            "cell_scheme": EP_SCHEME,
            "splitting": "strang",
            "conductivity": "pulled_back",
            "chi_per_mm": 140.0,
            "C_m_uF_per_mm2": 0.01,
        },
        "mechanics": {
            "quadrature_degree": QUAD_DEGREE,
            "u_space": "P_2",
            "material": {
                "units": "SI base units (Pa, Pa s)",
                **{
                    model: {name: float(value.to_base_units()) for name, value in values.items()}
                    for model, values in material.items()
                },
            },
            # Springs, then dampers, on these markers, in this order.
            "robin_Pa_per_m": {"EPI": 1.0e5, "BASE": 1.0e6},
            "robin_damping_Pa_s_per_m": {"EPI": 5.0e3, "BASE": 5.0e3},
            "dirichlet": {"BASE": "u_x = 0 (sliding in its plane)"},
            "rho_kg_per_m3": 1e3,
        },
        "circulation": {
            "ode": _file(Path(regazzoni2020.ODE_FILE)),
            "drop_components": ["timing", "LV", "RV"],
            "scheme": "backward_euler",
            "time_unit": "s",
            "parameters": circuit_parameters(PERIOD),
        },
        "initial_state": {
            "circuit_limit_cycle": {"beats": 10, "dt_s": 0.001},
            "prestress_ramp_steps": 20,
            # The steps of the volume-controlled inflation after the unloaded solve.
            "inflation_steps": 19,
            "unloading": dict(UNLOADING),
        },
    }


def settings(args: argparse.Namespace) -> dict[str, Any]:
    """What ``config.resolved.toml`` holds: every argument, ``odefile`` (the ``.ode``
    file's path, file name and sha256), and :func:`model_settings`.

    TOML has no null, so an argument that is ``None`` is not in the file. Raises
    ``FileNotFoundError`` if an ``.ode`` file does not exist.
    """
    arguments = {
        key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()
    }
    odefile = model_odefile()
    arguments["odefile"] = {"path": str(odefile), **_file(odefile)}
    return {**arguments, **model_settings()}


def physics(args: argparse.Namespace) -> dict[str, Any]:
    """What a restart must share with the checkpointed run: :func:`settings` without the
    run length and the output options (:data:`NOT_PHYSICS`), and without the ``.ode``
    file's path. Solver options are not in it, as in the CLIs.

    Raises ``FileNotFoundError`` if an ``.ode`` file does not exist.
    """
    result = settings(args)
    for key in NOT_PHYSICS:
        del result[key]
    del result["odefile"]["path"]
    return result


# ---------------------------------------------------------------------------
# Geometry
# ---------------------------------------------------------------------------


def generate_mesh(geodir: Path, comm: MPI.Intracomm, run_settings: Mapping[str, Any]) -> None:
    """The demo's mesh: the atlas mean shape at end diastole, clipped at the valve plane
    so the mesh has a single ``BASE``, with LDRB fibres on ``Quadrature_6``, saved as
    ``geodir/geometry.h5`` over the atlas mesh the generator writes there."""
    import ldrb  # type: ignore[import-untyped,import-not-found]

    geometry = run_settings["geometry"]
    atlas = geometry["atlas"]
    logger.info(f"Generating the UKB mesh in {geodir}")
    geo = cardiac_geometries.mesh.ukb(
        outdir=geodir,
        comm=comm,
        mode=atlas["mode"],
        std=atlas["std"],
        case=atlas["case"],
        char_length_max=geometry["char_length_mm"],
        char_length_min=geometry["char_length_mm"],
        clipped=atlas["clipped"],
    )
    geo = geo.rotate(target_normal=geometry["base_normal"], base_marker="BASE")
    system = ldrb.dolfinx_ldrb(
        mesh=geo.mesh,
        ffun=geo.ffun,
        markers=cardiac_geometries.mesh.transform_markers(geo.markers, clipped=atlas["clipped"]),
        **geometry["fibres"]["ldrb_angles"],
        fiber_space=geometry["fibres"]["space"],
    )
    cardiac_geometries.geometry.save_geometry(
        path=geodir / "geometry.h5",
        mesh=geo.mesh,
        ffun=geo.ffun,
        markers=geo.markers,
        info=geo.info,
        f0=system.f0,
        s0=system.s0,
        n0=system.n0,
        unit=geo.unit,
    )


def cached_mesh(geodir: Path) -> Path | None:
    """The mesh cache's geometry file: ``geometry.h5``, or the ``geometry.bp`` of a cache
    written before cardiac-geometriesx 0.24, or None."""
    return cardiac_geometries.geometry.find_geometry_file(geodir)


def base_normal(geometry: pulse.HeartGeometry) -> np.ndarray:
    """Area-averaged outward normal of ``BASE``, as a unit vector (the demo's check)."""
    comm = geometry.mesh.comm
    n = ufl.FacetNormal(geometry.mesh)
    ds = geometry.ds(geometry.markers["BASE"][0])
    vector = np.array(
        [
            comm.allreduce(dolfinx.fem.assemble_scalar(dolfinx.fem.form(n[i] * ds)), op=MPI.SUM)
            for i in range(3)
        ],
    )
    return vector / np.linalg.norm(vector)


def rotate_base_normal(
    geo: cardiac_geometries.geometry.Geometry,
    target: Sequence[float],
) -> cardiac_geometries.geometry.Geometry:
    """``geo`` rotated so its base normal is ``target``, with
    ``geo.info["rotation_matrix"]`` the whole rotation R from the atlas frame
    (``x_new = R x``).

    ``Geometry.rotate`` records its own rotation only, over the one a cached mesh was saved
    with. A cache written by a cardiac-geometriesx whose base normal has the other sign is
    turned again when it is read.
    """
    before = np.array(geo.info.get("rotation_matrix", np.eye(3)))
    geo = geo.rotate(target_normal=target, base_marker="BASE")
    geo.info["rotation_matrix"] = (np.array(geo.info["rotation_matrix"]) @ before).tolist()
    return geo


def chamber_markers(markers: Mapping[str, Any]) -> dict[str, Any]:
    """``markers`` with the endocardia named by :data:`CHAMBERS`, which ukb-atlas 2 calls
    ``LV_ENDO`` and ``RV_ENDO``."""
    names = {f"{chamber}_ENDO": chamber for chamber in CHAMBERS}
    return {names.get(name, name): marker for name, marker in markers.items()}


def load_geometry(geodir: Path, comm: MPI.Intracomm, run_settings: Mapping[str, Any]):
    """The cached mesh, rotated so the base normal is ``run_settings``' (x), in metres,
    with the mechanics' quadrature degree and the endocardia marked ``LV`` and ``RV``
    (:func:`chamber_markers`).

    Rotated after loading, as in the demo, as well as in :func:`generate_mesh`: the
    orientation is then a property of the mesh solved on, and the sliding-base condition
    constrains ``u_x`` only.

    Read from :func:`cached_mesh` (``FileNotFoundError`` without one). Raises ``ValueError``
    if its fibres are not on the run's fibre space: such a file is not the mesh
    :func:`generate_mesh` writes, but, for one, the atlas mesh with cardiac-geometriesx's own
    fibres that the generator writes as ``geometry.h5``, which an earlier version of this
    example left beside its own ``geometry.bp`` under cardiac-geometriesx 0.24.

    As in the demo, the base plane is then at x = 26.5 mm, not through the origin. That
    does not matter to pulse's cavity volume, which closes each endocardium with a flat
    lid over its opening (:data:`UNLOADING`), nor to the cavity load, its variation,
    which the sliding base keeps a pure pressure on the endocardium.
    """
    target = run_settings["geometry"]["base_normal"]
    path = cached_mesh(geodir)
    if path is None:
        raise FileNotFoundError(f"{geodir} holds no geometry.h5 or geometry.bp")
    geo = cardiac_geometries.geometry.Geometry.from_file(comm=comm, path=path)
    space = run_settings["geometry"]["fibres"]["space"]
    expected = cardiac_geometries.utils.space_from_string(space, geo.mesh, dim=3)
    if geo.f0 is None or not np.array_equal(
        cardiac_geometries.utils.element2array(basix_element(geo.f0.function_space)),
        cardiac_geometries.utils.element2array(basix_element(expected)),
    ):
        raise ValueError(
            f"{path} holds no fibres on {space}, so it is not the mesh generate_mesh writes: "
            f"delete {geodir} to generate it again",
        )
    geo = rotate_base_normal(geo, target)
    geo.markers = chamber_markers(geo.markers)
    geo.mesh.geometry.x[:] *= 1e-3  # mm -> m: the chamber coupling assumes metres
    geometry = pulse.HeartGeometry.from_cardiac_geometries(
        geo,
        metadata={"quadrature_degree": run_settings["mechanics"]["quadrature_degree"]},
    )
    up = base_normal(geometry)
    if abs(float(np.dot(up, target))) < 0.99:
        raise RuntimeError(
            f"the base normal is {up.round(3)}, not the {target} axis the sliding-base "
            "condition assumes -- the rotation did not take effect",
        )
    return geo, geometry


# ---------------------------------------------------------------------------
# Mechanics: the demo's material, compressibility and boundary conditions
# ---------------------------------------------------------------------------


def cardiac_model(f0, s0, active: pulse.active_model.ActiveModel) -> pulse.CardiacModel:
    """Holzapfel-Ogden (transversely isotropic), compressible, viscous, with
    :func:`material_parameters`.

    The viscous term does nothing without a strain rate, so the static prestressing
    and inflation are unaffected by it.
    """
    parameters = material_parameters()
    return pulse.CardiacModel(
        material=pulse.HolzapfelOgden(f0=f0, s0=s0, **parameters["HolzapfelOgden"]),
        active=active,
        compressibility=pulse.Compressible(**parameters["Compressible"]),
        viscoelasticity=pulse.viscoelasticity.Viscous(**parameters["Viscous"]),
    )


def robin_bcs(
    geometry: pulse.HeartGeometry,
    mechanics: Mapping[str, Any],
) -> tuple[pulse.RobinBC, ...]:
    """Springs on the epicardium and base, with the dynamic arm's damping on both, as
    ``mechanics`` (the run settings' ``"mechanics"``) gives them."""

    def spring(marker: str, value: float, damping: bool = False) -> pulse.RobinBC:
        return pulse.RobinBC(
            value=pulse.Variable(
                dolfinx.fem.Constant(geometry.mesh, dolfinx.default_scalar_type(value)),
                "Pa s/ m" if damping else "Pa / m",
            ),
            marker=geometry.markers[marker][0],
            damping=damping,
        )

    return (
        *(spring(marker, value) for marker, value in mechanics["robin_Pa_per_m"].items()),
        *(
            spring(marker, value, damping=True)
            for marker, value in mechanics["robin_damping_Pa_s_per_m"].items()
        ),
    )


def sliding_base(geometry: pulse.HeartGeometry) -> Callable:
    """Hold the base in its own plane (``u_x = 0``) but let it slide within it."""

    facet_tags = geometry.facet_tags
    assert facet_tags is not None  # the UKB mesh is always written with facet markers

    def dirichlet_bc(V: dolfinx.fem.FunctionSpace) -> list[dolfinx.fem.bcs.DirichletBC]:
        facets = facet_tags.find(geometry.markers["BASE"][0])
        dofs = dolfinx.fem.locate_dofs_topological(V.sub(0), 2, facets)
        return [dolfinx.fem.dirichletbc(0.0, dofs, V.sub(0))]

    return dirichlet_bc


# ---------------------------------------------------------------------------
# The operating point: circuit limit cycle, prestressing, inflation
# ---------------------------------------------------------------------------


def mesh_digest(mesh: dolfinx.mesh.Mesh) -> str:
    """The sha256 of the mesh's node coordinates in input order, to the nanometre (in
    metres), as :func:`load_geometry` gives them: rotated and scaled.

    The prestress is a vector field in the mesh's frame, so a mesh turned in another way
    (cardiac-geometriesx 0.25.0's ``rotate`` turned this one half a revolution about z) has
    the same volumes and settings but another prestress. ``mesh`` must be on one process
    (``ValueError`` otherwise)."""
    if mesh.comm.size > 1:
        raise ValueError("mesh_digest needs the whole mesh on one process")
    order = np.argsort(mesh.geometry.input_global_indices)
    nm = np.rint(mesh.geometry.x[order] * 1e9).astype(np.int64)
    return hashlib.sha256(nm.tobytes()).hexdigest()


def operating_point_fingerprint(
    EDV: Mapping[str, float],
    run_settings: Mapping[str, Any],
    mesh_sha256: str,
) -> str:
    """The fingerprint of what the cached operating point is computed from: the
    end-diastolic volumes (mL, to 12 significant digits), the mesh as solved on
    (``mesh_sha256``, :func:`mesh_digest`) and the settings the circuit's limit cycle, the
    prestress and the fibres it carries read (the period, the geometry, the mechanics, the
    circuit and the initial state, :data:`UNLOADING` among them).

    ``run_settings`` is :func:`settings`' or a ``config.resolved.toml`` read back, which
    give the same fingerprint.
    """
    inputs = {
        "EDV_mL": {c: float(f"{EDV[c] / mL:.12g}") for c in CHAMBERS},
        "mesh_sha256": mesh_sha256,
        **{
            key: run_settings[key]
            for key in ("period_ms", "geometry", "mechanics", "circulation", "initial_state")
        },
    }
    return hashlib.sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest()


def discard_stale_operating_point(cachedir: Path, fingerprint: str) -> bool:
    """Delete the cached operating point (``circ_state.json``, the circuit's standalone
    output and :data:`PRESTRESS_FILE`) unless :data:`OPERATING_POINT_FILE` records
    ``fingerprint``, so that :func:`circuit_operating_point` and :func:`prestress`
    compute it afresh. A cache without the record (written before it existed, or by a
    run stopped before writing it) is stale. Returns whether anything was deleted."""
    record = cachedir / OPERATING_POINT_FILE
    if record.is_file() and json.loads(record.read_text()).get("fingerprint") == fingerprint:
        return False
    stale = [
        path
        for path in (
            cachedir / name
            for name in (
                OPERATING_POINT_FILE,
                "circ_state.json",
                "regazzoni_standalone",
                PRESTRESS_FILE,
            )
        )
        if path.exists()
    ]
    for path in stale:
        if path.is_dir():
            shutil.rmtree(path)
        else:
            path.unlink()
    if stale:
        logger.info(
            f"The cached operating point in {cachedir} was computed from other inputs; "
            "computing it again",
        )
    return bool(stale)


def write_operating_point(cachedir: Path, fingerprint: str) -> None:
    """Record ``fingerprint`` as what the cached operating point was computed from,
    atomically, once both parts of it are written."""
    record = cachedir / OPERATING_POINT_FILE
    tmp = record.with_name(f".{record.name}.{os.getpid()}.tmp")
    try:
        tmp.write_text(json.dumps({"fingerprint": fingerprint}, indent=4) + "\n")
        os.replace(tmp, record)
    finally:
        tmp.unlink(missing_ok=True)


def check_operating_point(cachedir: Path, fingerprint: str) -> None:
    """Refuse a cached operating point other than the run's: ``FileNotFoundError`` if
    :data:`OPERATING_POINT_FILE` is missing, ``ValueError`` if it records another
    fingerprint. ``post.py`` reads the cache and never recomputes it."""
    record = cachedir / OPERATING_POINT_FILE
    if not record.is_file():
        raise FileNotFoundError(
            f"{record} is missing: the cached operating point is not known to be the run's. "
            "Run main.py, which computes it.",
        )
    if json.loads(record.read_text()).get("fingerprint") != fingerprint:
        raise ValueError(
            f"The operating point cached in {cachedir} was computed from other inputs than "
            "this run's (another pulse, mesh or setting): it is not the run's unloaded "
            "reference.",
        )


def circuit_operating_point(
    EDV: dict[str, float],
    cachedir: Path,
    comm: MPI.Intracomm,
    run_settings: Mapping[str, Any],
) -> tuple[dict[str, float], dict[str, float]]:
    """The circuit alone, from the mesh's end-diastolic volumes, run to a limit cycle.

    Returns its state (circuit units) and its end-diastolic pressures (kPa).
    """
    state_file = cachedir / "circ_state.json"
    if comm.rank == 0 and not state_file.exists():
        logger.info("Running the circuit alone to a limit cycle...")
        limit_cycle = run_settings["initial_state"]["circuit_limit_cycle"]
        standalone = regazzoni2020.Regazzoni2020(
            parameters={"HR": 1000.0 / run_settings["period_ms"]},
            add_units=False,
            outdir=cachedir / "regazzoni_standalone",
        )
        history = standalone.solve(
            num_beats=limit_cycle["beats"],
            initial_state={f"V_{c}": EDV[c] / mL for c in CHAMBERS},
            dt=limit_cycle["dt_s"],
        )
        state = dict(zip(standalone.state_names(), map(float, standalone.state)))
        cache = {"state": state} | {f"p_{c}_ED": float(history[f"p_{c}"][-1]) for c in CHAMBERS}
        state_file.write_text(json.dumps(cache, indent=4))
    comm.barrier()
    cached = json.loads(state_file.read_text())
    p_ED = {c: mmHg_to_kPa(cached[f"p_{c}_ED"]) for c in CHAMBERS}
    return {k: float(v) for k, v in cached["state"].items()}, p_ED


def cavity_volume_forms(
    geometry: pulse.HeartGeometry,
    u: dolfinx.fem.Function,
) -> dict[str, dolfinx.fem.Form]:
    """Each cavity's volume ``V(u)``, compiled, as pulse measures the cavity it couples:
    closed by a flat lid over its opening (:data:`UNLOADING`), which needs the marker.
    Without it pulse measures from the origin, which the base plane misses by 26.5 mm."""
    return {
        c: dolfinx.fem.form(
            geometry.volume_form(u=u, marker=c) * geometry.ds(geometry.markers[c][0]),
        )
        for c in CHAMBERS
    }


def _vector_space(mesh: dolfinx.mesh.Mesh, u_space: str) -> dolfinx.fem.FunctionSpace:
    """pulse's displacement space ``u_space`` (e.g. ``"P_2"``) on ``mesh``."""
    family, degree = u_space.split("_")
    return dolfinx.fem.functionspace(mesh, (family, int(degree), (mesh.geometry.dim,)))


def read_prestress(
    mesh: dolfinx.mesh.Mesh,
    cachedir: Path,
    run_settings: Mapping[str, Any],
) -> dolfinx.fem.Function:
    """The cached displacement from the unloaded to the loaded (as meshed)
    configuration, on the mechanics' displacement space.

    Raises ``FileNotFoundError`` if it is not cached.
    """
    fname = cachedir / PRESTRESS_FILE
    if not fname.exists():
        raise FileNotFoundError(f"No prestress in the cache: {fname} does not exist")
    u_pre = dolfinx.fem.Function(_vector_space(mesh, run_settings["mechanics"]["u_space"]))
    io4dolfinx.read_function(fname, u_pre, time=0.0, name="u_pre", backend=IO_BACKEND)
    u_pre.x.scatter_forward()
    return u_pre


def prestress(
    geometry: pulse.HeartGeometry,
    geo,
    p_ED: dict[str, float],
    cachedir: Path,
    comm: MPI.Intracomm,
    run_settings: Mapping[str, Any],
) -> dolfinx.fem.Function:
    """The displacement from the unloaded to the loaded (as meshed) configuration,
    computed and cached if it is not cached yet."""
    fname = cachedir / PRESTRESS_FILE
    mechanics = run_settings["mechanics"]
    if not fname.exists():
        logger.info("Prestressing to recover the unloaded reference configuration...")
        traction = {
            c: pulse.Variable(dolfinx.fem.Constant(geometry.mesh, 0.0), "kPa") for c in CHAMBERS
        }
        problem = pulse.unloading.PrestressProblem(
            geometry=geometry,
            model=cardiac_model(geo.f0, geo.s0, pulse.active_model.Passive()),
            bcs=pulse.BoundaryConditions(
                robin=robin_bcs(geometry, mechanics),
                dirichlet=(sliding_base(geometry),),
                neumann=tuple(
                    pulse.NeumannBC(traction=traction[c], marker=geometry.markers[c][0])
                    for c in CHAMBERS
                ),
            ),
            parameters={
                "u_space": mechanics["u_space"],
                "mesh_unit": run_settings["geometry"]["mesh_unit"],
            },
            targets=[
                pulse.unloading.TargetPressure(traction=traction[c], target=p_ED[c], name=c)
                for c in CHAMBERS
            ],
            ramp_steps=run_settings["initial_state"]["prestress_ramp_steps"],
        )
        u_pre = problem.unload()
        io4dolfinx.write_function_on_input_mesh(
            fname,
            u_pre,
            time=0.0,
            name="u_pre",
            backend=IO_BACKEND,
        )
    comm.barrier()
    return read_prestress(geometry.mesh, cachedir, run_settings)


def inflate(
    geometry: pulse.HeartGeometry,
    f0,
    s0,
    unloaded: dict[str, float],
    EDV: dict[str, float],
    run_settings: Mapping[str, Any],
) -> pulse.StaticProblem:
    """Volume-controlled inflation, passive, from the unloaded volumes to ``EDV``."""
    mechanics = run_settings["mechanics"]
    volume = {
        c: dolfinx.fem.Constant(geometry.mesh, dolfinx.default_scalar_type(unloaded[c]))
        for c in CHAMBERS
    }
    inflation = pulse.StaticProblem(
        model=cardiac_model(f0, s0, pulse.active_model.Passive()),
        geometry=geometry,
        bcs=pulse.BoundaryConditions(
            robin=robin_bcs(geometry, mechanics),
            dirichlet=(sliding_base(geometry),),
        ),
        cavities=[pulse.problem.Cavity(marker=c, volume=volume[c]) for c in CHAMBERS],
        parameters={
            "mesh_unit": run_settings["geometry"]["mesh_unit"],
            "u_space": mechanics["u_space"],
        },
    )
    inflation.solve()
    steps = run_settings["initial_state"]["inflation_steps"]
    for fraction in np.linspace(0.0, 1.0, steps + 1)[1:]:
        for c in CHAMBERS:
            volume[c].value = unloaded[c] + fraction * (EDV[c] - unloaded[c])
        if not inflation.solve():
            raise RuntimeError(f"inflation failed at {fraction:.2f} of the way to end diastole")
    return inflation


@dataclasses.dataclass(frozen=True)
class OperatingPoint:
    """What :func:`prepare_caches` computes and the run starts from: the mesh's
    end-diastolic volumes (m^3), the circuit's state (circuit units) and its
    end-diastolic pressures (kPa)."""

    EDV: dict[str, float]
    circ_state: dict[str, float]
    p_ED: dict[str, float]


def prepare_caches(cachedir: Path, levels: int, run_settings: Mapping[str, Any]) -> OperatingPoint:
    """Build, on this process alone, whatever the run reads back from the cache and is not
    there yet: the mesh, the circuit's operating point, the prestress and the EP mesh
    refined ``levels`` times.

    Everything here is on ``COMM_SELF``, so the caches and the fingerprint they are kept
    by do not depend on the number of processes. Under MPI, call it through
    :func:`simcardemsx.utils.on_rank0`; every rank then reads its part of each cache.
    """
    comm = MPI.COMM_SELF
    cachedir.mkdir(parents=True, exist_ok=True)
    if cached_mesh(GEODIR) is None:
        generate_mesh(GEODIR, comm, run_settings)
    geo, geometry = load_geometry(GEODIR, comm, run_settings)
    EDV = {c: geometry.volume(c) for c in CHAMBERS}
    fingerprint = operating_point_fingerprint(EDV, run_settings, mesh_digest(geometry.mesh))
    discard_stale_operating_point(cachedir, fingerprint)
    circ_state, p_ED = circuit_operating_point(EDV, cachedir, comm, run_settings)
    u_pre = prestress(geometry, geo, p_ED, cachedir, comm, run_settings)
    write_operating_point(cachedir, fingerprint)
    if not (ep_mesh_folder(levels) / ep_mesh.METADATA_FILE).exists():
        # Refined after the unloading, so the EP mesh is nested in the mechanics mesh.
        geometry.deform(u_pre)
        load_ep_mesh(geometry, levels, comm, run_settings)
    return OperatingPoint(EDV=EDV, circ_state=circ_state, p_ED=p_ED)


# ---------------------------------------------------------------------------
# EP
# ---------------------------------------------------------------------------


def ep_mesh_folder(levels: int) -> Path:
    """The cache of the EP mesh refined ``levels`` times, with its calibration."""
    return GEODIR / f"ep_r{levels}"


def compiled_ep_missing(backend: str, threads: int) -> str | None:
    """None if the run can have the cell step it asks for, else why not: the compiled
    step (``backend`` ``"c"``) needs a C compiler, and more than one of ``threads`` needs
    OpenMP. Each reason names the option that does without."""
    if backend != "c":
        return None
    import beat.c_backend

    cc = beat.c_backend.default_compiler()
    try:
        beat.c_backend.compiler_version(cc)
    except RuntimeError as e:
        return f"The compiled EP cell step needs a C compiler: {e} Or pass --ep-backend numpy."
    if threads > 1 and not beat.c_backend.openmp_available(cc):
        return (
            f"--ep-threads {threads} needs OpenMP, which the C compiler {cc!r} cannot build; "
            "pass --ep-threads 1."
        )
    return None


def ep_refusal(args: argparse.Namespace, recipe: Mapping[str, Any]) -> str | None:
    """None if the run can have the EP it asks for, else why not: an EP mesh that is not
    cached needs ldrb to build it (:func:`ep_mesh.ldrb_missing`), a cached one must have
    been built with ``recipe``'s LDRB angles and layer sizes (the run settings'
    ``["ep"]["mesh"]``, :func:`ep_mesh.recipe_mismatch`), and the cell step needs what
    :func:`compiled_ep_missing` checks."""
    folder = ep_mesh_folder(args.ep_refine)
    metadata_file = folder / ep_mesh.METADATA_FILE
    if not metadata_file.exists():
        reason = ep_mesh.ldrb_missing()
        if reason is not None:
            return (
                f"The EP mesh refined {args.ep_refine} times is not cached in "
                f"{folder}, and building it needs ldrb: {reason}"
            )
    else:
        differences = ep_mesh.recipe_mismatch(
            json.loads(metadata_file.read_text())["metadata"],
            ldrb_angles=recipe["fibres"]["ldrb_angles"],
            layer_sizes=(recipe["layers"]["endo_size"], recipe["layers"]["epi_size"]),
        )
        if differences:
            return (
                f"The EP mesh cached in {folder} was built with another recipe: "
                f"{'; '.join(differences)}. Delete {folder} to rebuild it"
            )
    return compiled_ep_missing(args.ep_backend, args.ep_threads)


def ep_step(args: argparse.Namespace, odefile: Path, generated_dir: Path, ep_module) -> Callable:
    """The EP cell step, as ``fun`` for ``beat.odesolver.DolfinODESolver``: beat's compiled
    C for ``--ep-backend c``, cached in ``generated_dir`` beside the modules, with
    ``--ep-threads`` OpenMP threads, or the numpy module's own for ``numpy``."""
    if args.ep_backend == "c":
        return compile_ep_scheme(odefile, generated_dir, ep_module, threads=args.ep_threads)
    return getattr(ep_module, EP_SCHEME)


def load_ep_mesh(
    geometry: pulse.HeartGeometry,
    levels: int,
    comm: MPI.Intracomm,
    run_settings: Mapping[str, Any],
) -> ep_mesh.EPMesh:
    """The EP mesh: ``geometry``'s mesh, which must be the unloaded one, refined ``levels``
    times with ``run_settings``' fibres and layers. It is built into
    :func:`ep_mesh_folder` if it is not cached there, and read back from the cache either
    way, so every run and ``post.py`` see one numbering. The cell tag is ``Wall``
    everywhere. The build is serial: under MPI :func:`prepare_caches` has built it, on
    ``COMM_SELF``, before any rank reads it (``ValueError`` if it has not).

    A cache of another recipe, one not nested in ``geometry``'s mesh (the mesh or the
    prestress changed after it was built) or one without its ``ep_mesh.h5`` ends the run
    with ``SystemExit`` naming the folder to delete (:func:`ep_mesh.read_ep_mesh`).
    """
    folder = ep_mesh_folder(levels)
    recipe = run_settings["ep"]["mesh"]
    layer_sizes = (recipe["layers"]["endo_size"], recipe["layers"]["epi_size"])
    if not (folder / ep_mesh.METADATA_FILE).exists():
        if comm.size > 1:
            raise ValueError(f"{folder} holds no EP mesh, and it is built on one process only")
        start = time.perf_counter()
        logger.info(f"Building the EP mesh, refined {levels} times, into {folder}...")
        mesh = geometry.mesh
        tdim = mesh.topology.dim
        all_cells = np.arange(mesh.topology.index_map(tdim).size_local, dtype=np.int32)
        wall = dolfinx.mesh.meshtags(
            mesh,
            tdim,
            all_cells,
            np.full(all_cells.size, geometry.markers["Wall"][0], dtype=np.int32),
        )
        assert geometry.facet_tags is not None  # the geometry is built with its facet tags
        ep_mesh.build_ep_mesh(
            folder,
            mesh,
            geometry.facet_tags,
            wall,
            geometry.markers,
            levels=levels,
            ldrb_angles=recipe["fibres"]["ldrb_angles"],
            layer_sizes=layer_sizes,
        )
        logger.info(f"Built the EP mesh in {time.perf_counter() - start:.1f} s")
    comm.barrier()
    try:
        return ep_mesh.read_ep_mesh(
            folder,
            comm,
            levels=levels,
            ldrb_angles=recipe["fibres"]["ldrb_angles"],
            layer_sizes=layer_sizes,
            parent=geometry.mesh,
        )
    except (FileNotFoundError, ValueError) as error:
        raise SystemExit(str(error)) from error


def ep_parameter_values(
    land: Mapping[str, float],
    run_settings: Mapping[str, Any],
    ep_mode: str,
) -> dict[str, float]:
    """The EP half's parameters the run sets, beside each node's ``celltype``: ``land``,
    Land's calibration as the EP half declares it (``place(...)["ep"]``), ToR-ORd's
    stimulus period set to the beat, and, in every mode but ``synchronous``, which fires
    it, the stimulus amplitude 0 (``durrer`` stimulates the PDE instead)."""
    values = {**land, **run_settings["ep"]["ode_parameters"]}
    if ep_mode != "synchronous":
        values["i_Stim_Amplitude"] = 0.0
    return values


def node_columns(by_celltype: Mapping[int, np.ndarray], celltype: np.ndarray) -> np.ndarray:
    """One column per node, its cell type's: ``(n, len(celltype))``, column ``j`` being
    ``by_celltype[celltype[j]]``, as DolfinODESolver's states and parameters take them.

    Raises ``KeyError`` naming a cell type ``by_celltype`` lacks.
    """
    types = np.rint(celltype).astype(int)
    unknown = sorted(set(np.unique(types).tolist()) - set(by_celltype))
    if unknown:
        raise KeyError(f"No values for the cell types {unknown}")
    first = next(iter(by_celltype.values()))
    out = np.empty((len(first), types.size))
    for t, values in by_celltype.items():
        out[:, types == t] = np.asarray(values, dtype=float)[:, None]
    return out


def check_mechanics_at_rest(
    steady: Mapping[int, np.ndarray],
    full_model,
    mechanics,
    atol: float = 1e-8,
) -> None:
    """Raise ``ValueError`` if the mechanics half's states in any cell type's steady state
    (of ``full_model``, by name) differ from the half's defaults by more than ``atol``:
    ``GeneratedActivation`` starts from the defaults, and EP from the steady states."""
    defaults = np.asarray(mechanics.init_state_values(), dtype=float)
    names = {celltype: name for name, celltype in cells.CELLTYPES.items()}
    for celltype, states in steady.items():
        values = cells.states_by_name(states, full_model, mechanics)
        for name, i in mechanics.state.items():
            if abs(values[i] - defaults[i]) > atol:
                raise ValueError(
                    f"The {names.get(celltype, celltype)} cell's steady state has the "
                    f"mechanics state {name} = {values[i]:.3g}, not its default "
                    f"{defaults[i]:.3g}, from which the activation backend starts",
                )


def make_ep_solver(
    ep_module,
    ep: ep_mesh.EPMesh,
    conductivities: Mapping[str, float],
    run_settings: Mapping[str, Any],
    ep_mode: str,
    *,
    fun: Callable,
    states: np.ndarray,
    parameters: np.ndarray,
    t_a: dolfinx.fem.Function | None = None,
    activation=None,
    starts_ms: Sequence[float] = (),
) -> tuple[beat.SplittingSolver, PulledBackConductivity | None]:
    """beat's monodomain splitting solver on the EP mesh (in metres), with P1 on it as its
    ODE space and ``fun`` (:func:`ep_step`) as its cell step, and its conductivity.

    The PDE is built with the conductivity pulled back by the mechanics' displacement
    (:class:`~simcardemsx.conductivity.PulledBackConductivity`), which the controller
    updates; ``re-`` has no PDE, so its conductivity is ``None``.

    ``states`` and ``parameters`` have one column per P1 dof (:func:`node_columns` of the
    cell types ``ep.celltype``), and so do the missing variables: the transfer plan writes
    ``lmbda`` and the backend's outputs back into these arrays in place, and they differ
    between points. ``conductivities`` are the calibration's (``g_il``, ``g_it``,
    ``g_el``, ``g_et`` and, for an orthotropic tensor, ``g_in``, ``g_en`` in S/m and
    ``chi`` in 1/m, SI base units), along ``ep.f0``, ``ep.s0`` and ``ep.n0``. The
    mass matrix is beat's consistent one, as the calibration measured under.

    ``activation`` (a ``beat.activation_sequence.EndocardialActivation``) adds its
    stimulus from each of ``starts_ms`` to the PDE; without it the PDE has no stimulus,
    and ToR-ORd's own fires (``synchronous``) or the foot current does.

    ``ep_mode`` ``re+`` and ``re-`` wrap the ODE solver in
    :class:`beat.reaction_eikonal.FootCurrentODESolver` on the activation times ``t_a``
    (from :func:`eikonal_activation`), which re-fires every ``PERIOD``; ``re+`` keeps the
    monodomain PDE and ``re-`` drops it.
    """
    ep_settings = run_settings["ep"]
    mesh = ep.mesh
    mesh_unit = run_settings["geometry"]["mesh_unit"]
    ureg = beat.units.ureg
    chi: pint.registry.Quantity = ep_settings["chi_per_mm"] * ureg("mm**-1")
    C_m: pint.registry.Quantity = ep_settings["C_m_uF_per_mm2"] * ureg("uF/mm**2")
    M = beat.conductivities.define_conductivity_tensor(
        f0=ep.f0,
        s0=ep.s0,
        n0=ep.n0,
        **{
            name: ureg.Quantity(value, "1/m" if name == "chi" else "S/m")
            for name, value in conductivities.items()
        },
    )
    conductivity = PulledBackConductivity(mesh, M) if ep_mode != "re-" else None
    time_ms = dolfinx.fem.Constant(mesh, dolfinx.default_scalar_type(0.0))
    I_s = (
        None
        if activation is None
        else [
            activation.stimulus(time_ms, run_settings["dt_ep"], start=start, chi=chi)
            for start in starts_ms
        ]
    )
    pde = beat.MonodomainModel(
        time=time_ms,
        mesh=mesh,
        M=conductivity.M if conductivity is not None else M,
        I_s=I_s,
        C_m=C_m.to(f"uF/{mesh_unit}**2").magnitude,
        dx=ufl.dx(domain=mesh),
    )
    v_ode = dolfinx.fem.Function(
        dolfinx.fem.functionspace(mesh, tuple(ep_settings["ode_element"])),
    )
    num_points = v_ode.x.array.size
    for name, array, rows in (
        ("states", states, len(ep_module.state)),
        ("parameters", parameters, len(ep_module.parameter)),
    ):
        if np.shape(array) != (rows, num_points):
            raise ValueError(f"{name} has shape {np.shape(array)}, not {(rows, num_points)}")
    missing = getattr(ep_module, "missing", {})
    ode = beat.odesolver.DolfinODESolver(
        v_ode=v_ode,
        v_pde=pde.state,
        fun=fun,
        init_states=states,
        parameters=np.ascontiguousarray(parameters, dtype=float),
        num_states=states.shape[0],
        v_index=ep_module.state_index("v"),
        missing_variables=np.zeros((len(missing), num_points)) if missing else None,
        num_missing_variables=len(missing),
    )
    if ep_mode in ("synchronous", "durrer"):
        solver = beat.SplittingSolver(pde=pde, ode=ode, splitting=ep_settings["splitting"])
        return solver, conductivity
    if t_a is None:
        raise ValueError(f"--ep {ep_mode} needs the activation times t_a")
    foot_ode = FootCurrentODESolver(
        ode,
        t_a,
        foot=ExponentialFoot(**ep_settings["eikonal"]["foot"]),
        period=ep_settings["eikonal"]["period_ms"],
    )
    solver = beat.SplittingSolver(
        pde=pde if ep_mode == "re+" else None,
        ode=foot_ode,
        splitting=ep_settings["splitting"],
    )
    return solver, conductivity


def pv_point(geodir: Path, rotation: np.ndarray) -> np.ndarray:
    """The pulmonary valve's centroid in the run's frame (metres): the area-weighted
    centroid of the triangles of ``geodir / "PV_ED.stl"`` (ASCII, atlas frame, mm), mapped
    by ``rotation``, the ``info["rotation_matrix"]`` of :func:`load_geometry`'s geometry
    (``x_new = R x``, about the origin), and scaled by 1e-3. The valve is on the anterior side
    of beat's heart frame, whose sign the BiV's own markers cannot give (they have no
    ``PV``).

    Raises ``FileNotFoundError`` if the file is missing, and ``ValueError`` if it holds no
    ASCII triangles (a binary STL, say).
    """
    path = geodir / "PV_ED.stl"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} is missing: the pulmonary valve's surface comes with the mesh cache, "
            f"so delete {geodir} and run main.py to generate it again",
        )
    try:
        text = path.read_text()
    except UnicodeDecodeError:
        text = ""  # a binary STL
    vertices = []
    for line in text.splitlines():
        parts = line.split()
        if parts and parts[0] == "vertex":
            vertices.append([float(c) for c in parts[1:4]])
    if not vertices or len(vertices) % 3:
        raise ValueError(f"{path} holds no ASCII triangles (is it a binary STL?)")
    triangles = np.array(vertices).reshape(-1, 3, 3)
    area = 0.5 * np.linalg.norm(
        np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]),
        axis=1,
    )
    centroid = area @ triangles.mean(axis=1) / area.sum()
    return rotation @ centroid * 1e-3


def durrer_starts(t_end_ms: float, period_ms: float) -> list[float]:
    """When the Durrer stimulus fires: every ``k * period_ms`` below ``t_end_ms``, one per
    beat started."""
    count = int(np.ceil(t_end_ms / period_ms - 1e-9))
    return [k * period_ms for k in range(max(count, 1))]


def durrer_activation(ep: ep_mesh.EPMesh, anterior_point: np.ndarray) -> EndocardialActivation:
    """beat's :class:`~beat.activation_sequence.EndocardialActivation` on the EP mesh
    (metres): Durrer's root sites on the LV and RV endocardium, beat's defaults for the
    wave's speed and height, and the heart frame's anterior direction towards
    ``anterior_point`` (:func:`pv_point`)."""
    markers = ep.markers
    return EndocardialActivation(
        ep.mesh,
        ep.facet_tags,
        lv=markers["LV"][0],
        rv=markers["RV"][0],
        epi=markers["EPI"][0],
        base=markers["BASE"][0],
        anterior_point=anterior_point,
        conduction_velocity=beat.units.ureg.Quantity(ENDOCARDIAL_CV, "mm/ms"),
        max_height=ENDOCARDIAL_MAX_HEIGHT,
        mesh_unit="m",
    )


def eikonal_activation(ep: ep_mesh.EPMesh, run_settings: Mapping[str, Any]) -> dolfinx.fem.Function:
    """Activation times (ms) of an eikonal solve from the whole LV and RV endocardium at
    ``t0_ms``, on the EP mesh (in metres), along its own fibres, sheets and normals (DG0,
    unit, which beat's eikonal reads at cell midpoints). The velocities are the settings'
    ``cv_m_per_s``."""
    eikonal = run_settings["ep"]["eikonal"]
    cvs = eikonal["cv_m_per_s"]
    return solve_eikonal(
        ep.mesh,
        tuple(beat.units.ureg.Quantity(cvs[k], "m/s") for k in ("fibre", "sheet", "normal")),
        (ep.f0, ep.s0, ep.n0),
        [
            Source((ep.facet_tags, ep.markers[name][0]), eikonal["t0_ms"])
            for name in eikonal["sources"]
        ],
        mesh_unit=run_settings["geometry"]["mesh_unit"],
    )


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------


def transfer_names(crossings: Any) -> tuple[str, ...]:
    """What crosses between EP and the backend, from the controller's resolved crossings:
    the forward names, the backward names, and ``lmbda`` if it goes back to EP."""
    return (
        *crossings.forward,
        *crossings.backward,
        *(("lmbda",) if crossings.stretch_to_ep else ()),
    )


def log_fields(circuit_states: Sequence[str], transfer: Sequence[str] = ()) -> tuple[str, ...]:
    """``log.csv``'s columns, with a ``circuit_<name>`` column per circuit state, in the
    circuit's order, and ``<name>_mean_ep``/``<name>_mean_mech`` per crossing in
    ``transfer`` (:class:`TransferMeans`)."""
    return (
        "t_ms",
        *(f"V_{c}_mL" for c in CHAMBERS),
        *(f"p_{c}_mmHg" for c in CHAMBERS),
        *(f"circuit_{name}" for name in circuit_states),
        "total_volume_mL",
        "conservation_drift",
        "Ta_mean_kPa",
        *(f"{name}_mean_{side}" for name in transfer for side in ("ep", "mech")),
        "newton_iterations",
    )


class TransferMeans:
    """The volume mean of each crossing on both meshes, as ``<name>_mean_ep`` and
    ``<name>_mean_mech``: the evidence that the transfer between the fine EP mesh and the
    coarse mechanics mesh keeps what crosses.

    EP's side is the mean over the EP mesh of what EP holds: the forward names as
    ``missing_values()`` hands them over, the backward names in ``ode.missing_variables``
    and ``lmbda`` in ``ode.parameters``. The mechanics' side is the mean of
    ``backend.inputs`` or ``backend.outputs`` over the mechanics mesh, at ``mech_dx``.
    The names are the controller's resolved crossings'.
    """

    def __init__(
        self,
        controller: SimulationController,
        ep_module: Any,
        ep: ep_mesh.EPMesh,
        backend: Any,
        mech_dx: Any,
    ):
        self.controller = controller
        plan = controller.plan
        self.plan = plan
        self.ep_module = ep_module
        self.names = transfer_names(plan.crossings)
        V = plan.ode.v_ode.function_space
        self.field = dolfinx.fem.Function(V)
        comm = ep.mesh.comm
        self.comm = comm
        self.ep_form = dolfinx.fem.form(self.field * ufl.dx(domain=ep.mesh))
        self.ep_volume = comm.allreduce(
            dolfinx.fem.assemble_scalar(dolfinx.fem.form(ufl.as_ufl(1.0) * ufl.dx(domain=ep.mesh))),
            op=MPI.SUM,
        )
        mech_mesh = backend.space.mesh
        self.mech_forms = {}
        for name in self.names:
            source = (
                backend.inputs[name] if name in plan.crossings.forward else backend.outputs[name]
            )
            self.mech_forms[name] = dolfinx.fem.form(source * mech_dx)
        self.mech_volume = mech_mesh.comm.allreduce(
            dolfinx.fem.assemble_scalar(dolfinx.fem.form(ufl.as_ufl(1.0) * mech_dx)),
            op=MPI.SUM,
        )

    def ep_values(self, name: str) -> np.ndarray:
        """The EP side's row for ``name``, one value per point of the EP ODE space."""
        plan, ode, module = self.plan, self.plan.ode, self.ep_module
        if name in plan.crossings.forward:
            args = [self.controller.t, ode.values, ode.parameters]
            if plan.crossings.backward:
                args.append(ode.missing_variables)
            return module.missing_values(*args)[module.provides[name]]
        if name == "lmbda":
            assert ode.parameters is not None
            return ode.parameters[module.parameter["lmbda"]]
        assert ode.missing_variables is not None
        return ode.missing_variables[module.missing[name]]

    def __call__(self) -> dict[str, float]:
        row: dict[str, float] = {}
        for name in self.names:
            self.field.x.array[:] = self.ep_values(name)
            row[f"{name}_mean_ep"] = (
                self.comm.allreduce(dolfinx.fem.assemble_scalar(self.ep_form), op=MPI.SUM)
                / self.ep_volume
            )
            row[f"{name}_mean_mech"] = (
                self.comm.allreduce(dolfinx.fem.assemble_scalar(self.mech_forms[name]), op=MPI.SUM)
                / self.mech_volume
            )
        return row


# ---------------------------------------------------------------------------
# The run
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None):
    start_total = time.perf_counter()
    args = parse_args(argv)

    comm = MPI.COMM_WORLD
    logging.basicConfig(level=logging.INFO if comm.rank == 0 else logging.WARNING)
    for lib in ("numba", "matplotlib", "scifem"):
        logging.getLogger(lib).setLevel(logging.WARNING)

    outdir: Path = args.outdir
    dt_mech = args.dt_mech

    def physics_or_refusal() -> dict[str, Any]:
        result = physics(args)
        refusal = ep_refusal(args, result["ep"]["mesh"])
        if refusal is not None:
            raise SystemExit(refusal)
        return result

    # Everything that can refuse the run does so here: before any file is touched, and
    # before anything expensive is generated, built or compiled.
    strides, run_physics = demo_io.prepare_run(
        outdir,
        restart=args.restart,
        overwrite=args.overwrite,
        strides={
            "--dt-mech": (dt_mech, DT_EP),
            "--save-every-ep": (args.save_every_ep, DT_EP),
            "--save-every": (args.save_every, dt_mech),
            "--checkpoint-every": (args.checkpoint_every, dt_mech),
        },
        physics=physics_or_refusal,
        artifacts=OUTPUT_ARTIFACTS,
    )
    save_ep_every = strides["--save-every-ep"]
    save_every = strides["--save-every"]
    checkpoint_every = strides["--checkpoint-every"]

    run_settings = settings(args)
    # Every run's, a restart's too: the latest run's settings win, as in the CLIs.
    if comm.rank == 0:
        write_resolved_settings(outdir / "config.resolved.toml", run_settings)
    mechanics_settings = run_settings["mechanics"]
    circulation_settings = run_settings["circulation"]
    ep_settings = run_settings["ep"]
    period = run_settings["period_ms"]

    cachedir = GEODIR / "cache"

    # ---------------------------------------------------------
    # 1. Generated ODE code
    # ---------------------------------------------------------
    odefile = model_odefile()
    generated_dir = HERE / "generated_odes" / odefile.stem
    modules = load_ode_modules(odefile, generated_dir)
    land = place(land_parameters(args.tref), modules)

    # ---------------------------------------------------------
    # 2. Geometry and the operating point
    # ---------------------------------------------------------
    operating_point = on_rank0(
        comm,
        lambda: prepare_caches(cachedir, args.ep_refine, run_settings),
    )
    EDV, circ_state = operating_point.EDV, operating_point.circ_state
    p_ED = operating_point.p_ED
    geo, geometry = load_geometry(GEODIR, comm, run_settings)
    logger.info(
        f"Mesh end-diastolic volumes: LV {EDV['LV'] / mL:.1f} mL, RV {EDV['RV'] / mL:.1f} mL",
    )
    logger.info(
        f"Circuit end-diastolic pressures: LV {p_ED['LV']:.2f} kPa, RV {p_ED['RV']:.2f} kPa",
    )

    u_pre = read_prestress(geometry.mesh, cachedir, run_settings)
    # The P1 vector space's dof coordinates before and after the unloading, for the
    # re-inflation error (unloading.json).
    V_x = _vector_space(geometry.mesh, "P_1")
    x_ed = V_x.tabulate_dof_coordinates()
    # The fibres are the end-diastolic mesh's, pulled back to the unloaded one by
    # F^-1 = I + grad u_pre, which is the gradient on the end-diastolic mesh: mapped
    # before deform moves it, as PrestressProblem pulls them back (UNLOADING).
    f0 = pulse.utils.map_vector_field(f=geo.f0, u=u_pre, normalize=True, name="f0_unloaded")
    s0 = pulse.utils.map_vector_field(f=geo.s0, u=u_pre, normalize=True, name="s0_unloaded")
    geometry.deform(u_pre)
    x_unloaded = V_x.tabulate_dof_coordinates()

    # ---------------------------------------------------------
    # 3. EP's mesh, cell states and conductivities
    # ---------------------------------------------------------
    # Refined after the unloading, so the EP mesh is nested in the mechanics mesh.
    ep = load_ep_mesh(geometry, args.ep_refine, comm, run_settings)
    logger.info(
        f"EP mesh: {ep.metadata['nodes']} nodes, {ep.metadata['cells']} cells, mean edge "
        f"{ep.metadata['h_mm']:.2f} mm (the mechanics mesh refined {args.ep_refine} times); "
        f"EP step: {args.ep_backend}, {args.ep_threads} thread(s)",
    )
    # A steady state and a conduction velocity are the whole cell's, so both are taken
    # from the unsplit model, paced with the run's calibration and period.
    full_model = cells.full_cell_model(odefile, generated_dir)
    cell_values = {**land_parameters(args.tref), **ep_settings["ode_parameters"]}
    steady_settings = ep_settings["steady_state"]
    start = time.perf_counter()
    steady = on_rank0(
        comm,
        lambda: cells.steady_states(
            full_model,
            cell_values,
            cachedir / "steady_states",
            period_ms=steady_settings["bcl_ms"],
            dt_ms=steady_settings["dt_ms"],
            beats=steady_settings["beats"],
        ),
    )
    logger.info(
        f"Steady states of {sorted(cells.CELLTYPES)} in {time.perf_counter() - start:.1f} s",
    )
    check_mechanics_at_rest(steady, full_model, modules.mechanics)
    calibration_settings = ep_settings["calibration"]
    targets = calibration_settings["targets_mm_per_ms"]
    start = time.perf_counter()
    calibration = on_rank0(
        comm,
        lambda: cells.calibrate(
            full_model,
            cell_values,
            steady[cells.CELLTYPES["endo"]],
            h_mm=ep.metadata["h_mm"],
            dt_ms=run_settings["dt_ep"],
            targets_mm_per_ms=(targets["longitudinal"], targets["transverse"], targets["normal"]),
            rtol=calibration_settings["rtol"],
            start=calibration_settings["start"],
            path=ep_mesh_folder(args.ep_refine) / CALIBRATION_FILE,
        ),
    )
    logger.info(
        f"Conductivities {calibration['conductivities']} (S/m, chi 1/m) give "
        f"{calibration['velocities_mm_per_ms']} mm/ms on a {calibration['h_mm']:.2f} mm slab, "
        f"against {targets} ({time.perf_counter() - start:.1f} s)",
    )

    if not args.restart:
        # A restart takes the configuration, the pressures and the circuit state from
        # the checkpoint instead.
        unloaded = {c: geometry.volume(c) for c in CHAMBERS}
        logger.info(
            f"Unloaded volumes: LV {unloaded['LV'] / mL:.1f} mL, RV {unloaded['RV'] / mL:.1f} mL",
        )
        inflation = inflate(geometry, f0, s0, unloaded, EDV, run_settings)
        p_inflated = [float(p.x.array[0]) for p in inflation.cavity_pressures]
        # The circuit starts from the volumes the inflation actually reached, so the
        # cavity constraint holds at t = 0 and the conservation check starts from a
        # consistent state.
        V0 = {c: geometry.volume(c, u=inflation.u) / mL for c in CHAMBERS}
        logger.info(
            f"Inflated to LV {V0['LV']:.2f} mL at {p_inflated[0] / mmHg:.2f} mmHg, "
            f"RV {V0['RV']:.2f} mL at {p_inflated[1] / mmHg:.2f} mmHg",
        )
        u_inflated = dolfinx.fem.Function(V_x)
        u_inflated.interpolate(inflation.u)
        unloading = {
            "unloaded_volumes_mL": {c: unloaded[c] / mL for c in CHAMBERS},
            "ed_volumes_mL": {c: EDV[c] / mL for c in CHAMBERS},
            "p_ED_mmHg": {c: p_ED[c] * 1e3 / mmHg for c in CHAMBERS},
            "inflated_volumes_mL": V0,
            "inflated_pressures_mmHg": {c: p / mmHg for c, p in zip(CHAMBERS, p_inflated)},
            # Each rank's largest over its own points, then the largest of all.
            "reinflation_error_mm": comm.allreduce(
                reinflation_error_mm(x_ed, x_unloaded, u_inflated.x.array.reshape(-1, 3)),
                op=MPI.MAX,
            ),
        }
        if comm.rank == 0:
            (outdir / "unloading.json").write_text(json.dumps(unloading, indent=4))

    # ---------------------------------------------------------
    # 4. The coupled mechanics problem
    # ---------------------------------------------------------
    backend = GeneratedActivation(
        modules.mechanics,
        geometry.mesh,
        f0,
        quadrature_degree=mechanics_settings["quadrature_degree"],
        parameters=land["mechanics"],
        scheme=args.scheme,
    )
    logger.info(f"Tref = {args.tref} x {LAND_CALIBRATION['Tref']} Pa")
    # The backend's states start at the mechanics half's defaults, which are its states in
    # the steady states (check_mechanics_at_rest).
    circuit = GotranxCirculation(
        ode_file=regazzoni2020.ODE_FILE,
        parameters=circulation_settings["parameters"],
        drop_components=tuple(circulation_settings["drop_components"]),
    )
    beat_phase = dolfinx.fem.Constant(geometry.mesh, dolfinx.default_scalar_type(0.0))
    petsc_options = pulse.DynamicProblem.default_parameters()["petsc_options"]
    petsc_options["snes_atol"] = SNES_ATOL
    problem = pulse.DynamicProblem(
        model=cardiac_model(f0, s0, backend),
        geometry=geometry,
        bcs=pulse.BoundaryConditions(
            robin=robin_bcs(geometry, mechanics_settings),
            dirichlet=(sliding_base(geometry),),
        ),
        # No volume: each chamber coupling replaces it with the circuit's volume state.
        cavities=[pulse.problem.Cavity(marker=c, volume=None) for c in CHAMBERS],
        circulation=circuit,
        chambers=[ChamberCoupling(c, f"V_{c}", f"p_{c}") for c in CHAMBERS],
        circulation_missing={"beat_phase": beat_phase},
        parameters={
            "mesh_unit": run_settings["geometry"]["mesh_unit"],
            "u_space": mechanics_settings["u_space"],
            "circulation_scheme": circulation_settings["scheme"],
            "rho": pulse.Variable(mechanics_settings["rho_kg_per_m3"], "kg/m^3"),
            "dt": pulse.Variable(dt_mech * 1e-3, "s"),
            "petsc_options": petsc_options,
        },
    )

    if not args.restart:
        # Start from the inflated configuration, at rest, and from the circuit state
        # that matches it.
        problem.u.x.array[:] = inflation.u.x.array
        problem.u_old.x.array[:] = inflation.u.x.array
        for i, pressure in enumerate(p_inflated):
            problem.cavity_pressures[i].x.array[:] = pressure
            problem.cavity_pressures_old[i].x.array[:] = pressure
        problem.v_old.x.array[:] = 0.0
        problem.a_old.x.array[:] = 0.0
        for name, *states in zip(
            circuit.state_names,
            problem.circulation_states,
            problem.circulation_states_old,
            problem.circulation_states_prev,
        ):
            value = V0[name[2:]] if name in ("V_LV", "V_RV") else circ_state[name]
            for state in states:
                state.x.array[:] = value

    # ---------------------------------------------------------
    # 5. EP and the controller
    # ---------------------------------------------------------
    # Each node starts from its cell type's steady state, with its celltype; the EP half
    # takes its states from the unsplit model's by name.
    celltype = ep.celltype.x.array
    ep_values = ep_parameter_values(land["ep"], run_settings, args.ep_mode)
    ep_states = node_columns(
        {t: cells.states_by_name(states, full_model, modules.ep) for t, states in steady.items()},
        celltype,
    )
    ep_parameters = node_columns(
        {t: cells.cell_parameters(modules.ep, ep_values, t) for t in steady},
        celltype,
    )
    activation = None
    starts_ms: list[float] = []
    if args.ep_mode == "durrer":
        anterior_point = pv_point(GEODIR, np.array(geo.info["rotation_matrix"]))
        logger.info(f"Durrer's anterior point, the pulmonary valve's centroid: {anterior_point}")
        activation = durrer_activation(ep, anterior_point)
        starts_ms = durrer_starts(args.t_end, PERIOD)
    t_a = eikonal_activation(ep, run_settings) if args.ep_mode in ("re+", "re-") else None
    ep_solver, conductivity = make_ep_solver(
        modules.ep,
        ep,
        calibration["conductivities"],
        run_settings,
        args.ep_mode,
        fun=ep_step(args, odefile, generated_dir, modules.ep),
        states=ep_states,
        parameters=ep_parameters,
        t_a=t_a,
        activation=activation,
        starts_ms=starts_ms,
    )
    ode = dolfin_ode_solver(ep_solver)  # the wrapped ODE solver under reaction-eikonal EP
    # P1 on the EP mesh: values going back to EP are averaged onto the EP ODE space, which
    # the transfer plan supports for P1 and DG0 only.
    ep_ode_space = ode.v_ode.function_space
    clock = CirculationClock(
        problem,
        time_unit=circulation_settings["time_unit"],
        beat_phase=beat_phase,
        period=period,
    )
    controller = SimulationController(
        clock,
        ep_solver,
        backend,
        modules,
        dt_mech,
        run_settings["dt_ep"],
        conductivity=conductivity,
    )

    if not args.restart:
        # The tissue starts at rest at the inflated stretch, not at lambda = 1: without
        # this, the first step would see a stretch rate of (lambda(u_0) - 1) / dt, and
        # the zeta states and EP's troponin would start from the unloaded stretch.
        backend.reset_stretch()
        controller.plan.backward()

    material = material_parameters()
    a = material["HolzapfelOgden"]["a"]
    recorder = Recorder(
        backend,
        outdir,
        snapshot_every_ms=args.snapshot_every,
        run_info={
            "geometry": "biv",
            "split": "zetasplit",
            "scheme": args.scheme,
            "ep": args.ep_mode,
            "dt_mech_ms": dt_mech,
            "t_end_ms": args.t_end,
            "regime": {
                # Uniaxial small-strain stiffness 3a of Holzapfel-Ogden's isotropic term.
                "Kp_kPa": float(3 * a.to_base_units() / 1e3),
                "eta_Pa_s": float(material["Viscous"]["eta"].to_base_units()),
                "rho_kg_m3": mechanics_settings["rho_kg_per_m3"],
                "h_m": run_settings["geometry"]["char_length_mm"] * 1e-3,
            },
        },
    )
    # The recorder's rows and snapshots are restored with the rest of the run.
    checkpointer = Checkpointer(controller, outdir, physics=run_physics, extra=[recorder])
    results = ResultsWriter(outdir)
    transfer = TransferMeans(controller, modules.ep, ep, backend, geometry.dx)
    log = CsvLog(outdir / "log.csv", log_fields(circuit.state_names, transfer.names))
    newton_its = 0

    timings = {"ep_ode_s": 0.0, "ep_pde_s": 0.0, "mech_s": 0.0}
    ep_solver.ode.step = accumulate_time(ep_solver.ode.step, timings, "ep_ode_s")  # type: ignore[method-assign]
    if ep_solver.pde is not None:  # re- has none: ep_pde_s stays 0
        ep_solver.pde.step = accumulate_time(ep_solver.pde.step, timings, "ep_pde_s")  # type: ignore[method-assign]
        # The PDE matrix follows the displacement: its reassembly each mechanics step
        # (the conductivity's update, after the solve) is PDE time too.
        assert controller.conductivity is not None
        controller.conductivity.update = accumulate_time(  # type: ignore[method-assign]
            controller.conductivity.update,
            timings,
            "ep_pde_s",
        )
    problem.solve = accumulate_time(problem.solve, timings, "mech_s")  # type: ignore[method-assign]

    # ---------------------------------------------------------
    # 6. Recording
    # ---------------------------------------------------------
    volume_forms = cavity_volume_forms(geometry, problem.u)
    myocardium = comm.allreduce(
        dolfinx.fem.assemble_scalar(dolfinx.fem.form(ufl.as_ufl(1.0) * geometry.dx)),
        op=MPI.SUM,
    )
    tension_form = dolfinx.fem.form(backend.active_tension * geometry.dx)
    compliance = {
        state: circuit.parameters[f"C_{state[2:]}"]  # type: ignore[index]
        for state in ("p_AR_SYS", "p_VEN_SYS", "p_AR_PUL", "p_VEN_PUL")
    }
    #: log.csv's rows, from t = 0: the summary and the plot are drawn from them, and
    #: conservation_drift is measured from the first.
    rows: list[dict[str, float]] = []

    def record(t: float, newton_iterations: int) -> dict[str, float]:
        y = {
            name: float(state.x.array[0])
            for name, state in zip(circuit.state_names, problem.circulation_states)
        }
        V = {
            c: comm.allreduce(dolfinx.fem.assemble_scalar(form), op=MPI.SUM) / mL
            for c, form in volume_forms.items()
        }
        # The circulation package's total blood volume (Regazzoni2020.compute_volumes),
        # with the 3D cavities in place of the circuit's V_LV and V_RV.
        total = (
            y["V_LA"]
            + y["V_RA"]
            + V["LV"]
            + V["RV"]
            + sum(C * y[state] for state, C in compliance.items())
        )
        row = {"t_ms": t}
        row |= {f"V_{c}_mL": V[c] for c in CHAMBERS}
        row |= {
            f"p_{c}_mmHg": float(problem.cavity_pressures[i].x.array[0]) / mmHg
            for i, c in enumerate(CHAMBERS)
        }
        row |= {f"circuit_{name}": value for name, value in y.items()}
        row["total_volume_mL"] = total
        total_0 = rows[0]["total_volume_mL"] if rows else total
        row["conservation_drift"] = abs(total - total_0) / abs(total_0)
        row["Ta_mean_kPa"] = (
            comm.allreduce(dolfinx.fem.assemble_scalar(tension_form), op=MPI.SUM) / myocardium
        )
        row |= transfer()
        row["newton_iterations"] = newton_iterations
        return row

    def log_step(t: float, newton_iterations: int) -> dict[str, float]:
        row = record(t, newton_iterations)
        log.append(row)
        rows.append(row)
        return row

    # results.h5's fields. EP's are P1 copies of rows of the ODE's state array, refreshed
    # before each save; the others are the problem's and the backend's own Functions.
    ep_fields = {name: dolfinx.fem.Function(ep_ode_space, name=name) for name in EP_RESULTS}
    ep_rows = {name: modules.ep.state_index(name) for name in EP_RESULTS}
    mechanics_fields = {
        "u": problem.u,
        "lmbda": backend.outputs["lmbda"],
        "tension_kPa": backend.tension_kPa,
        "stiffness_kPa": backend.stiffness_kPa,
    }

    # What crosses, saved every --save-every: each forward name on the EP mesh (as
    # missing_values() hands it over), what the backend received (input_<name>) and the
    # lambda EP holds.
    crossing_fields = {
        **{
            name: dolfinx.fem.Function(ep_ode_space, name=name)
            for name in controller.plan.crossings.forward
        },
        **{f"input_{name}": backend.inputs[name] for name in controller.plan.crossings.forward},
    }
    if controller.plan.crossings.stretch_to_ep:
        crossing_fields["lmbda_ep"] = dolfinx.fem.Function(ep_ode_space, name="lmbda_ep")

    def save_crossings(t: float) -> None:
        for name, f in crossing_fields.items():
            if name == "lmbda_ep":
                f.x.array[:] = transfer.ep_values("lmbda")
            elif not name.startswith("input_"):
                f.x.array[:] = transfer.ep_values(name)
        results.write(t, crossing_fields)

    def save_ep(t: float) -> None:
        for name, f in ep_fields.items():
            f.x.array[:] = ode.values[ep_rows[name]]
        results.write(t, ep_fields)

    def write_initial() -> None:
        save_ep(controller.t)
        results.write(controller.t, mechanics_fields)
        save_crossings(controller.t)
        log_step(controller.t, 0)

    # A refused or failed restore leaves the folder as it was: nothing below it, neither
    # the end checkpoint nor run.json, is reached. On a fresh run write_initial logs the
    # row at t = 0 into rows; a restart gets the rows up to its checkpoint from log.csv.
    resumed = demo_io.start_or_resume(
        checkpointer,
        log,
        results,
        restart=args.restart,
        result_functions={**ep_fields, **mechanics_fields, **crossing_fields},
        write_initial=write_initial,
    )
    rows.extend(resumed)

    # The controller counts steps from 1. A step that fails is rolled back, but the EP
    # saves of its micro-steps stay in results.h5: a restart from the step's start
    # recomputes them bit for bit, so it does not save them again.
    def on_ep_step(t: float, ep_step_idx: int) -> None:
        if ep_step_idx % save_ep_every == 0:
            save_ep(t)

    def on_mech_step(t: float, step: int, newton_iterations: int) -> None:
        nonlocal newton_its
        newton_its += newton_iterations
        recorder.step(t, newton_iterations)
        row = log_step(t, newton_iterations)
        if step % save_every == 0:
            results.write(t, mechanics_fields)
            save_crossings(t)
        if step % 25 == 0 or step == 1:
            logger.info(
                f"t={t:6.1f} ms  LV {row['V_LV_mL']:6.1f} mL {row['p_LV_mmHg']:6.1f} mmHg  "
                f"RV {row['V_RV_mL']:6.1f} mL {row['p_RV_mmHg']:5.1f} mmHg  "
                f"Ta={row['Ta_mean_kPa']:6.2f} kPa  drift={row['conservation_drift']:.1e}  "
                f"newton={newton_iterations}",
            )

    # ---------------------------------------------------------
    # 7. Run
    # ---------------------------------------------------------
    # The run is round(t_end / dt_mech) steps from t = 0, so a restart at or past it
    # takes none.
    remaining_steps = demo_io.steps_to_take(controller, args.t_end)
    failure: str | None = None
    t_fail: float | None = None
    start_loop = time.perf_counter()
    timings["setup_s"] = start_loop - start_total
    try:
        for _ in range(remaining_steps):
            controller.step(ep_callback=on_ep_step, mech_callback=on_mech_step)
            if controller.mech_step_idx % checkpoint_every == 0:
                checkpointer.write()
    except BaseException as e:
        # BaseException: an interrupt is recorded too. A step that raised before its
        # mech_callback was rolled back (t_failed is set); anything raised after that
        # follows an accepted step, whose output may be half written.
        failure, t_fail = demo_io.failure_at(controller, e)
        raise
    finally:
        timings["loop_s"] = time.perf_counter() - start_loop
        timings["total_s"] = time.perf_counter() - start_total
        timings["newton_its"] = newton_its
        logger.info(f"Timings: {timings}")

        def columns() -> dict[str, np.ndarray]:
            return {key: np.array([row[key] for row in rows]) for key in log.fields}

        def write_summary() -> None:
            summary = summarise(
                columns(),
                t_fail,
                ep=args.ep_mode,
            )
            summary["tref_scale"] = args.tref
            summary["ep_mesh"] = {
                **ep.metadata,
                "conductivities": calibration["conductivities"],
                "velocities_mm_per_ms": calibration["velocities_mm_per_ms"],
            }
            summary["ep_step"] = {"backend": args.ep_backend, "threads": args.ep_threads}
            if comm.rank == 0:
                (outdir / "summary.json").write_text(json.dumps(summary, indent=4))
            logger.info(f"Summary: {json.dumps(summary, indent=2)}")

        def write_timings() -> None:
            if comm.rank == 0:
                (outdir / "timings.json").write_text(json.dumps(timings, indent=4))

        def write_plot() -> None:
            if comm.rank == 0:
                plot(columns(), outdir / "pv_loops.png")

        # The end checkpoint and this example's own files first, each guarded, and
        # run.json (the mark of a finished run, for scheme_comparison/run.py) last.
        demo_io.finish(
            recorder,
            checkpointer,
            [
                ("summary.json", write_summary),
                ("timings.json", write_timings),
                ("pv_loops.png", write_plot),
            ],
            failure=failure,
            t_fail_ms=t_fail,
            timings=timings,
            here=HERE,
            restart=args.restart,
        )


if __name__ == "__main__":
    run_collectively(main)
