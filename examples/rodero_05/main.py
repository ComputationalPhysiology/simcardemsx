"""Stage B: physcardems' ``em_tref7`` run of ``rodero_05``, on simcardemsx and pulse.

physcardems' ``cases/rodero_05/run_rodero_em_tref7.py`` (with ``configs/elife/
em_tref7.toml``) couples EP and mechanics on a coarse biventricular mesh of the Rodero
et al. cohort, with valve plugs closing the cavities, and drives both ventricles
through a five-phase cardiac cycle. This is the same run on this package: beat's
monodomain for the EP half of the zeta split of ToR-ORd-Land,
:class:`~simcardemsx.backends.GeneratedActivation` for its ``mechanics`` half, a
``pulse.DynamicProblem`` whose LV and RV are controlled cavities, and
``pulse.cycle.CycleController`` switching their constraints, driven by
:class:`~simcardemsx.controller.SimulationController` through
:class:`~simcardemsx.mechanics.Cycle`. The case is loaded by ``case.py``, from
physcardems' own case directory (``--case-dir``).

The set-up, following the run script:

- **EP** on P1 over the whole mesh: the zeta split's EP half, each node starting from
  the single-cell steady state of its ToR-ORd cell type. ``--ep re+`` (the default) and
  ``re-`` are reaction-eikonal: Durrer activation times are solved on the mechanics mesh
  (:func:`durrer_activation_times`: beat's ``EndocardialActivation`` places Durrer's
  root sites on the myocardium's LV and RV endocardium, its anterior direction towards
  the pulmonary-valve plug, and a volume eikonal seeded with those times takes the wave
  through the wall at ``CV_F`` along the fibres, 2/3 of it along the sheet and 1/3 along
  the normal), starting at ``ACTIVATION_START_MS`` = 130 ms, the earliest LAT of the
  case, and drive
  ``beat.reaction_eikonal.FootCurrentODESolver``, which fires every 800 ms (``re+`` keeps
  the monodomain PDE, ``re-`` has none). ``--ep lat-stimulus`` is physcardems' em_tref7
  set-up: each node's cell type and ``i_Stim_Start`` set to the case's LAT, so
  ToR-ORd's own stimulus activates the tissue (no PDE stimulus). Niederer's
  conductivities and chi, C_m = 1 uF/cm^2; 0.05 ms steps, under Strang splitting with the
  cells stepped by gotranx's second-order ``conservative_rush_larsen_2`` (beat 0.14's
  Strang default, and ``rush_larsen_2`` with ToR-ORd's IKr chain conserved; not the run
  script's, below).
- **Parameters**: every Land parameter goes to each half of the split that declares
  it, and ``PCa_b`` x 2 to the EP half (:func:`odefiles.composed.place`).
- **Activation**: ``GeneratedActivation``, monolithic, its states on quadrature of
  degree 4, ``Ta`` masked to 0 in the valve plugs (``tension_scale``).
- **Mechanics**: ``pulse.DynamicProblem`` (rho 1e3 kg/m^3, alpha_m 0.2, alpha_f 0.4,
  pulse's defaults as in the run script), dt 2 ms; Holzapfel-Ogden with physcardems'
  parameters, its four moduli x 3 in the valve plugs through DG0 material parameters;
  ``Compressible2`` (kappa 1e6 Pa) and ``Viscous`` (eta 100 Pa s); an epicardial spring
  (1e8 Pa/m) and damper (5e3 Pa s/m), and nothing on the base; physcardems' solver
  options: GMRES preconditioned by a lagged LU (lag 20, persistent), and a fresh one
  after each phase switch.
- **Start**: the heart settled at zero cavity pressure under its resting tension
  (:func:`settle_at_rest`: the run script's solve at rest, a ``DynamicProblem`` step
  from rest, repeated with EP and the contraction states frozen until ``u`` stops
  moving), then the cycle starts every cavity in PRELOAD at t = 0.

Known differences from physcardems, kept rather than removed:

- Activation is Durrer's reaction-eikonal (``--ep re+``, the default) on the mechanics
  mesh, not the case's LAT map; ``--ep lat-stimulus`` reproduces the run script's.
- EP's numerics are second order in time: Strang splitting, with the cells stepped by
  ``conservative_rush_larsen_2``, which conserves the IKr chain's occupancy that
  generalized Rush-Larsen does not. The run script generates generalized Rush-Larsen
  code and steps it with ``MonodomainSplittingSolver``, which is Godunov splitting (theta 1, beat's
  default before 0.14). EP, and with it every coupled number, therefore differs from
  em_tref7's at O(dt) in the 0.05 ms EP step.
- Values crossing back to EP (``Zetas``, ``Zetaw``, lambda) are averaged onto P1, not
  point-interpolated from DG1.
- The contraction states live on quadrature points of degree 4, not in DG1.
- The contraction model is the generated ``mechanics`` component of the ``.ode``, not
  physcardems' hand-written ``ZetaSplitConstDt``:

  - it integrates ``Cd``, a passive-tension state that does not enter ``Ta``;
  - its ``Ta`` is not clipped at 0 (``ZetaSplitConstDt`` clips the active fraction),
    so rapid shortening can make it negative: ``log.csv`` reports the minimum;
  - its ``Zetas`` and ``Zetaw`` are not clamped at -1, as ``ZetaSplitConstDt``'s are.

- The start is settled. With Tref x 7 the contraction model's tension at the
  end-diastolic calcium (0.12 uM) is about 15 kPa in endocardial cells, 13 in
  epicardial and 4 in mid-myocardial ones: Land's own balance at that calcium, not a
  transient, and the same in em_tref7. The run script makes one solve at rest, in
  which inertia and damping hold the unloaded heart back, so its first ~10 ms contract
  the heart against that tension (the LV loses about 10 mL) before the preload refills
  it, and the stretch rate of that contraction raises the tension where the tissue is
  most stretched. Here the solve at rest is repeated, every solve accepted, until
  ``SETTLE_WINDOW`` solves in a row have each moved no component of ``u`` by more than
  ``SETTLE_RTOL`` of the largest. The backend's
  step is the identity until the first coupled step (its ``dt`` starts at 0), so the
  contraction states, and EP, stay frozen meanwhile; the settled stretch goes back to
  EP, and the first coupled step's stretch rate is ``(lambda_1 - lambda_0) / dt`` from
  the settled heart. physcardems' ``ZetaSplitConstDt`` has a fixed 2 ms step, so its
  solve at rest already sees a stretch rate from lambda = 1, and the solve is not
  accepted by the active model: pulse keeps its u, v and a, but ``zeta.post_solve``
  and the transfer back to EP are skipped, so its first coupled step again starts from
  lambda = 1, and EP's lambda stays 1 through it.
- The mechanics' initial contraction states are the ``.ode``'s defaults. physcardems
  sets ``Zetas``/``Zetaw`` from the steady states; those are 0.0 for every cell type,
  as ``Cd`` is, the same as the defaults, and :func:`check_mechanics_initial_states`
  stops the run if a case says otherwise.
- ``log.csv``'s ``phase_*`` columns are the phase each step was solved under;
  physcardems' are the phase after the step's switch, i.e. for the next step, which
  are the ``next_phase_*`` columns here.
- det F is sampled at the degree-4 quadrature points, and ``n_detF_nonpositive``
  counts the points where it is not positive; physcardems samples each cell's
  vertices and centroid, and counts cells.
- ``log.csv`` has no ``J_max`` or ``wall_ep_s`` column, both of which physcardems'
  has. ``post.py`` writes physcardems' ``active_stats.csv`` without its
  ``frac_h_zero`` column, and the pseudo-ECG from the saved ``v`` (see ``post.py``),
  not during the run.
- physcardems' pulse raised on a solve that did not converge
  (``snes_error_if_not_converged``), and its cycle controller caught that and
  retried. pulse 0.11.1's ``solve`` returns ``False`` instead, when the SNES converged reason
  is not positive, and ``pulse.cycle`` retries on that. The behaviour is the same: one
  retry from the rolled-back state, with a fresh factorization.
- pulse is 0.11.1 (active stress at the end of the step, controlled cavities,
  ``pulse.cycle``, the restart API), not physcardems' 0.7+26. ``pulse.cycle`` ports the
  part of physcardems' cycle controller this run uses: not the ``ejection_pressure``
  valve override, the legacy filling laws or the FILLING stall counter, none of which
  em_tref7 sets or, with a prescribed inflow, reaches.
- A restart continues ``log.csv`` and ``results.h5`` from the checkpoint; physcardems'
  starts its logs empty.
- Left out: the mid-ventricular slice statistics, and ``sf_IKs`` (read by physcardems,
  never used).

Output, in ``--output-dir``, in the upstream CLIs' layout (:mod:`simcardemsx.results`):

- ``config.resolved.toml``: :func:`settings`, with where the Land parameters went,
  rewritten by every run, fresh or restarted.
- ``results.h5``: EP's ``v`` and ``cai`` (P1) every ``--save-every-ep`` ms, and ``u``,
  ``lmbda``, ``tension_kPa`` and ``stiffness_kPa`` (the last three on the backend's
  quadrature points; the tension masked) every ``--save-every`` ms, all from t = 0.
- ``log.csv`` (:data:`LOG_FIELDS`): one row for the settled start (``t_ms`` 0; its
  solver columns are the last settling solve's) and
  one per mechanics step, appended as the run goes: the maximum and minimum ``Ta`` and
  the range of lambda over the myocardium's quadrature points; per cavity the phase the
  step was solved under and the phase after it (``phase_*``, ``next_phase_*``: 0
  PRELOAD, 1 IVC, 2 EJECTION, 3 IVR, 4 FILLING), V, P, the Windkessel's compliance
  pressure P_c and the outflow Q; the minimum of det F over every quadrature point, and
  how many are not positive; the last solve's Newton iterations, SNES converged reason
  and linear iterations, how many solves the step took (2 = one retry) and the first
  solve's iterations and reason; EP's membrane potential range; the step's wall time.
  ``pulse.cycle`` retries a solve at most once, so the first and last solves are every
  solve, and the summary is computed from ``log.csv`` alone.
- ``restart.h5`` and ``restart.json``: a checkpoint every ``--checkpoint-every`` ms,
  after every step at which a cavity's phase switched (as physcardems does), and at the
  end of the run.
- ``pv_loops.png``: the PV loops with EF, where EDV is the volume at the last switch
  into IVC and ESV the minimum since; pressures, volumes, ``Ta`` and phases in time.
- ``summary.json``: EDV, ESV, EF and peak pressure per ventricle; the phase switches;
  the Newton, SNES-reason and retry counts; min det F and min ``Ta``; the Stage B
  acceptance criteria; where the Land parameters went. Among the criteria,
  ``reached_t_end`` says whether the last row is at ``--t-end``, in whole steps (the
  summary is also rewritten while the run goes on), and
  ``newton_converged_every_step`` is false if the run stopped on any exception,
  ``KeyboardInterrupt`` included, which ``failure`` then names. A step whose retry
  converged counts as converged; ``newton`` reports the retries. After a restart it
  covers the whole run, from ``log.csv``.
- ``timings.json``: this process's wall time in the EP ODE and PDE steps and the
  mechanics solves, the set-up (code generation, loading, form compilation, the
  settling), the loop, and the whole run (after a restart, only the part it ran).
- ``run.json``: the provenance of this process (git commit, versions, ranks, time),
  ``history`` (that of every process that wrote the run), ``restart``, ``status``
  (``running`` from the start of the loop, then ``finished`` or ``failed``),
  ``failure``, ``t_fail_ms`` and ``reached_t_end``. Written when the loop starts, and
  again last of all at the end, failure included.

``post.py`` writes the summary and the plot again from these, by the same functions,
with VTX fields, ``Ta`` and lambda statistics per cell type and the pseudo-ECG, into
``post/``.

The folder rules are the CLIs'. A run refuses a folder that holds any of these files,
unless ``--overwrite`` (which deletes only them) or ``--restart`` is given. The default
folder may hold the results of a run from before these rules, so a plain re-run into it
is refused too. ``--restart`` continues from the checkpoint, and refuses one written
with other physics (:func:`physics`): it may change ``--t-end``, the output options and
the solver options, nothing else. If the checkpoint is at or past ``--t-end`` it takes
no step. A restart skips the settling and the start of the cycle, which the
checkpoint replaces. The lagged LU is not part of a checkpoint: a restarted run
factorizes afresh at its first solve, so it differs from the uninterrupted run within
the solver tolerances, not bit for bit.

It runs under MPI too (``mpirun -n <n> python3 main.py``), writing the same files, which
``post.py`` reads in serial. The 800 ms run takes 1.5 to 2 h on one core (the showcase
run 4949 s: the settling 674 s, mechanics 4400 s); ``--t-end 20`` is the smoke test
(physcardems' ``em_tref7_short.toml``).
"""

import argparse
import dataclasses
import hashlib
import inspect
import json
import logging
import sys
import time
from pathlib import Path
from typing import Any, Callable, Literal, cast

from mpi4py import MPI

import beat
import dolfinx
import numpy as np
import pulse
import ufl
from beat.activation_sequence import DURRER_ROOT_SITES, EndocardialActivation
from beat.reaction_eikonal import ExponentialFoot, FootCurrentODESolver
from pulse.cycle import CycleController, Phase

from simcardemsx.backends import GeneratedActivation
from simcardemsx.checkpoint import Checkpointer, write_json
from simcardemsx.conductivity import PulledBackConductivity
from simcardemsx.controller import SimulationController, dolfin_ode_solver
from simcardemsx.mechanics import Cycle
from simcardemsx.ode_model import EP_SCHEME, load_ode_modules
from simcardemsx.provenance import provenance
from simcardemsx.results import ARTIFACTS, CsvLog, ResultsWriter, write_resolved_settings
from simcardemsx.utils import run_collectively

HERE = Path(__file__).resolve().parent
# case.py and post.py sit next to this script, and demo_io beside its directory, not in
# the installed package. As rodero_05.case, with examples/ on the path, it
# has the name mypy gives it too.
sys.path.insert(0, str(HERE.parent))
import demo_io  # noqa: E402
from odefiles import composed  # noqa: E402

from rodero_05 import case as case_data  # noqa: E402
from rodero_05.case import (  # noqa: E402
    CELLTYPES,
    PCL_MS,
    QUADRATURE_DEGREE,
    TAGS,
    Case,
    files_sha256,
    load_case,
)
from rodero_05.post import CHAMBERS, plot, summarise  # noqa: E402

logger = logging.getLogger(__name__)

ODEFILE = HERE.parent / "odefiles" / "ToRORd_dynCl_endo_zetasplit.ode"
DEFAULT_CASE_DIR = HERE.parent.parent / "third-party" / "physcardems" / "cases" / "rodero_05"

#: Time steps and end time, in ms (run script, lines 44-46).
DT_MECH = 2.0
DT_EP = 0.05
T_END = 800.0

#: The spaces of ``results.h5``, which ``post.py`` rebuilds: the EP ODE space, P1 (the
#: transfer plan averages what crosses back onto P1 or DG0 only), holds ``v`` and
#: ``cai``; pulse's displacement space, given to the problem, holds ``u``; and the
#: backend's scalar quadrature space at ``QUADRATURE_DEGREE`` holds the rest.
EP_ODE_ELEMENT = ("Lagrange", 1)
U_SPACE = "P_2"
#: The EP half's parameters every node shares; ``celltype`` and ``i_Stim_Start`` are
#: each node's own (run script, lines 236-241).
EP_ODE_PARAMETERS = {"i_Stim_Period": PCL_MS, "lmbda": 1.0, "dLambda": 0.0}
#: The foot current of --ep re+/re-, for the hash and the run alike.
FOOT = ExponentialFoot()

#: --ep re+/re-: the Durrer activation times start here, in ms: the earliest local
#: activation time of the case's LAT map (asserted in ``test_rodero_case.py``).
ACTIVATION_START_MS = 130.0
#: Conduction velocity along the fibres, in mm/ms; along the sheet 2/3 of it and along the
#: sheet normal 1/3. Tuned on the case (2026-11-28) with ``tune_cv.py``, by bisection on
#: [0.3, 1.5] (the span falls with it) until the span of :func:`durrer_activation_times`
#: over the myocardium's vertices (:func:`myocardium_range`) was within 0.1 % of the span
#: of the case's LAT map over the same vertices, 51.657 ms. It stopped at 1.10625; the
#: rounded 1.106 gives 51.623 ms (0.07 % short).
#: This is above the 0.6-0.7 mm/ms usually quoted for myocardium along the fibres, because it
#: absorbs the case's fast LAT map and the simplified endocardial seeding; read it as a fitted
#: effective speed, not a tissue property.
CV_F = 1.106
CV_SHEET_FRACTION = 2 / 3
CV_NORMAL_FRACTION = 1 / 3
#: Durrer's endocardial wave: its speed (mm/ms) and the height above the apex, as a
#: fraction of the apex-base distance, below which the endocardium is seeded.
ENDOCARDIAL_VELOCITY = 2.0
ENDOCARDIAL_MAX_HEIGHT = 0.85

#: Holzapfel-Ogden, moduli in kPa and exponents dimensionless (run script, line 68).
MATERIAL_PARAMS = {
    "a": 0.61,
    "a_f": 1.56,
    "b": 7.5,
    "b_f": 35.31,
    "a_s": 0.7,
    "b_s": 33.24,
    "a_fs": 0.46,
    "b_fs": 5.09,
}
#: The moduli among them, which the valve plugs' stiffness scale multiplies.
MODULI = ("a", "a_f", "a_s", "a_fs")
#: ``FIBRE_COMPRESSION_RESISTANCE = False`` (line 69): the fibre and sheet terms act in
#: tension only, so ``use_heaviside`` and ``use_subplus`` are both True (lines 266-268).
FIBRE_COMPRESSION_RESISTANCE = False
#: ``Compressible2``'s bulk modulus, in Pa (line 70).
KAPPA_PA = 1e6

#: The epicardial spring, in Pa/m, and damper, in Pa s/m (lines 277-282).
EPI_SPRING = 1e8
EPI_DAMPING = 5e3

#: The start (:func:`settle_at_rest`): the solve at rest is repeated, EP and the
#: contraction states frozen, until ``SETTLE_WINDOW`` solves in a row have each moved no
#: component of ``u`` by more than ``SETTLE_RTOL`` times the largest, in at most
#: ``SETTLE_MAX_SOLVES``. The window is about one period of the slowest mode seen on the
#: case (16 to 20 ms), so that the turning point of an oscillation, where one solve barely
#: moves ``u``, is not taken for rest. 1e-5 of the largest displacement in a 2 ms step is
#: tens of um/s; the case gets there in 110 solves (11 min in the showcase run), and keeps
#: settling below 1e-6.
SETTLE_RTOL = 1e-5
SETTLE_WINDOW = 10
SETTLE_MAX_SOLVES = 500

#: The steady-state lag of the lagged LU (line 56); the cycle controller refreshes it
#: after each phase switch.
PRECONDITIONER_LAG = 20
#: physcardems' solver options, on top of pulse's ``DynamicProblem`` defaults (lines
#: 287-300).
PETSC_OPTIONS: dict[str, Any] = {
    "snes_monitor": None,
    "ksp_type": "gmres",
    "ksp_gmres_restart": 100,
    "ksp_max_it": 100,
    "ksp_rtol": 1e-6,
    "ksp_atol": 1e-14,
    "ksp_converged_reason": None,
    "snes_lag_preconditioner": PRECONDITIONER_LAG,
    "snes_lag_preconditioner_persists": True,
}

#: Membrane capacitance, in uF/cm^2 (line 250).
C_M_UF_PER_CM2 = 1.0

#: How often, in mechanics steps, the summary, plot and timings are rewritten during
#: the run (``log.csv`` is appended after every step).
WRITE_EVERY = 25

EP_RESULTS = ("v", "cai")


def _cavity_fields(c: str) -> tuple[str, ...]:
    return (
        f"phase_{c}",
        f"next_phase_{c}",
        f"V_{c}_mL",
        f"P_{c}_kPa",
        f"Pc_{c}_kPa",
        f"Q_{c}_mL_s",
    )


#: ``log.csv``'s columns (see the module docstring).
LOG_FIELDS = (
    "t_ms",
    "Ta_max_kPa",
    "Ta_min_kPa",
    "lmbda_min",
    "lmbda_max",
    *(name for c in CHAMBERS for name in _cavity_fields(c)),
    "detF_min",
    "n_detF_nonpositive",
    "newton_iterations",
    "snes_reason",
    "linear_iterations",
    "solve_attempts",
    "first_iterations",
    "first_reason",
    "v_min_mV",
    "v_max_mV",
    "wall_s",
)
#: Everything a run writes into its output folder, and so what --overwrite deletes.
OUTPUT_ARTIFACTS = (*ARTIFACTS, "summary.json", "pv_loops.png")
#: The arguments that do not define the physics: the run's length and its output.
NOT_PHYSICS = (
    "t_end",
    "output_dir",
    "save_every",
    "save_every_ep",
    "checkpoint_every",
    "restart",
    "overwrite",
)


#: EP: ``re+`` and ``re-``, reaction-eikonal EP with Durrer activation times solved on the
#: mechanics mesh, with (``re+``) or without (``re-``) the monodomain PDE;
#: ``lat-stimulus``, ToR-ORd's own stimulus at each node's local activation time of the case
#: (physcardems' em_tref7).
EP_MODES = ("re+", "re-", "lat-stimulus")
# beat's operator splitting between the PDE and the cells, read by make_ep_solver and recorded
# in the physics.
EP_SPLITTING: Literal["godunov", "strang"] = "strang"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """The command line, with ``save_every`` resolved from its default."""
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--case-dir",
        type=Path,
        default=DEFAULT_CASE_DIR,
        help="physcardems' rodero_05 case directory (default: %(default)s).",
    )
    parser.add_argument(
        "--tref",
        type=float,
        default=case_data.TREF_SCALE,
        help="Scale of Land's Tref, 120 kPa (default: %(default)s, em_tref7). The "
        "steady states do not depend on it.",
    )
    parser.add_argument(
        "--ep",
        dest="ep_mode",
        choices=EP_MODES,
        default="re+",
        help="EP model (default: %(default)s). re+ and re-: reaction-eikonal, with Durrer "
        "activation times from beat's EndocardialActivation, solved on the mechanics mesh, "
        "re-firing every pacing period, with (re+) or without (re-) the monodomain PDE. "
        "lat-stimulus: physcardems' em_tref7, ToR-ORd's stimulus at each node's LAT of the "
        "case. The choice is physics.",
    )
    parser.add_argument(
        "--t-end",
        type=float,
        default=T_END,
        help=f"End time in ms (default: %(default)s, one beat). Rounded to a whole number "
        f"of {DT_MECH} ms mechanics steps.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=HERE / "output",
        help="Output directory (default: %(default)s). It must hold no results of an "
        "earlier run, unless --overwrite or --restart is given.",
    )
    parser.add_argument(
        "--save-every",
        type=float,
        default=None,
        help="Save u, lmbda, tension_kPa and stiffness_kPa to results.h5 every this many "
        f"ms, a whole multiple of the {DT_MECH} ms mechanics step (default: {DT_MECH}).",
    )
    parser.add_argument(
        "--save-every-ep",
        type=float,
        default=1.0,
        help=f"Save EP's v and cai to results.h5 every this many ms, a whole multiple of "
        f"the {DT_EP} ms EP step; post.py's pseudo-ECG has one row per save "
        "(default: %(default)s).",
    )
    parser.add_argument(
        "--checkpoint-every",
        type=float,
        default=50.0,
        help="Write a checkpoint (restart.h5, restart.json) every this many ms, a whole "
        f"multiple of the {DT_MECH} ms mechanics step, after every phase switch and at the "
        "end of the run (default: %(default)s).",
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
    if args.save_every is None:
        args.save_every = DT_MECH
    return args


# ---------------------------------------------------------------------------
# The model, as the run reads it
# ---------------------------------------------------------------------------


def material_parameters() -> dict[str, dict[str, pulse.Variable]]:
    """The mechanics' material as :func:`material` and :func:`make_problem` give it to
    pulse, as ``pulse.Variable``s, before the valve plugs' stiffness scale multiplies
    the moduli: :data:`MATERIAL_PARAMS` for Holzapfel-Ogden, ``Compressible2``'s
    ``kappa`` (:data:`KAPPA_PA`), and the viscosity's ``eta``, pulse's default."""
    return {
        "HolzapfelOgden": {
            name: pulse.Variable(value, "kPa" if name in MODULI else "dimensionless")
            for name, value in MATERIAL_PARAMS.items()
        },
        "Compressible2": {"kappa": pulse.Variable(KAPPA_PA, "Pa")},
        "Viscous": {"eta": pulse.viscoelasticity.Viscous().eta},
    }


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def model_settings(tref: float, ep_mode: str = "re+") -> dict[str, Any]:
    """The model as the run reads it, as plain values: the time steps; what ``case.py``
    copies from physcardems (where the files are, the cell types, tags, valve-plug
    stiffness, reference scaling, pacing period, Land parameters and their calibration,
    and EP's scales); the Land parameters at ``tref``; EP (its ODE space and shared
    parameters, conductivities and C_m); the mechanics (spaces, quadrature
    degree, material in SI base units, boundary conditions, cavities, density and the
    generalized-alpha parameters); the activation backend; and each cavity's cycle as
    passed to ``pulse.cycle``, in SI.

    EP's numerics (cell scheme, splitting) are set here; beat's conductivities, pulse's
    viscosity, density and generalized-alpha parameters, and the backend's scheme and
    formulation are read off the libraries, whose defaults the run uses, so a change to
    those defaults changes these too.
    """
    material = material_parameters()
    dynamic = pulse.DynamicProblem.default_parameters()
    backend = inspect.signature(GeneratedActivation).parameters
    conductivities = beat.conductivities.default_conductivities("Niederer")
    return {
        "dt_mech": DT_MECH,
        "dt_ep": DT_EP,
        "case": {
            "geometry_dir": case_data.GEOMETRY_DIR,
            "steady_state_glob": case_data.STEADY_STATE_GLOB,
            "celltypes": {str(c): name for c, name in CELLTYPES.items()},
            "tags": dict(TAGS),
            "myocardium_tags": list(case_data.MYOCARDIUM_TAGS),
            "valve_stiffness_scale": case_data.VALVE_STIFFNESS_SCALE,
            "reference_scale": case_data.REFERENCE_SCALE,
            "pcl_ms": PCL_MS,
            "land_base": dict(case_data.LAND_BASE),
            "land_overrides": dict(case_data.LAND_OVERRIDES),
            "land_scales": dict(case_data.LAND_SCALES),
            "mechanics_only_keys": list(case_data.MECHANICS_ONLY_KEYS),
            "ep_scales": dict(case_data.EP_SCALES),
        },
        "land": case_data.land_parameters(tref),
        "ep": {
            "ode_element": list(EP_ODE_ELEMENT),
            "ode_parameters": dict(EP_ODE_PARAMETERS),
            "per_node": per_node_description(ep_mode),
            "pde_stimulus": "none",
            "activation": activation_settings(ep_mode),
            "cell_scheme": EP_SCHEME,
            "splitting": EP_SPLITTING,
            # Pulled back in the myocardium only: the valve plugs keep the reference M,
            # since the P1 displacement folded a plug cell at 304 ms (J -0.0032), where the
            # pulled-back tensor is negative definite (PulledBackConductivity's mask).
            "conductivity": "pulled_back",
            "conductivity_mask": "myocardium",
            "conductivities": {
                "name": "Niederer",
                "units": "SI base units (S/m, 1/m)",
                **{
                    name: float(value.to_base_units().magnitude)
                    for name, value in conductivities.items()
                },
            },
            "C_m_uF_per_cm2": C_M_UF_PER_CM2,
        },
        "mechanics": {
            "quadrature_degree": QUADRATURE_DEGREE,
            "u_space": U_SPACE,
            "material": {
                "units": "SI base units (Pa, Pa s)",
                **{
                    model: {name: float(value.to_base_units()) for name, value in values.items()}
                    for model, values in material.items()
                },
                "moduli_scaled_by_stiffness": list(MODULI),
                "use_heaviside": not FIBRE_COMPRESSION_RESISTANCE,
                "use_subplus": not FIBRE_COMPRESSION_RESISTANCE,
            },
            "robin": {"EPI": {"spring_Pa_per_m": EPI_SPRING, "damper_Pa_s_per_m": EPI_DAMPING}},
            "dirichlet": "none",
            "cavities": {c: "controlled" for c in CHAMBERS},
            "rho_kg_per_m3": float(dynamic["rho"].to_base_units()),
            "alpha_m": dynamic["alpha_m"],
            "alpha_f": dynamic["alpha_f"],
        },
        "activation": {
            "backend": "GeneratedActivation",
            "scheme": backend["scheme"].default,
            "formulation": backend["formulation"].default,
            "tension_scale": "the myocardium mask (DG0): 0 in the valve plugs",
            "initial_states": "the .ode's defaults",
        },
        "start": {
            "settle_rtol": SETTLE_RTOL,
            "settle_window": SETTLE_WINDOW,
            "settle_max_solves": SETTLE_MAX_SOLVES,
        },
        "cycle": {
            name: dataclasses.asdict(params)
            for name, params in case_data.cycle_parameters().items()
        },
    }


def per_node_description(ep_mode: str) -> str:
    """What each EP node gets from the case, for :func:`model_settings`."""
    if ep_mode == "lat-stimulus":
        return "steady state, celltype and i_Stim_Start (the LAT) of the case"
    return (
        "steady state and celltype of the case; the activation time t_a is Durrer's, not "
        "the LAT (i_Stim_Start holds the LAT but is inert)"
    )


def activation_settings(ep_mode: str) -> dict[str, Any]:
    """``ep.activation`` of :func:`model_settings`: where the activation time comes from,
    and for Durrer (``re+``, ``re-``) every setting that goes into it. No value is
    ``None`` (the hash would not move with it)."""
    activation: dict[str, Any] = {
        "mode": ep_mode,
        "source": "case LAT" if ep_mode == "lat-stimulus" else "durrer",
        "foot": dataclasses.asdict(FOOT),
        "period_ms": PCL_MS,
    }
    if ep_mode != "lat-stimulus":
        activation |= {
            "root_sites": {
                name: dataclasses.asdict(site) for name, site in DURRER_ROOT_SITES.items()
            },
            "endocardial_velocity_mm_per_ms": ENDOCARDIAL_VELOCITY,
            "max_height": ENDOCARDIAL_MAX_HEIGHT,
            "velocities_mm_per_ms": list(conduction_velocities()),
            "anterior_point": (
                f"pulmonary-valve plug centroid (cell tag {case_data.PULMONARY_VALVE_TAG})"
            ),
            "offset_ms": ACTIVATION_START_MS,
        }
    return activation


def conduction_velocities() -> tuple[float, float, float]:
    """The myocardial velocities along the fibre, sheet and sheet normal, in mm/ms."""
    return (CV_F, CV_F * CV_SHEET_FRACTION, CV_F * CV_NORMAL_FRACTION)


def solver_settings() -> dict[str, Any]:
    """physcardems' solver options, as the run gives them to pulse on top of its
    defaults, and the cycle's preconditioner lag. Not physics. PETSc's flags (``None``)
    are written as ``""``: TOML has no null."""
    return {
        "petsc_options": {k: "" if v is None else v for k, v in PETSC_OPTIONS.items()},
        "preconditioner_lag": PRECONDITIONER_LAG,
    }


def settings(
    args: argparse.Namespace,
    land_placement: dict[str, list[str]] | None = None,
) -> dict[str, Any]:
    """What ``config.resolved.toml`` holds: every argument, with ``case_dir`` as its path
    (as given), its resolved path and the sha256 of the files the run reads from it
    (``case.files_sha256``), ``odefile`` (the ``.ode`` file's path, file name and
    sha256), :func:`model_settings`, ``solver`` (:func:`solver_settings`), and, if
    given, ``land_placement``: which Land parameters went to which half of the split
    (derived from the ``.ode`` file and the Land parameters, so not physics of its own).

    TOML has no null, so an argument that is ``None`` is not in the file. Raises
    ``FileNotFoundError`` if the ``.ode`` file or a file of the case is missing.
    """
    arguments = {
        key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()
    }
    case_dir = Path(args.case_dir)
    arguments["case_dir"] = {
        "path": str(case_dir),
        "resolved": str(case_dir.resolve()),
        "files_sha256": files_sha256(case_dir),
    }
    arguments["odefile"] = {"path": str(ODEFILE), "name": ODEFILE.name, "sha256": _sha256(ODEFILE)}
    result = {**arguments, **model_settings(args.tref, args.ep_mode), "solver": solver_settings()}
    if land_placement is not None:
        result["land_placement"] = land_placement
    return result


def physics(args: argparse.Namespace) -> dict[str, Any]:
    """What a restart must share with the checkpointed run: :func:`settings` without the
    run length and the output options (:data:`NOT_PHYSICS`), the solver options, the
    ``.ode`` file's path and the case directory's path as given. The case directory is
    in it by its resolved path and the sha256 of its files' contents (cheap: about 10
    MB), the ``.ode`` file by its name and sha256.

    Raises ``FileNotFoundError`` if the ``.ode`` file or a file of the case is missing.
    """
    result = settings(args)
    for key in (*NOT_PHYSICS, "solver"):
        del result[key]
    del result["odefile"]["path"]
    del result["case_dir"]["path"]
    return result


# ---------------------------------------------------------------------------
# Parameters and initial states
# ---------------------------------------------------------------------------


def check_mechanics_initial_states(
    initial_states: dict[int, dict[str, float]],
    module,
) -> dict[str, float]:
    """The ``mechanics`` component's states in the steady states, checked against the
    ``.ode`` defaults ``GeneratedActivation`` starts every quadrature point from.

    Returns the defaults, by state name.

    Raises
    ------
    ValueError
        If a cell type's steady state differs from them: the backend's states would
        then need setting per quadrature point, from the cell type, which this example
        does not do.
    """
    names = sorted(module.state, key=module.state.__getitem__)
    defaults = dict(zip(names, map(float, module.init_state_values())))
    differ = {
        (celltype, name): states[name]
        for celltype, states in initial_states.items()
        for name, default in defaults.items()
        if states[name] != default
    }
    if differ:
        raise ValueError(
            f"The steady states' contraction states {differ} differ from the .ode's "
            f"defaults {defaults}, which the backend starts every quadrature point from.",
        )
    return defaults


def myocardial_facet_tags(case: Case) -> dolfinx.mesh.MeshTags:
    """The case's facet tags without the LV and RV facets of the valve plugs.

    The cavities are closed by plugs (cell tags other than ``MYOCARDIUM_TAGS``), so the
    endocardial wave must start on the myocardium's endocardium only. Every other facet
    (EPI, BASE, ...) is kept.
    """
    mesh = case.geometry.mesh
    tdim = mesh.topology.dim
    markers = case.geometry.markers
    endocardium = [markers[name][0] for name in ("LV", "RV")]
    tags = case.geometry.facet_tags
    assert tags is not None
    mesh.topology.create_connectivity(tdim - 1, tdim)
    f_to_c = mesh.topology.connectivity(tdim - 1, tdim)
    # cells without a tag count as plugs: no endocardial wave starts in an untagged cell
    cell_values = np.zeros(
        mesh.topology.index_map(tdim).size_local + mesh.topology.index_map(tdim).num_ghosts,
        dtype=np.int32,
    )
    cell_values[case.cell_tags.indices] = case.cell_tags.values
    keep = np.ones(len(tags.indices), dtype=np.bool_)
    for i, (facet, value) in enumerate(zip(tags.indices, tags.values)):
        if value in endocardium:
            cells = f_to_c.links(facet)
            keep[i] = bool(np.all(np.isin(cell_values[cells], case_data.MYOCARDIUM_TAGS)))
    return dolfinx.mesh.meshtags(mesh, tdim - 1, tags.indices[keep], tags.values[keep])


def normal_fibres(case: Case) -> dolfinx.fem.Function:
    """The sheet normal: the case's ``n0``, or ``f0 x s0``, normalised, on the DG0 space of
    ``f0``."""
    if case.n0 is not None:
        return case.n0
    n = dolfinx.fem.Function(case.f0.function_space, name="n0")
    f0 = case.f0.x.array.reshape(-1, 3)
    s0 = case.s0.x.array.reshape(-1, 3)
    cross = np.cross(f0, s0)
    n.x.array[:] = (cross / np.linalg.norm(cross, axis=1, keepdims=True)).reshape(-1)
    return n


def pulmonary_valve_centroid(case: Case) -> np.ndarray:
    """The centroid of the pulmonary-valve plug, the cells tagged
    :data:`~rodero_05.case.PULMONARY_VALVE_TAG`, in the mesh's coordinates (metres): the
    integral of x over those cells divided by their volume, both summed over every process.

    Raises
    ------
    ValueError
        If no cell has that tag.
    """
    mesh = case.geometry.mesh
    tag = case_data.PULMONARY_VALVE_TAG
    dx = ufl.Measure("dx", domain=mesh, subdomain_data=case.cell_tags)(tag)
    x = ufl.SpatialCoordinate(mesh)

    def integral(integrand: ufl.core.expr.Expr) -> float:
        local = dolfinx.fem.assemble_scalar(dolfinx.fem.form(integrand * dx))
        return float(mesh.comm.allreduce(local, op=MPI.SUM))

    volume = integral(dolfinx.fem.Constant(mesh, dolfinx.default_scalar_type(1.0)))
    if volume <= 0.0:
        raise ValueError(f"No cell has the pulmonary-valve plug's tag {tag}")
    return np.array([integral(x[i]) for i in range(mesh.geometry.dim)]) / volume


def durrer_activation(
    case: Case,
    anterior_point: np.ndarray | None = None,
) -> EndocardialActivation:
    """beat's :class:`~beat.activation_sequence.EndocardialActivation` on the case:
    Durrer's root sites on the LV and RV endocardium of the myocardium
    (:func:`myocardial_facet_tags`), and the wave spreading over it at
    :data:`ENDOCARDIAL_VELOCITY`.

    The root sites are placed in beat's heart frame, whose anterior direction, at right
    angles to the LV axis and the septal direction, points towards ``anterior_point``: by
    default the centroid of the pulmonary-valve plug (:func:`pulmonary_valve_centroid`), as
    beat's ``from_geometry`` takes the pulmonary valve for the anterior surface. On this
    mesh the septal direction (LV to RV) points mostly forwards in the body, since the RV
    lies in front of the LV, so a precordial electrode cannot tell the anterior wall from
    the posterior one: electrode V3, the first choice, lies 5 degrees from the septal
    direction, and set the anterior direction reversed, swapping the LV's anterior and
    posterior paraseptal sites.
    """
    if anterior_point is None:
        anterior_point = pulmonary_valve_centroid(case)
    markers = case.geometry.markers
    return EndocardialActivation(
        case.geometry.mesh,
        myocardial_facet_tags(case),
        lv=markers["LV"][0],
        rv=markers["RV"][0],
        epi=markers["EPI"][0],
        base=markers["BASE"][0],
        anterior_point=anterior_point,
        conduction_velocity=beat.units.ureg.Quantity(ENDOCARDIAL_VELOCITY, "mm/ms"),
        max_height=ENDOCARDIAL_MAX_HEIGHT,
        mesh_unit="m",
    )


def durrer_activation_times(
    case: Case,
    anterior_point: np.ndarray | None = None,
) -> dolfinx.fem.Function:
    """Durrer activation times on the mechanics mesh: a P1 Function in ms, from
    :data:`ACTIVATION_START_MS`.

    :func:`durrer_activation` (``anterior_point`` goes to it) gives the times on the
    endocardium, and a volume eikonal seeded with them (velocity :data:`CV_F` along the
    fibres, 2/3 of it along the sheet and 1/3 along the normal) takes the wave through the
    wall.
    """
    velocities = tuple(beat.units.ureg.Quantity(v, "mm/ms") for v in conduction_velocities())
    t_a = durrer_activation(case, anterior_point).volume_activation_times(
        velocities,
        (case.f0, case.s0, normal_fibres(case)),
    )
    t_a.x.array[:] += ACTIVATION_START_MS
    return t_a


def myocardium_range(case: Case, values: np.ndarray) -> tuple[float, float]:
    """The minimum and maximum of a P1 field over the myocardium's vertices (those of the
    cells tagged :data:`~rodero_05.case.MYOCARDIUM_TAGS`), over every process.

    ``values`` has one value per P1 dof of the case's mesh, ghosts included, as
    ``case.lat_ms`` and a P1 Function's ``x.array`` do. The vertices that only valve
    plugs share are left out: the plugs are not tissue, and the case's LAT has both its
    extremes in the myocardium, while the eikonal's latest time can fall in a plug.
    """
    mesh = case.geometry.mesh
    V = dolfinx.fem.functionspace(mesh, EP_ODE_ELEMENT)
    tags = case.cell_tags
    cells = tags.indices[np.isin(tags.values, case_data.MYOCARDIUM_TAGS)]
    dofs = np.unique(V.dofmap.list[cells].ravel())
    local = np.asarray(values)[dofs[dofs < V.dofmap.index_map.size_local]]
    low = float(local.min()) if local.size else np.inf
    high = float(local.max()) if local.size else -np.inf
    return mesh.comm.allreduce(low, op=MPI.MIN), mesh.comm.allreduce(high, op=MPI.MAX)


def make_ep_solver(
    case: Case,
    ep_module,
    ep_land: dict[str, float],
    ep: str = "re+",
    t_a: dolfinx.fem.Function | None = None,
) -> tuple[beat.SplittingSolver, PulledBackConductivity | None]:
    """beat's monodomain on the case's mesh, P1, no PDE stimulus (run script, lines 201-258),
    and its conductivity.

    The PDE is built with the conductivity pulled back by the mechanics' displacement
    (:class:`~simcardemsx.conductivity.PulledBackConductivity`) in the myocardium, and the
    reference one in the valve plugs (``case.myocardium_mask``), which the controller
    updates; ``re-`` has no PDE, so its conductivity is ``None``.

    States, missing variables (the contraction states EP reads) and parameters have one
    column per P1 dof: each dof starts from its cell type's steady state, and has its
    own cell type and ``i_Stim_Start`` (the LAT; under ``re+``/``re-`` it is inert, since the
    amplitude is 0, and the activation time is ``t_a``). The transfer plan writes
    lambda and the backend's outputs back into these arrays in place.

    ``ep`` ``re+`` and ``re-`` keep that set-up but set ``i_Stim_Amplitude`` to 0 and wrap
    the ODE solver in :class:`beat.reaction_eikonal.FootCurrentODESolver`, whose
    activation time is the given ``t_a`` (a P1 Function on the EP ODE space, in ms; see
    :func:`durrer_activation_times`), firing again every ``PCL_MS``. ``re-`` has no PDE.
    ``lat-stimulus`` does not use ``t_a``.

    Raises
    ------
    ValueError
        For an unknown ``ep``, or ``re+``/``re-`` without ``t_a``.
    """
    if ep not in EP_MODES:
        raise ValueError(f"ep must be one of {EP_MODES}, not {ep!r}")
    if ep != "lat-stimulus" and t_a is None:
        raise ValueError(f"--ep {ep} needs the activation times t_a, and none was given")
    mesh = case.geometry.mesh
    W = dolfinx.fem.functionspace(mesh, EP_ODE_ELEMENT)
    num_points = W.dofmap.index_map.size_local + W.dofmap.index_map.num_ghosts
    celltype = case.celltype
    if celltype.size != num_points:
        raise ValueError(f"{celltype.size} cell types for {num_points} P1 dofs")

    state_names = sorted(ep_module.state, key=ep_module.state.__getitem__)
    missing_names = sorted(ep_module.missing, key=ep_module.missing.__getitem__)
    states = np.zeros((len(state_names), num_points))
    missing = np.zeros((len(missing_names), num_points))
    for c in CELLTYPES:
        steady = case.initial_states[c]
        states[:, celltype == c] = np.array([steady[s] for s in state_names])[:, None]
        missing[:, celltype == c] = np.array([steady[s] for s in missing_names])[:, None]

    parameters = np.repeat(
        ep_module.init_parameter_values(**EP_ODE_PARAMETERS)[:, None],
        num_points,
        axis=1,
    )
    parameters[ep_module.parameter_index("celltype")] = celltype.astype(float)
    parameters[ep_module.parameter_index("i_Stim_Start")] = case.lat_ms
    if ep != "lat-stimulus":
        parameters[ep_module.parameter_index("i_Stim_Amplitude")] = 0.0
    for name, value in ep_land.items():
        parameters[ep_module.parameter_index(name)] = value
    for name, scale in case.ep_scales.items():
        parameters[ep_module.parameter_index(name)] *= scale

    conductivities = beat.conductivities.default_conductivities("Niederer")
    M = beat.conductivities.define_conductivity_tensor(f0=case.f0, **conductivities)
    C_m: float = (C_M_UF_PER_CM2 * beat.units.ureg("uF/cm**2")).to("uF/m**2").magnitude
    conductivity = (
        PulledBackConductivity(mesh, M, mask=case.myocardium_mask) if ep != "re-" else None
    )
    pde = beat.MonodomainModel(
        time=dolfinx.fem.Constant(mesh, dolfinx.default_scalar_type(0.0)),
        mesh=mesh,
        M=conductivity.M if conductivity is not None else M,
        I_s=None,
        C_m=C_m,
    )
    ode = beat.odesolver.DolfinODESolver(
        v_ode=dolfinx.fem.Function(W, name="v_ode"),
        v_pde=pde.state,
        fun=getattr(ep_module, EP_SCHEME),
        init_states=states,
        parameters=parameters,
        num_states=states.shape[0],
        v_index=ep_module.state_index("v"),
        missing_variables=missing,
        num_missing_variables=missing.shape[0],
    )
    if ep == "lat-stimulus":
        return beat.SplittingSolver(pde=pde, ode=ode, splitting=EP_SPLITTING), conductivity
    assert t_a is not None
    foot_ode = FootCurrentODESolver(ode, t_a, foot=FOOT, period=PCL_MS)
    solver = beat.SplittingSolver(
        pde=pde if ep == "re+" else None,
        ode=foot_ode,
        splitting=EP_SPLITTING,
    )
    return solver, conductivity


# ---------------------------------------------------------------------------
# Mechanics
# ---------------------------------------------------------------------------


def material(case: Case) -> pulse.HolzapfelOgden:
    """Holzapfel-Ogden with :func:`material_parameters`, each modulus a DG0 field: the
    modulus times the case's stiffness scale (x 3 in the valve plugs).

    physcardems multiplies the whole passive stress by the scale (its ``ScaledModel``);
    Holzapfel-Ogden's stress is linear in its four moduli, so this is the same stress,
    through pulse's own spatial material parameters.
    """
    scale = case.stiffness_scale
    parameters = material_parameters()["HolzapfelOgden"]

    def parameter(name: str) -> pulse.Variable:
        if name not in MODULI:
            return parameters[name]
        field = dolfinx.fem.Function(scale.function_space, name=name)
        field.x.array[:] = parameters[name].value * scale.x.array
        return pulse.Variable(field, "kPa")

    # By name: unpacking a dict of Variables could, as far as mypy sees, fill
    # HolzapfelOgden's options that are not Variables too
    return pulse.HolzapfelOgden(
        f0=case.f0,
        s0=case.s0,
        a=parameter("a"),
        b=parameter("b"),
        a_f=parameter("a_f"),
        b_f=parameter("b_f"),
        a_s=parameter("a_s"),
        b_s=parameter("b_s"),
        a_fs=parameter("a_fs"),
        b_fs=parameter("b_fs"),
        use_heaviside=not FIBRE_COMPRESSION_RESISTANCE,
        use_subplus=not FIBRE_COMPRESSION_RESISTANCE,
    )


def make_problem(case: Case, backend: GeneratedActivation) -> pulse.DynamicProblem:
    """The run script's mechanics (lines 264-303), its two cavities controlled."""
    geometry = case.geometry
    mesh = geometry.mesh
    parameters = material_parameters()
    model = pulse.CardiacModel(
        material=material(case),
        active=backend,
        compressibility=pulse.compressibility.Compressible2(**parameters["Compressible2"]),
        viscoelasticity=pulse.viscoelasticity.Viscous(**parameters["Viscous"]),
    )

    def constant(value: float) -> dolfinx.fem.Constant:
        return dolfinx.fem.Constant(mesh, dolfinx.default_scalar_type(value))

    bcs = pulse.BoundaryConditions(
        robin=(
            pulse.RobinBC(value=pulse.Variable(constant(EPI_SPRING), "Pa / m"), marker=TAGS["EPI"]),
            pulse.RobinBC(
                value=pulse.Variable(constant(EPI_DAMPING), "Pa s/ m"),
                marker=TAGS["EPI"],
                damping=True,
            ),
        ),
    )
    petsc_options = pulse.DynamicProblem.default_parameters()["petsc_options"] | PETSC_OPTIONS
    return pulse.DynamicProblem(
        model=model,
        geometry=geometry,
        bcs=bcs,
        cavities=[
            pulse.problem.Cavity(marker=c, control=pulse.problem.CavityControl(mesh))
            for c in CHAMBERS
        ],
        parameters={
            "dt": pulse.Variable(DT_MECH * 1e-3, "s"),
            "u_space": U_SPACE,
            "petsc_options": petsc_options,
        },
    )


def settle_at_rest(
    problem: pulse.DynamicProblem,
    backend: GeneratedActivation,
    *,
    rtol: float,
    window: int,
    max_solves: int,
    comm: MPI.Intracomm = MPI.COMM_WORLD,
) -> list[float]:
    """Solve at rest until the mechanics stop moving, accepting every solve.

    The backend's step is the identity while its ``dt`` is 0, so the contraction states
    (and EP, which is not stepped) stay frozen, and so does the resting tension at a
    given stretch; the cavities keep their controls (at the start, zero pressure). Each
    solve is a step of the dynamic problem, inertia and damping included, so the
    mechanics relax towards their equilibrium with the resting tension, one step at a
    time. The loop stops once ``window`` solves in a row have each moved no component of
    ``u`` by more than ``rtol`` times the largest: a slow oscillation passes a turning
    point, where a single solve barely moves ``u``, at each half period, so one quiet solve
    is not rest. Each solve is accepted (``backend.post_solve()``),
    so the backend's stretch is the settled one, and the next step with ``dt > 0`` sees
    no stretch rate from the settling.

    ``u``'s changes are measured over every rank of ``comm``, so all stop together.

    Returns each solve's relative change ``max|u_k - u_(k-1)| / max|u_k|`` (0 when ``u``
    stayed 0, infinite when it returned to 0).

    Raises
    ------
    ValueError
        If the backend's ``dt`` is not 0, or ``window`` is not positive.
    RuntimeError
        If a solve does not converge, or the mechanics have not settled after
        ``max_solves`` solves.
    """
    if float(backend.dt.value) != 0.0:
        raise ValueError(
            f"Settling needs the backend's step frozen (dt 0), not dt {backend.dt.value}",
        )
    if window < 1:
        raise ValueError(f"Settling needs a window of at least one solve, not {window}")
    changes: list[float] = []
    for solve in range(1, max_solves + 1):
        before = problem.u.x.array.copy()
        if not problem.solve():
            raise RuntimeError(f"Settling: solve {solve} at rest did not converge")
        backend.post_solve()
        u = problem.u.x.array
        moved, largest = (
            comm.allreduce(float(np.abs(values).max(initial=0.0)), op=MPI.MAX)
            for values in (u - before, u)
        )
        changes.append(moved / largest if largest > 0.0 else (0.0 if moved == 0.0 else np.inf))
        logger.info(f"Settling: solve {solve}, max|du| / max|u| = {changes[-1]:.3e}")
        if len(changes) >= window and max(changes[-window:]) <= rtol:
            return changes
    raise RuntimeError(
        f"Settling: u still moved by up to {max(changes[-window:]):.3e} of its largest "
        f"component in the last {min(window, max_solves)} of {max_solves} solves "
        f"(rtol {rtol})",
    )


class SolveLog:
    """Wraps ``problem.solve`` to time every call and keep its outcome.

    ``pulse.cycle.CycleController`` retries a failed solve once, so a mechanics step
    is one or two calls: each is recorded with its Newton iterations, SNES converged
    reason and linear iterations.
    """

    def __init__(self, problem: pulse.StaticProblem):
        self.snes = problem.problem.solver
        self.attempts: list[dict[str, Any]] = []
        self.seconds = 0.0
        self._solve: Callable[..., bool] = problem.solve
        problem.solve = self  # type: ignore[method-assign]

    def __call__(self, *args, **kwargs) -> bool:
        start = time.perf_counter()
        try:
            converged = self._solve(*args, **kwargs)
        finally:
            self.seconds += time.perf_counter() - start
        self.attempts.append(
            {
                "iterations": int(self.snes.getIterationNumber()),
                "reason": cast(int, self.snes.getConvergedReason()),
                "linear_iterations": int(self.snes.getLinearSolveIterations()),
                "converged": bool(converged),
            },
        )
        return converged


def accumulate_time(fn: Callable, totals: dict[str, float], key: str) -> Callable:
    """Wrap ``fn`` so that the wall time spent in it is added to ``totals[key]``."""

    def timed(*args, **kwargs):
        start = time.perf_counter()
        try:
            return fn(*args, **kwargs)
        finally:
            totals[key] += time.perf_counter() - start

    return timed


# ---------------------------------------------------------------------------
# The run
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> None:
    start_total = time.perf_counter()
    args = parse_args(argv)

    comm = MPI.COMM_WORLD
    logging.basicConfig(level=logging.INFO if comm.rank == 0 else logging.WARNING)
    for lib in ("numba", "matplotlib", "scifem"):
        logging.getLogger(lib).setLevel(logging.WARNING)

    outdir: Path = args.output_dir

    # Everything that can refuse the run does so here: before any file is touched, and
    # before anything expensive is generated, loaded, built or compiled.
    strides, run_physics = demo_io.prepare_run(
        outdir,
        restart=args.restart,
        overwrite=args.overwrite,
        strides={
            "--save-every-ep": (args.save_every_ep, DT_EP),
            "--save-every": (args.save_every, DT_MECH),
            "--checkpoint-every": (args.checkpoint_every, DT_MECH),
        },
        physics=lambda: physics(args),
        artifacts=OUTPUT_ARTIFACTS,
    )
    save_ep_every = strides["--save-every-ep"]
    save_every = strides["--save-every"]
    checkpoint_every = strides["--checkpoint-every"]
    t_end_ms = round(args.t_end / DT_MECH) * DT_MECH

    # ---------------------------------------------------------
    # 1. The case, the generated code, and where parameters go
    # ---------------------------------------------------------
    modules = load_ode_modules(ODEFILE, HERE / "generated_odes" / ODEFILE.stem)
    case = load_case(args.case_dir, tref_scale=args.tref, comm=comm)
    placed = composed.place(case.land, modules)
    land_placement = {half: sorted(values) for half, values in placed.items()}
    # Every run's, a restart's too: the latest run's settings win, as in the CLIs.
    if comm.rank == 0:
        write_resolved_settings(outdir / "config.resolved.toml", settings(args, land_placement))
    logger.info(f"Land parameters into the EP half: {placed['ep']}")
    logger.info(f"Land parameters into the mechanics half: {placed['mechanics']}")
    logger.info(f"EP scales: {case.ep_scales}")
    mechanics_states = check_mechanics_initial_states(case.initial_states, modules.mechanics)
    logger.info(
        f"Contraction states start at the .ode defaults {mechanics_states}, as in every "
        "cell type's steady state",
    )

    geometry = case.geometry
    mesh = geometry.mesh
    volumes = {c: geometry.volume(c) * 1e6 for c in CHAMBERS}
    logger.info(
        f"{mesh.topology.index_map(3).size_global} cells; reference cavity volumes "
        f"LV {volumes['LV']:.1f} mL, RV {volumes['RV']:.1f} mL",
    )

    # ---------------------------------------------------------
    # 2. Activation, mechanics, the cycle, EP, the controller
    # ---------------------------------------------------------
    backend = GeneratedActivation(
        modules.mechanics,
        mesh,
        case.f0,
        quadrature_degree=QUADRATURE_DEGREE,
        parameters=placed["mechanics"],
        tension_scale=case.myocardium_mask,
    )
    logger.info("Building the mechanics problem (form compilation takes a while)")
    problem = make_problem(case, backend)
    cycle = CycleController(
        problem,
        {"LV": case.lv, "RV": case.rv},
        preconditioner_lag=PRECONDITIONER_LAG,
    )
    t_a = None
    total_activation_ms: float | None = None
    if args.ep_mode != "lat-stimulus":
        anterior_point = pulmonary_valve_centroid(case)
        logger.info(
            f"Durrer's anterior point, the pulmonary-valve plug's centroid: {anterior_point}",
        )
        t_a = durrer_activation_times(case, anterior_point)
        t_a_min, t_a_max = myocardium_range(case, t_a.x.array)
        total_activation_ms = t_a_max - t_a_min
        logger.info(
            f"Durrer activation over the myocardium: t_a {t_a_min:.1f} to {t_a_max:.1f} ms, "
            f"total {total_activation_ms:.1f} ms",
        )
    ep_solver, conductivity = make_ep_solver(case, modules.ep, placed["ep"], args.ep_mode, t_a)
    # Cycle(cycle) itself, not wrapped: the controller then checkpoints the cycle too.
    controller = SimulationController(
        Cycle(cycle),
        ep_solver,
        backend,
        modules,
        DT_MECH,
        DT_EP,
        conductivity=conductivity,
    )

    timings = {"ep_ode_s": 0.0, "ep_pde_s": 0.0}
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
    solves = SolveLog(problem)

    # ---------------------------------------------------------
    # 3. Recording
    # ---------------------------------------------------------
    points = backend.space.element.interpolation_points
    myocardium_q = dolfinx.fem.Function(backend.space)
    myocardium_q.interpolate(dolfinx.fem.Expression(case.myocardium_mask, points))
    in_myocardium = myocardium_q.x.array > 0.5
    detF = dolfinx.fem.Expression(ufl.det(ufl.Identity(3) + ufl.grad(problem.u)), points)
    cells = np.arange(mesh.topology.index_map(3).size_local, dtype=np.int32)
    v_index = modules.ep.state_index("v")
    ode = dolfin_ode_solver(ep_solver)

    checkpointer = Checkpointer(controller, outdir, physics=run_physics)
    results = ResultsWriter(outdir)
    log = CsvLog(outdir / "log.csv", LOG_FIELDS)
    #: log.csv's rows, from t = 0: the summary and the plot are drawn from them.
    rows: list[dict[str, float]] = []

    # Over every rank's points; a rank may hold none (no myocardium).
    def smallest(values: np.ndarray) -> float:
        return comm.allreduce(float(values.min(initial=np.inf)), op=MPI.MIN)

    def largest(values: np.ndarray) -> float:
        return comm.allreduce(float(values.max(initial=-np.inf)), op=MPI.MAX)

    def record(t: float, during: dict[str, Phase], first_attempt: int, wall: float) -> None:
        """Append ``log.csv``'s row for the step ending at ``t``, solved under the
        phases ``during``, whose solves are those from ``first_attempt`` on."""
        # The quadrature tension, masked and in kPa, before active_tension's P1 average.
        Ta = backend.tension_kPa.x.array[in_myocardium]
        lmbda = backend.outputs["lmbda"].x.array[in_myocardium]
        J = detF.eval(mesh, cells)
        v = ode.values[v_index]
        step_attempts = solves.attempts[first_attempt:]
        first, last = step_attempts[0], step_attempts[-1]
        row: dict[str, float] = {
            "t_ms": t,
            "Ta_max_kPa": largest(Ta),
            "Ta_min_kPa": smallest(Ta),
            "lmbda_min": smallest(lmbda),
            "lmbda_max": largest(lmbda),
        }
        for c in CHAMBERS:
            r = cycle.records[c]
            row |= {
                f"phase_{c}": int(during[c]),
                f"next_phase_{c}": int(r.phase),
                f"V_{c}_mL": r.V * 1e6,
                f"P_{c}_kPa": r.P * 1e-3,
                f"Pc_{c}_kPa": r.P_c * 1e-3,
                f"Q_{c}_mL_s": r.Q * 1e6,
            }
        row |= {
            "detF_min": smallest(J),
            "n_detF_nonpositive": comm.allreduce(int(np.count_nonzero(J <= 0.0)), op=MPI.SUM),
            "newton_iterations": last["iterations"],
            "snes_reason": last["reason"],
            "linear_iterations": last["linear_iterations"],
            "solve_attempts": len(step_attempts),
            "first_iterations": first["iterations"],
            "first_reason": first["reason"],
            "v_min_mV": smallest(v),
            "v_max_mV": largest(v),
            "wall_s": wall,
        }
        log.append(row)
        rows.append(row)

    # results.h5's fields. EP's are P1 copies of rows of the ODE's state array, refreshed
    # before each save; the others are the problem's and the backend's own Functions.
    ep_space = dolfinx.fem.functionspace(mesh, EP_ODE_ELEMENT)
    ep_fields = {name: dolfinx.fem.Function(ep_space, name=name) for name in EP_RESULTS}
    ep_rows = {name: modules.ep.state_index(name) for name in EP_RESULTS}
    mechanics_fields = {
        "u": problem.u,
        "lmbda": backend.outputs["lmbda"],
        "tension_kPa": backend.tension_kPa,
        "stiffness_kPa": backend.stiffness_kPa,
    }

    def save_ep(t: float) -> None:
        for name, f in ep_fields.items():
            f.x.array[:] = ode.values[ep_rows[name]]
        results.write(t, ep_fields)

    # ---------------------------------------------------------
    # 4. The settled start, or the checkpoint
    # ---------------------------------------------------------
    # EP's resting cross-bridge states into the backend, which is then solved with
    # every cavity at zero pressure (a new CavityControl is in pressure mode at 0) and
    # its own step the identity (dt = 0), again and again until the mechanics are at
    # rest under the resting tension, each solve accepted: the tissue starts at rest at
    # the settled stretch, which also goes to EP. A restart takes all of it, and the
    # cycle's state, from the checkpoint instead.
    start = time.perf_counter()
    settling: list[float] = []
    if not args.restart:
        controller.plan.forward(0.0)
        settling = settle_at_rest(
            problem,
            backend,
            rtol=SETTLE_RTOL,
            window=SETTLE_WINDOW,
            max_solves=SETTLE_MAX_SOLVES,
        )
        controller.plan.backward()
        # The settling moved u outside step(), and the controller pulled the conductivity
        # back only at construction, when u was 0: bring it to the settled displacement.
        if controller.conductivity is not None:
            controller.conductivity.update()
        cycle.initialize(0.0)
    unloaded = {c: cycle.cycles[c].phase for c in CHAMBERS}

    def write_initial() -> None:
        save_ep(controller.t)
        results.write(controller.t, mechanics_fields)
        if t_a is not None:
            results.write(controller.t, {"activation_time": t_a})
        # The t = 0 row reports the last of the settling solves.
        record(controller.t, unloaded, len(solves.attempts) - 1, time.perf_counter() - start)

    # A refused or failed restore leaves the folder as it was, apart from
    # config.resolved.toml: nothing below it, neither the end checkpoint nor run.json,
    # is reached. A restart gets the rows up to its checkpoint from log.csv.
    rows.extend(
        demo_io.start_or_resume(
            checkpointer,
            log,
            results,
            restart=args.restart,
            result_functions={
                **ep_fields,
                **mechanics_fields,
                **({} if t_a is None else {"activation_time": t_a}),
            },
            write_initial=write_initial,
        ),
    )
    timings["setup_s"] = time.perf_counter() - start_total
    if not args.restart:
        logger.info(
            f"Settled at rest in {len(settling)} solves (the last moved u by "
            f"{settling[-1]:.1e} of its largest component, in "
            f"{rows[0]['newton_iterations']} iterations); LV "
            f"{rows[0]['V_LV_mL']:.1f} mL, RV {rows[0]['V_RV_mL']:.1f} mL; resting Ta "
            f"{rows[0]['Ta_min_kPa']:.2f} to {rows[0]['Ta_max_kPa']:.2f} kPa; lambda "
            f"{rows[0]['lmbda_min']:.3f} to {rows[0]['lmbda_max']:.3f}; set-up "
            f"{timings['setup_s']:.0f} s",
        )

    # ---------------------------------------------------------
    # 5. Output: summary, plot, timings, run.json
    # ---------------------------------------------------------
    failure: str | None = None
    t_fail: float | None = None

    def write_summary(final: bool = False) -> None:
        columns = {key: np.array([float(row[key]) for row in rows]) for key in LOG_FIELDS}
        summary = summarise(
            columns,
            failure,
            land_placement,
            t_end_ms,
            ep=args.ep_mode,
            total_activation_ms=total_activation_ms,
        )
        if comm.rank == 0:
            (outdir / "summary.json").write_text(json.dumps(summary, indent=2))
            plot(columns, summary, outdir / "pv_loops.png")
        if final:
            logger.info(f"Summary: {json.dumps(summary, indent=2)}")

    def write_timings() -> None:
        if comm.rank == 0:
            (outdir / "timings.json").write_text(json.dumps(timings, indent=2))

    def write_run(extra: dict[str, Any], status: str) -> None:
        """``run.json``: the provenance of this process, then the run's own keys."""
        reached = failure is None and abs(controller.t - t_end_ms) <= 1e-9 * max(1.0, t_end_ms)
        write_json(
            outdir / "run.json",
            {
                **extra["provenance"],
                "history": extra["history"],
                "restart": extra["restart"],
                "status": status,
                "ep": args.ep_mode,
                **(
                    {}
                    if total_activation_ms is None
                    else {"total_activation_ms": total_activation_ms}
                ),
                "failure": failure,
                "t_fail_ms": t_fail,
                "reached_t_end": reached,
            },
            comm,
        )

    write_run(
        {"provenance": provenance(HERE), "history": checkpointer.history, "restart": args.restart},
        "running",
    )

    # ---------------------------------------------------------
    # 6. Run
    # ---------------------------------------------------------
    # The step under way: the phases it is solved under, its first solve, its start.
    step: dict[str, Any] = {}

    # The controller counts steps from 1. A step that fails is rolled back, but the EP
    # saves of its micro-steps stay in results.h5: a restart from the step's start
    # recomputes them, so it does not save them again.
    def on_ep_step(t: float, ep_step_idx: int) -> None:
        if ep_step_idx % save_ep_every == 0:
            save_ep(t)

    def on_mech_step(t: float, mech_step_idx: int, newton_iterations: int) -> None:
        during = step["during"]
        record(t, during, step["first_attempt"], time.perf_counter() - step["start"])
        if mech_step_idx % save_every == 0:
            results.write(t, mechanics_fields)
        row = rows[-1]
        logger.info(
            f"t={row['t_ms']:6.1f} ms | Ta [{row['Ta_min_kPa']:6.2f}, "
            f"{row['Ta_max_kPa']:6.2f}] kPa, lambda [{row['lmbda_min']:.3f}, "
            f"{row['lmbda_max']:.3f}] | "
            + " | ".join(
                f"{c} {during[c].name[:8]:8s} V={row[f'V_{c}_mL']:6.1f} P={row[f'P_{c}_kPa']:6.2f}"
                for c in CHAMBERS
            )
            + f" | its={row['newton_iterations']} reason={row['snes_reason']} "
            f"solves={row['solve_attempts']} | detF min {row['detF_min']:.3f} | "
            f"{row['wall_s']:.1f} s",
        )

    # The run is round(t_end / dt) steps from t = 0, so a restart at or past it takes none.
    remaining_steps = demo_io.steps_to_take(controller, args.t_end)
    start_loop = time.perf_counter()
    try:
        for _ in range(remaining_steps):
            step.update(
                during={c: cycle.cycles[c].phase for c in CHAMBERS},
                first_attempt=len(solves.attempts),
                start=time.perf_counter(),
            )
            controller.step(ep_callback=on_ep_step, mech_callback=on_mech_step)
            # As physcardems does: periodically, and after every phase switch.
            switched = any(cycle.records[c].phase != step["during"][c] for c in CHAMBERS)
            if controller.mech_step_idx % checkpoint_every == 0 or switched:
                checkpointer.write()
            timings["mech_s"] = solves.seconds
            timings["loop_s"] = time.perf_counter() - start_loop
            if controller.mech_step_idx % WRITE_EVERY == 0:
                write_summary()
                write_timings()
    except BaseException as error:
        # Any exception, KeyboardInterrupt included: the summary must not report a run
        # that stopped early as converged. A step that raised before its mech_callback
        # was rolled back (t_failed is set), and no row records its solves, so the
        # failure lists them.
        failure, t_fail = demo_io.failure_at(controller, error)
        if controller.t_failed is not None and step:
            failure += f"; solves of the failed step: {solves.attempts[step['first_attempt'] :]}"
        raise
    finally:
        timings["mech_s"] = solves.seconds
        timings["loop_s"] = time.perf_counter() - start_loop
        timings["total_s"] = time.perf_counter() - start_total
        logger.info(f"Timings: {timings}")
        # The end checkpoint and this example's own files first, each guarded, and
        # run.json last.
        demo_io.finish(
            None,
            checkpointer,
            [
                ("summary.json and pv_loops.png", lambda: write_summary(final=True)),
                ("timings.json", write_timings),
            ],
            failure=failure,
            t_fail_ms=t_fail,
            timings=timings,
            here=HERE,
            restart=args.restart,
            write_run=lambda extra: write_run(extra, "finished" if failure is None else "failed"),
        )


if __name__ == "__main__":
    run_collectively(main)
