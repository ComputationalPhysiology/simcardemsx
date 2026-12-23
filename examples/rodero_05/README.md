# A biventricular heart through the cardiac cycle

[`main.py`](https://github.com/ComputationalPhysiology/simcardemsx/blob/main/examples/rodero_05/main.py) runs one beat of a coarse biventricular mesh from the Rodero et al.
(2021) virtual cohort, whose cavities are closed by valve plugs. Each ventricle is
driven through the five phases of the cardiac cycle by `pulse.cycle.CycleController`:

1. **preload**: a pressure ramp;
2. **isovolumic contraction**: volume held at end-diastolic volume;
3. **ejection**: a three-element Windkessel;
4. **isovolumic relaxation**: volume held at end-systolic volume;
5. **filling**: a prescribed inflow.

This is an *open loop*: unlike the [closed loop](https://github.com/ComputationalPhysiology/simcardemsx/tree/main/examples/circulation_biv), ejected
blood leaves the model and filling is prescribed.

The run follows the `em_tref7` run of the `rodero_05` case in physcardems, Jenny
Wang's electromechanics stack, on simcardemsx and pulse. Its default activation is
Durrer's; `--ep lat-stimulus` reproduces em_tref7's. The module docstring of
`main.py` lists the known differences from it.

The user guide explains the [activations](https://computationalphysiology.github.io/simcardemsx/ep/) and the [open
loop](https://computationalphysiology.github.io/simcardemsx/mechanics/), and the [reaction-eikonal
tutorial](https://computationalphysiology.github.io/simcardemsx/reaction-eikonal-slab/) runs reaction-eikonal EP on a slab.

## Results

![The heart through the beat, coloured by the transmembrane potential](media/rodero_heart.gif)

The heart is drawn base up, apex down, cut along the long axis through both ventricles and seen from the anterior side. One 800 ms beat of the default run (`--ep re+`, Durrer activation, `Tref` 7), computed
locally on commit `a27fa22`, the head of #43, whose `src/` and `examples/rodero_05/` are
main's at `70bf2e5` (a clean tree; `media/provenance.json` records it and the drawing's),
not by CI. EP sees the deformation through the conductivity pulled back in the myocardium
(the valve plugs keep the reference one), and its PDE is solved with CG and AMG. The
command was

```bash
cd examples/rodero_05
python3 main.py --output-dir output/showcase --overwrite
python3 post.py --output-dir output/showcase --media --media-dir media
```

- The heart started settled: 110 solves at rest and zero pressure took the LV from its
  reference volume of 84.7 mL to 70.0 mL and the RV from 71.8 mL to 65.6 mL, and the
  preload filled them from there. The first frames therefore show no contraction.
- It reached `t_end` and Newton converged at every one of the 400 steps (2 to 6
  iterations, mean 3.2); 8 steps needed one retry with a fresh preconditioner. det F
  stayed positive (minimum 0.53).
- Durrer activation takes 51.6 ms to cover the myocardium, starting at 130 ms, which
  matches the span of the case's local activation-time map over the same vertices
  (51.7 ms).
- Both ventricles went through the five phases in order. LV: end-diastolic volume
  100.6 mL, end-systolic 64.0 mL, ejection fraction 36 %, peak pressure 98 mmHg. RV:
  69.9 mL, 59.0 mL, 16 %, peak 26 mmHg. The reference conductivity gave the same to these
  digits.
- The run took 4959 s (1.4 h) on one core: 658 s of set-up, nearly all of it the
  settling, 4335 s of mechanics in the beat, 445 s in the cell models and 34 s in the PDE
  (`timings.json`).
- The pulled-back conductivity is limited to the myocardium because the displacement it is
  built from, interpolated to P1, folded a cell of valve plug 7 at 304 ms (J = -0.0032,
  while the mechanics' own det F stayed above 0.52): there the tensor is negative
  definite, `v` blew up inside the plug and the run failed.

![Pressure-volume loops](media/rodero_pv_loops.png)

![Pseudo-ECG](media/rodero_ecg.png)

## The set-up

- **EP**: beat's monodomain on P1, with the EP half of the zeta split. Every node
  starts from the steady state of its cell type (endo, mid or epi). By default it is
  activated by a reaction-eikonal foot current at a Durrer activation time solved on the
  mechanics mesh (below); `--ep lat-stimulus` instead reproduces em_tref7's activation,
  the cell model's own stimulus at each node's local activation time. EP
  runs under Strang splitting with the second-order Rush-Larsen cell scheme, where
  physcardems' run is first order in time, so its numbers differ at O(dt).
- **Activation**: `GeneratedActivation`, monolithic, with the tension masked out of
  the valve plugs through `tension_scale`.
- **Mechanics**: `pulse.DynamicProblem` with a 2 ms step, Holzapfel-Ogden (three times
  stiffer in the plugs), slightly compressible and viscous, with an epicardial spring
  and damper. `Cycle` runs the cycle controller as the controller's mechanics driver.
- **Start**: the heart is settled at zero cavity pressure before the cycle starts. With
  `Tref` 7 the contraction model holds about 15 kPa of tension at resting calcium (in
  endocardial cells; Land's own balance, not a transient), so the unloaded heart is not
  at rest. `settle_at_rest` repeats the solve at rest, with EP and the contraction
  states frozen, until ten solves in a row each move the heart by at most 1e-5 of its
  largest displacement. em_tref7 makes one solve at rest instead, after which the
  heart contracts against that tension for about 10 ms before the preload refills it.

## Reaction-eikonal EP

`--ep re+` (the default) and `--ep re-` replace ToR-ORd's own stimulus with beat's
reaction-eikonal foot current. The activation time `t_a` comes from Durrer's endocardial
activation (beat's `EndocardialActivation`: its root sites on the LV and RV endocardium
of the myocardium, not the valve plugs, and a wave at 2 mm/ms) and a volume eikonal
through the wall, at `CV_F` along the fibres, 2/3 of it along the sheet and 1/3 along the
normal, all shifted to start at 130 ms, the earliest local activation time of the case.
The root sites are placed around the LV axis from the septum towards the anterior wall,
and the anterior side is the one the pulmonary-valve plug (cell tag 10) is on, as in
beat's own `from_geometry`.

`CV_F` is fitted, not measured: it makes the activation's span over the myocardium (the
vertices of the myocardium's cells, leaving out the valve plugs) equal to the span of the
case's LAT map over the same vertices. It is above the 0.6-0.7 mm/ms usually quoted along
the fibres because it absorbs the case's fast LAT map and the simplified endocardial
seeding, so read it as a fitted effective speed. `tune_cv.py` refits it in seconds
(`python3 tune_cv.py`, with `--case-dir` as for `main.py`); its last line goes into
`CV_F` by hand.

The foot current fires again every 800 ms, the pacing period. `re+` keeps the
monodomain PDE, which the cells then couple through; `re-` has none, so `ep_pde_s` in
`timings.json` stays 0. `run.json` records the mode as `ep`, and `total_activation_ms`,
the span of `t_a` over the myocardium.

`--ep` is physics, and so is everything that goes into the activation. Every checkpoint
written before the Durrer activation is refused on restart, `--ep lat-stimulus`
included: the physics hash holds the `ep.activation` settings, whose `t_a` entry became
`source`. Before it, `re+` and `re-` took the case's LAT map as the activation time.

## Running

The case data is not part of this repository. The example reads it from a checkout of
physcardems, by default `third-party/physcardems/cases/rodero_05`.

```bash
cd examples/rodero_05
python3 main.py --t-end 20               # a quick check
python3 main.py                          # one beat, 800 ms; 1.5 to 2 hours on one core
python3 post.py --output-dir output
```

| Option | Meaning |
| --- | --- |
| `--case-dir` | The physcardems case directory |
| `--tref` | Scale on Land's reference tension of 120 kPa (default 7) |
| `--ep` | `re+` (default), `re-` or `lat-stimulus` (below) |
| `--t-end` | End time, in ms (default 800) |
| `--output-dir` | Where the results go (default `output/`) |
| `--save-every`, `--save-every-ep`, `--checkpoint-every`, `--restart`, `--overwrite` | As for the [slab](https://github.com/ComputationalPhysiology/simcardemsx/tree/main/examples/slab) |

## Output

Besides the files every application writes, `pv_loops.png` and `summary.json`, the
latter with the cycle's phases and whether every step converged. `post.py` also writes
tension statistics per cell type (`active_stats.csv`) and a pseudo-ECG (`ecg.csv`,
`ecg.png`). `post.py --media --media-dir media` writes the images above and `provenance.json`.

The run is not bit-reproducible across processes: compare runs to round-off.
