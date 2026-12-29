# A beating biventricular heart in a closed-loop circulation

[`main.py`](https://github.com/ComputationalPhysiology/simcardemsx/blob/main/examples/circulation_biv/main.py) runs one heart beat of a biventricular (BiV) geometry. EP drives
the contraction, and the two ventricles are closed by Regazzoni's 0D circulation
(Regazzoni et al., 2022). The circulation is solved in the same Newton system as the
displacement, so blood goes round the loop and the total volume is conserved.

It is pulse's `demo/time_dependent/monolithic_3d0d_biv.py`, with the prescribed
tension replaced by simcardemsx's EP-driven activation. The user guide explains its
[composed cell model](https://computationalphysiology.github.io/simcardemsx/models/), its [EP on a mesh of its own](https://computationalphysiology.github.io/simcardemsx/ep/),
and the [closed loop and the prestressing](https://computationalphysiology.github.io/simcardemsx/mechanics/).

## Results

![One beat: the potential on the EP mesh beside the displacement on the mechanics mesh](media/biv_clip.gif)

The heart is cut along the long axis and the two halves are shown side by side, both seen
along the cut's normal. The left half is the transmembrane potential on the fine EP mesh.
The right half is the mechanics mesh, coloured by the size of the displacement from the
unloaded state and turned half a revolution about the vertical axis. A sparse grey outline
of the rest shape sits behind each half. A frame is drawn every 10 ms.

One 1000 ms beat of the default run (`--ep durrer`, `--ep-refine 2`, `--tref 3`), computed
locally on commit `f273df4` with pulse 0.14.0 and beat 0.17.2 (a clean tree;
`media/provenance.json` records it and the drawing's) with `--ep-threads 4`, not by CI. EP
sees the deformation through the pulled-back conductivity, and its PDE is solved with CG and
AMG. The command was

```bash
cd examples/circulation_biv
python3 main.py --ep-threads 4 --outdir output/showcase
python3 post.py --output-dir output/showcase --media --media-dir media
```

- It reached `t_end` and Newton converged at every one of the 500 steps (2 to 5
  iterations, mean 2.3).
- Durrer activation takes 85.7 ms to cover the EP mesh, with a median activation time of
  42.3 ms (`post.py` measures both from the saved `v`). The QRS of the pseudo-ECG lasts
  79 ms, against the 100 ms Wang et al. (2021) report for these conduction settings.
- LV: end-diastolic volume 125.9 mL, end-systolic 58.5 mL, a volume range of 67.5 mL
  (54 % of the end-diastolic volume), peak pressure 108.7 mmHg at 212 ms. The aortic
  valve is open from 84 to 242 ms and 65.3 mL is ejected. The largest `p_LV - p_AR_SYS`
  is 4.99 mmHg.
- RV: 108.9 mL, 52.6 mL, a range of 56.3 mL (52 %), peak 25.1 mmHg at 126 ms. The
  pulmonary valve is open from 84 to 230 ms and 52.7 mL is ejected. The largest margin is
  5.1 mmHg.
- The total blood volume is conserved to a relative drift of at most 1.2e-11.
- The mean active tension peaks at 84 kPa and is 0.05 kPa at rest.
- EP mesh: 28 629 nodes and 139 904 cells, with a mean edge length of 2.39 mm, against
  the mechanics mesh's 709 nodes. The calibrated orthotropic conductivities
  (`summary.json`'s `ep_mesh`) give a plane wave 0.669 mm/ms along the fibres, 0.294
  along the sheets and 0.171 along the sheet normal on the calibration slab, against
  targets of 0.67, 0.30 and 0.17 (the velocities on the BiV itself are not measured; see
  the set-up).
- The run took 1802 s on one process with four threads in the cell step: 353 s of set-up
  (it computed the steady states and the calibration, which later runs read from the cache),
  315 s in the cell models, 312 s in the monodomain PDE (with the conductivity's update,
  which reassembles the PDE matrix every mechanics step) and 594 s in the mechanics
  (`timings.json`). Other runs shared the machine.

![Pressure-volume loops, pressures, volumes and tension](media/biv_pv_loops.png)

![Pseudo-ECG](media/biv_ecg.png)

![What crosses between EP and mechanics](media/biv_transfer.png)

![The unloaded and end-diastolic surfaces](media/biv_unloading.png)

The unloaded volumes are 79.9 mL (LV) and 78.2 mL (RV). The end-diastolic volumes are
123.5 and 97.4 mL, at the end-diastolic pressures of the circuit, 17.51 and 4.54 mmHg.
Inflating the unloaded mesh back to those volumes takes 15.20 and 4.31 mmHg, and the
inflated surface is up to 0.24 mm from the end-diastolic one (`unloading` in
`post/summary.json`, and the last figure). The run starts from the inflated state, and
the figure shows the difference.

The cavity volumes are pulse's: each endocardium is closed by a flat lid over its opening
at the base (pulse 0.12 and later), so the volumes do not depend on where the origin is,
and with the base held in its plane the cavity load is a pure pressure. The prestress
takes the fibres as the end-diastolic mesh's and pulls them back itself (pulse 0.13.1),
and the run maps them to the unloaded mesh the same way, before it moves the mesh.

What remains of the gap is the P2 displacement on the linear mesh. The prestress solves
for a P2 displacement, so the unloaded reference it describes has slightly curved edges,
and moving the linear mesh by it keeps only its values at the vertices. pulse measured
the effect on this mesh (with `a_f = 0`, against 17.07 mmHg): the LV took 14.78 mmHg and
the surface was 0.24 mm off; refined once, 16.36 mmHg and 0.07 mm; as a degree-2 mesh, the
round trip closed (17.068 mmHg). It falls as h². This example keeps the linear mesh: the
EP mesh is refined from the mechanics mesh, and dolfinx cannot refine a degree-2 one.

Until pulse 0.12 the cavity volumes were measured from the origin, which the base plane
misses by 26.5 mm. The earlier showcase run (commit `fda2682`, pulse 0.11.1) therefore
reported volumes 15 to 22 mL below these, a cavity load with a spurious part on the base
rim, and a re-inflation error of 4.72 mm.

### The choice of `Tref`

The default `--tref` is 3, physcardems' eLife scale. Both ventricles eject with it in the
first beat under Durrer activation, and their outflow valves open with a margin
(`outflow_margin_mmHg`, the largest `p - p_out`) of about 5 mmHg: 4.99 mmHg (LV) and
5.15 mmHg (RV) in the run above.

The value was chosen from a sweep, as the smallest of 3 to 6 with a margin of at least
5 mmHg in both ventricles. Four runs of 500 ms were made on commit `081336d` with the
defaults and pulse 0.13.1. The runs ran at the same time, so their wall times are inflated
by contention and left out. The sweep was not repeated after the later changes (the
pulled-back conductivity, the current cell scheme and the corrected Durrer direction), with
which the LV's margin at 3 is 4.99 instead of 5.19 mmHg.

| `--tref` | LV margin (mmHg) | RV margin (mmHg) | LV peak (mmHg) | RV peak (mmHg) |
| --- | --- | --- | --- | --- |
| **3** | **5.187** | **5.423** | **110.2** | **25.4** |
| 4 | 5.917 | 5.958 | 114.3 | 26.0 |
| 5 | 6.446 | 6.336 | 116.7 | 26.4 |
| 6 | 6.848 | 6.624 | 118.3 | 26.7 |

Both ventricles eject under all four. The earlier sweep, under pulse 0.11.1's cavity
volumes about the origin, chose 4: there 3 missed the margin by a hair in the LV
(4.999 mmHg) and by 0.24 mmHg in the RV (4.756).

## The set-up

1. **Geometry**: the mean shape of the UK Biobank atlas at end diastole, clipped at the
   valve plane, in metres, with rule-based (LDRB) fibres.
2. **Circulation**: Regazzoni's circuit runs alone to a limit cycle from the mesh's
   volumes, which gives the end-diastolic pressures.
3. **Unloading**: the mesh is prestressed to those pressures to recover its unloaded
   reference, then inflated back to the end-diastolic volumes.
4. **EP mesh**: the unloaded mechanics mesh refined `--ep-refine` times (default 2). The
   two meshes are nested, so the transfer between them is exact. It carries LDRB fibres
   (one unit vector per cell) and ToR-ORd's endo, mid and epi layers, and is cached in
   `meshes/ukb_mean_ed_clipped/ep_r<n>/`. `--ep-refine 0` runs EP on the mechanics mesh.
5. **Cells**: ToR-ORd + Land, composed from odezoo and split at the zeta states, as the
   slab's default (`examples/odefiles/composed.py`). Every node starts from the steady
   state of its cell type, paced for 200 beats at 1000 ms with the unsplit model (cached
   under `meshes/ukb_mean_ed_clipped/cache/`).
6. **Conductivities**: orthotropic, calibrated so that a plane wave travels at 0.67 mm/ms
   along the fibres, 0.30 along the sheets and 0.17 along the sheet normal, to 2 %, the
   velocities of Wang et al. (2021, Europace 23:i143), who use the same cell model. The
   calibration slab has the EP mesh's mean edge length (2.39 mm; its cubes are 1.95 mm, as
   their diagonals lengthen the mean edge), since at this resolution the velocity depends
   strongly on the mesh size. The inputs and the result are in
   `ep_r<n>/calibration.json`.
7. **Activation**: Durrer's endocardial sequence (beat's `EndocardialActivation`, with its
   root sites, a height of 0.85, and the endocardial velocity of Wang et al. (2021),
   0.895 mm/ms, which they calibrated to a QRS of 100 ms), stimulating the
   monodomain PDE once per beat. The anterior direction of beat's heart frame points at
   the centroid of the pulmonary valve (`PV_ED.stl`). `--ep synchronous`, `re+` and `re-`
   are the alternatives, below.
8. **The coupled run**: beat's monodomain on the EP mesh, `GeneratedActivation` for the
   contraction on the mechanics mesh, and a `pulse.DynamicProblem` whose cavities are
   coupled to the circuit. `CirculationClock` keeps the circuit's clock, in seconds, in
   step with the controller's, in milliseconds. Mechanics steps are 2 ms and EP steps
   0.05 ms, at a heart rate of 1 Hz.

**The compiled EP step.** The cell step takes most of EP's time on 28 629 nodes, so by
default it is beat's compiled C (`--ep-backend c`, `ode_model.compile_ep_scheme`), with
`--ep-threads` OpenMP threads. Over 4 ms of EP cell steps at `--ep-refine 2`, the numpy
step took 13.2 s, the C step 3.77 s and the C step with four threads 1.05 s. The two
agree to round-off (1.7e-13 relative over a 400 ms action potential), and the points are
independent, so the result is bit-identical for every thread count. Neither option is
physics: a restart may change either. One that changes the backend agrees with the
uninterrupted run at round-off, not bit for bit. The steady states and the calibration
stay on numpy, since the first is compiled by numba and the second's slab has about 200
nodes.

**The consistent mass.** The monodomain model keeps beat's consistent mass matrix. With
the numpy cell step the PDE is about 3 % of EP's time (5 against 167 ms per step in a
probe), so lumping it would gain little, and it would move the calibrated velocities,
which are measured under the consistent mass. With the C step on four threads the PDE is
a larger share: in the showcase run it took 312 s against 315 s in the cell models, half
of EP's time, since the pulled-back conductivity reassembles the PDE matrix every
mechanics step. `v` undershoots ahead of the wave front, and on a mesh this coarse
the consistent mass is the likely cause. In this run the lowest `v` over the EP nodes,
over the first 100 ms, is -113.4 mV at 73 ms, against a resting potential of about
-89.8 mV (from -89.89 to -89.58 mV over the nodes): 24 mV below rest.

**What is checked.** `post.py` draws what crosses (`biv_transfer.png`: `S` on the EP mesh
beside what the backend received, and the stretch EP holds beside the mechanics'), and
`log.csv` holds each crossing's volume mean on both meshes. In this run the means of what
crosses back, `Zs`, `Zw` and λ, agree on the two meshes to 9.5e-14, 9.3e-14 and 1.2e-13 of
their peak: the average onto the mechanics mesh keeps the integral, and the interpolation
onto the nested EP mesh is exact. The means of what crosses forward, `S` and `W`, agree to
0.59 % and 0.52 % of their peak, since the forward transfer samples the field at the
mechanics' quadrature points. The unloading is checked by the re-inflation error above
(`biv_unloading.png`).

**Known inconsistencies.** EP's fibres are LDRB on the EP mesh. The mechanics' are LDRB on
the end-diastolic mesh, pulled back to the unloaded one by the unloading, so they differ
slightly. The pseudo-ECG is on an arbitrary scale (`beat.ECGRecovery` with `M = sigma /
chi` gives a potential divided by about `chi * C_m`), and its electrodes are schematic and
torso-free: they are placed in beat's heart frame, the precordial leads on an arc 10 to
12 cm from the long axis and the limb leads 40 cm away (`ELECTRODES` in `post.py`), in an
infinite homogeneous medium, with no motion. They move no result.

## Running

Generating the mesh needs `ukb-atlas`, `fenicsx-ldrb` and pyvista, which come with the
`demo` extra, and building the EP mesh needs `fenicsx-ldrb`. ldrb needs numba 0.68 or
later, which accepts numpy 2.5; an older numba makes the install downgrade numpy. The
first run also fetches the cell models from odezoo, so it needs network access and
beat 0.16 or later. A run from the caches needs none of these.

```bash
cd examples/circulation_biv
python3 main.py                      # one beat, 1000 ms
python3 main.py --ep-threads 4       # the same, with four threads in the cell step
python3 main.py --t-end 20           # a quick check
python3 post.py --output-dir output
```

| Option | Meaning |
| --- | --- |
| `--t-end` | End time, in ms (default 1000) |
| `--tref` | Scale on Land's reference tension of 120 kPa (default 3) |
| `--scheme`, `--dt-mech` | Coupling scheme and mechanics time step |
| `--ep` | `durrer` (default), `synchronous`, `re+` or `re-`: see below. Physics |
| `--ep-refine` | How many times the unloaded mechanics mesh is refined into EP's (default 2). Physics |
| `--ep-backend`, `--ep-threads` | The EP cell step: `c` (default) or `numpy`, and the OpenMP threads of the C step. Not physics |
| `--outdir` | Where the results go (default `output/`) |
| `--save-every`, `--save-every-ep`, `--checkpoint-every`, `--restart`, `--overwrite` | As for the [slab](https://github.com/ComputationalPhysiology/simcardemsx/tree/main/examples/slab) |

The mesh, the circulation's operating point and the prestress are cached in
`meshes/ukb_mean_ed_clipped/`, and each EP mesh with its calibration in `ep_r<n>/` there.
Delete that folder after changing the mesh resolution. The operating point records the
fingerprint of what it was computed from (`cache/operating_point.json`: the volumes, the
mesh's coordinates as solved on, the heart rate, the material, the boundary conditions, how pulse unloads, ...), and a run
computes it again when they change, a cache from pulse 0.11.1 included. The EP mesh
records its LDRB angles and layer sizes, and a run refuses a cached one built with other
ones, or one that is not nested in the unloaded mechanics mesh, naming the folder: delete
`ep_r<n>/` after changing the LDRB angles, the layer sizes or the unloaded mesh (a new
prestress, say). The calibration needs no deleting: it is recomputed when its inputs
change (the cell model, the steady state, the mesh size or the targets), and every
`--tref` shares it, since EP does not read Land's `Tref`.

## The other activations

`--ep synchronous` fires ToR-ORd's own stimulus at every point at t = 0, once per beat.

`--ep re+` and `--ep re-` replace the stimulus by reaction-eikonal EP (beat's
`FootCurrentODESolver`). An eikonal solve on the EP mesh gives each point's activation
time from the whole LV and RV endocardium at t = 0, as in Petras et al. (2023), along the
EP mesh's own fibres, and the cells are driven by a foot current at that time, again every
beat (`period`, the beat's 1000 ms). `re+` keeps the monodomain PDE and `re-` drops it.
The conduction velocities along the fibre, sheet and normal directions are CV_F, 2 CV_F / 3
and CV_F / 3. CV_F was tuned on the mechanics mesh before the EP mesh existed (`CV_F` in
`main.py` records how), so read the activation span these modes give from `summary.json`,
not from the tuning.

The choice, the velocities, the sources and the foot are in the physics hash, so a
restart must use the same `--ep`. Every checkpoint written before the EP mesh, the
composed cell model and the Durrer activation existed is refused: the physics hash
changed. Cell conductivities and the PDE are unused by `re-`.

## Output

Besides the files every application writes (`results.h5`, `log.csv`, checkpoints,
`run.json`), it writes `pv_loops.png`, with the pressure-volume loops and the
pressures, volumes and tension over time, `unloading.json` (a fresh run only) with the
unloaded and end-diastolic volumes and the re-inflation, and `summary.json`, which has
each ventricle's volume range, the intervals in which its outflow valve is open, the
volume ejected in each and the margin by which the valve opened (`outflow_margin_mmHg`),
the drift in total blood volume, the resting tension (`Ta_mean_rest_kPa`), and the EP mesh
and its calibration. `post.py` writes `post/summary.json`, which adds the activation span
and median and `unloading.json`'s numbers (`unloading`), and the pseudo-ECG, the EP
fields and the two figures. `post.py --media --media-dir media` writes the images above
and `provenance.json`. In `log.csv`'s row at t = 0, `S_mean_mech` and `W_mean_mech` are 0:
the first forward transfer comes after it.
