---
title: Electrophysiology
---

EP is [fenicsx-beat](https://github.com/finsberg/fenicsx-beat)'s. simcardemsx hands beat
the EP half of the cell model, and the controller reads from and writes to beat's arrays
of states and parameters. This page says which of beat's pieces the examples use, and how
they meet the rest of simcardemsx.

## The monodomain model

A `beat.SplittingSolver` alternates two steps. Its PDE step solves the monodomain model
for the membrane potential, and its ODE step, a `beat.odesolver.DolfinODESolver`, advances
the EP half of the cell model at every node. simcardemsx uses Strang splitting
(`splitting="strang"`) and gotranx's second-order conservative Rush-Larsen scheme for the
cell step, `simcardemsx.ode_model.EP_SCHEME` (`conservative_rush_larsen_2`, gotranx ≥
2.12.0), so a step is `getattr(modules.ep, EP_SCHEME)`. It is `rush_larsen_2` with each
Markov chain, such as ToR-ORd's IKr channel, rescaled after every step to the occupancy it
started with. `rush_larsen_2` alone does not conserve the occupancy: at a 0.05 ms step,
ToR-ORd's IKr chain sums to 0.78 after 200 beats and its APD90 drifts from 363 to 415 ms,
where the conservative scheme keeps the sum at 1 and the APD90 within 0.2 ms of a 0.001 ms
reference ([gotranx's scheme page](https://finsberg.github.io/gotranx/docs/schemes/conservative_rush_larsen.html)). The
[coupled slab tutorial](../tutorials/04_coupled_slab.ipynb) builds one from scratch.

The ODE step's space must be P1 or DG0. What crosses back from the mechanics is averaged
onto one of these two ([How simcardemsx works](overview.md)), and is written in place into
beat's `missing_variables` and `parameters`.

### The conductivity follows the deformation

EP runs on a fixed mesh, the reference configuration, while the tissue deforms. The PDE
therefore takes the conductivity pulled back to the reference configuration,

$$
\mathbf{M}_{\text{ref}} = J\,\mathbf{F}^{-1}\,\mathbf{M}\,\mathbf{F}^{-T},
\qquad \mathbf{F} = \mathbf{I} + \nabla\mathbf{d}, \qquad J = \det\mathbf{F},
$$

where $\mathbf{d}$ is the mechanics' displacement and $\mathbf{M}$ is beat's tensor on the
*reference* fibres. The fibres are not pushed forward, and $J$ multiplies the diffusion
term only. This is Regazzoni et al., *A cardiac electromechanical model coupled with a
lumped-parameter model for closed-loop blood circulation*, Part I
([arXiv 2011.15040](https://arxiv.org/abs/2011.15040)), Sec. 2.1 and Eq. 3, with the
displacement interpolated onto the EP mesh once per time step as in Part II
([arXiv 2011.15051](https://arxiv.org/abs/2011.15051), Eq. 2 and Sec. 3.1).

`simcardemsx.conductivity.PulledBackConductivity(ep_mesh, M)` holds the tensor as a UFL
expression of a displacement `Function` on the EP mesh, and its `M` goes to
`beat.MonodomainModel`. Pass the object to `SimulationController(..., conductivity=...)`.
The controller calls `update()` after each mechanics step, once the new displacement is
known. `update()` interpolates it onto the EP mesh (which need not match the mechanics
mesh) and has beat reassemble the PDE matrix (`update_matrix()`, beat 0.17.1). It is
required when the EP solver has a PDE and refused when it has none (R-E−). Code that
changes the displacement outside `step()` calls `controller.conductivity.update()` itself.

The P1 displacement can fold a cell (`J <= 0`) where the mechanics' own displacement does
not, in a cell that a curved higher-order displacement distorts strongly. The tensor,
`cof(F)ᵀ M cof(F) / J`, then grows without bound as `J` falls to 0 and is negative
definite below it, which blows up `v`. `PulledBackConductivity(ep_mesh, M, mask=...)`
pulls back only where a scalar field on the EP mesh is 1 and keeps the reference `M`
where it is 0. `rodero_05` passes its myocardium indicator, so its valve plugs, where a
cell folded at 304 ms, keep the reference conductivity.

To look at the influence of the pull-back, build a
`simcardemsx.conductivity.ReferenceConductivity(ep_mesh, M)` instead and pass it the same
way. Its `M` is the `M` given and its `update()` does nothing, so EP keeps the reference
conductivity whatever the deformation, as simcardemsx did before the pull-back. The slab
example takes `--conductivity reference` for it. The two share the checkpoint namespace
`conductivity`, and each refuses a checkpoint of the other.

The displacement is vector P1 on the EP mesh, whatever the degree of the mechanics. UFL's
estimated quadrature degree of the pulled-back form is 13 with DG0 fibres and 15 with DG1
when the displacement is P2, against 0 and 2 for the reference form, because the inverse of
$\mathbf{F}$ divides by its determinant. With P1 the gradient, and so $\mathbf{F}$, is
constant in each cell.

A slab run with the conductivity pulled back by a prescribed stretch activates at the same
times as the same equation on the stretched mesh, to about 3e-14 ms with a direct solver,
which is round-off. The stretched-mesh run uses χ/J and the stimulus amplitude divided by
J, because J multiplies only the diffusion term in the pulled-back equation. With the
reference conductivity instead, a sheared slab misses by 0.39 ms.

### The compiled cell step

On a large EP mesh the cell step takes most of EP's time.
`simcardemsx.ode_model.compile_ep_scheme(odefile, output_dir, modules.ep, threads=...)`
compiles the same step with beat's C backend, with OpenMP threads, and returns it as a
drop-in `fun` for `DolfinODESolver`. It agrees with the NumPy step to round-off (1.7e-13
relative over an action potential), and the result does not depend on the number of
threads. On the BiV's EP mesh of 28 629 nodes, 4 ms of cell steps took 13.2 s in NumPy,
3.77 s in C and 1.05 s in C on four threads.

## Reaction-eikonal EP

A fine monodomain mesh resolves the upstroke of the action potential, and that makes
whole hearts expensive. Reaction-eikonal (R-E) EP takes each point's activation time
$t_a$ from an eikonal solve instead, and drives the cells with a foot current from that
time on. beat's `FootCurrentODESolver` wraps the `DolfinODESolver`:

- **R-E+** keeps the monodomain PDE, without its stimulus;
- **R-E−** drops the PDE, so each node runs on its own.

`period=` fires the foot current again every beat. The controller accepts the wrapped
solver and reaches the `DolfinODESolver` inside it. The [reaction-eikonal
tutorial](../tutorials/07_reaction_eikonal_slab.ipynb) compares both against the
monodomain model on the Niederer slab, and the slab, the BiV and the Rodero heart run it
with `--ep re+` or `re-`.

## Activation

How the tissue is set off is up to the program:

- **a stimulus**: the monodomain model's (the slab's box), or the cell model's own
  (ToR-ORd's, at every node at once in the BiV's `--ep synchronous`, and at each node's
  measured activation time in the Rodero heart's `--ep lat-stimulus`);
- **an eikonal solve**, from chosen surfaces, for R-E;
- **Durrer's endocardial sequence**: beat's `EndocardialActivation`, from Durrer's root
  sites on the endocardium of both ventricles. The BiV uses it to stimulate the
  monodomain model once per beat, and the Rodero heart takes its activation times as
  R-E's $t_a$.

## Cell types

`DolfinODESolver`'s parameters can hold one column per node. The BiV and the Rodero heart
give every node its ToR-ORd cell type (endocardial, midmyocardial or epicardial), and
start each node from the steady state of its type.

## Meshes

EP and mechanics each have a mesh of their own, and the transfer plan moves what crosses
between them. The two meshes need not match. The BiV refines its unloaded mechanics mesh
twice into the EP mesh, so that the two are nested and the transfer between them keeps
the mean of what crosses back to round-off.

## The pseudo-ECG

The `post.py` of the BiV and of the Rodero heart compute a pseudo-ECG from the saved
membrane potential, with `beat.ECGRecovery`, at electrodes placed around the heart. Its
scale is arbitrary, since there is no torso.
