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
(`splitting="strang"`) and gotranx's second-order Rush-Larsen scheme for the cell step,
`simcardemsx.ode_model.EP_SCHEME`, so a step is `getattr(modules.ep, EP_SCHEME)`. The
[coupled slab tutorial](../tutorials/04_coupled_slab.ipynb) builds one from scratch.

The ODE step's space must be P1 or DG0. What crosses back from the mechanics is averaged
onto one of these two ([How simcardemsx works](overview.md)), and is written in place into
beat's `missing_variables` and `parameters`.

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
