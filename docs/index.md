---
title: simcardemsx
---

Cardiac electro-mechanics in [FEniCSx](https://fenicsproject.org).

simcardemsx couples a model of cardiac electrophysiology (EP) to a model of tissue
mechanics, with the contraction of each cell in between. It connects two solvers:

- [fenicsx-beat](https://github.com/finsberg/fenicsx-beat) for EP (the monodomain model, or reaction-eikonal EP);
- [fenicsx-pulse](https://github.com/finsberg/fenicsx-pulse) for the mechanics, from a
  single element to a beating heart in a circulation model.

The cell model, EP and contraction alike, is a single
[gotranx](https://github.com/finsberg/gotranx) `.ode` file. simcardemsx splits it in two
and generates code for each half: NumPy for EP, and UFL for the contraction, so that the
contraction model can be stepped *inside* the mechanics Newton iteration. That removes
the instability the usual staggered coupling suffers from when the tissue is soft.

```{mermaid}
flowchart LR
    zoo["published models<br/>(odezoo) + glue"] -.->|"gotranx compose"| ode
    ode[".ode cell model<br/>EP + contraction"] -->|"split, generate"| ep["EP half<br/>NumPy or C"]
    ode -->|"split, generate"| ufl["contraction half<br/>UFL"]
    ep --> beat["beat: EP<br/>monodomain or reaction-eikonal<br/>on the EP mesh"]
    ufl --> backend["activation backend"]
    xb["crossbridge<br/>NumPy models"] --> backend
    beat <-->|"calcium, crossbridges, … ⇄ stretch, …"| backend
    backend --> pulse["pulse: mechanics<br/>static or dynamic<br/>on the mechanics mesh"]
    pulse <--> circ["0D circulation<br/>or cardiac cycle"]
```

A `SimulationController` takes the time steps: EP steps up to the next mechanics step,
what crosses is moved between the two meshes, and the mechanics is solved with the
contraction model inside its Newton iteration. [How simcardemsx works](guide/overview.md)
goes through it piece by piece.

![One beat of a biventricular heart in a closed-loop circulation](applications/media/biv_clip.gif)

One beat of a biventricular heart in a closed-loop circulation, cut along its long axis:
the membrane potential on a fine EP mesh (left) and the displacement on the mechanics mesh
(right), from the [BiV application](applications/circulation-biv.md).

## Where to start

::::{grid} 1 1 2 2

:::{card} Installation
:link: installation.md
Get DOLFINx and install simcardemsx.
:::

:::{card} Tutorials
:link: tutorials/01_cell_model.ipynb
From one cell to a coupled slab, reaction-eikonal EP, composing a cell model from parts, and checks against independent and exact solutions.
:::

:::{card} User guide
:link: guide/overview.md
How the pieces fit together, and the models behind them.
:::

:::{card} Applications
:link: applications/examples.md
Programs with a command line, checkpoints and restarts: a slab, a convergence study and two beating hearts.
:::

:::{card} API reference
:link: api/simcardemsx.md
Every module, class and function.
:::

::::

## Features

- One `.ode` file for the whole cell, written by hand or composed from published models
  with gotranx, and split anywhere between EP and contraction. Which variables cross
  between the two sides is read off the generated code, not configured by hand.
- Separate meshes and time steps for EP and mechanics, such as a fine EP mesh nested in a
  coarse mechanics mesh.
- EP from beat: the monodomain model or reaction-eikonal EP, activated by a stimulus, an
  eikonal solve or Durrer's endocardial sequence, with the cell model stepped in NumPy or
  in compiled C.
- Three coupling schemes: monolithic (the default), stabilized segregated, and the naive
  segregated scheme for comparison. The contraction model is the `.ode` file's own, or
  one of crossbridge's.
- Static and dynamic mechanics, prestressing to the unloaded state, closed-loop
  circulation and open-loop cardiac cycles, through pulse.
- Rollback of a failed time step, and checkpoints that a run continues from in a new
  process.

## Gallery

::::{grid} 1 1 2 2

:::{card} An electro-mechanical slab
:link: applications/slab.md
![A slab contracting under each of three splits of the cell model](applications/media/splits.gif)
ToR-ORd + Land composed from published models and split three ways, coloured by the
active tension.
:::

:::{card} A Rodero BiV through the cardiac cycle
:link: applications/rodero.md
![A Rodero biventricular heart through the cardiac cycle](applications/media/rodero_heart.gif)
A heart from a virtual cohort through the five phases of the cardiac cycle, with
reaction-eikonal activation.
:::

:::{card} Comparing the coupling schemes
:link: applications/scheme-comparison.md
![The error of each coupling scheme against the time step](applications/media/element_static-zetasplit_error_vs_dt.png)
On one soft element, the naive segregated scheme fails at every time step, while the
stabilized one converges at first order.
:::

:::{card} A BiV in a closed-loop circulation
:link: applications/circulation-biv.md
![Pressure-volume loops of both ventricles](applications/media/biv_pv_loops.png)
Pressure-volume loops of one beat, with the circuit's pressures, the volumes and the
tension in time.
:::

::::
