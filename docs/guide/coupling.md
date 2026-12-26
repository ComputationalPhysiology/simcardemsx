---
title: Coupling schemes and backends
---

## The problem

The active tension depends on the fibre stretch $\lambda$ and its rate $\dot\lambda$,
and the stretch depends on the tension through the mechanics. Each mechanics step has
to resolve that loop somehow.

The obvious way is to take turns. Step the contraction model with the stretch of the
last step, then solve mechanics with the resulting tension held fixed. Regazzoni and
Quarteroni (2021) showed that this *segregated* scheme has an amplification factor that
tends to $-K_a/K_p$ as $\Delta t \to 0$, where $K_a = \partial T_a/\partial \lambda$ is the
active stiffness and $K_p$ the passive one. Once $K_a > K_p$, which happens in soft,
contracting tissue, the scheme is not convergent: it oscillates from one step to the
next, and a smaller time step makes it worse. The oscillation is easy to mistake for a
Newton tolerance problem or a mesh problem.

[The 0D coupling tutorial](../tutorials/02_coupling_schemes_0d.ipynb) shows this in 0D,
[the single-element tutorial](../tutorials/03_single_element.ipynb) on a finite element,
and [the scheme comparison](../applications/scheme-comparison.md) measures how each scheme
converges.

## The three schemes

| Scheme | What the mechanics solve sees | Converges |
| --- | --- | --- |
| **monolithic** | $T_a$ stepped from the last accepted states with $\lambda(\mathbf{u})$ and $(\lambda(\mathbf{u}) - \lambda_n)/\Delta t$ of the current Newton iterate | yes |
| **stabilized** | $T_a$ stepped with the frozen $\lambda_n$, plus $K_a\,(\lambda(\mathbf{u}) - \lambda_n)$ | yes, first order |
| **segregated** | $T_a$ stepped with the frozen $\lambda_n$, held fixed | no, once $K_a > K_p$ |

The stabilization term of the stabilized scheme is $\mathcal{O}(\Delta t)$, so the
scheme is consistent. It treats the crossbridges as the springs they are during the
solve.

## The backends

An activation backend is a `pulse.ActiveModel`, given to `pulse.CardiacModel` as its
`active`. It owns the contraction states, and its `S(C)` is the active stress. The
`SimulationController` drives any backend that implements the `CoupledBackend`
protocol of `simcardemsx.backends.base`:

| Member | Meaning |
| --- | --- |
| `missing`, `provides` | Name → index dictionaries, as in the generated modules |
| `inputs`, `outputs` | Functions written by the transfer plan before the step, and read after it |
| `quadrature_degree`, `space` | Where the states live |
| `active_tension` | $T_a$ averaged onto P1, in kPa |
| `begin_step(t_n, dt)` | Start a step (times in ms) |
| `post_solve()` | Accept the converged step |

### `GeneratedActivation`

The contraction half of the `.ode` file, generated as UFL. `scheme=` picks
`"monolithic"` (the default), `"stabilized"` or `"segregated"`.

Under `monolithic` the generalized Rush-Larsen step of the whole contraction model sits
inside the stress, as a UFL function of the displacement, so Newton differentiates
through all of it. This works for whatever the `mechanics` component contains, with
nothing ported by hand. Under `stabilized`, $K_a$ is the UFL derivative of the stepped
tension with respect to the step's end stretch. It includes the $1/\Delta t$ of the
rate, as in Regazzoni & Quarteroni's Eq. (44).

```python
backend = GeneratedActivation(
    modules.mechanics,  # from load_ode_modules
    mesh,  # the mechanics mesh
    f0,  # fibre direction
    quadrature_degree=4,  # must be the mechanics form's
    scheme="monolithic",
    parameters={"Tref": 360.0},  # override any parameter of the component
)
```

Besides `inputs` and `outputs`, it exposes `lmbda_prev` (the stretch of the last
accepted step), `tension_kPa` and `stiffness_kPa` ($T_a$ and $K_a$ at the quadrature
points, in kPa), and `reset_stretch()`, which takes the current displacement as the
rest state when a simulation starts from a deformed configuration.

### `CrossbridgeSegregated`

A NumPy contraction model from the
[crossbridge](https://github.com/ComputationalPhysiology/crossbridge) package (`Land2017`,
`RDQ18`, `RDQ20MF` or `Lewalle2024`), on the Ca$_i$ split. A NumPy model cannot be
evaluated inside Newton, so this backend is segregated, and stabilized by default.

```python
backend = CrossbridgeSegregated(f0, mesh, "RDQ20MF", quadrature_degree=4, SL_ref=2.0)
```

`begin_step` advances a copy of the model, and `post_solve` commits it, so a failed
step leaves the model untouched. `RDQ18` has no reference sarcomere length of its own,
so it needs `SL_ref`.

### `ZetaSplitUFL` (deprecated)

The hand-ported Land model of the zeta split. It is kept for code that still imports
it. Use `GeneratedActivation` with the zeta split instead.

## Calcium across the Ca$_i$ split

On the Ca$_i$ split, calcium crosses between the two halves: troponin binds it on the
contraction side, and EP takes the same amount out of the cytosol through `J_TRPN`. For
the split to conserve calcium, the two must be the same amount, step by step.

`GeneratedActivation` therefore sends EP the module's `missing_values_increment`
(gotranx ≥ 2.13.0, `simcardemsx.ode_model.FLUX_EXCHANGE`) and not its `missing_values`.
An output that is a multiple of a state's derivative, such as
`J_TRPN = trpnmax·dCaTrpn_dt`, is sent as the change of that state over the mechanics step
divided by $\Delta t$, so EP removes exactly the calcium the step bound. A step of length 0
binds nothing and sends 0. Every other output, such as the zeta split's `Zetas` and
`Zetaw`, is evaluated at the new states, as before.

`missing_values` evaluated `J_TRPN` at the end of the step instead, from the new troponin
state and that step's `cai`, while the contraction side moved troponin by its own cell
step, which is exponential for troponin's equation. The difference was
$\mathcal{O}(\Delta t)$ per step with the same sign every beat, so the split created
calcium. For one isometric cell of `ToRORd_dynCl_endo_caisplit.ode`, at an EP step of
0.05 ms and a cycle length of 1000 ms, after 10 beats:

| Mechanics $\Delta t$ (ms) | Bound minus sent, `missing_values` (mM) | SR calcium against the unsplit model | Bound minus sent, increment (mM) | SR calcium against the unsplit model |
| --- | --- | --- | --- | --- |
| 0.25 | $3.0 \times 10^{-4}$ | $+0.12\,\%$ | $-2.7 \times 10^{-5}$ | $-0.0005\,\%$ |
| 1 | $1.3 \times 10^{-3}$ | $+0.51\,\%$ | $-1.1 \times 10^{-4}$ | $-0.002\,\%$ |
| 2 | $2.9 \times 10^{-3}$ | $+1.1\,\%$ | $-2.2 \times 10^{-4}$ | $-0.005\,\%$ |

With `missing_values` the difference grew about linearly with the number of beats. With
the increment it is constant from the first beat on and proportional to $\Delta t$: EP
is stepped before the contraction side, so it receives each step's calcium one mechanics
step late, and nothing accumulates. The numbers were measured with
`conservative_rush_larsen_2` EP, the default.

`CrossbridgeSegregated` takes `J_TRPN` from crossbridge's own model, evaluated at the end
of the step, so it still has the drift of the `missing_values` column, though it has not
been measured.

## Dynamic problems

`pulse.DynamicProblem` evaluates the stress at the generalized-$\alpha$ point between the
old and new displacement. For a contraction model stepped over the time step this would
blend two stretches and underestimate the stretch rate. Both evaluations converge to the
same solution as the time step shrinks, but at the generalized-$\alpha$ point the error in the
active tension is several times larger at practical time steps (6.5 times at 2 ms on one
element). All three backends therefore set
`evaluate_at_end_of_step = True`, and pulse evaluates their active stress at the true
end-of-step displacement.

## Reference

F. Regazzoni and A. Quarteroni. An oscillation-free fully staggered algorithm for
velocity-dependent active models of cardiac mechanics. *Comput. Methods Appl. Mech.
Eng.* 373, 113506 (2021).
