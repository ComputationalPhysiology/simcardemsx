"""The pulled-back conductivity on a pre-stretched slab (spec 6.2).

Run A solves the monodomain equation on the reference box with
:class:`PulledBackConductivity` and ``u = (F - I) X``. Run B solves it on the box
mapped by ``F`` (``x -> F x``) with the reference ``M`` and no conductivity object, with
chi / J and the stimulus amplitude / J so that its diffusion ``J sigma / chi`` and its
stimulus current match Run A's. The two are the same equation, so every node must
activate at the same time.
"""

import time

from mpi4py import MPI

import beat
import dolfinx
import numpy as np
import pytest

from simcardemsx.conductivity import PulledBackConductivity
from simcardemsx.ode_model import EP_SCHEME

pytestmark = [
    pytest.mark.slow,
    # Run A and Run B build their meshes by separate calls (and the nested case refines
    # twice), which number cells and vertices alike only in serial.
    pytest.mark.skipif(MPI.COMM_WORLD.size > 1, reason="serial only"),
]

UREG = beat.units.ureg
DT = 0.05
T_END = 20.0
CHI, C_M = 140.0, 0.01  # 1/mm, uF/mm^2
SIGMA = {"g_il": 0.17, "g_it": 0.019, "g_el": 0.62, "g_et": 0.24}  # S/m
AMPLITUDE = 50_000.0  # uA/cm^3
STIM_MARKER = 1
STIM_X_MAX = 0.5  # mm (0.2 mm is too small a source: it never excites the tissue)

F_FIBRE = np.diag([1.2, 1.2**-0.5, 1.2**-0.5])
F_COMPRESS = np.diag([1.1, 1.0, 1.0])
F_SHEAR = np.eye(3) + 0.3 * np.outer([1, 0, 0], [0, 1, 0])
STRETCHES = {"isochoric": F_FIBRE, "J1.1": F_COMPRESS, "shear": F_SHEAR}

#: (petsc options kind, tolerance in ms)
SOLVERS = {"lu": (True, 1e-9), "cg_amg": (False, 1e-3)}


def _box():
    return dolfinx.mesh.create_box(
        MPI.COMM_WORLD,
        [np.array([0.0, 0.0, 0.0]), np.array([2.0, 1.0, 0.5])],
        [20, 10, 5],
        dolfinx.mesh.CellType.tetrahedron,
    )


def _refined_box():
    coarse = _box()
    coarse.topology.create_entities(1)
    fine, _, _ = dolfinx.mesh.refine(coarse, option=dolfinx.mesh.RefinementOption.parent_cell)
    return fine


def _stimulus_tags(mesh):
    """Cells whose vertices all have X <= STIM_X_MAX, tagged STIM_MARKER."""
    tdim = mesh.topology.dim
    ncells = mesh.topology.index_map(tdim).size_local
    geom_x = mesh.geometry.x
    cells = mesh.geometry.dofmap[:ncells, :]
    chosen = np.flatnonzero(np.all(geom_x[cells, 0] <= STIM_X_MAX + 1e-12, axis=1))
    assert mesh.comm.allreduce(chosen.size) > 0
    return chosen.astype(np.int32)


def _meshtags(mesh, cells):
    tdim = mesh.topology.dim
    return dolfinx.mesh.meshtags(
        mesh,
        tdim,
        np.sort(cells),
        np.full(cells.size, STIM_MARKER, dtype=np.int32),
    )


def _build(mesh, cells, conductivity, chi, amplitude, direct, modules):
    """EP alone on ``mesh``: the conductivity object (or None), the solver, the PDE."""
    ep, mech = modules.ep, modules.mechanics
    a = np.pi / 6  # a fibre off the axes, so a diagonal F still mixes M's off-diagonals
    f0 = dolfinx.fem.Constant(mesh, np.array([np.cos(a), np.sin(a), 0.0]))
    M = beat.conductivities.define_conductivity_tensor(
        chi=chi * UREG("mm**-1"),
        f0=f0,
        **{k: v * UREG("S/m") for k, v in SIGMA.items()},
    )
    if conductivity is not None:
        pc = conductivity(mesh, M)
        M = pc.M
    else:
        pc = None
    clock = dolfinx.fem.Constant(mesh, 0.0)
    I_s = beat.stimulation.define_stimulus(
        mesh=mesh,
        chi=chi * UREG("mm**-1"),
        time=clock,
        subdomain_data=_meshtags(mesh, cells),
        marker=STIM_MARKER,
        mesh_unit="mm",
        amplitude=amplitude * UREG("uA/cm**3"),
    )
    params = None
    if direct:
        params = {
            "petsc_options": beat.base_model.BaseModel.default_parameters("direct")[
                "petsc_options"
            ],
        }
    pde = beat.MonodomainModel(
        time=clock,
        mesh=mesh,
        M=M,
        I_s=I_s,
        C_m=C_M,
        params=params,
    )
    V = dolfinx.fem.functionspace(mesh, ("P", 1))
    v_ode = dolfinx.fem.Function(V)
    n = v_ode.x.array.size
    states = np.tile(ep.init_state_values()[:, None], (1, n))
    p = ep.init_parameter_values(i_Stim_Amplitude=0.0)
    parameters = np.tile(p[:, None], (1, n))
    missing = ep.missing
    miss = np.zeros((len(missing), n))
    for name, i in missing.items():
        if name in mech.state:
            value = mech.init_state_values()[mech.state_index(name)]
        else:
            value = mech.init_parameter_values()[mech.parameter_index(name)]
        miss[i, :] = value
    ode = beat.odesolver.DolfinODESolver(
        v_ode=v_ode,
        v_pde=pde.state,
        init_states=states,
        parameters=parameters,
        fun=getattr(ep, EP_SCHEME),
        num_states=states.shape[0],
        v_index=ep.state_index("v"),
        missing_variables=miss if missing else None,
        num_missing_variables=len(missing),
    )
    if direct:
        ksp = pde._solver.solver
        assert (ksp.getType(), ksp.getPC().getType()) == ("preonly", "lu")
    solver = beat.SplittingSolver(pde=pde, ode=ode, splitting="strang")
    return pc, solver, pde, clock


def _run(mesh, cells, conductivity, chi, amplitude, direct, modules, u=None):
    pc, solver, pde, _ = _build(
        mesh,
        cells,
        conductivity,
        chi,
        amplitude,
        direct,
        modules,
    )
    if pc is not None and u is not None:
        pc.bind(u, pde)
        pc.update()
    steps = int(round(T_END / DT))
    prev = pde.state.x.array.copy()
    t_act = np.full(prev.shape, np.nan)
    for k in range(steps):
        solver.step((k * DT, (k + 1) * DT))
        cur = pde.state.x.array.copy()
        crossed = np.isnan(t_act) & (prev < 0.0) & (cur >= 0.0)
        frac = -prev[crossed] / (cur[crossed] - prev[crossed])
        t_act[crossed] = (k + frac) * DT
        prev = cur
    return t_act


def _u(coarse, F):
    V = dolfinx.fem.functionspace(coarse, ("Lagrange", 2, (3,)))
    u = dolfinx.fem.Function(V)
    u.interpolate(lambda x: (F - np.eye(3)) @ x)
    return u


def _gate(F, direct, modules, nested=False, reference_M=False):
    coarse = _box()
    ref = _refined_box() if nested else coarse
    cells = _stimulus_tags(ref)
    J = float(np.linalg.det(F))
    u = _u(coarse, F)
    t0 = time.perf_counter()
    conductivity = None if reference_M else PulledBackConductivity
    tA = _run(ref, cells, conductivity, CHI, AMPLITUDE, direct, modules, u=u)
    mapped = _refined_box() if nested else _box()
    mapped.geometry.x[:] = mapped.geometry.x @ F.T
    tB = _run(mapped, cells, None, CHI / J, AMPLITUDE / J, direct, modules)
    wall = time.perf_counter() - t0
    assert np.all(np.isfinite(tB)), "Run B left nodes unactivated"
    assert np.all(np.isfinite(tA)), "Run A left nodes unactivated"
    diff = float(np.max(np.abs(tA - tB)))
    print(f"max |tA - tB| = {diff:.3e} ms, {wall:.1f} s")
    return diff


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("name", STRETCHES)
def test_pre_stretched_slab(split_modules, name, solver):
    direct, tol = SOLVERS[solver]
    diff = _gate(STRETCHES[name], direct, split_modules["zetasplit"])
    assert diff < tol


def test_nested_ep_mesh(split_modules):
    # Run A's and Run B's refined boxes come from two calls of refine, which number
    # their vertices alike in serial (the module is skipped under MPI).
    diff = _gate(F_SHEAR, True, split_modules["zetasplit"], nested=True)
    assert diff < 1e-9


def test_reference_conductivity_fails_the_gate(split_modules):
    diff = _gate(F_SHEAR, True, split_modules["zetasplit"], reference_M=True)
    assert diff > 1e-2
