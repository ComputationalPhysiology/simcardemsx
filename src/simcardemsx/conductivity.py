"""The monodomain conductivity pulled back to the reference configuration.

EP runs on a fixed mesh, the reference configuration, while the tissue deforms. Following
Regazzoni et al., *A cardiac electromechanical model coupled with a lumped-parameter model
for closed-loop blood circulation*, Part I (arXiv 2011.15040, Sec. 2.1 and Eq. 3), the
monodomain equation is written on the reference configuration, with the diffusion tensor
pulled back, ``J F^-1 M F^-T``, where ``F = I + grad(d)`` and ``J = det(F)``. ``M`` is
beat's tensor on the *reference* fibres, ``sigma_t I + (sigma_l - sigma_t) f0 (x) f0 +
(sigma_n - sigma_t) n0 (x) n0`` (Eq. 3: "we compute the pull-back of D_M in the reference
configuration"); the fibres are not pushed forward. ``J`` multiplies the diffusion term
only. As in Part II (arXiv 2011.15051, Eq. 2 and Sec. 3.1), the displacement ``d`` is
interpolated onto the EP mesh once per time step and ``F`` is built there.

``d`` is vector P1 on the EP mesh, whatever the mechanics' degree. UFL's estimated
quadrature degree of ``J F^-1 M F^-T`` is 13 with DG0 fibres and 15 with DG1 when ``d``
is P2, against 0 and 2 for the reference form, because ``inv(F)`` divides by ``det(F)``.
With P1 ``d``, ``F`` is constant in each cell.

That P1 ``d`` can fold a cell (``J <= 0``) where the mechanics' own displacement does not,
in a cell that a curved higher-order displacement distorts strongly. ``J F^-1 M F^-T`` is
``cof(F)^T M cof(F) / J``: it grows without bound as ``J`` falls to 0, and is negative
definite, anti-diffusion, for ``J < 0``, which blows ``v`` up. In ``rodero_05`` that
happened in a valve plug, not myocardium, at 304 ms (``J`` -0.0032 of the P1 ``d`` there,
while the P2 displacement's det F stayed above 0.52 everywhere). A ``mask`` therefore
limits the pull-back to where it is given (1) and keeps the reference ``M`` elsewhere (0).

:class:`ReferenceConductivity` keeps the reference ``M`` whatever the displacement, with the
same interface, so that the influence of the pull-back can be looked at by running the
same problem both ways.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import beat
import dolfinx
import ufl

from .interpolation import TransferOperator


class PulledBackConductivity:
    """``M`` pulled back by the mechanics displacement, as a UFL expression.

    Build it, pass ``M`` to the beat PDE, then :meth:`bind` it to the mechanics
    displacement and the PDE, and call :meth:`update` after each mechanics step.

    Parameters
    ----------
    ep_mesh
        The EP mesh.
    M
        The conductivity tensor on the reference configuration (or a scalar).
    mask
        Where to pull back: a scalar ``Function`` on ``ep_mesh``, 1 where ``M`` is pulled
        back and 0 where it is kept, such as a DG0 indicator of the myocardium, which
        keeps the reference ``M`` in tissue that is not myocardium (valve plugs). By
        default None: everywhere.

    Attributes
    ----------
    displacement
        Vector P1 ``Function`` on ``ep_mesh`` (``"ep_displacement"``), zero at first.
    reference
        The ``M`` given.
    mask
        The ``mask`` given.
    M
        ``J F^-1 M F^-T``, with ``F = I + grad(displacement)``; with a ``mask``,
        ``mask J F^-1 M F^-T + (1 - mask) M``.
    namespace
        ``"conductivity"``, the component's key in a checkpoint. It has no Functions:
        the displacement is rebuilt from the mechanics' ``u`` by :meth:`update`.
    """

    namespace = "conductivity"

    def __init__(
        self,
        ep_mesh: dolfinx.mesh.Mesh,
        M: ufl.core.expr.Expr | float,
        mask: dolfinx.fem.Function | None = None,
    ) -> None:
        """Raises ``ValueError`` if ``mask`` is not a scalar ``Function`` on ``ep_mesh``."""
        self.ep_mesh = ep_mesh
        gdim = ep_mesh.geometry.dim
        V = dolfinx.fem.functionspace(ep_mesh, ("Lagrange", 1, (gdim,)))
        self.displacement = dolfinx.fem.Function(V, name="ep_displacement")
        self.reference = M
        self.mask = mask
        F = ufl.Identity(gdim) + ufl.grad(self.displacement)
        invF = ufl.inv(F)
        pulled_back = ufl.det(F) * invF * M * invF.T
        self._operator: TransferOperator | None = None
        self._u: dolfinx.fem.Function | None = None
        self._pde: beat.base_model.BaseModel | None = None
        if mask is None:
            self.M = pulled_back
            return
        if mask.function_space.mesh is not ep_mesh:
            raise ValueError("The mask is not on the EP mesh this conductivity is built on")
        if tuple(mask.function_space.element.value_shape) != ():
            raise ValueError(
                f"The mask must be a scalar field, not shape "
                f"{tuple(mask.function_space.element.value_shape)}",
            )
        self.M = mask * pulled_back + (1 - mask) * M

    def bind(self, u: dolfinx.fem.Function, pde: beat.base_model.BaseModel) -> None:
        """Take the displacement from ``u`` and the PDE whose matrix to reassemble.

        May be called again, which rebinds.

        Raises
        ------
        ValueError
            If ``pde`` is not on ``ep_mesh``, or ``u`` is not a vector field with one
            component per geometric dimension.
        """
        if pde.mesh is not self.ep_mesh:
            raise ValueError("The PDE is not on the EP mesh this conductivity was built on")
        gdim = self.ep_mesh.geometry.dim
        if tuple(u.function_space.element.value_shape) != (gdim,):
            raise ValueError(
                f"u must be a vector field with {gdim} components, "
                f"not shape {tuple(u.function_space.element.value_shape)}",
            )
        self._operator = TransferOperator(u.function_space, self.displacement.function_space)
        self._u = u
        self._pde = pde

    def update(self) -> None:
        """Interpolate ``u`` onto the EP mesh, then reassemble the PDE's matrix.

        Raises
        ------
        RuntimeError
            Before :meth:`bind`.
        """
        if self._operator is None or self._u is None or self._pde is None:
            raise RuntimeError("bind(u, pde) must be called before update()")
        self._operator.interpolate(self._u, self.displacement)
        self._pde.update_matrix()

    def restart_functions(self) -> list[tuple[str, dolfinx.fem.Function]]:
        """No Functions: the displacement follows from the mechanics' ``u``."""
        return []

    def restart_metadata(self) -> dict[str, Any]:
        return {"kind": "pulled_back"}

    def load_restart(
        self,
        functions: Sequence[tuple[str, dolfinx.fem.Function]],
        metadata: Mapping[str, Any],
    ) -> None:
        """Raise ``ValueError`` for metadata of another kind; otherwise :meth:`update`.

        The mechanics' ``u`` is restored before this component, so the matrix is
        reassembled from it.
        """
        if metadata.get("kind") != "pulled_back":
            raise ValueError(
                f"Not a pulled-back conductivity's metadata (kind {metadata.get('kind')!r})",
            )
        self.update()


class ReferenceConductivity:
    """``M`` on the reference configuration, whatever the mechanics displacement.

    The interface of :class:`PulledBackConductivity`, for comparing against it: build
    it, pass ``M`` (the ``M`` given, unchanged) to the beat PDE, and pass the object to
    the controller as ``conductivity=``. :meth:`update` does nothing, so the PDE's
    matrix stays the one assembled from the reference ``M``, and EP does not see the
    deformation. This is what simcardemsx did before the pull-back.

    Parameters
    ----------
    ep_mesh
        The EP mesh.
    M
        The conductivity tensor on the reference configuration (or a scalar).

    Attributes
    ----------
    reference, M
        The ``M`` given.
    namespace
        ``"conductivity"``, as :class:`PulledBackConductivity`'s, so the two cannot be
        saved together, and a checkpoint of one is refused by the other (by the
        metadata's ``kind``).
    """

    namespace = "conductivity"

    def __init__(self, ep_mesh: dolfinx.mesh.Mesh, M: ufl.core.expr.Expr | float) -> None:
        self.ep_mesh = ep_mesh
        self.reference = M
        # Any, as PulledBackConductivity's M (a UFL product) is: beat annotates its M as
        # Coefficient | float, narrower than the expressions it takes.
        self.M: Any = M
        self._pde: beat.base_model.BaseModel | None = None

    def bind(self, u: dolfinx.fem.Function, pde: beat.base_model.BaseModel) -> None:
        """Check ``u`` and ``pde`` as :meth:`PulledBackConductivity.bind` does; ``u`` is
        not read after.

        Raises
        ------
        ValueError
            If ``pde`` is not on ``ep_mesh``, or ``u`` is not a vector field with one
            component per geometric dimension.
        """
        if pde.mesh is not self.ep_mesh:
            raise ValueError("The PDE is not on the EP mesh this conductivity was built on")
        gdim = self.ep_mesh.geometry.dim
        if tuple(u.function_space.element.value_shape) != (gdim,):
            raise ValueError(
                f"u must be a vector field with {gdim} components, "
                f"not shape {tuple(u.function_space.element.value_shape)}",
            )
        self._pde = pde

    def update(self) -> None:
        """Nothing: the reference ``M`` does not depend on the displacement.

        Raises
        ------
        RuntimeError
            Before :meth:`bind`, as :meth:`PulledBackConductivity.update` does.
        """
        if self._pde is None:
            raise RuntimeError("bind(u, pde) must be called before update()")

    def restart_functions(self) -> list[tuple[str, dolfinx.fem.Function]]:
        """No Functions: there is no state."""
        return []

    def restart_metadata(self) -> dict[str, Any]:
        return {"kind": "reference"}

    def load_restart(
        self,
        functions: Sequence[tuple[str, dolfinx.fem.Function]],
        metadata: Mapping[str, Any],
    ) -> None:
        """Raise ``ValueError`` for metadata of another kind (a pulled-back conductivity's
        included); otherwise nothing."""
        if metadata.get("kind") != "reference":
            raise ValueError(
                f"Not a reference conductivity's metadata (kind {metadata.get('kind')!r})",
            )


#: What :class:`~simcardemsx.controller.SimulationController` takes as ``conductivity=``.
Conductivity = PulledBackConductivity | ReferenceConductivity
