"""The BiV example's pyvista figures, drawn off screen: the transfer and unloading PNGs.

Imported lazily by ``post.py``, after :func:`demo_io.media_available` has said pyvista
and imageio are there. Each function takes grids (``pyvista.DataSet``) with their values
as point data, and draws them.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pyvista

#: The window of the PNGs, in pixels.
WINDOW = (900, 800)
SHADING: dict[str, Any] = {"ambient": 0.3, "diffuse": 0.7, "specular": 0.0}


def _camera(
    plotter: pyvista.Plotter,
    grid: pyvista.DataSet,
    direction: np.ndarray,
    view_up: Sequence[float],
    zoom_out: float = 1.0,
) -> None:
    lo, hi = np.array(grid.bounds[::2]), np.array(grid.bounds[1::2])
    centre, diagonal = (lo + hi) / 2, float(np.linalg.norm(hi - lo))
    direction = np.asarray(direction, dtype=float)
    direction = direction / np.linalg.norm(direction)
    plotter.camera_position = [
        tuple(centre + zoom_out * 1.1 * diagonal * direction),
        tuple(centre),
        tuple(float(v) for v in view_up),
    ]


def _clipped_surface(
    grid: pyvista.DataSet,
    normal: Sequence[float],
    origin: Sequence[float],
) -> pyvista.PolyData:
    """The surface of ``grid`` cut by the plane ``(normal, origin)``, whole cells kept
    (``crinkle``); the half the normal points to is removed, so a camera on that side
    looks at the cut face."""
    cut = grid.clip(
        normal=np.asarray(normal, dtype=float),
        origin=np.asarray(origin, dtype=float),
        invert=True,
        crinkle=True,
    )
    return cut.extract_surface(algorithm="dataset_surface")


def transfer_png(
    path: Path,
    panels: Sequence[tuple[str, pyvista.DataSet, str]],
    *,
    view_up: Sequence[float],
    normal: Sequence[float],
    origin: Sequence[float],
) -> Path:
    """Write a 2 x 2 PNG: the long-axis clipped surface of each of four ``panels``,
    ``(title, grid, scalar name)``, seen along ``normal`` with ``view_up`` up.

    The plane through ``origin`` with that ``normal`` removes the half the normal points
    to. Panels 0 and 1 share one colour range, and panels 2 and 3 another, each over
    both panels' values: the two sides of one crossing are comparable by colour.
    """
    if len(panels) != 4:
        raise ValueError(f"four panels are drawn, not {len(panels)}")
    surfaces = [_clipped_surface(grid, normal, origin) for _, grid, _ in panels]
    clims = []
    for pair in ((0, 1), (2, 3)):
        values = np.concatenate([np.asarray(surfaces[i][panels[i][2]]) for i in pair])
        clims.append((float(values.min()), float(values.max())))
    plotter = pyvista.Plotter(
        off_screen=True,
        shape=(2, 2),
        window_size=list(WINDOW),
        border=False,
        theme=pyvista.themes.DocumentTheme(),
    )
    try:
        for k, ((title, grid, name), surface) in enumerate(zip(panels, surfaces)):
            plotter.subplot(k // 2, k % 2)
            plotter.add_mesh(
                surface,
                scalars=name,
                clim=clims[k // 2],
                cmap="viridis",
                scalar_bar_args={
                    "title": name,
                    "vertical": False,
                    "position_x": 0.2,
                    "position_y": 0.03,
                    "width": 0.6,
                    "height": 0.06,
                    "n_labels": 3,
                    "fmt": "%.3g",
                    "title_font_size": 11,
                    "label_font_size": 10,
                },
                **SHADING,
            )
            plotter.add_text(title, font_size=9)
            _camera(plotter, grid, np.asarray(normal), view_up)
        path.parent.mkdir(parents=True, exist_ok=True)
        plotter.screenshot(str(path))
    finally:
        plotter.close()
        del plotter
    return path


def unloading_png(
    path: Path,
    ed: pyvista.DataSet,
    unloaded: pyvista.DataSet,
    *,
    view_up: Sequence[float],
) -> Path:
    """Write a PNG of the end-diastolic surface ``ed`` as a grey wireframe over the
    ``unloaded`` surface (solid), seen from the side (perpendicular to ``view_up``) with
    ``view_up`` up."""
    up = np.asarray(view_up, dtype=float)
    side = np.cross(up, [0.0, 0.0, 1.0] if abs(up[2]) < 0.9 else [1.0, 0.0, 0.0])
    plotter = pyvista.Plotter(
        off_screen=True,
        window_size=[WINDOW[0], 600],
        border=False,
        theme=pyvista.themes.DocumentTheme(),
    )
    try:
        plotter.add_mesh(
            unloaded.extract_surface(algorithm="dataset_surface"),
            color="#2a78d6",
            opacity=1.0,
            label="unloaded",
            **SHADING,
        )
        plotter.add_mesh(
            ed.extract_surface(algorithm="dataset_surface"),
            color="#737373",
            style="wireframe",
            line_width=1,
            label="end diastole",
        )
        plotter.add_legend(bcolor="white", size=(0.2, 0.1), loc="lower left")  # type: ignore[call-arg]
        _camera(plotter, unloaded, side, view_up, zoom_out=1.7)
        path.parent.mkdir(parents=True, exist_ok=True)
        plotter.screenshot(str(path))
    finally:
        plotter.close()
        del plotter
    return path


#: The GIF's window in pixels (at most 640 wide, :data:`demo_io.MAX_GIF_WIDTH`).
GIF_SIZE = (640, 520)
GIF_BYTES = 2_000_000
#: The outline of the rest configuration, in grey.
OUTLINE = "#8c8c8c"

#: One half's frames: ``(grid, rest_points, scalar_name, values_per_frame, u_per_frame)``.
#: ``grid`` is a pyvista grid built on a P1 space (``dolfinx.plot.vtk_mesh``), ``rest_points``
#: its points ``(n, 3)``; ``values_per_frame[i]`` is the scalar ``(n,)`` and
#: ``u_per_frame[i]`` the displacement ``(n, 3)`` at frame ``i``, both in the grid's order.
HalfFrames = tuple[pyvista.DataSet, np.ndarray, str, Sequence[np.ndarray], Sequence[np.ndarray]]


def _half(
    grid: pyvista.DataSet,
    normal: np.ndarray,
    origin: np.ndarray,
    keep_normal_side: bool,
) -> tuple[pyvista.PolyData, np.ndarray]:
    """The surface of the half of ``grid`` on one side of the plane (whole cells kept),
    and the indices of its points in ``grid``'s order."""
    marked = grid.copy()
    marked.point_data["dof"] = np.arange(marked.n_points)
    cut = marked.clip(normal=normal, origin=origin, invert=not keep_normal_side, crinkle=True)
    surface = cut.extract_surface(algorithm="dataset_surface")
    return surface, np.asarray(surface["dof"]).astype(int)


def _outline(grid: pyvista.DataSet, normal: np.ndarray, origin: np.ndarray, keep_normal: bool):
    """The sparse outline of the rest shape of ``grid`` (the coarse mechanics mesh) on one
    side of the plane: its surface after an exact cut (not crinkle), reduced to the edges
    where the cut face meets the wall and the open rims, so it does not depend on the mesh
    that is coloured."""
    cut = grid.clip(normal=normal, origin=origin, invert=not keep_normal)
    return cut.extract_surface(algorithm="dataset_surface").extract_feature_edges(
        feature_angle=60.0,
        boundary_edges=True,
        feature_edges=True,
        non_manifold_edges=False,
        manifold_edges=False,
    )


def clip_gif(
    path: Path,
    ep_frames: HalfFrames,
    mech_frames: HalfFrames,
    frame: Callable[[int], str] | None,
    *,
    view_up: Sequence[float],
    normal: Sequence[float],
    origin: Sequence[float],
    clims: tuple[tuple[float, float], tuple[float, float]],
    fps: int = 8,
    size: tuple[int, int] = GIF_SIZE,
) -> None:
    """Write a GIF of the heart cut by the plane through ``origin`` with ``normal``, in one
    renderer, seen along ``normal`` with ``view_up`` up.

    The plane cuts the reference configuration in two. The half on the opposite side of
    ``normal`` is the fine EP mesh (``ep_frames``, coloured by its scalar over
    ``clims[0]``), left, and the other half is the mechanics mesh (``mech_frames``,
    ``clims[1]``), right. Both are warped by their ``u`` and drawn with a grey outline of
    the rest configuration (the mechanics mesh's, exactly cut). The camera sits on the side
    ``normal`` points to, which looks at the EP half's cut face. The mechanics half's cut
    face points away from it, so
    that half is turned half a turn about the vertical axis through ``origin`` and set
    beside the other: the two cut faces then show the cavities, and a point is where it
    was, mirrored. ``frame(i)``, if given, is frame ``i``'s caption, bottom right. Two vertical
    colour bars stand at the window's edges, clear of the heart.
    """
    if size[0] > 640:
        raise ValueError(f"a GIF is at most 640 px wide, not {size[0]}")
    n = np.asarray(normal, dtype=float)
    n = n / np.linalg.norm(n)
    o = np.asarray(origin, dtype=float)
    up = np.asarray(view_up, dtype=float)
    up = up - (up @ n) * n  # in the picture plane
    up = up / np.linalg.norm(up)
    right = np.cross(up, n)  # the camera at +n, looking along -n, has this to its right
    ep_grid, mech_grid = ep_frames[0], mech_frames[0]
    lo = np.minimum(ep_grid.points.min(0), mech_grid.points.min(0))
    hi = np.maximum(ep_grid.points.max(0), mech_grid.points.max(0))
    width = float((hi - lo) @ np.abs(right))
    shift = 0.55 * width * right

    def place(points: np.ndarray, turned: bool) -> np.ndarray:
        q = points - o
        if turned:
            q = 2.0 * np.outer(q @ up, up) - q
            return o + q + shift
        return o + q - shift

    halves = []
    for (grid, rest, name, values, us), keep_normal, turned in (
        (ep_frames, False, False),
        (mech_frames, True, True),
    ):
        surface, dofs = _half(grid, n, o, keep_normal)
        halves.append((surface, dofs, np.asarray(rest, dtype=float), name, values, us, turned))
    plotter = pyvista.Plotter(
        off_screen=True,
        window_size=list(size),
        border=False,
        theme=pyvista.themes.DocumentTheme(),
    )
    try:
        for k, (surface, dofs, rest, name, values, us, turned) in enumerate(halves):
            surface[name] = np.zeros(len(dofs))
            surface.points = place(rest[dofs], turned)
            outline = _outline(mech_grid, n, o, keep_normal=turned)
            outline.points = place(np.asarray(outline.points), turned)
            plotter.add_mesh(outline, color=OUTLINE, line_width=1, opacity=0.6)
            actor = plotter.add_mesh(
                surface,
                scalars=name,
                clim=clims[k],
                cmap="viridis",
                show_scalar_bar=False,
                **SHADING,
            )
            plotter.scalar_bars.add_scalar_bar(
                title=name,
                mapper=actor.mapper,
                vertical=True,
                position_x=0.02 if k == 0 else 0.88,
                position_y=0.15,
                width=0.08,
                height=0.7,
                n_labels=5,
                fmt="%.3g",
                title_font_size=11,
                label_font_size=10,
            )
        titles = ("fine EP mesh", "mechanics mesh")
        for k, text in enumerate(titles):
            plotter.add_text(
                text,
                position=(0.22, 0.93) if k == 0 else (0.62, 0.93),
                viewport=True,
                font_size=9,
                name=f"title{k}",
            )
        placed = np.vstack([h[0].points for h in halves])
        centre = (placed.min(0) + placed.max(0)) / 2
        extent = float(np.linalg.norm(placed.max(0) - placed.min(0)))
        plotter.camera_position = [
            tuple(centre + 1.6 * extent * n),
            tuple(centre),
            tuple(float(v) for v in up),
        ]
        path.parent.mkdir(parents=True, exist_ok=True)
        plotter.open_gif(str(path), fps=fps)
        n_frames = len(halves[0][4])
        for i in range(n_frames):
            for surface, dofs, rest, name, values, us, turned in halves:
                surface.points = place((rest + np.asarray(us[i]))[dofs], turned)
                surface[name] = np.asarray(values[i])[dofs]
            if frame is not None:
                plotter.add_text(frame(i), position="lower_right", font_size=9, name="caption")
            plotter.write_frame()
    finally:
        plotter.close()
        del plotter
    if path.stat().st_size > GIF_BYTES:
        warnings.warn(f"{path} is {path.stat().st_size} bytes, over 2 MB", stacklevel=2)
