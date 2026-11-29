"""The BiV example's pyvista figures, drawn off screen: the transfer and unloading PNGs.

Imported lazily by ``post.py``, after :func:`demo_io.media_available` has said pyvista
and imageio are there. Each function takes grids (``pyvista.DataSet``) with their values
as point data, and draws them.
"""

from __future__ import annotations

from collections.abc import Sequence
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
