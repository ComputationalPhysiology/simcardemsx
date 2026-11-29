"""The BiV example's pyvista figures, drawn off screen: the transfer and unloading PNGs.

Imported lazily by ``post.py``, after :func:`demo_io.media_available` has said pyvista
and imageio are there. Each function takes grids (``pyvista.DataSet``) with their values
as point data, and draws them.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable, Iterable, Iterator, Sequence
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


#: The GIF's window in pixels (at most 640 wide, :data:`demo_io.MAX_GIF_WIDTH`). The two
#: halves side by side are framed by the width, so a lower window only drops white space
#: above and below them, which costs the file little.
GIF_SIZE = (640, 360)
GIF_BYTES = 2_000_000
#: The number of colours of the GIF's one palette, shared by every frame (:func:`write_gif`).
#: With Pillow's own palette per frame, 256 colours each, 50 frames of a 500 ms run at
#: ``--ep-refine 2`` took 1.64 MB at 640 x 520, which would put a 1000 ms beat (100 frames)
#: over 2 MB; in one palette of 128 they took 0.79 MB, at 640 x 360 too.
GIF_COLOURS = 128
#: The outline of the rest configuration, in grey.
OUTLINE = "#8c8c8c"
#: The GIF camera's vertical view angle, in degrees (VTK's default).
VIEW_ANGLE = 30.0
#: The GIF's two vertical colour bars: the viewport x of each one's left edge, and their
#: width, which holds each bar's labels and title.
BAR_X = (0.02, 0.90)
BAR_WIDTH = 0.08
#: The half-width and half-height, in normalized device coordinates (-1 to 1), of the box
#: in the middle of the GIF's window that every point drawn is framed in: viewport x and y
#: in [0.14, 0.86], clear of both colour bars, the titles and the caption.
SCENE_HALF = (0.72, 0.72)
#: The gap between the GIF's two halves, as a fraction of the heart's width.
GAP = 0.1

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


def frame_scene(
    point_sets: Iterable[np.ndarray],
    normal: Sequence[float],
    up: Sequence[float],
    *,
    aspect: float,
    view_angle: float = VIEW_ANGLE,
    half: tuple[float, float] = SCENE_HALF,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A perspective camera ``(position, focal_point, view_up)`` looking along ``-normal``
    with ``up`` up, under which every point of ``point_sets`` (arrays ``(n, 3)``) projects
    inside the window's central box ``|x| <= half[0]``, ``|y| <= half[1]`` (normalized
    device coordinates), for a window of ``aspect`` = width / height and a vertical view
    angle of ``view_angle`` degrees.

    The focal point is the middle of the points' extent along the camera's three axes. A
    point at depth ``d`` in front of the camera and ``x`` to the right of the focal point
    projects to ``x / (d tan(view_angle / 2) aspect)``, so the camera stands at the
    smallest distance at which no point lies outside the box, and the farthest one out
    touches it. Only maxima over the points are kept, so the sets can be many frames.
    """
    n = np.asarray(normal, dtype=float)
    n = n / np.linalg.norm(n)
    u = np.asarray(up, dtype=float)
    u = u - (u @ n) * n
    u = u / np.linalg.norm(u)
    axes = np.stack([np.cross(u, n), u, n])  # the camera's right, up and backwards
    t = np.tan(np.radians(view_angle) / 2)
    kx, ky = half[0] * t * aspect, half[1] * t
    lo, hi = np.full(3, np.inf), np.full(3, -np.inf)
    reach = np.full(4, -np.inf)
    for points in point_sets:
        q = np.asarray(points, dtype=float).reshape(-1, 3) @ axes.T
        if not len(q):
            continue
        lo, hi = np.minimum(lo, q.min(0)), np.maximum(hi, q.max(0))
        x, y, b = q[:, 0], q[:, 1], q[:, 2]  # b: towards the camera
        reach = np.maximum(
            reach,
            [(b + x / kx).max(), (b - x / kx).max(), (b + y / ky).max(), (b - y / ky).max()],
        )
    if not np.isfinite(lo).all():
        raise ValueError("there are no points to frame")
    c = (lo + hi) / 2
    # The camera's distance from the focal point, the smallest at which every point's
    # depth (distance - (b - c_b)) is at least |x - c_x| / kx and |y - c_y| / ky.
    distance = (
        max(reach[0] - c[0] / kx, reach[1] + c[0] / kx, reach[2] - c[1] / ky, reach[3] + c[1] / ky)
        - c[2]
    )
    if not distance > hi[2] - c[2]:
        raise ValueError("the points have no extent across the view to frame")
    focal = c @ axes
    return focal + distance * n, focal, u


def write_gif(
    path: Path,
    images: Sequence[np.ndarray],
    fps: int,
    colours: int = GIF_COLOURS,
    keep: Sequence[Sequence[int]] = (),
) -> None:
    """Write ``images`` (RGB arrays ``(height, width, 3)`` of ``uint8``) to ``path`` as a GIF
    that loops, at ``fps`` frames per second, every frame in one palette of at most
    ``colours`` entries, without dithering. Each colour of ``keep`` (RGB, 0 to 255) has an
    entry of its own, exactly: the background, say, which the median cut would otherwise
    average with the light greys beside it (on a 1000 ms beat it turned 238 grey). The
    other entries are the median cut of all the frames together."""
    from PIL import Image

    frames = [Image.fromarray(np.ascontiguousarray(np.asarray(im)[..., :3])) for im in images]
    if not frames:
        raise ValueError("a GIF needs at least one frame")
    kept = [int(c) for rgb in keep for c in rgb]
    if len(kept) != 3 * len(keep) or len(keep) >= colours:
        raise ValueError(f"keep {list(keep)}: RGB triples, fewer than the {colours} colours")
    together = Image.fromarray(np.concatenate([np.asarray(f) for f in frames], axis=0))
    cut = together.quantize(
        colors=colours - len(keep),
        method=Image.Quantize.MEDIANCUT,
        dither=Image.Dither.NONE,
    )
    entries = list(cut.getpalette() or [])[: 3 * (colours - len(keep))]
    palette = Image.new("P", (1, 1))
    palette.putpalette(entries + kept)
    quantized = [f.quantize(palette=palette, dither=Image.Dither.NONE) for f in frames]
    path.parent.mkdir(parents=True, exist_ok=True)
    quantized[0].save(
        path,
        format="GIF",
        save_all=True,
        append_images=quantized[1:],
        duration=round(1000 / fps),
        loop=0,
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
    face points away from it, so that half is turned half a turn about the vertical axis
    through ``origin`` and set beside the other, :data:`GAP` of the heart's width apart over
    every frame: the two cut faces then show the cavities, and a point is where it was,
    mirrored. ``frame(i)``, if given, is frame ``i``'s caption, bottom right. Two vertical
    colour bars stand at the window's edges (:data:`BAR_X`), and the camera
    (:func:`frame_scene`) frames every point of every frame in the box between them
    (:data:`SCENE_HALF`), so neither bar covers the heart. The frames are written by
    :func:`write_gif`, in one palette with the background's colour exact.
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
    mech_grid = mech_frames[0]
    halves = []
    for (grid, rest, name, values, us), keep_normal, turned in (
        (ep_frames, False, False),
        (mech_frames, True, True),
    ):
        surface, dofs = _half(grid, n, o, keep_normal)
        outline = _outline(mech_grid, n, o, keep_normal=keep_normal)
        rest = np.asarray(rest, dtype=float)
        halves.append((surface, dofs, rest, name, values, us, turned, outline))
    n_frames = len(halves[0][5])

    def unplaced(half: tuple) -> Iterator[np.ndarray]:
        """A half's points as drawn, before placing: its outline, its rest surface and its
        surface in every frame."""
        _, dofs, rest, _, _, us, _, outline = half
        yield np.asarray(outline.points)
        yield rest[dofs]
        for i in range(n_frames):
            yield (rest + np.asarray(us[i]))[dofs]

    # Each half reaches this far to the right of the origin before placing. The left half
    # (shifted left) ends at reach - shift, and the turned one (mirrored, shifted right)
    # starts at shift - reach, so this shift leaves GAP of the heart's width between them.
    reach = [
        max(float(((q - o) @ right).max(initial=-np.inf)) for q in unplaced(h)) for h in halves
    ]
    heart = np.asarray(mech_grid.points) @ right
    shift = 0.5 * (sum(reach) + GAP * float(heart.max() - heart.min())) * right

    def place(points: np.ndarray, turned: bool) -> np.ndarray:
        q = np.asarray(points) - o
        if turned:
            q = 2.0 * np.outer(q @ up, up) - q
            return o + q + shift
        return o + q - shift

    position, focal, view_up_ = frame_scene(
        (place(q, h[6]) for h in halves for q in unplaced(h)),
        n,
        up,
        aspect=size[0] / size[1],
    )
    plotter = pyvista.Plotter(
        off_screen=True,
        window_size=list(size),
        border=False,
        theme=pyvista.themes.DocumentTheme(),
    )
    background = plotter.background_color.int_rgb
    try:
        for k, (surface, dofs, rest, name, values, us, turned, outline) in enumerate(halves):
            surface[name] = np.zeros(len(dofs))
            surface.points = place(rest[dofs], turned)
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
                position_x=BAR_X[k],
                position_y=0.15,
                width=BAR_WIDTH,
                height=0.7,
                n_labels=5,
                fmt="%.3g",
                title_font_size=11,
                label_font_size=10,
            )
        plotter.camera.view_angle = VIEW_ANGLE
        plotter.camera_position = [tuple(position), tuple(focal), tuple(view_up_)]
        # Each title is centred over its half's rest surface, as projected at the focal depth.
        scale = 0.5 / (
            float(np.linalg.norm(position - focal))
            * np.tan(np.radians(VIEW_ANGLE) / 2)
            * size[0]
            / size[1]
        )
        for k, (text, half) in enumerate(zip(("fine EP mesh", "mechanics mesh"), halves)):
            x = half[0].points @ right
            title = plotter.add_text(
                text,
                position=(0.5 + scale * (0.5 * (x.min() + x.max()) - focal @ right), 0.93),
                viewport=True,
                font_size=9,
                name=f"title{k}",
            )
            title.prop.justification_horizontal = "center"
        images: list[np.ndarray] = []
        for i in range(n_frames):
            for surface, dofs, rest, name, values, us, turned, _ in halves:
                surface.points = place((rest + np.asarray(us[i]))[dofs], turned)
                surface[name] = np.asarray(values[i])[dofs]
            if frame is not None:
                plotter.add_text(frame(i), position="lower_right", font_size=9, name="caption")
            plotter.renderer.reset_camera_clipping_range()
            image = plotter.screenshot(return_img=True)
            if image is None:  # pyvista returns it, with return_img=True
                raise RuntimeError("pyvista returned no image of the frame")
            images.append(np.asarray(image))
    finally:
        plotter.close()
        del plotter
    write_gif(path, images, fps, keep=[background])
    if path.stat().st_size > GIF_BYTES:
        warnings.warn(f"{path} is {path.stat().st_size} bytes, over 2 MB", stacklevel=2)
