"""The drawn eye, mouth and nose (curves.json) place the controls under them.

Seen from the front, the lid controls lie on the drawn eye. The nose tip is
the front-most point of the drawn profile above the mouth (the side view shows
where it is; the front view shows only a mark under it). The mouth controls keep their places relative to each
other, as a group that the drawn mouth moves, widens and bends: its corner
lies on the drawn corner and its middle at the middle of the drawn upper lip.
(Pulling the lip controls apart to open the mouth would tear the surface: the
mesh's mouth starts as a slit. The opening is cut along the drawn outline.)
Only the depth of all these is left to shape in the viewer. The controls next
to them keep their heights between them: the rest of the nose between its tip
and the mouth, the upper lip between the nose and the mouth, the lower lip and
chin crease between the mouth and the chin. So no feature is pushed into the
next.

Then the outlines: the depth of the midline controls is fitted (least squares)
so the face's midline, seen from the side, runs along the drawn profile, and
the width of the jaw controls and the height of the chin's bottom so its
outline from the front runs along the drawn jaw. The throat goes to the end of
the profile.
"""
import numpy as np

from reference import FRONT_AXIS, ROW_SCALE
from strokes import _bezier, _to_world

# Control: (shape, part, fraction of the part's length). The parts of the eye's
# outline, "upper" and "lower", run from its inner (left) corner to the outer.
# The fractions keep the controls where they were before they followed the
# drawing.
ON_OUTLINES = {
    "lid inner corner": ("eye", "upper", 0.0),
    "lid upper inner": ("eye", "upper", 0.24),
    "lid top": ("eye", "upper", 0.5),
    "lid upper outer": ("eye", "upper", 0.79),
    "lid outer corner": ("eye", "upper", 1.0),
    "lid lower inner": ("eye", "lower", 0.28),
    "lid bottom": ("eye", "lower", 0.49),
    "lid lower outer": ("eye", "lower", 0.69),
}
MOUTH = ("mouth top", "mouth top side", "mouth corner", "mouth bottom side", "mouth bottom")
NOSE = "nose tip"
DRIVEN = set(ON_OUTLINES) | set(MOUTH) | {NOSE}  # their x and y come from the drawing
# Controls that keep their height between two others, in this order.
BETWEEN = {"nose base": ("nose tip", "mouth top"), "nostril": ("nose tip", "mouth top"),
           "nose side": ("nose tip", "mouth top"), "upper lip": ("nose base", "mouth top"),
           "lower lip": ("mouth bottom", "chin"), "chin crease": ("mouth bottom", "chin")}
SAMPLES = 100  # per curve


def _parts(loop, start, end):
    """The two parts of a closed loop of curves between two of its anchors,
    as dense points from start to end, the higher part first."""
    n = len(loop)
    parts = []
    for step in (1, -1):
        points, k = [], start
        while k != end:
            curve = loop[k if step == 1 else (k - 1) % n]["points"]
            dense = _bezier(curve, np.linspace(0, 1, SAMPLES))
            points.append(dense if step == 1 else dense[::-1])
            k = (k + step) % n
        parts.append(np.vstack(points))
    parts.sort(key=lambda p: p[:, 1].mean())  # rows grow downwards
    return parts


def _along(points, fraction):
    run = np.r_[0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    target = fraction * run[-1]
    return np.array([np.interp(target, run, points[:, k]) for k in range(2)])


def drawn_places(lines, head):
    """World (x, y) seen from the front of: each lid control, the nose tip,
    and the middle of the upper lip and the corner of the mouth."""
    eye = lines["eye"]
    across = [c["points"][0][0] for c in eye]
    parts = dict(zip(("upper", "lower"), _parts(eye, int(np.argmin(across)), int(np.argmax(across)))))
    pixels = {name: _along(parts[part], fraction) for name, (_, part, fraction) in ON_OUTLINES.items()}
    # The mouth's corner is the rightmost anchor, as in strokes.opening_outline.
    mouth = lines["mouth"]
    pixels["mouth middle"] = mouth[0]["points"][0]
    pixels["mouth corner"] = max((c["points"][0] for c in mouth[:len(mouth) // 2]), key=lambda p: p[0])
    names = list(pixels)
    xy = _to_world(np.array([pixels[n] for n in names], float), head)
    places = dict(zip(names, xy))
    places[NOSE] = nose_tip(lines, head, places["mouth middle"][1])
    return places


def nose_tip(lines, head, mouth_height):
    """World (x, y, z) of the nose tip: the front-most point of the drawn
    profile above the mouth."""
    profile = _dense(lines["profile"], head.side_to_world)  # (z, y)
    above = profile[profile[:, 1] > mouth_height]
    z, y = above[above[:, 0].argmax()]
    return np.array([0.0, y, z])


def follow_drawing(rig, lines, head):
    """Moves the driven controls (and their followers) to the drawing, keeping
    their depth. Returns whether anything moved."""
    places = drawn_places(lines, head)
    targets = {name: places[name] for name in ON_OUTLINES}
    tip = places[NOSE]
    height = lambda name: rig.controls[name].position[1]
    between = {name: (height(name) - height(a)) / (height(b) - height(a)) for name, (a, b) in BETWEEN.items()}

    # The mouth group: shifted to the middle, widened and bent to the corner.
    middle, corner = rig.controls["mouth top"].position, rig.controls["mouth corner"].position
    lift = places["mouth middle"][1] - middle[1]
    bend = (places["mouth corner"][1] - places["mouth middle"][1]) - (corner[1] - middle[1])
    for name in MOUTH:
        x, y = rig.controls[name].position[:2]
        along = np.clip(x / corner[0], 0, 1)
        targets[name] = np.array([x * places["mouth corner"][0] / corner[0], y + lift + bend * along])

    moved = False
    for name, xy in targets.items():
        control = rig.controls[name]
        if np.abs(xy - control.position[:2]).max() > 1e-7:
            moved = True
            rig.move(name, (xy[0], xy[1], control.position[2]))
    if np.abs(rig.controls[NOSE].position - tip).max() > 1e-7:
        moved = True
        rig.move(NOSE, tip)
    for name, (a, b) in BETWEEN.items():
        x, _, z = rig.controls[name].position
        rig.move(name, (x, height(a) + between[name] * (height(b) - height(a)), z))
    return fit_outlines(rig, lines, head) or moved


# --- Outlines: the profile from the side, the lower face from the front -----------

MIDLINE = ("brow", "nose bridge", "nose base", "upper lip", "mouth top", "mouth bottom",
           "lower lip", "chin crease", "chin", "chin bottom")
THROAT = "throat"  # at the end of the profile, where the line under the chin meets the neck
# The controls on the outline of the lower face from the front. (Those that
# face the front, like the cheeks, hardly change the outline.)
JAW = ("jaw corner", "jaw side", "jaw front", "chin side")
# What the outlines set: (control, axis). Depth along the profile; the width of
# the lower face and the height of the bottom of the chin from the front.
FITTED = [(n, 2) for n in MIDLINE] + [("chin bottom", 1)] + [(n, 0) for n in JAW]
PROFILE_LATITUDES = np.linspace(40, -115, 311)  # degrees, of the samples on the midline
GRID = (np.linspace(-85, 10, 191), np.linspace(-2, 150, 153))  # latitude, longitude
EDGE_BAND = 0.01  # world units, for telling the outer edge of the outline
CHIN_LONGITUDE = 30  # degrees: the line under the chin is looked for this far round
OUTLINE_REACH = 8  # pixels: farther from the drawn jaw, a contour is not the outline
FIT_STEPS = 12


def _dense(chain, to_world):
    """World points along a chain of curves."""
    pixels = np.vstack([_bezier(c["points"], np.linspace(0, 1, SAMPLES)) for c in chain])
    return np.array([to_world(*p) for p in pixels])


def _sphere_grid():
    lat, lon = np.radians(np.meshgrid(*GRID, indexing="ij"))
    return np.stack([np.cos(lat) * np.sin(lon), np.sin(lat), np.cos(lat) * np.cos(lon)], axis=-1)


def _contour(positions, weights):
    """Where the face, seen from the front, turns away: from the surface on the
    grid ((rows, columns, 3) positions and (rows, columns, handles) weights),
    the outermost such point of each row (going round the side) and the lowest
    of each column (going down under the chin, so only near the midline:
    further round, a column turns away inside the face too). Returns points
    and weights."""
    du = np.gradient(positions, axis=1)
    dv = np.gradient(positions, axis=0)
    facing = np.cross(du, dv)[..., 2]  # > 0 facing the front
    found_p, found_w = [], []
    for axis, pick in ((1, lambda p: p[:, 0].argmax()), (0, lambda p: p[:, 1].argmin())):
        f = np.moveaxis(facing, axis, -1)
        p_all, w_all = np.moveaxis(positions, axis, -2), np.moveaxis(weights, axis, -2)
        if axis == 0:  # columns run upwards with latitude; look downwards
            f, p_all, w_all = f[..., ::-1], p_all[..., ::-1, :], w_all[..., ::-1, :]
        for line in range(f.shape[0]):
            if axis == 0 and GRID[1][line] > CHIN_LONGITUDE:
                continue
            a = f[line]
            k = np.flatnonzero((a[:-1] > 0) & (a[1:] <= 0))
            if not len(k):
                continue
            t = (a[k] / (a[k] - a[k + 1]))[:, None]
            p = p_all[line][k] + t * (p_all[line][k + 1] - p_all[line][k])
            best = pick(p)
            w = w_all[line][k[best]] + t[best] * (w_all[line][k[best] + 1] - w_all[line][k[best]])
            found_p.append(p[best])
            found_w.append(w)
    p, w = np.array(found_p), np.array(found_w)
    # Only the outer edge: the widest point near its height, or the lowest
    # near its distance from the midline. (A row can turn away inside the face
    # where its outer part runs on under another row.)
    near_y = np.abs(p[:, None, 1] - p[None, :, 1]) < EDGE_BAND
    near_x = np.abs(p[:, None, 0] - p[None, :, 0]) < EDGE_BAND
    widest = p[:, 0] >= np.where(near_y, p[None, :, 0], -np.inf).max(axis=1) - EDGE_BAND
    lowest = p[:, 1] <= np.where(near_x, p[None, :, 1], np.inf).min(axis=1) + EDGE_BAND
    keep = widest | lowest
    return p[keep], w[keep]


def _against(points, line, plane):
    """For points (in the 2 coordinates `plane` of their 3) and a drawn line
    (dense, in the same 2): the nearest point of the line to each, the line's
    normal there, and which points lie beside the line, not past its ends."""
    from scipy.spatial import cKDTree
    q = points[:, plane]
    _, k = cKDTree(line).query(q)
    inside = (k > 0) & (k < len(line) - 1)
    k = np.clip(k, 1, len(line) - 2)
    tangent = line[k + 1] - line[k - 1]
    normal = np.c_[-tangent[:, 1], tangent[:, 0]]
    normal /= np.linalg.norm(normal, axis=1, keepdims=True)
    # The nearest point on the line through line[k], along the normal.
    return line[k], normal, inside


def outline_residuals(rig, lines, head, offsets=None, cache=None):
    """How far the face is from the drawn profile and jaw: residuals (world
    units, across the drawn line) and their change per unit move of each
    fitted (control, axis), as (residuals, (residuals x fitted) matrix)."""
    handles = rig.handles()
    if cache is None:
        cache = {}
    if "grid" not in cache:
        grid = _sphere_grid()
        cache["grid"] = grid
        cache["grid_w"] = rig.weights(grid.reshape(-1, 3)).reshape(grid.shape[:2] + (len(handles),))
        lat = np.radians(PROFILE_LATITUDES)
        cache["mid"] = np.stack([np.zeros_like(lat), np.sin(lat), np.cos(lat)], axis=-1)
        cache["mid_w"] = rig.weights(cache["mid"])
    if offsets is None:
        offsets = rig.handle_positions() - rig.rest_positions()
    # Columns of the handles that a fitted (control, axis) moves, with signs:
    # a mirrored twin moves the other way across.
    index = {h: i for i, h in enumerate(handles)}
    derivative = []
    for name, axis in FITTED:
        d = {index[(name, 1)]: 1.0}
        if (name, -1) in index:
            d[index[(name, -1)]] = -1.0 if axis == 0 else 1.0
        derivative.append(d)

    residuals, rows = [], []
    # Profile: the midline seen from the side, in (z, y).
    profile = _dense(lines["profile"], head.side_to_world)
    p = cache["mid"] + np.einsum("vh,hk->vk", cache["mid_w"], offsets)
    q, n, inside = _against(p, profile, [2, 1])
    residuals.append(np.einsum("vk,vk->v", p[:, [2, 1]] - q, n)[inside])
    rows.append((cache["mid_w"][inside], n[inside], {2: 0, 1: 1}))
    # Jaw: the outline seen from the front, in (x, y), both halves.
    jaw = _dense(lines["jaw"], lambda x, r: head.front_to_world(FRONT_AXIS + x, r))
    jaw = np.vstack([jaw, (jaw * (-1, 1))[::-1][1:]])
    grid_p = cache["grid"] + np.einsum("ijh,hk->ijk", cache["grid_w"], offsets)
    c, cw = _contour(grid_p, cache["grid_w"])
    q, n, inside = _against(c, jaw, [0, 1])
    across = np.einsum("vk,vk->v", c[:, :2] - q, n)
    use = inside & (np.abs(across) < OUTLINE_REACH / (head.radius * ROW_SCALE)) & (c[:, 0] > 0)
    residuals.append(across[use])
    rows.append((cw[use], n[use], {0: 0, 1: 1}))

    jacobian = []
    for w, normal, axes in rows:
        columns = []
        for (name, axis), d in zip(FITTED, derivative):
            if axis not in axes:
                columns.append(np.zeros(len(w)))
                continue
            columns.append(normal[:, axes[axis]] * sum(sign * w[:, h] for h, sign in d.items()))
        jacobian.append(np.stack(columns, axis=1))
    return np.concatenate(residuals), np.vstack(jacobian), cache


def fit_outlines(rig, lines, head):
    """Moves the fitted controls so that the face follows the drawn profile and
    jaw (least squares), and the throat to the end of the profile. Returns
    whether anything moved."""
    throat = np.array(head.side_to_world(*lines["profile"][-1]["points"][3]))  # (z, y)
    moved = np.abs(rig.controls[THROAT].position[[2, 1]] - throat).max() > 1e-6
    rig.move(THROAT, (0, throat[1], throat[0]))
    cache = {}
    handles = rig.handles()
    index = {h: i for i, h in enumerate(handles)}
    offsets = rig.handle_positions() - rig.rest_positions()
    start = offsets.copy()
    for _ in range(FIT_STEPS):
        r, j, cache = outline_residuals(rig, lines, head, offsets, cache)
        # einsum, because `@` raises false overflow warnings with NumPy 2.0 on macOS.
        normal = np.einsum("rf,rg->fg", j, j)
        damping = 1e-6 * normal.diagonal().max() + 1e-12
        step = -np.linalg.solve(normal + damping * np.eye(len(FITTED)), np.einsum("rf,r->f", j, r))
        step *= min(1.0, 0.05 / max(np.abs(step).max(), 1e-12))  # at most 0.05 a step
        for (name, axis), s in zip(FITTED, step):
            offsets[index[(name, 1)], axis] += s
            if (name, -1) in index:
                offsets[index[(name, -1)], axis] += -s if axis == 0 else s
        if np.abs(step).max() < 1e-6:
            break
    if np.abs(offsets - start).max() < 1e-6:
        return moved
    for (name, side), offset in zip(handles, offsets):
        if side == 1:
            rig.move(name, rig.controls[name].rest + offset)
    return True


def mesh_outlines(rig, head):
    """The face's profile (side pixels) and the right half of its outline from
    the front (front pixels: distance from the axis, row), for showing."""
    from strokes import to_pixels
    surface = rig.surface()
    lat = np.radians(PROFILE_LATITUDES)
    mid = surface(np.stack([np.zeros_like(lat), np.sin(lat), np.cos(lat)], axis=-1))
    profile = [head.world_to_side(z, y) for z, y in mid[:, [2, 1]]]
    grid = _sphere_grid()
    positions = surface(grid.reshape(-1, 3)).reshape(grid.shape)
    contour, _ = _contour(positions, np.zeros(grid.shape[:2] + (1,)))
    contour = contour[contour[:, 0] > 0]
    # Round the face from the top down to the chin: by the angle seen from a
    # point above the chin, on the axis.
    order = np.argsort(np.arctan2(contour[:, 0], contour[:, 1] + 0.6))
    return to_pixels(contour[order, :2], head).tolist(), profile


def locked_axes():
    """{control: axes (0 x, 1 y, 2 z) that the drawings set}."""
    locked = {name: {0, 1} for name in DRIVEN}
    for name, axis in FITTED:
        locked.setdefault(name, set()).add(axis)
    locked[THROAT] = locked[NOSE] = {1, 2}
    return locked
