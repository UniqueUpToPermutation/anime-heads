"""The drawn lines around the eyes: lash lines, crease and eyebrow.

Each line is a thin ribbon lying on the head mesh. Every ribbon vertex is a
fixed mix of head mesh vertices, so the lines move with the mesh, smoothing
included, and only need rebuilding when the mesh lines are evened out.

Each line is the shape inside a closed loop of cubic Bezier curves, drawn with
the curve editor and kept in curves.json (see reference.load_lines), less the
eye opening, triangulated in strips between its sides (see `_fill`). The curves are measured on the front drawing, and the lines
are placed on the face where the drawing has them.
"""
from dataclasses import dataclass

import numpy as np
from scipy.sparse import coo_matrix, csr_matrix, vstack
from scipy.spatial import cKDTree

import reference
from mesh import face_edges, unit

LIFT = 0.003  # off the skin, so the lines do not flicker through it
MIN_CLEARANCE = 0.5 * LIFT  # the least a line may be in front of the skin anywhere
MIN_FACING = 0.3  # the lift is LIFT / (the skin normal's z), up to LIFT / MIN_FACING
LASH_COLOR = (0.08, 0.06, 0.06)
EYEBROW_COLOR = (0.2, 0.15, 0.13)
CREASE_COLOR = (0.5, 0.4, 0.37)
COLORS = {"lash": LASH_COLOR, "crease": CREASE_COLOR, "eyebrow": EYEBROW_COLOR}
SPACING = 0.7  # pixels between the points of the outlines tested for covering the rim
SIDE_SPACING = 0.5  # pixels between the points along each side of a strip
DENSE = 0.05  # pixels between the points of the outlines that are cut
INSET = 0.4  # pixels from the eye's edge of the row that lifts the lash line off the skin
ON_RIM = 0.15  # pixels within which a point of the eye's outline is a rim vertex
NEAR_EYE = 0.1  # pixels within which a line's outline counts as on the eye's
CORNER_TURN = 30  # degrees: where curves meet at a sharper angle is a corner
LID_PROBE = 0.3  # pixels out of the eye at which the lash line is looked for over the rim
OUTLINE_SAMPLES = 40  # points along each curve of the eye's outline


@dataclass
class Strokes:
    mix: csr_matrix   # (ribbon vertices x head vertices)
    faces: list
    colors: np.ndarray  # one per face
    lid: np.ndarray = None  # which segments of the right eye's rim the lash line covers
    # Places where the skin could come through a line, between its vertices:
    # the line there as (n, 3) ids and weights of its vertices, the skin as
    # (n, 2) ids and weights of head vertices. See `_probes`.
    probes: tuple = None
    pinned: np.ndarray = None  # vertices on the eye's rim, which stay exactly on it

    def positions(self, head_positions, head_normals):
        """Off the skin by LIFT, but moved straight towards the front view, so
        that seen from the front the lines are exactly where they are drawn.
        Vertices on the eye's rim stay on it: the lash line shares them with
        the eye opening. Where the skin would still come through between a
        line's vertices, the free ones move further forward."""
        normals = unit(self.mix @ head_normals + 1e-12)
        towards_front = LIFT / np.clip(normals[:, 2], MIN_FACING, None)
        free = np.ones(len(towards_front)) if self.pinned is None else (~self.pinned).astype(float)
        points = self.mix @ head_positions + (free * towards_front)[:, None] * [0.0, 0.0, 1.0]
        if self.probes is not None:
            line_ids, line_weights, skin_ids, skin_weights = self.probes
            line = np.einsum("nk,nk->n", line_weights, points[line_ids, 2])
            skin = np.einsum("nk,nk->n", skin_weights, head_positions[skin_ids, 2])
            # Towards a pinned vertex the clearance asked for goes down to nothing.
            movable = np.einsum("nk,nk->n", line_weights, free[line_ids])
            short = (skin + MIN_CLEARANCE * movable - line) / np.maximum(movable, 1e-3)
            short = np.where(movable > 1e-3, short, 0)
            forward = np.zeros(len(points))
            for k in range(line_ids.shape[1]):
                np.maximum.at(forward, line_ids[:, k], np.where(line_weights[:, k] > 0, short, 0))
            points[:, 2] += free * forward
        return points


def face_groups(faces):
    """Faces as arrays, one per face size, for `vertex_normals`."""
    return [np.array([f for f in faces if len(f) == size]) for size in sorted({len(f) for f in faces})]


def vertex_normals(positions, groups):
    normals = np.zeros_like(positions)
    for group in groups:
        size = group.shape[1]
        p = positions[group]
        # Sum of cross products around the face: twice its vector area.
        area = np.cross(p, np.roll(p, -1, axis=1)).sum(axis=1)
        for corner in range(size):
            np.add.at(normals, group[:, corner], area)
    return unit(normals + 1e-12)


# --- Placing points on the mesh ------------------------------------------------

def _tangents(s):
    first = unit(np.cross([0.0, 1.0, 0.0], s))
    return first, np.cross(s, first)


def on_face(surface, xy, start=None, steps=20):
    """Points on the sphere whose place on the face is seen at world (x, y) in
    the front view. start: points on the sphere to search from."""
    xy = np.asarray(xy, float)
    if start is None:
        start = np.c_[xy, np.sqrt(np.clip(1 - (xy ** 2).sum(axis=1), 0.1, None))]
    s = unit(start)
    small = 1e-4
    for _ in range(steps):
        error = surface(s)[:, :2] - xy
        a, b = _tangents(s)
        columns = [(surface(unit(s + small * d)) - surface(unit(s - small * d)))[:, :2] / (2 * small)
                   for d in (a, b)]
        jacobian = np.stack(columns, axis=2)
        step = np.linalg.solve(jacobian, error[..., None])[..., 0]
        s = unit(s - step[:, :1] * a - step[:, 1:] * b)
    return s


def attach_front(xy, positions, triangles, candidates=12):
    """For world (x, y) seen from the front, the frontmost mesh triangle under
    each and the weights of its corners, as ((n, 3) ids, (n, 3) weights): the
    mix lands exactly at (x, y). Points off the mesh go to the nearest triangle.
    positions: of the mesh vertices; triangles: (m, 3) ids."""
    corners = positions[triangles]
    tree = cKDTree(corners[:, :, :2].mean(axis=1))
    _, near = tree.query(xy, k=min(candidates, len(triangles)))
    a, b, c = (corners[near, i, :2] for i in range(3))
    e1, e2, w = b - a, c - a, xy[:, None] - a
    det = e1[..., 0] * e2[..., 1] - e1[..., 1] * e2[..., 0]
    det = np.where(np.abs(det) < 1e-15, 1e-15, det)
    u = (w[..., 0] * e2[..., 1] - w[..., 1] * e2[..., 0]) / det
    v = (e1[..., 0] * w[..., 1] - e1[..., 1] * w[..., 0]) / det
    weights = np.stack([1 - u - v, u, v], axis=-1)
    slack = weights.min(axis=-1)
    depth = np.einsum("nkj,nkj->nk", weights, corners[near, :, 2])
    # Among the triangles that hold the point, the frontmost; else the nearest.
    score = np.where(slack >= -1e-9, 1e3 + depth, slack)
    best = score.argmax(axis=1)
    rows = np.arange(len(xy))
    chosen = np.clip(weights[rows, best], 0, 1)
    return triangles[near[rows, best]], chosen / chosen.sum(axis=1, keepdims=True)


# --- The lines -------------------------------------------------------------------

class _Builder:
    def __init__(self, count):
        self.count = count
        self.rows, self.columns, self.values = [], [], []
        self.size = 0
        self.faces, self.colors = [], []
        self.pinned = []

    def point(self, ids, weights, pinned=False):
        """A ribbon vertex mixed from head vertices; returns its id. A pinned
        one stays exactly on them, not lifted off the skin."""
        self.pinned.append(pinned)
        weights = np.asarray(weights, float)
        self.rows += [self.size] * len(ids)
        self.columns += list(ids)
        self.values += (weights / weights.sum()).tolist()
        self.size += 1
        return self.size - 1

    def ribbon(self, lower, upper, color):
        """Quads between two rows of ribbon vertices."""
        for i in range(len(lower) - 1):
            self.faces.append([lower[i], lower[i + 1], upper[i + 1], upper[i]])
            self.colors.append(color)

    def done(self):
        mix = coo_matrix((self.values, (self.rows, self.columns)), (self.size, self.count))
        return Strokes(mix.tocsr(), self.faces, np.array(self.colors), pinned=np.array(self.pinned, bool))


def _bezier(control, t):
    """Points on a cubic Bezier curve."""
    p = np.array(control, float)
    t = np.asarray(t)[:, None]
    return ((1 - t) ** 3 * p[0] + 3 * (1 - t) ** 2 * t * p[1] + 3 * (1 - t) * t ** 2 * p[2]
            + t ** 3 * p[3])


def to_pixels(xy, head):
    """World (x, y) -> (x, row) pixels of the front drawing."""
    origin = _to_world([(0, 0), (1, 0), (0, 1)], head)
    return np.linalg.solve((origin[1:] - origin[0]).T, (np.asarray(xy) - origin[0]).T).T


def _to_world(pixels, head):
    """(distance from FRONT_AXIS, row) in the front drawing -> world (x, y)."""
    return np.array([head.front_to_world(reference.FRONT_AXIS + x, r) for x, r in pixels])


def _on_rim(opening, xy):
    """The point of an eye opening's edge nearest world (x, y), as the index i
    of a rim segment, the fraction f along it, and the point itself."""
    a, b = opening, np.roll(opening, -1, axis=0)
    f = np.clip(np.einsum("ij,ij->i", xy - a, b - a) / np.einsum("ij,ij->i", b - a, b - a), 0, 1)
    near = a + f[:, None] * (b - a)
    i = np.linalg.norm(near - xy, axis=1).argmin()
    return i, f[i], near[i]


def _inside(points, polygon):
    """Whether a closed polygon winds round each point. Parts where the polygon
    overlaps itself count as inside."""
    x, y = points[:, :1], points[:, 1:]
    a, b = polygon, np.roll(polygon, -1, axis=0)
    side = (b[:, 0] - a[:, 0]) * (y - a[:, 1]) - (x - a[:, 0]) * (b[:, 1] - a[:, 1])
    up = (a[:, 1] <= y) & (b[:, 1] > y) & (side > 0)
    down = (b[:, 1] <= y) & (a[:, 1] > y) & (side < 0)
    return (up.sum(axis=1) - down.sum(axis=1)) != 0


def _outline(curves, spacing=SPACING / 3):
    """A closed loop of Bezier curves as a polygon, its points `spacing` apart:
    closer than the filling grid, so that the triangulation keeps its edges."""
    edge = []
    for control in curves:
        dense = _bezier(control, np.linspace(0, 1, 400))
        run = np.r_[0, np.cumsum(np.linalg.norm(np.diff(dense, axis=0), axis=1))]
        at = np.searchsorted(run, np.linspace(0, run[-1], max(int(run[-1] / spacing), 2) + 1)[:-1])
        edge.append(dense[at])
    return np.vstack(edge)


def _distance(points, polygon):
    """Distance from each point to a closed polygon's edge."""
    a, b = polygon, np.roll(polygon, -1, axis=0)
    ab = b - a
    t = np.clip(np.einsum("pij,ij->pi", points[:, None] - a[None], ab) / np.einsum("ij,ij->i", ab, ab), 0, 1)
    return np.linalg.norm(a[None] + t[..., None] * ab[None] - points[:, None], axis=-1).min(axis=1)


def _covers_rim(shape, eye, opening):
    """For each segment of the rim (from vertex i to i + 1), whether the shape
    touches it, a little out of the eye.
    shape, eye, opening: in drawing pixels."""
    a, b = opening, np.roll(opening, -1, axis=0)
    middle = (a + b) / 2
    out = np.c_[b[:, 1] - a[:, 1], a[:, 0] - b[:, 0]]
    out /= np.linalg.norm(out, axis=1)[:, None] + 1e-12
    out = np.where((np.einsum("ij,ij->i", out, middle - eye.mean(axis=0)) < 0)[:, None], -out, out)
    # Covered if the shape is there anywhere along it: at a quarter, half or
    # three quarters of the way.
    return np.any([_inside(a + f * (b - a) + LID_PROBE * out, shape) for f in (0.25, 0.5, 0.75)], axis=0)


def _dense(curves):
    """A closed loop of Bezier curves as a polygon with points DENSE apart,
    anticlockwise in the drawing's (x, row), and which points start a curve."""
    points, starts = [], []
    for control in curves:
        dense = _bezier(control, np.linspace(0, 1, 2000))
        run = np.r_[0, np.cumsum(np.linalg.norm(np.diff(dense, axis=0), axis=1))]
        at = np.searchsorted(run, np.linspace(0, run[-1], max(int(run[-1] / DENSE), 2) + 1)[:-1])
        points.append(dense[at])
        starts.append(np.arange(len(at)) == 0)
    points, starts = np.vstack(points), np.concatenate(starts)
    if _area(points) < 0:  # turn round, keeping each point's index modulo the size
        points, starts = np.roll(points[::-1], 1, axis=0), np.roll(starts[::-1], 1)
    return points, starts


def _area(polygon):
    x, y = polygon.T
    return 0.5 * np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y)


def _cut(shape, shape_starts, eye, eye_starts):
    """The outline of the shape less the eye, as (points, on the eye, start of
    a curve, where the shape's outline meets the eye's); None if nothing is
    left. Both outlines as `_dense` gives them. Where the shape's outline runs
    along the eye's, within NEAR_EYE, the eye's stands for it."""
    keep = ~_inside(shape, eye) & (_distance(shape, eye) > NEAR_EYE)
    n, m = len(shape), len(eye)
    if keep.all():
        return shape, np.zeros(n, bool), shape_starts, np.zeros(n, bool)
    if not keep.any():
        return None
    starts = [k for k in range(n) if keep[k] and not keep[k - 1]]
    nearest = lambda p: int(np.linalg.norm(eye - p, axis=1).argmin())
    parts = []  # (points, on eye, curve starts, meets)
    for r, first in enumerate(starts):
        last = first
        while keep[(last + 1) % n]:
            last = (last + 1) % n
        run = [(first + i) % n for i in range((last - first) % n + 1)]
        parts.append((shape[run], np.zeros(len(run), bool), shape_starts[run], np.zeros(len(run), bool)))
        # Along the eye from where the shape's outline goes into it to where
        # it comes out again: the way that lies inside the shape.
        start, end = nearest(shape[last]), nearest(shape[starts[(r + 1) % len(starts)]])
        ways = [[(start - i) % m for i in range((start - end) % m + 1)],
                [(start + i) % m for i in range((end - start) % m + 1)]]
        middle = lambda way: eye[way[len(way) // 2]][None]
        way = next((w for w in ways if _inside(middle(w), shape)[0] or _distance(middle(w), shape)[0] < NEAR_EYE),
                   ways[0])
        meets = np.zeros(len(way), bool)
        meets[[0, -1]] = True
        parts.append((eye[way], np.ones(len(way), bool), eye_starts[way], meets))
    return tuple(np.concatenate(column) for column in zip(*parts))


def _corners(points, starts, meets):
    """Indices of the outline's corners, and whether each turns inwards: where
    the shape's outline meets the eye's, and where two curves meet at an angle
    of more than CORNER_TURN."""
    n = len(points)
    step = 4
    before = points - np.roll(points, step, axis=0)
    after = np.roll(points, -step, axis=0) - points
    cos = np.einsum("ij,ij->i", before, after) / (
        np.linalg.norm(before, axis=1) * np.linalg.norm(after, axis=1) + 1e-12)
    sharp = cos < np.cos(np.radians(CORNER_TURN))
    corners = np.flatnonzero(meets | (starts & sharp))
    # Drop corners right next to each other (both ends of a tiny step).
    corners = [c for i, c in enumerate(corners) if i == 0 or c - corners[i - 1] > 2 * step]
    if len(corners) > 1 and (corners[0] + n - corners[-1]) <= 2 * step:
        corners = corners[:-1]
    turn = before[:, 0] * after[:, 1] - before[:, 1] * after[:, 0]
    inward = (np.sign(turn) != np.sign(_area(points))) & sharp
    return np.array(corners, int), inward[corners]


def _strips(points, corners, inward):
    """The outline cut into strips, each two sides that run from a shared
    start, to a shared end or to the two ends of a cut, as lists of indices.

    A corner that turns inwards (the eye's corner) is cut across to the
    nearest corner that is not next to it on the outline; each side of the cut
    is then a strip from its furthest corner to the cut. Without such a
    corner, the outline is one strip between its two furthest corners."""
    n = len(points)
    path = lambda a, b: [(a + i) % n for i in range((b - a) % n + 1)]
    if inward.any() and len(corners) > 3:
        k = int(np.flatnonzero(inward)[0])
        cut = corners[k]
        others = [corners[i] for i in range(len(corners)) if (i - k) % len(corners) not in (0, 1, len(corners) - 1)]
        other = min(others, key=lambda c: np.linalg.norm(points[c] - points[cut]))
        strips = []
        for a, b in ((cut, other), (other, cut)):
            way = path(a, b)
            inner = [c for c in corners if c in way[1:-1]]
            middle = (points[a] + points[b]) / 2
            far = max(inner or way[1:-1], key=lambda c: np.linalg.norm(points[c] - middle))
            i = way.index(far)
            strips.append((way[:i + 1][::-1], way[i:]))
        return strips
    if len(corners) >= 2:
        pairs = [(a, b) for a in corners for b in corners if a < b]
        a, b = max(pairs, key=lambda p: np.linalg.norm(points[p[0]] - points[p[1]]))
    else:
        a = int(np.linalg.norm(points - points.mean(axis=0), axis=1).argmax())
        b = int(np.linalg.norm(points - points[a], axis=1).argmax())
    return [(path(a, b), path(b, a)[::-1])]


def _end_key(points, on_eye, i, opening):
    """The key of an outline point that ends a side: the rim vertex it lies
    on, if any, so that the line uses that very vertex."""
    if on_eye[i]:
        gap = np.linalg.norm(opening - points[i], axis=1)
        if gap.min() < ON_RIM:
            return ("rim", int(gap.argmin()))
    return ("outline", i)


def _side(points, on_eye, way, opening):
    """A side of a strip: (keys, positions in the drawing, on the eye). Along
    the eye, its points are the rim's own vertices (key ("rim", index in the
    rim)); elsewhere it is sampled about SIDE_SPACING apart. Its ends are the
    rim vertex they lie on or keep their index in the outline as key, so that
    strips that share them share the vertex. opening: the rim, in pixels."""
    ends = [_end_key(points, on_eye, i, opening) for i in (way[0], way[-1])]
    place = lambda key: opening[key[1]] if key[0] == "rim" else points[key[1]]
    keys, positions, eye = [ends[0]], [place(ends[0])], [on_eye[way[0]]]
    if on_eye[way[1:-1]].mean() > 0.5 if len(way) > 2 else False:
        # The rim vertices along it, in order.
        line = points[way]
        gap = np.linalg.norm(opening[:, None] - line[None], axis=-1)
        along = gap.argmin(axis=1)
        inside = np.flatnonzero((gap.min(axis=1) < ON_RIM) & (along > 0) & (along < len(way) - 1))
        for v in inside[np.argsort(along[inside])]:
            if ("rim", int(v)) not in ends:
                keys.append(("rim", int(v)))
                positions.append(opening[v])
                eye.append(True)
    else:
        run = np.r_[0, np.cumsum(np.linalg.norm(np.diff(points[way], axis=0), axis=1))]
        count = max(int(round(run[-1] / SIDE_SPACING)), 1)
        for k, d in enumerate(np.linspace(0, run[-1], count + 1)[1:-1], start=1):
            j = min(np.searchsorted(run, d, side="right") - 1, len(way) - 2)
            f = (d - run[j]) / max(run[j + 1] - run[j], 1e-12)
            keys.append(("side", id(way), k))
            positions.append((1 - f) * points[way[j]] + f * points[way[j + 1]])
            eye.append(on_eye[way[j]] and on_eye[way[j + 1]])
    keys.append(ends[1])
    positions.append(place(ends[1]))
    eye.append(on_eye[way[-1]])
    return keys, np.array(positions), np.array(eye)


def _inset(eye_side, other, outline):
    """A row just inside a strip's side along the eye: each of its points moved
    INSET into the line, or less where the line is narrow. Where the side ends
    at the other side, the row ends there too; where it ends at a cut across
    the line, on the cut. Returns (keys, positions)."""
    keys, positions, _ = eye_side
    other_keys, other_positions, _ = other
    width = lambda p: np.linalg.norm(other_positions - p, axis=1).min()
    tangent = np.gradient(positions, axis=0)
    normal = np.c_[-tangent[:, 1], tangent[:, 0]] / (np.linalg.norm(tangent, axis=1)[:, None] + 1e-12)
    probe = positions + 0.05 * normal
    normal *= np.where(_inside(probe, outline), 1, -1)[:, None]
    row_keys, row_positions = [], []
    for k in range(len(keys)):
        if k in (0, len(keys) - 1):
            end, other_end = keys[k], other_keys[0 if k == 0 else -1]
            if end == other_end:  # the two sides meet here
                row_keys.append(end)
                row_positions.append(positions[k])
                continue
            # On the cut from this end to the other side's end.
            across = other_positions[0 if k == 0 else -1] - positions[k]
            step = min(INSET, 0.4 * np.linalg.norm(across))
            row_keys.append(("cut", end, other_end))
            row_positions.append(positions[k] + step * across / (np.linalg.norm(across) + 1e-12))
            continue
        row_keys.append(("inset", keys[k]))
        row_positions.append(positions[k] + min(INSET, 0.4 * width(positions[k])) * normal[k])
    return row_keys, np.array(row_positions)


def _zigzag(first, second):
    """Triangles across a strip between two sides (lists of keys with the
    fraction of the way along each), advancing on the side that is behind."""
    (a, fa), (b, fb) = first, second
    i = j = 0
    triangles = []
    while i < len(a) - 1 or j < len(b) - 1:
        if j == len(b) - 1 or (i < len(a) - 1 and fa[i + 1] <= fb[j + 1]):
            triangle = (a[i], a[i + 1], b[j])
            i += 1
        else:
            triangle = (a[i], b[j + 1], b[j])
            j += 1
        if len(set(triangle)) == 3:
            triangles.append(triangle)
    return triangles


def _fill(builder, curves, eye_curves, color, face, triangles, head, rim):
    """The shape inside a closed loop of Bezier curves, less the eye opening,
    placed on the face where the front drawing has it.

    Triangulated in the drawing: the outline left after cutting out the eye is
    split into strips at its corners (see `_strips`), each side of a strip is
    sampled at about equal steps, and triangles zigzag across. Along the eye,
    a side's points are the vertices of the opening's rim, which lies on the
    eye's outline: the line shares them with the opening. The other points go
    on the skin under them, seen from the front.
    Returns which segments of the rim the shape covers."""
    shape, shape_starts = _dense(curves)
    eye, eye_starts = _dense(eye_curves)
    cut = _cut(shape, shape_starts, eye, eye_starts)
    opening = face[rim, :2]
    opening_pixels = to_pixels(opening, head)
    if cut is not None:
        points, on_eye, starts, meets = cut
        corners, inward = _corners(points, starts, meets)
        place, eye_flag, triangles_by_key = {}, {}, []
        fraction = lambda positions: (lambda run: run / max(run[-1], 1e-12))(
            np.r_[0, np.cumsum(np.linalg.norm(np.diff(positions, axis=0), axis=1))])
        for one, two in _strips(points, corners, inward):
            sides = []
            for way in (one, two):
                keys, positions, eyes = _side(points, on_eye, way, opening_pixels)
                for key, p, e in zip(keys, positions, eyes):
                    place[key], eye_flag[key] = p, e
                sides.append((keys, positions, eyes))
            # A side along the eye gets a row just inside it, so that the line
            # rises off the skin right away from the rim it shares.
            if sides[1][2][1:-1].mean() > 0.5 if len(sides[1][0]) > 2 else False:
                sides = sides[::-1]
            if len(sides[0][0]) > 2 and sides[0][2][1:-1].mean() > 0.5:
                row = _inset(sides[0], sides[1], points)
                for key, p in zip(*row):
                    place[key], eye_flag[key] = p, False
                triangles_by_key += _zigzag((sides[0][0], fraction(sides[0][1])), (row[0], fraction(row[1])))
                triangles_by_key += _zigzag((row[0], fraction(row[1])), (sides[1][0], fraction(sides[1][1])))
            else:
                triangles_by_key += _zigzag(*[(keys, fraction(positions)) for keys, positions, _ in sides])

        keys = list(place)
        index = {key: i for i, key in enumerate(keys)}
        world = _to_world(np.array([place[k] for k in keys]), head)
        to_rim = np.array([eye_flag[k] for k in keys]) | _inside(world, opening)
        on_vertex = np.array([key[0] == "rim" for key in keys])
        to_rim &= ~on_vertex
        loose = ~to_rim & ~on_vertex
        vertex = np.zeros(len(keys), int)
        if loose.any():
            ids, weights = attach_front(world[loose], face, triangles)
            vertex[loose] = [builder.point(i, w) for i, w in zip(ids, weights)]
        for k in np.flatnonzero(on_vertex):
            vertex[k] = builder.point([rim[keys[k][1]]], [1.0], pinned=True)
        for k in np.flatnonzero(to_rim):
            i, f, _ = _on_rim(opening, world[k])
            vertex[k] = builder.point([rim[i], rim[(i + 1) % len(rim)]], [1 - f + 1e-9, f + 1e-9],
                                      pinned=True)
        for triangle in triangles_by_key:
            t = [index[k] for k in triangle]
            a, b, c = world[t]
            if np.cross(b - a, c - a) < 0:  # facing the viewer: anticlockwise in world (x, y)
                t = t[::-1]
            builder.faces.append([vertex[i] for i in t])
            builder.colors.append(color)

    return _covers_rim(_outline(curves), _outline(eye_curves), opening_pixels)


def opening_outline(eye, surface, head):
    """The drawn outline of an opening (the right eye or the mouth), for
    HeadLayout.even: points on the sphere round it, and the indices of its
    leftmost and rightmost corner (of the points where its curves meet)."""
    corners = np.array([c["points"][0][0] for c in eye])
    pixels, starts = [], []
    for c in eye:
        starts.append(sum(len(p) for p in pixels))
        pixels.append(_bezier(c["points"], np.linspace(0, 1, OUTLINE_SAMPLES, endpoint=False)))
    xy = _to_world(np.vstack(pixels), head)
    # Searching from the directions to the plane z = 1, as the layout is made,
    # keeps away from points on the back of the head seen at the same place.
    points = on_face(surface, xy, start=np.c_[xy, np.ones(len(xy))])
    return points, starts[corners.argmin()], starts[corners.argmax()]


def _probes(line_xy, line_triangles, face, faces):
    """Where the skin could come through the line triangles between their
    vertices, seen from the front: the skin's vertices under a triangle, and
    where a triangle's edge crosses an edge of the skin. As in Strokes.probes.

    line_xy: the line vertices' world (x, y); face, faces: the skin mesh."""
    line_ids, line_weights, skin_ids, skin_weights = [], [], [], []
    corners = line_xy[line_triangles]
    used = np.unique(np.concatenate([np.asarray(f) for f in faces]))
    # Skin vertices inside a triangle.
    tree = cKDTree(corners.mean(axis=1))
    reach = np.linalg.norm(corners - corners.mean(axis=1, keepdims=True), axis=-1).max()
    for v, near in zip(used, tree.query_ball_point(face[used, :2], reach)):
        for t in near:
            a, b, c = corners[t]
            m = np.array([b - a, c - a]).T
            if abs(np.linalg.det(m)) < 1e-15:
                continue
            u, w = np.linalg.solve(m, face[v, :2] - a)
            if u >= 0 and w >= 0 and u + w <= 1:
                line_ids.append(line_triangles[t])
                line_weights.append([1 - u - w, u, w])
                skin_ids.append([v, v])
                skin_weights.append([1.0, 0.0])
    # Crossing edges.
    line_edges = np.unique(np.sort(np.vstack([line_triangles[:, [0, 1]], line_triangles[:, [1, 2]],
                                              line_triangles[:, [2, 0]]]), axis=1), axis=0)
    # The skin's edges as drawn: quads are drawn as two triangles, from their
    # first corner, and bend along that diagonal too.
    skin_edges, _ = face_edges([[f[0], f[i], f[i + 1]] for f in faces for i in range(1, len(f) - 1)])
    mid = face[skin_edges, :2].mean(axis=1)
    half = np.linalg.norm(face[skin_edges[:, 0], :2] - face[skin_edges[:, 1], :2], axis=1).max() / 2
    tree = cKDTree(mid)
    for (i, j), near in zip(line_edges, tree.query_ball_point(line_xy[line_edges].mean(axis=1),
                                                             half + reach)):
        if not near:
            continue
        p, r = line_xy[i], line_xy[j] - line_xy[i]
        e = skin_edges[near]
        q, d = face[e[:, 0], :2], face[e[:, 1], :2] - face[e[:, 0], :2]
        den = r[0] * d[:, 1] - r[1] * d[:, 0]
        ok = np.abs(den) > 1e-15
        den = np.where(ok, den, 1)
        t = ((q[:, 0] - p[0]) * d[:, 1] - (q[:, 1] - p[1]) * d[:, 0]) / den
        u = ((q[:, 0] - p[0]) * r[1] - (q[:, 1] - p[1]) * r[0]) / den
        for k in np.flatnonzero(ok & (t > 0) & (t < 1) & (u > 0) & (u < 1)):
            line_ids.append([i, j, j])
            line_weights.append([1 - t[k], t[k], 0.0])
            skin_ids.append(e[k])
            skin_weights.append([1 - u[k], u[k]])
    return (np.array(line_ids, int).reshape(-1, 3), np.array(line_weights).reshape(-1, 3),
            np.array(skin_ids, int).reshape(-1, 2), np.array(skin_weights).reshape(-1, 2))


def build(faces, face, head, eye_rims, mirror, lines):
    """The lines around both eyes.

    faces: of the face, without the eyelid rows; face: positions of its
    vertices, as shown.
    eye_rims: (right, left) rims.
    mirror: id of each head vertex's mirror image, eyelid rows included.
    lines: the shapes, as reference.load_lines gives them.
    """
    triangles = np.array([[f[0], f[i], f[i + 1]] for f in faces for i in range(1, len(f) - 1)])
    # Only the triangles that face the front view.
    p = face[triangles]
    facing = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])[:, 2] > 0
    triangles = triangles[facing & (p[:, :, 0].mean(axis=1) > -0.05)]  # and the right side
    eye = [np.array(c["points"], float) for c in lines["eye"]]

    builder = _Builder(len(mirror))
    lid = np.zeros(len(eye_rims[0]), bool)
    for name in reference.LINE_NAMES:
        loop = [np.array(c["points"], float) for c in lines[name]]
        covers = _fill(builder, loop, eye, COLORS[name], face, triangles, head, eye_rims[0])
        if name == "lash":
            lid = covers
    right = builder.done()

    # The left side: the same mixes of the mirrored vertices, wound the other way.
    left = csr_matrix((right.mix.data, mirror[right.mix.indices], right.mix.indptr),
                      shape=right.mix.shape)
    size = right.mix.shape[0]
    faces_both = right.faces + [[i + size for i in f[::-1]] for f in right.faces]
    mix = vstack([right.mix, left]).tocsr()
    # Each side on its own geometry: a mirrored quad need not be drawn with
    # the mirrored diagonal.
    line_triangles = np.array([[f[0], f[i], f[i + 1]] for f in faces_both for i in range(1, len(f) - 1)])
    skin = [f for f in faces if np.cross(face[f[1]] - face[f[0]], face[f[2]] - face[f[0]])[2] > 0]
    probes = _probes((mix[:, :len(face)] @ face)[:, :2], line_triangles, face, skin)
    return Strokes(mix, faces_both, np.vstack([right.colors] * 2), lid, probes,
                   np.r_[right.pinned, right.pinned])
