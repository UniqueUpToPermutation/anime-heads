"""Evens out the mesh lines without changing the shape they lie on.

The control points define a surface: a function from directions on the sphere to
points on the face. `even_loops` slides the vertices along that surface until
every mesh line runs straight and has equal spacing on both sides. `Smoother`
then optionally irons out small bumps in the surface itself.

`HeadLayout` applies this to the head.
"""
from collections import defaultdict

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import splu
from scipy.spatial import cKDTree

from mesh import (LIP, NOSE_TIP, base_mesh, eyelid_point, face_edges, lip_point,
                  midline_point, subdivide, unit)

ON_MIDLINE = 1e-9
RIM_STIFFNESS = 4  # how strongly vertices on the edge of an opening stay evenly spaced
SPOKE_STIFFNESS = 1  # how strongly lines leave an opening at a right angle
CARRY = (0.08, 0.35)  # how far round an opening put on its outline the vertices go along
MAX_SMOOTHING = 1 / 0.03  # strength of `Smoother` at amount 1


class Lines:
    """The mesh lines, as springs that pull each vertex between its neighbours.

    Every spring lists a vertex, its neighbours and their weights: the residual
    is sum(weight * neighbour) - vertex.
    """

    def __init__(self, faces, count, fixed):
        self.count = count
        self.fixed = fixed
        edges, uses = face_edges(faces)
        self.edges = edges
        neighbours = defaultdict(list)
        for a, b in edges.tolist():
            neighbours[a].append(b)
            neighbours[b].append(a)
        sharing = defaultdict(set)  # faces around each edge
        for i, f in enumerate(faces):
            for a, b in zip(f, f[1:] + f[:1]):
                sharing[a, b].add(i)
                sharing[b, a].add(i)

        rim = edges[uses == 1].tolist()
        self.rims = self._chain(rim)
        rim_neighbours = defaultdict(list)
        for a, b in rim:
            rim_neighbours[a].append(b)
            rim_neighbours[b].append(a)

        # Vertices on an opening: id, the two next to it there, the one outwards.
        self.spokes = np.array([
            [v, *near, *(set(neighbours[v]) - set(near))] for v, near in rim_neighbours.items()])

        springs = []
        for v in range(count):
            around = neighbours[v]
            if v in rim_neighbours:
                # A spring at a sharp corner would pull its neighbours into it.
                if v not in fixed:
                    springs.append((v, rim_neighbours[v]))
            elif len(around) == 4:
                # Opposite neighbours share no face with each other's edge.
                a = around[0]
                b, = [n for n in around[1:] if not sharing[v, a] & sharing[v, n]]
                springs.append((v, [a, b]))
                springs.append((v, [n for n in around if n not in (a, b)]))
            else:
                springs.append((v, around))
        self.center = np.array([v for v, _ in springs])
        loop_of = {v: i for i, loop in enumerate(self.rims) for v in loop.tolist()}
        self.loop = np.array([loop_of.get(v, -1) for v in self.center.tolist()])
        self.row = np.concatenate([[i] * len(n) for i, (_, n) in enumerate(springs)])
        self.neighbour = np.concatenate([n for _, n in springs]).astype(int)
        self.share = np.concatenate([[1 / len(n)] * len(n) for _, n in springs])

        self.corners = np.array([[f[i - 1], f[i], f[(i + 1) % len(f)]]
                                 for f in faces for i in range(len(f))])

    @staticmethod
    def _chain(rim):
        """Order the open edges into closed loops of vertices."""
        follow = defaultdict(list)
        for a, b in rim:
            follow[a].append(b)
            follow[b].append(a)
        loops, seen = [], set()
        for start in list(follow):
            if start in seen:
                continue
            loop, previous, current = [], None, start
            while current not in seen:
                seen.add(current)
                loop.append(current)
                previous, current = current, next(
                    n for n in follow[current] if n != previous)
            loops.append(np.array(loop))
        return loops

    def matrix(self, positions):
        """Sparse (springs x vertices) matrix of residuals, each relative to the
        local edge length so that small quads count as much as large ones.

        Along an opening it is relative to the average edge there instead.
        Otherwise squeezing edges together would cost almost nothing, and the
        vertices would bunch up."""
        length = np.linalg.norm(positions[self.neighbour] - positions[self.center[self.row]], axis=1)
        scale = 1 / np.bincount(self.row, self.share * length)
        for i, loop in enumerate(self.rims):
            closed = positions[np.append(loop, loop[0])]
            average = np.linalg.norm(np.diff(closed, axis=0), axis=1).mean()
            scale[self.loop == i] = RIM_STIFFNESS / average
        rows = np.concatenate([self.row, np.arange(len(self.center))])
        columns = np.concatenate([self.neighbour, self.center])
        values = np.concatenate([self.share * scale[self.row], -scale])
        return coo_matrix((values, (rows, columns)), (len(self.center), self.count)).tocsr()

    def lean(self, positions):
        """How badly the lines leave an opening, as (3 x 3 matrices M, vectors t),
        one per spoke: the residual is M (outer - vertex) - t.

        A line should leave at a right angle. At a sharp corner it should point
        straight out, and be as long as the lines next to it. Otherwise the loops
        bunch up there."""
        v, a, b, outer = positions[self.spokes].transpose(1, 0, 2)
        length = np.linalg.norm(outer - v, axis=1)
        tangent = unit(b - a)
        matrix = np.einsum("ni,nj->nij", tangent, tangent) / length[:, None, None]
        target = np.zeros_like(v)

        corner = np.flatnonzero(np.isin(self.spokes[:, 0], self.fixed))
        spoke_at = np.zeros(self.count, int)
        spoke_at[self.spokes[:, 0]] = np.arange(len(self.spokes))
        beside = length[spoke_at[self.spokes[corner, 1:3]]].mean(axis=1)
        matrix[corner] = np.eye(3) / beside[:, None, None]
        target[corner] = unit(2 * v - a - b)[corner]
        return SPOKE_STIFFNESS * matrix, SPOKE_STIFFNESS * target

    def folded(self, sphere_points):
        """Which face corners are turned inside out on the sphere."""
        a, b, c = sphere_points[self.corners].transpose(1, 0, 2)
        return np.einsum("ij,ij->i", np.cross(b - a, c - a), a + b + c) <= 0


def _rim_curves(lines, sphere_points):
    """A smooth closed curve through each opening's edge, by position index."""
    curves = []
    for loop in lines.rims:
        closed = np.append(loop, loop[0])
        curves.append(CubicSpline(np.arange(len(closed)), sphere_points[closed], bc_type="periodic"))
    return curves


class _Path:
    """A closed path through points, called like a periodic CubicSpline: by
    position (point index, fractions in between) and derivative 0 or 1."""

    def __init__(self, points):
        self.points = np.vstack([points, points[:1]])
        self.size = len(points)

    def __call__(self, place, derivative=0):
        place = np.mod(place, self.size)
        i = np.minimum(np.floor(place).astype(int), self.size - 1)
        a, b = self.points[i], self.points[i + 1]
        if derivative:
            return b - a
        return a + (place - i)[:, None] * (b - a)


def _arc(loop, start, end, step):
    """Positions in a closed loop from index start to index end, by step."""
    n = len(loop)
    out = [start]
    while out[-1] != end:
        out.append((out[-1] + step) % n)
    return out


def _onto_outline(s, loop, inner, outer, outline):
    """Puts the vertices of an opening's rim on its drawn outline: the corners
    on the outline's corners, the others evenly along the upper and lower parts.
    outline: (points on the sphere, closed; index of inner and outer corner).
    Returns the _Path to slide along and each rim vertex's place on it."""
    points, inner_at, outer_at = outline
    path = _Path(points)
    loop_list = loop.tolist()
    i, o = loop_list.index(inner), loop_list.index(outer)
    rim_arcs = [_arc(loop_list, i, o, step) for step in (1, -1)]
    path_arcs = [(_arc(list(range(len(points))), inner_at, outer_at, step), step) for step in (1, -1)]
    # The higher part of the rim goes on the higher part of the outline.
    height = lambda p, arc: p[arc[1:-1], 1].mean()
    if (height(s[loop], rim_arcs[0]) > height(s[loop], rim_arcs[1])) != \
            (height(points, path_arcs[0][0]) > height(points, path_arcs[1][0])):
        path_arcs.reverse()
    places = np.zeros(len(loop))
    for rim_arc, (arc, path_step) in zip(rim_arcs, path_arcs):
        # Arc length along that part, from the inner corner.
        run = np.r_[0, np.cumsum(np.linalg.norm(np.diff(points[arc], axis=0), axis=1))]
        for k, r in zip(rim_arc, np.linspace(0, run[-1], len(rim_arc))):
            j = min(np.searchsorted(run, r, side="right") - 1, len(arc) - 2)
            f = (r - run[j]) / max(run[j + 1] - run[j], 1e-12)
            # Positions run the other way round the path when path_step is -1.
            places[k] = arc[j] + path_step * f
    places = np.mod(places, len(points))
    s[loop] = unit(path(places))
    return path, places


def _carry(s, before, placed, lines, midline):
    """Moves the vertices round the rims just put on their outlines (placed)
    along with them, so no face turns over: as the nearby rim vertices moved,
    fully up to CARRY[0] away and fading out by CARRY[1].
    Changes s; before: the positions before the rims moved."""
    still = np.zeros(len(s), bool)
    still[np.concatenate(lines.rims)] = True
    still[lines.fixed] = True
    free = np.flatnonzero(~still)
    distance, nearest = cKDTree(before[placed]).query(before[free], k=8)
    weight = 1 / np.maximum(distance, 1e-9) ** 2
    weight /= weight.sum(axis=1, keepdims=True)
    near, far = CARRY
    f = np.clip((far - distance[:, 0]) / (far - near), 0, 1)
    fade = f * f * (3 - 2 * f)
    move = fade[:, None] * np.einsum("vk,vkd->vd", weight, (s[placed] - before[placed])[nearest])
    move[midline[free], 0] = 0
    s[free] = unit(before[free] + move)
    s[midline] = unit(s[midline] * (0, 1, 1))


def even_loops(sphere_points, lines, surface, steps=15, outlines=None):
    """Slide the vertices along the surface until the mesh lines are even.

    surface: maps directions on the sphere to points on the face.
    Fixed vertices stay where they are, vertices on the edge of an opening slide
    along that edge, and vertices on the midline stay on it.
    outlines: optional drawn outlines for some openings, {(inner corner,
    outer corner): (points on the sphere, inner index, outer index)}; the
    opening with those corner vertices is put on it and slides along it.
    """
    fixed = lines.fixed
    s = sphere_points.copy()
    count = len(s)
    midline = np.abs(s[:, 0]) < ON_MIDLINE
    curves = _rim_curves(lines, s)
    places = [np.arange(len(loop), dtype=float) for loop in lines.rims]
    placed = []
    for (inner, outer), outline in (outlines or {}).items():
        k = next(k for k, loop in enumerate(lines.rims) if inner in loop and outer in loop)
        curves[k], places[k] = _onto_outline(s, lines.rims[k], inner, outer, outline)
        placed.append(lines.rims[k])
    if placed:
        _carry(s, sphere_points, np.concatenate(placed), lines, midline)
    on_rim = np.zeros(count, bool)
    on_rim[np.concatenate(lines.rims)] = True

    # Two directions of movement per vertex; a locked one is left out.
    locked = np.zeros((count, 2), bool)
    locked[fixed] = True
    locked[midline, 0] = True
    locked[on_rim, 1] = True
    locked[on_rim & midline] = True
    moving = np.flatnonzero(~locked.ravel())

    small = 1e-4
    folded = lines.folded(s)
    for _ in range(steps):
        up = np.where(np.abs(s[:, 1:2]) < 0.9, [[0, 1.0, 0]], [[0, 0, 1.0]])
        across = unit(np.cross(up, s))
        across[midline] = (1, 0, 0)
        along = np.cross(s, across)
        for loop, curve, place in zip(lines.rims, curves, places):
            across[loop] = unit(curve(place, 1))

        p = surface(s)
        slope = np.stack([(surface(unit(s + small * d)) - surface(unit(s - small * d))) / (2 * small)
                          for d in (across, along)], axis=1)
        springs = lines.matrix(p)
        normal, gradient = 0, 0
        for axis in range(3):
            to_position = coo_matrix(
                (slope[:, :, axis].ravel(), (np.repeat(np.arange(count), 2), np.arange(2 * count))),
                (count, 2 * count)).tocsr()[:, moving]
            j = springs @ to_position
            normal = normal + j.T @ j
            gradient = gradient + j.T @ (springs @ p[:, axis])
        # The same for the lines that leave an opening.
        lean, target = lines.lean(p)
        inner, outer = lines.spokes[:, 0], lines.spokes[:, 3]
        n = len(inner)
        rows = np.arange(3 * n).reshape(n, 3, 1).repeat(2, axis=2)
        values, columns = [], []
        for ids, sign in ((inner, -1), (outer, 1)):
            values.append(sign * np.einsum("nij,ndj->nid", lean, slope[ids]))
            columns.append(np.broadcast_to((2 * ids[:, None] + [0, 1])[:, None], (n, 3, 2)))
        j = coo_matrix((np.ravel(values), (np.ravel([rows, rows]), np.ravel(columns))),
                       (3 * n, 2 * count)).tocsr()[:, moving]
        normal = normal + j.T @ j
        residual = np.einsum("nij,nj->ni", lean, p[outer] - p[inner]) - target
        gradient = gradient + j.T @ residual.ravel()
        damping = 1e-3 * normal.diagonal().mean()
        move = np.zeros(2 * count)
        move[moving] = -splu((normal + damping * diags(np.ones(len(moving)))).tocsc()).solve(gradient)
        move = move.reshape(-1, 2)

        # Never move further than a fraction of the shortest edge.
        a, b = lines.edges.T
        length = np.linalg.norm(s[a] - s[b], axis=1)
        shortest = np.full(count, np.inf)
        np.minimum.at(shortest, a, length)
        np.minimum.at(shortest, b, length)
        distance = np.linalg.norm(move, axis=1)
        move *= np.minimum(0.6, 0.4 * shortest / np.maximum(distance, 1e-12))[:, None]

        for _ in range(20):  # shorten the step wherever it would fold a face
            trial = unit(s + move[:, :1] * across + move[:, 1:] * along)
            trial[midline, 0] = 0
            trial[fixed] = s[fixed]
            trial_places = []
            for loop, curve, place in zip(lines.rims, curves, places):
                speed = np.linalg.norm(curve(place, 1), axis=1)
                new_place = place + move[loop, 0] / speed
                free = ~locked[loop, 0]
                trial[loop[free]] = unit(curve(new_place[free]))
                trial_places.append(np.where(free, new_place, place))
            trial_folded = lines.folded(trial)
            new_folds = trial_folded & ~folded
            if not new_folds.any():
                s, places, folded = trial, trial_places, trial_folded
                break
            move[np.unique(lines.corners[new_folds])] *= 0.5
        else:
            break
    return s


class Smoother:
    """Irons out small bumps, keeping openings and fixed vertices in place."""

    def __init__(self, lines, positions, amount, density=1):
        self.amount = amount
        if amount == 0:
            return
        springs = lines.matrix(positions)
        bending = springs.T @ springs
        # Halving the edges takes 2^4 times the strength for the same effect.
        strength = MAX_SMOOTHING * amount * 16 ** (density - 1)
        hold = np.full(lines.count, bending.diagonal().mean() / strength)
        hold[np.concatenate(lines.rims)] *= 1e6
        hold[lines.fixed] *= 1e6
        self.hold = hold[:, None]
        self.solve = splu((bending + diags(hold)).tocsc()).solve

    def __call__(self, positions):
        return positions if self.amount == 0 else self.solve(self.hold * positions)


class HeadLayout:
    """The head's faces, and where its vertices go on a given surface."""

    def __init__(self, density):
        self.levels = []  # (vertices, faces, lines), coarse to fine
        v, faces = base_mesh()
        self.fixed = self._fixed(v)
        for level in range(density):
            if level:
                v, faces = subdivide(v, faces)  # keeps the ids of the old vertices
            self.levels.append((v, faces, Lines(faces, len(v), self.fixed)))
        _, self.faces, self.lines = self.levels[-1]

    @staticmethod
    def _fixed(v):
        """The tip of the nose and the corners of the eyes and mouth."""
        points = np.array([midline_point(NOSE_TIP), eyelid_point(0), eyelid_point(1 / 2),
                           lip_point(LIP / 2)])
        points = np.vstack([points, points[1:] * (-1, 1, 1)])
        distance = np.linalg.norm(v[:, None] - points[None], axis=-1)
        assert distance.min(axis=0).max() < 1e-6, "a fixed point has no vertex"
        return distance.argmin(axis=0)

    def even(self, surface, eye=None, mouth=None):
        """Evenly spread vertices, as points on the sphere. Always starts from
        the same layout, so the result depends only on the surface.

        eye: optional drawn outline of the right eye opening, as points on the
        sphere round it (closed) and the indices of its inner and outer corner.
        The left eye gets its mirror image.
        mouth: optional drawn outline of the mouth, the same way, with the
        indices of its left and right corner."""
        outlines = {}
        if eye is not None:
            points, inner_at, outer_at = eye
            right_outer, right_inner = self.fixed[1], self.fixed[2]
            left_outer, left_inner = self.fixed[4], self.fixed[5]
            outlines[(right_inner, right_outer)] = (points, inner_at, outer_at)
            outlines[(left_inner, left_outer)] = (points * (-1, 1, 1), inner_at, outer_at)
        if mouth is not None:
            outlines[(self.fixed[6], self.fixed[3])] = mouth
        v, faces, lines = self.levels[0]
        s = even_loops(v, lines, surface, outlines=outlines)
        for _, finer_faces, finer_lines in self.levels[1:]:
            s, _ = subdivide(s, faces)
            s = even_loops(s, finer_lines, surface, steps=5, outlines=outlines)
            faces = finer_faces
        return s

    def smoother(self, positions, amount):
        return Smoother(self.lines, positions, amount, density=len(self.levels))
