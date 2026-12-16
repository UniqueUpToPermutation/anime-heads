"""The head rebuilt from the feature lines (head_lines.py): the reference's
own mesh layout, every vertex on a line put where the line says, and the rest
filled in smoothly.

The fill starts from the head sphere: the age 4 model's layout (the same
layout, numbered differently) pushed out onto it, so only the arrangement of
its vertices is used. Each line vertex's move off the sphere is known; the
moves of the others are filled in as smoothly as the mesh allows (a
biharmonic fill on the mesh's graph). The ears are left as holes, cut along
the loop round each ear, and the inside of the mouth and the teeth and tongue
are left out.

The centre line can come from the drawn profile (profile_editor.py).
"""
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spl

import head_lines as L

ROOT = Path(__file__).resolve().parent
TEMPLATE_AGE = 4  # whose layout is spread over the sphere

def model(age):
    return L.ROOT / f"references/AnimeMaleBaseMeshAge_{age}/AnimeMaleBaseMeshAge_{age}.obj"


def mirror_of(skin):
    from scipy.spatial import cKDTree
    return cKDTree(skin.V).query(skin.V * (-1, 1, 1))[1]


# Single points fixed besides the lines (each with its mirror), by vertex
# number: the lower cheek is the best point the --points search found once
# the neck loop was in.
POINTS = {"lower cheek": 1584}

def flood(skin, seeds, walls):
    seen = set(seeds) - set(walls)
    todo = list(seen)
    while todo:
        i = todo.pop()
        for j in skin.adj[i]:
            if j not in seen and j not in walls:
                seen.add(j)
                todo.append(j)
    out = np.zeros(len(skin.V), bool)
    out[list(seen)] = True
    return out


def ears(skin, lines, mirror):
    """The ears: inside each loop round the ear (the loop itself stays)."""
    loop = lines["round the ear"]
    tip = int(np.argmax(skin.V[:, 0]))  # the right ear sticks out furthest
    right = flood(skin, [tip], set(loop))
    return right | right[mirror]


def mouth_inside(skin, lines):
    """The inside of the mouth: the skin behind the loop where the lips meet,
    reached from the upper lip's edge away from the face."""
    loop = lines["round the lips"]
    edge = loop[0]  # the upper lip's edge, on the centre line
    face = set(lines["nose to top lip"])
    seeds = [j for j in skin.adj[edge] if j not in face and j not in loop and abs(skin.V[j, 0]) < 1e-5]
    return flood(skin, seeds, set(loop))


def main_piece(skin):
    """The skin proper: its largest connected piece (the others are the
    teeth and the tongue)."""
    best = None
    seen = np.zeros(len(skin.V), bool)
    for s in range(len(skin.V)):
        if seen[s]:
            continue
        piece = flood(skin, [s], set())
        seen |= piece
        if best is None or piece.sum() > best.sum():
            best = piece
    return best


def smooth_fill(skin, keep, values, known):
    """Values for the kept vertices: known ones as given, the rest minimising
    the squared graph Laplacian (over the kept part of the mesh)."""
    idx = np.flatnonzero(keep)
    where = -np.ones(len(skin.V), int)
    where[idx] = np.arange(len(idx))
    rows, cols, vals = [], [], []
    for k, i in enumerate(idx):
        nb = [where[j] for j in skin.adj[i] if keep[j]]
        rows += [k] * (len(nb) + 1)
        cols += [k] + nb
        vals += [1.0] + [-1.0 / len(nb)] * len(nb)
    n = len(idx)
    Lap = sp.csr_matrix((vals, (rows, cols)), shape=(n, n))
    Q = (Lap.T @ Lap).tocsr()
    fixed = where[np.flatnonzero(known & keep)]
    free = np.setdiff1d(np.arange(n), fixed)
    out = values.copy()
    solve = spl.factorized(Q[free][:, free].tocsc())
    rhs = -(Q[free][:, fixed] @ values[idx[fixed]])
    out[idx[free]] = np.column_stack([solve(rhs[:, c]) for c in range(values.shape[1])])
    return out



def corresponding(skin, other):
    """For each vertex of skin, the matching vertex of other, when the two
    heads have the same layout (numbered differently is fine). The skin is
    in a few separate pieces; for each, start from one of its faces and each
    candidate face of other near the same place, in each of its turns, and
    spread out across shared edges, face by face. The first start that
    matches the whole piece consistently is taken."""
    from collections import deque
    from scipy.spatial import cKDTree

    def edge_map(s):
        m = {}
        for k, f in enumerate(s.F):
            for c in range(len(f)):
                m[(f[c], f[(c + 1) % len(f)])] = (k, c)  # directed edge -> face, corner
        return m

    ea, eb = edge_map(skin), edge_map(other)
    cb = cKDTree(np.array([other.V[f].mean(0) for f in other.F]))
    match = -np.ones(len(skin.V), int)
    matched = set()

    def grow(seed, g, turn):
        part, done, todo = {}, {seed: (g, turn)}, deque([seed])
        while todo:
            k = todo.popleft()
            gk, tk = done[k]
            f, h = skin.F[k], other.F[gk]
            if len(f) != len(h):
                return None
            for c in range(len(f)):
                i, j = f[c], h[(c + tk) % len(h)]
                if part.get(i, j) != j:
                    return None
                part[i] = j
            for c in range(len(f)):
                a, b = f[c], f[(c + 1) % len(f)]
                if (b, a) not in ea:
                    continue  # an open edge
                k2, c2 = ea[(b, a)]  # the face across this edge
                ha, hb = h[(c + tk) % len(h)], h[(c + 1 + tk) % len(h)]
                if (hb, ha) not in eb:
                    return None
                g2, d2 = eb[(hb, ha)]
                t2 = (d2 - c2) % len(other.F[g2])
                if k2 in done:
                    if done[k2] != (g2, t2):
                        return None
                    continue
                done[k2] = (g2, t2)
                todo.append(k2)
        return done, part

    main = main_piece(skin)
    while len(matched) < len(skin.F):
        seed = next(k for k in range(len(skin.F)) if k not in matched and main[skin.F[k][0]])
        for g in cb.query(skin.V[skin.F[seed]].mean(0), k=40)[1]:
            found = None
            for turn in range(len(other.F[g])):
                found = grow(seed, g, turn)
                if found:
                    break
            if found:
                break
        if not found:
            raise ValueError("no consistent match for the piece with face %d: the layouts differ" % seed)
        done, part = found
        matched |= set(done)
        for i, j in part.items():
            match[i] = j
        break  # the main piece only
    if (match[main] < 0).any() or len(set(match[main])) != main.sum():
        raise ValueError("the layouts differ")
    return match



class FilledHead:
    """The reference's layout, ready to be filled from line positions. The
    fill's system is factored once, so each rebuild is quick."""

    def __init__(self, age=TEMPLATE_AGE):
        self.skin, self.lines, self.marks = L.build()
        skin = self.skin
        self.mirror = mirror_of(skin)
        known = np.zeros(len(skin.V), bool)
        for line in self.lines.values():
            known[line] = True
            known[self.mirror[line]] = True
        for v in POINTS.values():
            known[v] = known[self.mirror[v]] = True
        self.main = main_piece(skin)
        self.ears = ears(skin, self.lines, self.mirror)
        self.mouth = mouth_inside(skin, self.lines)
        self.keep = ~self.ears & self.main & ~self.mouth
        self.known = known
        self.faces = [f for f in skin.F if self.keep[f].all()]
        # The sphere the fill starts from.
        other = L.Skin(model(age))
        match = corresponding(skin, other)
        S = skin.V.copy()
        S[self.main] = other.V[match[self.main]]
        S[self.main] /= np.linalg.norm(S[self.main], axis=1, keepdims=True)
        self.sphere = S
        # The fill's system, factored.
        idx = np.flatnonzero(self.keep)
        where = -np.ones(len(skin.V), int)
        where[idx] = np.arange(len(idx))
        rows, cols, vals = [], [], []
        for k, i in enumerate(idx):
            nb = [where[j] for j in skin.adj[i] if self.keep[j]]
            rows += [k] * (len(nb) + 1)
            cols += [k] + nb
            vals += [1.0] + [-1.0 / len(nb)] * len(nb)
        Lap = sp.csr_matrix((vals, (rows, cols)), shape=(len(idx), len(idx)))
        Q = (Lap.T @ Lap).tocsr()
        fixed = np.flatnonzero(known[idx])
        free = np.setdiff1d(np.arange(len(idx)), fixed)
        self._idx, self._fixed, self._free = idx, fixed, free
        self._solve = spl.factorized(Q[free][:, free].tocsc())
        self._coupling = Q[free][:, fixed]

    def targets(self, profile=None):
        """Where the line vertices go: the reference's lines, with the centre
        line on the drawn profile if one is given."""
        Y = self.skin.V.copy()
        if profile is not None:
            import profile_editor
            for v, (z, y) in profile_editor.place(profile, self.skin, self.marks).items():
                Y[v] = (0.0, y, z)
        return Y

    def build(self, targets):
        """Every vertex: the line vertices at their targets, the rest filled in."""
        D = targets - self.sphere
        idx, fixed, free = self._idx, self._fixed, self._free
        rhs = -(self._coupling @ D[idx[fixed]])
        X = targets.copy()
        X[idx[free]] = self.sphere[idx[free]] + np.column_stack([self._solve(rhs[:, c]) for c in range(3)])
        return X
