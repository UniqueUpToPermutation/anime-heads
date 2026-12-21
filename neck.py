"""The neck: for now, the age 16 reference's own neck.

The reference's head ends at a ring of 20 vertices round the neck (the drawn
"neck" line); its body part starts at the same ring and runs down the neck
into the shoulders. The neck here is the body's rings from that seam down to
BOTTOM_RING, where the neck starts to flare into the shoulders.

The seam is the head's own vertices, so it goes where the head puts it. The
neck is drawn (drawing.py): its bottom ring ("neck base") and three lines down
it ("neck front", "neck back", "neck side": the columns), from the seam to the
bottom ring. The head's fill (head_fill.py) fills the rest of the neck with
the head, so the head runs on into it smoothly. carry() moves the reference
neck with the seam (the neck before it was drawn).
"""
from collections import defaultdict

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spl
from scipy.spatial import cKDTree

import models
import head_lines as L

BOTTOM_RING = 4  # rings below the seam; from ring 4 the body flares into the shoulders


def body_part(model=L.MODEL):
    """The reference's body part, welded, in head radii (like head_lines.Skin)."""
    parts = models.read_obj(model)
    centre, radius = models.skull({k: v for k, (v, _) in parts.items()})
    (v, faces), = [p for k, p in parts.items() if k[1].endswith("_body")]
    v = (v - centre) / radius
    key, inverse = np.unique(np.round(v, 6), axis=0, return_inverse=True)
    inverse = inverse.ravel()
    return key, [[int(inverse[i]) for i in f] for f in faces]


class Neck:
    """The neck's mesh, joined to the head skin `skin` at the seam."""

    def __init__(self, skin, model=L.MODEL, bottom=None):
        bottom = BOTTOM_RING if bottom is None else bottom
        self.bottom = bottom
        V, F = body_part(model)
        adj = defaultdict(set)
        count = defaultdict(int)
        for f in F:
            for i in range(len(f)):
                a, b = f[i - 1], f[i]
                adj[a].add(b)
                adj[b].add(a)
                count[min(a, b), max(a, b)] += 1
        # The seam: the body's vertices that are also the head's.
        d, at = cKDTree(skin.V).query(V)
        seam = np.flatnonzero(d < 1e-5)
        open_edge = {v for (a, b), n in count.items() if n == 1 for v in (a, b)}
        assert len(seam) == 20 and set(seam) <= open_edge, "the head and body do not meet at the neck"
        # Rings by steps from the seam.
        ring = {int(v): 0 for v in seam}
        front = list(ring)
        while front:
            nxt = []
            for v in front:
                for w in adj[v]:
                    if w not in ring and ring[v] < bottom:
                        ring[w] = ring[v] + 1
                        nxt.append(w)
            front = nxt
        keep = sorted(ring)
        index = {v: k for k, v in enumerate(keep)}
        self.faces = [[index[v] for v in f] for f in F if all(v in index for v in f)]
        self.rest = V[keep]  # the reference's places
        self.ring = np.array([ring[v] for v in keep])
        self.seam = np.flatnonzero(self.ring == 0)  # in this mesh's numbering
        # Columns: the edge runs straight down the neck from the seam, at the
        # front and back (on the centre line) and at each side (the widest
        # seam vertices), each from the seam to the bottom ring.
        nb = defaultdict(set)
        for f in self.faces:
            for c in range(len(f)):
                nb[f[c - 1]].add(f[c])
                nb[f[c]].add(f[c - 1])
        P = self.rest
        def column(top):
            out = [top]
            while self.ring[out[-1]] < bottom:
                out.append(next(w for w in nb[out[-1]] if self.ring[w] == self.ring[out[-1]] + 1))
            return out
        centre = [k for k in self.seam if abs(P[k, 0]) < 1e-5]
        self.columns = {"front": column(max(centre, key=lambda k: P[k, 2])),
                        "back": column(min(centre, key=lambda k: P[k, 2])),
                        "side": column(max(self.seam, key=lambda k: P[k, 0])),
                        "side (left)": column(min(self.seam, key=lambda k: P[k, 0]))}
        self.head_seam = at[[keep[k] for k in self.seam]]  # the same vertices in the head skin
        # One numbering with the head: the seam is the head's vertices; the
        # rest are numbered after the head's (as the fill and the drawing use).
        N = len(skin.V)
        self.below = np.flatnonzero(self.ring > 0)
        self.number = np.empty(len(keep), int)
        self.number[self.seam] = self.head_seam
        self.number[self.below] = N + np.arange(len(self.below))
        self.mirror = cKDTree(P).query(P * (-1, 1, 1))[1]  # in this mesh's numbering
        self._N = N
        # The carry: the seam's move spread over the rings below (harmonic in
        # the mesh), to nothing at the bottom ring.
        n = len(keep)
        rows, cols, vals = [], [], []
        for k, v in enumerate(keep):
            nb = [index[w] for w in adj[v] if w in index]
            rows += [k] * (len(nb) + 1)
            cols += [k] + nb
            vals += [1.0] + [-1.0 / len(nb)] * len(nb)
        Lap = sp.csr_matrix((vals, (rows, cols)), shape=(n, n))
        fixed = np.flatnonzero((self.ring == 0) | (self.ring == bottom))
        free = np.flatnonzero((self.ring > 0) & (self.ring < bottom))
        self._fixed, self._free = fixed, free
        self._solve = spl.factorized(Lap[free][:, free].tocsc())
        self._coupling = Lap[free][:, fixed]

    def points(self, ids, skin):
        """The reference's places for vertices in the shared numbering."""
        ids = np.asarray(ids)
        out = np.empty((len(ids), 3))
        head = ids < self._N
        out[head] = skin.V[ids[head]]
        out[~head] = self.rest[self.below[ids[~head] - self._N]]
        return out

    def column_line(self, name):
        """A column, top to bottom, in the shared numbering."""
        return self.number[self.columns[name]].tolist()

    def base_line(self):
        """The right half of the bottom ring, from the back of the neck round
        to the front, in the shared numbering."""
        P = self.rest
        ring = [k for k in range(len(P)) if self.ring[k] == self.bottom]
        back, front = self.columns["back"][-1], self.columns["front"][-1]
        nb = defaultdict(set)
        for f in self.faces:
            for c in range(len(f)):
                if f[c - 1] in ring and f[c] in ring:
                    nb[f[c - 1]].add(f[c])
                    nb[f[c]].add(f[c - 1])
        line = [back, max(nb[back], key=lambda k: P[k, 0])]
        while line[-1] != front:
            line.append(next(k for k in nb[line[-1]] if k != line[-2]))
        return self.number[line].tolist()

    def carry(self, seam):
        """The neck's vertices with its seam (top ring) at `seam` (the head's
        neck edge, in head_seam's order)."""
        move = np.zeros_like(self.rest)
        move[self.seam] = seam - self.rest[self.seam]
        rhs = -(self._coupling @ move[self._fixed])
        move[self._free] = np.column_stack([self._solve(rhs[:, c]) for c in range(3)])
        return self.rest + move


def of(skin):
    """The neck joined to this skin, made once."""
    if getattr(skin, "_neck", None) is None:
        skin._neck = Neck(skin)
    return skin._neck
