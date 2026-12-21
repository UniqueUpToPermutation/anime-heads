"""The ears: the reference's ear, carried along by the drawn loop round the
ear and shaped by a few rotating handles.

The ear's inside starts as the reference's (age 16) ear. Its move is the
biharmonic extension of the loop's move (the loop and the ring of skin just
outside it), so with the handles untouched the ear simply follows the loop.
Each handle then adds a rotation, a uniform scale and a move about its own
vertex, blended in by a biharmonic weight: 1 at its vertex, 0 at the other
handles and on the loop. The right ear is built; the left is its mirror.

The handles were picked by trying every ear vertex, one at a time, for the
one that best turns the age 16 ear into the age 4, 8 and 12 ears (with each
age's loop drawn), at least 0.12 head radii apart. Four of them get within
0.27 px rms (1.85 px worst) of those ears; with only the loop moving it is
2.34 px.
"""

import numpy as np
import scipy.linalg as la

# name: vertex (right ear)
HANDLES = {"lobe": 1729, "above the lobe": 1818, "top of the rim": 1969, "back of the rim": 1962}


def default_handles():
    return [{"name": name, "offset": [0.0, 0.0, 0.0], "rot": np.eye(3).tolist(), "scale": 1.0}
            for name in HANDLES]


def check_handles(handles):
    names = [h.get("name") for h in handles]
    if names != list(HANDLES):
        raise ValueError("the ear handles must be %s, not %s" % (list(HANDLES), names))
    for h in handles:
        R = np.asarray(h.get("rot"), float)
        if R.shape != (3, 3) or len(h.get("offset") or ()) != 3 or not float(h.get("scale", 0)) > 0:
            raise ValueError("ear handle %s needs an offset, a 3x3 rotation and a positive scale" % h["name"])


class Ear:
    def __init__(self, skin, loop_line, ears_mask, mirror):
        V = skin.V
        self.mirror = mirror
        self.inside = np.flatnonzero(ears_mask & (V[:, 0] > 0))
        inside = set(self.inside.tolist())
        self.loop = [v for v in dict.fromkeys(loop_line) if V[v, 0] > 0]
        self.outer = sorted({j for v in self.loop for j in skin.adj[v]} - inside - set(self.loop))
        self.boundary = np.array(self.loop + self.outer)
        cols = list(self.inside) + list(self.boundary)
        ci = {v: k for k, v in enumerate(cols)}
        rows = list(self.inside) + self.loop
        Lm = np.zeros((len(rows), len(cols)))
        for r, v in enumerate(rows):
            Lm[r, ci[v]] = -len(skin.adj[v])
            for j in skin.adj[v]:
                Lm[r, ci[j]] += 1
        Q = np.einsum('ri,rj->ij', Lm, Lm)  # the biharmonic energy over the ear
        n = len(self.inside)
        Qii, Qib = Q[:n, :n], Q[:n, n:]
        # The loop's move, extended over the ear.
        self.G = la.solve(Qii, -Qib, assume_a='sym')
        # The handles' weights: 1 at the handle, 0 at the others and the loop.
        self.at = [int(np.flatnonzero(self.inside == v)[0]) for v in HANDLES.values()]
        free = np.setdiff1d(np.arange(n), self.at)
        W = np.zeros((n, len(self.at)))
        W[self.at] = np.eye(len(self.at))
        W[free] = la.solve(Qii[np.ix_(free, free)], -Qii[np.ix_(free, self.at)], assume_a='sym')
        self.W = W
        self.V0, self.B0 = V[self.inside], V[self.boundary]
        # For the drawing page: each outer-ring vertex moves as its loop neighbours do.
        lk = {v: k for k, v in enumerate(self.loop)}
        self.outer_from_loop = np.zeros((len(self.outer), len(self.loop)))
        for r, v in enumerate(self.outer):
            nb = [lk[j] for j in skin.adj[v] if j in lk]
            self.outer_from_loop[r, nb] = 1.0 / len(nb)

    def carried(self, Xb):
        """The ear's inside, carried along by the boundary (loop, then outer ring)."""
        return self.V0 + np.einsum('ij,jk->ik', self.G, Xb - self.B0)

    def shape(self, Xb, handles):
        P = self.carried(Xb)
        out = P.copy()
        for j, h in enumerate(handles):
            c = P[self.at[j]]
            M = float(h["scale"]) * np.asarray(h["rot"], float) - np.eye(3)
            out += self.W[:, j:j + 1] * (np.einsum('ij,nj->ni', M, P - c) + np.asarray(h["offset"], float))
        return out

    def build(self, X, handles):
        """Put both ears into X (in place), from X's boundary."""
        X[self.inside] = self.shape(X[self.boundary], handles)
        X[self.mirror[self.inside]] = X[self.inside] * (-1, 1, 1)

    def handle_positions(self, loop_positions):
        """Where the handles sit with no offset, from the loop alone (the outer
        ring guessed from it): for the drawing page."""
        L = np.asarray(loop_positions, float)
        dL = L - self.B0[:len(self.loop)]
        Xb = np.vstack([L, self.B0[len(self.loop):] + np.einsum('ij,jk->ik', self.outer_from_loop, dL)])
        return self.carried(Xb)[self.at]
