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

The lid round each eye -- between the eye opening and the outer eye loop --
is built differently: the fill rounds off the way it rolls into the opening.
Each edge loop leaving the opening (a spoke) is built there as a curve, from
the opening to the outer eye loop, leaving each loop at right angles within
the filled skin (along the skin, across the loop).

The nostril triangle -- the line across the nose tip and, under the nose, the
loop round the mouth between its corners -- is built from two widths
(NOSE_WIDTHS, set in the viewer) and the profile's nose tip and the point under
the nose. The lower width puts the corners (the nostril wings): level with the
point under the nose and a little behind it. The upper width puts the shoulder
of each side, where the line across the tip turns down: on the straight line
from the tip to the corner. Curves join them. The lines that end on a corner
(nose to eye, round the mouth) are shifted to follow it, fading out along them.

The centre line, the outer eye loops and the jaw lines can come from the drawing
(drawing.py).
"""
import json
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spl

import head_lines as L

ROOT = Path(__file__).resolve().parent
TEMPLATE_AGE = 4  # whose layout is spread over the sphere
SETTINGS_PATH = ROOT / "settings.json"
NOSE_WIDTHS = {"lower": 0.129, "upper": 0.066}  # head radii; the reference's
UNDER_NOSE = 1004  # the point under the nose, on the centre line
CORNER_OFFSET = (0.010, -0.047)  # the corner: this much higher, further back than UNDER_NOSE


def load_settings():
    """The viewer's settings (the nose widths), or the defaults."""
    out = {"nose": dict(NOSE_WIDTHS)}
    if SETTINGS_PATH.exists():
        out["nose"].update(json.loads(SETTINGS_PATH.read_text()).get("nose", {}))
    return out


def save_settings(settings):
    SETTINGS_PATH.write_text(json.dumps(settings, indent=1) + "\n")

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



def vertex_normals(V, faces):
    N = np.zeros_like(V)
    for f in faces:
        for k in range(1, len(f) - 1):
            a, b, c = V[f[0]], V[f[k]], V[f[k + 1]]
            n = np.cross(b - a, c - a)
            for i in (f[0], f[k], f[k + 1]):
                N[i] += n
    return N / (np.linalg.norm(N, axis=1, keepdims=True) + 1e-12)


def lid_spokes(skin, lines, known):
    """The spokes across the right lid: each edge loop leaving the eye
    opening, up to where it meets the outer eye loop. Only those with no line
    vertex in between."""
    eye, outer = lines["eye"][:-1], lines["eye, outer"]
    spokes = []
    for v in eye:
        out = [n for n in skin.adj[v] if n not in eye]
        if len(out) != 1:
            continue
        run = skin.loop(v, out[0])
        k = next((k for k, i in enumerate(run) if i in outer), None)
        if k is not None and k >= 2 and not known[run[1:k]].any():
            spokes.append(run[: k + 1])
    return spokes


def hermite(p0, m0, p1, m1, u):
    u = u[:, None]
    return ((2 * u**3 - 3 * u**2 + 1) * p0 + (u**3 - 2 * u**2 + u) * m0
            + (-2 * u**3 + 3 * u**2) * p1 + (u**3 - u**2) * m1)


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
        # The lid spokes, both sides; their middles are built, not filled.
        right = lid_spokes(skin, self.lines, known)
        self.spokes = [(r, "eye") for r in right] + [(self.mirror[r].tolist(), "left") for r in right]
        self.spoke_vertices = np.zeros(len(skin.V), bool)
        for r, _ in self.spokes:
            self.spoke_vertices[r[1:-1]] = True
        self.setup_nose()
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

    def setup_nose(self):
        """The right half of the nostril triangle, and the lines to shift."""
        tip = self.marks["nose tip"]
        c = self.lines["across the nose tip"]
        side = c[c.index(tip):] if self.skin.V[c[-1], 0] > 0 else c[c.index(tip)::-1]
        corner = side[-1]
        ring = self.lines["round the mouth"][:-1]
        n, b, k = len(ring), ring.index(UNDER_NOSE), ring.index(corner)
        step = 1 if (k - b) % n < n / 2 else -1
        base = [ring[(b + step * j) % n] for j in range((k - b) * step % n + 1)]
        # round the mouth on from the corner, away from the nose, to the centre line below
        outer = [corner]
        while True:
            v = ring[(ring.index(outer[-1]) + step) % n]
            outer.append(v)
            if abs(self.skin.V[v, 0]) < 1e-6:
                break
        eye = self.lines["nose to eye"]
        eye = eye if eye[0] == corner else eye[::-1]
        self.nose = {"tip": tip, "side": side, "base": base, "corner": corner,
                     "follow": [eye, outer]}
        self.nose_vertices = np.zeros(len(self.skin.V), bool)
        for r in (side[1:], base[1:-1]):
            self.nose_vertices[r] = True
            self.nose_vertices[self.mirror[r]] = True

    def place_nose(self, Y, widths, normals):
        """Put the nostril triangle into Y (both sides) from the two widths."""
        nz, V = self.nose, Y
        tip, side, base, corner = nz["tip"], nz["side"], nz["base"], nz["corner"]
        lower, upper = widths["lower"], widths["upper"]
        K = V[UNDER_NOSE] + np.array([lower, *CORNER_OFFSET])
        shoulder = V[tip] + upper / lower * (K - V[tip])
        move = K - V[corner]

        def across(v):
            d = np.array([1.0, 0, 0]) - normals[v][0] * normals[v]
            return d / np.linalg.norm(d)

        def unit(d):
            return d / np.linalg.norm(d)

        def curve(r, p0, m0, p1, m1):
            S = self.sphere[r]
            seg = np.linalg.norm(np.diff(S, axis=0), axis=1)
            L = np.linalg.norm(p1 - p0)
            return hermite(p0, m0 * L, p1, m1 * L, (np.cumsum(seg) / seg.sum())[:-1])

        P = dict()
        # the lines ending on the corner follow it, fading out along them
        for line in nz["follow"]:
            d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(V[line], axis=0), axis=1))]
            w = 1 - d / d[-1]
            for v, f in zip(line[1:-1], w[1:-1]):
                P[v] = V[v] + f * move
        mid = len(side) // 2
        t = unit(K - V[tip])
        P.update(zip(side[1:mid], curve(side[:mid + 1], V[tip], across(tip), shoulder, t)))
        P[side[mid]] = shoulder
        P.update(zip(side[mid + 1:-1], curve(side[mid:], shoulder, t, K, unit(K - shoulder))))
        P[corner] = K
        P.update(zip(base[1:-1], curve(base, V[UNDER_NOSE], across(UNDER_NOSE), K, unit(K - V[UNDER_NOSE]))))
        for v, p in P.items():
            Y[v] = p
            Y[self.mirror[v]] = (-p[0], p[1], p[2])

    def targets(self, drawing=None):
        """Where the line vertices go: the reference's lines, with the drawn
        ones (drawing.py) on the drawing if one is given. Each drawn vertex's
        mirror image goes to the mirror image of its place."""
        Y = self.skin.V.copy()
        if drawing is not None:
            import drawing as drawn
            for v, p in drawn.place(drawing, self.skin, self.lines, self.marks).items():
                Y[v] = p
                Y[self.mirror[v]] = (-p[0], p[1], p[2])
        return Y

    def build(self, targets, nose=None):
        """Every vertex: the line vertices at their targets, the rest filled in.
        With nose widths given, the nostril triangle is built from them first
        (the fill is run once to find the skin's slope there)."""
        if nose is not None:
            normals = vertex_normals(self.fill(targets), self.faces)
            targets = targets.copy()
            self.place_nose(targets, nose, normals)
        X = self.fill(targets)
        self.build_lids(X)
        return X

    def fill(self, targets):
        D = targets - self.sphere
        idx, fixed, free = self._idx, self._fixed, self._free
        rhs = -(self._coupling @ D[idx[fixed]])
        X = targets.copy()
        X[idx[free]] = self.sphere[idx[free]] + np.column_stack([self._solve(rhs[:, c]) for c in range(3)])
        return X

    def build_lids(self, X):
        """Rebuild each lid spoke as a curve from the eye opening to the outer
        eye loop. At both ends it leaves the loop at right angles, along the
        filled skin there; its vertices keep the template's spacing."""
        N = vertex_normals(X, self.faces)
        rings = {}
        for side in ("eye", "left"):
            for name in ("eye", "eye, outer"):
                ring = self.lines[name]
                ring = ring[:-1] if ring[0] == ring[-1] else ring
                if side == "left":
                    ring = self.mirror[ring].tolist()
                rings[side, name] = ring
        for r, side in self.spokes:
            p0, p1 = X[r[0]], X[r[-1]]
            chord = np.linalg.norm(p1 - p0)
            ends = []
            for v, name in ((r[0], "eye"), (r[-1], "eye, outer")):
                ring = rings[side, name]
                i = ring.index(v)
                t = X[ring[(i + 1) % len(ring)]] - X[ring[i - 1]]
                d = np.cross(N[v], t)
                if d @ (p1 - p0) < 0:
                    d = -d
                ends.append(d / np.linalg.norm(d) * chord)
            S = self.sphere[r]
            seg = np.linalg.norm(np.diff(S, axis=0), axis=1)
            u = (np.cumsum(seg) / seg.sum())[:-1]
            X[r[1:-1]] = hermite(p0, ends[0], p1, ends[1], u)

    def sources(self, drawing=None):
        """Where each vertex's position comes from: an array of
        "drawing", "line", "point", "lid curve", "nose widths" or "fill"."""
        kind = np.full(len(self.skin.V), "fill", dtype=object)
        kind[self.known] = "line"
        for v in POINTS.values():
            kind[v] = kind[self.mirror[v]] = "point"
        kind[self.spoke_vertices] = "lid curve"
        kind[self.nose_vertices] = "nose widths"
        if drawing is not None:
            import drawing as drawn
            for v in drawn.place(drawing, self.skin, self.lines, self.marks):
                kind[v] = kind[self.mirror[v]] = "drawing"
        return kind
