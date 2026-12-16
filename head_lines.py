"""Feature lines on the reference model's skin: pieces of its own edge
loops, nothing fitted or smoothed.

  nose to brow, brow to back of head, nose to top lip, bottom lip to chin,
  chin to neck    -- pieces of the centre line (the profile)
  jaw             -- the edge loop leaving the chin sideways, along the jaw until it
                     stops at the jaw corner; from there, the loop up the back of
                     the jaw to the loop round the ear
  round the ear   -- the whole loop round the ear, through the end of the loop
                     one below the jaw (from the chin's lowest point)
  across the back of the head -- the loop between the five-edge vertices
                     behind the ears
  across the back top -- one loop back from the one from the crown to them
  over the head   -- two loops forward of the one up from the ear loop's first
                     five-edge vertex, from ear to ear over the forehead
  round the lips  -- the loop where the lips meet, through the mouth corners
  lips, through the top / bottom lip -- the rings round the mouth through
                     the front of each lip
  brow to eye     -- the loop leaving the brow sideways, to the outer eye loop
  across the nose tip -- the loop crossing the centre line at the nose tip
  nose to eye     -- from its end, the loop up to the outer eye loop
  round the mouth -- the whole loop through both its ends, round the mouth
  eye             -- the eye opening's edge (the skin's open loop there)
  eye, outer      -- the ring round it where the surface has flattened out
  above the eye   -- from the five-edge vertex on the loop round the eyes above
                     the eye, the loop down to the outer eye loop
  neck            -- the edge where the skin is cut off at the neck
  round the eyes  -- the whole loop through the five-edge vertex above the eye,
                     round both eyes (forehead, outer eye, cheek, nose bridge)

The jaw and eye are found on the right side and mirrored. Landmarks are
found from the shape; each can be overridden by a vertex number in
LANDMARKS below (the viewer shows the numbers with --numbers).

  python head_lines.py                 show them in Polyscope
  python head_lines.py --screenshots   save pictures to experiments/lines/out/
  python head_lines.py --numbers       also label the vertices
                                                    near the centre line

Writes experiments/lines/out/lines.json: every line as a list of points (head radius 1, as in
the face viewer) and its vertex numbers.
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

import models

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "experiments/lines/out"
MODEL = ROOT / "references/AnimeMaleBaseMeshAge_16/AnimeMaleBaseMeshAge_16.obj"
EYEBALL = "eye"
LANDMARKS = {}       # e.g. {"brow": 1027} to override one
FLAT = 15.0  # degrees a step: where the surface round the eye has flattened out
SIDES = ("jaw", "round the ear", "brow to eye", "nose to eye", "above the eye", "eye", "eye, outer")  # found on the right, mirrored
COLOURS = {
    "nose to brow": (0.85, 0.2, 0.2), "brow to back of head": (0.95, 0.55, 0.1),
    "nose to top lip": (0.2, 0.6, 0.25), "bottom lip to chin": (0.15, 0.45, 0.85),
    "chin to neck": (0.55, 0.3, 0.8), "jaw": (0.9, 0.2, 0.65), "round the ear": (0.95, 0.8, 0.1), "over the head": (0.6, 0.6, 0.6), "across the back of the head": (0.4, 0.4, 0.75), "across the back top": (0.55, 0.55, 0.9), "round the lips": (0.75, 0.1, 0.25), "lips, through the top lip": (0.95, 0.45, 0.55),
    "lips, through the bottom lip": (0.55, 0.15, 0.45), "brow to eye": (0.45, 0.3, 0.15), "across the nose tip": (0.3, 0.8, 0.3), "nose to eye": (0.2, 0.55, 0.2),
    "round the mouth": (0.85, 0.55, 0.3), "eye": (0.1, 0.75, 0.8), "eye, outer": (0.1, 0.45, 0.55), "round the eyes": (1.0, 0.45, 0.0), "above the eye": (0.8, 0.6, 0.1), "neck": (0.25, 0.7, 0.3),
}


class Skin:
    """The skin as one mesh: welded vertices, faces, neighbours, normals."""

    def __init__(self, model=MODEL):
        parts = models.read_obj(model)
        centre, radius = models.skull({k: v for k, (v, _) in parts.items()})
        (v, faces), = [p for k, p in parts.items() if k[1].endswith("_head")]
        self.eyeball = (next(p for k, p in parts.items() if k[1] == EYEBALL)[0] - centre) / radius
        v = (v - centre) / radius
        self.raw = v  # in the file's order
        key, inverse = np.unique(np.round(v, 6), axis=0, return_inverse=True)
        self.from_raw = inverse.ravel()  # file order -> this order
        self.V = key
        self.F = [[int(inverse.ravel()[i]) for i in f] for f in faces]
        self.adj = defaultdict(set)
        self.edge_faces = defaultdict(list)
        N = np.zeros_like(self.V)
        self.face_normal = []
        for k, f in enumerate(self.F):
            n = np.zeros(3)
            for i in range(len(f)):
                a, b, c = f[i - 1], f[i], f[(i + 1) % len(f)]
                n += np.cross(self.V[c] - self.V[b], self.V[a] - self.V[b])
                self.adj[a].add(b)
                self.adj[b].add(a)
                self.edge_faces[(min(b, c), max(b, c))].append(k)
            N[f] += n
            self.face_normal.append(n / np.linalg.norm(n))
        self.face_normal = np.array(self.face_normal)
        self.N = N / np.linalg.norm(N, axis=1, keepdims=True)
        if np.einsum("ij,ij->", self.N, self.V) < 0:
            self.N, self.face_normal = -self.N, -self.face_normal

    def boundary_loops(self):
        nxt = defaultdict(list)
        for (a, b), fs in self.edge_faces.items():
            if len(fs) == 1:
                nxt[a].append(b)
                nxt[b].append(a)
        loops, seen = [], set()
        for s in nxt:
            if s in seen:
                continue
            loop, prev = [s], None
            seen.add(s)
            while True:
                n = [x for x in nxt[loop[-1]] if x != prev and x not in seen]
                if not n:
                    break
                prev = loop[-1]
                loop.append(n[0])
                seen.add(n[0])
            loops.append(loop)
        return loops

    def closed_loop(self, a, b, most=200):
        """The whole loop from a through b, back round to a. At a vertex with
        four edges it goes on through the opposite edge. Elsewhere, any edge
        that shares no face with the one it came in by can carry the loop on
        (two of them where five edges meet): it takes the one back to the
        start if that is one of them, else the straightest."""
        faces = defaultdict(set)
        for k, f in enumerate(self.F):
            for i in f:
                faces[i].add(k)
        path = [a, b]
        while len(path) < most:
            u, v = path[-2], path[-1]
            beside = faces[u] & faces[v]
            on = [w for w in self.adj[v] if w != u and not (faces[w] & beside)]
            if not on:
                raise ValueError("the loop from %d stops at %d" % (a, v))
            if a in on and len(path) > 2:
                return path
            d = (self.V[v] - self.V[u]) / np.linalg.norm(self.V[v] - self.V[u])
            w = max(on, key=lambda x: (self.V[x] - self.V[v]) @ d / np.linalg.norm(self.V[x] - self.V[v]))
            if w in path:
                raise ValueError("the loop from %d does not close" % a)
            path.append(w)
        raise ValueError("the loop from %d does not close" % a)

    def rings(self, loop, most=6):
        """The rings of edges round a loop, one step out each: lists of
        vertices in order round. Stops at the first that is not a clean loop."""
        dist = {i: 0 for i in loop}
        out, front = [], list(loop)
        for k in range(1, most + 1):
            nxt = [j for i in front for j in self.adj[i] if j not in dist]
            nxt = list(dict.fromkeys(nxt))
            for j in nxt:
                dist[j] = k
            ring = set(nxt)
            if any(len([j for j in self.adj[i] if j in ring]) != 2 for i in ring):
                break
            order, prev = [nxt[0]], None
            while True:
                n = [j for j in self.adj[order[-1]] if j in ring and j != prev and j not in order]
                if not n:
                    break
                prev = order[-1]
                order.append(n[0])
            out.append(order)
            front = nxt
        return out

    def turn(self, inner, outer):
        """Mean angle (degrees) between the normals of a ring and the ring inside it."""
        inside = set(inner)
        angles = [np.degrees(np.arccos(np.clip(self.N[i] @ self.N[j], -1, 1)))
                  for i in outer for j in self.adj[i] if j in inside]
        return float(np.mean(angles))

    def centre_line(self):
        """The centre-line vertices in order, from the back of the neck over
        the head and down the face to the front of the neck."""
        mid = {i for i in range(len(self.V)) if abs(self.V[i, 0]) < 1e-5}
        ends = [i for i in mid if len([j for j in self.adj[i] if j in mid]) == 1]
        start = min(ends, key=lambda i: self.V[i, 2])  # the back of the neck
        line, prev = [start], None
        while True:
            n = [j for j in self.adj[line[-1]] if j in mid and j != prev and j not in line]
            if not n:
                return line
            prev = line[-1]
            line.append(n[0])

    def loop(self, a, b):
        """The edge loop from a through b: at each vertex with four edges, on
        through the edge opposite the one it came in by; it stops at a vertex
        with any other number of edges."""
        faces = defaultdict(set)
        for k, f in enumerate(self.F):
            for i in f:
                faces[i].add(k)
        path = [a, b]
        while len(self.adj[path[-1]]) == 4:
            u, v = path[-2], path[-1]
            beside = faces[u] & faces[v]  # the faces along the edge it came in by
            on = [w for w in self.adj[v] if w != u and not (faces[w] & beside)]
            if len(on) != 1 or on[0] in path:
                break
            path.append(on[0])
        return path


def find_landmarks(skin, line):
    V = skin.V
    y, z = V[line, 1], V[line, 2]
    front = z > 0.3
    eye_loop = max((l for l in skin.boundary_loops() if V[l, 0].mean() > 0.2), key=len)
    eye_top, eye_bottom = V[eye_loop, 1].max(), V[eye_loop, 1].min()

    def pick(mask, score):
        k = np.flatnonzero(mask)
        return line[k[np.argmax(score[k])]]

    marks = {}
    marks["nose tip"] = pick(front & (y < eye_bottom) & (y > eye_bottom - 0.6), z)
    n = line.index(marks["nose tip"])
    # The brow: at the height of the eyebrow's inner end. The eyebrows are in
    # the model's eye object: its points above the opening, reaching wider.
    brows = skin.eyeball[(skin.eyeball[:, 0] > 0) & (skin.eyeball[:, 1] > eye_top + 0.03)]
    brow_y = brows[brows[:, 0] < np.percentile(brows[:, 0], 15), 1].mean()
    marks["brow"] = pick(front & (np.arange(len(line)) < n), -np.abs(y - brow_y))
    marks["back of neck"] = line[0]
    marks["front of neck"] = line[-1]
    # Below the nose the profile dips under the nose, rises to the upper lip,
    # dips into the mouth (the lips meet on the centre line) and rises again
    # to the lower lip.
    k = n + 1
    while z[k + 1] < z[k]:  # down from the tip to under the nose
        k += 1
    while z[k + 1] >= z[k]:  # up to the upper lip
        k += 1
    marks["top lip"] = line[k]
    deepest = k + int(np.argmin(z[k: k + 20]))  # inside the mouth
    k = deepest
    while z[k] < z[line.index(marks["top lip"])] - 0.12:  # back out of the mouth
        k += 1
    while z[k + 1] >= z[k]:  # up to the lower lip
        k += 1
    marks["bottom lip"] = line[k]
    # Each lip's edge, where it turns into the mouth: from the upper lip's
    # front on down, and from the lower lip's front on up, until the
    # profile turns back.
    k = line.index(marks["top lip"])
    while y[k + 1] < y[k]:
        k += 1
    marks["upper lip edge"] = line[k]
    k = line.index(marks["bottom lip"])
    while y[k - 1] > y[k]:
        k -= 1
    marks["lower lip edge"] = line[k]
    k = np.arange(len(line))
    # The nose tip mark sits one vertex above the furthest-forward point.
    marks["nose tip"] = line[line.index(marks["nose tip"]) - 1]
    # The chin: one vertex up the face from the lowest point. The jaw line
    # starts at the chin; the loop round the ear is found from the lowest point.
    marks["chin bottom"] = pick(k > line.index(marks["bottom lip"]), -y)
    marks["chin"] = line[line.index(marks["chin bottom"]) - 1]
    marks["jaw start"] = marks["chin"]
    marks.update(LANDMARKS)
    return marks, eye_loop


def build():
    skin = Skin()
    line = skin.centre_line()
    marks, eye_loop = find_landmarks(skin, line)

    def piece(a, b):
        i, j = line.index(marks[a]), line.index(marks[b])
        return line[min(i, j): max(i, j) + 1][:: 1 if i <= j else -1]

    def sideways(start):
        """The edge loop leaving a centre-line vertex to the right."""
        side = [n for n in skin.adj[start] if skin.V[n, 0] > 1e-4]
        return max((skin.loop(start, n) for n in side), key=len)

    # The jaw: the edge loop that leaves the chin sideways (to the right),
    # along the jaw until it stops at the jaw corner.
    jaw = sideways(marks["jaw start"])
    marks["jaw corner"] = jaw[-1]
    # Round the ear: the loop one below the jaw (from the chin's lowest point)
    # runs on under the jaw and up its back to below the ear. The whole loop
    # crossing it one vertex before it stops goes under the lobe, behind and
    # over the ear and down in front of it, closed.
    low = sideways(marks["chin bottom"])[:-1]
    a, b = [n for n in skin.adj[low[-1]] if n != low[-2] and n not in skin.loop(low[-2], low[-1])]
    behind = a if skin.V[a, 2] < skin.V[b, 2] else b
    ear = skin.closed_loop(low[-1], behind)
    # From the jaw corner, the loop that reaches the loop round the ear soonest
    # (up the back of the jaw) carries the jaw on to it.
    runs = [skin.loop(jaw[-1], n) for n in skin.adj[jaw[-1]] if n != jaw[-2]]
    hits = [(next(k for k, i in enumerate(r) if i in ear), r) for r in runs if set(r) & set(ear)]
    k, run = min(hits, key=lambda h: h[0])
    jaw = jaw + run[1: k + 1]
    marks["jaw end"] = jaw[-1]
    ear = ear + ear[:1]
    # The second eye loop: the first ring round the opening after which the
    # surface turns less than FLAT degrees a step (the lid has rolled over
    # onto the face).
    rings = [eye_loop] + skin.rings(eye_loop)
    k = next(k for k in range(1, len(rings) - 1) if skin.turn(rings[k], rings[k + 1]) < FLAT)
    outer = rings[k]
    print("outer eye loop: ring %d round the opening" % k)
    # Round the lips: the loop where the lips meet, from the upper lip's edge
    # sideways, through the mouth corner and back along the lower lip's edge.
    up = marks["upper lip edge"]
    lips = skin.closed_loop(up, next(n for n in skin.adj[up] if skin.V[n, 0] > 1e-4))
    marks["mouth corner"] = max(lips, key=lambda i: skin.V[i, 0])

    def ring(c):  # the closed loop leaving centre-line vertex c sideways
        return skin.closed_loop(c, next(n for n in skin.adj[c] if skin.V[n, 0] > 1e-4))

    top_ring, bottom_ring = ring(marks["top lip"]), ring(marks["bottom lip"])
    # Brow to the eye: the loop leaving the brow sideways (to the right), up
    # to where it meets the outer eye loop.
    run = skin.loop(marks["brow"], next(n for n in skin.adj[marks["brow"]] if skin.V[n, 0] > 1e-4))
    on = set(outer)
    brow_eye = run[: next(k for k, i in enumerate(run) if i in on) + 1]
    # Across the nose tip: the loop crossing the centre line at the tip,
    # run each way until it stops.
    tip = marks["nose tip"]
    right = skin.loop(tip, next(n for n in skin.adj[tip] if skin.V[n, 0] > 1e-4))
    left = skin.loop(tip, next(n for n in skin.adj[tip] if skin.V[n, 0] < -1e-4))
    across_tip = left[::-1] + right[1:]
    # From the nose loop's right end: the loop up to the outer eye loop, and
    # the whole loop round the mouth (it passes through both ends).
    end, before = right[-1], right[-2]
    best = None
    for n in skin.adj[end]:
        if n == before:
            continue
        run = skin.loop(end, n)
        hit = next((k for k, i in enumerate(run) if i in on), None)
        if hit is not None and (best is None or hit < len(best)):
            best = run[: hit + 1]
    nose_eye = best
    rings = []
    for n in skin.adj[end]:
        try:
            c = skin.closed_loop(end, n)
        except ValueError:
            continue
        if left[-1] in c and before not in c:
            rings.append(c)
    round_mouth = min(rings, key=len)
    # Over the head: the loop up from the ear loop's first five-edge vertex
    # (in front of the ear, near its top) crosses the centre line on the
    # crown; this line is the loop two edges further forward, run each way
    # from the centre line until it stops (in front of each ear).
    on_ear = set(ear)
    top = next(i for i in ear if len(skin.adj[i]) == 5)
    up = max((n for n in skin.adj[top] if n not in on_ear), key=lambda n: skin.V[n, 1])
    first = skin.loop(top, up)
    cross = line[line.index(next(i for i in first if abs(skin.V[i, 0]) < 1e-5)) + 2]
    right = skin.loop(cross, next(n for n in skin.adj[cross] if skin.V[n, 0] > 1e-4))
    left = skin.loop(cross, next(n for n in skin.adj[cross] if skin.V[n, 0] < -1e-4))
    over_head = left[::-1] + right[1:]
    # Across the back of the head: the loop crossing the centre line at the
    # back that runs straight across between two five-edge vertices (one
    # behind each ear, where loops meet), the lowest such above the neck.
    def across(c):
        r = skin.loop(c, next(n for n in skin.adj[c] if skin.V[n, 0] > 1e-4))
        lft = skin.loop(c, next(n for n in skin.adj[c] if skin.V[n, 0] < -1e-4))
        return lft[::-1] + r[1:]
    back = [c for c in line if skin.V[c, 2] < -0.9]  # the back of the head, from the neck up
    across_back = next(a for a in (across(c) for c in back)
                       if len(skin.adj[a[0]]) == 5 and len(skin.adj[a[-1]]) == 5 and len(a) < 15)
    # Across the back top: one loop further back than the one that, from
    # near the crown, reaches the same two vertices; run each way until it
    # stops.
    poles = {across_back[0], across_back[-1]}
    reaching = next(c for c in line if skin.V[c, 2] < 0 and c not in across_back
                    and {across(c)[0], across(c)[-1]} == poles)
    across_top = across(line[line.index(reaching) - 1])
    # Round the eyes: the whole loop through the five-edge vertex nearest the
    # eye above it, the one that goes round the eye (it goes round both, over
    # the forehead and across the nose bridge).
    V, c_eye = skin.V, skin.V[eye_loop].mean(0)
    above = min((v for v in range(len(V)) if len(skin.adj[v]) == 5 and V[v, 0] > 0 and V[v, 2] > 0.5
                 and V[v, 1] > V[eye_loop, 1].max()), key=lambda v: np.linalg.norm(V[v] - c_eye))
    def round_eye(n):
        try:
            r = skin.closed_loop(above, n)
        except ValueError:
            return None
        side = [i for i in r if V[i, 0] > 0]
        x, y = V[side, 0], V[side, 1]
        closes = above in skin.adj[r[-1]]
        return r if closes and x.min() < c_eye[0] < x.max() and y.min() < c_eye[1] < y.max() else None
    round_eyes = next(r for r in map(round_eye, skin.adj[above]) if r)
    # Above the eye: from that five-edge vertex, the loop leaving the loop
    # round the eyes that reaches the outer eye loop soonest.
    above_eye = None
    for n in skin.adj[above]:
        if n in round_eyes:
            continue
        run = skin.loop(above, n)
        hit = next((k for k, i in enumerate(run) if i in on), None)
        if hit is not None and (above_eye is None or hit < len(above_eye)):
            above_eye = run[: hit + 1]
    # The neck: the edge where the skin is cut off, through the ends of the
    # centre line at the back and the front of the neck.
    neck = next(b for b in skin.boundary_loops()
                if marks["back of neck"] in b and marks["front of neck"] in b)
    lines = {
        "nose to brow": piece("nose tip", "brow"),
        "brow to back of head": piece("brow", "back of neck"),
        "nose to top lip": piece("nose tip", "upper lip edge"),
        "bottom lip to chin": piece("lower lip edge", "chin"),
        "chin to neck": piece("chin", "front of neck"),
        "jaw": jaw,
        "round the ear": ear,
        "over the head": over_head,
        "across the back of the head": across_back,
        "across the back top": across_top,
        "round the lips": lips + lips[:1],
        "lips, through the top lip": top_ring + top_ring[:1],
        "lips, through the bottom lip": bottom_ring + bottom_ring[:1],
        "brow to eye": brow_eye,
        "across the nose tip": across_tip,
        "nose to eye": nose_eye,
        "round the mouth": round_mouth + round_mouth[:1],
        "eye": eye_loop + eye_loop[:1],
        "eye, outer": outer + outer[:1],
        "round the eyes": round_eyes + round_eyes[:1],
        "above the eye": above_eye,
        "neck": neck + neck[:1],
    }
    return skin, lines, marks


def mirror_index(skin):
    from scipy.spatial import cKDTree
    return cKDTree(skin.V).query(skin.V * (-1, 1, 1))[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--screenshots", action="store_true")
    ap.add_argument("--numbers", action="store_true")
    args = ap.parse_args()
    skin, lines, marks = build()
    mirror = mirror_index(skin)
    V = skin.V
    for name, i in marks.items():
        print("%-14s vertex %4d at (%.3f, %.3f, %.3f)" % ((name, i) + tuple(V[i])))
    for name, l in lines.items():
        print("%-21s %3d vertices, length %.2f" % (name, len(l), np.linalg.norm(np.diff(V[l], axis=0), axis=1).sum()))
    OUT.mkdir(exist_ok=True)
    points = {name: V[l] for name, l in lines.items()}
    data = {name: {"vertices": [int(i) for i in l], "points": points[name].round(5).tolist()} for name, l in lines.items()}
    for name in SIDES:
        m = [int(mirror[i]) for i in lines[name]]
        data[name + " (left)"] = {"vertices": m, "points": (points[name] * (-1, 1, 1)).round(5).tolist()}
    data["landmarks"] = {k: {"vertex": int(i), "point": V[i].round(5).tolist()} for k, i in marks.items()}
    (OUT / "lines.json").write_text(json.dumps(data, indent=1))
    print("wrote", OUT / "lines.json")

    import polyscope as ps
    ps.init()
    ps.set_ground_plane_mode("none")
    ps.set_up_dir("y_up")
    ps.set_front_dir("z_front")
    tris = [[f[0], f[i], f[i + 1]] for f in skin.F for i in range(1, len(f) - 1)]
    mesh = ps.register_surface_mesh("reference skin", V, skin.F)
    mesh.set_color(models.COLORS["head"])
    mesh.set_edge_width(1.0)
    mesh.set_smooth_shade(True)
    for name, l in lines.items():
        for side, idx in (("", l), (" (left)", [mirror[i] for i in l])):
            if side and name not in SIDES:
                continue
            P = points[name] * ((-1, 1, 1) if side else 1) + skin.N[idx] * 0.004  # just above the skin
            c = ps.register_curve_network(name + side, P, "line", radius=0.006)
            c.set_color(COLOURS[name])
    pts = np.array([V[i] for i in marks.values()]) + 0.01 * np.array([skin.N[i] for i in marks.values()])
    cloud = ps.register_point_cloud("landmarks", pts, radius=0.012, color=(0, 0, 0))
    if args.numbers:
        near = [i for i in range(len(V)) if abs(V[i, 0]) < 0.12 and V[i, 2] > 0.3 and V[i, 1] < 0.2]
        nc = ps.register_point_cloud("vertex numbers", V[near], radius=0.003)
        nc.add_scalar_quantity("vertex", np.array(near, float), enabled=True)
    _ = tris, cloud
    if args.screenshots:
        views = {"front": ((0, -0.6, 4.2), (0, -0.6, 0)), "side": ((4.2, -0.6, 0), (0, -0.6, 0)),
                 "three-quarter": ((2.8, -0.2, 3.0), (0, -0.7, 0.2)), "below": ((1.6, -3.4, 2.2), (0, -0.9, 0.3)),
                 "back": ((2.4, 1.2, -3.4), (0, -0.3, 0))}
        for view, (eye_at, target) in views.items():
            ps.look_at(eye_at, target)
            path = OUT / f"lines-{view}.png"
            ps.screenshot(str(path), transparent_bg=False)
            print("wrote", path)
    else:
        ps.show()


if __name__ == "__main__":
    main()
