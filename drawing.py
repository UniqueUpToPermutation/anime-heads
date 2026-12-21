"""What the head is drawn from: chains of cubic Bezier curves over pictures
of the reference, in the side, front, back, top and bottom views (the lines
across the back of the head are drawn from behind and the side, not the front;
from above and below only the lines the head doesn't hide show, and move in
depth only).

  profile  the centre line seen from the side: an open chain from the back of
           the neck over the head and down the face to the front of the neck
  eye      the outer eye loop (head_lines.py): a closed chain round the right
           eye; the left eye is its mirror image. Drawn in both views: the
           front view sets where its points are across and up the face, the
           side view how deep they are.
  jaw      the jaw line (head_lines.py's "jaw"): an open chain from the chin
           along the jaw to the jaw corner (a sharp point) and up the back of
           the jaw to the loop round the ear; the left is its mirror image.
           Drawn in both views. Its first point is the profile's chin, so it
           follows the profile and cannot be dragged; its handle there points
           straight across, so the jaw is smooth where it meets its mirror
           image.
  nose     the nostril triangle: an open chain from the nose tip (head_lines.py's
           "across the nose tip") out to the nostril's corner (a sharp point)
           and back along the loop round the mouth to the point under the
           nose; the left is its mirror image. Drawn in both views. Both ends
           are the profile's, so they follow it and cannot be dragged; the
           handle under the nose points straight across, the tip's is free.
  lips     the outline of the lips (head_lines.py's "lips, through the top
           lip"): an open chain from the front of the top lip out to the mouth's
           corner (a sharp point) and back under the bottom lip to the crease
           below it; the left is its mirror image. Drawn in both views. Both
           ends are the profile's, so they follow it and cannot be dragged;
           their handles point straight across.
  mouth    the line where the lips meet (head_lines.py's "round the lips"):
           from the upper lip's edge out to the mouth's corner and back along
           the lower lip's edge; pinned to the profile at both ends like the
           lips. With the mouth closed its two halves lie almost on top of
           each other.
  eye ring the loop round the eyes (head_lines.py's "round the eyes"): from the
           forehead round the eye and over the upper cheek to the nose; pinned
           to the profile at both ends like the lips. It starts with only three
           free points (SPARSE), placed where they fit the reference best.
  mouth ring  the loop round the mouth below the nose: from the nostril's
           corner (the nose's, so it follows the nose) round the side of the
           mouth to the crease above the chin (the profile's, handle straight
           across). It starts with one free point.
  ear      the loop round the ear: a closed chain through the jaw's end (the
           jaw's, so it follows the jaw; its handles are free). It starts
           with three free points.
  neck     the edge of the skin at the neck: from the back of the neck round
           the side to the front (both the profile's). One free point.
  back     the line across the back of the head, from the centre line (the
           profile's) out to behind the ear; its end is free. One free point.
  back top the line across the back of the head near the crown, from the
           centre line out to where it stops; just its two ends.
  neck base the bottom of the neck (where it starts to widen into the
           shoulders): from the back of the neck round the side to the front.
  neck front, neck back, neck side
           lines down the neck, from its edge at the head (pinned there) to
           the neck base (pinned there): front and back on the centre line,
           drawn from the side; the side one at the neck's widest point.
  brow to eye, above the eye, nose side, under the eye, over the head
           short lines joining other shapes, pinned to them at both ends:
           from the profile's brow to the eye loop; from the eye ring to the
           eye loop; from the nostril to the eye ring and on from there to the
           eye loop (the line nose to eye, in two); from the profile's middle
           of the forehead to the loop round the ear.
  cheek    a single point on the lower cheek (no curve).

Some points are tied to landmarks (for the profile: back of neck, brow, nose
tip, lips, chin, front of neck; for the eye: its inner and outer corners, top
and bottom; for the jaw: its start, its corner and its end on the loop round
the ear; for the nose: the tip, the nostril and under the nose; for the lips:
the top, the corner and the bottom; for the mouth: the upper edge, the corner and
the lower edge; for the eye ring: where it crosses the forehead and the nose); the rest are free. Points are kept as (x, y, z) in head radii.

The line's vertices are placed on the drawing: each vertex between two
landmarks keeps its share of the way between them, measured along the
reference's line, and goes to the same share of the way along the drawn
curve. The inside of the mouth (between the two lip edges) is not drawn.

  python drawing.py    serve the drawing page on its own

The face viewer (main.py) opens the page and rebuilds the head as you draw.
The drawing is kept in drawing.json.
"""
import io
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

import ear as E
import head_lines as L
import neck as NK

HERE = Path(__file__).resolve().parent
DRAWING_PATH = HERE / "drawing.json"
PAGE_PATH = HERE / "drawing.html"
DEFAULTS_PATH = HERE / "drawing_defaults.json"  # drawn shapes kept as the defaults (crease, eyebrow, lash)

# Landmarks each shape has points for, in order along it.
PROFILE_MARKS = ("back of neck", "brow", "nose tip", "top lip", "upper lip edge",
                 "lower lip edge", "bottom lip", "chin", "front of neck")
PROFILE_CORNERS = {"back of neck", "upper lip edge", "lower lip edge", "front of neck"}
GAP = ("upper lip edge", "lower lip edge")  # the lips meet here; the mouth's inside is not drawn
EYE_MARKS = ("inner corner", "top", "outer corner", "bottom")  # round the loop, either way
EYE_LINE = "eye, outer"
JAW_MARKS = ("jaw start", "jaw corner", "jaw end")
JAW_LINE = "jaw"
NOSE_MARKS = ("tip", "nostril", "under the nose")
LIPS_MARKS = ("lip top", "lip corner", "lip bottom")
MOUTH_MARKS = ("upper edge", "mouth corner", "lower edge")
MOUTH_LINE = "round the lips"
RING_MARKS = ("forehead", "over the nose")
RING_LINE = "round the eyes"
# Shapes started from a few free points at these reference vertices, not from the fit.
MOUTH_RING_MARKS = ("nostril", "above the chin")
EAR_MARKS = ("jaw end",)
NECK_MARKS = ("back of neck", "front of neck")
COLUMN_MARKS = ("top", "bottom")  # the lines down the neck: from the seam to the neck base
NECK_COLUMNS = {"neck front": "front", "neck back": "back", "neck side": "side"}  # neck.py's columns
BACK_MARKS = ("centre", "end")
# Short lines joining other shapes: (head_lines.py's line, first vertex, last vertex
# or None for its end); their ends are pinned to the shapes they join.
JOINS = {"brow to eye": ("brow to eye", None, None), "above the eye": ("above the eye", None, None),
         "nose side": ("nose to eye", None, 1401), "under the eye": ("nose to eye", 1401, None),
         "over the head": ("over the head", 1030, None)}
JOIN_MARKS = {"brow to eye": ("brow", "on the eye"), "above the eye": ("on the ring", "on the eye"),
              "nose side": ("on the nostril", "on the ring"), "under the eye": ("on the ring", "on the eye"),
              "over the head": ("forehead middle", "on the ear")}
CHEEK = 1584  # head_fill.POINTS["lower cheek"]
# Lines drawn as their right half, from the centre line out.
HALVES = {"neck": "neck", "back": "across the back of the head", "back top": "across the back top"}
SPARSE = {"eye ring": (1801, 1677, 1327), "mouth ring": (1435,), "ear": (1604, 1820, 1902),
          "neck": (1528,), "back": (1585,), "back top": ()}
LIPS_LINE = "lips, through the top lip"
SHAPES = {"profile": {"closed": False, "views": ["side"]},
          "eye": {"closed": True, "views": ["front", "side"]},
          "jaw": {"closed": False, "views": ["front", "side"]},
          "nose": {"closed": False, "views": ["front", "side"]},
          "lips": {"closed": False, "views": ["front", "side"]},
          "mouth": {"closed": False, "views": ["front", "side"]},
          "eye ring": {"closed": False, "views": ["front", "side"]},
          "mouth ring": {"closed": False, "views": ["front", "side"]},
          "ear": {"closed": True, "views": ["back", "side"]},  # with its handles; not from the front
          "neck": {"closed": False, "views": ["front", "back", "side"]},
          "back": {"closed": False, "views": ["back", "side"]},  # seen from behind, not the front
          "back top": {"closed": False, "views": ["back", "side"]},
          # The neck (neck.py): its bottom ring's right half, from the back of the neck round to the
          # front, then three lines down it from the seam to that ring (front and back on the centre
          # line, seen from the side; the side one from every side).
          "neck base": {"closed": False, "views": ["front", "back", "side"]},
          "neck front": {"closed": False, "views": ["side"]},
          "neck back": {"closed": False, "views": ["side"]},
          "neck side": {"closed": False, "views": ["front", "back", "side"]},
          **{name: {"closed": False, "views": ["front", "side"]} for name in JOINS},
          "cheek": {"closed": False, "views": ["front", "side"]},
          # Round the right eye, drawn from the front only and laid on the head as seen from there
          # (eyes.py); free outlines, on no line of the mesh. The iris is painted on the eyeball.
          **{name: {"closed": True, "views": ["front"], "free": True} for name in ("iris", "crease", "eyebrow")},
          # The lash: its top edge, from where it leaves the eye to where it meets it again. Its ends
          # slide along the eye ("on eye": where, as the eye chain's parameter); the eye between
          # them, over its top, is the lash's lower edge (eyes.py).
          "lash": {"closed": False, "views": ["front"], "free": True, "on_eye": True}}
# From straight above and below the head hides most lines (the forehead the face's); these show.
ABOVE = ("nose", "back top", "over the head")
BELOW = ("jaw", "nose", "lips", "eye ring", "mouth ring", "ear", "neck", "back", "cheek", "neck base")
for name in ABOVE:
    SHAPES[name]["views"].append("top")
for name in BELOW:
    SHAPES[name]["views"].append("bottom")
VIEWS = ("side", "front", "back", "top", "bottom")
FREE = [name for name, kind in SHAPES.items() if kind.get("free")]
# Colours on the page and in the viewer.
COLOURS = {"profile": "#d22", "eye": "#1a8a4a", "jaw": "#8e24aa", "nose": "#00897b", "lips": "#e65100",
           "mouth": "#c2185b", "eye ring": "#f9a825", "mouth ring": "#6d4c41", "ear": "#5c6bc0", "neck": "#2e7d32",
           "back": "#546e7a", "back top": "#78909c", "brow to eye": "#8d6e63", "above the eye": "#c0a000",
           "nose side": "#43a047", "under the eye": "#66bb6a", "over the head": "#9e9e9e", "cheek": "#1e88e5",
           "neck base": "#00838f", "neck front": "#ad1457", "neck back": "#6a1b9a", "neck side": "#ef6c00",
           "iris": "#3949ab", "lash": "#212121", "crease": "#a1887f", "eyebrow": "#5d4037"}
MARKS = {"profile": PROFILE_MARKS, "eye": EYE_MARKS, "jaw": JAW_MARKS, "nose": NOSE_MARKS, "lips": LIPS_MARKS,
         "mouth": MOUTH_MARKS, "eye ring": RING_MARKS, "mouth ring": MOUTH_RING_MARKS, "ear": EAR_MARKS,
         "neck": NECK_MARKS, "back": BACK_MARKS, "back top": BACK_MARKS, "neck base": NECK_MARKS,
         "neck front": COLUMN_MARKS, "neck back": COLUMN_MARKS, "neck side": COLUMN_MARKS, **JOIN_MARKS, "cheek": ("cheek",),
         "iris": (), "lash": ("inner end", "outer end"), "crease": (), "eyebrow": ()}
CORNERS = {"profile": PROFILE_CORNERS, "jaw": {"jaw corner"}, "nose": {"tip", "nostril"}, "lips": {"lip corner"},
           "mouth": {"mouth corner"}}
# Ends on the profile: they follow it. True: its handle points straight across.
PINNED = {"jaw": {"first": True}, "nose": {"first": False, "last": True},
          "lips": {"first": True, "last": True}, "mouth": {"first": True, "last": True},
          "eye ring": {"first": True, "last": True}, "mouth ring": {"first": False, "last": True},
          "ear": {"first": False}, "neck": {"first": True, "last": True},
          "back": {"first": True}, "back top": {"first": True},
          **{name: {"first": False, "last": False} for name in NECK_COLUMNS},
          **{name: {"first": name in ("brow to eye", "over the head"), "last": False} for name in JOINS}}
TOLERANCE = {"profile": 0.015, "eye": 0.01, "jaw": 0.01, "nose": 0.006, "lips": 0.01, "mouth": 0.006, "eye ring": 0.01, "mouth ring": 0.01, "ear": 0.01, "neck": 0.01, "back": 0.01, "back top": 0.01,
             "neck base": 0.01, "neck front": 0.01, "neck back": 0.01, "neck side": 0.01,
             **{name: 0.01 for name in JOINS}, "cheek": 0.01}  # head radii (about 1 px of the drawing)
PICTURE_SCALE = 360  # picture pixels per head radius


# --- curves --------------------------------------------------------------------

def cubic(p0, p1, p2, p3, t):
    t = np.asarray(t, float)[:, None]
    s = 1 - t
    return s ** 3 * p0 + 3 * s * s * t * p1 + 3 * s * t * t * p2 + t ** 3 * p3


def segment(anchors, i):
    a, b = anchors[i % len(anchors)], anchors[(i + 1) % len(anchors)]
    return [np.array(a["at"], float), np.array(a["out"], float), np.array(b["in"], float), np.array(b["at"], float)]


def sample(anchors, first, last, per=64):
    """Points along the drawn curve from anchor `first` to anchor `last`
    (for a closed chain, `last` may be past the end: it wraps)."""
    pts = [cubic(*segment(anchors, i), np.linspace(0, 1, per, endpoint=(i == last - 1))) for i in range(first, last)]
    return np.vstack(pts)


def _unit(v):
    n = np.linalg.norm(v)
    return v / n if n > 1e-12 else v


def _fit_one(P, t1, t2):
    """A cubic from P[0] to P[-1] leaving along t1 and arriving from along t2
    (t2 points back from the end), closest to the points P (Schneider)."""
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    u = d / d[-1]
    p0, p3 = P[0], P[-1]
    b = np.stack([(1 - u) ** 3, 3 * (1 - u) ** 2 * u, 3 * (1 - u) * u ** 2, u ** 3], 1)
    A1, A2 = b[:, 1:2] * t1, b[:, 2:3] * t2
    rest = P - (b[:, 0:1] + b[:, 1:2]) * p0 - (b[:, 2:3] + b[:, 3:4]) * p3
    M = np.array([[np.sum(A1 * A1), np.sum(A1 * A2)], [np.sum(A1 * A2), np.sum(A2 * A2)]])
    r = np.array([np.sum(A1 * rest), np.sum(A2 * rest)])
    chord = np.linalg.norm(p3 - p0)
    try:
        a1, a2 = np.linalg.solve(M, r)
    except np.linalg.LinAlgError:
        a1 = a2 = chord / 3
    if a1 < 1e-3 * chord or a2 < 1e-3 * chord:
        a1 = a2 = chord / 3
    ctrl = [p0, p0 + a1 * t1, p3 + a2 * t2, p3]
    err = np.linalg.norm(cubic(*ctrl, u) - P, axis=1)
    return ctrl, err


def _fit(P, t1, t2, tol):
    """Cubics through P (first and last fixed), split where they miss by
    more than tol. Returns a list of [p0, p1, p2, p3]."""
    ctrl, err = _fit_one(P, t1, t2)
    if err.max() <= tol or len(P) < 4:
        return [ctrl]
    k = int(np.clip(np.argmax(err), 1, len(P) - 2))
    tk = _unit(P[k + 1] - P[k - 1])
    return _fit(P[: k + 1], t1, -tk, tol) + _fit(P[k:], tk, t2, tol)


# --- the reference's lines the drawing is of ------------------------------------------

def reference_line(skin, lines, marks, shape):
    """The reference's vertices for a shape, in order, and the index of each
    landmark in that order. For the eye: the loop (not repeated at the end),
    started at its inner corner."""
    if shape == "profile":
        line = skin.centre_line()
        return line, {m: line.index(marks[m]) for m in PROFILE_MARKS}
    if shape == "jaw":
        line = list(lines[JAW_LINE])
        return line, {"jaw start": 0, "jaw corner": line.index(marks["jaw corner"]), "jaw end": len(line) - 1}
    if shape == "nose":
        c = lines["across the nose tip"]
        tip = c.index(marks["nose tip"])
        side = c[tip:] if skin.V[c[-1], 0] > 0 else c[tip::-1]
        ring = lines["round the mouth"][:-1]
        under = max((v for v in ring if abs(skin.V[v, 0]) < 1e-6), key=lambda v: skin.V[v, 1])
        n, b, k = len(ring), ring.index(under), ring.index(side[-1])
        step = 1 if (k - b) % n < n / 2 else -1
        base = [ring[(b + step * j) % n] for j in range((k - b) * step % n + 1)]
        line = side + base[::-1][1:]
        return line, {"tip": 0, "nostril": len(side) - 1, "under the nose": len(line) - 1}
    if shape == "cheek":
        return [CHEEK], {"cheek": 0}
    if shape == "neck base":
        line = NK.of(skin).base_line()
        return line, {"back of neck": 0, "front of neck": len(line) - 1}
    if shape in NECK_COLUMNS:
        line = NK.of(skin).column_line(NECK_COLUMNS[shape])
        return line, {"top": 0, "bottom": len(line) - 1}
    if shape in JOINS:
        name, first, last = JOINS[shape]
        p = list(lines[name])
        line = p[p.index(first) if first is not None else 0:(p.index(last) + 1) if last is not None else len(p)]
        a, b = JOIN_MARKS[shape]
        return line, {a: 0, b: len(line) - 1}
    if shape in HALVES:
        p = list(lines[HALVES[shape]])
        closed = p[0] == p[-1]
        p = p[:-1] if closed else p
        centre = [i for i, v in enumerate(p) if abs(skin.V[v, 0]) < 1e-6]
        if shape == "neck":
            n, a = len(p), p.index(marks["back of neck"])
            step = 1 if skin.V[p[(a + 1) % n], 0] > 0 else -1
            line = [p[a]]
            while True:
                line.append(p[(p.index(line[-1]) + step) % n])
                if abs(skin.V[line[-1], 0]) < 1e-6:
                    return line, {"back of neck": 0, "front of neck": len(line) - 1}
        c = centre[0]
        line = p[c:] if skin.V[p[-1], 0] > 0 else p[c::-1]
        return line, {"centre": 0, "end": len(line) - 1}
    if shape == "ear":
        ring = lines["round the ear"]
        ring = ring[:-1] if ring[0] == ring[-1] else list(ring)
        k = ring.index(marks["jaw end"])
        return ring[k:] + ring[:k], {"jaw end": 0}
    if shape == "mouth ring":
        nose, at = reference_line(skin, lines, marks, "nose")
        corner, under = nose[at["nostril"]], nose[-1]
        ring = lines["round the mouth"][:-1]
        n, k = len(ring), ring.index(corner)
        for step in (1, -1):  # from the nostril corner away from the nose, to the centre line
            line = [corner]
            while len(line) == 1 or abs(skin.V[line[-1], 0]) > 1e-6:
                line.append(ring[(ring.index(line[-1]) + step) % n])
            if line[-1] != under:
                return line, {"nostril": 0, "above the chin": len(line) - 1}
    if shape == "eye ring":
        ring = lines[RING_LINE][:-1]
        centre = [v for v in ring if abs(skin.V[v, 0]) < 1e-6]
        top = max(centre, key=lambda v: skin.V[v, 1])
        n, i = len(ring), ring.index(top)
        step = 1 if skin.V[ring[(i + 1) % n], 0] > 0 else -1
        line = [top]
        while True:
            line.append(ring[(ring.index(line[-1]) + step) % n])
            if abs(skin.V[line[-1], 0]) < 1e-6:
                break
        return line, {"forehead": 0, "over the nose": len(line) - 1}
    if shape in ("lips", "mouth"):
        name, top_mark, names = ((LIPS_LINE, "top lip", LIPS_MARKS) if shape == "lips"
                                 else (MOUTH_LINE, "upper lip edge", MOUTH_MARKS))
        ring = lines[name][:-1]
        n, top = len(ring), ring.index(marks[top_mark])
        step = 1 if skin.V[ring[(top + 1) % n], 0] > 0 else -1
        line = [ring[top]]
        while True:
            line.append(ring[(ring.index(line[-1]) + step) % n])
            if abs(skin.V[line[-1], 0]) < 1e-6:
                break
        corner = int(np.argmax(skin.V[line, 0]))
        return line, {names[0]: 0, names[1]: corner, names[2]: len(line) - 1}
    ring = lines[EYE_LINE][:-1]
    V = skin.V[ring]
    at = {"inner corner": int(np.argmin(V[:, 0])), "top": int(np.argmax(V[:, 1])),
          "outer corner": int(np.argmax(V[:, 0])), "bottom": int(np.argmin(V[:, 1]))}
    start = at["inner corner"]
    ring = ring[start:] + ring[:start]
    at = {m: (k - start) % len(ring) for m, k in at.items()}
    if at["top"] > at["bottom"]:  # go round the same way as EYE_MARKS
        ring = ring[:1] + ring[1:][::-1]
        at = {m: (-k) % len(ring) for m, k in at.items()}
    return ring, at


def points(skin, line):
    """The reference's places for a line's vertices: the head's, and the
    neck's below the seam (numbered after the head's, neck.py)."""
    return NK.of(skin).points(line, skin)


def _closed_outline(P, k):
    """A smooth closed chain through k points spread round the polygon P
    (Catmull-Rom handles)."""
    P = np.asarray(P, float)
    idx = np.linspace(0, len(P), k, endpoint=False).astype(int)
    Q = P[idx]
    anchors = []
    for i in range(k):
        d = (Q[(i + 1) % k] - Q[i - 1]) / 6
        anchors.append({"at": Q[i].tolist(), "in": (Q[i] - d).tolist(), "out": (Q[i] + d).tolist(),
                        "mark": None, "corner": False})
    return {"anchors": anchors}


def eye_point(anchors, t):
    """The point at parameter t along the closed eye chain (segment index plus
    the place along it)."""
    n = len(anchors)
    t = float(t) % n
    i = min(int(t), n - 1)
    return cubic(*segment(anchors, i), [t - i])[0]


def eye_arc(anchors, t0, t1, count):
    """count points along the eye from t0 to t1, the way round that passes its
    top landmark, evenly spaced along it."""
    n = len(anchors)
    top = next(k for k, a in enumerate(anchors) if a.get("mark") == "top")
    forward = (t1 - t0) % n
    up = ((top - t0) % n) <= forward
    span = forward if up else -((t0 - t1) % n)
    P = np.array([eye_point(anchors, t0 + span * u) for u in np.linspace(0, 1, 400)])
    return _even(P, count)


def _even(P, count):
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    u = np.linspace(0, s[-1], count)
    return np.column_stack([np.interp(u, s, P[:, k]) for k in range(P.shape[1])])


def lash_outline(drawing, count=80):
    """The lash's lower edge (along the eye) and its top edge, each as count
    points from the inner end to the outer end, evenly spaced."""
    eye = drawing["eye"]["anchors"]
    t0, t1 = drawing["lash"]["on eye"]
    A = drawing["lash"]["anchors"]
    return eye_arc(eye, t0, t1, count), _even(sample(A, 0, len(A) - 1, per=64), count)


def default_lash(eye):
    """A lash over the given eye (its anchors): from its inner corner to its
    outer corner, thickening outwards, with a wing past the outer corner."""
    marks = {a.get("mark"): k for k, a in enumerate(eye)}
    t0, t1 = float(marks["inner corner"]), float(marks["outer corner"])
    base = eye_arc(eye, t0, t1, 9)
    up = np.array([0.0, 1.0, 0.0])
    u = np.linspace(0, 1, 9)[:, None]
    # Away from the eye, seen from the front: across the eye curve, on the side away from its middle.
    middle = np.mean([a["at"] for a in eye], axis=0)
    along = np.gradient(base, axis=0) * (1, 1, 0)
    away = np.c_[-along[:, 1], along[:, 0], np.zeros(len(base))]
    away /= np.linalg.norm(away, axis=1, keepdims=True)
    away *= np.sign(np.einsum("nk,nk->n", away, (base - middle) * (1, 1, 0)))[:, None]
    top = base + away * (0.006 + 0.024 * u)
    out = _unit(base[-1] - base[-2]) * (1, 1, 0)
    wing = base[-1] + 0.05 * _unit(out + up * 0.6)
    pts = [base[0]] + list(top[2:7:2]) + [wing, base[-1]]
    anchors = []
    for k, p in enumerate(pts):
        prev, nxt = pts[max(k - 1, 0)], pts[min(k + 1, len(pts) - 1)]
        d = (np.asarray(nxt) - np.asarray(prev)) / 6
        a = {"at": list(map(float, p)), "in": (p - d).tolist() if k else None,
             "out": (p + d).tolist() if k < len(pts) - 1 else None,
             "mark": "inner end" if k == 0 else "outer end" if k == len(pts) - 1 else None,
             "corner": k in (0, len(pts) - 2, len(pts) - 1)}
        anchors.append(a)
    return {"anchors": anchors, "on eye": [t0, t1]}


def default_eye_shape(skin, lines, shape):
    """Starting shapes round the right eye, from the reference's eye opening
    (front view; the depth is not used)."""
    V = skin.V
    ring = list(dict.fromkeys(lines["eye"]))
    P = V[ring]
    i, j = int(np.argmin(P[:, 0])), int(np.argmax(P[:, 0]))
    a = [ring[(i + k) % len(ring)] for k in range((j - i) % len(ring) + 1)]
    b = [ring[(i - k) % len(ring)] for k in range((i - j) % len(ring) + 1)]
    upper = V[a] if V[a, 1].mean() > V[b, 1].mean() else V[b]  # inner corner to outer corner, over the top
    z = P[:, 2].max()
    centre = np.array([P[:, 0].mean(), P[:, 1].mean(), z])
    width, height = np.ptp(P[:, 0]), np.ptp(P[:, 1])
    t = np.linspace(0, 1, len(upper))[:, None]
    up = np.array([0.0, 1.0, 0.0])
    flat = lambda Q: np.c_[Q[:, :2], np.full(len(Q), z)]
    if shape == "iris":
        rx, ry, c = 0.24 * width, 0.47 * height, centre + (0.0, -0.01, 0.0)
        e = 0.5523  # a circle from four cubics
        pts = [c + (rx, 0, 0), c + (0, ry, 0), c - (rx, 0, 0), c - (0, ry, 0)]
        outs = [(0, e * ry, 0), (-e * rx, 0, 0), (0, -e * ry, 0), (e * rx, 0, 0)]
        return {"anchors": [{"at": p.tolist(), "in": (p - np.array(o)).tolist(), "out": (p + np.array(o)).tolist(),
                             "mark": None, "corner": False} for p, o in zip(pts, outs)]}
    if shape == "crease":  # a thin line above the lid
        mid = upper[int(0.15 * len(upper)):int(0.92 * len(upper)) + 1]
        mid = centre + (mid - centre) * (1.05, 1.0, 1.0) + up * 0.05
        return _closed_outline(flat(np.vstack([mid + up * 0.004, (mid - up * 0.004)[::-1]])), 8)
    if shape == "eyebrow":  # an arc well above the eye, tapering outwards
        arc = centre + (upper - centre) * (1.15, 1.2, 1.0) + up * 0.13
        half = (0.016 * (1 - 0.6 * t))
        return _closed_outline(flat(np.vstack([arc + up * half, (arc - up * half)[::-1]])), 10)
    raise KeyError(shape)


def default_shape(skin, lines, marks, shape):
    """A shape fitted to the reference's line, or the drawn default kept in
    drawing_defaults.json."""
    if DEFAULTS_PATH.exists():
        kept = json.loads(DEFAULTS_PATH.read_text())
        if shape in kept:
            return kept[shape]
    if shape == "lash":
        return default_lash(default_shape(skin, lines, marks, "eye")["anchors"])
    if SHAPES[shape].get("free"):
        return default_eye_shape(skin, lines, shape)
    line, at = reference_line(skin, lines, marks, shape)
    P = points(skin, line)
    n = len(P)
    closed = SHAPES[shape]["closed"]
    names = MARKS[shape]
    corners = CORNERS.get(shape, set())

    def tangents(k, mark):
        """(leaving, arriving) unit directions at index k. The straight-across
        ends are other shapes' ends on the centre line; the profile shares
        some of their names (brow, back and front of neck) but runs along the
        centre line itself."""
        if shape != "profile" and mark in ("jaw start", "lip top", "upper edge", "forehead", "back of neck", "centre", "brow",
                    "forehead middle"):  # straight across, to meet its mirror image smoothly
            return np.array([1.0, 0, 0]), None
        if shape != "profile" and mark in ("lip bottom", "under the nose", "lower edge", "over the nose", "above the chin", "front of neck"):
            return None, np.array([-1.0, 0, 0])
        if closed:
            t = _unit(P[(k + 1) % n] - P[k - 1])
            return t, t
        if mark in corners:
            fwd = _unit(P[k + 1] - P[k]) if k + 1 < n else None
            back = _unit(P[k] - P[k - 1]) if k > 0 else None
            return fwd, back
        t = _unit(P[min(k + 1, n - 1)] - P[max(k - 1, 0)])
        return t, t

    if len(names) == 1 and not closed:  # a single point
        return {"anchors": [{"at": P[0].tolist(), "in": None, "out": None, "mark": names[0], "corner": False}]}
    pairs = list(zip(names, names[1:])) + ([(names[-1], names[0])] if closed else [])
    anchors = []
    for a, b in pairs:
        i, j = at[a], at[b]
        if closed and j <= i:
            j += n
        idx = [k % n for k in range(i, j + 1)]
        if (a, b) == GAP:
            p0, p3 = P[i], P[j]
            ctrl = [[p0, p0 + (p3 - p0) / 3, p3 - (p3 - p0) / 3, p3]]
        elif shape in SPARSE:  # one cubic between each pair of the chosen points
            stops = [i] + sorted(line.index(v) for v in SPARSE[shape]) + [j]
            ctrl = []
            for s0, s1 in zip(stops, stops[1:]):
                t0 = tangents(s0 % n, a if s0 == i else None)[0]
                t1 = tangents(s1 % n, b if s1 == j else None)[1]
                ctrl.append(_fit_one(P[[k % n for k in range(s0, s1 + 1)]], t0, -t1)[0])
        else:
            ctrl = _fit(P[idx], tangents(i, a)[0], -tangents(j % n, b)[1], TOLERANCE[shape])
        for m, (p0, p1, p2, p3) in enumerate(ctrl):
            if not anchors:
                anchors.append({"at": p0.tolist(), "in": None, "out": None, "mark": a, "corner": a in corners})
            anchors[-1]["out"] = p1.tolist()
            last = m == len(ctrl) - 1
            anchors.append({"at": p3.tolist(), "in": p2.tolist(), "out": None,
                            "mark": b if last else None, "corner": (b in corners) if last else False})
    if closed:  # the last anchor is the first again
        anchors[0]["in"] = anchors[-1]["in"]
        anchors.pop()
    if shape in ("profile", "neck front", "neck back"):  # on the centre line exactly
        for a in anchors:
            for key in ("at", "in", "out"):
                if a[key] is not None:
                    a[key][0] = 0.0
    pin(anchors, shape, {"first": P[0], "last": P[-1]})
    return {"anchors": anchors}


def pin(anchors, shape, at):
    """Put a shape's pinned ends (PINNED) at `at` ({"first"/"last": where the
    profile, the nose or the jaw puts that vertex}), each handle moved along; kept
    pointing straight across where PINNED says so."""
    for end, across in PINNED.get(shape, {}).items():
        a, key = (anchors[0], "out") if end == "first" else (anchors[-1], "in")
        d = np.asarray(at[end], float) - np.asarray(a["at"], float)
        a["at"] = [float(v) for v in at[end]]
        h = np.asarray(a[key], float) + d
        a[key] = [float(abs(h[0])), a["at"][1], a["at"][2]] if across else h.tolist()
        if SHAPES[shape]["closed"]:  # its other handle moves along too
            a["in"] = (np.asarray(a["in"], float) + d).tolist()


def default_drawing(skin, lines, marks):
    drawing = {shape: default_shape(skin, lines, marks, shape) for shape in SHAPES}
    drawing["ear handles"] = E.default_handles()
    return drawing


def load(skin, lines, marks):
    """The drawing; a shape it lacks is fitted to the reference."""
    drawing = json.loads(DRAWING_PATH.read_text()) if DRAWING_PATH.exists() else {}
    for shape in SHAPES:
        if shape not in drawing:
            drawing[shape] = default_shape(skin, lines, marks, shape)
    if "ear handles" not in drawing:
        drawing["ear handles"] = E.default_handles()
    if "on eye" not in drawing["lash"]:  # an older lash, drawn as an outline
        drawing["lash"] = default_lash(drawing["eye"]["anchors"])
    return drawing


def check(drawing):
    """Raise ValueError unless each shape has every landmark once, in order,
    and every point has the handles it needs (and the ear's handles are
    whole)."""
    E.check_handles(drawing.get("ear handles") or E.default_handles())
    for shape, kind in SHAPES.items():
        A = drawing[shape]["anchors"]
        names = MARKS[shape]
        if kind.get("on_eye"):
            on = drawing[shape].get("on eye") or ()
            n = len(drawing["eye"]["anchors"])
            if len(on) != 2 or not all(0 <= float(v) < n for v in on):
                raise ValueError("the %s's ends must be on the eye" % shape)
            if len(A) < 2 or A[0].get("mark") != names[0] or A[-1].get("mark") != names[-1]:
                raise ValueError("the %s must run from its %s to its %s" % (shape, names[0], names[-1]))
            for k, a in enumerate(A):
                for key, need in (("at", True), ("in", k > 0), ("out", k < len(A) - 1)):
                    if need and len(a.get(key) or ()) != 3:
                        raise ValueError("%s point %d has no %s" % (shape, k, key))
            continue
        if kind.get("free"):
            if len(A) < 3:
                raise ValueError("the %s needs at least 3 points" % shape)
            for k, a in enumerate(A):
                if not all(len(a.get(key) or ()) == 3 for key in ("at", "in", "out")):
                    raise ValueError("%s point %d has no position or handles" % (shape, k))
            continue
        seen = tuple(a.get("mark") for a in A if a.get("mark"))
        if kind["closed"]:
            k = seen.index(names[0]) if names[0] in seen else 0
            seen = seen[k:] + seen[:k]
        if seen != names:
            raise ValueError("the %s's landmarks must be %s in that order, not %s" % (shape, names, list(seen)))
        if not kind["closed"] and (A[0].get("mark") != names[0] or A[-1].get("mark") != names[-1]):
            raise ValueError("the %s must start at its %s and end at its %s" % (shape, names[0], names[-1]))
        for k, a in enumerate(A):
            if len(a.get("at") or ()) != 3:
                raise ValueError("%s point %d has no position" % (shape, k))
            for key, need in (("in", kind["closed"] or k > 0), ("out", kind["closed"] or k < len(A) - 1)):
                if need and len(a.get(key) or ()) != 3:
                    raise ValueError("%s point %d has no %s handle" % (shape, k, key))


def place(drawing, skin, lines, marks):
    """Where the drawn lines' vertices go: {vertex: (x, y, z)} (the right
    side's; the left is its mirror image). The inside of the mouth is left
    out. Pinned ends are where an earlier shape (the profile, nose, eye, eye
    ring, jaw) puts that vertex."""
    check(drawing)
    out = {}
    for shape, kind in SHAPES.items():  # the profile first: the jaw starts on it
        if kind.get("free"):
            continue
        A = drawing[shape]["anchors"]
        names = MARKS[shape]
        where = {a["mark"]: k for k, a in enumerate(A) if a.get("mark")}
        line, at = reference_line(skin, lines, marks, shape)
        if shape in PINNED:
            A = json.loads(json.dumps(A))
            pin(A, shape, {end: out[line[0 if end == "first" else -1]] for end in PINNED[shape]})
        P, n = points(skin, line), len(line)
        if len(names) == 1 and not kind["closed"]:  # a single point
            out[line[0]] = tuple(A[0]["at"])
            continue
        pairs = list(zip(names, names[1:])) + ([(names[-1], names[0])] if kind["closed"] else [])
        for a, b in pairs:
            i, j = at[a], at[b]
            if kind["closed"] and j <= i:
                j += n
            out[line[i % n]] = tuple(A[where[a]]["at"])
            out[line[j % n]] = tuple(A[where[b]]["at"])
            if (a, b) == GAP:
                continue
            idx = [k % n for k in range(i, j + 1)]
            ref = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P[idx], axis=0), axis=1))]
            share = ref / ref[-1]
            first, last = where[a], where[b]
            if kind["closed"] and last <= first:
                last += len(A)
            C = sample(A, first, last)
            d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(C, axis=0), axis=1))]
            d /= d[-1]
            for k in range(1, len(idx) - 1):
                out[line[idx[k]]] = tuple(float(np.interp(share[k], d, C[:, c])) for c in range(3))
    return out


# --- pictures --------------------------------------------------------------------------

# How each view lays the head out: picture u = sign * (p[axis] - origin) * scale,
# v = vsign * (p[vaxis] - vorigin) * scale; near is the high end of depth if near > 0.
LAYOUT = {"front": dict(axis=0, sign=1, vaxis=1, depth=2, near=1, light=[0.4, 0.45, 0.8]),
          "back": dict(axis=0, sign=-1, vaxis=1, depth=2, near=-1, light=[-0.4, 0.45, -0.8]),
          "side": dict(axis=2, sign=-1, vaxis=1, depth=0, near=1, light=[0.8, 0.45, 0.4]),
          "top": dict(axis=0, sign=1, vaxis=2, depth=1, near=1, light=[0.3, 0.85, 0.4]),
          "bottom": dict(axis=0, sign=-1, vaxis=2, depth=1, near=-1, light=[-0.3, -0.85, 0.4])}


def picture(skin, view):
    """The reference skin seen from the front, behind, its right side, above or
    below, shaded, as PNG bytes, and the frame (see LAYOUT). From the side the
    face looks left; from behind the head's right side is on the left; from
    above and below the face is at the bottom."""
    nk = NK.of(skin)
    V = np.vstack([skin.V, nk.rest[nk.below]])  # the head and, below it, the neck
    F = list(skin.F) + [nk.number[f].tolist() for f in nk.faces]
    s, pad = PICTURE_SCALE, 0.15
    L_ = LAYOUT[view]
    axis, vaxis, sign = L_["axis"], L_["vaxis"], L_["sign"]
    vsign = -1 if vaxis == 1 else 1  # height up the picture; depth (back at the top) down it
    origin = V[:, axis].max() + pad if sign < 0 else V[:, axis].min() - pad
    vorigin = V[:, vaxis].max() + pad if vsign < 0 else V[:, vaxis].min() - pad
    w = int((V[:, axis].max() - V[:, axis].min() + 2 * pad) * s)
    h = int((V[:, vaxis].max() - V[:, vaxis].min() + 2 * pad) * s)
    im = Image.new("RGB", (w, h), (255, 255, 255))
    draw = ImageDraw.Draw(im)
    uv = np.stack([sign * (V[:, axis] - origin) * s, vsign * (V[:, vaxis] - vorigin) * s], 1)
    tris = np.array([(f[0], f[k], f[k + 1]) for f in F for k in range(1, len(f) - 1)])
    a, b, c = V[tris[:, 0]], V[tris[:, 1]], V[tris[:, 2]]
    nrm = np.cross(b - a, c - a)
    nrm /= np.linalg.norm(nrm, axis=1, keepdims=True) + 1e-12
    toward = _unit(np.array(L_["light"]))
    light = 0.4 + 0.6 * np.abs(np.einsum("nk,k->n", nrm, toward))  # not @: false warnings on macOS
    order = np.argsort(V[tris].mean(1)[:, L_["depth"]] * L_["near"])  # far first, near on top
    base = np.array([236, 205, 190])
    for t in order:
        draw.polygon([tuple(uv[i]) for i in tris[t]], fill=tuple(int(v) for v in np.clip(base * light[t], 0, 255)))
    buf = io.BytesIO()
    im.save(buf, "PNG")
    return buf.getvalue(), {"axis": axis, "sign": sign, "origin": float(origin), "vaxis": vaxis, "vsign": vsign,
                            "vorigin": float(vorigin), "scale": s, "width": w, "height": h}


# --- the page ----------------------------------------------------------------------------

class Editor:
    """Serves the drawing page on this machine only. Every edit is written to
    drawing.json at once."""

    def __init__(self, skin=None, lines=None, marks=None):
        if skin is None:
            skin, lines, marks = L.build()
        self.skin, self.lines, self.marks = skin, lines, marks
        self.pictures, self.frames = {}, {}
        for view in VIEWS:
            self.pictures[view], self.frames[view] = picture(skin, view)
        import head_fill as H
        mirror = H.mirror_of(skin)
        self.ear = E.Ear(skin, lines["round the ear"], H.ears(skin, lines, mirror) & H.main_piece(skin), mirror)
        self.reference = {}
        for shape in SHAPES:
            if SHAPES[shape].get("free"):
                self.reference[shape] = []
                continue
            line, _ = reference_line(skin, lines, marks, shape)
            self.reference[shape] = points(skin, line).tolist()
        self._server = None
        self._lock = threading.Lock()

    def state(self, drawing):
        placed = place(drawing, self.skin, self.lines, self.marks)
        pins = {}  # where the pinned ends are: on the profile
        for shape, ends in PINNED.items():
            line, _ = reference_line(self.skin, self.lines, self.marks, shape)
            pins[shape] = {end: list(placed[line[0 if end == "first" else -1]]) for end in ends}
            pins[shape]["across"] = [end for end, across in ends.items() if across]
        return {"drawing": drawing, "shapes": SHAPES, "colours": COLOURS, "frames": self.frames, "reference": self.reference,
                "vertices": [list(p) for p in placed.values()], "pins": pins,
                "ear": {"names": list(E.HANDLES), "base": self.ear.handle_positions(
                    [placed[v] for v in self.ear.loop]).tolist()}}

    def start(self):
        if self._server is None:
            self._server = ThreadingHTTPServer(("127.0.0.1", 0), self._handler())
            threading.Thread(target=self._server.serve_forever, daemon=True).start()
        return f"http://127.0.0.1:{self._server.server_address[1]}/"

    def _handler(self):
        editor = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def _send(self, body, kind, code=200):
                self.send_response(code)
                self.send_header("Content-Type", kind)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)

            def _json(self, obj, code=200):
                self._send(json.dumps(obj).encode(), "application/json", code)

            def do_GET(self):
                if self.path == "/":
                    self._send(PAGE_PATH.read_bytes(), "text/html; charset=utf-8")
                elif self.path in tuple("/%s.png" % v for v in VIEWS):
                    self._send(editor.pictures[self.path[1:-4]], "image/png")
                elif self.path == "/drawing":
                    with editor._lock:
                        self._json(editor.state(load(editor.skin, editor.lines, editor.marks)))
                else:
                    self._send(b"not found", "text/plain", 404)

            def do_POST(self):
                body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
                with editor._lock:
                    try:
                        if self.path == "/drawing":
                            drawing = json.loads(body)
                        elif self.path == "/reset":
                            drawing = default_drawing(editor.skin, editor.lines, editor.marks)
                        elif self.path == "/reset-shape":  # one shape back to its default points
                            ask = json.loads(body)
                            drawing, shape = ask["drawing"], ask["shape"]
                            if shape not in SHAPES:
                                raise KeyError(shape)
                            kept = json.loads(DEFAULTS_PATH.read_text()) if DEFAULTS_PATH.exists() else {}
                            drawing[shape] = default_lash(drawing["eye"]["anchors"]) if shape == "lash" and "lash" not in kept else \
                                default_shape(editor.skin, editor.lines, editor.marks, shape)
                        else:
                            return self._send(b"not found", "text/plain", 404)
                        state = editor.state(drawing)  # checks it
                    except (ValueError, KeyError, TypeError, IndexError) as e:
                        return self._json({"error": str(e)}, 400)
                    DRAWING_PATH.write_text(json.dumps(drawing, indent=1))
                    self._json(state)

        return Handler


def main():
    editor = Editor()
    url = editor.start()
    print("drawing page:", url, "(Ctrl-C to stop)")
    try:
        threading.Event().wait()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
