"""What the head is drawn from: chains of cubic Bezier curves over pictures
of the reference, in the side and front views.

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

Some points are tied to landmarks (for the profile: back of neck, brow, nose
tip, lips, chin, front of neck; for the eye: its inner and outer corners, top
and bottom; for the jaw: its start, its corner and its end on the loop round
the ear; for the nose: the tip, the nostril and under the nose; for the lips:
the top, the corner and the bottom; for the mouth: the upper edge, the corner and
the lower edge); the rest are free. Points are kept as (x, y, z) in head radii.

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

import head_lines as L

HERE = Path(__file__).resolve().parent
DRAWING_PATH = HERE / "drawing.json"
PAGE_PATH = HERE / "drawing.html"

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
LIPS_LINE = "lips, through the top lip"
SHAPES = {"profile": {"closed": False, "views": ["side"]},
          "eye": {"closed": True, "views": ["front", "side"]},
          "jaw": {"closed": False, "views": ["front", "side"]},
          "nose": {"closed": False, "views": ["front", "side"]},
          "lips": {"closed": False, "views": ["front", "side"]},
          "mouth": {"closed": False, "views": ["front", "side"]}}
MARKS = {"profile": PROFILE_MARKS, "eye": EYE_MARKS, "jaw": JAW_MARKS, "nose": NOSE_MARKS, "lips": LIPS_MARKS,
         "mouth": MOUTH_MARKS}
CORNERS = {"profile": PROFILE_CORNERS, "jaw": {"jaw corner"}, "nose": {"tip", "nostril"}, "lips": {"lip corner"},
           "mouth": {"mouth corner"}}
# Ends on the profile: they follow it. True: its handle points straight across.
PINNED = {"jaw": {"first": True}, "nose": {"first": False, "last": True},
          "lips": {"first": True, "last": True}, "mouth": {"first": True, "last": True}}
TOLERANCE = {"profile": 0.015, "eye": 0.01, "jaw": 0.01, "nose": 0.006, "lips": 0.01, "mouth": 0.006}  # head radii (about 1 px of the drawing)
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


def default_shape(skin, lines, marks, shape):
    """A shape fitted to the reference's line."""
    line, at = reference_line(skin, lines, marks, shape)
    P = skin.V[line]
    n = len(P)
    closed = SHAPES[shape]["closed"]
    names = MARKS[shape]
    corners = CORNERS.get(shape, set())

    def tangents(k, mark):
        """(leaving, arriving) unit directions at index k."""
        if mark in ("jaw start", "lip top", "upper edge"):  # straight across, to meet its mirror image smoothly
            return np.array([1.0, 0, 0]), None
        if mark in ("lip bottom", "under the nose", "lower edge"):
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
    if shape == "profile":  # on the centre line exactly
        for a in anchors:
            for key in ("at", "in", "out"):
                if a[key] is not None:
                    a[key][0] = 0.0
    pin(anchors, shape, {"first": P[0], "last": P[-1]})
    return {"anchors": anchors}


def pin(anchors, shape, at):
    """Put a shape's pinned ends (PINNED) at `at` ({"first"/"last": the
    profile's vertex there}), each handle moved along and kept pointing
    straight across."""
    for end, across in PINNED.get(shape, {}).items():
        a, key = (anchors[0], "out") if end == "first" else (anchors[-1], "in")
        d = np.asarray(at[end], float) - np.asarray(a["at"], float)
        a["at"] = [0.0, float(at[end][1]), float(at[end][2])]
        h = np.asarray(a[key], float) + d
        a[key] = [float(abs(h[0])), a["at"][1], a["at"][2]] if across else h.tolist()


def default_drawing(skin, lines, marks):
    return {shape: default_shape(skin, lines, marks, shape) for shape in SHAPES}


def load(skin, lines, marks):
    """The drawing; a shape it lacks is fitted to the reference."""
    drawing = json.loads(DRAWING_PATH.read_text()) if DRAWING_PATH.exists() else {}
    for shape in SHAPES:
        if shape not in drawing:
            drawing[shape] = default_shape(skin, lines, marks, shape)
    return drawing


def check(drawing):
    """Raise ValueError unless each shape has every landmark once, in order,
    and every point has the handles it needs."""
    for shape, kind in SHAPES.items():
        A = drawing[shape]["anchors"]
        names = MARKS[shape]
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
    out. The pinned ends of the jaw, nose and lips are where the profile puts
    its vertices there."""
    check(drawing)
    out = {}
    for shape, kind in SHAPES.items():  # the profile first: the jaw starts on it
        A = drawing[shape]["anchors"]
        names = MARKS[shape]
        where = {a["mark"]: k for k, a in enumerate(A) if a.get("mark")}
        line, at = reference_line(skin, lines, marks, shape)
        if shape in PINNED:
            A = json.loads(json.dumps(A))
            pin(A, shape, {end: out[line[0 if end == "first" else -1]] for end in PINNED[shape]})
        P, n = skin.V[line], len(line)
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

def picture(skin, view):
    """The reference skin seen from the front or its right side, shaded, as
    PNG bytes, and the frame: picture pixel u = sign * (p[axis] - origin) *
    scale, v = (y_top - y) * scale. From the side the face looks left."""
    V, s, pad = skin.V, PICTURE_SCALE, 0.15
    axis, depth = (2, 0) if view == "side" else (0, 2)
    sign = -1 if view == "side" else 1
    origin = V[:, axis].max() + pad if sign < 0 else V[:, axis].min() - pad
    y_top = V[:, 1].max() + pad
    w = int((V[:, axis].max() - V[:, axis].min() + 2 * pad) * s)
    h = int((y_top - (V[:, 1].min() - pad)) * s)
    im = Image.new("RGB", (w, h), (255, 255, 255))
    draw = ImageDraw.Draw(im)
    uv = np.stack([sign * (V[:, axis] - origin) * s, (y_top - V[:, 1]) * s], 1)
    tris = np.array([(f[0], f[k], f[k + 1]) for f in skin.F for k in range(1, len(f) - 1)])
    a, b, c = V[tris[:, 0]], V[tris[:, 1]], V[tris[:, 2]]
    nrm = np.cross(b - a, c - a)
    nrm /= np.linalg.norm(nrm, axis=1, keepdims=True) + 1e-12
    toward = _unit(np.array([0.4, 0.45, 0.8] if view == "front" else [0.8, 0.45, 0.4]))
    light = 0.4 + 0.6 * np.abs(np.einsum("nk,k->n", nrm, toward))  # not @: false warnings on macOS
    order = np.argsort(V[tris].mean(1)[:, depth])  # far first, near on top
    base = np.array([236, 205, 190])
    for t in order:
        draw.polygon([tuple(uv[i]) for i in tris[t]], fill=tuple(int(v) for v in np.clip(base * light[t], 0, 255)))
    buf = io.BytesIO()
    im.save(buf, "PNG")
    return buf.getvalue(), {"axis": axis, "sign": sign, "origin": float(origin), "y_top": float(y_top),
                            "scale": s, "width": w, "height": h}


# --- the page ----------------------------------------------------------------------------

class Editor:
    """Serves the drawing page on this machine only. Every edit is written to
    drawing.json at once."""

    def __init__(self, skin=None, lines=None, marks=None):
        if skin is None:
            skin, lines, marks = L.build()
        self.skin, self.lines, self.marks = skin, lines, marks
        self.pictures, self.frames = {}, {}
        for view in ("side", "front"):
            self.pictures[view], self.frames[view] = picture(skin, view)
        self.reference = {}
        for shape in SHAPES:
            line, _ = reference_line(skin, lines, marks, shape)
            self.reference[shape] = skin.V[line].tolist()
        self._server = None
        self._lock = threading.Lock()

    def state(self, drawing):
        placed = place(drawing, self.skin, self.lines, self.marks)
        pins = {}  # where the pinned ends are: on the profile
        for shape, ends in PINNED.items():
            line, _ = reference_line(self.skin, self.lines, self.marks, shape)
            pins[shape] = {end: list(placed[line[0 if end == "first" else -1]]) for end in ends}
            pins[shape]["across"] = [end for end, across in ends.items() if across]
        return {"drawing": drawing, "shapes": SHAPES, "frames": self.frames, "reference": self.reference,
                "vertices": [list(p) for p in placed.values()], "pins": pins}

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
                elif self.path in ("/side.png", "/front.png"):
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
