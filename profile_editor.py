"""The centre-line profile as a drawing: an open chain of cubic Bezier curves
in the side view, from the back of the neck over the head and down the face
to the front of the neck. Some anchors are tied to landmarks (back of neck,
brow, nose tip, lips, chin, front of neck); the rest are free.

The centre-line vertices are placed on the drawing: each vertex between two
landmarks keeps its share of the way between them, measured along the
reference's centre line, and goes to the same share of the way along the
drawn curve. The inside of the mouth (between the two lip edges) is not on
the drawing.

  python profile_editor.py    serve the drawing page on its own

The face viewer (main.py) opens the page and rebuilds the head as you draw.
The drawing is kept in profile.json.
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
PROFILE_PATH = HERE / "profile.json"
PAGE_PATH = HERE / "profile_editor.html"

# Landmarks the drawing has anchors for, in order along the centre line.
MARKS = ("back of neck", "brow", "nose tip", "top lip", "upper lip edge",
         "lower lip edge", "bottom lip", "chin", "front of neck")
CORNERS = {"back of neck", "upper lip edge", "lower lip edge", "front of neck"}
GAP = ("upper lip edge", "lower lip edge")  # the lips meet here; the mouth's inside is not drawn
FIT_TOLERANCE = 0.015  # head radii (about 1 px of the drawing): 18 anchors for the reference
PICTURE_SCALE = 360  # picture pixels per head radius


# --- curves --------------------------------------------------------------------

def cubic(p0, p1, p2, p3, t):
    t = np.asarray(t, float)[:, None]
    s = 1 - t
    return s ** 3 * p0 + 3 * s * s * t * p1 + 3 * s * t * t * p2 + t ** 3 * p3


def segment(anchors, i):
    a, b = anchors[i], anchors[i + 1]
    return [np.array(a["at"], float), np.array(a["out"], float), np.array(b["in"], float), np.array(b["at"], float)]


def sample(anchors, first, last, per=64):
    """Points along the drawn curve from anchor `first` to anchor `last`."""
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


def _fit(P, t1, t2):
    """Cubics through P (first and last fixed), split where they miss by
    more than the tolerance. Returns a list of [p0, p1, p2, p3]."""
    ctrl, err = _fit_one(P, t1, t2)
    if err.max() <= FIT_TOLERANCE or len(P) < 4:
        return [ctrl]
    k = int(np.clip(np.argmax(err), 1, len(P) - 2))
    tk = _unit(P[k + 1] - P[k - 1])
    return _fit(P[: k + 1], t1, -tk) + _fit(P[k:], tk, t2)


def reference_profile(skin, marks):
    """The reference's centre line, (z, y) per vertex in order, and the
    index of each landmark in it."""
    line = skin.centre_line()
    return line, {m: line.index(marks[m]) for m in MARKS}


def default_profile(skin, marks):
    """The drawing fitted to the reference's centre line."""
    line, at = reference_profile(skin, marks)
    P = skin.V[line][:, [2, 1]]

    def tangents(k, mark):
        """(leaving, arriving) unit directions at line index k."""
        if mark in CORNERS:
            fwd = _unit(P[min(k + 1, len(P) - 1)] - P[k]) if k + 1 < len(P) else None
            back = _unit(P[k] - P[k - 1]) if k > 0 else None
            return fwd, back
        t = _unit(P[min(k + 1, len(P) - 1)] - P[max(k - 1, 0)])
        return t, t

    anchors = []
    for a, b in zip(MARKS, MARKS[1:]):
        i, j = at[a], at[b]
        if (a, b) == GAP:
            p0, p3 = P[i], P[j]
            ctrl = [[p0, p0 + (p3 - p0) / 3, p3 - (p3 - p0) / 3, p3]]
        else:
            t1 = tangents(i, a)[0]
            t2 = -tangents(j, b)[1]
            ctrl = _fit(P[i: j + 1], t1, t2)
        for n, (p0, p1, p2, p3) in enumerate(ctrl):
            if not anchors:
                anchors.append({"at": p0.tolist(), "in": None, "out": None, "mark": a, "corner": a in CORNERS})
            anchors[-1]["out"] = p1.tolist()
            last = n == len(ctrl) - 1
            anchors.append({"at": p3.tolist(), "in": p2.tolist(), "out": None,
                            "mark": b if last else None, "corner": (b in CORNERS) if last else False})
    return {"anchors": anchors}


def load(skin, marks):
    if PROFILE_PATH.exists():
        return json.loads(PROFILE_PATH.read_text())
    return default_profile(skin, marks)


def check(profile):
    """Raise ValueError unless the drawing has every landmark once, in order,
    and every anchor has the handles it needs."""
    A = profile["anchors"]
    seen = [a.get("mark") for a in A if a.get("mark")]
    if tuple(seen) != MARKS:
        raise ValueError("the landmarks must be %s in that order, not %s" % (MARKS, seen))
    if A[0].get("mark") != MARKS[0] or A[-1].get("mark") != MARKS[-1]:
        raise ValueError("the drawing must start and end at the neck")
    for k, a in enumerate(A):
        for key, need in (("in", k > 0), ("out", k < len(A) - 1)):
            if need and (a.get(key) is None or len(a[key]) != 2):
                raise ValueError("anchor %d has no %s handle" % (k, key))


def place(profile, skin, marks):
    """Where the centre-line vertices go on the drawing: {vertex: (z, y)}.
    The inside of the mouth is left out."""
    check(profile)
    A = profile["anchors"]
    where = {a["mark"]: k for k, a in enumerate(A) if a.get("mark")}
    line, at = reference_profile(skin, marks)
    P = skin.V[line][:, [2, 1]]
    out = {}
    for a, b in zip(MARKS, MARKS[1:]):
        i, j = at[a], at[b]
        out[line[i]] = tuple(A[where[a]]["at"])
        out[line[j]] = tuple(A[where[b]]["at"])
        if (a, b) == GAP:
            continue
        ref = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P[i: j + 1], axis=0), axis=1))]
        share = ref / ref[-1]
        C = sample(A, where[a], where[b])
        d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(C, axis=0), axis=1))]
        d /= d[-1]
        for k in range(1, j - i):
            z = np.interp(share[k], d, C[:, 0])
            y = np.interp(share[k], d, C[:, 1])
            out[line[i + k]] = (float(z), float(y))
    return out


# --- the side picture ------------------------------------------------------------

def side_picture(skin):
    """The reference skin seen from its right side, shaded, as PNG bytes, and
    the frame: picture pixel = ((z_front - z) * scale, (y_top - y) * scale),
    so the face looks left."""
    V, s = skin.V, PICTURE_SCALE
    pad = 0.15
    z_front, y_top = V[:, 2].max() + pad, V[:, 1].max() + pad
    w = int((z_front - (V[:, 2].min() - pad)) * s)
    h = int((y_top - (V[:, 1].min() - pad)) * s)
    im = Image.new("RGB", (w, h), (255, 255, 255))
    draw = ImageDraw.Draw(im)
    uv = np.stack([(z_front - V[:, 2]) * s, (y_top - V[:, 1]) * s], 1)
    tris = []
    for f in skin.F:
        for k in range(1, len(f) - 1):
            tris.append((f[0], f[k], f[k + 1]))
    tris = np.array(tris)
    a, b, c = V[tris[:, 0]], V[tris[:, 1]], V[tris[:, 2]]
    n = np.cross(b - a, c - a)
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
    light = 0.4 + 0.6 * np.abs(n[:, 0] * 0.8 + n[:, 1] * 0.45 + n[:, 2] * 0.4)
    order = np.argsort(V[tris].mean(1)[:, 0])  # far side first, the near (right) side on top
    base = np.array([236, 205, 190])
    for t in order:
        col = tuple(int(v) for v in np.clip(base * light[t], 0, 255))
        draw.polygon([tuple(uv[i]) for i in tris[t]], fill=col)
    buf = io.BytesIO()
    im.save(buf, "PNG")
    return buf.getvalue(), {"scale": s, "z_front": float(z_front), "y_top": float(y_top), "width": w, "height": h}


# --- the page ----------------------------------------------------------------------

class Editor:
    """Serves the drawing page on this machine only. Every edit is written to
    profile.json at once."""

    def __init__(self, skin=None, marks=None):
        if skin is None:
            skin, _, marks = L.build()
        self.skin, self.marks = skin, marks
        self.picture, self.frame = side_picture(skin)
        line, _ = reference_profile(skin, marks)
        self.reference = skin.V[line][:, [2, 1]].tolist()
        self._server = None
        self._lock = threading.Lock()

    def state(self, profile):
        placed = place(profile, self.skin, self.marks)
        return {"profile": profile, "frame": self.frame, "reference": self.reference,
                "vertices": [list(p) for p in placed.values()]}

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
                elif self.path == "/picture.png":
                    self._send(editor.picture, "image/png")
                elif self.path == "/profile":
                    with editor._lock:
                        self._json(editor.state(load(editor.skin, editor.marks)))
                else:
                    self._send(b"not found", "text/plain", 404)

            def do_POST(self):
                body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
                with editor._lock:
                    try:
                        if self.path == "/profile":
                            profile = json.loads(body)
                        elif self.path == "/reset":
                            profile = default_profile(editor.skin, editor.marks)
                        else:
                            return self._send(b"not found", "text/plain", 404)
                        state = editor.state(profile)  # checks it
                    except (ValueError, KeyError, TypeError, IndexError) as e:
                        return self._json({"error": str(e)}, 400)
                    PROFILE_PATH.write_text(json.dumps(profile, indent=1))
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
