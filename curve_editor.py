"""A page in the browser for drawing over the front drawing what the face is
made from: the outlines of the eye and the mouth and the lines around the eye,
as closed loops of cubic Bezier curves, the place of the nose, and the
outlines of the lower face from the front and of the profile from the side.

The viewer starts it (the "Edit curves" button). It serves only this machine.
Every edit is written to curves.json at once, and the viewer redraws the lines.
"""
import io
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from PIL import Image

import reference

PAGE_PATH = Path(__file__).parent / "curve_editor.html"


class CurveEditor:
    def __init__(self):
        # The mesh as it is, in drawing pixels: the outlines of the eye and
        # mouth openings, the nose tip, the outline of the lower face (front)
        # and the profile (side). Set by the viewer.
        self.mesh = {}
        self._changed = False
        self._lock = threading.Lock()
        self._drawings = {}
        for view, box in (("front", reference.FRONT_CROP), ("side", reference.SIDE_CROP)):
            buffer = io.BytesIO()
            Image.open(reference.IMAGE_PATH).convert("RGB").crop(box).save(buffer, "PNG")
            self._drawings[view] = buffer.getvalue()
        self._shown = dict(self._drawings)  # what the page shows: the drawings or the model
        self._picture_scale = 1  # picture pixels per drawing pixel
        self._picture_version = 0
        self._server = None

    def show_pictures(self, pictures, scale):
        """Show these PNG pictures ({view: bytes}, `scale` pixels per drawing
        pixel) under the curves instead of the drawings; None: the drawings."""
        with self._lock:
            self._shown = pictures or dict(self._drawings)
            self._picture_scale = scale if pictures else 1
            self._picture_version += 1

    @property
    def url(self):
        self.start()
        return f"http://127.0.0.1:{self._server.server_address[1]}/"

    def start(self):
        if self._server is None:
            self._server = ThreadingHTTPServer(("127.0.0.1", 0), self._handler())
            threading.Thread(target=self._server.serve_forever, daemon=True).start()

    def take_change(self):
        """Whether curves.json has changed since the last call."""
        with self._lock:
            changed, self._changed = self._changed, False
        return changed

    def _handler(self):
        editor = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def send(self, body, kind, status=200):
                self.send_response(status)
                self.send_header("Content-Type", kind)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)

            def send_json(self, value, status=200):
                self.send(json.dumps(value).encode(), "application/json", status)

            def do_GET(self):
                if self.path == "/":
                    self.send(PAGE_PATH.read_bytes(), "text/html; charset=utf-8")
                elif self.path.startswith("/drawing.png?"):
                    view = parse_qs(urlparse(self.path).query).get("view", [""])[0]
                    if view not in editor._shown:
                        self.send(b"not found", "text/plain", 404)
                        return
                    self.send(editor._shown[view], "image/png")
                elif self.path == "/curves":
                    self.send_json({"axis": reference.FRONT_AXIS, "names": reference.SHAPE_NAMES + reference.SIDE_LOOPS,
                                    "points": reference.POINT_NAMES, "open": reference.OPEN_NAMES,
                                    "side_origin": reference.SIDE_CROP[:2], "side": reference.SIDE_NAMES,
                                    "lines": reference.load_lines()})
                elif self.path == "/mesh":
                    self.send_json({**editor.mesh, "picture": {"version": editor._picture_version,
                                                               "scale": editor._picture_scale}})
                else:
                    self.send(b"not found", "text/plain", 404)

            def do_POST(self):
                if self.path != "/curves":
                    self.send(b"not found", "text/plain", 404)
                    return
                # Only this page may write, not some other site open in the browser.
                origin = self.headers.get("Origin")
                if origin is not None and origin != editor.url.rstrip("/"):
                    self.send_json({"error": "refused: another site"}, 403)
                    return
                try:
                    length = int(self.headers.get("Content-Length", 0))
                    reference.save_lines(json.loads(self.rfile.read(length)))
                except (ValueError, KeyError, TypeError) as error:
                    self.send_json({"error": str(error)}, 400)
                    return
                with editor._lock:
                    editor._changed = True
                self.send_json({"ok": True})

        return Handler
