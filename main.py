"""Interactive viewer: the head rebuilt from its feature lines, next to a
reference model.

    .venv/bin/python main.py                     open the viewer
    .venv/bin/python main.py --screenshots DIR   save every view and exit
    .venv/bin/python main.py --model N           show reference model N (see models.py)

The head is the age 16 reference's mesh layout: the vertices on the feature
lines (head_lines.py) go where the lines are, and the rest are filled in
smoothly from the head sphere (head_fill.py). The lines come from the drawing:
"Drawing" opens it in the browser, and the head follows every edit. The eyes
(eyes.py) are eyeballs fitted to the eye openings, painted with the drawn
iris, with the drawn lash lines, creases and eyebrows laid on the skin. The
neck (neck.py) is the reference's mesh, filled with the head (head_fill.py).
"Curves" shows or hides each drawn curve.
"""
import argparse
import webbrowser
from pathlib import Path

import numpy as np
import polyscope as ps
import polyscope.imgui as imgui

import drawing
import eyes
import head_fill
from models import COLORS, Overlay
from window import bring_to_front

DEFAULT_MODEL = "age 16"  # the reference model shown at the start (models.py)
VIEWS = {  # camera position, target, field of view
    "Front": ((0.0, -0.3, 6.0), (0.0, -0.3, 0.0), 17),
    "Side": ((6.0, -0.3, 0.15), (0.0, -0.3, 0.15), 17),
    "Eye front": ((0.45, -0.35, 6.0), (0.45, -0.35, 0.0), 5),
    "Eye side": ((6.0, -0.35, 0.75), (0.0, -0.35, 0.75), 5),
    "Mouth front": ((0.0, -0.95, 6.0), (0.0, -0.95, 0.0), 4),
    "Mouth side": ((6.0, -0.9, 1.0), (0.0, -0.9, 1.0), 4),
    "3D": ((2.0, 0.6, 3.9), (-1.5, -0.4, -0.8), 45),
}
# In the 3D view the reference model stands beside the head (to its right,
# screen left) and behind it; in the others it is on the head.
MODEL_OFFSET_3D = (-3.0, 0.0, -1.6)
LENGTH_SCALE = 5.0
SKIN_COLOR = COLORS["head"]  # shaded like the reference models (models.py)
PX = 76.25  # px of the reference drawing per head radius
FULL_ERROR = 6.0  # px of distance from the reference shown as full colour
LINE_LIFT = 0.004  # lines are drawn this far above the skin


vertex_normals = head_fill.vertex_normals
# Where each vertex comes from (head_fill.FilledHead.sources), as colours.
SOURCES = {
    "drawing": ("from your drawing", (0.85, 0.15, 0.15)),
    "line": ("from the reference's lines", (0.15, 0.35, 0.85)),
    "point": ("from the reference (cheek point)", (0.1, 0.65, 0.95)),
    "lid curve": ("generated: lid curves", (0.9, 0.1, 0.8)),
    "eye opening": ("generated: from the outer eye loop", (0.1, 0.75, 0.3)),
    "ear": ("the reference ear, on your ear loop and handles", (0.55, 0.35, 0.15)),
    "fill": ("generated: fill", (0.85, 0.85, 0.8)),
}


def hex_colour(h):
    h = h.lstrip("#")
    if len(h) == 3:
        h = "".join(c * 2 for c in h)
    return tuple(int(h[i:i + 2], 16) / 255 for i in (0, 2, 4))


class Viewer:
    def __init__(self):
        self.opacity = 1.0
        self.show_lines = True
        self.look_right = 0.0
        self.look_up = 0.0
        self.texture_key = None
        self.show_error = False
        self.show_source = False
        self.editor = None
        self.status = ""

        ps.set_program_name("Anime head")
        ps.set_up_dir("y_up")
        ps.set_front_dir("z_front")
        ps.set_ground_plane_mode("none")
        # Fixed extents, so the zoom does not change while the mesh does.
        ps.set_automatically_compute_scene_extents(False)
        ps.set_length_scale(LENGTH_SCALE)
        ps.set_bounding_box((-2, -2.5, -2), (2, 1.5, 2))
        ps.init()

        self.head = head_fill.FilledHead()
        h = self.head
        # The head and the neck (neck.py) as one mesh, so the shading runs on across the seam:
        # the neck's vertices below its top ring follow the head's; its top ring is the head's edge.
        self.neck, below = h.neck, h.neck_below
        self.neck_below = below
        self.all_faces = h.faces + [h.neck_number[f].tolist() for f in self.neck.faces]  # head and neck
        self.mesh = ps.register_surface_mesh("head", np.vstack([h.skin.V, self.neck.rest[below]]), self.all_faces)
        self.mesh.set_color(SKIN_COLOR)
        self.mesh.set_smooth_shade(True)
        self.mesh.set_edge_width(1.0)
        # Each drawn curve's vertices (right side; the left is the mirror image).
        self.curve_paths = {}
        for shape, kind in drawing.SHAPES.items():
            if kind.get("free"):
                continue
            line, _ = drawing.reference_line(h.skin, h.lines, h.marks, shape)
            self.curve_paths[shape] = list(line) + ([line[0]] if kind["closed"] else [])
        ring = list(dict.fromkeys(h.lines["eye"]))
        self.eye_rim = ring
        self.curve_paths["eye opening"] = ring + ring[:1]
        self.curve_colours = {name: hex_colour(c) for name, c in drawing.COLOURS.items()}
        self.curve_colours["eye opening"] = (0.1, 0.75, 0.3)
        # Toggled in the Curves panel: the curves, the eye strokes and the eyeballs.
        self.visible = {name: True for name in list(self.curve_paths) + list(eyes.STROKES) + ["eyeballs"]}
        self.head_triangles = np.array([(f[0], f[k], f[k + 1]) for f in h.faces for k in range(1, len(f) - 1)])
        one = eyes.eyeball_faces()
        self.ball_size = len(eyes.eyeball_uv())
        self.eyeballs = ps.register_surface_mesh(
            "eyeballs", np.zeros((2 * self.ball_size, 3)), one + [[i + self.ball_size for i in f] for f in one])
        self.eyeballs.set_material("flat")
        uv = eyes.eyeball_uv()
        self.eyeballs.add_parameterization_quantity("uv", np.vstack([uv, uv]), defined_on="vertices")
        n = len(ring)
        lid = eyes.lid_faces(n)
        self.lids = ps.register_surface_mesh("eyelids", np.zeros((6 * n, 3)), lid + [[i + 3 * n for i in f] for f in lid])
        self.lids.set_color(SKIN_COLOR)
        self.lids.set_smooth_shade(True)
        self.drawing_stamp = None
        self.follow_drawing(force=True)
        self.model = Overlay(DEFAULT_MODEL)
        ps.set_user_callback(self.ui)
        self.look("3D")

    # --- Scene ---------------------------------------------------------------

    def follow_drawing(self, force=False):
        """Rebuild the head if the drawing has changed."""
        path = drawing.DRAWING_PATH
        stamp = path.stat().st_mtime if path.exists() else None
        if stamp == self.drawing_stamp and not force:
            return
        self.drawing_stamp = stamp
        h = self.head
        try:
            self.drawing = drawing.load(h.skin, h.lines, h.marks)
            targets = h.targets(self.drawing)
        except (ValueError, KeyError) as e:
            self.status = f"drawing not used: {e}"
            return
        self.status = ""
        self.targets = targets
        self.X = h.build(targets)
        self.source = h.sources(self.drawing)
        self.update_shape()

    def outline(self, shape):
        A = self.drawing[shape]["anchors"]
        return drawing.sample(A, 0, len(A), per=24)

    def update_eyes(self):
        """The eyeballs and lids from the eye openings, and the strokes laid on the skin."""
        X = self.X
        normals = vertex_normals(X, self.head.faces)
        rim = X[self.eye_rim]
        centre, iris_x, iris_y = eyes.iris_size(self.outline("iris"))
        balls = eyes.eyeballs(rim, centre, self.look_right, self.look_up)
        self.eyeballs.update_vertex_positions(np.vstack([eyes.eyeball_vertices(e, max(iris_x, iris_y)) for e in balls]))
        key = (round(balls[0].radius, 3), round(iris_x, 3), round(iris_y, 3))
        if key != self.texture_key:
            self.texture_key = key
            self.eyeballs.add_color_quantity("paint", eyes.eyeball_texture(balls[0].radius, iris_x, iris_y),
                                             defined_on="texture", param_name="uv", enabled=True)
        self.eyeballs.set_enabled(self.visible["eyeballs"])
        left_rim = rim * (-1, 1, 1)
        self.lids.update_vertex_positions(np.vstack([eyes.lid_vertices(rim, balls[0]),
                                                     eyes.lid_vertices(left_rim, balls[1])]))
        self.lids.set_transparency(self.opacity)
        for name in eyes.STROKES:
            if name == "lash":
                base, top = drawing.lash_outline(self.drawing)
                P, tris = eyes.lash_strip(base, top, X, self.head_triangles, balls, normals)
            else:
                pts, tris = eyes.fill_outline(self.outline(name), hole=rim)
                P = eyes.onto_front(pts, X, self.head_triangles, balls, normals)
            n = len(P)
            mesh = ps.register_surface_mesh(f"eye lines / {name}", np.vstack([P, P * (-1, 1, 1)]),
                                            np.vstack([tris, tris[:, ::-1] + n]))
            mesh.set_color(eyes.STROKE_COLORS[name])
            mesh.set_material("flat")
            mesh.set_enabled(self.visible[name])

    def update_shape(self):
        h, X = self.head, self.X
        neck_at = h.neck_positions[self.neck_below]
        self.mesh.update_vertex_positions(np.vstack([X, neck_at]))
        self.mesh.set_transparency(self.opacity)
        error = np.r_[np.linalg.norm(X - h.skin.V, axis=1),
                      np.linalg.norm(neck_at - self.neck.rest[self.neck_below], axis=1)] * PX
        self.mesh.add_scalar_quantity("distance from the reference (px)", error, enabled=self.show_error,
                                      cmap="reds", vminmax=(0.0, FULL_ERROR))
        normals = vertex_normals(X, h.faces)
        shown = np.flatnonzero(h.shown)
        dots = ps.register_point_cloud("where vertices come from", X[shown] + normals[shown] * LINE_LIFT)
        dots.add_color_quantity("source", np.array([SOURCES[k][1] for k in self.source[shown]]), enabled=True)
        dots.set_radius(0.007, relative=False)
        dots.set_enabled(self.show_source)
        if not self.show_error:
            self.mesh.add_color_quantity("skin", np.tile(SKIN_COLOR, (len(error), 1)), enabled=True)
        Xall = np.vstack([X, neck_at])  # the head, then the neck below the seam
        normals = vertex_normals(Xall, self.all_faces)
        for name, path in self.curve_paths.items():
            on = self.show_lines and self.visible[name]
            for side, ids in (("", path), (" (left)", h.mirror_all[path].tolist())):
                if side and all(abs(v) < 1e-6 for v in h.neck.points(path, h.skin)[:, 0]):
                    continue  # on the centre line: its own mirror image
                P = Xall[ids] + normals[ids] * LINE_LIFT
                if len(ids) == 1:
                    curve = ps.register_point_cloud(f"curves / {name}{side}", P)
                    curve.set_radius(0.01, relative=False)
                else:
                    curve = ps.register_curve_network(f"curves / {name}{side}", P, "line")
                    curve.set_radius(0.004, relative=False)
                curve.set_color(self.curve_colours.get(name, (0.2, 0.2, 0.2)))
                curve.set_enabled(on)
        self.update_eyes()

    def look(self, view):
        camera, target, fov = VIEWS[view]
        ps.set_view_projection_mode("perspective" if view == "3D" else "orthographic")
        ps.set_vertical_fov_degrees(fov)  # also sets the ortho zoom
        ps.look_at(camera, target)
        if hasattr(self, "model"):
            self.model.place(MODEL_OFFSET_3D if view == "3D" else (0, 0, 0))

    # --- Panel ---------------------------------------------------------------

    def ui(self):
        for view in VIEWS:
            if imgui.Button(view):
                self.look(view)
            if view not in ("Side", "Eye side", "Mouth side"):  # three rows of buttons
                imgui.SameLine()
        imgui.NewLine()

        imgui.Separator()
        if imgui.Button("Drawing"):
            if self.editor is None:
                self.editor = drawing.Editor(self.head.skin, self.head.lines, self.head.marks)
            webbrowser.open(self.editor.start())
        imgui.SameLine()
        imgui.Text("every curve, in the browser")
        if self.status:
            imgui.TextColored((0.8, 0.1, 0.1, 1.0), self.status)
        self.follow_drawing()

        imgui.Separator()
        imgui.Text("Display")
        changed, self.opacity = imgui.SliderFloat("opacity", self.opacity, 0.1, 1.0)
        c1, self.show_lines = imgui.Checkbox("feature lines", self.show_lines)
        imgui.SameLine()
        c2, self.show_error = imgui.Checkbox("distance from the reference", self.show_error)
        c3, self.show_source = imgui.Checkbox("where vertices come from", self.show_source)
        if self.show_source:
            for label, colour in SOURCES.values():
                imgui.TextColored((*colour, 1.0), "  \u25a0 " + label)
        if changed or c1 or c2 or c3:
            self.update_shape()

        imgui.Separator()
        imgui.Text("Eyes")
        c1, self.look_right = imgui.SliderFloat("look right", self.look_right, -30.0, 30.0)
        c2, self.look_up = imgui.SliderFloat("look up", self.look_up, -25.0, 25.0)
        if c1 or c2:
            self.update_eyes()

        imgui.Separator()
        if imgui.TreeNode("Curves"):
            changed = False
            if imgui.Button("all"):
                self.visible = {k: True for k in self.visible}; changed = True
            imgui.SameLine()
            if imgui.Button("none"):
                self.visible = {k: False for k in self.visible}; changed = True
            imgui.SameLine()
            imgui.Text("(\"only\": show just that one)")
            for name in self.visible:
                c, self.visible[name] = imgui.Checkbox(f"{name}##curve", self.visible[name])
                imgui.SameLine()
                if imgui.SmallButton(f"only##{name}"):
                    self.visible = {k: k == name for k in self.visible}; c = True
                changed |= c
            if changed:
                self.show_lines = True
                self.update_shape()
            imgui.TreePop()

        self.model.ui()


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--screenshots", type=Path, metavar="DIR")
    parser.add_argument("--sources", action="store_true",
                        help="start with the head coloured by where its vertices come from")
    parser.add_argument("--model", type=int, default=None, metavar="N",
                        help="show reference model N instead (1 = the first in the panel's list, 0 = none)")
    args = parser.parse_args()

    viewer = Viewer()
    if args.sources:
        viewer.show_source = True
        viewer.update_shape()
    if args.model is not None:
        viewer.model.choice = args.model
        viewer.model.load()
    if args.screenshots is None:
        bring_to_front()
        ps.show()
        return
    args.screenshots.mkdir(parents=True, exist_ok=True)
    for view in VIEWS:
        viewer.look(view)
        ps.screenshot(str(args.screenshots / f"{view.lower().replace(' ', '-')}.png"),
                      transparent_bg=False)


if __name__ == "__main__":
    main()
