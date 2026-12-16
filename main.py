"""Interactive viewer: the head rebuilt from its feature lines, next to a
reference model.

    .venv/bin/python main.py                     open the viewer
    .venv/bin/python main.py --screenshots DIR   save every view and exit
    .venv/bin/python main.py --model N           show reference model N (see models.py)

The head is the age 16 reference's mesh layout: the vertices on the feature
lines (head_lines.py) go where the lines are, and the rest are filled in
smoothly from the head sphere (head_fill.py). The centre line comes from the
drawn profile: "Draw profile" opens it in the browser, and the head follows
every edit. The other lines are still the reference's own.
"""
import argparse
import webbrowser
from pathlib import Path

import numpy as np
import polyscope as ps
import polyscope.imgui as imgui

import head_fill
import head_lines
import profile_editor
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


def vertex_normals(V, faces):
    N = np.zeros_like(V)
    for f in faces:
        for k in range(1, len(f) - 1):
            a, b, c = V[f[0]], V[f[k]], V[f[k + 1]]
            n = np.cross(b - a, c - a)
            for i in (f[0], f[k], f[k + 1]):
                N[i] += n
    return N / (np.linalg.norm(N, axis=1, keepdims=True) + 1e-12)


class Viewer:
    def __init__(self):
        self.opacity = 1.0
        self.show_lines = True
        self.show_error = False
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
        self.mesh = ps.register_surface_mesh("head", h.skin.V, h.faces)
        self.mesh.set_color(SKIN_COLOR)
        self.mesh.set_smooth_shade(True)
        self.mesh.set_edge_width(1.0)
        # Each line, with its mirror image for those found on one side.
        self.line_paths = {}
        for name, path in h.lines.items():
            self.line_paths[name] = path
            if name in head_lines.SIDES:
                self.line_paths[name + " (left)"] = h.mirror[path].tolist()
        self.drawing_stamp = None
        self.follow_drawing(force=True)
        self.model = Overlay(DEFAULT_MODEL)
        ps.set_user_callback(self.ui)
        self.look("3D")

    # --- Scene ---------------------------------------------------------------

    def follow_drawing(self, force=False):
        """Rebuild the head if the drawn profile has changed."""
        path = profile_editor.PROFILE_PATH
        stamp = path.stat().st_mtime if path.exists() else None
        if stamp == self.drawing_stamp and not force:
            return
        self.drawing_stamp = stamp
        h = self.head
        try:
            profile = profile_editor.load(h.skin, h.marks)
            targets = h.targets(profile)
        except (ValueError, KeyError) as e:
            self.status = f"drawing not used: {e}"
            return
        self.status = ""
        self.X = h.build(targets)
        self.update_shape()

    def update_shape(self):
        h, X = self.head, self.X
        self.mesh.update_vertex_positions(X)
        self.mesh.set_transparency(self.opacity)
        error = np.linalg.norm(X - h.skin.V, axis=1) * PX
        self.mesh.add_scalar_quantity("distance from the reference (px)", error, enabled=self.show_error,
                                      cmap="reds", vminmax=(0.0, FULL_ERROR))
        if not self.show_error:
            self.mesh.add_color_quantity("skin", np.tile(SKIN_COLOR, (len(X), 1)), enabled=True)
        normals = vertex_normals(X, h.faces)
        for name, path in self.line_paths.items():
            P = X[path] + normals[path] * LINE_LIFT
            colour = head_lines.COLOURS.get(name.replace(" (left)", ""), (0.2, 0.2, 0.2))
            curve = ps.register_curve_network(f"lines / {name}", P, "line")
            curve.set_color(colour)
            curve.set_radius(0.004, relative=False)
            curve.set_enabled(self.show_lines)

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
        if imgui.Button("Draw profile"):
            if self.editor is None:
                self.editor = profile_editor.Editor(self.head.skin, self.head.marks)
            webbrowser.open(self.editor.start())
        imgui.SameLine()
        imgui.Text("the centre line, in the browser")
        if self.status:
            imgui.TextColored((0.8, 0.1, 0.1, 1.0), self.status)
        self.follow_drawing()

        imgui.Separator()
        imgui.Text("Display")
        changed, self.opacity = imgui.SliderFloat("opacity", self.opacity, 0.1, 1.0)
        c1, self.show_lines = imgui.Checkbox("feature lines", self.show_lines)
        imgui.SameLine()
        c2, self.show_error = imgui.Checkbox("distance from the reference", self.show_error)
        if changed or c1 or c2:
            self.update_shape()

        self.model.ui()


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--screenshots", type=Path, metavar="DIR")
    parser.add_argument("--model", type=int, default=None, metavar="N",
                        help="show reference model N instead (1 = the first in the panel's list, 0 = none)")
    args = parser.parse_args()

    viewer = Viewer()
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
