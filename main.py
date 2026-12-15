"""Interactive viewer: shape the head with control points over the drawings.

    .venv/bin/python main.py                     open the viewer
    .venv/bin/python main.py --screenshots DIR   save every view and exit

Drag a control point with the left mouse button. In every view but 3D it
moves in the plane of the drawing. The mesh lines even themselves out when you
let go. Edits are kept only when you press Save.
"""
import argparse
import webbrowser
from pathlib import Path

import numpy as np
import polyscope as ps
import polyscope.imgui as imgui
from scipy.spatial import cKDTree

from controls import load_character, save_character
from curve_editor import CurveEditor
import eyes
import features
import strokes
from fairing import HeadLayout
from reference import FRONT_CROP, SIDE_CROP, front_plane, load_crop, load_lines, side_plane
from window import bring_to_front

CHARACTER_PATH = Path(__file__).parent / "character.json"
VIEWS = {  # camera position, target, field of view, drawings shown
    "Front": ((0.0, -0.3, 6.0), (0.0, -0.3, 0.0), 17, ["Front"]),
    "Side": ((6.0, -0.3, 0.15), (0.0, -0.3, 0.15), 17, ["Side"]),
    "Eye front": ((0.45, -0.35, 6.0), (0.45, -0.35, 0.0), 5, ["Front"]),
    "Eye side": ((6.0, -0.35, 0.75), (0.0, -0.35, 0.75), 5, ["Side"]),
    "Mouth front": ((0.0, -0.95, 6.0), (0.0, -0.95, 0.0), 4, ["Front"]),
    "Mouth side": ((6.0, -0.9, 1.0), (0.0, -0.9, 1.0), 4, ["Side"]),
    "3D": ((4.0, 0.8, 4.5), (0.0, -0.4, 0.0), 45, ["Front", "Side"]),
}
LENGTH_SCALE = 5.0
GRAB_PIXELS = 12
HANDLE_RADIUS = 0.022  # in the Front and Side views
HANDLE_COLOR = (0.1, 0.45, 0.9)
SELECTED_COLOR = (1.0, 0.8, 0.0)
SKIN_COLOR = (0.95, 0.72, 0.6)


class Viewer:
    def __init__(self, path, density):
        self.path = path
        self.density = density
        self.selected = ("nose tip", 1)
        self.dragging = False
        self.opacity = 0.6
        self.handle_radius = HANDLE_RADIUS
        self.show_weights = False
        self.unsaved = False
        self.lines = load_lines()
        self.editor = CurveEditor()

        ps.set_program_name("Anime head")
        ps.set_up_dir("y_up")
        ps.set_front_dir("z_front")
        ps.set_ground_plane_mode("none")
        # Fixed extents, so the zoom does not change while the mesh does.
        ps.set_automatically_compute_scene_extents(False)
        ps.set_length_scale(LENGTH_SCALE)
        ps.set_bounding_box((-2, -2.5, -2), (2, 1.5, 2))
        ps.init()

        self.head, self.rig = load_character(path)
        self.follow_drawing()
        self.planes = {
            "Front": self.add_plane("front reference", front_plane, FRONT_CROP),
            "Side": self.add_plane("side reference", side_plane, SIDE_CROP),
        }
        self.rebuild_mesh()
        ps.set_user_callback(self.ui)
        self.look("3D")

    # --- Scene ---------------------------------------------------------------

    def add_plane(self, name, corners, crop):
        plane = ps.register_surface_mesh(name, corners(self.head), np.array([[0, 1, 2, 3]]))
        plane.set_material("flat")
        uv = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], float)
        plane.add_parameterization_quantity("uv", uv, defined_on="vertices")
        plane.add_color_quantity("drawing", load_crop(crop), defined_on="texture",
                                 param_name="uv", enabled=True)
        return plane

    def update_planes(self):
        self.planes["Front"].update_vertex_positions(front_plane(self.head))
        self.planes["Side"].update_vertex_positions(side_plane(self.head))

    def rebuild_mesh(self):
        """Needed when the mesh density changes."""
        self.layout = HeadLayout(self.density)
        sphere = self.layout.levels[-1][0]
        right = next(r for r in self.layout.lines.rims if (sphere[r, 0] > 0).all())
        left = next(r for r in self.layout.lines.rims if (sphere[r, 0] < 0).all())
        self.eye_rims = (right, left)
        self.mouth_rim = next(r for r in self.layout.lines.rims
                              if (sphere[r, 0] > 0).any() and (sphere[r, 0] < 0).any())
        faces = list(self.layout.faces)
        first = len(sphere)
        self.lid_edges = []
        self.lid_faces = []  # index of each eye's first lid face
        for rim in self.eye_rims:
            self.lid_faces.append(len(faces))
            faces += eyes.lid_faces(self.layout.faces, rim, first)
            self.lid_edges.append(first + np.arange(len(rim)))
            first += 2 * len(rim)
        self.lid_count = first - len(sphere)
        self.face_groups = strokes.face_groups(faces)
        self.skin_groups = strokes.face_groups(self.layout.faces)
        self.mirror = self.mirror_ids(sphere)
        self.mesh = ps.register_surface_mesh("head", np.vstack([sphere, np.zeros((self.lid_count, 3))]),
                                             faces)
        self.mesh.set_color(SKIN_COLOR)
        self.mesh.set_edge_color((0.1, 0.2, 0.6))
        self.mesh.set_edge_width(1.0)
        self.mesh.set_transparency(self.opacity)

        one = eyes.eyeball_faces()
        size = max(max(f) for f in one) + 1
        uv = eyes.eyeball_uv()
        self.eyeballs = ps.register_surface_mesh(
            "eyeballs", np.zeros((2 * size, 3)), one + [[i + size for i in f] for f in one])
        self.eyeballs.set_material("flat")
        self.eyeballs.set_transparency(self.opacity)
        self.eyeballs.add_parameterization_quantity("uv", np.vstack([uv, uv]), defined_on="vertices")
        self.texture_key = None
        self.settle()

    def mirror_ids(self, sphere):
        """The id of each vertex's mirror image, eyelid rows included."""
        tree = cKDTree(sphere)
        _, mirror = tree.query(sphere * (-1, 1, 1))
        mirror = np.r_[mirror, np.zeros(self.lid_count, int)]
        right, left = self.eye_rims
        place = {v: i for i, v in enumerate(left.tolist())}
        for row in range(2):
            for k, v in enumerate(right.tolist()):
                a = self.lid_edges[0][0] + row * len(right) + k
                b = self.lid_edges[1][0] + row * len(left) + place[mirror[v]]
                mirror[a], mirror[b] = b, a
        return mirror

    def nose_row(self):
        """The nose tip's row in the front drawing."""
        return float(strokes.to_pixels(self.rig.controls["nose tip"].position[None, :2], self.head)[0, 1])

    def follow_drawing(self):
        """Puts the controls under the drawn shapes. Whether
        anything moved."""
        moved = features.follow_drawing(self.rig, self.lines, self.head)
        self.unsaved |= moved
        return moved

    def settle(self):
        """Even out the mesh lines, with the eye and mouth openings on their
        drawn outlines. Too slow to do while a control is moving."""
        self.unsettled = False
        self.follow_drawing()  # in case a control under the drawing was moved here
        jaw, profile = features.mesh_outlines(self.rig, self.head)
        self.editor.mesh = {**self.editor.mesh, "jaw": jaw, "profile": profile}
        surface = self.rig.surface()
        self.rest = self.layout.even(surface,
                                     eye=strokes.opening_outline(self.lines["eye"], surface, self.head),
                                     mouth=strokes.opening_outline(self.lines["mouth"], surface, self.head))
        self.weights = self.rig.weights(self.rest)
        self.smooth = self.layout.smoother(self.rig.deform(self.rest, self.weights), self.rig.smoothing)
        self.build_strokes()
        self.update_shape()

    def build_strokes(self):
        """The lines around the eyes, for the current layout, smoothing and
        curves: placed on the face as it is shown."""
        self.lines_stale = False
        face = self.smooth(self.rig.deform(self.rest, self.weights))
        self.strokes = strokes.build(self.layout.faces, face, self.head, self.eye_rims, self.mirror,
                                     self.lines)
        self.stroke_mesh = ps.register_surface_mesh(
            "lines", np.zeros((self.strokes.mix.shape[0], 3)), self.strokes.faces)
        self.stroke_mesh.set_material("flat")
        self.stroke_mesh.set_transparency(self.opacity)
        self.stroke_mesh.add_color_quantity("color", self.strokes.colors, defined_on="faces",
                                            enabled=True)
        self.skin_colors = self.colors_with_lids(self.strokes.lid)

    def colors_with_lids(self, covered):
        """Skin colour for every face of the head mesh, but the eyelid faces
        under the lash line (covered: segments of the right eye's rim) are
        coloured like it, on both eyes."""
        right, left = self.eye_rims
        colors = np.tile(SKIN_COLOR, (self.mesh.n_faces(), 1))
        segment = {frozenset((right[i], right[(i + 1) % len(right)])): i for i in range(len(right))}
        for rim, first, is_right in ((right, self.lid_faces[0], True), (left, self.lid_faces[1], False)):
            n = len(rim)
            for i in range(n):
                ends = (rim[i], rim[(i + 1) % n])
                k = i if is_right else segment[frozenset(self.mirror[list(ends)].tolist())]
                if covered[k]:
                    colors[[first + i, first + n + i]] = strokes.LASH_COLOR
        return colors

    def update_smoothing(self):
        """Follow the smoothing at once; the lines are placed anew when it is
        let go (`lines_stale`)."""
        surface = self.rig.deform(self.rest, self.weights)
        self.smooth = self.layout.smoother(surface, self.rig.smoothing)
        self.lines_stale = True
        self.update_shape()

    def shape_changed(self):
        """Follow an edit at once, and settle when it is finished."""
        self.unsaved = self.unsettled = True
        self.update_shape()

    def set_opacity(self):
        """Everything on the head, so the drawing and the handles show through."""
        for part in (self.mesh, self.eyeballs, self.stroke_mesh):
            part.set_transparency(self.opacity)

    def update_shape(self):
        """Needed when a control or the selection moves."""
        face = self.smooth(self.rig.deform(self.rest, self.weights))
        target, iris_radius = self.head.iris()
        iris_radius *= self.rig.eyes.iris_size
        right, left = eyes.eyeballs(face[self.eye_rims[0]], target, self.rig.eyes)
        balls, lids = [], []
        for rim, eye in zip(self.eye_rims, (right, left)):
            lids.append(eyes.lid_vertices(face[rim], eye))
            balls.append(eyes.eyeball_vertices(eye, iris_radius))
        head = np.vstack([face] + lids)
        self.mesh.update_vertex_positions(head)
        # Lines lie on the skin: at the rim, the skin's normal, not bent by the lid.
        normals = strokes.vertex_normals(head, self.face_groups)
        normals[:len(face)] = strokes.vertex_normals(face, self.skin_groups)
        self.stroke_mesh.update_vertex_positions(self.strokes.positions(head, normals))
        self.eyeballs.update_vertex_positions(np.vstack(balls))
        self.editor.mesh = {
            **self.editor.mesh,
            "eye": strokes.to_pixels(face[self.eye_rims[0], :2], self.head).tolist(),
            "mouth": strokes.to_pixels(face[self.mouth_rim, :2], self.head).tolist(),
            "nose": [0.0, self.nose_row()],
        }
        key = (round(right.radius, 3), round(iris_radius, 4))
        if key != self.texture_key:  # painting takes a moment, so only on change
            self.texture_key = key
            self.eyeballs.add_color_quantity(
                "paint", eyes.eyeball_texture(right.radius, iris_radius), defined_on="texture",
                param_name="uv", enabled=True)
        handles = self.rig.handles()
        colors = np.array([SELECTED_COLOR if h[0] == self.selected[0] else HANDLE_COLOR
                           for h in handles])
        points = ps.register_point_cloud("controls", self.rig.handle_positions())
        points.set_radius(self.handle_radius, relative=False)
        points.add_color_quantity("selection", colors, enabled=True)
        weight = np.r_[self.weights[:, handles.index(self.selected)], np.zeros(self.lid_count)]
        self.mesh.add_scalar_quantity("influence", weight, enabled=self.show_weights,
                                      cmap="coolwarm", vminmax=(-1, 1))
        if not self.show_weights:
            self.mesh.add_color_quantity("skin", self.skin_colors, defined_on="faces", enabled=True)

    def look(self, view):
        camera, target, fov, drawings = VIEWS[view]
        self.orthographic = view != "3D"
        ps.set_view_projection_mode("orthographic" if self.orthographic else "perspective")
        ps.set_vertical_fov_degrees(fov)  # also sets the ortho zoom
        ps.look_at(camera, target)
        for name, plane in self.planes.items():
            plane.set_enabled(name in drawings)
        # Keep the handles the same size on screen in the close-ups.
        self.handle_radius = HANDLE_RADIUS * min(fov / VIEWS["Front"][2], 1)
        ps.get_point_cloud("controls").set_radius(self.handle_radius, relative=False)

    # --- Dragging ------------------------------------------------------------

    def project(self, points):
        """World points -> (window pixels, world units per pixel at each point)."""
        width, height = ps.get_window_size()
        view = ps.get_camera_view_matrix()
        camera = points @ view[:3, :3].T + view[:3, 3]
        half_height = np.tan(np.radians(ps.get_vertical_fov_degrees()) / 2)
        if self.orthographic:
            half_height = np.full(len(points), half_height * LENGTH_SCALE * 2)
        else:
            half_height = half_height * -camera[:, 2]
        scale = 2 * half_height / height
        pixels = np.stack([width / 2 + camera[:, 0] / scale,
                           height / 2 - camera[:, 1] / scale], axis=1)
        return pixels, scale

    def handle_at(self, mouse):
        """The handle under the mouse, or None. Ties go to the one in front."""
        positions = self.rig.handle_positions()
        pixels, _ = self.project(positions)
        distance = np.linalg.norm(pixels - mouse, axis=1)
        depth = positions @ ps.get_camera_view_matrix()[2, :3]
        near = np.flatnonzero(distance < min(GRAB_PIXELS, distance.min() + 2))
        return self.rig.handles()[near[np.argmax(depth[near])]] if len(near) else None

    def move_control(self, name, position, side=1):
        """Controls only move along what the drawings in the curve editor do
        not set."""
        position = np.array(position, float)
        current = self.rig.controls[name].position * (side, 1, 1)
        for axis in features.locked_axes().get(name, ()):
            position[axis] = current[axis]
        self.rig.move(name, position, side)

    def drag_selected(self, dx, dy):
        """Move the selected control by window pixels, parallel to the screen."""
        name, side = self.selected
        position = self.rig.controls[name].position * (side, 1, 1)
        _, scale = self.project(position[None])
        right, up = ps.get_camera_view_matrix()[:2, :3]
        self.move_control(name, position + scale[0] * (dx * right - dy * up), side)
        self.shape_changed()

    def handle_mouse(self):
        io = imgui.GetIO()
        if not io.WantCaptureMouse and imgui.IsMouseClicked(0):
            hit = self.handle_at(np.array([io.MousePos[0], io.MousePos[1]]))
            if hit:
                self.selected = hit
                self.dragging = True
                self.update_shape()
        if not imgui.IsMouseDown(0):
            self.dragging = False
        ps.set_do_default_mouse_interaction(not self.dragging)
        if self.dragging and (io.MouseDelta[0] or io.MouseDelta[1]):
            self.drag_selected(io.MouseDelta[0], io.MouseDelta[1])

    # --- Panel ---------------------------------------------------------------

    def ui(self):
        self.handle_mouse()

        for view in VIEWS:
            if imgui.Button(view):
                self.look(view)
            if view not in ("Side", "Eye side", "Mouth side"):  # three rows of buttons
                imgui.SameLine()
        imgui.NewLine()

        imgui.Separator()
        imgui.Text("Control point")
        self.control_ui()
        changed, smoothing = imgui.SliderFloat("smoothing", self.rig.smoothing, 0.0, 1.0)
        if changed:
            self.rig.smoothing = min(max(smoothing, 0.0), 1.0)
            self.unsaved = True
            self.update_smoothing()

        imgui.Separator()
        imgui.Text("Display")
        changed, self.opacity = imgui.SliderFloat("opacity", self.opacity, 0.1, 1.0)
        if changed:
            self.set_opacity()
        changed, self.show_weights = imgui.Checkbox("show influence", self.show_weights)
        if changed:
            self.update_shape()
        changed, density = imgui.SliderInt("mesh density", self.density, 1, 2)
        if changed:
            self.density = density
            self.rebuild_mesh()

        if imgui.TreeNode("Eyes"):
            e = self.rig.eyes
            c1, e.look_right = imgui.SliderFloat("look right (screen)", e.look_right, -30, 30)
            c2, e.look_up = imgui.SliderFloat("look up", e.look_up, -20, 20)
            c3, e.iris_size = imgui.SliderFloat("iris size", e.iris_size, 0.6, 1.4)
            if c1 or c2 or c3:
                self.unsaved = True
                self.update_shape()
            imgui.TreePop()

        if imgui.TreeNode("Head sphere (side-view pixels)"):
            h = self.head
            cx, h.x = imgui.SliderFloat("center x", h.x, 440, 520)
            cy, h.row = imgui.SliderFloat("center row", h.row, 70, 140)
            cr, h.radius = imgui.SliderFloat("head radius", h.radius, 50, 110)
            if cx or cy or cr:
                self.unsaved = True
                self.update_planes()
                self.update_shape()  # the iris is placed from the drawing
                self.unsettled = True  # and so are the crease and eyebrow
            imgui.TreePop()

        if imgui.Button("Edit curves"):
            webbrowser.open(self.editor.url)
        imgui.SameLine()
        imgui.Text("eyes, mouth, jaw and profile, in the browser")
        if self.editor.take_change():
            old = self.lines
            self.lines = load_lines()
            if self.follow_drawing() or any(self.lines[n] != old[n] for n in ("eye", "mouth", "jaw", "profile")):
                self.settle()  # the openings and the controls under them move the mesh lines
            else:
                self.build_strokes()
                self.update_shape()

        imgui.Separator()
        if imgui.Button("Save"):
            save_character(self.path, self.head, self.rig)
            self.unsaved = False
        imgui.SameLine()
        if imgui.Button("Reload"):
            self.head, self.rig = load_character(self.path)
            self.lines = load_lines()
            self.unsaved = False
            self.follow_drawing()
            self.update_planes()
            self.settle()
        imgui.SameLine()
        imgui.Text("unsaved changes" if self.unsaved else "saved")

        if self.unsettled and not imgui.IsMouseDown(0) and not imgui.IsAnyItemActive():
            self.settle()
        elif self.lines_stale and not imgui.IsMouseDown(0) and not imgui.IsAnyItemActive():
            self.build_strokes()
            self.update_shape()

    def control_ui(self):
        name, side = self.selected
        names = list(self.rig.controls)
        changed, index = imgui.Combo("name", names.index(name), names)
        if changed:
            self.selected = (names[index], 1)
            self.update_shape()
            return

        control = self.rig.controls[name]
        changed, position = imgui.DragFloat3("position", control.position.tolist(), 0.002, -3, 3)
        if changed:
            self.move_control(name, position)
            self.shape_changed()
        if imgui.Button("Reset to sphere"):
            self.move_control(name, control.rest)
            self.shape_changed()
        locked = features.locked_axes().get(name)
        if locked:
            which = ", ".join("xyz"[a] for a in sorted(locked))
            imgui.Text(f"{which} follow the drawings (Edit curves)")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--character", type=Path, default=CHARACTER_PATH)
    parser.add_argument("--density", type=int, default=1, choices=(1, 2),
                        help="mesh density; 2 splits every quad in four")
    parser.add_argument("--screenshots", type=Path, metavar="DIR")
    args = parser.parse_args()

    viewer = Viewer(args.character, args.density)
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
