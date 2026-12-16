"""Shows the reference models (the .obj files in references/) in Polyscope.

    .venv/bin/python models.py                   open the viewer
    .venv/bin/python models.py --screenshot DIR  save a picture of each layout and exit

Each model is split into its parts (one per object and material, e.g. the head,
the eyes, the hair), so parts can be hidden. In the panel: which models are
shown, side by side or on top of each other, the head only, and the mesh edges.

`Overlay` shows one of them in the face viewer (main.py, "Reference model"),
scaled and moved so that the top of its skull lies on our head sphere.
"""
import argparse
import re
from pathlib import Path

import numpy as np
import polyscope as ps
import polyscope.imgui as psim

from window import bring_to_front

REFERENCES = Path(__file__).parent / "references"
GAP = 0.25  # between models side by side, per model width
HEAD_PARTS = ("head", "eye", "hair")  # a part is in the head if its material name has one of these
COLORS = {  # by a word in the material name; the first match wins
    "eye": (0.15, 0.15, 0.2), "hair": (0.3, 0.22, 0.18), "cloth": (0.55, 0.65, 0.8),
    "head": (0.95, 0.8, 0.72), "body": (0.92, 0.77, 0.68), "arm": (0.9, 0.75, 0.66), "leg": (0.9, 0.75, 0.66),
}


def read_obj(path):
    """The parts of an .obj file, as {(object, material): (vertices, faces)},
    each part with its own vertices; faces are lists (triangles and quads)."""
    vertices, parts = [], {}
    obj, material = path.stem, "none"
    with open(path) as f:
        for line in f:
            if line.startswith("v "):
                vertices.append([float(v) for v in line.split()[1:4]])
            elif line.startswith("f "):
                face = []
                for corner in line.split()[1:]:
                    i = int(corner.split("/")[0])
                    face.append(i - 1 if i > 0 else len(vertices) + i)
                parts.setdefault((obj, material), []).append(face)
            elif line.startswith("o "):
                obj = line[2:].strip()
            elif line.startswith("usemtl "):
                material = line[7:].strip()
    vertices = np.array(vertices, float)
    out = {}
    for key, faces in parts.items():
        used = np.unique(np.concatenate([np.array(f) for f in faces]))
        index = np.full(len(vertices), -1)
        index[used] = np.arange(len(used))
        out[key] = (vertices[used], [index[f].tolist() for f in faces])
    return out


def color_of(material):
    for word, color in COLORS.items():
        if word in material.lower():
            return color
    return (0.7, 0.7, 0.7)


def label(path):
    """A short name: "age 16" or "age 16 base mesh"."""
    name = path.stem
    age = re.search(r"Age_(\d+)", name)
    text = f"age {age.group(1)}" if age else name
    return text + (" base mesh" if name.endswith("_basemesh") else "")


def sort_key(path):
    age = re.search(r"Age_(\d+)", path.stem)
    return (path.stem.endswith("_basemesh"), int(age.group(1)) if age else 0, path.stem)


class Models:
    def __init__(self):
        self.paths = sorted(REFERENCES.rglob("*.obj"), key=sort_key)
        if not self.paths:
            raise SystemExit(f"No .obj files in {REFERENCES}")
        self.models = []  # [{"name", "parts": {key: mesh}, "points": {key: vertices}}]
        for path in self.paths:
            name = label(path)
            parts = read_obj(path)
            meshes = {}
            for (obj, material), (vertices, faces) in parts.items():
                mesh = ps.register_surface_mesh(f"{name} / {obj} / {material}", vertices, faces)
                mesh.set_color(color_of(material))
                mesh.set_smooth_shade(True)
                meshes[(obj, material)] = mesh
            self.models.append({"name": name, "meshes": meshes,
                                "points": {k: v for k, (v, _) in parts.items()}})
        # By default: the full models (not the base meshes).
        self.shown = [not p.stem.endswith("_basemesh") for p in self.paths]
        self.side_by_side = True
        self.head_only = False
        self.edges = False
        self.update()

    def in_head(self, key):
        return any(word in key[1].lower() for word in HEAD_PARTS)

    def update(self):
        """Show the chosen models and parts, and place them."""
        x = 0.0
        boxes = []
        for model, shown in zip(self.models, self.shown):
            keys = [k for k in model["meshes"] if not self.head_only or self.in_head(k)]
            for key, mesh in model["meshes"].items():
                mesh.set_enabled(shown and key in keys)
                mesh.set_edge_width(1.0 if self.edges else 0.0)
            if not shown or not keys:
                continue
            points = np.vstack([model["points"][k] for k in keys])
            lo, hi = points.min(axis=0), points.max(axis=0)
            if self.side_by_side:
                width = hi[0] - lo[0]
                shift = x - lo[0]
                x += width * (1 + GAP)
            else:
                shift = -(lo[0] + hi[0]) / 2
            # The heads alone: each chin (the lowest point of the skin) at height 0.
            skin = [model["points"][k] for k in keys if "head" in k[1].lower()]
            lift = -np.vstack(skin)[:, 1].min() if self.head_only and skin else 0.0
            for key in model["meshes"]:
                transform = np.eye(4)
                transform[0, 3], transform[1, 3] = shift, lift
                model["meshes"][key].set_transform(transform)
            boxes += [lo + (shift, lift, 0), hi + (shift, lift, 0)]
        if boxes:
            self.frame(np.min(boxes, axis=0), np.max(boxes, axis=0))

    def frame(self, lo, hi):
        """Look at the box from the front, so that all of it is in view."""
        center = (lo + hi) / 2
        width, height = hi[0] - lo[0], hi[1] - lo[1]
        w, h = ps.get_window_size()
        reach = max(height / 2, width / 2 / (w / max(h, 1))) * 1.1 / np.tan(np.radians(ps.get_vertical_fov_degrees()) / 2)
        ps.look_at(center + (0, 0, hi[2] - center[2] + reach), center)

    def panel(self):
        changed = False
        psim.TextUnformatted("Models")
        for i, model in enumerate(self.models):
            hit, self.shown[i] = psim.Checkbox(model["name"], self.shown[i])
            changed |= hit
        psim.Separator()
        hit, self.side_by_side = psim.Checkbox("Side by side (off: on top of each other)", self.side_by_side)
        changed |= hit
        hit, self.head_only = psim.Checkbox("Head only", self.head_only)
        changed |= hit
        hit, self.edges = psim.Checkbox("Mesh edges", self.edges)
        changed |= hit
        if changed:
            self.update()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--screenshot", type=Path, metavar="DIR")
    args = parser.parse_args()
    ps.set_program_name("Reference models")
    ps.set_up_dir("y_up")
    ps.set_front_dir("z_front")
    ps.set_ground_plane_mode("none")
    ps.init()
    models = Models()
    ps.set_user_callback(models.panel)
    if args.screenshot is None:
        bring_to_front()
        ps.show()
        return
    args.screenshot.mkdir(parents=True, exist_ok=True)
    for name, head_only, edges in (("all", False, False), ("heads", True, True)):
        models.head_only, models.edges = head_only, edges
        models.update()
        ps.screenshot(str(args.screenshot / f"{name}.png"), transparent_bg=False)


if __name__ == "__main__":
    main()


# --- Pictures for the curve editor ------------------------------------------------

PICTURE_SCALE = 4  # picture pixels per drawing pixel
EDGE_COLOR = (0.25, 0.22, 0.22)
BACKGROUND = (0.93, 0.93, 0.93)


def to_pixels(world, view, head, scale):
    """World points -> (u, v, nearness) in picture pixels of the curve
    editor's front or side image (the crops of reference-crop.png)."""
    from reference import FRONT_AXIS, FRONT_CROP, ROW_OFFSET, ROW_SCALE, SIDE_CROP
    x, y, z = world[:, 0], world[:, 1], world[:, 2]
    if view == "front":
        r = head.radius * ROW_SCALE
        column, row = FRONT_AXIS + x * r, ROW_SCALE * head.row + ROW_OFFSET - y * r
        origin, near = FRONT_CROP, z
    else:  # seen from the right of the screen (+x): the face looks left
        column, row = head.x - z * head.radius, head.row - y * head.radius
        origin, near = SIDE_CROP, x
    return (column - origin[0]) * scale, (row - origin[1]) * scale, near


def render(parts, view, head, scale, edges):
    """A shaded picture (rows, columns, RGB) of the parts, with a depth buffer;
    the mesh edges drawn on it if `edges`."""
    from reference import FRONT_CROP
    width, height = (FRONT_CROP[2] - FRONT_CROP[0]) * scale, (FRONT_CROP[3] - FRONT_CROP[1]) * scale
    image = np.tile(np.array(BACKGROUND), (height, width, 1))
    depth = np.full((height, width), -np.inf)
    toward = np.array([0, 0, 1.0]) if view == "front" else np.array([1.0, 0, 0])
    projected = []
    for world, faces, color in parts:
        u, v, near = to_pixels(world, view, head, scale)
        projected.append((u, v, near))
        tris = np.array([[f[0], f[i], f[i + 1]] for f in faces for i in range(1, len(f) - 1)])
        a, b, c = (world[tris[:, k]] for k in range(3))
        normal = np.cross(b - a, c - a)
        normal /= np.linalg.norm(normal, axis=1, keepdims=True) + 1e-12
        light = 0.35 + 0.65 * np.abs(np.einsum("nk,k->n", normal, toward))  # not @: false warnings on macOS
        for tri, shade in zip(tris, light):
            tu, tv, tn = u[tri], v[tri], near[tri]
            x0, x1 = max(int(np.floor(tu.min())), 0), min(int(np.ceil(tu.max())), width - 1)
            y0, y1 = max(int(np.floor(tv.min())), 0), min(int(np.ceil(tv.max())), height - 1)
            if x0 > x1 or y0 > y1:
                continue
            px, py = np.meshgrid(np.arange(x0, x1 + 1) + 0.5, np.arange(y0, y1 + 1) + 0.5)
            d = (tv[1] - tv[2]) * (tu[0] - tu[2]) + (tu[2] - tu[1]) * (tv[0] - tv[2])
            if abs(d) < 1e-12:
                continue
            w0 = ((tv[1] - tv[2]) * (px - tu[2]) + (tu[2] - tu[1]) * (py - tv[2])) / d
            w1 = ((tv[2] - tv[0]) * (px - tu[2]) + (tu[0] - tu[2]) * (py - tv[2])) / d
            w2 = 1 - w0 - w1
            inside = (w0 >= 0) & (w1 >= 0) & (w2 >= 0)
            z = w0 * tn[0] + w1 * tn[1] + w2 * tn[2]
            box = depth[y0:y1 + 1, x0:x1 + 1]
            closer = inside & (z > box)
            box[closer] = z[closer]
            image[y0:y1 + 1, x0:x1 + 1][closer] = np.array(color) * shade
    if edges:
        tolerance = 0.01  # world units: an edge on the visible surface is drawn
        for (world, faces, _), (u, v, near) in zip(parts, projected):
            pairs = {tuple(sorted((f[i], f[(i + 1) % len(f)]))) for f in faces for i in range(len(f))}
            pairs = np.array(list(pairs))
            length = np.hypot(u[pairs[:, 1]] - u[pairs[:, 0]], v[pairs[:, 1]] - v[pairs[:, 0]])
            steps = int(np.clip(length.max() * 2, 2, 200))
            t = np.linspace(0, 1, steps)[None]
            su = u[pairs[:, 0], None] + (u[pairs[:, 1]] - u[pairs[:, 0]])[:, None] * t
            sv = v[pairs[:, 0], None] + (v[pairs[:, 1]] - v[pairs[:, 0]])[:, None] * t
            sn = near[pairs[:, 0], None] + (near[pairs[:, 1]] - near[pairs[:, 0]])[:, None] * t
            ix, iy = np.floor(su).astype(int).ravel(), np.floor(sv).astype(int).ravel()
            ok = (ix >= 0) & (ix < width) & (iy >= 0) & (iy < height)
            ix, iy, sn = ix[ok], iy[ok], sn.ravel()[ok]
            seen = sn >= depth[iy, ix] - tolerance
            image[iy[seen], ix[seen]] = EDGE_COLOR
    return image


def png(image):
    from io import BytesIO
    from PIL import Image
    buffer = BytesIO()
    Image.fromarray((np.clip(image, 0, 1) * 255).astype(np.uint8)).save(buffer, "PNG")
    return buffer.getvalue()


# --- In the face viewer (main.py) -------------------------------------------------

def fit_sphere(points):
    """Least-squares sphere through the points, as (centre, radius)."""
    a = np.c_[2 * points, np.ones(len(points))]
    solution = np.linalg.lstsq(a, (points ** 2).sum(axis=1), rcond=None)[0]
    center = solution[:3]
    return center, np.sqrt(solution[3] + np.dot(center, center))


def skull(parts):
    """The sphere of the top of the skull: fitted to the head's skin above the eyes."""
    skin = np.vstack([v for (_, m), v in parts.items() if "head" in m.lower()])
    eyes = [v for (_, m), v in parts.items() if "eye" in m.lower()]
    top = np.vstack(eyes)[:, 1].max() if eyes else np.median(skin[:, 1])
    return fit_sphere(skin[skin[:, 1] > top])


ON_HEAD_OPACITY = 0.35  # most opacity of the model where it lies over our head


class Overlay:
    """A reference model in the face viewer, its skull on our head sphere
    (radius 1 at the origin), with sliders to fit it better by eye."""

    def __init__(self, name=None):
        self.paths = sorted(REFERENCES.rglob("*.obj"), key=sort_key)
        self.names = ["none"] + [label(p) for p in self.paths]
        self.choice = self.names.index(name) if name in self.names else 0
        self.head_only = True
        self.hair = False
        self.edges = True
        self.opacity = 1.0
        self.scale, self.up, self.forward = 1.0, 0.0, 0.0
        self.offset = np.zeros(3)  # moves it away from the head, e.g. beside it in the 3D view
        self.parts, self.faces, self.meshes, self.fit = {}, {}, {}, None
        self.changed = True  # since the pictures for the curve editor were made
        self.load()

    def load(self):
        for mesh in self.meshes.values():
            ps.remove_surface_mesh(mesh.get_name())
        self.meshes = {}
        self.changed = True
        if self.choice == 0:
            return
        path = self.paths[self.choice - 1]
        parts = read_obj(path)
        self.parts = {k: v for k, (v, _) in parts.items()}
        self.faces = {k: f for k, (_, f) in parts.items()}
        self.fit = skull(self.parts)
        for (obj, material), (vertices, faces) in parts.items():
            mesh = ps.register_surface_mesh(f"reference model / {obj} / {material}", vertices, faces)
            mesh.set_color(color_of(material))
            mesh.set_smooth_shade(True)
            self.meshes[(obj, material)] = mesh
        self.update()

    def update(self, moved_aside=False):
        center, radius = self.fit
        s = self.scale / radius
        transform = np.diag([s, s, s, 1.0])
        transform[:3, 3] = -center * s + (0, self.up, self.forward) + self.offset
        self.changed |= not moved_aside  # moving it aside does not change the pictures
        for key, mesh in self.meshes.items():
            shown = not self.head_only or any(w in key[1].lower() for w in HEAD_PARTS)
            mesh.set_enabled(shown and (self.hair or "hair" not in key[1].lower()))
            mesh.set_transform(transform)
            on_head = not self.offset.any()  # over our head: see-through, so it does not hide it
            mesh.set_transparency(min(self.opacity, ON_HEAD_OPACITY) if on_head else self.opacity)
            mesh.set_edge_width(1.0 if self.edges else 0.0)

    def shown_parts(self):
        """(world vertices, faces, color) of each part shown, on the head
        (without the offset of the 3D view)."""
        center, radius = self.fit
        s = self.scale / radius
        out = []
        for key, mesh in self.meshes.items():
            if mesh.is_enabled():
                world = (self.parts[key] - center) * s + (0, self.up, self.forward)
                out.append((world, self.faces[key], color_of(key[1])))
        return out

    def pictures(self, head, scale=PICTURE_SCALE):
        """Front and side pictures of the model as the curve editor shows the
        drawings: same pixels (times `scale`), as PNG bytes; None if no model."""
        if not self.meshes:
            return None
        parts = self.shown_parts()
        return {view: png(render(parts, view, head, scale, self.edges)) for view in ("front", "side")}

    def place(self, offset):
        self.offset = np.asarray(offset, float)
        if self.meshes:
            self.update(moved_aside=True)

    def ui(self):
        if not psim.TreeNode("Reference model"):
            return
        changed, self.choice = psim.Combo("model", self.choice, self.names)
        if changed:
            self.load()
        if self.meshes:
            c = [False] * 7
            c[0], self.head_only = psim.Checkbox("head only", self.head_only)
            psim.SameLine()
            c[5], self.hair = psim.Checkbox("hair", self.hair)
            psim.SameLine()
            c[6], self.edges = psim.Checkbox("edges", self.edges)
            c[1], self.opacity = psim.SliderFloat("model opacity", self.opacity, 0.1, 1.0)
            if not self.offset.any():
                psim.TextUnformatted(f"(at most {ON_HEAD_OPACITY} over the head; opaque beside it in 3D)")
            c[2], self.scale = psim.SliderFloat("model scale", self.scale, 0.7, 1.3)
            c[3], self.up = psim.SliderFloat("model up", self.up, -0.4, 0.4)
            c[4], self.forward = psim.SliderFloat("model forward", self.forward, -0.4, 0.4)
            if psim.Button("Fit to skull again"):
                self.scale, self.up, self.forward = 1.0, 0.0, 0.0
                c[0] = True
            if any(c):
                self.update()
        psim.TreePop()
