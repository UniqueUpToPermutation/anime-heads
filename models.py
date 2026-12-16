"""Shows the reference models (the .obj files in references/) in Polyscope.

    .venv/bin/python models.py                   open the viewer
    .venv/bin/python models.py --screenshot DIR  save a picture of each layout and exit

Each model is split into its parts (one per object and material, e.g. the head,
the eyes, the hair), so parts can be hidden. In the panel: which models are
shown, side by side or on top of each other, the head only, and the mesh edges.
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
