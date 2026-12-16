"""Control points that deform the head sphere into a face.

Each control is bound to one spot on the sphere. Moving it carries the surface
along through per-vertex weights, like skinning with translation-only bones:

    vertex = rest + sum_i weight_i(vertex) * (position_i - rest_i)

Weights are 1 at their own control and 0 at every other control, so the surface
always passes exactly through the control points. Fixed anchors spread over the
rest of the sphere hold the skull in shape.

The controls define the surface only. Where the mesh lines run on it is decided
in fairing.py, so a control usually lies somewhere inside a quad.
"""
import json
from dataclasses import asdict, dataclass

import numpy as np

from mesh import (LIP, NOSE_TIP, POLES, eyelid_point, lip_point, midline_point, unit)
from eyes import EyeSettings, settings_dict
from reference import HeadSphere

# name: direction from the head's centre.
# These points lie roughly behind the finished feature. Controls with x > 0 are
# mirrored to the other side.
CONTROLS = {
    # Midline, top to bottom
    "brow":         midline_point(1),
    "nose bridge":  midline_point(-21.5),
    "nose tip":     midline_point(NOSE_TIP),
    "nose base":    midline_point(-37.7),
    "upper lip":    midline_point(-40.3),
    "mouth top":    lip_point(0),
    "mouth bottom": lip_point(LIP),
    "lower lip":    midline_point(-44.9),
    "chin crease":  midline_point(-48.7),
    "chin":         midline_point(-52.7),
    "chin bottom":  midline_point(-57.8),
    "throat":       midline_point(-69),
    # The skull, set by the profile and the outline from the front
    "crown":        (0, 1, 0.1),
    "back top":     (0, 0.6, -0.8),
    "back":         (0, 0.1, -1),
    "nape":         (0, -0.3, -0.95),
    # Mirrored pairs
    "eye above":    (0.48, -0.11, 1),
    "temple":       (0.79, -0.35, 0.55),
    "lid inner corner": eyelid_point(4/8),
    "lid upper inner":  eyelid_point(3/8),
    "lid top":          eyelid_point(2/8),
    "lid upper outer":  eyelid_point(1/8),
    "lid outer corner": eyelid_point(0/8),
    "lid lower outer":  eyelid_point(7/8),
    "lid bottom":       eyelid_point(6/8),
    "lid lower inner":  eyelid_point(5/8),
    "nose side":    (0.13, -0.68, 1),
    "nostril":      POLES["N"],
    "cheek":        (0.46, -0.76, 1),
    "mouth top side":    lip_point(4),
    "mouth corner":      lip_point(LIP / 2),
    "mouth bottom side": lip_point(LIP - 4),
    # Beside the corner, on the mouth's outer loop: push it in to purse the lips.
    "lip side":     lip_point(LIP / 2, 0.10),
    "lower cheek":  POLES["C"],
    "chin side":    (0.18, -1.47, 1),
    "jaw front":    POLES["J"],
    "jaw side":     (0.97, -1.40, 1),
    "jaw corner":   (0.62, -0.91, 0.12),
    "head side":    (1, 0.05, -0.1),
    "side top":     (0.6, 0.75, 0.1),
    "below ear":    (0.75, -0.6, -0.3),
}

DEFAULT_SMOOTHING = 0.2
ANCHOR_SPACING = 15  # degrees between anchors
ANCHOR_CLEARANCE = 0.45  # no anchors closer than this to a control


def _distances(a, b):
    return np.linalg.norm(a[:, None] - b[None], axis=-1)


def _anchors(controls):
    """Points on the sphere that stay put, away from all controls."""
    latitude, longitude = np.radians(np.meshgrid(
        np.arange(-90, 91, ANCHOR_SPACING), np.arange(0, 360, ANCHOR_SPACING)))
    grid = np.stack([np.cos(latitude) * np.sin(longitude), np.sin(latitude),
                     np.cos(latitude) * np.cos(longitude)], axis=-1).reshape(-1, 3)
    grid = np.unique(grid.round(9), axis=0)  # the poles repeat
    return grid[_distances(grid, controls).min(axis=1) > ANCHOR_CLEARANCE]


@dataclass
class Control:
    rest: np.ndarray
    position: np.ndarray

    @property
    def paired(self):
        return self.rest[0] > 0


class FaceRig:
    def __init__(self):
        self.controls = {}
        for name, direction in CONTROLS.items():
            rest = unit(direction)
            self.controls[name] = Control(rest, rest.copy())
        self.smoothing = DEFAULT_SMOOTHING  # 0 to 1, see fairing.Smoother
        self.eyes = EyeSettings()

    def handles(self):
        """Every handle as (control name, side); side is -1 for a mirrored twin."""
        return [(name, side) for name, c in self.controls.items()
                for side in ((1, -1) if c.paired else (1,))]

    def handle_positions(self):
        return np.array([self.controls[n].position * (s, 1, 1) for n, s in self.handles()])

    def move(self, name, position, side=1):
        """Move a control, and its twin with it. Midline controls keep x = 0."""
        control = self.controls[name]
        position = np.array(position, float) * (side, 1, 1)
        position[0] = max(position[0], 0.0) if control.paired else 0.0
        control.position = position

    def rest_positions(self):
        return np.array([self.controls[n].rest * (s, 1, 1) for n, s in self.handles()])

    def surface(self):
        """The current face as a function from points on the sphere to points on
        the face. Much faster to evaluate at new points than `weights`."""
        handles = self.rest_positions()
        centers = np.vstack([handles, _anchors(handles)])
        offsets = np.zeros_like(centers)
        offsets[:len(handles)] = self.handle_positions() - handles
        strength = np.linalg.solve(_distances(centers, centers) ** 1.5, offsets)
        return lambda points: points + np.einsum(
            "vc,ck->vk", _distances(points, centers) ** 1.5, strength)

    def weights(self, rest_vertices):
        """(vertices x handles) skinning weights, by radial basis interpolation."""
        handles = self.rest_positions()
        centers = np.vstack([handles, _anchors(handles)])
        weights = np.linalg.solve(_distances(centers, centers) ** 1.5,
                                  _distances(centers, rest_vertices) ** 1.5).T
        return weights[:, :len(handles)]

    def deform(self, rest_vertices, weights):
        offsets = self.handle_positions() - self.rest_positions()
        # einsum, because `@` raises false overflow warnings with NumPy 2.0 on macOS.
        return rest_vertices + np.einsum("vh,hk->vk", weights, offsets)


def save_character(path, head, rig):
    data = {
        "head_sphere": asdict(head),
        "smoothing": round(rig.smoothing, 3),
        "eyes": settings_dict(rig.eyes),
        "controls": {
            name: {"position": c.position.round(4).tolist()}
            for name, c in rig.controls.items()
        },
    }
    path.write_text(json.dumps(data, indent=2) + "\n")


def load_character(path):
    """Returns (HeadSphere, FaceRig). Without a file, the face is a plain sphere."""
    head, rig = HeadSphere(), FaceRig()
    if path.exists():
        data = json.loads(path.read_text())
        head = HeadSphere(**data["head_sphere"])
        rig.smoothing = data.get("smoothing", DEFAULT_SMOOTHING)
        rig.eyes = EyeSettings(**data.get("eyes", {}))
        for name, saved in data["controls"].items():
            if name not in rig.controls:  # saved before the control was removed
                continue
            rig.move(name, saved["position"])
        _place_new(rig, set(rig.controls) - set(data["controls"]))
    return head, rig


def _place_new(rig, names):
    """Controls added since the file was saved start moved like their saved
    neighbours (and the anchors, which stay still)."""
    if not names:
        return
    saved = [(n, s) for n, s in rig.handles() if n not in names]
    rest = np.array([rig.controls[n].rest * (s, 1, 1) for n, s in saved])
    moves = np.array([(rig.controls[n].position - rig.controls[n].rest) * (s, 1, 1) for n, s in saved])
    still = _anchors(rig.rest_positions())
    rest, moves = np.vstack([rest, still]), np.vstack([moves, np.zeros_like(still)])
    for name in names:
        control = rig.controls[name]
        weight = 1 / np.maximum(np.linalg.norm(rest - control.rest, axis=1), 1e-3) ** 3
        rig.move(name, control.rest + np.einsum("s,sk->k", weight, moves) / weight.sum())
