"""Maps the front/side drawings into one 3D frame centred on the head sphere.

World frame: +X is screen-right in the front view, +Y is up, +Z is where the
face points. The origin is the centre of the head and 1 unit is its radius.

All landmark numbers are pixels in references/reference-crop.png.
"""
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

IMAGE_PATH = Path(__file__).parent / "references" / "reference-crop.png"
FRONT_CROP = (0, 0, 237, 288)  # left, top, right, bottom
SIDE_CROP = (355, 0, 592, 288)

# Symmetry axis of the front view (average of irises, neck and chin).
FRONT_AXIS = 119.3

# Rows of features visible in both views: (front, side).
SHARED_ROWS = {
    "upper eyelid": (128.0, 124.0),
    "lower eyelid": (142.5, 140.0),
    "mouth": (182.0, 178.5),
    "chin": (211.0, 208.5),
}
# Centre of the iris: distance from FRONT_AXIS and row; then its radius.
IRIS = (32.5, 135.0, 8.7)

# The shapes the face is made from are kept in curves.json, which the curve
# editor writes. Over the front drawing: the lines round the right eye (lash
# line, crease, eyebrow), the outlines of the eye and mouth openings, and the
# outline of the right half of the head seen from the front (jaw), from the
# crown down the side to the chin, both on the axis. Over the side drawing:
# the head's outline from the side (profile), from the back of the neck over
# the crown and down the face to the throat; the eye opening seen from the
# side (eye side); the line between the lips from the middle back to the
# corner (mouth side); and the jaw's lower edge from below the ear to the chin
# (jawline). Each shape is a chain of cubic Bezier curves, each curve starting
# where the one before it ends; the eye, mouth, lines and eye side are closed
# loops, the rest open chains. Front control points are (distance from
# FRONT_AXIS, row); side ones are (x, row) in references/reference-crop.png. The eye's
# corners are the leftmost and rightmost points where its curves meet. The
# lines are cut off where they lie over the eye opening.
LINES_PATH = Path(__file__).parent / "curves.json"
LINE_NAMES = ("lash", "crease", "eyebrow")
OPENING_NAMES = ("eye", "mouth")
SHAPE_NAMES = LINE_NAMES + OPENING_NAMES
POINT_NAMES = ()  # single points on the axis: (0, row)
SIDE_LOOPS = ("eye side",)  # closed, over the side drawing
OPEN_NAMES = ("jaw", "profile", "mouth side", "jawline")  # open chains; all but the jaw over the side drawing
SIDE_NAMES = ("profile",) + SIDE_LOOPS + ("mouth side", "jawline")


def load_lines(path=LINES_PATH):
    return json.loads(Path(path).read_text())


def mirror_curve(points):
    """The mirror image of a curve across the axis, run backwards."""
    return [[-x, row] for x, row in points[::-1]]


def check_lines(lines):
    """Raises ValueError unless `lines` is a valid set of shapes.

    Shapes are closed loops of cubic Bezier curves in (x from the axis, row)
    pixels. The mouth is symmetric: it starts at the middle of the upper lip,
    its first half runs round the right corner to the middle of the lower lip,
    and its second half is the mirror image of the first."""
    names = SHAPE_NAMES + SIDE_LOOPS + POINT_NAMES + OPEN_NAMES
    if set(lines) != set(names):
        raise ValueError(f"expected the shapes {names}")
    for name in POINT_NAMES:
        point = np.asarray(lines[name], float)
        if point.shape != (2,) or not np.isfinite(point).all() or point[0] != 0:
            raise ValueError(f"{name}: needs a point (0, row) on the axis")
    for name in SHAPE_NAMES + SIDE_LOOPS + OPEN_NAMES:
        loop = lines[name]
        closed = name not in OPEN_NAMES
        if len(loop) < (2 if closed else 1):
            raise ValueError(f"{name}: needs more curves")
        for i, curve in enumerate(loop):
            points = np.asarray(curve["points"], float)
            if points.shape != (4, 2) or not np.isfinite(points).all():
                raise ValueError(f"{name}: curve {i} needs four (x, row) points")
            if (closed or i + 1 < len(loop)) and \
                    not np.allclose(points[3], loop[(i + 1) % len(loop)]["points"][0], atol=1e-6):
                raise ValueError(f"{name}: curve {i} does not end where the next starts")
    mouth = lines["mouth"]
    half = len(mouth) // 2
    if len(mouth) % 2 or half < 2:
        raise ValueError("mouth: needs two or more curves on each side")
    for k in range(half):
        if not np.allclose(mirror_curve(mouth[k]["points"]), mouth[-1 - k]["points"], atol=1e-3):
            raise ValueError("mouth: the second half must mirror the first")
    if abs(mouth[0]["points"][0][0]) > 1e-3 or abs(mouth[half]["points"][0][0]) > 1e-3:
        raise ValueError("mouth: the middle of each lip must lie on the axis")
    if min(c["points"][0][0] for c in mouth[:half]) < -1e-3:
        raise ValueError("mouth: the first half must lie right of the axis")
    if abs(lines["jaw"][-1]["points"][3][0]) > 1e-3:
        raise ValueError("jaw: must end at the chin, on the axis")
    if abs(lines["jaw"][0]["points"][0][0]) > 1e-3:
        raise ValueError("jaw: must start at the crown, on the axis")


def save_lines(lines, path=LINES_PATH):
    """Writes the shapes, one curve to a line of the file."""
    check_lines(lines)
    shapes = []
    for name in SHAPE_NAMES + SIDE_LOOPS + OPEN_NAMES:
        curves = ",\n".join("    " + json.dumps({"points": [[round(float(v), 3) for v in p] for p in c["points"]]})
                            for c in lines[name])
        shapes.append(f'  "{name}": [\n{curves}\n  ]')
    for name in POINT_NAMES:
        shapes.append(f'  "{name}": {json.dumps([round(float(v), 3) for v in lines[name]])}')
    Path(path).write_text("{\n" + ",\n".join(shapes) + "\n}\n")


_front, _side = np.array(list(SHARED_ROWS.values())).T
# Least-squares fit: front_row = ROW_SCALE * side_row + ROW_OFFSET
ROW_SCALE, ROW_OFFSET = np.polyfit(_side, _front, 1)


@dataclass
class HeadSphere:
    """Head sphere in side-view pixels.

    The skull is hidden by hair, so the defaults are an estimate: the front
    touches the brow, and the top and back sit 10-14 px inside the hair.
    """
    x: float = 479.0
    row: float = 105.0
    radius: float = 77.0

    def front_to_world(self, x, row):
        """Front-view pixels -> world (X, Y)."""
        r = self.radius * ROW_SCALE
        center_row = ROW_SCALE * self.row + ROW_OFFSET
        return (x - FRONT_AXIS) / r, (center_row - row) / r

    def iris(self):
        """World (x, y) of the right iris centre, and its radius."""
        x, row, radius = IRIS
        return np.array(self.front_to_world(FRONT_AXIS + x, row)), radius / (self.radius * ROW_SCALE)

    def side_to_world(self, x, row):
        """Side-view pixels -> world (Z, Y). The character faces screen-left."""
        return (self.x - x) / self.radius, (self.row - row) / self.radius

    def world_to_side(self, z, y):
        """World (Z, Y) -> side-view pixels."""
        return self.x - z * self.radius, self.row - y * self.radius


def load_crop(box):
    return np.asarray(Image.open(IMAGE_PATH).convert("RGB").crop(box)) / 255.0


def _corners(box):
    left, top, right, bottom = box
    return [(left, bottom), (right, bottom), (right, top), (left, top)]


def front_plane(head, depth=-1.5):
    """Corners of the front drawing, standing behind the head."""
    xy = [head.front_to_world(*c) for c in _corners(FRONT_CROP)]
    return np.array([[x, y, depth] for x, y in xy])


def side_plane(head, depth=-1.5):
    """Corners of the side drawing, on the far side from the side camera."""
    zy = [head.side_to_world(*c) for c in _corners(SIDE_CROP)]
    return np.array([[depth, y, z] for z, y in zy])
