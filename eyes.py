"""Eyeballs, and eyelids that turn inwards to rest on them.

Each eyeball is a sphere fitted to the edge of its eye opening, made smaller by
the thickness of the eyelid. The front of the eyeball, where the iris sits, is
flattened and slightly hollow, the way anime eyes usually are, so that the large
iris stays flat from every angle. The white, iris, pupil and highlight are
painted on a texture.

The right eye (x > 0) is fitted and the left one mirrored. Looking around turns
both eyes the same way, and the highlight is on the same side in both.
"""
from dataclasses import asdict, dataclass

import numpy as np

from mesh import unit

LID_THICKNESS = 0.02    # head radii, where the eyelid rests on the eyeball
FLATTENING = 1.2        # 0 = round front, 1 = flat, above 1 = hollow
CAP_MARGIN = 1.1        # flattened area, relative to the iris
MAX_RADIUS = 1.0        # if the eyelids are nearly flat, the fit would run away

# Painted on the eyeball, relative to the iris radius and from the centre of
# the iris (x to screen right, y up), measured on the front drawing.
PUPIL_HALF = (0.38, 0.46)
HIGHLIGHT = (0.05, 0.34, 0.23)      # centre x, y and radius
OUTLINE = 0.1                       # dark ring at the edge of the iris
WHITE = (0.96, 0.93, 0.91)
IRIS_TOP, IRIS_BOTTOM = (0.27, 0.23, 0.2), (0.64, 0.5, 0.42)
PUPIL = (0.18, 0.14, 0.12)
OUTLINE_COLOR = (0.17, 0.13, 0.11)

RINGS = 40              # eyeball rings, from the front to the back
SEGMENTS = 48           # around the gaze direction
TEXTURE_SIZE = 1024


@dataclass
class EyeSettings:
    """What the character file stores about the eyes."""
    look_right: float = 0.0  # degrees towards screen right in the front view
    look_up: float = 0.0
    iris_size: float = 1.0   # relative to the drawing


@dataclass
class Eyeball:
    center: np.ndarray
    radius: float
    gaze: np.ndarray   # unit vector
    right: np.ndarray  # unit vectors across the iris, for the texture
    up: np.ndarray


def fit_sphere(points):
    """Least-squares sphere through the points, as (centre, radius)."""
    a = np.c_[2 * points, np.ones(len(points))]
    solution = np.linalg.lstsq(a, (points ** 2).sum(axis=1), rcond=None)[0]
    center = solution[:3]
    radius = np.sqrt(solution[3] + center @ center)
    if radius > MAX_RADIUS:  # keep the centre on the same line, nearer the eye
        middle = points.mean(axis=0)
        center = middle + (center - middle) * (MAX_RADIUS / radius)
        radius = np.linalg.norm(points - center, axis=1).mean()
    return center, radius


def _rotate(v, axis, degrees):
    """Rodrigues rotation of v about a unit axis."""
    a = np.radians(degrees)
    return v * np.cos(a) + np.cross(axis, v) * np.sin(a) + axis * (axis @ v) * (1 - np.cos(a))


def eyeballs(rim_points, iris_target, settings):
    """The (right, left) eyeballs, for the right eyelid edge.

    iris_target: world (x, y) where the drawing has the centre of the right
    iris; with no look offsets, the gaze passes through it.
    """
    center, fitted = fit_sphere(rim_points)
    radius = fitted - LID_THICKNESS
    x, y = np.asarray(iris_target) - center[:2]
    z = np.sqrt(max(radius ** 2 - x ** 2 - y ** 2, 0.0))
    resting = unit(np.array([x, y, z]))
    eyes = []
    for side in (1, -1):
        flip = np.array([side, 1.0, 1.0])
        gaze = _rotate(resting * flip, np.array([0.0, 1.0, 0.0]), settings.look_right)
        right = unit(np.cross([0.0, 1.0, 0.0], gaze))
        gaze = _rotate(gaze, right, -settings.look_up)  # turning about `right` lowers it
        eyes.append(Eyeball(center * flip, radius, gaze, right, np.cross(gaze, right)))
    return eyes


# --- Eyeball mesh --------------------------------------------------------------

def _angles():
    """Polar angle of each ring, measured from the gaze; rings are denser in
    front, where the iris is."""
    t = np.linspace(0, 1, RINGS + 1)[1:-1]
    return np.pi * t ** 1.6


def eyeball_faces():
    """Faces of one eyeball: vertex 0 is the front pole, then one row per ring,
    then the back pole."""
    rings = len(_angles())
    ring = lambda r, s: 1 + r * SEGMENTS + s % SEGMENTS
    faces = [[0, ring(0, s), ring(0, s + 1)] for s in range(SEGMENTS)]
    for r in range(rings - 1):
        faces += [[ring(r, s), ring(r + 1, s), ring(r + 1, s + 1), ring(r, s + 1)]
                  for s in range(SEGMENTS)]
    back = 1 + rings * SEGMENTS
    faces += [[back, ring(rings - 1, s + 1), ring(rings - 1, s)] for s in range(SEGMENTS)]
    return faces


def eyeball_uv():
    """Texture coordinates of the eyeball vertices: the angle from the gaze
    sets the distance from the middle of the texture."""
    theta = _angles()
    phi = 2 * np.pi * np.arange(SEGMENTS) / SEGMENTS
    radius = np.repeat(theta / np.pi / 2, SEGMENTS)
    angle = np.tile(phi, len(theta))
    middle = 0.5 + np.c_[radius * np.cos(angle), radius * np.sin(angle)]
    return np.vstack([[0.5, 0.5], middle, [0.5, 0.0]])


def eyeball_vertices(eye, iris_radius):
    theta = _angles()
    phi = 2 * np.pi * np.arange(SEGMENTS) / SEGMENTS
    r = eye.radius
    across = r * np.sin(theta)  # distance from the gaze line
    depth = r * np.cos(theta)
    cap = min(CAP_MARGIN * iris_radius, 0.9 * r)
    cap_depth = np.sqrt(r ** 2 - cap ** 2)
    front = (across < cap) & (theta < np.pi / 2)
    depth[front] -= FLATTENING * (depth[front] - cap_depth)
    pole = r - FLATTENING * (r - cap_depth)

    around = np.cos(phi)[None, :, None] * eye.right + np.sin(phi)[None, :, None] * eye.up
    rings = eye.center + depth[:, None, None] * eye.gaze + across[:, None, None] * around
    return np.vstack([eye.center + pole * eye.gaze, rings.reshape(-1, 3),
                      eye.center - r * eye.gaze])


def eyeball_texture(radius, iris_radius):
    """RGB image for `eyeball_uv`, for an eyeball of the given radius."""
    n = TEXTURE_SIZE
    v, u = (np.mgrid[0:n, 0:n] + 0.5) / n - 0.5
    v = -v  # image rows run downwards, texture v upwards
    theta = np.hypot(u, v) * 2 * np.pi
    across = radius * np.sin(np.minimum(theta, np.pi / 2))
    angle = np.arctan2(v, u)
    x, y = across * np.cos(angle), across * np.sin(angle)

    def inside(distance, width=0.002):
        """Soft-edged mask: 1 where distance < 0, fading out over `width`."""
        return np.clip(0.5 - distance / width, 0, 1)[..., None]

    image = np.broadcast_to(np.array(WHITE), (n, n, 3)).copy()
    front = theta < np.pi / 2
    r = np.where(front, np.hypot(x, y), np.inf)
    shade = np.clip((y / iris_radius + 1) / 2, 0, 1)[..., None]
    iris = (1 - shade) * IRIS_BOTTOM + shade * IRIS_TOP
    image += inside(r - iris_radius) * (iris - image)
    ring = inside(r - iris_radius) * (1 - inside(r - iris_radius * (1 - OUTLINE)))
    image += ring * (np.array(OUTLINE_COLOR) - image)
    pupil = np.hypot(x / (PUPIL_HALF[0] * iris_radius), y / (PUPIL_HALF[1] * iris_radius))
    image += inside(np.where(front, pupil - 1, np.inf), 0.1) * (np.array(PUPIL) - image)
    hx, hy, hr = np.array(HIGHLIGHT) * iris_radius
    highlight = np.where(front, np.hypot(x - hx, y - hy) - hr, np.inf)
    image += inside(highlight) * (1 - image)
    return image


# --- Eyelids ---------------------------------------------------------------------

def lid_faces(faces, rim, first_id):
    """Two rows of quads that turn the eyelid edge inwards. Their vertices are
    numbered from first_id: one row of len(rim), then the next."""
    position = {v: i for i, v in enumerate(rim.tolist())}
    count = len(rim)
    # Wind the new quads against the face that already uses each rim edge.
    forward = any(position.get(f[i]) is not None and position.get(f[(i + 1) % len(f)]) ==
                  (position[f[i]] + 1) % count for f in faces for i in range(len(f)))
    rows = [rim.tolist(), list(range(first_id, first_id + count)),
            list(range(first_id + count, first_id + 2 * count))]
    new = []
    for outer, inner in zip(rows, rows[1:]):
        for i in range(count):
            j = (i + 1) % count
            quad = [outer[j], outer[i], inner[i], inner[j]]
            new.append(quad if forward else quad[::-1])
    return new


def lid_vertices(rim_points, eye):
    """The two rows of `lid_faces`: the front edge of the lid, then the part
    tucked behind it onto the eyeball.

    Both lie straight behind the rim, seen from the front, so the eye shows
    exactly inside the rim: the front edge half way from the rim to the
    eyeball, the tucked part on the eyeball. Where the eyeball does not reach
    behind the rim, they go where it comes closest."""
    offset = rim_points - eye.center
    distance = np.linalg.norm(offset, axis=1)
    depth = offset[:, 2]
    thickness = distance - eye.radius

    def back_to(radius):
        """How far back along z each rim point is `radius` from the centre,
        or nearest to it."""
        return depth - np.sqrt(np.clip(depth ** 2 - (distance ** 2 - radius ** 2), 0, None))

    z = np.array([0.0, 0.0, 1.0])
    edge = rim_points - np.clip(back_to(eye.radius + 0.5 * thickness), 0, None)[:, None] * z
    tucked = rim_points - np.clip(back_to(eye.radius - 0.003), 0, None)[:, None] * z
    # Where the line misses the eyeball: the eyeball's nearest point.
    tucked = eye.center + (eye.radius - 0.003) * unit(tucked - eye.center)
    return np.vstack([edge, tucked])


def settings_dict(settings):
    return {k: round(v, 3) for k, v in asdict(settings).items()}
