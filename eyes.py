"""The eyes: eyeballs, the lids tucked in onto them, and the lines drawn round
them (lash line, crease, eyebrow).

Each eyeball is a sphere fitted to the edge of its eye opening, made smaller by
the thickness of the eyelid. The front of the eyeball, where the iris sits, is
flattened and slightly hollow, the way anime eyes usually are, so that the large
iris stays flat from every angle. The white, iris, pupil and highlight are
painted on a texture; the iris is the drawn one (drawing.py), seen from the
front.

Each lid is two rows of quads from the eye opening back onto the eyeball, so
the eye shows exactly inside the opening from the front.

The crease and eyebrow are each drawn as a closed outline over the front
picture. Each is filled with triangles and laid on the head as seen from the
front: every point goes onto the front-most skin (or eyeball) behind it, a
little in front of it.

The right eye (x > 0) is built and the left one mirrored. Looking around turns
both eyes the same way, and the highlight is on the same side in both.
"""
from dataclasses import dataclass

import numpy as np
from scipy.spatial import Delaunay

LID_THICKNESS = 0.02    # head radii, where the eyelid rests on the eyeball
FLATTENING = 1.2        # 0 = round front, 1 = flat, above 1 = hollow
CAP_MARGIN = 1.1        # flattened area, relative to the iris
MAX_RADIUS = 1.0        # if the eyelids are nearly flat, the fit would run away

# Painted on the eyeball, relative to the iris's half width and height.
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

STROKES = ("lash", "crease", "eyebrow")
LASH_ROWS = 6           # rows of the lash strip, from the eye to its top edge
LASH_RISE = 0.012       # how much further off the skin the lash's top edge is than its base
STROKE_COLORS = {"lash": (0.08, 0.06, 0.06), "crease": (0.5, 0.4, 0.37), "eyebrow": (0.2, 0.15, 0.13)}
LIFT = 0.003            # strokes sit this far off the skin (along its smoothed normal)
SPACING = 0.006         # head radii between the points of a filled stroke


def unit(p):
    p = np.asarray(p, float)
    return p / np.linalg.norm(p, axis=-1, keepdims=True)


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


def eyeballs(rim_points, iris_center, look_right=0.0, look_up=0.0):
    """The (right, left) eyeballs, for the right eye opening's edge. With no
    look offsets, the gaze passes through the drawn iris's centre (x, y)."""
    center, fitted = fit_sphere(rim_points)
    radius = fitted - LID_THICKNESS
    x, y = np.asarray(iris_center, float)[:2] - center[:2]
    z = np.sqrt(max(radius ** 2 - x ** 2 - y ** 2, 0.0))
    resting = unit(np.array([x, y, z]))
    eyes = []
    for side in (1, -1):
        flip = np.array([side, 1.0, 1.0])
        gaze = _rotate(resting * flip, np.array([0.0, 1.0, 0.0]), look_right)
        right = unit(np.cross([0.0, 1.0, 0.0], gaze))
        gaze = _rotate(gaze, right, -look_up)  # turning about `right` lowers it
        eyes.append(Eyeball(center * flip, radius, gaze, right, np.cross(gaze, right)))
    return eyes


def iris_size(points):
    """The drawn iris (its outline's points): centre (x, y), half width, half height."""
    P = np.asarray(points, float)
    lo, hi = P[:, :2].min(0), P[:, :2].max(0)
    return (lo + hi) / 2, (hi[0] - lo[0]) / 2, (hi[1] - lo[1]) / 2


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


def eyeball_texture(radius, iris_x, iris_y):
    """RGB image for `eyeball_uv`, for an eyeball of the given radius and an
    iris of the given half width and height."""
    n = TEXTURE_SIZE
    v, u = (np.mgrid[0:n, 0:n] + 0.5) / n - 0.5
    v = -v  # image rows run downwards, texture v upwards
    theta = np.hypot(u, v) * 2 * np.pi
    across = radius * np.sin(np.minimum(theta, np.pi / 2))
    angle = np.arctan2(v, u)
    x, y = across * np.cos(angle), across * np.sin(angle)

    def inside(distance, width=0.02):
        """Soft-edged mask: 1 where distance < 0, fading out over `width`."""
        return np.clip(0.5 - distance / width, 0, 1)[..., None]

    image = np.broadcast_to(np.array(WHITE), (n, n, 3)).copy()
    front = theta < np.pi / 2
    e = np.where(front, np.hypot(x / iris_x, y / iris_y), np.inf)  # 1 on the iris's edge
    shade = np.clip((y / iris_y + 1) / 2, 0, 1)[..., None]
    iris = (1 - shade) * IRIS_BOTTOM + shade * IRIS_TOP
    image += inside(e - 1) * (iris - image)
    ring = inside(e - 1) * (1 - inside(e - (1 - OUTLINE)))
    image += ring * (np.array(OUTLINE_COLOR) - image)
    pupil = np.hypot(x / (PUPIL_HALF[0] * iris_x), y / (PUPIL_HALF[1] * iris_y))
    image += inside(np.where(front, pupil - 1, np.inf), 0.1) * (np.array(PUPIL) - image)
    hx, hy, hr = HIGHLIGHT[0] * iris_x, HIGHLIGHT[1] * iris_y, HIGHLIGHT[2] * min(iris_x, iris_y)
    highlight = np.where(front, np.hypot(x - hx, y - hy) / hr - 1, np.inf)
    image += inside(highlight, 0.1) * (1 - image)
    return image


# --- Eyelids ---------------------------------------------------------------------

def lid_faces(count):
    """Two rows of quads behind a rim of `count` vertices: vertices 0..count-1
    are the rim, then the lid's front edge, then the part tucked onto the eyeball."""
    faces = []
    for row in range(2):
        for i in range(count):
            j = (i + 1) % count
            a, b = row * count, (row + 1) * count
            faces.append([a + i, a + j, b + j, b + i])
    return faces


def lid_vertices(rim_points, eye):
    """The rim, then the lid's front edge half way from the rim to the
    eyeball, then the part tucked onto it: all straight behind the rim, seen
    from the front. Where the eyeball does not reach behind the rim, they go
    where it comes closest."""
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
    tucked = eye.center + (eye.radius - 0.003) * unit(tucked - eye.center)
    return np.vstack([rim_points, edge, tucked])


# --- Strokes ---------------------------------------------------------------------

def lash_strip(base, top, X, triangles, eyes=(), normals=None):
    """The lash, like the reference's: a strip whose lower edge runs along
    the eye (base: the drawn eye between the lash's ends, in 3D) and whose upper
    edge is the drawn top edge, seen from the front. It lies over the skin,
    LIFT off it at the eye and rising LASH_RISE more towards its top edge.
    Returns (points, triangles)."""
    n = len(base)
    v = np.linspace(0, 1, LASH_ROWS + 1)
    xy = (1 - v)[:, None, None] * base[None, :, :2] + v[:, None, None] * top[None, :, :2]
    lift = np.repeat(LIFT + LASH_RISE * v, n)
    P = onto_front(xy.reshape(-1, 2), X, triangles, eyes, normals, lift)
    # The lower edge is the eye curve itself (with its depth), not its view from the front: right
    # at the eye the skin turns steeply in, and the front view would put it down inside.
    if normals is not None:
        from scipy.spatial import cKDTree
        N = normals[cKDTree(X).query(base)[1]]
    else:
        N = np.tile([0.0, 0.0, 1.0], (n, 1))
    P[:n] = base + LIFT * N
    tris = []
    for r in range(LASH_ROWS):
        for i in range(n - 1):
            a, b, c, d = r * n + i, r * n + i + 1, (r + 1) * n + i + 1, (r + 1) * n + i
            tris += [(a, b, c), (a, c, d)]
    return P, np.array(tris)



def _inside(points, poly):
    """Which 2D points lie inside the polygon (even-odd rule)."""
    x, y = points[:, 0][:, None], points[:, 1][:, None]
    a, b = poly, np.roll(poly, -1, axis=0)
    cross = (a[:, 1] > y) != (b[:, 1] > y)
    with np.errstate(divide="ignore", invalid="ignore"):
        xs = a[:, 0] + (y - a[:, 1]) * (b[:, 0] - a[:, 0]) / (b[:, 1] - a[:, 1])
    return ((cross & (x < xs)).sum(1) % 2) == 1


def _resample(poly, spacing):
    closed = np.vstack([poly, poly[:1]])
    seg = np.linalg.norm(np.diff(closed, axis=0), axis=1)
    s = np.r_[0, np.cumsum(seg)]
    n = max(int(s[-1] / spacing), 8)
    t = np.linspace(0, s[-1], n, endpoint=False)
    return np.c_[np.interp(t, s, closed[:, 0]), np.interp(t, s, closed[:, 1])]


def fill_outline(poly, hole=None):
    """Triangles filling a closed 2D outline: (points, triangles). The outline
    is resampled evenly, a grid of points goes inside, and the Delaunay
    triangles whose middles are inside are kept. With a hole (the eye
    opening, seen from the front), what lies inside it is cut away, along
    the hole's own edge."""
    poly = np.asarray(poly, float)[:, :2]
    edge = _resample(poly, SPACING)
    rim = None
    if hole is not None:
        rim = _resample(np.asarray(hole, float)[:, :2], SPACING / 2)
        edge = edge[~_inside(edge, rim)]
        if len(edge) < 3:
            return np.zeros((0, 2)), np.zeros((0, 3), int)
    whole = _resample(poly, SPACING)
    lo, hi = whole.min(0), whole.max(0)
    gx, gy = np.meshgrid(np.arange(lo[0], hi[0], SPACING), np.arange(lo[1], hi[1], SPACING))
    grid = np.c_[gx.ravel(), gy.ravel()]
    if len(grid):
        grid = grid[_inside(grid, whole)]
        bounds = whole if rim is None else np.vstack([whole, rim])
        near = np.min(np.linalg.norm(grid[:, None] - bounds[None], axis=2), axis=1) if len(grid) else []
        grid = grid[np.asarray(near) > 0.5 * SPACING] if len(grid) else grid
    if rim is not None and len(grid):
        grid = grid[~_inside(grid, rim)]
    parts = [edge] + ([grid] if len(grid) else [])
    if rim is not None:
        parts.append(rim[_inside(rim, whole)])
    points = np.vstack(parts)
    tris = Delaunay(points).simplices
    mid = points[tris].mean(1)
    keep = _inside(mid, whole)
    if rim is not None:
        keep &= ~_inside(mid, rim)
    used = np.unique(tris[keep])
    renumber = -np.ones(len(points), int)
    renumber[used] = np.arange(len(used))
    return points[used], renumber[tris[keep]]


def onto_front(points, X, triangles, eyes=(), normals=None, lift_by=LIFT):
    """Each 2D point (x, y) on the front-most skin triangle or eyeball behind
    it, then lifted LIFT off it along the skin's normal (the vertex normals,
    blended across the triangle, so the lift is smooth)."""
    q = np.asarray(points, float)[:, :2]
    out = np.c_[q, np.full(len(q), -np.inf)]
    lift = np.tile([0.0, 0.0, 1.0], (len(q), 1))
    lo, hi = q.min(0) - 0.05, q.max(0) + 0.05
    T = X[triangles]
    near = (T[:, :, 0].max(1) >= lo[0]) & (T[:, :, 0].min(1) <= hi[0]) & \
           (T[:, :, 1].max(1) >= lo[1]) & (T[:, :, 1].min(1) <= hi[1])
    tri = np.asarray(triangles)[near]
    T = T[near]
    if len(T):
        a, b, c = T[:, 0], T[:, 1], T[:, 2]
        n = np.cross(b - a, c - a)
        n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
        n *= np.sign(n[:, 2:3] + 1e-12)  # facing the front
        v0, v1 = (b - a)[:, :2], (c - a)[:, :2]
        det = v0[:, 0] * v1[:, 1] - v0[:, 1] * v1[:, 0]
        ok = np.abs(det) > 1e-12
        d = q[:, None, :] - a[None, :, :2]
        with np.errstate(divide="ignore", invalid="ignore"):
            u = (d[..., 0] * v1[:, 1] - d[..., 1] * v1[:, 0]) / det
            w = (v0[:, 0] * d[..., 1] - v0[:, 1] * d[..., 0]) / det
        hit = ok & (u >= -1e-9) & (w >= -1e-9) & (u + w <= 1 + 1e-9)
        z = np.where(hit, a[:, 2] + u * (b - a)[:, 2] + w * (c - a)[:, 2], -np.inf)
        k = np.argmax(z, axis=1)
        best = z[np.arange(len(q)), k]
        better = best > out[:, 2]
        out[better, 2] = best[better]
        rows = np.flatnonzero(better)
        kk = k[rows]
        if normals is None:
            lift[rows] = n[kk]
        else:
            uu, ww = u[rows, kk][:, None], w[rows, kk][:, None]
            N = (1 - uu - ww) * normals[tri[kk, 0]] + uu * normals[tri[kk, 1]] + ww * normals[tri[kk, 2]]
            lift[rows] = N / (np.linalg.norm(N, axis=1, keepdims=True) + 1e-12)
    for e in eyes:
        d2 = e.radius ** 2 - ((q - e.center[:2]) ** 2).sum(1)
        z = np.where(d2 > 0, e.center[2] + np.sqrt(np.clip(d2, 0, None)), -np.inf)
        better = z > out[:, 2]
        out[better, 2] = z[better]
        lift[better] = (out[better] - e.center) / e.radius
    missed = ~np.isfinite(out[:, 2])
    out[missed, 2] = np.nanmax(np.where(np.isfinite(out[:, 2]), out[:, 2], np.nan)) if (~missed).any() else 0.0
    return out + np.reshape(lift_by, (-1, 1)) * lift
