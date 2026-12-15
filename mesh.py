"""Builds the undeformed head: a sphere with edge loops for the face.

Loops run around each eye and around the mouth. The right half is made of grid
patches that share edges, and the left half is its mirror image. The irregular
vertices are:

    degree 5  U  above the inner end of the brow
              L  below the inner corner of the eye
              N  beside the nostril
              C  on the cheek, where the eye loops meet the mouth loops
              J  on the jaw, where the mouth loops meet the chin
              the nose tip, on the midline; it forms a triangle with the two Ns
    degree 3  the point below the nose tip, on the midline
              two corners of the grid at the back of the skull

Everything else has degree 4. All faces are quads except for two triangles just
above the nose tip, on either side of the midline. Below the tip, one quad
straddles the midline: the tip, the points T on either side, and the point below. Positions are directions from the head's centre,
so the undeformed layout already looks like the face when seen from the front.
"""
import numpy as np

# Quad counts of the layout (right half).
BRIDGE_ROWS = 6      # U to L, along the inner eyelid
BRIDGE_COLUMNS = 5   # inner eyelid to the midline
U_RING, L_RING = 4, 3  # rings from the eyelid out to each pole
FAN_COLUMNS = 13     # eyelid columns from U around the outside to C
CHEEK_COLUMNS = 5    # eyelid columns from L to C
N_COLUMN = 2         # N lies on this column, counted from L
EYE_RINGS = 17       # from the eyelid to the grid at the back
C_RING = 5           # ring that passes through C and is the outermost mouth loop
MOUTH_RINGS = 6      # from that loop to the lips
N_RING = 2           # mouth loop that passes through N
NOSE_WIDTH = 3       # columns from N to the midline, below the nose (fixed layout)
SIDE_ROWS = 3        # C to J
CHIN_COLUMNS = 5     # J to the midline
BACK_HALF_WIDTH = 5
BACK_HEIGHT = 9
EYELID = BRIDGE_ROWS + FAN_COLUMNS + CHEEK_COLUMNS
LIP = NOSE_WIDTH + (CHEEK_COLUMNS - N_COLUMN) + SIDE_ROWS + CHIN_COLUMNS  # half

# Openings and poles, on the plane z = 1.
EYE_CENTER, EYE_HALF = np.array([0.64, -0.42]), np.array([0.34, 0.125])
MOUTH_CENTER, MOUTH_HALF = np.array([0, -0.93]), np.array([0.16, 0.010])
U_TURN = 1 / 3  # where the column from U meets the eyelid; see eyelid_point
# Distance of the first loops from the edge of the opening (mouth: above,
# at the corner, below).
EYE_LOOPS = [0, 0.03, 0.065, 0.105]
MOUTH_LOOPS = [(0, 0, 0), (0.027, 0.024, 0.045), (0.056, 0.05, 0.10)]
FAN_LOOP_STIFFNESS = 0.4
POLES = {
    "U": (0.21, 0.02, 1), "L": (0.20, -0.59, 1), "N": (0.11, -0.79, 1),
    "C": (0.46, -0.97, 1), "J": (0.42, -1.52, 1), "T": (0.028, -0.71, 1),
}

# Height of the midline vertices, in degrees above the horizontal.
MIDLINE_BRIDGE = [1, -3.5, -8, -12.5, -17, -21.5, -25]         # level with U to level with L
MIDLINE_NOSE = [-25, -26.6, -28.2, -29.7, -31.1, -32.5, -34, -35.3, -36.5, -37.7]
MIDLINE_CHIN = [-54.8, -52.7, -50.7, -48.7]  # chin up to the lower lip, see _layout
MIDLINE_THROAT = [-54.8, -57.8, -63, -69, -77, -86, -97, -109, -122, -135]
NOSE_TIP = -34  # must be one of MIDLINE_NOSE


def _mouth_degrees(index):
    x, y, z = lip_point(index)
    return np.degrees(np.arctan2(y, z))


def unit(p):
    p = np.asarray(p, float)
    return p / np.linalg.norm(p, axis=-1, keepdims=True)


def midline_point(degrees):
    a = np.radians(degrees)
    return np.stack([np.zeros_like(a), np.sin(a), np.cos(a)], axis=-1)


def _ellipse_point(center, half, cos, sin, offset):
    """Point on an ellipse, moved outwards along its normal by `offset`."""
    direction = np.array([cos, sin])
    normal = direction / half
    x, y = center + half * direction + offset * normal / np.linalg.norm(normal)
    return unit((x, y, 1))


def eyelid_point(turn, offset=0.0):
    """0 = outer corner, 1/4 = top, 1/2 = inner corner, 3/4 = bottom."""
    angle = 2 * np.pi * turn
    return _ellipse_point(EYE_CENTER, EYE_HALF, np.cos(angle), np.sin(angle), offset)


def lip_point(index, offset=0.0):
    """0 = middle of the upper lip, LIP / 2 = corner, LIP = middle of the lower."""
    t = index / LIP
    across = (np.sin(np.pi * min(t, 1 - t)) + min(2 * t, 2 - 2 * t)) / 2
    return _ellipse_point(MOUTH_CENTER, MOUTH_HALF, across, np.cos(np.pi * t), offset)


def _layout():
    """Right half as (grids of vertex ids, {vertex id: fixed position}, ids on the
    midline, the (top, side, bottom) of the quad that straddles the midline, the
    triangle above the nose tip).

    Grids that touch share ids. Axis 0 runs along the opening and axis 1 away
    from the eye or towards the mouth, unless noted.
    """
    count = 0
    parent = []

    def grid(columns, rows):
        nonlocal count
        ids = np.arange(count, count + (columns + 1) * (rows + 1))
        count += len(ids)
        parent.extend(ids)
        return ids.reshape(columns + 1, rows + 1)

    def find(i):
        while parent[i] != i:
            i = parent[i]
        return i

    def weld(a, b):
        assert len(a) == len(b)
        for i, j in zip(a, b):
            parent[find(i)] = find(j)

    nose_top = BRIDGE_COLUMNS - L_RING  # columns from L to the midline
    over_nose = N_COLUMN + nose_top     # columns from N to the midline, above the nose
    j_ring = C_RING + SIDE_ROWS

    bridge = grid(BRIDGE_ROWS, BRIDGE_COLUMNS)
    forehead = grid(BRIDGE_COLUMNS - U_RING, EYE_RINGS - U_RING)
    fan = grid(FAN_COLUMNS, EYE_RINGS)
    under_eye = grid(CHEEK_COLUMNS, C_RING)            # from L to C
    nose_bridge = grid(nose_top, C_RING - L_RING)
    cheek = grid(CHEEK_COLUMNS - N_COLUMN, MOUTH_RINGS)  # from C to N
    nose = grid(over_nose, N_RING)                     # from N to the midline
    arch = grid(over_nose, 1)                          # loop over the nose tip
    nostril = grid(over_nose - 2, 1)                   # upwards, from the nose base to T
    nose_tip = grid(over_nose - 2, 1)                  # upwards, to the edge between the Ts
    above_tip = grid(1, 1)
    upper_lip = grid(NOSE_WIDTH, MOUTH_RINGS - N_RING)
    mouth_side = grid(SIDE_ROWS, MOUTH_RINGS)          # from C to J
    chin = grid(CHIN_COLUMNS, MOUTH_RINGS)             # from J to the midline
    throat = grid(CHIN_COLUMNS, EYE_RINGS - j_ring)
    back = grid(BACK_HALF_WIDTH, BACK_HEIGHT)

    weld(fan[0, :U_RING + 1], bridge[0, :U_RING + 1])
    weld(forehead[0], fan[0, U_RING:])
    weld(forehead[:, 0], bridge[0, U_RING:])
    weld(under_eye[0, :L_RING + 1], bridge[-1, :L_RING + 1])
    weld(under_eye[-1], fan[-1, :C_RING + 1])
    weld(nose_bridge[0], under_eye[0, L_RING:])
    weld(nose_bridge[:, 0], bridge[-1, L_RING:])
    weld(cheek[::-1, 0], under_eye[N_COLUMN:, -1])
    weld(nose[0], cheek[-1, :N_RING + 1])
    weld(nose[:N_COLUMN + 1, 0], under_eye[N_COLUMN::-1, -1])
    weld(nose[N_COLUMN:, 0], nose_bridge[:, -1])
    weld(arch[:, 0], nose[:, -1])
    weld(nostril[:, 0], arch[:-2, 1])
    weld(nose_tip[:, 0], nostril[:, 1])
    weld(above_tip[:, 0], arch[-3:-1, 1])
    weld(above_tip[:1, 1], nose_tip[-1, :1])
    weld(upper_lip[0], cheek[-1, N_RING:])
    weld(upper_lip[:2, 0], arch[0])
    weld(upper_lip[1:3, 0], nostril[0])
    weld(upper_lip[2:, 0], nose_tip[0])
    weld(mouth_side[0], cheek[0])
    weld(mouth_side[:, 0], fan[-1, C_RING:j_ring + 1])
    weld(chin[0], mouth_side[-1])
    weld(throat[:, 0], chin[:, 0])
    weld(throat[0], fan[-1, j_ring:])
    loop = np.concatenate([forehead[::-1, -1], fan[1:, -1], throat[1:, -1]])
    weld(loop, np.concatenate([back[:, 0], back[-1, 1:], back[-2::-1, -1]]))

    grids = [bridge, forehead, fan, under_eye, nose_bridge, cheek, nose, arch,
             nostril, nose_tip, above_tip, upper_lip, mouth_side, chin, throat, back]
    root = np.array([find(i) for i in range(count)])
    grids = [root[g] for g in grids]
    (bridge, forehead, fan, under_eye, nose_bridge, cheek, nose, arch,
     nostril, nose_tip, above_tip, upper_lip, mouth_side, chin, throat, back) = grids

    fixed = {}

    def fix(ids, points):
        fixed.update(zip(np.ravel(ids).tolist(), np.reshape(points, (-1, 3))))

    x, y = np.meshgrid(np.linspace(0, 1, BACK_HALF_WIDTH + 1),
                       np.linspace(1, -1, BACK_HEIGHT + 1), indexing="ij")
    fix(back, unit(np.stack([x, y, -np.ones_like(x)], axis=-1)))
    nose_midline = np.concatenate([nose_bridge[-1], nose[-1, 1:], arch[-1, 1:],
                                   above_tip[-1:, 1], nose_tip[::-1, 1]])
    # Between the nose and the mouth, and up to the lower lip, the vertices are
    # spaced evenly; fairing.py moves them to their final places.
    upper_lip_degrees = np.linspace(MIDLINE_NOSE[-1], _mouth_degrees(0), upper_lip.shape[1])
    lower_lip_degrees = np.linspace(MIDLINE_CHIN[-1], _mouth_degrees(LIP), chin.shape[1] - 3)
    chin_degrees = MIDLINE_CHIN[:-1] + lower_lip_degrees.tolist()
    for ids, degrees in ((bridge[:, -1], MIDLINE_BRIDGE), (nose_midline, MIDLINE_NOSE),
                         (upper_lip[-1], upper_lip_degrees), (chin[-1], chin_degrees),
                         (throat[-1], MIDLINE_THROAT)):
        assert len(ids) == len(degrees)
        fix(ids, midline_point(degrees))
    # The openings and the first loops around them. Left to _relax, the loops
    # would shrink across the sharp corners and fold.
    for ring, offset in enumerate(EYE_LOOPS):
        ids = np.concatenate([bridge[:-1, ring], under_eye[:-1, ring], fan[:0:-1, ring]])
        fix(ids, [eyelid_point(U_TURN + i / EYELID, offset) for i in range(EYELID)])
    for ring, offsets in enumerate(MOUTH_LOOPS):
        row = MOUTH_RINGS - ring
        ids = np.concatenate([upper_lip[-2::-1, row - N_RING], cheek[-2::-1, row],
                              mouth_side[1:, row], chin[1:-1, row]])
        fix(ids, [lip_point(i, np.interp(i, [0, LIP / 2, LIP], offsets)) for i in range(1, LIP)])
    for name, vertex in (("U", bridge[0, U_RING]), ("L", bridge[-1, L_RING]), ("N", arch[0, 0]),
                         ("C", fan[-1, C_RING]), ("J", chin[0, 0]), ("T", nostril[-1, 1])):
        fix(vertex, unit(POLES[name]))

    midline = np.unique(np.concatenate([list(fixed), forehead[-1]]).astype(int))
    midline = [i for i in midline if i in forehead[-1] or fixed[i][0] == 0]
    # One quad straddles the midline below the nose tip, and one triangle on each
    # side joins the tip to the arch above.
    tip = above_tip[-1, 1]
    diamond = (tip, nose_tip[-1, 0], nose_tip[-1, 1])
    triangle = (arch[-1, 1], arch[-2, 1], tip)
    return grids, fixed, midline, diamond, triangle


def face_edges(faces):
    """Unique edges, and how many faces use each one."""
    pairs = [(min(a, b), max(a, b)) for f in faces for a, b in zip(f, f[1:] + f[:1])]
    return np.unique(pairs, axis=0, return_counts=True)


def _relax(v, edges, stiffness, fixed, steps):
    """Even out the quads by moving free vertices towards their neighbours.
    Stiffer edges end up shorter."""
    k = stiffness[:, None]
    weight = np.bincount(edges.ravel(), np.repeat(stiffness, 2), len(v))[:, None]
    for _ in range(steps):
        total = np.zeros_like(v)
        np.add.at(total, edges[:, 0], k * v[edges[:, 1]])
        np.add.at(total, edges[:, 1], k * v[edges[:, 0]])
        v = np.where(fixed[:, None], v, unit(0.5 * v + 0.5 * total / weight))
    return v


def _fan_stiffness(fan, first_ring=0):
    """Stiffness of the edges in a grid of columns leaving the eye, as {(id, id): value}, smaller id first.

    The columns are stiff, so that they leave the eye as straight rays instead
    of being pulled across its corner, and loosen outwards, so that the loops
    are narrow near the eye and wide on the skull.
    """
    values = {}
    for s in range(fan.shape[0]):
        for ring in range(fan.shape[1] - 1):
            width = min(1.0, 0.3 + 0.1 * max(first_ring + ring - 2, 0))
            values[tuple(sorted((fan[s, ring], fan[s, ring + 1])))] = 1 / width
    for ring in range(fan.shape[1]):
        for s in range(fan.shape[0] - 1):
            values[tuple(sorted((fan[s, ring], fan[s + 1, ring])))] = FAN_LOOP_STIFFNESS
    return values


def base_mesh():
    """Undeformed head as (vertices, faces), where each face is a list of vertex ids."""
    grids, fixed, midline, (top, side, bottom), triangle = _layout()
    right = np.vstack([
        np.stack([g[:-1, :-1], g[1:, :-1], g[1:, 1:], g[:-1, 1:]], -1).reshape(-1, 4)
        for g in grids])
    n = right.max() + 1
    right = right.tolist() + [list(triangle)]

    # Mirror, sharing the midline, then drop ids that welding left unused.
    mirror = np.arange(n) + n
    mirror[midline] = midline
    faces = right + [mirror[f].tolist() for f in right] + [[top, side, bottom, mirror[side]]]
    used = np.unique(np.concatenate(faces))
    new_id = {old: new for new, old in enumerate(used.tolist())}
    faces = [[new_id[i] for i in f] for f in faces]

    v = np.zeros((len(used), 3))
    is_fixed = np.zeros(len(used), bool)
    for i, vertex in enumerate(used):
        source = vertex % n
        if source in fixed:
            v[i] = fixed[source] * ((-1 if vertex >= n else 1), 1, 1)
            is_fixed[i] = True

    # Start every free vertex at the average of its neighbours, then even out.
    edges, _ = face_edges(faces)
    fan = {}
    for grid, first_ring in ((1, U_RING), (2, 0), (-2, C_RING + SIDE_ROWS)):
        fan.update(_fan_stiffness(grids[grid], first_ring))
    stiffness = np.array([fan.get(tuple(sorted(e)), 1.0) for e in (used[edges] % n).tolist()])
    laplacian = np.zeros((len(v), len(v)))
    laplacian[edges[:, 0], edges[:, 1]] = laplacian[edges[:, 1], edges[:, 0]] = -stiffness
    np.fill_diagonal(laplacian, -laplacian.sum(axis=1))
    free = ~is_fixed
    v[free] = unit(np.linalg.solve(
        laplacian[np.ix_(free, free)],
        -np.einsum("ij,jk->ik", laplacian[np.ix_(free, is_fixed)], v[is_fixed])))
    v = _relax(v, edges, stiffness, is_fixed, 60)

    # Wind every grid so that its normals point out of the sphere.
    def outwardness(f):
        p = v[f]
        return np.cross(p, np.roll(p, -1, axis=0)).sum(axis=0) @ p.mean(axis=0)

    sizes = [(g.shape[0] - 1) * (g.shape[1] - 1) for g in grids] + [1]
    start, wound = 0, []
    for size in sizes + sizes + [1]:
        part = faces[start:start + size]
        inward = sum(outwardness(f) for f in part) < 0
        wound += [f[::-1] for f in part] if inward else part
        start += size
    return v, wound


def subdivide(v, faces):
    """Split every face into one quad per corner, keeping the openings smoothly
    curved."""
    edges, uses = face_edges(faces)
    midpoints = v[edges].mean(axis=1)
    neighbours = {}
    for a, b in edges[uses == 1].tolist():
        neighbours.setdefault(a, []).append(b)
        neighbours.setdefault(b, []).append(a)
    for i in np.flatnonzero(uses == 1):
        a, b = edges[i].tolist()
        before, = set(neighbours[a]) - {b}
        after, = set(neighbours[b]) - {a}
        midpoints[i] = (9 * (v[a] + v[b]) - v[before] - v[after]) / 16

    lookup = {tuple(e): len(v) + i for i, e in enumerate(edges.tolist())}
    first_center = len(v) + len(edges)
    quads = []
    for center, f in enumerate(faces, first_center):
        mid = [lookup[min(a, b), max(a, b)] for a, b in zip(f, f[1:] + f[:1])]
        quads += [[f[i], mid[i], center, mid[i - 1]] for i in range(len(f))]
    vertices = unit(np.vstack([v, midpoints, [v[f].mean(axis=0) for f in faces]]))

    edges, uses = face_edges(quads)
    fixed = np.zeros(len(vertices), bool)
    fixed[edges[uses == 1]] = True
    return _relax(vertices, edges, np.ones(len(edges)), fixed, 3), quads
