"""The reference model's skin round its right eye, for the eye experiments.

Loads the model (as the face viewer places it on our head sphere), samples
its skin evenly, and describes every sample in a chart centred on the eye:
angle round the eye's centre and distance from it (degrees on the head
sphere), and how far the skin stands out from the head sphere. Also finds the
eye opening's edge, and the region round the eye that the fits use (the nose
and lips left out). The samples are cached in out/.
"""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = HERE / "out"
sys.path.insert(0, str(ROOT))

MODEL = "age 16"
SPACING = 0.004    # world units between samples (about 0.3 px), whatever the triangle's size
EDGE_BINS = 72     # angle bins for finding the opening's edge
EDGE_TERMS = 6     # Fourier terms of the smoothed edge
OUTER = 3.5        # the patches reach this many times the edge distance


def _sample(parts):
    """Even samples on triangles, with the triangles' normals."""
    P, N = [], []
    for w, f in parts:
        t = w[np.array([(p[0], p[i], p[i + 1]) for p in f for i in range(1, len(p) - 1)])]
        n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
        n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
        longest = np.max([np.linalg.norm(t[:, i] - t[:, (i + 1) % 3], axis=1) for i in range(3)], axis=0)
        steps = np.clip(np.ceil(longest / SPACING).astype(int), 1, 60)
        for k in np.unique(steps):
            m = steps == k
            for i in range(k + 1):
                for j in range(k + 1 - i):
                    a, b = i / k, j / k
                    P.append(t[m, 0] + a * (t[m, 1] - t[m, 0]) + b * (t[m, 2] - t[m, 0]))
                    N.append(n[m])
    return np.vstack(P), np.vstack(N)


def _load_samples():
    cache = OUT / "skin_samples.npz"
    if cache.exists():
        d = np.load(cache)
        return d["P"], d["eyeball"], float(d["PX"])
    import polyscope as ps
    import models
    import reference
    from controls import load_character
    ps.init()
    head, _ = load_character(ROOT / "character.json")
    PX = head.radius * reference.ROW_SCALE  # pixels of the drawing per world unit
    overlay = models.Overlay(MODEL)
    parts = {}
    for w, f, c in overlay.shown_parts():
        parts.setdefault(tuple(c), []).append((w, f))
    P, N = _sample(parts[tuple(models.COLORS["head"])])
    outward = np.einsum("ij,ij->i", N, P / np.linalg.norm(P, axis=1, keepdims=True)) > 0.3  # not the lids' inner rims
    eyeball = np.vstack([w for w, f in parts[tuple(models.COLORS["eye"])]])
    eyeball = eyeball[eyeball[:, 0] > 0]
    OUT.mkdir(exist_ok=True)
    np.savez(cache, P=P[outward], eyeball=eyeball, PX=PX)
    return P[outward], eyeball, PX


def spherical(p):
    """Longitude, latitude (degrees) and distance from the head's centre."""
    r = np.linalg.norm(p, axis=1)
    return np.degrees(np.arctan2(p[:, 0], p[:, 2])), np.degrees(np.arcsin(p[:, 1] / r)), r


def fourier(t, terms):
    return np.column_stack([np.ones_like(t)] + [f(m * t) for m in range(1, terms + 1) for f in (np.cos, np.sin)])


def reach(theta, far=36.0, near=15.5, towards=np.radians(-165), width=np.radians(55)):
    """How far out (degrees) the region reaches at each angle: 36, easing in
    smoothly to 15.5 towards the nose and lips (down and in)."""
    d = np.angle(np.exp(1j * (theta - towards)))
    return far - (far - near) * np.exp(-(d / width) ** 4)


def load(verbose=True):
    """Everything about the skin round the eye, as a namespace:
    P (samples, world), lon, lat, r, h (px out from the head sphere),
    u, v (chart: right = temple, up = brow, degrees), rho, th (polar),
    rho_n (distance / edge distance), kept (not nose or lips), region (what
    the patches fit), c0 (the eye's centre: longitude, latitude),
    edge_at(theta) (the smoothed edge distance), PX (px per world unit)."""
    P, eyeball, PX = _load_samples()
    lon, lat, r = spherical(P)
    elon, elat, _ = spherical(eyeball)
    c0 = np.array([(elon.min() + elon.max()) / 2, (elat.min() + elat.max()) / 2])

    def chart(c):
        return (lon - c[0]) * np.cos(np.radians(c[1])), lat - c[1]

    # The opening's edge: per angle, the nearest skin; then its centre is the eye's centre.
    ang = (np.arange(EDGE_BINS) + 0.5) / EDGE_BINS * 2 * np.pi - np.pi
    for _ in range(3):
        u, v = chart(c0)
        rho, th = np.hypot(u, v), np.arctan2(v, u)
        near = rho < 30
        bins = ((th + np.pi) / (2 * np.pi) * EDGE_BINS).astype(int) % EDGE_BINS
        edge = np.array([rho[near & (bins == b)].min() for b in range(EDGE_BINS)])
        ex, ey = edge * np.cos(ang), edge * np.sin(ang)
        c0 = c0 + np.array([ex.mean() / np.cos(np.radians(c0[1])), ey.mean()])
    u, v = chart(c0)
    rho, th = np.hypot(u, v), np.arctan2(v, u)
    ce = np.linalg.lstsq(fourier(ang, EDGE_TERMS), edge, rcond=None)[0]

    def edge_at(theta):
        theta = np.asarray(theta, float)
        return np.einsum("pm,m->p", fourier(theta.ravel(), EDGE_TERMS), ce).reshape(theta.shape)

    rho_n = rho / edge_at(th)
    kept = rho <= reach(th)
    if verbose:
        print("eye centre: longitude %.1f, latitude %.1f; opening edge %.1f..%.1f deg from it"
              % (c0[0], c0[1], edge.min(), edge.max()))
    return SimpleNamespace(P=P, lon=lon, lat=lat, r=r, h=(r - 1) * PX, u=u, v=v, rho=rho, th=th,
                           rho_n=rho_n, kept=kept, region=(rho_n >= 0.97) & (rho_n <= OUTER) & kept,
                           c0=c0, edge_at=edge_at, PX=PX, DEG_PX=np.pi / 180 * PX)


def edge_samples(skin, bins=360):
    """The opening's edge finely: per 1-degree bin of angle, the nearest skin.
    Returns angles (degrees) and distances (degrees)."""
    deg = np.degrees(skin.th)
    b = np.floor((deg + 180) / 360 * bins).astype(int) % bins
    near = skin.rho < 20
    E = np.full(bins, np.nan)
    for k in range(bins):
        m = near & (b == k)
        if m.any():
            E[k] = skin.rho[m].min()
    A = (np.arange(bins) + 0.5) / bins * 360 - 180
    ok = ~np.isnan(E)
    return A[ok], E[ok]


def colormap(t):
    """Dark blue -> teal -> yellow, for t in 0..1, as uint8 RGB."""
    stops = np.array([[0.18, 0.0, 0.33], [0.13, 0.4, 0.56], [0.13, 0.66, 0.52], [0.55, 0.83, 0.25], [0.99, 0.9, 0.15]])
    t = np.clip(np.nan_to_num(t), 0, 1) * (len(stops) - 1)
    i = np.minimum(t.astype(int), len(stops) - 2)
    f = (t - i)[..., None]
    return (255 * (stops[i] * (1 - f) + stops[i + 1] * f)).astype(np.uint8)


def signed_colors(t):
    """Blue (-1) .. white (0) .. red (+1), as uint8 RGB."""
    t = np.clip(np.nan_to_num(t), -1, 1)
    return np.stack([np.where(t > 0, 255, 255 * (1 + t)), np.where(t > 0, 255 * (1 - t), 255 * (1 + t)),
                     np.where(t > 0, 255 * (1 - t), 255)], -1).astype(np.uint8)


def font(size=17):
    from PIL import ImageFont
    try:
        return ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", size)
    except OSError:
        return ImageFont.load_default()
