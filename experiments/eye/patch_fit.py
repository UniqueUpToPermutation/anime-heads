"""Smooth patches fitted to the skin round the eye: how close each kind gets
for how many numbers. Writes out/patch_errors.png (where the error is).

  polar, plain   r = f(distance from the eye's centre, angle)
  polar, scaled  the same, distance divided by the opening's edge distance
  grid           r = f(longitude, latitude)

Distance: a cubic B-spline; angle: a Fourier series; grid: cubic B-splines
in both. All on the same skin (eye_skin.load().region).
"""
import numpy as np
from PIL import Image, ImageDraw
from scipy.interpolate import BSpline

import eye_skin

SMOOTH = 1e-5  # weight of the curvature penalty


def bspline(x, lo, hi, n, k=3):
    t = np.r_[[lo] * k, np.linspace(lo, hi, n - k + 1), [hi] * k]
    return BSpline.design_matrix(np.clip(x, lo, hi - 1e-9), t, k).toarray()


def solve(A, y, penalty):
    G = np.einsum("pa,pb->ab", A, A) + SMOOTH * len(y) * penalty
    c = np.linalg.solve(G, np.einsum("pa,p->a", A, y))
    return np.einsum("pa,a->p", A, c)


def polar_fit(radial, th, y, lo, hi, K, M):
    A = np.einsum("pk,pm->pkm", bspline(radial, lo, hi, K), eye_skin.fourier(th, M)).reshape(len(y), -1)
    D = np.diff(np.eye(K), 2, axis=0)
    order = np.r_[0, np.repeat(np.arange(1, M + 1), 2)]
    penalty = np.kron(np.einsum("ra,rb->ab", D, D), np.eye(2 * M + 1)) + np.kron(np.eye(K), np.diag(order ** 4) * 1e-3)
    return solve(A, y, penalty)


def grid_fit(lon, lat, y, n):
    A = np.einsum("pi,pj->pij", bspline(lon, lon.min(), lon.max(), n), bspline(lat, lat.min(), lat.max(), n)).reshape(len(y), -1)
    D = np.diff(np.eye(n), 2, axis=0)
    L = np.vstack([np.kron(D, np.eye(n)), np.kron(np.eye(n), D)])
    return solve(A, y, np.einsum("ra,rb->ab", L, L))


def error_map(x, y, e, title, half=36, cell=1.0, zoom=8, full=2.0):
    n = int(2 * half / cell)
    im = Image.new("RGB", (n * zoom, n * zoom + 26), (235, 235, 235))
    d = ImageDraw.Draw(im)
    d.text((4, 3), title, fill="black", font=eye_skin.font(18))
    ix = ((x + half) / cell).astype(int).clip(0, n - 1)
    iy = ((half - y) / cell).astype(int).clip(0, n - 1)
    total, count = np.zeros((n, n)), np.zeros((n, n))
    np.add.at(total, (iy, ix), e)
    np.add.at(count, (iy, ix), 1)
    mean = np.where(count > 0, total / np.maximum(count, 1), np.nan)
    rgb = eye_skin.signed_colors(mean / full)
    rgb[count == 0] = 235
    im.paste(Image.fromarray(np.kron(rgb, np.ones((zoom, zoom, 1), np.uint8))), (0, 26))
    return im


def main():
    s = eye_skin.load()
    m = s.region
    y = s.r[m]
    print("skin samples in the region:", m.sum())
    print("patch           size      numbers  rms px  95% px  max px")
    errors = {}
    for name, radial, lo, hi in (("polar, plain", s.rho[m], s.rho[m].min(), s.rho[m].max()),
                                 ("polar, scaled", s.rho_n[m], 0.97, eye_skin.OUTER)):
        for K, M in ((4, 3), (5, 4), (6, 6), (8, 8), (10, 10), (12, 12)):
            e = (polar_fit(radial, s.th[m], y, lo, hi, K, M) - y) * s.PX
            errors[(name, K, M)] = e
            print("%-14s  %2d x %-2d   %5d   %5.2f   %5.2f   %5.2f" % (name, K, 2 * M + 1, K * (2 * M + 1),
                  np.sqrt((e ** 2).mean()), np.percentile(np.abs(e), 95), np.abs(e).max()))
    for n in (5, 6, 8, 10, 12, 16):
        e = (grid_fit(s.lon[m], s.lat[m], y, n) - y) * s.PX
        errors[("grid", n, n)] = e
        print("%-14s  %2d x %-2d   %5d   %5.2f   %5.2f   %5.2f" % ("grid", n, n, n * n,
              np.sqrt((e ** 2).mean()), np.percentile(np.abs(e), 95), np.abs(e).max()))
    x, yy = s.u[m], s.v[m]
    panels = [error_map(x, yy, errors[("grid", 8, 8)], "grid 8 x 8 (64 numbers)"),
              error_map(x, yy, errors[("polar, plain", 5, 4)], "polar 5 x 9 (45 numbers)"),
              error_map(x, yy, errors[("polar, scaled", 6, 6)], "polar, scaled to the edge, 6 x 13 (78)")]
    w, h = panels[0].size
    out = Image.new("RGB", (3 * w + 20, h + 40), "white")
    for k, p in enumerate(panels):
        out.paste(p, (k * (w + 10), 0))
    ImageDraw.Draw(out).text((4, h + 8), "Mean error per 1-degree cell round the eye centre. Red: patch in front of the skin, "
                             "blue: behind; full colour = 2 px. Right = temple, up = brow.", fill="black", font=eye_skin.font(18))
    eye_skin.OUT.mkdir(exist_ok=True)
    out.save(eye_skin.OUT / "patch_errors.png")
    print("wrote", eye_skin.OUT / "patch_errors.png")


if __name__ == "__main__":
    main()
