"""The skin round the eye as a smooth base plus Gaussian bumps.

Two charts:
  flat   (default) degrees from the eye centre, right = temple, up = brow.
         Base: a quadratic bowl (6 numbers). Bump: height, centre (x, y),
         two widths and a turn (6 numbers).
  polar  angle round the eye centre, and distance scaled to the opening's
         edge (1 = the edge). Base: (1, d, d^2) x (1, cos, sin) (9 numbers).
         Bump: height, angle, distance, width along the edge (degrees of
         angle), width outward (edge distances) -- 5 numbers. The angle
         wraps round, so a bump can sit across the nose side.

Bumps are added one at a time where the leftover error is largest, then all
are refitted together, within limits that keep them real bumps. Fits on 6000
random samples, reports on all of them. Writes out/gauss_fit_<chart>.npz
for gauss_plot.py.

  python gauss_fit.py [flat|polar] [most bumps, default 12]
"""
import sys

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import cKDTree

import eye_skin

FIT_SAMPLES = 6000


class Flat:
    name, base_size, bump_size = "flat", 6, 6
    lo = [-60, -40, -40, np.log(1.0), np.log(1.0), -np.pi]
    hi = [60, 40, 40, np.log(25.0), np.log(25.0), np.pi]

    @staticmethod
    def coords(s, m):
        return s.u[m], s.v[m]

    @staticmethod
    def base(A, B):
        return np.c_[np.ones_like(A), A, B, A * A, A * B, B * B]

    @staticmethod
    def bump(A, B, g):
        a, cx, cy, log_w1, log_w2, turn = g
        c, s = np.cos(turn), np.sin(turn)
        x, y = (A - cx) * c + (B - cy) * s, -(A - cx) * s + (B - cy) * c
        return a * np.exp(-0.5 * ((x / np.exp(log_w1)) ** 2 + (y / np.exp(log_w2)) ** 2))

    @staticmethod
    def start(a, A, B):
        return [a, A, B, np.log(3.0), np.log(3.0), 0.0]

    @staticmethod
    def outline(g, t):
        """One-width ellipse of a bump, in the flat chart."""
        _, cx, cy, l1, l2, turn = g
        x, y = np.exp(l1) * np.cos(t), np.exp(l2) * np.sin(t)
        return cx + x * np.cos(turn) - y * np.sin(turn), cy + x * np.sin(turn) + y * np.cos(turn)

    @staticmethod
    def describe(g):
        a, cx, cy, l1, l2, _ = g
        return "%+.1f px at (%.0f, %.0f), %.1f x %.1f deg" % (a, cx, cy, np.exp(l1), np.exp(l2))


class Polar:
    name, base_size, bump_size = "polar", 9, 5
    lo = [-60, -np.inf, 0.5, np.log(3.0), np.log(0.05)]
    hi = [60, np.inf, 8.0, np.log(120.0), np.log(3.0)]

    @staticmethod
    def coords(s, m):
        return np.degrees(s.th[m]), s.rho_n[m]

    @staticmethod
    def base(A, B):
        t = np.radians(A)
        return np.einsum("pi,pj->pij", np.c_[np.ones_like(B), B, B * B],
                         np.c_[np.ones_like(t), np.cos(t), np.sin(t)]).reshape(len(A), -1)

    @staticmethod
    def bump(A, B, g):
        a, ac, bc, log_wa, log_wb = g
        da = (A - ac + 180) % 360 - 180
        return a * np.exp(-0.5 * ((da / np.exp(log_wa)) ** 2 + ((B - bc) / np.exp(log_wb)) ** 2))

    @staticmethod
    def start(a, A, B):
        return [a, A, B, np.log(20.0), np.log(0.3)]

    @staticmethod
    def outline(g, t):
        """One-width ellipse of a bump, in the polar chart (angle, distance)."""
        _, ac, bc, la, lb = g
        return ac + np.exp(la) * np.cos(t), bc + np.exp(lb) * np.sin(t)

    @staticmethod
    def describe(g):
        a, ac, bc, la, lb = g
        return "%+.1f px at %.0f deg, %.2f out; %.0f deg x %.2f wide" % (a, (ac + 180) % 360 - 180, bc, np.exp(la), np.exp(lb))


CHARTS = {"flat": Flat, "polar": Polar}


def surface(chart, p, A, B):
    out = np.einsum("pk,k->p", chart.base(A, B), p[:chart.base_size])
    for k in range((len(p) - chart.base_size) // chart.bump_size):
        i = chart.base_size + chart.bump_size * k
        out = out + chart.bump(A, B, p[i: i + chart.bump_size])
    return out


def bumps(chart, p):
    return [p[i: i + chart.bump_size] for i in range(chart.base_size, len(p), chart.bump_size)]


def main():
    chart = CHARTS[sys.argv[1] if len(sys.argv) > 1 else "flat"]
    most = int(sys.argv[2]) if len(sys.argv) > 2 else 12
    s = eye_skin.load()
    m = (s.rho_n >= 0.97) & s.kept
    A_all, B_all = chart.coords(s, m)
    H_all = s.h[m]
    pick = np.random.default_rng(0).choice(m.sum(), min(FIT_SAMPLES, m.sum()), replace=False)
    A, B, H = A_all[pick], B_all[pick], H_all[pick]
    neighbours = cKDTree(np.c_[s.u[m][pick], s.v[m][pick]]).query_ball_point(np.c_[s.u[m][pick], s.v[m][pick]], 2.0)
    print("%s chart; skin samples: %d (fitting on %d)" % (chart.name, m.sum(), len(pick)))
    print("bumps  numbers   rms px   95% px   max px")

    p = np.linalg.lstsq(chart.base(A, B), H, rcond=None)[0]
    fits = {}
    for K in range(most + 1):
        if K:
            leftover = surface(chart, p, A, B) - H
            smooth = np.array([leftover[n].mean() for n in neighbours])
            i = np.abs(smooth).argmax()
            p = np.r_[p, chart.start(-smooth[i], A[i], B[i])]
            lo = np.r_[[-np.inf] * chart.base_size, np.tile(chart.lo, K)]
            hi = np.r_[[np.inf] * chart.base_size, np.tile(chart.hi, K)]
            p = least_squares(lambda q: surface(chart, q, A, B) - H, np.clip(p, lo + 1e-9, hi - 1e-9),
                              bounds=(lo, hi), method="trf", max_nfev=3000).x
        e = surface(chart, p, A_all, B_all) - H_all
        fits["p%d" % K] = p.copy()
        print("%5d  %7d   %6.2f   %6.2f   %6.2f" % (K, len(p), np.sqrt((e ** 2).mean()),
                                                  np.percentile(np.abs(e), 95), np.abs(e).max()))
    eye_skin.OUT.mkdir(exist_ok=True)
    path = eye_skin.OUT / ("gauss_fit_%s.npz" % chart.name)
    np.savez(path, **fits)
    print("wrote", path)


if __name__ == "__main__":
    main()
