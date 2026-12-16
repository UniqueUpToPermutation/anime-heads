"""Bezier curves fitted to the eye opening's edge, in polar coordinates
(angle, distance from the eye's centre, both in degrees).

  python edge_fit.py          two pieces, ends at the corners (the peaks)
  python edge_fit.py 4        four pieces, smooth everywhere
  python edge_fit.py 4 sharp  four pieces, smooth at the top and bottom of
                              the lids, sharp at the corners

Writes out/edge_fit_<variant>.png.
"""
import sys

import numpy as np
from PIL import ImageDraw, Image

import eye_skin

COLOURS = [(220, 50, 50), (220, 130, 30), (40, 110, 220), (40, 170, 120)]


def bez(c, t):
    t = np.asarray(t)[:, None]
    return (1 - t) ** 3 * c[0] + 3 * (1 - t) ** 2 * t * c[1] + 3 * (1 - t) * t ** 2 * c[2] + t ** 3 * c[3]


def nearest(pts, curves, tt):
    """For each point: which curve, its parameter, and the distance."""
    flat = np.concatenate([bez(c, tt) for c in curves])
    d = ((pts[:, None, :] - flat[None]) ** 2).sum(-1)
    k = d.argmin(1)
    return k // len(tt), tt[k % len(tt)], np.sqrt(d.min(1))


def two_pieces(A, E):
    """Upper and lower lid, each one cubic from corner to corner (the two
    peaks); only the handles are fitted."""
    outer = np.argmax(np.where(np.abs(A) < 90, E, -1))
    inner = np.argmax(np.where(np.abs(A) >= 90, E, -1))
    ao, ai = A[outer], A[inner]
    ai = ai if ai > ao else ai + 360
    aa, ee = np.r_[A, A + 360, A - 360], np.tile(E, 3)

    def piece(a0, a1):
        m = (aa >= a0) & (aa <= a1)
        o = np.argsort(aa[m])
        return np.c_[aa[m][o], ee[m][o]]

    curves, groups = [], []
    for name, pts in (("upper lid", piece(ao, ai)), ("lower lid", piece(ai - 360, ao))):
        p0, p3 = pts[0], pts[-1]
        run = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
        t = run / run[-1]
        for _ in range(30):
            M = np.c_[3 * (1 - t) ** 2 * t, 3 * (1 - t) * t ** 2]
            rhs = pts - np.outer((1 - t) ** 3, p0) - np.outer(t ** 3, p3)
            h = np.linalg.solve(np.einsum("pa,pb->ab", M, M), np.einsum("pa,pk->ak", M, rhs))
            c = np.array([p0, h[0], h[1], p3])
            _, t, err = nearest(pts, [c], np.linspace(0, 1, 2001))
        curves.append(c)
        groups.append((name, err))
    return curves, groups, [curves[0][0], curves[0][3]]


def four_pieces(A, E, sharp):
    """Four cubics through four anchors (outer corner, top, inner corner,
    bottom), all fitted. At a smooth anchor the two handles are equal and
    opposite; at a sharp one (the corners, if asked) each side has its own."""
    def extreme(mask, pick):
        i = np.flatnonzero(mask)[pick(E[mask])]
        return np.array([A[i], E[i]])

    starts = [extreme(np.abs(A) < 60, np.argmax), extreme((A > 30) & (A < 160), np.argmin),
              extreme(np.abs(A) > 120, np.argmax), extreme((A < -30) & (A > -160), np.argmin)]
    for i in range(1, 4):  # unwrap so the anchors' angles increase
        while starts[i][0] <= starts[i - 1][0]:
            starts[i][0] += 360
    anchors = np.array(starts)
    n = 4
    pts = np.c_[np.r_[A, A + 360], np.r_[E, E]]
    pts = pts[(pts[:, 0] >= anchors[0, 0]) & (pts[:, 0] < anchors[0, 0] + 360)]
    pts = pts[np.argsort(pts[:, 0])]

    # unknowns: anchors 0..n-1, out-handles n..2n-1, then in-handles of sharp anchors
    out_h = {i: n + i for i in range(n)}
    in_h, k = {}, 2 * n
    for i in range(n):
        if i in sharp:
            in_h[i], k = k, k + 1
        else:
            in_h[i] = out_h[i]
    nv = k
    turn = np.array([360.0, 0.0])  # the last piece ends at the first anchor, one turn on

    def row(seg, t):
        a, b = seg, (seg + 1) % n
        w = np.zeros(nv)
        w[a] += (1 - t) ** 3 + 3 * (1 - t) ** 2 * t
        w[out_h[a]] += 3 * (1 - t) ** 2 * t
        w[b] += t ** 3 + 3 * (1 - t) * t ** 2
        w[in_h[b]] -= 3 * (1 - t) * t ** 2
        return w

    def control(X, seg):
        a, b = seg, (seg + 1) % n
        Pa, Pb = X[a], X[b] + (turn if b == 0 else 0)
        return np.array([Pa, Pa + X[out_h[a]], Pb - X[in_h[b]], Pb])

    ends = np.r_[anchors[:, 0], anchors[0, 0] + 360]
    seg = np.searchsorted(ends, pts[:, 0], side="right") - 1
    t = (pts[:, 0] - ends[seg]) / (ends[seg + 1] - ends[seg])
    tt = np.linspace(0, 1, 801)
    for _ in range(40):
        M = np.array([row(s, u) for s, u in zip(seg, t)])
        rhs = pts.copy()
        last = seg == n - 1
        rhs[last] -= np.outer(t[last] ** 3 + 3 * (1 - t[last]) * t[last] ** 2, turn)
        X = np.linalg.solve(np.einsum("pa,pb->ab", M, M) + 1e-9 * np.eye(nv), np.einsum("pa,pk->ak", M, rhs))
        curves = [control(X, s) for s in range(n)]
        seg, t, err = nearest(pts, curves, tt)
    upper = (pts[:, 0] >= X[0, 0]) & (pts[:, 0] <= X[2, 0])
    return curves, [("upper lid", err[upper]), ("lower lid", err[~upper])], list(X[:n])


def plot(A, E, curves, anchors, title, path):
    W, H, L, T = 900, 420, 60, 36
    lo, hi = 3.0, 12.0
    font, small = eye_skin.font(17), eye_skin.font(14)
    im = Image.new("RGB", (W + L + 20, H + T + 50), "white")
    d = ImageDraw.Draw(im)
    X = lambda a: L + ((a + 180) % 360) / 360 * W
    Y = lambda r: T + (hi - r) / (hi - lo) * H
    d.text((L, 8), title, fill="black", font=font)
    for r in range(3, 13):
        d.line([(L, Y(r)), (L + W, Y(r))], fill=(235, 235, 235))
        d.text((25, Y(r) - 8), str(r), fill="black", font=small)
    for a, name in ((-180, "nose"), (-90, "down"), (0, "temple"), (90, "up"), (180, "nose")):
        x = L + (a + 180) / 360 * W
        d.line([(x, T), (x, T + H)], fill=(235, 235, 235))
        d.text((x - 18, T + H + 6), "%d %s" % (a, name), fill="black", font=small)
    for a, e in zip(A, E):
        d.ellipse([X(a) - 2, Y(e) - 2, X(a) + 2, Y(e) + 2], fill=(120, 120, 120))
    colours = COLOURS if len(curves) == 4 else [COLOURS[0], COLOURS[2]]
    for c, col in zip(curves, colours):
        line = []
        for a, r in bez(c, np.linspace(0, 1, 300)):
            if line and abs(X(a) - line[-1][0]) > W / 2:
                d.line(line, fill=col, width=3)
                line = []
            line.append((X(a), Y(r)))
        d.line(line, fill=col, width=3)
        for p, q in ((c[0], c[1]), (c[3], c[2])):
            if abs(X(p[0]) - X(q[0])) < W / 2:
                d.line([(X(p[0]), Y(p[1])), (X(q[0]), Y(q[1]))], fill=(0, 0, 0))
            d.rectangle([X(q[0]) - 3, Y(q[1]) - 3, X(q[0]) + 3, Y(q[1]) + 3], outline=(0, 0, 0))
    for p in anchors:
        d.rectangle([X(p[0]) - 5, Y(p[1]) - 5, X(p[0]) + 5, Y(p[1]) + 5], fill=(0, 0, 0))
    d.text((L, T + H + 26), "Dots: the model's edge. Black squares: anchors; small squares: handles.", fill="black", font=small)
    im.save(path)


def main():
    pieces = int(sys.argv[1]) if len(sys.argv) > 1 else 2
    sharp = len(sys.argv) > 2 and sys.argv[2] == "sharp"
    s = eye_skin.load()
    A, E = eye_skin.edge_samples(s)
    if pieces == 2:
        curves, groups, anchors = two_pieces(A, E)
        variant, title = "2", "The eye opening's edge: two Bezier pieces, ends at the corners."
    elif pieces == 4:
        curves, groups, anchors = four_pieces(A, E, {0, 2} if sharp else set())
        variant = "4_sharp" if sharp else "4_smooth"
        title = "The eye opening's edge, 4 Bezier pieces: " + ("smooth at the top and bottom, sharp at the corners."
                                                               if sharp else "smooth everywhere.")
    else:
        sys.exit("pieces: 2 or 4")
    every = np.concatenate([e for _, e in groups])
    for name, e in groups + [("all", every)]:
        print("%-9s rms %.2f px, max %.2f px" % (name, np.sqrt((e ** 2).mean()) * s.DEG_PX, e.max() * s.DEG_PX))
    for i, c in enumerate(curves):
        print("piece %d (angle, distance):" % (i + 1), c.round(2).tolist())
    eye_skin.OUT.mkdir(exist_ok=True)
    path = eye_skin.OUT / ("edge_fit_%s.png" % variant)
    plot(A, E, curves, anchors, title, path)
    print("wrote", path)


if __name__ == "__main__":
    main()
