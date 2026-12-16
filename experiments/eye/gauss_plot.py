"""Draws a fit from gauss_fit.py: the model's skin with the bumps on it, and
the leftover error, in the fit's own chart. Writes out/gauss_<chart>_<N>.png.

  python gauss_plot.py [flat|polar] [number of bumps, default 6]
"""
import sys

import numpy as np
from PIL import Image, ImageDraw
from scipy.interpolate import griddata
from scipy.spatial import cKDTree

import eye_skin
from gauss_fit import CHARTS, bumps, surface

NEAR_PX = 6  # panel px without a sample nearer than this are left grey

VIEWS = {  # across, up: range, panel size (px)
    "flat": dict(a=(-37, 37), b=(-37, 37), size=(520, 520),
                 note="Chart centred on the eye, degrees: right = temple, up = brow, left = nose. "
                      "Grey middle: the eye opening; grey left: nose and lips."),
    "polar": dict(a=(-180, 180), b=(0.97, 5.0), size=(900, 380),
                  note="Angle round the eye centre across (0 = temple, 90 = up, -90 = down, +-180 = nose); "
                       "distance up, 1 = the opening's edge. Grey: nose and lips, or out of range."),
}


def main():
    name = sys.argv[1] if len(sys.argv) > 1 else "flat"
    K = int(sys.argv[2]) if len(sys.argv) > 2 else 6
    chart, view = CHARTS[name], VIEWS[name]
    path = eye_skin.OUT / ("gauss_fit_%s.npz" % name)
    if not path.exists() or "p%d" % K not in np.load(path):
        sys.exit("no %s fit with %d bumps: run gauss_fit.py %s first" % (name, K, name))
    p = np.load(path)["p%d" % K]
    s = eye_skin.load()
    m = (s.rho_n >= 0.97) & s.kept
    a, b = chart.coords(s, m)
    h = s.h[m]
    e = surface(chart, p, a, b) - h

    W, H = view["size"]
    (a0, a1), (b0, b1) = view["a"], view["b"]
    sub = np.random.default_rng(1).choice(len(a), min(60000, len(a)), replace=False)
    sa, sb = a[sub], b[sub]
    if name == "polar":  # angles wrap round
        sa, sb, sub = np.r_[sa, sa - 360, sa + 360], np.tile(sb, 3), np.tile(sub, 3)
    ka, kb = W / (a1 - a0), H / (b1 - b0)  # chart units to panel px
    gx, gy = np.meshgrid(np.linspace(a0, a1, W), np.linspace(b1, b0, H))
    far = cKDTree(np.c_[sa * ka, sb * kb]).query(np.c_[gx.ravel() * ka, gy.ravel() * kb])[0].reshape(gx.shape) > NEAR_PX

    def grid(values):
        g = griddata((sa * ka, sb * kb), values[sub], (gx * ka, gy * kb), method="linear")
        g[far] = np.nan
        return g

    font, small = eye_skin.font(17), eye_skin.font(14)
    at = lambda x, y: ((x - a0) / (a1 - a0) * (W - 1), 30 + (b1 - y) / (b1 - b0) * (H - 1))

    def panel(rgb, title):
        im = Image.new("RGB", (W, H + 30), "white")
        im.paste(Image.fromarray(rgb), (0, 30))
        ImageDraw.Draw(im).text((4, 5), title, fill="black", font=font)
        return im

    hg = grid(h)
    lo, hi = np.nanpercentile(hg, 1), np.nanpercentile(hg, 99)

    def heights(g):
        rgb = eye_skin.colormap(np.nan_to_num((g - lo) / (hi - lo)))
        band = np.floor(np.nan_to_num(g, nan=-99) / 2)
        iso = (np.diff(band, axis=0, prepend=band[:1]) != 0) | (np.diff(band, axis=1, prepend=band[:, :1]) != 0)
        rgb[iso & ~np.isnan(g)] = 255
        rgb[np.isnan(g)] = 225
        return rgb

    def draw_bumps(im):
        d = ImageDraw.Draw(im)
        for k, g in enumerate(bumps(chart, p)):
            X, Y = chart.outline(g, np.linspace(0, 2 * np.pi, 121))
            col = (255, 60, 60) if g[0] > 0 else (60, 160, 255)
            for sh in ((-360, 0, 360) if name == "polar" else (0,)):
                pts = [at(x + sh, y) for x, y in zip(X, Y)]
                if any(0 <= q[0] < W for q in pts):
                    d.line(pts, fill=(0, 0, 0), width=5)
                    d.line(pts, fill=col, width=3)
                    cx, cy = at(np.mean(X) + sh, np.mean(Y))
                    if 0 <= cx < W:
                        d.text((cx - 5, cy - 10), "%d" % (k + 1), fill="white", font=font, stroke_width=2, stroke_fill="black")
        return im

    fitted = np.where(np.isnan(hg), np.nan, surface(chart, p, gx.ravel(), gy.ravel()).reshape(gx.shape))
    eg = fitted - hg
    err = eye_skin.signed_colors(np.nan_to_num(eg) / 2)
    err[np.isnan(eg)] = 225
    panels = [draw_bumps(panel(heights(hg), "Reference: the model's skin (lines every 2 px)")),
              draw_bumps(panel(heights(fitted), "Approximation: base + %d bumps, same colours and lines" % K)),
              panel(err, "Approximation minus reference: red = in front, blue = behind (2 px = full)")]
    lines = ["%d: %s" % (k + 1, chart.describe(g)) for k, g in enumerate(bumps(chart, p))]

    side = name == "flat"
    if side:
        size = (3 * W + 40, H + 30)
        places = [(0, 0), (W + 20, 0), (2 * W + 40, 0)]
    else:
        size = (W, 3 * (H + 40))
        places = [(0, 0), (0, H + 40), (0, 2 * (H + 40))]
    rows = (len(lines) + 2) // 3
    out = Image.new("RGB", (size[0], size[1] + 70 + 18 * rows), "white")
    for im, at_ in zip(panels, places):
        out.paste(im, at_)
    dd = ImageDraw.Draw(out)
    y = size[1] + 8
    dd.text((4, y), view["note"], fill="black", font=small)
    dd.text((4, y + 20), "Outlines: each bump at one width (red: raises the skin, blue: lowers it). Colour scale %.0f..%.0f px out "
            "from the head sphere. %d numbers; rms %.2f px over %d samples." % (lo, hi, len(p), np.sqrt((e ** 2).mean()), len(e)),
            fill="black", font=small)
    for r in range(rows):
        dd.text((4, y + 40 + 18 * r), ";   ".join(lines[3 * r: 3 * r + 3]), fill="black", font=small)
    path = eye_skin.OUT / ("gauss_fit_%s.npz" % name)
    if not path.exists() or "p%d" % K not in np.load(path):
        sys.exit("no %s fit with %d bumps: run gauss_fit.py %s first" % (name, K, name))
    p = np.load(path)["p%d" % K]
    s = eye_skin.load()
    m = (s.rho_n >= 0.97) & s.kept
    a, b = chart.coords(s, m)
    h = s.h[m]
    e = surface(chart, p, a, b) - h

    W, H = view["size"]
    (a0, a1), (b0, b1) = view["a"], view["b"]
    sub = np.random.default_rng(1).choice(len(a), min(60000, len(a)), replace=False)
    sa, sb = a[sub], b[sub]
    if name == "polar":  # angles wrap round
        sa, sb, sub = np.r_[sa, sa - 360, sa + 360], np.tile(sb, 3), np.tile(sub, 3)
    ka, kb = W / (a1 - a0), H / (b1 - b0)  # chart units to panel px
    gx, gy = np.meshgrid(np.linspace(a0, a1, W), np.linspace(b1, b0, H))
    far = cKDTree(np.c_[sa * ka, sb * kb]).query(np.c_[gx.ravel() * ka, gy.ravel() * kb])[0].reshape(gx.shape) > NEAR_PX

    def grid(values):
        g = griddata((sa * ka, sb * kb), values[sub], (gx * ka, gy * kb), method="linear")
        g[far] = np.nan
        return g

    font, small = eye_skin.font(17), eye_skin.font(14)
    at = lambda x, y: ((x - a0) / (a1 - a0) * (W - 1), 30 + (b1 - y) / (b1 - b0) * (H - 1))

    def panel(rgb, title):
        im = Image.new("RGB", (W, H + 30), "white")
        im.paste(Image.fromarray(rgb), (0, 30))
        ImageDraw.Draw(im).text((4, 5), title, fill="black", font=font)
        return im

    hg = grid(h)
    lo, hi = np.nanpercentile(hg, 1), np.nanpercentile(hg, 99)
    rgb = eye_skin.colormap(np.nan_to_num((hg - lo) / (hi - lo)))
    rgb[np.isnan(hg)] = 225
    band = np.floor(np.nan_to_num(hg, nan=-99) / 2)
    iso = (np.diff(band, axis=0, prepend=band[:1]) != 0) | (np.diff(band, axis=1, prepend=band[:, :1]) != 0)
    rgb[iso & ~np.isnan(hg)] = 255
    top = panel(rgb, "Model skin (lines every 2 px, %.0f..%.0f px) and the %d bumps (%s chart)" % (lo, hi, K, name))
    d = ImageDraw.Draw(top)
    lines = []
    for k, g in enumerate(bumps(chart, p)):
        X, Y = chart.outline(g, np.linspace(0, 2 * np.pi, 121))
        col = (255, 60, 60) if g[0] > 0 else (60, 160, 255)
        shifts = (-360, 0, 360) if name == "polar" else (0,)
        for sh in shifts:
            pts = [at(x + sh, y) for x, y in zip(X, Y)]
            if any(0 <= q[0] < W for q in pts):
                d.line(pts, fill=col, width=3)
                cx, cy = at(np.mean(X) + sh, np.mean(Y))
                if 0 <= cx < W:
                    d.text((cx - 4, cy - 9), "%d" % (k + 1), fill=col, font=font)
        lines.append("%d: %s" % (k + 1, chart.describe(g)))

    eg = grid(e)
    rgb2 = eye_skin.signed_colors(np.nan_to_num(eg) / 2)
    rgb2[np.isnan(eg)] = 225
    bottom = panel(rgb2, "Leftover error: red = fit in front, blue = behind (2 px = full)")

    side = name == "flat"
    size = (2 * W + 20, H + 30) if side else (W, 2 * H + 70)
    rows = (len(lines) + 2) // 3
    out = Image.new("RGB", (size[0], size[1] + 70 + 18 * rows), "white")
    out.paste(top, (0, 0))
    out.paste(bottom, (W + 20, 0) if side else (0, H + 40))
    dd = ImageDraw.Draw(out)
    y = size[1] + 8
    dd.text((4, y), view["note"], fill="black", font=small)
    dd.text((4, y + 20), "Ellipses: each bump at one width (red: raises the skin, blue: lowers it). "
            "%d numbers; rms %.2f px over %d samples." % (len(p), np.sqrt((e ** 2).mean()), len(e)), fill="black", font=small)
    for r in range(rows):
        dd.text((4, y + 40 + 18 * r), ";   ".join(lines[3 * r: 3 * r + 3]), fill="black", font=small)
    path = eye_skin.OUT / ("gauss_%s_%d.png" % (name, K))
    out.save(path)
    print("\n".join(lines))
    print("wrote", path)


if __name__ == "__main__":
    main()
