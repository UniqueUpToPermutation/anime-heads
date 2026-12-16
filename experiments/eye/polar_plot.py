"""The model's skin round the right eye in polar coordinates from the eye's
centre. Writes out/polar_plot.png: two panels, angle across and distance up
(in degrees, then scaled so the opening's edge is at 1). Colour: px out from
the head sphere, white lines every 2 px."""
import numpy as np
from PIL import Image, ImageDraw
from scipy.interpolate import griddata
from scipy.spatial import cKDTree

import eye_skin

W, H = 900, 380


def panel(s, radial, rmax, label, ticks, edge_line):
    deg = np.degrees(s.th)
    near = radial <= rmax * 1.05
    keep, out = near & s.kept, near & ~s.kept
    wrap = lambda a: np.r_[a, a - 360, a + 360]
    a, b, v = wrap(deg[keep]), np.tile(radial[keep], 3), np.tile(s.h[keep], 3)
    gx, gy = np.meshgrid(np.linspace(-180, 180, W), np.linspace(rmax, 0, H))
    k = 360 / rmax  # make both axes count the same in the interpolation
    grid = np.c_[gx.ravel(), (gy * k).ravel()]
    img = griddata((a, b * k), v, (gx, gy * k), method="linear")
    opening = gy < edge_line(np.radians(gx))
    dn = cKDTree(np.c_[wrap(deg[out]), np.tile(radial[out], 3) * k]).query(grid)[0].reshape(gx.shape)
    dk = cKDTree(np.c_[a, b * k]).query(grid)[0].reshape(gx.shape)
    left_out = dn < dk
    img[opening | left_out] = np.nan
    lo, hi = np.nanpercentile(img, 1), np.nanpercentile(img, 99)
    rgb = eye_skin.colormap(np.nan_to_num((img - lo) / (hi - lo)))
    rgb[np.isnan(img)] = 225
    rgb[left_out & ~opening] = 200
    band = np.floor(np.nan_to_num(img, nan=-99) / 2)
    iso = (np.diff(band, axis=0, prepend=band[:1]) != 0) | (np.diff(band, axis=1, prepend=band[:, :1]) != 0)
    rgb[iso & ~np.isnan(img)] = 255

    L, T = 60, 34
    font, small = eye_skin.font(17), eye_skin.font(14)
    im = Image.new("RGB", (W + L + 20, H + T + 60), "white")
    im.paste(Image.fromarray(rgb), (L, T))
    d = ImageDraw.Draw(im)
    d.text((L, 6), label, fill="black", font=font)
    for ang, name in ((-180, "nose"), (-90, "down (cheek)"), (0, "temple"), (90, "up (brow)"), (180, "nose")):
        X = L + (ang + 180) / 360 * (W - 1)
        d.line([(X, T + H), (X, T + H + 6)], fill="black")
        d.text((X - 20, T + H + 8), "%d" % ang, fill="black", font=small)
        d.text((X - 30, T + H + 24), name, fill="black", font=small)
    for t in ticks:
        Y = T + (rmax - t) / rmax * (H - 1)
        d.line([(L - 6, Y), (L, Y)], fill="black")
        d.text((8, Y - 8), "%g" % t, fill="black", font=small)
    ys, xs = np.nonzero(left_out & ~opening)
    if len(xs):
        d.text((L + int(np.median(xs)) - 40, T + int(np.median(ys))), "nose and lips (left out)", fill=(90, 90, 90), font=font)
    xs = np.linspace(-np.pi, np.pi, 400)
    d.line([(L + (np.degrees(x) + 180) / 360 * (W - 1), T + (rmax - y) / rmax * (H - 1)) for x, y in zip(xs, edge_line(xs))],
           fill=(255, 60, 60), width=2)
    for i in range(200):
        d.line([(L + W - 220 + i, T + H + 44), (L + W - 220 + i, T + H + 54)], fill=tuple(eye_skin.colormap(np.array(i / 199)).tolist()))
    d.text((L + W - 290, T + H + 40), "%.0f px" % lo, fill="black", font=small)
    d.text((L + W - 15, T + H + 40), "%.0f px" % hi, fill="black", font=small)
    return im


def main():
    s = eye_skin.load()
    a = panel(s, s.rho, 36, "Model skin round the right eye: angle (across) x distance from the eye centre in degrees (up). Red: the opening's edge.",
              (0, 6, 12, 18, 24, 30, 36), s.edge_at)
    b = panel(s, s.rho_n, 4.0, "The same, distance scaled to the opening's edge (1 = the edge).", (1, 2, 3, 4), np.ones_like)
    out = Image.new("RGB", (a.width, a.height + b.height + 40), "white")
    out.paste(a, (0, 0))
    out.paste(b, (0, a.height))
    ImageDraw.Draw(out).text((10, a.height + b.height + 10), "Colour: how far the skin stands out from the head sphere (px). "
                             "White lines every 2 px. Light grey: the eye opening.", fill="black", font=eye_skin.font(17))
    eye_skin.OUT.mkdir(exist_ok=True)
    out.save(eye_skin.OUT / "polar_plot.png")
    print("wrote", eye_skin.OUT / "polar_plot.png")


if __name__ == "__main__":
    main()
