"""Rebuild the reference skin between the feature lines, and see how close
it comes. The ears are left as holes (cut along the loop round each ear).

Two ways to fill in the vertices off the lines, both on the reference's own
mesh layout:

  plain      every line vertex keeps its age 16 position; every other vertex
             is placed as smoothly as possible (a biharmonic fill on the
             mesh's graph -- it uses only which vertices are joined)
  sphere     start from the head sphere: another age's layout (--age) pushed
             out onto it, so only the arrangement of its vertices is used;
             move the line vertices onto the age 16 lines and spread that
             movement smoothly over the rest
  template   start from another age's head with the same layout (--age),
             move its line vertices onto the age 16 lines, and spread that
             movement smoothly over the rest (the same fill, on the movement)

  python experiments/lines/fill.py [plain|sphere|template] [--screenshots]

With --drawing the centre line and the outer eye loops are placed on the
drawing (drawing.json) instead of the reference's lines; the drawing page
opens in the browser, and the viewer rebuilds the head whenever the drawing
changes. The distances shown are still from the reference.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spl

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import head_lines as L  # noqa: E402

from head_fill import (POINTS, corresponding, ears, flood, main_piece, mirror_of,  # noqa: E402,F401
                       model, mouth_inside, smooth_fill)
PX = 76.25  # px of the reference drawing per head radius
FULL = 6.0  # px of error shown as full colour

def best_points(skin, keep, values, known, count, mirror, allowed=None):
    """The vertices which, fixed at their true values one after another, cut
    the fill's squared error the most. Fixing a vertex changes the fill
    linearly: the free solution moves by the vertex's column of the inverse
    system, scaled so the vertex lands on its value. So every candidate is
    scored at once from the inverse. Each point is fixed with its mirror."""
    known = known.copy()
    chosen = []
    for _ in range(count):
        idx = np.flatnonzero(keep)
        where = -np.ones(len(skin.V), int)
        where[idx] = np.arange(len(idx))
        rows, cols, vals = [], [], []
        for k, i in enumerate(idx):
            nb = [where[j] for j in skin.adj[i] if keep[j]]
            rows += [k] * (len(nb) + 1)
            cols += [k] + nb
            vals += [1.0] + [-1.0 / len(nb)] * len(nb)
        n = len(idx)
        Lap = sp.csr_matrix((vals, (rows, cols)), shape=(n, n))
        Q = (Lap.T @ Lap).toarray()
        fixed = where[np.flatnonzero(known & keep)]
        free = np.setdiff1d(np.arange(n), fixed)
        G = np.linalg.inv(Q[np.ix_(free, free)])
        with np.errstate(all="ignore"):  # false matmul warnings on macOS
            fill = -G @ (Q[np.ix_(free, fixed)] @ values[idx[fixed]])
        assert np.isfinite(fill).all()
        R = values[idx[free]] - fill  # what the fill still gets wrong, per free vertex
        # Fixing free vertices S adds G[:, S] G[S, S]^-1 R[S] to the fill.
        at = -np.ones(len(skin.V), int)
        at[idx[free]] = np.arange(len(free))
        before = (R ** 2).sum()
        best = None
        for v in range(len(free)):
            vertex = idx[free[v]]
            if skin.V[vertex, 0] < 0 or (allowed is not None and not allowed[vertex]):
                continue
            S = sorted({v, at[mirror[vertex]]})
            after = ((R - G[:, S] @ np.linalg.solve(G[np.ix_(S, S)], R[S])) ** 2).sum()
            if best is None or after < best[2]:
                best = (vertex, before, after)
        chosen.append(best)
        known[best[0]] = known[mirror[best[0]]] = True
    return chosen


def report(skin, X, known, keep, label):
    err = np.linalg.norm(X - skin.V, axis=1) * PX
    V = skin.V
    filled = keep & ~known
    regions = {
        "face (front of the ears)": (V[:, 2] > 0.3) & (V[:, 1] < 0.2),
        "forehead and crown": (V[:, 1] >= 0.2),
        "side and back of the head": (V[:, 2] <= 0.3) & (V[:, 1] < 0.2),
    }
    print(label)
    print("  %-27s %6s %8s %8s %8s" % ("filled-in vertices", "count", "mean px", "95% px", "max px"))
    for name, m in list(regions.items()) + [("all", np.ones(len(V), bool))]:
        e = err[m & filled]
        if len(e):
            print("  %-27s %6d %8.2f %8.2f %8.2f" % (name, len(e), e.mean(), np.percentile(e, 95), e.max()))
    return err


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--points", type=int, default=0, help="sphere mode: also fix the N best single points")
    ap.add_argument("mode", nargs="?", default="template", choices=("plain", "sphere", "template"))
    ap.add_argument("--age", type=int, default=12, help="the template's age (4, 8 or 12)")
    ap.add_argument("--screenshots", action="store_true")
    ap.add_argument("--drawing", action="store_true", help="put the drawn lines on the drawing (drawing.json)")
    args = ap.parse_args()
    skin, lines, marks = L.build()
    mirror = mirror_of(skin)
    known = np.zeros(len(skin.V), bool)
    for l in lines.values():
        known[l] = True
        known[mirror[l]] = True
    for v in POINTS.values():
        known[v] = known[mirror[v]] = True
    ear = ears(skin, lines, mirror)
    main = main_piece(skin)
    inside = mouth_inside(skin, lines)
    keep = ~ear & main & ~inside
    print("vertices: %d; teeth and tongue left out: %d; ears cut out: %d; inside of the mouth cut out: %d;"
          " on the lines: %d; filled in: %d" % (len(skin.V), (~main).sum(), ear.sum(), (inside & main).sum(),
                                                 (known & keep).sum(), (keep & ~known).sum()))

    import drawing as drawn

    def target():
        """Where the line vertices go: the reference, with the drawn lines on
        the drawing when --drawing is given."""
        Y = skin.V.copy()
        if args.drawing:
            for v, p in drawn.place(drawn.load(skin, lines, marks), skin, lines, marks).items():
                Y[v] = p
                Y[mirror[v]] = (-p[0], p[1], p[2])
        return Y

    Y = target()
    extra = np.array([u for v in POINTS.values() for u in (v, mirror[v])], int)  # single points, drawn in blue
    if args.mode == "plain":
        base = np.zeros_like(skin.V)
        X = smooth_fill(skin, keep, Y, known)
        report(skin, X, known, keep, "plain fill:")
    elif args.mode == "sphere":
        other = L.Skin(model(args.age))
        match = corresponding(skin, other)
        S = skin.V.copy()
        S[main] = other.V[match[main]]
        S[main] /= np.linalg.norm(S[main], axis=1, keepdims=True)  # onto the head sphere
        base = S
        report(skin, S, np.zeros(len(S), bool), keep, "the head sphere (age %d's layout on it):" % args.age)
        D = smooth_fill(skin, keep, Y - S, known)
        X = S + D
        report(skin, X, known, keep, "the head sphere bent onto the age 16 lines:")
        if args.points:
            picks = best_points(skin, keep, skin.V - S, known, args.points, mirror)
            for vertex, before, after in picks:
                print("  best point: vertex %d at %s cuts the squared error by %.0f%%"
                      % (vertex, skin.V[vertex].round(2), 100 * (1 - after / before)))
                known[vertex] = known[mirror[vertex]] = True
            extra = np.concatenate([extra, [v for v, _, _ in picks], [mirror[v] for v, _, _ in picks]]).astype(int)
            X = S + smooth_fill(skin, keep, Y - S, known)
            report(skin, X, known, keep, "with those points (and their mirrors) fixed too:")
    else:
        other = L.Skin(model(args.age))
        match = corresponding(skin, other)
        T = skin.V.copy()
        T[main] = other.V[match[main]]
        base = T
        report(skin, T, np.zeros(len(T), bool), keep, "age %d as it is (nothing moved):" % args.age)
        D = smooth_fill(skin, keep, Y - T, known)
        X = T + D
        report(skin, X, known, keep, "age %d bent onto the age 16 lines:" % args.age)
    err = np.linalg.norm(X - skin.V, axis=1) * PX

    import polyscope as ps
    import models
    ps.init()
    ps.set_ground_plane_mode("none")
    ps.set_up_dir("y_up")
    ps.set_front_dir("z_front")
    faces = [f for f in skin.F if keep[f].all()]
    shift = np.array([2.4, 0, 0])
    ref = ps.register_surface_mesh("age 16 (reference)", skin.V - shift / 2, faces)
    ref.set_color(models.COLORS["head"])
    ref.set_edge_width(1.0)
    ref.set_smooth_shade(True)
    rec = ps.register_surface_mesh("rebuilt from the lines", X + shift / 2, faces)
    rec.set_edge_width(1.0)
    rec.set_smooth_shade(True)
    rec.add_scalar_quantity("distance from the reference (px)", err, enabled=True, cmap="reds", vminmax=(0.0, FULL))
    ps.register_point_cloud("line vertices", X[known & keep] + shift / 2, radius=0.004, color=(0.1, 0.1, 0.1))
    if len(extra):
        ps.register_point_cloud("best points", X[extra] + shift / 2, radius=0.012, color=(0.1, 0.4, 1.0))
    if args.screenshots:
        views = {"front": ((0, -0.4, 6.5), (0, -0.4, 0)), "side": ((6.5, -0.4, 0.4), (0, -0.4, 0)),
                 "three-quarter": ((4.5, 0.4, 5.0), (0, -0.5, 0)), "back": ((0, -0.2, -6.5), (0, -0.4, 0))}
        for view, (eye_at, target) in views.items():
            ps.look_at(eye_at, target)
            name = {"plain": "plain", "sphere": "sphere"}.get(args.mode, f"age{args.age}")
            path = L.OUT / f"fill-{name}-{view}.png"
            ps.screenshot(str(path), transparent_bg=False)
            print("wrote", path)
    else:
        if args.drawing:
            import webbrowser
            editor = drawn.Editor(skin, lines, marks)
            url = editor.start()
            print("drawing page:", url)
            webbrowser.open(url)
            seen = [drawn.DRAWING_PATH.stat().st_mtime if drawn.DRAWING_PATH.exists() else None]

            def follow_drawing():
                stamp = drawn.DRAWING_PATH.stat().st_mtime if drawn.DRAWING_PATH.exists() else None
                if stamp == seen[0]:
                    return
                seen[0] = stamp
                try:
                    Xn = base + smooth_fill(skin, keep, target() - base, known)
                except (ValueError, KeyError) as e:
                    print("drawing not used:", e)
                    return
                rec.update_vertex_positions(Xn + shift / 2)
                rec.add_scalar_quantity("distance from the reference (px)", np.linalg.norm(Xn - skin.V, axis=1) * PX,
                                        enabled=True, cmap="reds", vminmax=(0.0, FULL))
                ps.get_point_cloud("line vertices").update_point_positions(Xn[known & keep] + shift / 2)
                if len(extra):
                    ps.get_point_cloud("best points").update_point_positions(Xn[extra] + shift / 2)

            ps.set_user_callback(follow_drawing)
        ps.show()


if __name__ == "__main__":
    main()
