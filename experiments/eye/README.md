# Eye experiments

Fitting smooth functions to the reference model's skin round the right eye
(the eye itself left out), to find a good way to describe that area.

All scripts use the age 16 model from `references/` (placed on our head
sphere as in the viewer) and write their pictures and results to `out/`,
which git ignores. Run them from the project root with the project's Python:

    .venv/bin/python experiments/eye/<script>.py [arguments]

The first run samples the model, which takes a while, and caches the samples in
`out/skin_samples.npz`; delete that file after changing the sampling.

| Script | What it does |
|---|---|
| `eye_skin.py` | Shared: samples the skin, finds the eye's centre and the opening's edge, and gives every sample its chart coordinates. Also the region the fits use: out to 36 deg from the centre, less toward the nose and lips. |
| `polar_plot.py` | The skin in polar coordinates from the eye's centre: angle against distance, plain and scaled to the opening's edge. |
| `patch_fit.py` | Spline patches (polar plain, polar scaled to the edge, longitude/latitude grid) at several sizes: error table and error maps. |
| `edge_fit.py` | Bezier curves fitted to the opening's edge in polar coordinates. `edge_fit.py` two pieces, ends at the corners; `edge_fit.py 4` four pieces, smooth everywhere; `edge_fit.py 4 sharp` four pieces, sharp at the corners. |
| `gauss_fit.py` | A smooth base plus Gaussian bumps, added one at a time. `gauss_fit.py flat` in degrees from the eye centre; `gauss_fit.py polar` in angle and distance scaled to the edge. A second argument sets the most bumps (default 12). |
| `gauss_plot.py` | Draws a Gaussian fit: `gauss_plot.py polar 6` draws the polar fit with 6 bumps. Run `gauss_fit.py` first. |

Distances are in px of the reference drawing (the head radius is about 77 px).

**Note:** `eye_skin.py` places the skin in the old drawing's frame, using the
control-point rig's files (`reference.py`, `controls.py`, `character.json`).
Those were removed after commit d4d2be6; check that commit out to run these
scripts again.
