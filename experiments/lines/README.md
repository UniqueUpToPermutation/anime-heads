# Feature lines on the reference

`head_lines.py` (in the project root) finds feature lines on the age 16 model's skin, made of its own
edges: nose to brow, brow to back of head, nose to top lip, bottom lip to
chin, chin to neck (pieces of the centre line), chin to ear (the jaw) and
the eye opening. Landmarks are found from the shape; override any of them
by vertex number in `LANDMARKS`.

    .venv/bin/python head_lines.py                # view in Polyscope
    .venv/bin/python head_lines.py --screenshots  # pictures to out/
    .venv/bin/python head_lines.py --numbers      # show vertex numbers

Results go to `out/lines.json` (points with head radius 1, as in the face
viewer), which git ignores.

## Drawing the centre-line profile

    .venv/bin/python experiments/lines/fill.py sphere --age 4 --profile

opens the rebuilt head in Polyscope and a drawing page in the browser: the
centre-line profile as Bezier curves over a side picture of the reference.
Black points are tied to landmarks (back of neck, brow, nose tip, lips, chin,
front of neck); white points are free. Every edit is saved to `profile.json` (project root)
and the viewer rebuilds the head with the centre-line vertices on the
drawing. "Reset to the reference" refits the drawing to the reference.

`profile_editor.py` (project root) on its own serves just the drawing page.

The face viewer, `main.py`, now builds the head this way (`head_fill.py`), with
the centre line from the drawing; `fill.py` here keeps the comparisons (plain,
template, the point search).
