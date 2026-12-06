# Correcting an imperfect trace

## Inspect the render

Open the source, final PNG, and the review folder's comparison (source on the left, rendered SVG on the right). Compare the same locations on white and dark backgrounds. Inspect the full-size images at 100% and small icons around 48–64 px. The amplified difference map shows where to look. Some difference is expected at removed grain and deliberately smoothed boundaries.

- Count semantic elements and counters. Inspect detached dots, narrow strokes, sharp corners, gaps, and disjoint parts. A single missing dot may barely affect an overall score.
- Check the silhouette and alpha. Judge transparency inside intended openings and in the exterior margin. Opaque artwork can touch any canvas edge. Translucent shadow occupies more than an antialiased 1-pixel boundary.
- Compare a flat patch, the brightest rim, both ends of each color transition and the shadow under a foreground panel. Match the overall gradient direction, center and falloff. Exclude neighboring shapes and the fringe when sampling object color.
- Use `report.json` to check the actual PNG dimensions and bit depth. The channel errors are 0–255 appearance differences measured over visible pixels after compositing both images on black and white. Alpha overlap compares silhouettes at alpha >12. Scores are diagnostics, not acceptance thresholds.

## Fix the smallest relevant cause

| Observation | Action |
| --- | --- |
| Exterior retained on an opaque input | Inspect the border. Try `--background '#ffffff'` with the sampled matte, or `--background remove` for a uniform border. For a multicolor or checkerboard surround, prepare a deliberate foreground alpha mask from the source and rerun. |
| White shapes disappeared after clearing holes | Remove the `--matte-holes` option. Clear only the intended counters in a prepared alpha mask. Use that working copy as input and retain the original for comparison. |
| Mottling split one fill into patches | Rerun with `--detail simple`. If needed merge IDs for that material in the label map. Keep shadow and highlight on the same paint region as their surface. |
| Fine lines, accents or sharp corners lost | Rerun with `--detail fine`, then inspect the individual strokes. Use the native longest edge for `--trace-size` if the analysis had been downscaled. For missing low-opacity marks, correct the input alpha or draw these particular paths manually. |
| A plain circle or capsule has a ragged edge | Measure the bounds of its half-coverage contour. Replace only that object with a circle, ellipse, rounded rectangle or smooth Bézier path. Check the gap to its neighbors, stroke width and cap style. |
| A wordmark or multi-layer mark still fails | Use the measured silhouette as a guide for compound paths. Preserve the holes using `fill-rule="evenodd"` and set `clip-rule="evenodd"` on compound clipping shapes. Preserve the supplied letterforms; outline them directly if no matching font file is available. |
| The chosen fill washes out the highlight or panel shadow | Edit only that fill. Sample away from the outer AA fringe. Use a linear gradient for a ramp, an elliptical radial gradient for a localized highlight, and broad two-dimensional interpolation for lighting that varies on both axes. |
| A soft shadow shows terraces or too much fringe | Replace the affected opacity field with a measured smooth gradient or a separate vector shape and Gaussian blur matched to the real shadow. Retest both backgrounds at native and icon sizes. |
| The result is still uncertain | Finish the portions supported by the source. Identify the specific remaining difference in the response and avoid claiming pixel-perfect reconstruction. |

## Correct the layer assignment

The optional review output contains `labels.png`, a numeric region map at working resolution. Inspect a false-color copy for visibility, but edit the numeric IDs in the original map. Use a grayscale integer or indexed PNG of source or working resolution; 0 is exterior and positive numbers identify paint regions. Use a different positive ID for each visible material; give disconnected pieces separate IDs when their colors differ. Return it through `--labels /path/to/corrected.png`. The input alpha controls support. If the working label map lacks an island altogether, repair the source alpha first.

For a local geometry or gradient fix, edit a **copy** of the SVG, keep its original viewBox and run the same comparison and raster export again. Supply the same matte options used in the first run.

```sh
python "/path/to/skill/scripts/vectorize.py" "/path/to/input.png" --from-svg "/path/to/refined.svg" --out "/path/to/output" --review-dir "/path/to/work/review-final"
```

Keep the SVG self-contained with vector paths, shapes, gradients, masks and clips. The checker verifies internal reference IDs and rejects embedded raster layers and noise-generating filters. Preserve an intentional brand texture only when the user explicitly requests it; substitute editable shapes or a controlled vector pattern for that part.
