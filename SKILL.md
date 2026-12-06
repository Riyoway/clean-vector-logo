---
name: clean-vector-logo
description: Clean and faithfully vectorize supplied AI-generated or raster logos, wordmarks and app icons. Use for requests in any language to clean up an icon, convert a logo to SVG, remove grain, export a transparent PNG, or prepare a high-resolution version of an existing mark. Deliver an editable standalone SVG and a matching PNG with appropriate transparency unless the user specifies another format.
---

# Clean Vector Logo

Treat a short request such as "Clean up this icon" as the complete workflow, including when the user asks in Japanese or another language. Use the supplied image as the design reference. Preserve its canvas, padding, placement, lettering, number of elements, color relationships, highlights and intentional shadows. Remove grain, dirty edge halos, isolated low-opacity specks and accidental color mottling. Apply explicit user directions first. For an expressly requested grain-for-grain historical reproduction, distinguish intentional texture from this default cleanup before simplifying.

## Run

1. Locate the actual source attachment. Inspect it on light and dark backgrounds. Identify the main parts, letter counters (the openings inside letters), small detached marks, intentional transparency and broad light effects. Keep the original file intact.
2. Locate `scripts/vectorize.py` beside this SKILL.md. Run the command below with the actual input, output and temporary review directories. Use Python 3.10 or newer with Pillow, NumPy, SciPy and contourpy. Inkscape is the preferred renderer. The script also supports librsvg or CairoSVG. Use the environment's existing Python with those packages. If preparing a new Python environment, install with `python -m pip install -r scripts/requirements.txt` from the skill folder.
3. Open the generated `comparison.png`. Read the measurements, zoom into the actual SVG render or PNG at 100%, and inspect a typical icon size. Check both light and dark backgrounds. Follow [refinement.md](references/refinement.md) if a feature is missing, moved, uneven, over-smoothed, or if a matte or shadow looks wrong. Correct the file and rerender before delivery.
4. Deliver the resulting `*-clean.svg` and `*-clean.png` together, unless one format was explicitly requested. Save through the host's usual artifact mechanism. State dimensions and transparency actually verified. Keep diagnostics intermediate unless requested.

```sh
python "/path/to/skill/scripts/vectorize.py" "/path/to/input.png" --out "/path/to/output" --review-dir "/path/to/work/review"
```

Use original PNG dimensions by default. For a requested resolution, add e.g. `--long-edge 4096`. The SVG is the scalable master. Render the PNG from that master. Inkscape attempts 16-bit RGBA, and the report reads the actual bit depth. Preserve the source proportions and padding even for wide wordmarks.

## Choose the correct default

| Input situation | Action |
| --- | --- |
| Transparent PNG or WebP | Use the default. Preserve meaningful holes, detached accents and soft opacity. Inspect the outer perimeter for faint remnants. |
| Uniform opaque surround intended as empty space | Let the border-connected matte removal run. If openings such as O, P or A also show the same paper color on a dark background, inspect them and rerun with `--matte-holes` when appropriate. |
| White badge, solid tile or intentional full-bleed canvas | Pass `--background keep`. Preserve intentional white details. |
| Flat geometric mark | Expect simple editable shapes and solid fills. Preserve sharp corners, counters and separate dots. |
| Shaded icon | Preserve the broad lighting, rim highlight, shadow and smooth transitions. Prefer simple gradients where they fit, then use the compact two-dimensional gradient field for complex lighting. |
| Thin type or intricate mark | Try `--detail fine`. If the analysis size discarded genuine small details, raise `--trace-size` to the source's longest edge. Inspect individual letters. |

Use the supplied raster as visual evidence when it is the only source. An enlarged raster cannot establish the original font, obscured detail or intended background. For an ambiguous white feature, preserve it by default and state the decision when it changes the appearance.
