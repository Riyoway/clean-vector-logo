# Clean Vector Logo

Turn a grainy, AI-generated logo or app icon into an editable SVG and a matching PNG. The skill traces the silhouette and individual color regions, smooths uneven fills, and fits gradients to highlights and shadows. The SVG keeps the original canvas, spacing, and proportions. All image processing runs locally.

![A grainy purple two-leaf mark with an orange dot, next to its clean SVG rendering](docs/example.png)

The [sample PNG](docs/example-input.png) is included so you can reproduce the comparison.

## Use as an agent skill

With Node.js 22.20 or newer, run this command from your project and select your coding agent. [Skills CLI](https://github.com/vercel-labs/skills)

```sh
npx skills add Riyoway/clean-vector-logo
```

For manual installation, place this repository in your agent's skills directory as `clean-vector-logo/`, with [SKILL.md](SKILL.md) directly inside. The agent needs access to the Python environment and renderer described below. Attach a PNG, WebP, or JPEG and ask the agent to clean it up.

> Use $clean-vector-logo to clean up this icon.

The skill directs the agent to inspect the result on both light and dark backgrounds, check small features at icon size, and refine the trace where needed. You can also use the pipeline directly from the command line.

## Run locally

Use Python 3.10 or later. Install [Inkscape](https://inkscape.org/) and make the `inkscape` command available on your PATH. The exporter also supports `rsvg-convert` from librsvg or the CairoSVG Python package with its Cairo runtime.

To run the CLI, clone the project, install the Python dependencies, and pass the path to your image.

```sh
git clone https://github.com/Riyoway/clean-vector-logo.git
cd clean-vector-logo
python -m pip install -r scripts/requirements.txt
python scripts/vectorize.py docs/example-input.png --out output --review-dir review
```

This writes `output/example-input-clean.svg` and `output/example-input-clean.png`. Replace the input path with your own image to process another mark. The PNG uses the input dimensions by default. Add `--long-edge 4096` to render a larger PNG from the SVG while keeping its aspect ratio. Omit `--review-dir review` when you only need the two output files.

## Check the result

Open `review/comparison.png` to see the source and SVG rendering side by side on light and dark backgrounds. Check letter openings, thin strokes, detached dots, highlights, and soft shadows. `review/report.json` records the dimensions, actual PNG bit depth, and comparison measurements.

| If you see this | Try this |
| --- | --- |
| An intentional white badge or full-bleed background disappears | Use `--background keep`. The default can clear a uniform background connected to the outer edges. |
| The paper inside a letter such as O remains visible on dark backgrounds | Add `--matte-holes` if those enclosed areas should also be transparent. This can also clear intentional fills that match the background color. |
| Fine lettering or a narrow detail is missing | Use `--detail fine`. For a large input, set `--trace-size` to the original longest edge to analyze it at native resolution. |
| Grain breaks a smooth surface into patches | Use `--detail simple`. |

See the [refinement guide](references/refinement.md) for editing region assignments, adjusting curves and gradients, and verifying a manually refined SVG.

## License

[MIT](LICENSE).
