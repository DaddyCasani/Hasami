# Vectorizing (`hasami vectorize`)

`hasami vectorize <image|folder>` traces flat artwork to an SVG that is meant to be imported into
Figma. `hasami analyze` (see [ANALYZE.md](ANALYZE.md)) runs first and decides whether tracing makes
sense and which preset fits; photos are refused unless you force them.

## Tracer: vtracer 1.0.0, pinned

`vtracer = "=1.0.0"` (MIT OR Apache-2.0).

* **Why 1.0.0 and not 0.6.x or an alpha.** The brief assumed a choice between the stable 0.6.x
  and a 1.0 alpha. On the day of this phase the registry has a stable `1.0.0` (published
  2026-11-30), so the alpha question does not arise and no pre-release risk has to be flagged.
* **Why not 0.6.5.** It drags in `clap 2` and `image 0.23` (both unmaintained lines that would sit
  next to our `image 0.25`) and lacks what the presets need: palette quantization
  (`max_colors`), an adaptive black-and-white mode, curve simplification and a pixel-exact fit.
  1.0.0 is a library only, with two dependencies (`visioncortex`, `flo_curves`).
* **Risk to know about.** 1.0.0 is a few days old. It is pinned with `=` so a later release can
  never change the output behind your back; upgrade deliberately and re-run the test-suite.

Three behaviors of the tracer are worked around, each with a test:

1. It drops transparent pixels only if it judges the image transparent enough by sampling five
   rows, so an icon with only its corners cut out would get black corners. A fully transparent row
   is added on top (which always makes it key the image) and removed again from the geometry.
2. It panics on an image with no visible pixel. That case is rejected before tracing, and any panic
   is turned into an error so one bad file cannot stop a batch.
3. Its fills are averages, a level or two off (`#fefefe` for white). Each fill is snapped to the
   most frequent source color within 3 levels, so flat art keeps the exact colors it was drawn with.
   Skipped for images with more than 4096 distinct colors.

## Pipeline

1. **Hard alpha.** Alpha below 128 becomes fully transparent, the rest fully opaque. The color of the
   semi-transparent fringe pixels is replaced by the average of the trusted opaque colors around it
   (up to 3 pixels out), so a `cut` result does not get a dark outline. The SVG has hard edges where
   the source had soft ones; that costs a few dB in the similarity test.
2. **Preset-specific preparation** (below).
3. **Trace** with vtracer.
4. **Assemble the SVG** ourselves, from the tracer's document.

## Presets

| Preset | For | How |
| --- | --- | --- |
| `logo` | few flat colors, clean curves | 8 colors, speckles under 4x4 px dropped, curve simplification 1.0 px, 2 decimals |
| `flat` | flat illustration | 24 colors, same speckle filter, simplification 1.0 px, 2 decimals |
| `lineart` | thin strokes | converted to pure black and white with a local (Bradley-Roth) threshold, so uneven lighting does not eat the lines; anything darker than luma 72 is always ink, so solid black areas are not hollowed out. Black fills only, no paper rectangle. Light lines on a transparent background are handled by mirroring the rule |
| `pixelart` | sprites | if the image is nearest-neighbor enlarged by k (`block_size` from the analysis), it is reduced to its native resolution first, traced as exact pixel outlines (horizontal and vertical segments only, tiled without overlap) and declared at the enlarged size with a native `viewBox`, so coordinates are small integers and Figma shows the sprite at its size. 0 decimals. Colors are kept exact |
| `illustration` | digital art: anime, cel shading, painted game art | 32 colors (16 to 48 recommended), speckles under 6x6 px dropped, curve simplification 1.5 px (3.0 px with `--smooth`), 1 decimal. Shading becomes flat color layers; the SVG is large (see below). Recommended by `analyze` for images it classifies as `illustration` |
| `photo-poster` | opt-in only | 16 colors, speckles under 10x10 px dropped, simplification 2.0 px, 1 decimal. Never chosen automatically, needs `--force` and an explicit `--preset` for images the analysis rejects, and always warns that the SVG is large |

Light denoise: for the color presets a 3x3 median filter runs only when the analysis measures noise
of at least 0.5 levels (JPEG grain). On clean art it would round corners, so it does not run.

Flags:

| Flag | Effect |
| --- | --- |
| `--preset` | defaults to the analysis recommendation (announced on stderr) |
| `--colors N` | 2 to 256; ignored with a warning by `lineart`; a warning outside 16 to 48 with `illustration` |
| `--precision D` | decimals in path coordinates, 0 to 4 |
| `--smooth` | doubles the curve simplification (at least 1.5 px); ignored with a warning by `pixelart` |
| `--despeckle PX` | drops patches smaller than PX x PX, 0 to 128 |
| `--max-size-kb N` | warns when the SVG is larger; the file is still written |
| `--force` | traces an image the analysis rejects; needs `--preset` |

The curve simplification tolerance grows with the image: it is multiplied by `max(side) / 1000`,
between 1 and 4, so a 4000 px logo is not simplified less than a 1000 px one.

### Which preset for which image

| Image | Preset | What to expect |
| --- | --- | --- |
| Logo, icon, few flat colors | `logo` | a few KiB, one layer per color |
| Flat illustration, vector-like art with many flat colors | `flat` | a few KiB to tens of KiB |
| Digital art with shading: anime, cel shading, painted game art | `illustration` | hundreds of KiB, shading posterized into 16 to 48 flat layers |
| A photograph you want as a stylized poster, knowing the cost | `photo-poster` | hundreds of KiB to MiB, rarely looks like the photo |

`illustration` and `photo-poster` do the same kind of work (a limited palette traced from
shaded pixels); the difference is intent and defaults. `illustration` is for art whose regions
are already well defined, so a small speck filter and smooth curves are enough and a palette of
16 to 48 colors keeps the look. `photo-poster` assumes there is no structure to keep, uses a
smaller palette (16) and a heavier speckle filter (10 px), and is never chosen automatically:
it needs `--preset photo-poster`, and `--force` too if the analysis calls the image a photo.
When `analyze` cannot tell a photograph from an illustration (verdict `uncertain`), `vectorize`
never picks the preset for you: pass `--preset illustration` if it is a drawing, or use
`hasami cut` and export WebP or AVIF if it is a photograph. See
[ANALYZE.md](ANALYZE.md#the-uncertain-verdict).
If the image has a transparent background (for example after `cut`), either preset gives an
SVG without a background shape.

Measured with a release build on three real illustrations kept outside the repository (700 to
1100 px on the long side, one of them a painting composited with a photographic background):
0.5 to 1.1 s per image, 370 to 680 KiB of SVG with 1,100 to 2,500 paths, and a rasterization
PSNR against the source of 31.7, 26.8 and 24.1 dB with the default 32 colors. `--colors` only
sets an upper bound: a cel-shaded image that really has 13 flat tones stays at 13 whatever you
ask, so 16, 32 and 48 gave the same file; the painted and the composited images grew from 16 to
45 colors between `--colors 16` and `--colors 48` for a few KiB. Small, sharp art traces
better than large soft paintings. These are a handful of files, not a benchmark.

## SVG layout

```xml
<svg xmlns="http://www.w3.org/2000/svg" width="512" height="512" viewBox="0 0 512 512">
<g id="layer-1-ffffff">
<path d="M0,0C..." fill="#ffffff"/>
</g>
<g id="layer-2-dc2828">
<path d="M358,51c..." fill="#dc2828"/>
</g>
</svg>
```

* `viewBox` always present.
* One `<g id="layer-N-rrggbb">` per run of same-color shapes, in paint order (bottom first), with
  unique readable ids. The fill is an attribute on every path.
* Nothing else: no XML declaration, comment, `<metadata>`, `<style>`, class, filter, mask,
  clip-path, transform or text. A test checks it by parsing the XML.
* Path data is written by the tracer with relative commands and the requested number of decimals.
* Transparent areas are really empty: there is no background rectangle, and holes in shapes are
  holes in the path.

### The optimizer question (oxvg)

Evaluated and **not adopted**:

* License MIT, but the crates are `0.0.x` (latest `0.0.10`, eight releases in seven months, about
  2,400 downloads for the top-level crate): pre-release by its own numbering.
* It is an SVGO-style optimizer. Its defaults merge and collapse groups, move attributes into
  styles and convert shapes, which is the opposite of what is wanted here (readable per-color
  groups, inline fills). It would need a hand-tuned plugin list that we would then have to keep
  stable against a moving `0.0.x` API.
* Our output is already minimal because we write it from the tracer's document, so there is little
  left to optimize. The "cleanup" is the assembly itself (`vectorize/svg.rs`, about 100 lines).

## Dependencies

| Crate | License | Used for |
| --- | --- | --- |
| `vtracer` 1.0.0 | MIT OR Apache-2.0 | tracing (runtime) |
| `visioncortex` 0.9.3 | MIT OR Apache-2.0 | tracer internals (runtime) |
| `flo_curves` 0.8.1 | Apache-2.0 | curve fitting (runtime) |
| `resvg` 0.50 | Apache-2.0 OR MIT | rasterizing the SVG in tests (dev-dependency only) |
| `tiny-skia` 0.12 | BSD-3-Clause | resvg's renderer (dev-dependency only) |
| `roxmltree` 0.21 | MIT OR Apache-2.0 | parsing the SVG in tests (dev-dependency only) |

## Limits

* Photos give heavy SVGs that rarely look like the photo; use `cut` and WebP or AVIF instead.
* Soft alpha becomes hard alpha.
* Gradients are traced as bands of flat color.
* Line art is always black; a colored ink is not preserved.
* The number of colors is a cap, not a target: `logo` (8) keeps small accents (a 22 px dot on a
  512 px image survived), but art with more flat colors than the preset allows can lose the rarest
  ones; raise `--colors` or use `flat`.
* Time and memory grow with the pixel count. Measured on a synthetic two-shape logo with a release
  build: 4 MP in 1.1 s and 133 MiB peak, 16 MP in 4.4 s and 466 MiB. Complex artwork with many
  regions takes longer than these simple shapes; reduce an image that is much larger than the
  artwork needs.
* Whether Figma opens and edits the result as hoped has not been verified; see
  [FIGMA_CHECKLIST.md](FIGMA_CHECKLIST.md).
