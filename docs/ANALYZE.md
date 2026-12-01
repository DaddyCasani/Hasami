# Image analysis (`hasami analyze`)

`hasami analyze <image> [--json]` measures an image and decides whether tracing it to SVG makes
sense, and with which preset. It is deterministic, runs on the CPU in a few linear passes and
uses no model. The code is `crates/hasami-core/src/pipeline/analyze.rs`; every threshold below is
a `pub const` there, and the tests use the same constants.

The verdict is a rule-based heuristic, not a classifier trained on data. The thresholds were set
and tested on synthetic images only; they have not been validated on a corpus of real files, so
expect some borderline images to land on the wrong side. The
`confidence` field says how close to a boundary the image is. When the verdict is wrong in the
direction you do not want, `hasami vectorize --force --preset <preset>` overrides it.

## Output

```json
{
  "path": "logo.png",
  "kind": "logo",
  "vectorizable": true,
  "confidence": 0.75,
  "recommended_preset": "logo",
  "reasons": [
    { "code": "few_flat_colors", "message": "Only 4 significant flat colors; ...", "values": { "palette_colors": 4.0 } }
  ],
  "stats": { "width": 512, "height": 512, "palette_colors": 4, "...": "..." }
}
```

* `kind`: `logo`, `flat_illustration`, `line_art`, `pixel_art` or `photo`.
* `vectorizable`: `false` only for photos.
* `recommended_preset`: `logo`, `flat`, `lineart` or `pixelart`; `null` for photos (the
  `photo-poster` preset is an explicit opt-in and is never recommended).
* `confidence`: `0.5 + 0.5 * m`, where `m` is the smallest normalized margin (0 to 1) by which the
  image passes the rule that decided its kind. It runs from 0.5 (right on a threshold) to 1.0 and
  is not a probability. Tiny images are capped at 0.55.
* `reasons`: stable `code`, an English `message` and the numbers used (`values`). The text output
  localizes by `code`; JSON keys are always English.

## Statistics

A pixel is *visible* when its alpha is at least 16 (`VISIBLE_ALPHA`). Two hidden pixels always
compare equal, whatever RGB they carry.

| Field | Definition |
| --- | --- |
| `has_alpha` | some pixel has alpha below 255 |
| `transparent_ratio` | share of pixels that are not visible |
| `exact_colors` | distinct RGB values among visible pixels, counted up to 65,536 (`exact_colors_capped` says it saturated) |
| `palette_colors` | 4-bit-per-channel color bins holding at least 0.5 % of the visible pixels (`PALETTE_SHARE`); anti-aliasing and JPEG crumbs fall below that |
| `color_entropy` | Shannon entropy (bits) of the 5-bit-per-channel histogram, 0 to 15 |
| `dominant_color_ratio` | share of visible pixels in the most common 4-bit bin |
| `edge_density` | share of pixels with a right or lower neighbor whose largest channel difference (RGBA) is at least 24 (`EDGE_STEP`) |
| `edge_sharpness` | share of those edges that are at least 96 (`HARD_STEP`): one-pixel jumps with no anti-aliasing |
| `flat_block_ratio` / `smooth_block_ratio` / `busy_block_ratio` | the image is cut in 8x8 blocks. *Busy*: some neighboring pair differs by 24 or more (a hard edge). Otherwise *flat* if every channel varies by at most 4 inside the block (`FLAT_RANGE`, which absorbs JPEG noise) and *smooth* if not (a gradient, shading or texture). The three add up to 1 |
| `noise_level` | estimated sigma in levels: the mean absolute 4-neighbor Laplacian over pixels of flat and smooth blocks, divided by 3.57 (the value that white noise of unit sigma gives). 0 for synthetic art, 1 to 2 for typical JPEG |
| `two_tone_ratio` | share of visible pixels within 96 levels (`TONE_DISTANCE`) of the background or of the ink color |
| `ink_ratio` | share of the canvas that is not background. Background is transparency if at least half the image is transparent, otherwise the dominant color |
| `stroke_width` | `2 * ink area / ink boundary pixels`, in pixels. Pixels cut by the canvas edge do not count as boundary. About 2 for a one-pixel line, large for filled shapes |
| `block_size` | largest k (2 to 64) such that at least 98 % of the same-color horizontal and vertical runs, weighted by length, are multiples of k; 1 if none |
| `block_change_ratio` | share of adjacent block pairs (adjacent pixels when `block_size` is 1) with different colors |

## Decision rules

Rules run in this order and the first that matches wins.

1. **Empty**: no visible pixel. `photo`, not vectorizable, confidence 0.5.
2. **Single color**: at most one palette color and two exact colors. `logo`, confidence 0.6.
3. **Pixel art, enlarged**: `block_size >= 2`, `exact_colors <= 256`, `block_change_ratio >= 0.08`
   and the block grid at least 12 blocks on its short side.
4. **Pixel art, native resolution**: longest side at most 128 px, `exact_colors <= 32`, at least two
   palette colors, `block_size == 1`, `block_change_ratio >= 0.15` and `edge_sharpness >= 0.9`.
   Confidence is capped at 0.8.
5. **Photo signals**: any of
   * `smooth_block_ratio >= 0.20` (gradients, shading, texture),
   * `palette_colors > 48`,
   * `color_entropy >= 6.5`,
   * `noise_level >= 2.5`.

   Confidence uses the strongest signal. Soft gradients count as photo on purpose: tracing them
   gives banded layers.
6. **Line art**: `0 < ink_ratio <= 0.35`, `two_tone_ratio >= 0.92` and
   `stroke_width <= max(4, 0.006 * longest side)` pixels.
7. **Logo**: at most 8 palette colors, `flat_block_ratio >= 0.5` and a plain background
   (`dominant_color_ratio >= 0.35` or `transparent_ratio >= 0.2`).
8. **Flat illustration**: at most 48 palette colors and `flat_block_ratio >= 0.4`.
9. **Otherwise**: `photo` with confidence 0.5 (`not_flat_enough`).

Images whose short side is under 8 px get an extra `tiny` reason and at most 0.55 confidence.

## Known limits

* **Round-numbered geometry** (rectangles whose sides are multiples of a common block) can look
  like enlarged pixel art to the run test. The grid-size and block-change conditions of rule 3
  keep coarse grids out; an icon made of a handful of big squares is still classified as flat art,
  which is the preset you want for it.
* **JPEG logos**: light noise is tolerated (a test adds +-2 levels of random jitter to a logo and
  it stays a logo), but heavy compression ringing or a soft drop shadow can push the image over
  the photo limits. Re-export the logo as PNG, or use `--force`.
* **Gradient logos** are photos by design (rule 5).
* **Screenshots and scans of flat artwork** can pass as flat illustrations; whether the trace
  looks good depends on the content.
* **Rule 3 and 4 need exact colors**: any resampling after the enlargement (a resize with
  smoothing, a lossy re-save) disables them.
* On a 24 MP image the analysis takes a few seconds and about 190 MB, most of it the decoded image.
