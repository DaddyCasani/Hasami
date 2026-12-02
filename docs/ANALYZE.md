# Image analysis (`hasami analyze`)

`hasami analyze <image> [--json]` measures an image, says what kind of image it is and what to do
with it: remove the background and export WebP or AVIF, or trace it to SVG (and with which preset).
It is deterministic, runs on the CPU in a few linear passes and uses no model. The code is
`crates/hasami-core/src/pipeline/analyze.rs`; every threshold is a field of the documented
`AnalyzeThresholds` struct there, and `hasami analyze --thresholds <json>` overrides any subset
without recompiling.

## Status of the thresholds: provisional

The verdict is a rule-based heuristic, not a classifier trained on data. The thresholds were set on
synthetic images and checked against a small set of real images that live only on the author's
machine (they are not in this repository, its tests or this document). **That set has fewer than
5 labeled images in every class**: 1 photograph, 3 illustrations and none of the other four
classes. Every threshold is therefore provisional, and the thresholds for classes without real
images (logo, flat illustration, line art, pixel art) are justified by synthetic fixtures only.
`hasami analyze <folder> --labels <csv>` prints the same warning whenever a class has fewer than 5
labeled images, and gives you the tool to calibrate on your own files (see
[Calibrating on your images](#calibrating-on-your-images)).

## Classes and flows

| `kind` | What it is | Flow |
| --- | --- | --- |
| `photo` | Texture, grain, continuous tones | `hasami cut`, then export WebP or AVIF |
| `logo` | Few flat colors on a plain or transparent background | `hasami vectorize --preset logo` |
| `flat_illustration` | Flat colors, more of them, filling the canvas | `hasami vectorize --preset flat` |
| `line_art` | Thin strokes of one ink on a plain background | `hasami vectorize --preset lineart` |
| `pixel_art` | Hard-edged blocks, native or enlarged with nearest-neighbor | `hasami vectorize --preset pixelart` |
| `illustration` | Digital art, anime, cel shading, digital painting, game art: defined edges, large smooth or flat regions, a reduced effective palette | `hasami cut` (WebP or AVIF) or `hasami vectorize --preset illustration` (large SVG) |
| `uncertain` | No class wins clearly | Both readings are reported; see below |

`illustration` is vectorizable, with a warning: tracing keeps the shading as flat color layers, so
the SVG is large (hundreds of KiB for a typical picture) and 16 to 48 colors work best. See
[VECTORIZE.md](VECTORIZE.md#which-preset-for-which-image) for when to use `illustration` and when
`photo-poster`; the latter is never recommended and stays an explicit opt-in.

## Output

```json
{
  "path": "art.png",
  "kind": "illustration",
  "vectorizable": true,
  "confidence": 0.84,
  "recommended_preset": "illustration",
  "candidates": [
    { "kind": "illustration", "score": 0.34, "vectorizable": true, "recommended_preset": "illustration" },
    { "kind": "photo", "score": -0.34, "vectorizable": false, "recommended_preset": null }
  ],
  "reasons": [
    { "code": "illustration_regions", "message": "Defined regions: ...", "values": { "flat_block_ratio": 15.8 } }
  ],
  "solid_background": {
    "color": "#000000",
    "border_coverage": 0.992,
    "border_dispersion": 0.0012,
    "uniform": true
  },
  "low_contrast_subject": {
    "mean_luma": 0.24,
    "dark_ratio": 0.58,
    "dark_near_bg_ratio": 0.29,
    "detected": true
  },
  "cut_hints": [
    { "code": "use_key", "message": "...", "values": { "coverage": 99.2 } },
    { "code": "use_shadow_lift", "message": "...", "values": { "dark_near_bg_ratio": 29.0 } },
    { "code": "compare_anime_models", "message": "...", "values": {} }
  ],
  "stats": { "width": 1024, "height": 768, "palette_colors": 48, "...": "..." }
}
```

(`candidates` lists all six classes; the example is cut.)

* `kind`: `logo`, `flat_illustration`, `line_art`, `pixel_art`, `illustration`, `photo` or
  `uncertain`.
* `vectorizable`: `false` only for photos. For `uncertain` it is `true` when one of the two
  candidates is vectorizable, meaning that the caller must choose a preset.
* `recommended_preset`: `logo`, `flat`, `lineart`, `pixelart` or `illustration`; `null` for photos
  and for `uncertain` (the user decides).
* `candidates`: every class with its score (-1 to 1), best first. The first two are the readings an
  `uncertain` verdict reports.
* `confidence`: the margin between the best and the second class, `0.5 + 0.5 * min(1, gap)`, from
  0.5 (a tie) to 1.0. It is a margin, not a probability. Tiny images are capped at 0.55.
* `reasons`: stable `code`, an English `message` and the numbers used (`values`). The text output
  localizes by `code`; JSON keys are always English.
* `solid_background`: outer-border uniformity check reused by `hasami cut --method key|auto`:
  estimated border RGB `color` (`#rrggbb`), `border_coverage` (0 to 1 within
  `border_uniform_tolerance`, 0.05), `border_dispersion` (median normalized RMS distance inside that
  cluster), and `uniform` (`true` when `border_coverage >= border_min_coverage` (0.80) and
  `border_dispersion <= border_max_dispersion` (0.02) on a non-transparent border).
* `low_contrast_subject`: objective indicator of dark foreground details sitting close to the
  background color: visible `mean_luma`, `dark_ratio` (share with Rec.709 luminance `<=
  low_contrast_luma_ceiling`, 0.25), `dark_near_bg_ratio` (when `border_coverage >= 0.20`, the
  share of visible pixels that are dark and lie at normalized RGB distance
  `(low_contrast_min_dist, low_contrast_max_dist]` = `(0.03, 0.22]` from `solid_background.color`),
  and `detected` (`true` when `border_coverage >= 0.20` and `dark_near_bg_ratio >=
  low_contrast_min_ratio`, 0.08).
* `cut_hints`: actionable `hasami cut` suggestions keyed by `code` (`use_key`, `use_shadow_lift`,
  `compare_anime_models`):
  * `use_key`: emitted when `solid_background.uniform` is `true` (recommends `--method key`).
  * `use_shadow_lift`: emitted when `low_contrast_subject.detected` is `true` (recommends `--prep shadow-lift`).
  * `compare_anime_models`: emitted for `illustration`, `flat_illustration`, `line_art`, or
    `uncertain` readings containing `illustration`/`flat_illustration` (recommends `--compare ben2-base,isnet-anime`).

### The `uncertain` verdict

When the best class does not clearly beat the second (`confidence` below `uncertain_below`, 0.60 by
default) or no class fits at all, the kind is `uncertain`. The report names the two candidates and
recommends the flow of each, for example for a photograph-or-illustration tie:

```
Type: uncertain (confidence 52 %)
Vectorizable: only if you choose a preset yourself (see below)
Two flows are possible, depending on what the image really is:
  - photo: `hasami cut` to remove the background, then export WebP or AVIF.
  - illustration: `hasami vectorize --preset illustration` (the SVG will be large).
```

`hasami vectorize` does not pick a preset for an uncertain image: it stops with that explanation
unless you pass `--preset` (which is enough, no `--force` needed).

## Statistics

A pixel is *visible* when its alpha is at least 16. Two hidden pixels always compare equal,
whatever RGB they carry.

| Field | Definition |
| --- | --- |
| `has_alpha` | some pixel has alpha below 255 |
| `transparent_ratio` | share of pixels that are not visible |
| `exact_colors` | distinct RGB values among visible pixels, counted up to 65,536 (`exact_colors_capped` says it saturated) |
| `palette_colors` | 4-bit-per-channel color bins holding at least `palette_share` (0.5 %) of the visible pixels; anti-aliasing and JPEG crumbs fall below that |
| `color_entropy` | Shannon entropy (bits) of the 5-bit-per-channel histogram, 0 to 15 |
| `dominant_color_ratio` | share of visible pixels in the most common 4-bit bin |
| `edge_density` | share of pixels with a right or lower neighbor whose largest channel difference (RGBA) is at least `edge_step` (24) |
| `edge_sharpness` | share of those edges that are at least `hard_step` (96): one-pixel jumps with no anti-aliasing |
| `soft_gradient_ratio` | share of pixels whose largest step to the right or lower neighbor is at least `gradient_floor` (3) but below `edge_step`: texture, grain, shading. Hard edges are not counted, so a clean drawing scores near 0 and a ramp or a photograph near 1 |
| `jpeg_blockiness` | mean soft step across 8x8 block boundaries divided by the mean soft step inside blocks. About 1 for an image that never went through JPEG, above 1.25 when it did |
| `flat_block_ratio` / `smooth_block_ratio` / `busy_block_ratio` | the image is cut in 8x8 blocks. *Busy*: some neighboring pair differs by `edge_step` or more (a hard edge). Otherwise *flat* if every channel varies by at most `flat_range` (4) inside the block (which absorbs JPEG noise) and *smooth* if not (a gradient, shading or texture). The three add up to 1 |
| `noise_level` | estimated sigma in levels: the mean absolute 4-neighbor Laplacian over the pixels of flat and smooth blocks whose whole 3x3 neighborhood lies inside one 8x8 grid cell (so JPEG block artifacts do not count as grain), divided by 3.57 (the value that white noise of unit sigma gives). 0 for synthetic art, about 0.3 to 1 for clean digital art, 3 and more for a grainy photograph |
| `two_tone_ratio` | share of visible pixels within `tone_distance` (96) of the background or of the ink color |
| `ink_ratio` | share of the canvas that is not background. Background is transparency if at least half the image is transparent, otherwise the dominant color |
| `stroke_width` | `2 * ink area / ink boundary pixels`, in pixels. Pixels cut by the canvas edge do not count as boundary. About 2 for a one-pixel line, large for filled shapes |
| `block_size` | largest k (2 to 64) such that at least 98 % of the same-color horizontal and vertical runs, weighted by length, are multiples of k; 1 if none. The first and last run of every line are ignored: the canvas edge cuts them (a crop of an enlarged sprite starts in the middle of a block) |
| `block_change_ratio` | share of adjacent block pairs (adjacent pixels when `block_size` is 1) with different colors |

## Decision model

Every class gets a **fit** from -1 to 1. A class fits when all of its conditions hold; its fit is
the smallest normalized margin among them (how far the weakest condition is from its threshold,
as a fraction of a span, clamped to [-1, 1]). Classes are ordered by priority (pixel art, line art,
logo, flat illustration, illustration, photo), and the score of a class is `min(own fit, -the best
fit of any class with higher priority)`: a class only wins cleanly when no more specific class
also fits. That is what makes a logo that also meets the flat-art conditions a clear logo, and a
borderline logo a close call.

Conditions per class (names are `AnalyzeThresholds` fields):

| Class | Conditions |
| --- | --- |
| `pixel_art`, enlarged | `block_size >= pixel_min_block` (2), `block_change_ratio >= pixel_min_block_change` (0.08), `exact_colors <= pixel_max_exact_colors` (256), grid at least `pixel_min_grid_side` (8) blocks on its short side |
| `pixel_art`, native | longest side `<= native_pixel_max_side` (128), `exact_colors <= native_pixel_max_colors` (32), at least two palette colors, `block_size == 1`, `block_change_ratio >= native_pixel_min_change` (0.15), `edge_sharpness >= native_pixel_min_sharpness` (0.9); the fit is capped at `native_pixel_fit_cap` (0.6) |
| `line_art` | ink between `line_min_ink` (0.5 %) and `line_max_ink` (35 %) of the canvas, `two_tone_ratio >= line_min_two_tone` (0.92), `stroke_width <= max(line_min_stroke_px (4), line_max_stroke_rel (0.006) * longest side)` |
| `logo` | `palette_colors <= logo_max_palette` (8), `flat_block_ratio >= logo_min_flat_blocks` (0.5), plain background (`dominant_color_ratio >= logo_min_dominant` (0.35) or `transparent_ratio >= logo_min_transparent` (0.2)), and no photographic look (below) |
| `flat_illustration` | `palette_colors <= flat_max_palette` (48), `flat_block_ratio >= flat_min_flat_blocks` (0.4), and no photographic look |
| `photo` / `illustration` | the photographic evidence (below): positive for photo, negative for illustration |

*No photographic look*, required of logos and flat illustrations: `smooth_block_ratio <=
photo_min_smooth_blocks` (0.20), `color_entropy <= photo_min_entropy` (6.5) and `noise_level <=
noisy_sigma` (2.5).

### Photograph or illustration

Photo is not the default class: it needs positive evidence, and so does illustration. Three terms,
each normalized to [-1, 1] (positive means photographic), are averaged with weights 2, 1, 1:

1. **Flat areas**: `flat_block_ratio` against `photo_max_flat_blocks` (0.10). Drawings have large
   flat areas; photographs almost none.
2. **Grain**: `noise_level` against `photo_min_noise` (2.0). If the file was JPEG compressed
   (`jpeg_blockiness >= jpeg_blockiness_min`, 1.25), or there is no smooth area left to measure in,
   a low value gives no evidence for a drawing (compression erases grain), so the term is floored
   at 0.
3. **Soft gradients**: `soft_gradient_ratio` against `photo_min_soft_gradient` (0.60).

An image that is nearly all edges (`edge_density >= photo_min_edge_density`, 0.35) is texture or
noise, not a drawing, and takes the photographic evidence from that.

### Confidence and `uncertain`

`confidence = 0.5 + 0.5 * min(1, gap / confidence_full_gap)`, where `gap` is the score of the best
class minus the score of the second. The verdict is `uncertain` when no class has a positive score
or `confidence < uncertain_below` (0.60). Degenerate images are answered directly: no visible pixel
is `photo` with confidence 0.5 (`empty`), a single flat color is `logo` with 0.6 (`single_color`),
and a side under `tiny_side` (8) adds the `tiny` reason and caps the confidence at
`tiny_max_confidence` (0.55).

## Which measures separate which classes

On the local set of real images, aggregated by class (no file names; photo n=1, illustration n=3):

| Measure | Photo | Illustration | Threshold | Margin to the threshold | Verdict |
| --- | --- | --- | --- | --- | --- |
| `noise_level` | 3.0 | 0.34 to 1.05 | 2.0 | 0.97 above for the photo, 0.95 below for the closest illustration | separates, widest margin |
| `soft_gradient_ratio` | 0.73 | 0.18 to 0.52 | 0.60 | 0.13 above, 0.08 below | separates, narrow |
| `flat_block_ratio` | 0.05 | 0.16 to 0.59 | 0.10 | 0.05 below, 0.06 above | separates, narrow |
| quantization PSNR to 32 colors | 35.8 dB | 32.1 to 39.4 dB | none | the photo sits inside the illustration range | does not separate; removed |
| share of gradient energy on hard edges | 0.43 | 0.14 to 0.47 | none | the photo sits inside the illustration range | does not separate; removed |
| `jpeg_blockiness` | 1.0 | 1.0 to 2.1 | 1.25 | not a class separator | kept as a correction: with JPEG artifacts present, low grain is not read as proof of a drawing |

The margins above are for single measures; the final photo-versus-illustration verdict combines
them (the photograph scores +0.20, confidence 0.70; the three illustrations score +0.34 to +0.75,
confidence 0.84 to 1.0). With n=4 these margins say that the thresholds fit these images, not that
they will hold on yours. The classes other than photo and illustration have no real images in the
set: their margins are only those of the synthetic fixtures.

## Robustness

`crates/hasami-core/tests/analyze_robustness.rs` builds a synthetic image of each class and
re-saves, shrinks, adds noise to and crops it. The class must hold (or the verdict must be an
honest `uncertain` that still lists the right class among its two readings), except for the
combinations in the second table, which are documented limits.

| Variation | logo | flat illus. | line art | pixel art | illustration | photo |
| --- | --- | --- | --- | --- | --- | --- |
| JPEG q95 | same | same | same | same | same | same |
| JPEG q80 | same | same | same | same | uncertain (still lists it) | same |
| JPEG q60 | same | same | same | same | same | same |
| 50 % reduction, smooth filter | same | same | same | no (see below) | same | same |
| 50 % reduction, nearest | same | same | same | same | same | same |
| light noise (sigma 0.6 levels) | same | same | same | no (see below) | same | same |
| crop to 70 % | same | same | same | same | same | same |

Documented exceptions, and why:

* **Pixel art reduced with a smooth filter**: the filter blends the colors on every block
  boundary, so the result is no longer pixel art (it reads as a photograph). Reduce pixel art
  with nearest-neighbor.
* **Pixel art with noise**: noise destroys the exact colors and same-color runs that define pixel
  art. It is read as a logo or an illustration, still vectorizable.
* **Grain on a flat drawing** (sigma 1.5 levels, a tenth of what a photograph usually carries): a
  logo becomes `illustration`, a flat illustration or a drawing becomes `photo`. Grain is what a
  photographed or scanned print of a drawing looks like, and the flat-area measure has a fixed
  tolerance (`flat_range`). Between a clean drawing and a grainy one there is a narrow band of
  grain where the verdict is `uncertain`; the tests check that it exists and that the verdict
  never goes back from photo as the grain increases.
* Light noise at sigma 0.6 (rounding or dithering level) is not an exception: the class holds.

Degenerate inputs (a single color, 1x1, 2x1, 5x5, one row or column, very wide, fully
transparent, hidden color under zero alpha, half transparent, soft alpha, grayscale, black, and an
empty image) never panic, always return a confidence in 0.5 to 1.0 and at least one reason. A
transparent logo and its grayscale version, a grayscale line drawing and a grayscale photograph
keep their class.

## Known limits

* **Mixed images**: a drawing pasted over a photograph (or the reverse) is judged by the mean of
  its measures, not by regions, so it lands on one side with a moderate margin instead of
  `uncertain`. There is no per-region measure yet.
* **Photographs recompressed or shrunk hard** lose grain and soft gradients and drift toward
  `illustration`; crops of detailed illustrations drift toward `photo`.
* **Round-numbered geometry** (rectangles whose sides are multiples of a common block) can look
  like enlarged pixel art to the run test. The grid-size and block-change conditions keep coarse
  grids out; an icon made of a handful of big squares is still classified as flat art, which is the
  preset you want for it.
* **Gradient logos** are photographs or illustrations, depending on their grain: tracing them gives
  banded layers.
* **Screenshots and scans of flat artwork** can pass as flat illustrations; whether the trace
  looks good depends on the content.
* **Pixel art needs exact colors**: any resampling with smoothing or lossy re-save of an enlarged
  sprite after the fact disables it (a JPEG re-save of a sprite with large blocks is fine).
* On a 24 MP image the analysis takes a few seconds and about 190 MB, most of it the decoded image.

## Calibrating on your images

Put your images in a folder and write a labels file next to it, one image per line:

```
file,kind
# Lines starting with # and blank lines are ignored. Quote a file name that has a comma.
# kind is one of: logo, flat_illustration, line_art, pixel_art, illustration, photo
# Label what the image really is; do not copy the verdict of `hasami analyze`.
first.png,logo
"a, b.jpg",photo
```

An empty template (only the header and the comments) is accepted. Then:

```
hasami analyze <folder> --labels <labels.csv> [--thresholds <thresholds.json>] [--json]
```

It prints the accuracy (an `uncertain` verdict counts as wrong), the confusion matrix (rows are
your labels, columns the verdicts), the number of labeled images per class with the warning below
5 per class, and every misclassified image with its confidence, the score of the class you
labeled against the best score, the gap, and the measures (flat areas, soft gradients, noise,
JPEG blockiness, edges, colors) that explain it. Files of the folder that have no label are listed
and are not analyzed: the tool never guesses a label. Labels whose file is not in the folder are
listed too. The folder is read without recursion (the file names in the CSV are relative to it),
and every problem in the labels file is reported at once, with its line.

`--thresholds` takes a JSON file with any subset of the `AnalyzeThresholds` fields, for example
`{ "photo_min_noise": 2.5, "uncertain_below": 0.65 }`; a misspelled name is an error. The same
option works on a single image. To see the structure and defaults, read the struct in
`analyze.rs`.
