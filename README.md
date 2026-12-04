# Hasami (鋏)

**English** | [Español](README.es.md)

## Description

Open-source, local-first and cross-platform (Linux first, then Windows and macOS) toolkit for processing graphic assets:

- AI background removal with edge decontamination, auto-trim, a preview sheet and optional solid-color backgrounds
- Upscaling (SPAN x4, 2x or 4x) with RGB and alpha processed separately, tiled so large images fit in memory
- One-step `process`: cut, then upscale, then trim and export
- Image analysis (`analyze`): is it a photo, a logo, flat art, line art, pixel art or an illustration, and which flow suits it
- Clean SVG vectorization meant for Figma (`vectorize`), for logos, flat illustrations, line art, pixel art and digital illustrations
- Optimized export to PNG / WebP / AVIF and SVG

It ships a CLI, a native MCP server (stdio) and, in a later phase, a desktop app built with Tauri v2. Everything runs on your machine: no image is ever uploaded anywhere.

### Status

| Phase | Scope                                                                    | State       |
|-------|--------------------------------------------------------------------------|-------------|
| 0     | Workspace, contracts, `models.json`, CI                                  | done        |
| 1     | Background removal (ONNX + WebGPU/CPU), model downloads, PNG/WebP export | **done**    |
| 2     | Edge quality, upscaling (SPAN x4), `process`, AVIF export                | **done**\* |
| 3     | Image analysis, vectorization (VTracer), SVG export                      | **done**\*\* |
| 4     | Desktop app: Tauri v2 + React + Vite                                     | planned     |

\* The upscaling model is not published as an ONNX file yet, so `hasami upscale` cannot download it: run it with `--model-path` and a file you converted yourself ([docs/CONVERT_MODELS.md](docs/CONVERT_MODELS.md)). Everything else in Phase 2 works out of the box.

\*\* Figma import has not been verified by the author yet: follow [docs/FIGMA_CHECKLIST.md](docs/FIGMA_CHECKLIST.md) and report what you see. The analysis thresholds are provisional: they were set on synthetic images and a handful of real ones, with fewer than 5 per class ([docs/ANALYZE.md](docs/ANALYZE.md)). The tracer, VTracer 1.0.0, is a stable release but only a few days old at the time of writing; it is pinned to that exact version.

The MCP tools `list_images` and `analyze_image` work today; `cut_background`, `upscale`, `vectorize` and `export_assets` keep their final signatures but are not wired to the engine yet (the MCP server was deliberately left untouched in Phases 2 and 3). Use the CLI for vectorizing.

## Installation

Hasami is built from source. Requires Rust 1.92 or newer.

```bash
cargo build --release -p hasami-cli
./target/release/hasami --help
```

### Build requirements

- A Rust toolchain (edition 2024, Rust 1.92 or newer).
- A **C compiler** (`gcc`/`clang`, or MSVC on Windows). WebP export uses [libwebp](https://developers.google.com/speed/webp) through the `webp` crate, which compiles the bundled C sources at build time; no system `libwebp` is needed. The pure-Rust WebP encoder in the `image` crate only supports lossless output, so it cannot honor `--quality`.
  - Ubuntu/Debian: `sudo apt install build-essential` (already present on GitHub's `ubuntu-latest` runners, which is what CI uses).
  - Fedora: `sudo dnf install gcc`.
- `nasm` is **optional**. By default AVIF is built without the encoder's assembly kernels, so only a Rust toolchain is needed. Installing [nasm](https://www.nasm.us/) and building with `--features avif-asm` makes AVIF encoding faster (measured here: about 2x at `--speed 10` and 1.4x at `--speed 6` on a 9-megapixel image, with byte-identical output).
  - Fedora: `sudo dnf install nasm`; Ubuntu/Debian: `sudo apt install nasm`; macOS: `brew install nasm`; Windows: `winget install nasm` (or the installer from nasm.us), then make sure `nasm` is on your `PATH`.
  - Build: `cargo build --release -p hasami-cli --features avif-asm`.
- Network access at build time: `ort` downloads the ONNX Runtime and Dawn (WebGPU) binaries once and caches them.

## Usage

```bash
# List the model catalog and what is already downloaded
hasami models list

# Download a model (about 213 MiB; the SHA-256 is verified against models.json)
hasami models download ben2-base

# Remove the background of one photo, crop to the subject, force the GPU
hasami cut photo.jpg --trim --device gpu

# Same, plus a sheet to check the edge on white, black and a checkerboard
hasami cut photo.jpg --trim --preview

# Upscale 2x with a model file you converted yourself (see docs/CONVERT_MODELS.md)
hasami upscale photo.png --scale 2 --model-path 4xNomosUni_span_multijpg.onnx

# Cut, upscale 4x, trim and write a small AVIF, in one go
hasami process photo.jpg --cut --upscale 4 --trim --format avif --model-path 4xNomosUni_span_multijpg.onnx

# Ask what an image is and whether it can be traced, then trace it to an SVG for Figma
hasami analyze logo.png
hasami vectorize logo.png --colors 6
```

The first `cut` downloads the default model automatically if it is missing.

### `hasami cut`

```text
hasami cut <INPUT> [--out <FILE> | --out-dir <DIR>] [--format png|webp|avif] [--quality 90] [--speed 6]
                   [--decontaminate on|off] [--max-memory 1.5GiB] [--shrink 0] [--feather 0] [--preview]
                   [--trim] [--padding 0] [--bg transparent|#ffffff]
                   [--model ben2-base | --compare <id1,id2,...>]
                   [--prep none|shadow-lift|auto] [--prep-strength 0.5]
                   [--method ai|key|auto] [--key-color auto|#000000] [--key-tolerance 0.03] [--key-softness 0.03]
                   [--device auto|gpu|cpu] [--lang en|es]
```

| Option        | Meaning                                                                                  |
|---------------|------------------------------------------------------------------------------------------|
| `INPUT`       | A single image, or a folder (every `jpg`, `jpeg`, `png`, `webp` inside; not recursive)   |
| `--out`       | Output **file** (single image only). Cannot be combined with `--out-dir`                 |
| `--out-dir`   | Output **folder**, created if needed. Works for one image or a whole folder              |
| `--format`    | `png` (default), `webp` or `avif`. If omitted it is deduced from the extension of `--out`|
| `--quality`   | 1-100. WebP: default 90, `100` is lossless. AVIF: default 80, always lossy. PNG ignores it |
| `--speed`     | 1-10, AVIF only, default 6: 1 is slowest and smallest, 10 fastest and largest. Other formats warn that it is ignored (`--quality` with PNG too) |
| `--decontaminate` | `on` (default) or `off`: repair the colors of the semi-transparent edge ([details](#edge-quality)) |
| `--max-memory`| Memory budget of the edge repair (default `1.5GiB`); larger images are processed in bands |
| `--shrink`    | Erode the mask by this many pixels (default 0), before `--feather`                       |
| `--feather`   | Soften the mask edge over about this many pixels (default 0)                             |
| `--preview`   | Also write `<name>_preview.png`: the cutout on white, black and a checkerboard           |
| `--trim`      | Crop the canvas to the bounding box of the non-transparent pixels                        |
| `--padding`   | Extra margin in pixels around the subject (requires `--trim`)                            |
| `--bg`        | `transparent` (default) or a hex color (`#ffffff`, `fff`) to composite onto              |
| `--model`     | Model id from the catalog (`ben2-base`, `birefnet-lite`, `isnet-anime`). Defaults to the default `background_removal` model |
| `--compare`   | Comma-separated list of model ids to run side by side into a single `<name>_compare.png` sheet (white, black, checkerboard columns with model, device, and time per row) |
| `--prep`      | `none` (default), `shadow-lift` or `auto`: brighten dark areas **only for model input** (`auto` triggers when dark); final cutout preserves original RGB colors |
| `--prep-strength` | Strength in `0..1` (default `0.5`) for `--prep shadow-lift` / `auto`                |
| `--method`    | `auto` (default), `ai` or `key`: use AI segmentation, solid-background border keying, or auto-select from border uniformity (always logged) |
| `--key-color` | Background key color as `auto` (default, robust border median) or hex (`#000000`)       |
| `--key-tolerance` | Distance tolerance in `0..1` (default `0.03`) for border-connected flood fill in `key` mode |
| `--key-softness`  | Edge ramp width in `0..1` (default `0.03`) for smooth transitions in `key` mode     |
| `--device`    | `auto` (default), `gpu` or `cpu`. Also readable from the `HASAMI_DEVICE` variable        |
| `--lang`      | Interface language, `en` or `es` (see [Language / Idioma](#language--idioma))            |

Output rules:

- **Nothing is ever overwritten**, neither the original nor an earlier result. Without `--out`/`--out-dir`, results are written next to the source as `<name>_cut.<ext>`; if that file already exists the next free name is used (`<name>_cut_1.<ext>`, `_2`, ...). The same applies to `--out`.
- When scanning a folder (not recursive), files whose name ends in `_cut`, `_preview`, `_compare`, `_vector`, or `_upscaled` (including numbered variants) are skipped, so previous results are not reprocessed, and nothing inside the `--out-dir` folder is picked up as input. The number of skipped results is reported.

#### When a cutout goes wrong

See [docs/CUT_TIPS.md](docs/CUT_TIPS.md) for the full troubleshooting workflow:

```bash
hasami analyze character.png
hasami cut character.png --compare ben2-base,birefnet-lite,isnet-anime --out-dir ./out
hasami cut dark-subject.jpg --model isnet-anime --prep shadow-lift --preview --out-dir ./out
hasami cut sprite.png --method key --key-tolerance 0.05 --preview --out-dir ./out
```
- Folder mode shows progress as `[n/total]`. A failing image does not stop the batch: errors are listed in a summary at the end and the exit code is non-zero.
- Formats are detected from file contents, so a `.jpg` that is really a PNG still loads.
- **EXIF orientation is applied on load**, before any processing, so photos stored sideways by phones and cameras are segmented (and exported) the way you see them. Supported for JPEG, PNG (`eXIf`) and WebP.
- WebP keeps the alpha channel (compressed losslessly) at any `--quality`. AVIF keeps it too (see [AVIF export](#avif-export)).
- **Colors are converted to sRGB on load.** If the input carries an ICC profile that is not sRGB (Display P3, Adobe RGB, a gray profile...), its pixels are converted to sRGB with [moxcms](https://crates.io/crates/moxcms) (pure Rust) before processing. A profile that is equivalent to sRGB leaves the pixels untouched, and an image without a profile is assumed to be sRGB. RGB and gray profiles are supported. If the profile cannot be read or is of an unsupported kind (CMYK, Lab, corrupt data), Hasami prints a warning and continues assuming sRGB. Converted images are processed at 8 bits per channel.
- **No metadata is written to the output.** Files are encoded from raw pixels, so EXIF, GPS location, XMP and ICC profiles from the original are never copied. Together with the previous point, the result is always plain sRGB with no embedded profile.

### Edge quality

The edge pixels of a cutout are a mix of subject and old background, `a*F + (1-a)*B`, and the RGB stored in the file still contains that old background. On the original photo it is invisible; on a new background it shows as a halo (a green rim on a subject shot over grass).

- **`--decontaminate`** (on by default) replaces the color of semi-transparent pixels with an estimate of the true foreground color `F`. The method is Blur-Fusion (Marco Forte, ["Approximate Fast Foreground Colour Estimation"](https://doi.org/10.1109/ICIP42928.2021.9506164), ICIP 2021): pure Rust, linear in the number of pixels and with no linear solver. It approximates the multilevel estimator of Germer et al. (ICPR 2020), which is more exact but much heavier. Alpha is never changed, fully opaque pixels stay bit-exact, and the file always holds straight (non-premultiplied) alpha. It runs in sRGB, not in linear light. Working memory is the main cost: measured peak is about 28 `f32` planes of the image (about 2.9 GiB for 24 megapixels), so see `--max-memory` below.
- **`--max-memory <SIZE>`** (default `1.5GiB`, accepts `512MiB`, `2GiB`, plain bytes) caps that memory. When the estimate (image plus 32 planes) exceeds it, the image is repaired in horizontal bands that overlap by the reach of the filters, and the result equals the whole-image one (at most 1 level of difference in the tests). A 24 MP image under the default limit peaked at about 1.4 GiB in the test suite. A limit too small for even a 16-row band is exceeded with a warning in the log rather than failing.
- Measured on a synthetic red disc with a soft 4 px edge photographed over green (`cargo test -p hasami-core --release decontaminate_removes -- --nocapture`): the mean error of the edge pixels once composited on white went from **28.8 levels to 1.7** (out of 255).
- **`--shrink <px>`** erodes the mask, which removes a thin light or dark rim that is part of the mask itself; **`--feather <px>`** softens the edge afterwards. Both default to 0 (off).

The `--preview` sheet puts the final cutout on white, black and a checkerboard (labels in the interface language, panels scaled down to at most 480 px). Halos and holes that hide on one background show on another. It is written next to the main output as `<name>_preview.png`, never overwrites, and `*_preview.*` files are never taken as input when a folder is processed.

### `hasami upscale`

```text
hasami upscale <INPUT> [--scale 2|4] [--out <FILE> | --out-dir <DIR>] [--format png|webp|avif]
                       [--tile 256] [--overlap 16] [--alpha-mode lanczos|model]
                       [--model span-4x-nomos | --model-path <FILE>] [--device auto|gpu|cpu]
```

| Option         | Meaning                                                                                 |
|----------------|-----------------------------------------------------------------------------------------|
| `--scale`      | `4` (default, the model's native factor) or `2`                                         |
| `--tile`       | Side in pixels of the windows fed to the model (default 256). Smaller uses less memory  |
| `--overlap`    | Overlap between neighboring windows (default 16, must be below half of `--tile`)        |
| `--alpha-mode` | `lanczos` (default) or `model`, see below                                               |
| `--model`      | Upscaling model id from the catalog (default `span-4x-nomos`)                           |
| `--model-path` | Use this local ONNX file instead of the catalog download                                |

`--out`, `--out-dir`, `--format`, `--quality`, `--speed` and the batch rules are those of `cut`. Results are written as `<name>_x4.<ext>` or `<name>_x2.<ext>`, and `*_x2.*`, `*_x4.*`, `*_cut.*`, `*_preview.*` and `*_processed.*` are never taken as input. The output may have at most 400 megapixels.

How it works:

- **Tiled inference.** The image is cut into windows (256 px, 16 px overlap) and the model output of each window is blended with a linear ramp across the overlap, so no seams are visible. The result is assembled one band of rows at a time, so memory grows with the window, not with the image. On the real model, the default tiling differs from running the whole image at once by at most 0 levels in the test image; tile 64 with overlap 16 by 7 levels, and tile 64 without overlap by 48, which is why the overlap exists.
- **If the GPU runs out of buffer space,** the tile is halved (down to 64 px) with a warning. With `--device auto`, if that is not enough, Hasami finishes on the CPU. This path is covered by unit tests with injected failures; it has not been triggered by a real GPU limit on the author's hardware.
- **`--scale 2` runs the model at 4x and shrinks the result with Lanczos3 in linear light**, so the downscale averages light the way a camera does instead of darkening fine detail.
- **RGB and alpha are separate.** RGB always goes through the model. For alpha, the default is **`lanczos`**. `model` sends alpha through the network as a grey image. Both were compared on synthetic mattes with a known ground truth (`cargo test -p hasami-core --release --test real_upscale -- --ignored --nocapture`):

  | Matte        | Mode      | PSNR vs. ground truth | Opaque pixels kept at 255 | Leak into the background |
  |--------------|-----------|-----------------------|---------------------------|--------------------------|
  | Hard shapes  | `model`   | 32.7 dB               | 29.3 %                    | 1.9 %                    |
  | Hard shapes  | `lanczos` | 27.0 dB               | 83.1 %                    | 4.8 %                    |
  | Soft disc    | `model`   | 45.4 dB               | 19.5 %                    | 0.15 %                   |
  | Soft disc    | `lanczos` | 59.0 dB               | 98.8 %                    | 0.35 %                   |

  The model sharpens hard edges (+5.7 dB) but turns most of the solid interior slightly translucent, and loses on soft mattes (-13.6 dB). On real BEN2 mattes it was only about 1 dB better and still left 74-90 % of the interior pixels at 229-254 instead of 255. A matte that is no longer fully opaque inside is a visible defect, and `model` costs a second network pass, so `lanczos` is the default. Use `--alpha-mode model` for graphics with crisp, hard edges.
- **Timing.** On an Intel Iris Xe laptop, 1000x1000 to 4000x4000: the CPU took 9.6 s (first run) and 9.8 s (second), WebGPU 17.4 s and 11.5 s (the first run includes shader compilation); the outputs differ by at most 1 level. The integrated GPU is not faster than the CPU here, so `--device cpu` is a fair choice on such machines. These are the model times; PNG encoding of a 16-megapixel result adds several seconds more.

### AVIF export

`--format avif` (or an `.avif` extension in `--out`) works in `cut`, `upscale` and `process`. It is encoded in pure Rust with [ravif](https://crates.io/crates/ravif) (rav1e), with straight alpha, full-resolution color (4:4:4) and no metadata. A fully opaque image is written without an alpha plane. The file declares sRGB and carries no ICC profile.

How it differs from WebP:

- **It is slow.** By default the encoder is built without hand-written assembly (that requires `nasm` at build time, see [Build requirements](#build-requirements); with `--features avif-asm` it is roughly 1.4x to 2x faster), and AV1 is a heavy codec. The timings below are for the default build. On a 16-megapixel image (4000x4000, 16 threads) the default `--speed 6` took about 8 s, `--speed 3` about 42 s and `--speed 10` about 2.4 s, against 2.8 s for WebP and 5.9 s for PNG. Time grows with the pixel count: for upscaled output prefer `--speed 8` to `10` while iterating, and a lower speed for the final file.
- **It is smaller at the same look.** The same 1024x1024 cutout came out at 720 KiB as PNG, 112 KiB as WebP (`--quality 90`) and 49 KiB as AVIF (`--quality 80`). On clean synthetic gradients PNG is already good, so the gain there is small.
- **It is always lossy.** There is no lossless AVIF mode here, and `--quality 100` is near-lossless, not exact. Use PNG or `--format webp --quality 100` when you need exact pixels. The alpha plane is encoded at `max(--quality, 90)`, because a coarse matte edge is very visible and alpha costs few bytes.
- **Support is newer.** Current browsers and most image tools open AVIF, but some design tools and older software do not; WebP and PNG remain the safe choices for exchange.
- AVIF files are not accepted as input.

### `hasami process`

```text
hasami process <INPUT> [--cut] [--upscale 2|4] [--trim] [--bg ...] [--format png|webp] ...
```

Runs several steps in one go, so the image is decoded once and no intermediate file is written. At least one of `--cut`, `--upscale` or `--vectorize` is required (see [`hasami vectorize`](#hasami-vectorize) for the last one). It accepts the flags of `cut` (`--decontaminate`, `--shrink`, `--feather`, `--trim`, `--padding`, `--bg`, `--model`) and of `upscale` (`--upscale-model`, `--tile`, `--overlap`, `--alpha-mode`, `--model-path`); flags of a step that is not requested are rejected instead of ignored. Results are written as `<name>_processed.<ext>`. Batch rules are those of `cut`: nothing is overwritten, `*_cut.*`, `*_preview.*`, `*_x2.*`, `*_x4.*` and `*_processed.*` are never taken as input, and failures are listed in a summary.

The order is fixed, and it is the only one that gives good results:

1. **Cut at the original resolution.** The segmentation models work on a downscaled copy anyway, so a larger input only costs time, and cutting first means the upscaler never spends effort on pixels that are thrown away.
2. **Decontaminate before upscaling.** The edge colors are repaired while the halo is still one or two pixels wide; after a 4x upscale it would be a 4-8 pixel band that the network would faithfully sharpen into the result.
3. **Upscale RGB and alpha, then trim and export.** The mask is scaled together with the colors so both stay aligned, trimming is done last on the final pixels so the padding is exact, and `--bg` is composited after the upscale so the network never sees a flat color it could misread as content.

### `hasami analyze`

```text
hasami analyze <INPUT> [--json] [--thresholds JSON]
hasami analyze <FOLDER> --labels CSV [--json] [--thresholds JSON]
```

Measures the image and says what it is, with a confidence, whether it is worth vectorizing, the recommended preset and the reasons in plain words. It tells seven verdicts apart, each with its flow:

| Type | Flow |
| --- | --- |
| photo | `hasami cut`, then export WebP or AVIF |
| logo | `hasami vectorize --preset logo` |
| flat illustration | `hasami vectorize --preset flat` |
| line art | `hasami vectorize --preset lineart` |
| pixel art | `hasami vectorize --preset pixelart` |
| illustration (digital art, anime, cel shading, painting, game art) | `hasami cut` (WebP or AVIF), or `hasami vectorize --preset illustration` (the SVG is large) |
| uncertain | the two closest readings are listed with the flow of each; choose a preset yourself |

```text
logo.png (512x512 px)
Type: logo (confidence 75 %)
Vectorizable: yes (recommended preset: logo)

Why:
  - Only 4 significant flat colors; 92.7 % of the image is perfectly flat.
  - A plain background (67.5 % in one color, 0 % transparent) around compact shapes.
```

`--json` prints the same result with English keys, for scripts. The measurements, thresholds and their limits are in [docs/ANALYZE.md](docs/ANALYZE.md). The classification is a heuristic with provisional thresholds (the real images used to set them are fewer than 5 per class), so treat a low confidence, or an `uncertain` verdict, as "look at it yourself".

With `--labels` the argument is a folder and the command checks the analysis against **your** labels (a CSV with `file,kind` lines): accuracy, a confusion matrix, the number of images per class (with a warning below 5 per class) and every misclassified image with its scores and measures. Files without a label are listed, never guessed. `--thresholds` loads an `AnalyzeThresholds` JSON (any subset of fields) to try other thresholds without recompiling. The folder calibration format and `SOURCES.md` license policy are documented in [docs/ANALYZE.md](docs/ANALYZE.md#calibrating-on-your-images).

### `hasami calibrate` & image policy

```bash
hasami calibrate <FOLDER> [--thresholds JSON] [--write JSON] [--json]
hasami calibrate <FOLDER> --check-sources [--publish-fixtures tests/fixtures/real]
```

Evaluates and calibrates `analyze` on a `<folder>/<class>/` hierarchy (`logo`, `flat`, `lineart`, `pixelart`, `illustration`, `photo`) with no CSV needed:

- **Honest 70% / 30% split**: each class is partitioned deterministically by file `SHA-256` into adjustment (70%) and test (30%) sets. Threshold search runs **only** on the adjustment set; precision/recall, confusion matrix, robustness drops (JPEG 60/80/95, 50% scale, 70% crop), and candidate measure acceptance are evaluated **only** on the held-out test set. Classes under 5 images are left uncalibrated (`< 8` warns of an unreliable split), and numbers on the adjustment set must never be read as generalization. Nothing is written unless `--write <json>` is passed.
- **Image policy**: third-party test images remain strictly local (`hasami-test/`, `hasami-tests/`, `samples/`, `calibration/` are gitignored). `--check-sources` audits `SOURCES.md` files and rejects any image missing declared license metadata; `--publish-fixtures` copies **only verified CC0 or Public Domain** files into `tests/fixtures/real/` together with `LICENSES.md`.

### `hasami vectorize`

```text
hasami vectorize <INPUT> [--preset logo|flat|lineart|pixelart|illustration|photo-poster] [--colors N]
                 [--precision DECIMALS] [--smooth] [--despeckle PX] [--max-size-kb KB] [--force]
```

Traces an image, or every `jpg`/`jpeg`/`png`/`webp` in a folder, to `<name>_vector.svg`. The image is analyzed first: without `--preset` the recommended preset is used (and announced), and an image that the analysis rejects (a photo) is **not traced**; the message explains why and suggests the alternative flow. An `uncertain` image is not traced either unless you pass `--preset`; the message then lists the two readings and the flow of each. Batch rules are those of `cut`: nothing is overwritten, `*_cut.*`, `*_preview.*` and `*_vector.*` are never taken as input, and failures are listed in a summary.

| Preset | For | Notes |
| --- | --- | --- |
| `logo` | few flat colors | 8 colors, clean curves |
| `flat` | flat illustration | 24 colors |
| `lineart` | thin strokes | black and white with an adaptive threshold, no paper rectangle; `--colors` does not apply |
| `pixelart` | sprites | exact square pixels, no curves, original colors; `--smooth` does not apply |
| `illustration` | digital art with shading | 32 colors (16 to 48 work best), speckle filter, smooth curves; the SVG is large (hundreds of KiB); recommended by `analyze` for illustrations |
| `photo-poster` | explicit opt-in | 16 colors; always warns that the SVG is large; needs `--force` for a photo |

`--colors N` (2-256) caps the palette, `--precision` sets the decimals of path coordinates (0-4; fewer decimals, smaller file), `--smooth` simplifies curves more, `--despeckle PX` drops patches smaller than PX x PX pixels, `--max-size-kb` warns when the SVG is larger (the file is still written) and `--force` traces an image that the analysis rejects, which also needs an explicit `--preset`. Flags that a preset cannot use are reported, not ignored silently.

The SVG is written for Figma: a `viewBox`, one `<g id="layer-N-rrggbb">` group per color layer, fills as attributes on every path, and no `<style>`, classes, comments, `<metadata>`, filters or transforms. An image with transparency (for example the output of `cut`) gives an SVG with a transparent background and no background rectangle. Alpha is hardened first, so soft semi-transparent edges become hard edges in the SVG. How it works and why VTracer 1.0.0 and not oxvg: [docs/VECTORIZE.md](docs/VECTORIZE.md).

`hasami process <INPUT> [--cut] [--upscale 2|4] --vectorize <PRESET>` does the cut and the upscale first, then analyzes and traces the result (`<name>_vector.svg`). `--format`, `--quality` and `--speed` are rejected with `--vectorize`, and the tracing flags above are rejected without it.

**Limitations.** Photos give heavy SVGs that rarely look like the photo (in the tests a 256 px synthetic photo traced with `photo-poster` was more than 100 times larger than a logo of the same size), which is why they are refused by default. Gradients become bands of flat color. Whether Figma imports the result as expected has not been verified; see [docs/FIGMA_CHECKLIST.md](docs/FIGMA_CHECKLIST.md).

#### Which flow to use

| You have | Do this | Result |
| --- | --- | --- |
| A photo of a product or a person | `hasami process photo.jpg --cut --trim --format webp` (or `avif`) | A transparent raster file, small and exact |
| A logo, an icon or a flat illustration | `hasami vectorize logo.png`, then import the SVG into Figma | Editable shapes, one layer per color |
| A digital illustration (anime, cel shading, painting, game art) | `hasami process art.png --cut --format webp`, or `hasami vectorize art.png --preset illustration` | A small raster, or a large SVG with the shading as flat layers |
| A logo with a background to remove first | `hasami process logo.png --cut --vectorize logo` | An SVG with a transparent background |
| Not sure | `hasami analyze image.png` | The type and the reasons |

### Other commands

```bash
hasami models list [--task background_removal|upscale]
hasami models download <id> [--force]     # alias: pull
hasami models verify <id>
hasami models path <id>
hasami mcp                                # MCP server over stdio
```

Add `-v` for Hasami logs, `-vv` to also see ONNX Runtime/WebGPU details. With `-v`, errors also show their English technical detail.

## Language / Idioma

The command-line messages (progress, summaries, warnings, errors, and the output of `hasami doctor` and `hasami models`) are available in English and Spanish. English is the base language.

The language is chosen in this order, first match wins:

1. The `HASAMI_LANG` environment variable (`en` or `es`).
2. The global `--lang en|es` flag.
3. The system locale: `LC_ALL`, then `LANG` (for example `es_ES.UTF-8` selects Spanish).
4. English, if none of the above names a supported language.

```bash
hasami models list                    # system language
hasami --lang es doctor               # Spanish
HASAMI_LANG=en hasami --lang es cut photo.jpg   # English: the variable wins over the flag
```

`HASAMI_LANG` deliberately takes precedence over `--lang`, so a script or CI job can pin the language for a whole session. A value that is not `en` or `es` is skipped and the next source is tried.

What is **not** translated:

- `--help` output. It is generated by clap at build time from the code and is English only; translating it reasonably would need a second help layer, which is not worth the weight. Everything else on the command line is localized.
- Log output (`-v`), JSON keys, MCP tool names and descriptions, and `models.json`.
- The technical detail of errors: Hasami shows a localized message and, only with `-v`, the original English error for debugging.

The messages live in two catalogs, [`crates/hasami-cli/locales/en.json`](crates/hasami-cli/locales/en.json) and [`es.json`](crates/hasami-cli/locales/es.json). A test fails if a key exists in one language but not the other, if a key is unused, or if a user-facing message is hardcoded in the code.

## GPU acceleration and `hasami doctor`

`hasami-core` builds `ort` v2 with the `webgpu` feature. WebGPU runs on Dawn, which uses Vulkan on Linux, Direct3D 12 on Windows and Metal on macOS.

| `--device` | Behavior                                                                                       |
|------------|------------------------------------------------------------------------------------------------|
| `auto`     | Try WebGPU. If it cannot be registered, or fails during inference, fall back to CPU. The reason is logged (`-v`) and the CPU fallback is announced |
| `gpu`      | Require WebGPU. Fails with a clear error instead of falling back                               |
| `cpu`      | CPU only                                                                                       |

Every `cut` run prints the execution provider that ended up active:

```text
Model: ben2-base | execution provider: webgpu (--device gpu)
```

Notes:

- Some GPUs have lower limits than some models need. For example, BiRefNet Lite fails on WebGPU on an Intel Iris Xe (a shader needs 17 storage buffers, the limit is 16). With `--device auto` Hasami detects the failure and finishes on CPU; with `--device gpu` it reports the error. BEN2 runs fine on the same GPU.
- On Linux the binary loads `libwebgpu_dawn.so` at runtime. The build adds `$ORIGIN` and `$ORIGIN/../lib` to the rpath, so keep that library next to the `hasami` executable (Cargo already places it in `target/<profile>/`) or in `../lib` when installing the binary elsewhere. On Windows put the DLL next to the `.exe`.
- A working Vulkan driver is required for the GPU path (see below).

### Checking Vulkan and forcing CPU

```bash
# Linux: the GPU must appear here (package vulkan-tools / vulkan-utils)
vulkaninfo --summary

# Force CPU for one run, or for the whole shell session
hasami cut photo.jpg --device cpu
export HASAMI_DEVICE=cpu
```

If `--device gpu` fails, the error explains what to check (Vulkan driver, access to `/dev/dri`) and suggests `--device cpu`. With `--device auto` you never get that error: Hasami uses the CPU and logs why (run with `-v`).

### `hasami doctor`

```bash
hasami doctor [--model ben2-base] [--upscale-model-path <file>] [--save]
```

Prints the ONNX Runtime build, the compiled features, whether the WebGPU and CPU providers register correctly, and (if the model is downloaded) a benchmark on a synthetic image. For each backend it reports the session load time, the **first run** (on WebGPU this includes shader compilation) and the **steady time** (mean of the next 3 runs), so you can tell one-off warm-up cost from steady-state speed. It benchmarks background removal and, if an upscaling model is downloaded (or given with `--upscale-model-path`), upscaling too.

**`--save`** stores the faster device of each measured task (steady time; the GPU must win by more than 10 %, otherwise the CPU is saved) in `preferences.json` inside the configuration directory (`~/.config/hasami/` on Linux, see [Cache and configuration](#cache-and-configuration)). From then on `--device auto` follows it for that task and prints a notice saying so: a saved `cpu` runs on the CPU, a saved `gpu` keeps the usual WebGPU-first behavior with the CPU fallback. An explicit `--device gpu` or `--device cpu` (or `HASAMI_DEVICE=gpu|cpu`) is never overridden, and without a saved preference nothing changes. Delete the file, or run `--save` again after a driver or hardware change, to reset it. An unreadable file is ignored with a warning.

## Models and licenses

The source code of Hasami is MIT. The models are separate works with their own authors and licenses; see [NOTICE](NOTICE) for the full credits.

| Model (`id`)             | Task                 | License   | Commercial use        | Origin |
|--------------------------|----------------------|-----------|-----------------------|--------|
| BEN2 Base (`ben2-base`)  | `background_removal` | MIT       | Yes                   | [PramaLLC/BEN2](https://huggingface.co/PramaLLC/BEN2) by Prama LLC ([GitHub](https://github.com/PramaLLC/BEN2)) |
| BiRefNet Lite (`birefnet-lite`) | `background_removal` | MIT | Yes                   | [ZhengPeng7/BiRefNet](https://github.com/ZhengPeng7/BiRefNet) by ZhengPeng7; ONNX export from [onnx-community/BiRefNet_lite-ONNX](https://huggingface.co/onnx-community/BiRefNet_lite-ONNX) |
| IS-Net Anime (`isnet-anime`) | `background_removal` | Apache-2.0* | Yes*            | [skytnt/anime-seg](https://huggingface.co/skytnt/anime-seg) by SkyTNT ([GitHub](https://github.com/SkyTNT/anime-segmentation)). *See nuance below (weights license & dataset provenance) |
| 4xNomosUni SPAN (`span-4x-nomos`) | `upscale`          | CC-BY-4.0 | Yes, with attribution | [Phips/4xNomosUni_span_multijpg](https://huggingface.co/Phips/4xNomosUni_span_multijpg) by Philip Hofmann ([OpenModelDB](https://openmodeldb.info/models/4x-NomosUni-span-multijpg)). **Credit required; converted to ONNX, no weight changes** |

Please note:

- **Only BEN2 Base is used, and only the open source MIT release.** Prama LLC also offers a larger commercial BEN2 model (BEN2 full, through their API and web demo); it is a different, proprietary product and is **not** included in or supported by Hasami.
- **`isnet-anime` weight license nuance & training data provenance.** Both the code repo (`SkyTNT/anime-segmentation`) and the Hugging Face model card (`skytnt/anime-seg`) declare `Apache-2.0`. In HF community discussion #4 requesting explicit weight-license confirmation for `isnetis.onnx`, the author replied *"The model is also licensed under Apache-2.0."* and updated the model card metadata, though that thread remains open and no standalone `LICENSE` file sits in the HF repo. Additionally, the provenance and copyright status of the anime images used in the training dataset (`AniSeg` + `character_bg_seg_data`) are not clarified. Review these points if you plan to redistribute weights or use them commercially.
- **Model weights are not part of this repository.** They are downloaded on demand, from the original hosts, to your own cache (see [Download behavior](#download-behavior)). Hasami does not redistribute them.
- **Each model keeps its own license.** The MIT license of Hasami's source code does not apply to the weights. If you redistribute a model, or build something on it, you must follow that model's license (for CC-BY-4.0: give credit to the author, link the license and indicate changes).
- **4xNomosUni requires attribution.** CC-BY-4.0 means you must credit Philip Hofmann, link the license and say what was changed: here, *converted to ONNX, no weight changes*. [NOTICE](NOTICE) and the `attribution` field of the catalog entry carry that text; keep it if you redistribute the file or publish results.
- **The 4xNomosUni ONNX file is not published yet.** The catalog entry exists, but its `sha256`, `download_url` and `revision` are explicit `TODO_VERIFY_*` placeholders, so `hasami models download span-4x-nomos` refuses to run and says why. Reproduce the file with [docs/CONVERT_MODELS.md](docs/CONVERT_MODELS.md) and use `--model-path`.
- Always check the current license of a model before redistributing it or its outputs.

### Download behavior

- Bytes are written to `<file>.part`; only after the SHA-256 of the complete file is verified is it renamed atomically to its final name. A `.part` file is never treated as an installed model (`hasami models list` shows it as `partial (resumable)`).
- An interrupted download is resumed with an HTTP `Range` request when the server supports it (and the catalog has a real SHA-256 to validate the result). Otherwise it restarts from zero.
- Connect and read timeouts are enforced, and transient failures (network errors, `408`, `429`, `5xx`) are retried up to 3 attempts with exponential backoff (1 s, 2 s). Other HTTP errors such as `404` fail immediately.
- A real SHA-256 that does not match deletes the partial file and fails; the model is never installed. If an entry still has the `TODO_VERIFY_SHA256` placeholder, the file is kept, the computed SHA-256 is printed and a warning says the model is **unverified**.
- `hasami models download <id>` always prints the computed SHA-256.
- Hugging Face URLs must be of the form `/resolve/<commit>/<file>` and match the entry's `revision` (a full 40-character commit, never `main`). `models.json` is rejected otherwise.
- CI runs on `v*` tags too. On a tag (`GITHUB_REF=refs/tags/*`) a test fails if any catalog entry still contains a `TODO_VERIFY_*` placeholder, so a release cannot ship with unpinned models.

### Model I/O contract (`schema_version` 2)

Each model is trained with its own input normalization and tensor types, so the contract lives in the catalog rather than in code. Every `background_removal` entry declares:

| Field          | Meaning                                                              |
|----------------|----------------------------------------------------------------------|
| `input_size`   | `[height, width]` of the model input                                 |
| `mean`, `std`  | Per-channel RGB normalization applied after scaling to `[0, 1]`      |
| `output`       | `logits` (sigmoid is applied) or `probability` (used as is)          |
| `dtype`        | `{ "input": "fp32"\|"fp16", "output": "fp32"\|"fp16" }` of the ONNX graph |
| `revision`     | Immutable upstream revision (Hugging Face commit)                    |
| `file_name`    | Local file name inside the model cache                               |

`upscale` entries declare `scale` (the native factor, 4 for SPAN) and `dtype` instead of the normalization fields, and Hasami checks the real ONNX file for a `[N, 3, H, W]` float input with dynamic `H` and `W` and a `scale` times larger output.

When a model is opened, Hasami reads the real input/output types and shape from the ONNX file and compares them with the catalog. A mismatch (wrong file, outdated catalog, different precision) is reported as an error before any inference runs. fp16 tensors are supported on both sides.

| Model           | Input         | Normalization                              | Output                                   |
|-----------------|---------------|--------------------------------------------|------------------------------------------|
| `ben2-base`     | 1024x1024 RGB | none (values in `[0, 1]`)                  | fp16 probability, min-max normalized     |
| `birefnet-lite` | 1024x1024 RGB | ImageNet mean `[0.485, 0.456, 0.406]`, std `[0.229, 0.224, 0.225]` | fp32 logits |
| `isnet-anime`   | 1024x1024 RGB | none (values in `[0, 1]`)                  | fp32 probability (Sigmoid inside ONNX)   |
| `span-4x-nomos` | any size (tiled), RGB in `[0, 1]` | none                        | fp32 RGB, 4x the input size              |

BEN2 is the exception to ImageNet normalization: its official ONNX reference script feeds raw `[0, 1]` pixels, so applying mean/std would degrade the mask.

### Cache and configuration

| OS      | Model cache                                   | Optional catalog override                       |
|---------|-----------------------------------------------|-------------------------------------------------|
| Linux   | `~/.local/share/hasami/models`                | `~/.config/hasami/models.json`                  |
| macOS   | `~/Library/Application Support/hasami/models` | `~/Library/Application Support/hasami/models.json` |
| Windows | `%APPDATA%\hasami\data\models`                | `%APPDATA%\hasami\config\models.json`           |

The catalog embedded in the binary is used unless the override file exists, in which case it replaces it entirely (an invalid override is an error, never silently ignored). An override written for an older `schema_version` (for example version 1 from Phase 1) is ignored with a warning and the embedded catalog is used instead. Setting `HASAMI_HOME` moves both data and configuration under that directory. The same configuration directory holds `preferences.json`, written by `hasami doctor --save` (see above).

## Architecture

```text
hasami/
├── models.json               # Official model catalog (no weights)
├── tools/convert_nomos_to_onnx.py  # Dev-only: PyTorch -> ONNX converter (not part of the build)
├── docs/CONVERT_MODELS.md    # How the upscaling ONNX is reproduced and published
├── docs/ANALYZE.md, CUT_TIPS.md, VECTORIZE.md, FIGMA_CHECKLIST.md  # Heuristics, troubleshooting, tracing, Figma test
├── crates/
│   ├── hasami-core/          # Pure engine (no CLI or UI dependency)
│   │   ├── config.rs         #   OS cache paths, Device (auto/gpu/cpu)
│   │   ├── error.rs          #   Typed errors (thiserror, English)
│   │   ├── models.rs         #   Catalog + ModelManager (streaming download, SHA-256)
│   │   ├── runtime.rs        #   ONNX Runtime sessions: WebGPU with CPU fallback
│   │   └── pipeline/
│   │       ├── cut.rs        #   Preprocess, shadow lift, inference, mask, decontamination, trim, background
│   │       ├── key.rs        #   Border color keying and auto method selection
│   │       ├── preview.rs    #   White / black / checkerboard preview and compare sheets
│   │       ├── export.rs     #   PNG/WebP/AVIF export, output path rules
│   │       ├── upscale.rs    #   Tiled super-resolution, alpha modes, scale 2/4
│   │       ├── analyze.rs    #   Image statistics, clean overlap guard, 3x3 mixed tiling, classification
│   │       ├── calibration.rs #  Folder/SOURCES audit, 70/30 split, coordinate search, ablation, test robustness
│   │       └── vectorize.rs  #   VTracer tracing, presets, Figma-oriented SVG (+ vectorize/)
│   ├── hasami-mcp/           # MCP server over stdio (rmcp)
│   └── hasami-cli/           # `hasami` binary (clap)
│       ├── src/upscale_cmd.rs, process_cmd.rs  #   `hasami upscale` and `hasami process`
│       ├── src/analyze_cmd.rs, calibrate_cmd.rs, vectorize_cmd.rs  #   `hasami analyze`, `calibrate`, and `vectorize`
│       ├── src/i18n.rs       #   Language detection and message lookup
│       ├── src/errors.rs     #   Typed error -> localized message
│       └── locales/          #   en.json, es.json
└── apps/desktop/             # Phase 4: Tauri v2 + React + Vite
```

`hasami-cli`, `hasami-mcp` and the future Tauri app depend on `hasami-core`; `hasami-core` depends on none of them.

The background-removal pipeline (`pipeline::cut::cut_background`):

1. Resize to the model input (Lanczos3), normalize, build an NCHW `[1, 3, H, W]` `f32` tensor.
2. Run the ONNX session. FP32 and FP16 outputs are both accepted.
3. Apply sigmoid when the output holds logits, optionally min-max normalize, and resize the mask back to the original size with bilinear filtering.
4. Use the mask as the alpha channel (multiplied with any existing alpha).
5. Optionally erode and feather the mask, repair the edge colors (decontaminate), crop to the subject's bounding box plus padding, and composite onto a solid color.

`CutSession` wraps a session and implements the `auto` fallback: if WebGPU fails during inference, it rebuilds the session on CPU and retries the same image.

## Development

```bash
cargo fmt --all --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
```

The default test suite needs no network access and no model files. End-to-end inference is covered with a tiny ONNX graph generated in memory (FP32 and FP16 variants), and the downloader is tested against a local HTTP server.

Tests that run the **real models** are marked `#[ignore]` and are not part of CI. Run them by hand (they download the models into your cache if missing, ~200 MiB each, and take a minute):

```bash
cargo test -p hasami-core --release --test real_model -- --ignored --nocapture
# or: cargo test --workspace --release -- --ignored
```

They check that each real ONNX file matches its `models.json` contract and that the alpha mask is soft (contains intermediate values, not only 0 and 255). The upscaling tests (`--test real_upscale`) need `HASAMI_UPSCALE_MODEL=/path/to/model.onnx` and check tiling against the whole image, compare the two alpha modes and time the GPU against the CPU. Set `HASAMI_TEST_IMAGE=/path/photo.jpg` to use a real photo instead of the built-in synthetic scene, and `HASAMI_HOME` to use another model cache.

CI (`.github/workflows/ci.yml`) runs on pushes to `main`, pull requests and `v*` tags, with two jobs on `ubuntu-latest`:

- `check`: `cargo fmt --all --check`, `cargo clippy --workspace --all-targets -- -D warnings`, a dedicated step for the EN/ES translation tests (`cargo test -p hasami-cli i18n`, which fails on a missing or orphan key or a hardcoded message), and `cargo test --workspace`.
- `webp`: installs the system packages libwebp needs (`build-essential`, i.e. a C compiler; no system `libwebp` or `pkg-config`), compiles the bundled libwebp, checks that the binary does not link a system libwebp, and runs the WebP export and metadata tests. This is the same requirement listed under [Build requirements](#build-requirements).

On `v*` tags, extra tests fail the run while `models.json` has `TODO_VERIFY_*` placeholders or the `<NOMBRE_TITULAR>` / `<REPO_URL>` placeholders have not been replaced.

## Credits and license

Source code: [MIT](LICENSE), Copyright 2026 `<NOMBRE_TITULAR>` (TODO: the copyright holder's name is pending confirmation). The repository URL in `Cargo.toml` is likewise pending (`<REPO_URL>`). The same placeholders appear in `LICENSE`, `NOTICE`, both READMEs and `Cargo.toml`, a test keeps them consistent, and a `v*` tag fails CI while any is left.

Models keep their original licenses and are credited in [NOTICE](NOTICE):

- BEN2 Base by Prama LLC (MIT).
- BiRefNet Lite by ZhengPeng7 (MIT), ONNX export by onnx-community.
- IS-Net Anime (`isnet-anime`) by SkyTNT (Apache-2.0; training-data copyright/provenance unclarified — see [NOTICE](NOTICE)).
- 4xNomosUni_span_multijpg by Philip Hofmann (CC-BY-4.0), used for upscaling. Converted to ONNX, no weight changes.

Hasami is built on open source libraries such as ONNX Runtime and Dawn, libwebp, the Rust `image` crate, `rav1e` and `ravif` (AVIF), `moxcms` and [VTracer](https://github.com/visioncortex/vtracer) (vectorization, MIT OR Apache-2.0); see `Cargo.lock` for the full list.
