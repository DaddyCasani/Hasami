# Hasami (鋏)

**English** | [Español](README.es.md)

## Description

Open-source, local-first and cross-platform (Linux first, then Windows and macOS) toolkit for processing graphic assets:

- AI background removal with auto-trim and optional solid-color backgrounds
- Upscaling with RGB and alpha processed separately (planned)
- Clean SVG vectorization for Figma, using VTracer and oxvg (planned)
- Optimized export to PNG / WebP (available), AVIF / SVG (planned)

It ships a CLI, a native MCP server (stdio) and, in a later phase, a desktop app built with Tauri v2. Everything runs on your machine: no image is ever uploaded anywhere.

### Status

| Phase | Scope                                                                    | State       |
|-------|--------------------------------------------------------------------------|-------------|
| 0     | Workspace, contracts, `models.json`, CI                                  | done        |
| 1     | Background removal (ONNX + WebGPU/CPU), model downloads, PNG/WebP export | **done**    |
| 2     | Upscaling (SPAN x4), RGB and alpha handled separately                    | planned     |
| 3     | Vectorization (VTracer + oxvg), AVIF/SVG export                          | planned     |
| 4     | Desktop app: Tauri v2 + React + Vite                                     | planned     |

The MCP tools `list_images` and `analyze_image` work today; `cut_background`, `upscale`, `vectorize` and `export_assets` keep their final signatures but are not wired to the engine yet. The `upscale` and `vectorize` CLI commands report "not implemented".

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
- No `nasm` or other assembler is needed: AVIF (`ravif`) is built without its optional assembly.
- Network access at build time: `ort` downloads the ONNX Runtime and Dawn (WebGPU) binaries once and caches them.

## Usage

```bash
# List the model catalog and what is already downloaded
hasami models list

# Download a model (about 213 MiB; the SHA-256 is verified against models.json)
hasami models download ben2-base

# Remove the background of one photo, crop to the subject, force the GPU
hasami cut photo.jpg --trim --device gpu
```

The first `cut` downloads the default model automatically if it is missing.

### `hasami cut`

```text
hasami cut <INPUT> [--out <FILE> | --out-dir <DIR>] [--format png|webp|avif] [--quality 90] [--speed 6]
                   [--trim] [--padding 0] [--bg transparent|#ffffff]
                   [--model ben2-base] [--device auto|gpu|cpu] [--lang en|es]
```

| Option        | Meaning                                                                                  |
|---------------|------------------------------------------------------------------------------------------|
| `INPUT`       | A single image, or a folder (every `jpg`, `jpeg`, `png`, `webp` inside; not recursive)   |
| `--out`       | Output **file** (single image only). Cannot be combined with `--out-dir`                 |
| `--out-dir`   | Output **folder**, created if needed. Works for one image or a whole folder              |
| `--format`    | `png` (default), `webp` or `avif`. If omitted it is deduced from the extension of `--out`|
| `--quality`   | 1-100. WebP: default 90, `100` is lossless. AVIF: default 80, always lossy. PNG ignores it |
| `--speed`     | 1-10, AVIF only, default 6: 1 is slowest and smallest, 10 fastest and largest            |
| `--trim`      | Crop the canvas to the bounding box of the non-transparent pixels                        |
| `--padding`   | Extra margin in pixels around the subject (requires `--trim`)                            |
| `--bg`        | `transparent` (default) or a hex color (`#ffffff`, `fff`) to composite onto              |
| `--model`     | Model id from the catalog. Defaults to the default `background_removal` model            |
| `--device`    | `auto` (default), `gpu` or `cpu`. Also readable from the `HASAMI_DEVICE` variable        |
| `--lang`      | Interface language, `en` or `es` (see [Language / Idioma](#language--idioma))            |

Output rules:

- **Nothing is ever overwritten**, neither the original nor an earlier result. Without `--out`/`--out-dir`, results are written next to the source as `<name>_cut.<ext>`; if that file already exists the next free name is used (`<name>_cut_1.<ext>`, `_2`, ...). The same applies to `--out`.
- When scanning a folder (not recursive), files whose name ends in `_cut` are skipped, so previous results are not reprocessed, and nothing inside the `--out-dir` folder is picked up as input. The number of skipped results is reported.
- Folder mode shows progress as `[n/total]`. A failing image does not stop the batch: errors are listed in a summary at the end and the exit code is non-zero.
- Formats are detected from file contents, so a `.jpg` that is really a PNG still loads.
- **EXIF orientation is applied on load**, before any processing, so photos stored sideways by phones and cameras are segmented (and exported) the way you see them. Supported for JPEG, PNG (`eXIf`) and WebP.
- WebP keeps the alpha channel (compressed losslessly) at any `--quality`. AVIF keeps it too (see [AVIF export](#avif-export)).
- **Colors are converted to sRGB on load.** If the input carries an ICC profile that is not sRGB (Display P3, Adobe RGB, a gray profile...), its pixels are converted to sRGB with [moxcms](https://crates.io/crates/moxcms) (pure Rust) before processing. A profile that is equivalent to sRGB leaves the pixels untouched, and an image without a profile is assumed to be sRGB. RGB and gray profiles are supported. If the profile cannot be read or is of an unsupported kind (CMYK, Lab, corrupt data), Hasami prints a warning and continues assuming sRGB. Converted images are processed at 8 bits per channel.
- **No metadata is written to the output.** Files are encoded from raw pixels, so EXIF, GPS location, XMP and ICC profiles from the original are never copied. Together with the previous point, the result is always plain sRGB with no embedded profile.

### AVIF export

`--format avif` (or an `.avif` extension in `--out`) works in `cut`, `upscale` and `process`. It is encoded in pure Rust with [ravif](https://crates.io/crates/ravif) (rav1e), with straight alpha, full-resolution color (4:4:4) and no metadata. A fully opaque image is written without an alpha plane. The file declares sRGB and carries no ICC profile.

How it differs from WebP:

- **It is slow.** The encoder is built without hand-written assembly (that would require `nasm` at build time), and AV1 is a heavy codec. On a 16-megapixel image (4000x4000, 16 threads) the default `--speed 6` took about 8 s, `--speed 3` about 42 s and `--speed 10` about 2.4 s, against 2.8 s for WebP and 5.9 s for PNG. Time grows with the pixel count: for upscaled output prefer `--speed 8` to `10` while iterating, and a lower speed for the final file.
- **It is smaller at the same look.** The same 1024x1024 cutout came out at 720 KiB as PNG, 112 KiB as WebP (`--quality 90`) and 49 KiB as AVIF (`--quality 80`). On clean synthetic gradients PNG is already good, so the gain there is small.
- **It is always lossy.** There is no lossless AVIF mode here, and `--quality 100` is near-lossless, not exact. Use PNG or `--format webp --quality 100` when you need exact pixels. The alpha plane is encoded at `max(--quality, 90)`, because a coarse matte edge is very visible and alpha costs few bytes.
- **Support is newer.** Current browsers and most image tools open AVIF, but some design tools and older software do not; WebP and PNG remain the safe choices for exchange.
- AVIF files are not accepted as input.

### `hasami process`

```text
hasami process <INPUT> [--cut] [--upscale 2|4] [--trim] [--bg ...] [--format png|webp] ...
```

Runs several steps in one go, so the image is decoded once and no intermediate file is written. At least one of `--cut` or `--upscale` is required. It accepts the flags of `cut` (`--decontaminate`, `--shrink`, `--feather`, `--trim`, `--padding`, `--bg`, `--model`) and of `upscale` (`--upscale-model`, `--tile`, `--overlap`, `--alpha-mode`, `--model-path`); flags of a step that is not requested are rejected instead of ignored. Results are written as `<name>_processed.<ext>`. Batch rules are those of `cut`: nothing is overwritten, `*_cut.*`, `*_preview.*`, `*_x2.*`, `*_x4.*` and `*_processed.*` are never taken as input, and failures are listed in a summary.

The order is fixed, and it is the only one that gives good results:

1. **Cut at the original resolution.** The segmentation models work on a downscaled copy anyway, so a larger input only costs time, and cutting first means the upscaler never spends effort on pixels that are thrown away.
2. **Decontaminate before upscaling.** The edge colors are repaired while the halo is still one or two pixels wide; after a 4x upscale it would be a 4-8 pixel band that the network would faithfully sharpen into the result.
3. **Upscale RGB and alpha, then trim and export.** The mask is scaled together with the colors so both stay aligned, trimming is done last on the final pixels so the padding is exact, and `--bg` is composited after the upscale so the network never sees a flat color it could misread as content.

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
hasami doctor [--model ben2-base]
```

Prints the ONNX Runtime build, the compiled features, whether the WebGPU and CPU providers register correctly, and (if the model is downloaded) a benchmark on a synthetic image. For each backend it reports the session load time, the **first run** (on WebGPU this includes shader compilation) and the **steady time** (mean of the next 3 runs), so you can tell one-off warm-up cost from steady-state speed.

## Models and licenses

The source code of Hasami is MIT. The models are separate works with their own authors and licenses; see [NOTICE](NOTICE) for the full credits.

| Model (`id`)             | Task                 | License   | Commercial use        | Origin |
|--------------------------|----------------------|-----------|-----------------------|--------|
| BEN2 Base (`ben2-base`)  | `background_removal` | MIT       | Yes                   | [PramaLLC/BEN2](https://huggingface.co/PramaLLC/BEN2) by Prama LLC ([GitHub](https://github.com/PramaLLC/BEN2)) |
| BiRefNet Lite (`birefnet-lite`) | `background_removal` | MIT | Yes                   | [ZhengPeng7/BiRefNet](https://github.com/ZhengPeng7/BiRefNet) by ZhengPeng7; ONNX export from [onnx-community/BiRefNet_lite-ONNX](https://huggingface.co/onnx-community/BiRefNet_lite-ONNX) |

Please note:

- **Only BEN2 Base is used, and only the open source MIT release.** Prama LLC also offers a larger commercial BEN2 model (BEN2 full, through their API and web demo); it is a different, proprietary product and is **not** included in or supported by Hasami.
- **Model weights are not part of this repository.** They are downloaded on demand, from the original hosts, to your own cache (see [Download behavior](#download-behavior)). Hasami does not redistribute them.
- **Each model keeps its own license.** The MIT license of Hasami's source code does not apply to the weights. If you redistribute a model, or build something on it, you must follow that model's license (for CC-BY-4.0: give credit to the author, link the license and indicate changes).
- **Planned for Phase 2:** the upscaling model `span-4x-nomos` (4xNomosUni_span_multijpg by Philip Hofmann, CC-BY-4.0). It is not in `models.json` because it has no ONNX file or stable download URL yet; see [ROADMAP.md](ROADMAP.md). Its attribution is already recorded in [NOTICE](NOTICE).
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

When a model is opened, Hasami reads the real input/output types and shape from the ONNX file and compares them with the catalog. A mismatch (wrong file, outdated catalog, different precision) is reported as an error before any inference runs. fp16 tensors are supported on both sides.

| Model           | Input         | Normalization                              | Output                                   |
|-----------------|---------------|--------------------------------------------|------------------------------------------|
| `ben2-base`     | 1024x1024 RGB | none (values in `[0, 1]`)                  | fp16 probability, min-max normalized     |
| `birefnet-lite` | 1024x1024 RGB | ImageNet mean `[0.485, 0.456, 0.406]`, std `[0.229, 0.224, 0.225]` | fp32 logits |

BEN2 is the exception to ImageNet normalization: its official ONNX reference script feeds raw `[0, 1]` pixels, so applying mean/std would degrade the mask.

### Cache and configuration

| OS      | Model cache                                   | Optional catalog override                       |
|---------|-----------------------------------------------|-------------------------------------------------|
| Linux   | `~/.local/share/hasami/models`                | `~/.config/hasami/models.json`                  |
| macOS   | `~/Library/Application Support/hasami/models` | `~/Library/Application Support/hasami/models.json` |
| Windows | `%APPDATA%\hasami\data\models`                | `%APPDATA%\hasami\config\models.json`           |

The catalog embedded in the binary is used unless the override file exists, in which case it replaces it entirely (an invalid override is an error, never silently ignored). An override written for an older `schema_version` (for example version 1 from Phase 1) is ignored with a warning and the embedded catalog is used instead. Setting `HASAMI_HOME` moves both data and configuration under that directory.

## Architecture

```text
hasami/
├── models.json               # Official model catalog (no weights)
├── crates/
│   ├── hasami-core/          # Pure engine (no CLI or UI dependency)
│   │   ├── config.rs         #   OS cache paths, Device (auto/gpu/cpu)
│   │   ├── error.rs          #   Typed errors (thiserror, English)
│   │   ├── models.rs         #   Catalog + ModelManager (streaming download, SHA-256)
│   │   ├── runtime.rs        #   ONNX Runtime sessions: WebGPU with CPU fallback
│   │   └── pipeline/
│   │       ├── cut.rs        #   Preprocess, inference, mask, auto-trim, background
│   │       ├── export.rs     #   PNG/WebP export, output path rules
│   │       ├── upscale.rs    #   Contract (Phase 2)
│   │       └── vectorize.rs  #   Contract and presets (Phase 3)
│   ├── hasami-mcp/           # MCP server over stdio (rmcp)
│   └── hasami-cli/           # `hasami` binary (clap)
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
5. Optionally crop to the subject's bounding box plus padding, and optionally composite onto a solid color.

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

They check that each real ONNX file matches its `models.json` contract and that the alpha mask is soft (contains intermediate values, not only 0 and 255). Set `HASAMI_TEST_IMAGE=/path/photo.jpg` to use a real photo instead of the built-in synthetic scene, and `HASAMI_HOME` to use another model cache.

CI (`.github/workflows/ci.yml`) runs on pushes to `main`, pull requests and `v*` tags, with two jobs on `ubuntu-latest`:

- `check`: `cargo fmt --all --check`, `cargo clippy --workspace --all-targets -- -D warnings`, a dedicated step for the EN/ES translation tests (`cargo test -p hasami-cli i18n`, which fails on a missing or orphan key or a hardcoded message), and `cargo test --workspace`.
- `webp`: installs the system packages libwebp needs (`build-essential`, i.e. a C compiler; no system `libwebp` or `pkg-config`), compiles the bundled libwebp, checks that the binary does not link a system libwebp, and runs the WebP export and metadata tests. This is the same requirement listed under [Build requirements](#build-requirements).

On `v*` tags, extra tests fail the run while `models.json` has `TODO_VERIFY_*` placeholders or the `<NOMBRE_TITULAR>` / `<REPO_URL>` placeholders have not been replaced.

## Credits and license

Source code: [MIT](LICENSE), Copyright 2026 `<NOMBRE_TITULAR>` (TODO: the copyright holder's name is pending confirmation). The repository URL in `Cargo.toml` is likewise pending (`<REPO_URL>`). The same placeholders appear in `LICENSE`, `NOTICE`, both READMEs and `Cargo.toml`, a test keeps them consistent, and a `v*` tag fails CI while any is left.

Models keep their original licenses and are credited in [NOTICE](NOTICE):

- BEN2 Base by Prama LLC (MIT).
- BiRefNet Lite by ZhengPeng7 (MIT), ONNX export by onnx-community.
- 4xNomosUni_span_multijpg by Philip Hofmann (CC-BY-4.0), planned for Phase 2 and not in use yet.

Hasami is built on open source libraries such as ONNX Runtime and Dawn, libwebp, the Rust `image` crate, `rav1e` and `ravif` (AVIF) and `moxcms`; see `Cargo.lock` for the full list.
