# Roadmap

What is done, what is planned, and what is deliberately not in the catalog yet. For what works today see [README.md](README.md).

## Done

| Phase | Scope |
|-------|-------|
| 0     | Workspace, contracts, `models.json`, CI |
| 1     | Background removal (ONNX Runtime, WebGPU with CPU fallback), model downloads with SHA-256 verification, PNG/WebP export |
| 1.5   | Hardening: device selection and `hasami doctor`, catalog schema v2, resumable downloads, EXIF handling, lossy WebP, batch CLI, credits |
| 1.6   | English/Spanish CLI, bilingual README, catalog cleanup, ICC to sRGB conversion |
| 2     | Edge quality (`--decontaminate`, `--shrink`, `--feather`, `--preview`), tiled upscaling with SPAN x4 (`hasami upscale`), `hasami process`, AVIF export |

## Open item from Phase 2

**Publish the converted ONNX of `span-4x-nomos`** (4xNomosUni_span_multijpg by Philip Hofmann, CC-BY-4.0; also listed on [OpenModelDB](https://openmodeldb.info/models/4x-NomosUni-span-multijpg) under the alias Helaman). The conversion is reproducible with [`tools/convert_nomos_to_onnx.py`](tools/convert_nomos_to_onnx.py) (see [docs/CONVERT_MODELS.md](docs/CONVERT_MODELS.md)) and `hasami upscale --model-path` already works with it. The catalog entry in `models.json` stays unpinned (explicit `TODO_VERIFY_*` placeholders, so `hasami models download span-4x-nomos` refuses) until all of these are true:

1. The ONNX file is hosted at a stable, pinned URL (an immutable revision or release asset), with the credit to the author and the note "converted to ONNX, no weight changes" next to it.
2. The SHA-256 of that exact file is recorded in `models.json`, together with the URL and the revision.
3. `cargo test --workspace` passes with those values (a `v*` tag fails CI while placeholders remain).

## Planned

### Phase 3: vectorization and more formats

- SVG vectorization with VTracer, cleaned up with oxvg, tuned for Figma.
- SVG export.

### Phase 4: desktop app

- Tauri v2 + React + Vite, on top of `hasami-core`.

### Later

- Windows and macOS builds and testing (the code paths exist, but only Linux is tested today).
- Localization of the desktop app, reusing the same English/Spanish approach.
