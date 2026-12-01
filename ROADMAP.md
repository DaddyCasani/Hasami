# Roadmap

What is done, what is planned, and what is deliberately not in the catalog yet. For what works today see [README.md](README.md).

## Done

| Phase | Scope |
|-------|-------|
| 0     | Workspace, contracts, `models.json`, CI |
| 1     | Background removal (ONNX Runtime, WebGPU with CPU fallback), model downloads with SHA-256 verification, PNG/WebP export |
| 1.5   | Hardening: device selection and `hasami doctor`, catalog schema v2, resumable downloads, EXIF handling, lossy WebP, batch CLI, credits |
| 1.6   | English/Spanish CLI, bilingual README, catalog cleanup, ICC to sRGB conversion |

## Planned

### Phase 2: upscaling

- Upscaling with RGB and alpha processed separately.
- **Model: `span-4x-nomos`** (4xNomosUni_span_multijpg by Philip Hofmann, CC-BY-4.0, from [Hugging Face](https://huggingface.co/Phips/4xNomosUni_span_multijpg); also listed on [OpenModelDB](https://openmodeldb.info/models/4x-NomosUni-span-multijpg) under the alias Helaman).
  It was removed from `models.json` in Phase 1.6 because it has no ONNX file and no stable download URL, so it could not be downloaded or verified. It comes back to the catalog when all of these are true:
  1. There is an ONNX export of the model (or a reproducible conversion from the original weights).
  2. It is hosted at a stable, pinned URL (an immutable revision or release asset).
  3. The SHA-256 of that exact file is recorded in `models.json`, with its input/output contract checked against the real ONNX file.
  4. Its CC-BY-4.0 attribution is shown to users (see [NOTICE](NOTICE)).
- Until then `hasami upscale` reports "not implemented" and `hasami models list --task upscale` is empty.

### Phase 3: vectorization and more formats

- SVG vectorization with VTracer, cleaned up with oxvg, tuned for Figma.
- AVIF and SVG export.

### Phase 4: desktop app

- Tauri v2 + React + Vite, on top of `hasami-core`.

### Later

- Windows and macOS builds and testing (the code paths exist, but only Linux is tested today).
- Localization of the desktop app, reusing the same English/Spanish approach.
