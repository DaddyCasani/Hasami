# Converting models to ONNX

Hasami runs ONNX models. Some models are published only as PyTorch weights; this page explains
how the upscaling model is converted and how to reproduce it. Nothing here is needed to *use*
Hasami once an ONNX file exists, and none of it is part of the Rust build or CI.

## `span-4x-nomos` (4xNomosUni_span_multijpg)

| | |
|---|---|
| Model | 4xNomosUni_span_multijpg (SPAN architecture, x4) |
| Author | Philip Hofmann (Hugging Face: [Phips](https://huggingface.co/Phips/4xNomosUni_span_multijpg), GitHub: Phhofm; listed on [OpenModelDB](https://openmodeldb.info/models/4x-NomosUni-span-multijpg) under the alias "Helaman") |
| License of the weights | CC BY 4.0 (credit, link to the license, and a statement of changes are required) |
| Source file | `4xNomosUni_span_multijpg.pth` from the author's [GitHub release](https://github.com/Phhofm/models/releases/tag/4xNomosUni_span_multijpg) |
| Source SHA-256 | `3a9037c36de90e7825c030176c8e193dfd7897ef4b5df91b8bdc59ffb6ab65ca` |
| Change made by the conversion | Format only: PyTorch to ONNX. **No weight changes.** |

### Reproduce it

Use a throwaway virtual environment. CPU-only PyTorch is enough; the download is a few hundred
MiB.

```bash
python -m venv .venv && . .venv/bin/activate
pip install --index-url https://download.pytorch.org/whl/cpu torch torchvision
pip install spandrel onnx onnxruntime numpy

python tools/convert_nomos_to_onnx.py
```

The script:

1. downloads the official `.pth` and refuses to continue if its SHA-256 differs from the one
   above (use `--pth FILE` to convert a local copy, which is checked the same way);
2. loads it with [spandrel](https://github.com/chaiNNer-org/spandrel) (architecture `SPAN`, x4)
   and exports it with `torch.onnx.export`: opset 17, fp32, input `[N, 3, H, W]` and output
   `[N, 3, 4H, 4W]` with **dynamic height and width** (needed for tiled inference);
3. runs PyTorch and ONNX Runtime (CPU) on deterministic test images of three odd sizes and
   exits with an error unless the maximum absolute difference is below `1e-3`;
4. prints the size and SHA-256 of the ONNX file.

Result of a run (PyTorch 2.15, ONNX Runtime 1.32, opset 17):

```text
64x64   -> 256x256: max |torch - onnx| = 3.81e-06
97x131  -> 388x524: max |torch - onnx| = 4.71e-06
33x200  -> 132x800: max |torch - onnx| = 3.87e-06
OK: maximum difference 4.71e-06 < 1e-03
```

The ONNX bytes depend on the exporter version, so two people converting the same `.pth` can
get files with different hashes. What matters is the hash of the file that is *published*: that
is the one pinned in `models.json`.

### Use it before it is published

`models.json` lists `span-4x-nomos` with `TODO_VERIFY_SHA256`, `TODO_VERIFY_URL` and
`TODO_VERIFY_REVISION`. Those are deliberate placeholders, not real values: the entry cannot be
downloaded (`hasami upscale` says so) until the file is hosted and the fields are filled in.
Meanwhile, point Hasami at your local file:

```bash
hasami upscale photo.png --model-path 4xNomosUni_span_multijpg.onnx
```

`--model-path` skips the download but not the checks: the ONNX must have `float32` input and
output (as declared in the catalog), a `[N, 3, H, W]` input with dynamic `H` and `W`, and a
x4 output.

### Publish it

1. Host the ONNX file somewhere with immutable, versioned URLs (for example a Hugging Face
   repository, which gives you a commit hash).
2. Next to the file, state the credit and the change, for example:

   > 4xNomosUni_span_multijpg by Philip Hofmann, licensed under CC BY 4.0
   > (https://creativecommons.org/licenses/by/4.0/). Original:
   > https://huggingface.co/Phips/4xNomosUni_span_multijpg. Converted to ONNX; no weight
   > changes.

3. Fill `sha256`, `download_url` and `revision` of `span-4x-nomos` in `models.json` with the
   values of that hosted artifact. For Hugging Face, `download_url` must be
   `https://huggingface.co/<repo>/resolve/<40-hex commit>/<file>` and `revision` that same
   commit; the catalog tests reject anything else. `size_bytes` is optional.
4. Run `cargo test --workspace`. On a `v*` tag the CI also fails while any `TODO_VERIFY_*`
   placeholder remains, so a release cannot ship with the entry unpinned.

### The author's own ONNX files

The author's release also contains ONNX exports (`..._fp32_opset17.onnx`, `..._fp16_opset17.onnx`).
They are a handy cross-check of the converted file, and `--model-path` accepts the fp32 one.
They are not in `models.json`: using them as the default download is a decision about whose
artifact Hasami pins, and it is left open on purpose.

## Adding another model

For a new upscaler with a different architecture, the same pattern applies: export with dynamic
`H` and `W`, compare against the original framework on several odd sizes, and record the
source hash. The catalog entry needs `scale` and `dtype`; Hasami verifies both against the real
ONNX when the model is opened, so a wrong export fails at once with a precise message.
