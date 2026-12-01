#!/usr/bin/env python3
"""Convert 4xNomosUni_span_multijpg (PyTorch) to ONNX and verify the result.

Development tool only: it is not part of the Hasami runtime nor of the Rust CI, and nothing
here is needed to *use* Hasami once the ONNX file exists.

What it does
  1. Downloads the official .pth from the author's GitHub release (or uses --pth) and checks
     its SHA-256 against the value pinned below.
  2. Loads it with spandrel (SPAN architecture) and exports it with torch.onnx.export, with
     dynamic height and width, in fp32. The weights are NOT modified.
  3. Runs the PyTorch model and the ONNX model (ONNX Runtime, CPU) on test images of several
     sizes and fails if the maximum absolute difference is not below --tolerance (1e-3).
  4. Prints the SHA-256 and size of the ONNX file, which is what goes into models.json.

Model credit: 4xNomosUni_span_multijpg by Philip Hofmann (CC BY 4.0).
  https://huggingface.co/Phips/4xNomosUni_span_multijpg
Conversion to ONNX does not change the weights, but CC BY 4.0 still requires crediting the
author and stating that the file was converted (see NOTICE and docs/CONVERT_MODELS.md).

Setup (a throwaway virtual environment is recommended; CPU-only PyTorch is enough):
    python -m venv .venv && . .venv/bin/activate
    pip install --index-url https://download.pytorch.org/whl/cpu torch torchvision
    pip install spandrel onnx onnxruntime numpy

Usage:
    python tools/convert_nomos_to_onnx.py                 # download + convert + verify
    python tools/convert_nomos_to_onnx.py --pth model.pth # use a local .pth
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import urllib.request
import warnings
from pathlib import Path

# Official release asset published by the model's author.
PTH_URL = (
    "https://github.com/Phhofm/models/releases/download/"
    "4xNomosUni_span_multijpg/4xNomosUni_span_multijpg.pth"
)
# SHA-256 of that asset, measured when this script was written. If the author ever replaces
# the file the script stops instead of silently converting something else.
PTH_SHA256 = "3a9037c36de90e7825c030176c8e193dfd7897ef4b5df91b8bdc59ffb6ab65ca"

DEFAULT_OUT = "4xNomosUni_span_multijpg.onnx"
DEFAULT_OPSET = 17
TEST_SIZES = [(64, 64), (97, 131), (33, 200)]  # (height, width): deliberately odd


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download(url: str, dest: Path) -> None:
    print(f"downloading {url}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    partial = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(url) as response, partial.open("wb") as out:
        while chunk := response.read(1 << 20):
            out.write(chunk)
    partial.replace(dest)


def fetch_pth(args: argparse.Namespace) -> Path:
    if args.pth:
        path = Path(args.pth)
    else:
        path = Path(args.cache_dir) / "4xNomosUni_span_multijpg.pth"
        if not path.exists():
            download(PTH_URL, path)
    actual = sha256_of(path)
    if actual != PTH_SHA256:
        sys.exit(
            f"error: {path} has SHA-256 {actual}, expected {PTH_SHA256}.\n"
            "Not the official file the script was written for; refusing to convert it."
        )
    print(f"source weights verified: {path} (sha256 {actual})")
    return path


def test_image(height: int, width: int):
    """Deterministic RGB image in [0, 1] with smooth areas, edges and fine texture."""
    import numpy as np

    rng = np.random.default_rng(1234 + height * 1000 + width)
    y, x = np.mgrid[0:height, 0:width].astype("float32")
    base = np.stack(
        [
            0.5 + 0.5 * np.sin(x / 7.0),
            0.5 + 0.5 * np.cos(y / 5.0),
            (x + y) / float(height + width),
        ]
    )
    edges = (((x // 16 + y // 16) % 2) * 0.4).astype("float32")
    noise = rng.normal(0.0, 0.03, size=base.shape).astype("float32")
    image = np.clip(base * 0.6 + edges[None] + noise, 0.0, 1.0)
    return image[None].astype("float32")  # [1, 3, H, W]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--pth", help="local .pth to convert instead of downloading it")
    parser.add_argument("--out", default=DEFAULT_OUT, help=f"output ONNX file (default {DEFAULT_OUT})")
    parser.add_argument("--cache-dir", default=".cache/hasami-convert", help="where the .pth is downloaded")
    parser.add_argument("--opset", type=int, default=DEFAULT_OPSET)
    parser.add_argument("--tolerance", type=float, default=1e-3, help="max absolute difference allowed")
    args = parser.parse_args()

    # The classic exporter is deliberate (see below); silence its deprecation notice.
    warnings.filterwarnings("ignore", category=DeprecationWarning)

    import numpy as np
    import onnx
    import onnxruntime as ort
    import torch
    from spandrel import ModelLoader

    pth = fetch_pth(args)
    descriptor = ModelLoader().load_from_file(pth)
    if descriptor.architecture.id != "SPAN" or descriptor.scale != 4:
        sys.exit(f"error: expected a SPAN x4 model, got {descriptor.architecture.id} x{descriptor.scale}")
    model = descriptor.model.eval().float()
    print(f"loaded {descriptor.architecture.id} x{descriptor.scale} ({sum(p.numel() for p in model.parameters())} parameters)")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    dummy = torch.from_numpy(test_image(64, 64))
    with torch.no_grad():
        torch.onnx.export(
            model,
            (dummy,),
            str(out),
            input_names=["input"],
            output_names=["output"],
            dynamic_axes={
                "input": {0: "batch", 2: "height", 3: "width"},
                "output": {0: "batch", 2: "out_height", 3: "out_width"},
            },
            opset_version=args.opset,
            dynamo=False,  # classic tracer: stable, plain opset, no onnxscript needed
        )
    onnx.checker.check_model(onnx.load(str(out)))

    session = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"])
    worst = 0.0
    for height, width in TEST_SIZES:
        image = test_image(height, width)
        with torch.no_grad():
            expected = model(torch.from_numpy(image)).numpy()
        (actual,) = session.run(None, {"input": image})
        if actual.shape != (1, 3, height * 4, width * 4) or expected.shape != actual.shape:
            sys.exit(f"error: unexpected output shape {actual.shape} for input {height}x{width}")
        diff = float(np.max(np.abs(expected - actual)))
        worst = max(worst, diff)
        print(f"  {height}x{width} -> {actual.shape[2]}x{actual.shape[3]}: max |torch - onnx| = {diff:.2e}")
    if worst >= args.tolerance:
        sys.exit(f"error: maximum difference {worst:.2e} is not below {args.tolerance:.0e}")

    print(f"\nOK: maximum difference {worst:.2e} < {args.tolerance:.0e}")
    print(f"file:   {out}")
    print(f"size:   {out.stat().st_size} bytes")
    print(f"sha256: {sha256_of(out)}")
    print(
        "\nBefore publishing the file: credit Philip Hofmann (CC BY 4.0), link the original, and state "
        '"converted to ONNX, no weight changes". Then fill sha256, download_url and revision of '
        "`span-4x-nomos` in models.json with the values of the hosted artifact."
    )


if __name__ == "__main__":
    main()
