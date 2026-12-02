# Cutout Troubleshooting Guide

When a subject blends into the background or has style traits that confuse the default segmentation model (`ben2-base`), use this workflow to diagnose and fix the cutout.

## 1. Inspect the image first

Run `hasami analyze` to measure border uniformity, low contrast near the border, and style signals before guessing flags:

```bash
hasami analyze character.png
```

Pay attention to `solid_background`, `low_contrast_subject`, and the suggested `cut_hints` at the bottom of the report.

## 2. Compare models side by side

Different models fail on different domains (photographs vs. anime/illustrations, fine hair vs. hard ink lines). Generate a single contact sheet (`<name>_compare.png`) with all background-removal models side by side on white, black, and checkerboard backgrounds:

```bash
hasami cut character.png --compare ben2-base,birefnet-lite,isnet-anime --out-dir ./out
```

Each row reports the model ID, the active execution provider (`gpu` or `cpu`), and inference time:

- **`ben2-base`**: Default general-purpose cutout model (photographs and mixed content).
- **`birefnet-lite`**: High-detail photographic segmentation; on some GPUs shader limits force automatic fallback to CPU.
- **`isnet-anime`**: Trained for anime and illustrated characters (`skytnt/anime-seg`); preserves dark line art and stylized hair much better than photo models.

Once you see which row looks cleanest, run `hasami cut` directly with `--model <id>`. Note that `_compare` images are automatically skipped when running `hasami cut` over a folder.

## 3. Lift shadows without changing final colors

Dark hair, dark coats, or moody lighting over a dark background often make the model drop parts of the subject or keep noisy halos. Use `--prep shadow-lift` (or `--prep auto` to lift automatically only when the image is predominantly dark):

```bash
hasami cut dark-portrait.jpg --model isnet-anime --prep shadow-lift --prep-strength 0.6 --preview --out-dir ./out
```

- `--prep none|shadow-lift|auto` (default: `none`): `auto` enables shadow lifting when mean luma ≤ `0.35` or median luma ≤ `0.25`.
- `--prep-strength <0..1>` (default: `0.5`): Controls the luminance gamma boost (`gamma = 1 + 2 * strength`) while keeping RGB hue ratios intact.

The lifted image is fed **only to the neural network** to predict a better alpha mask. That mask is then applied to the **original unmodified image**, so your output colors never change.

You can also combine `--compare` and `--prep` to test every model on a lifted input at once:

```bash
hasami cut dark-portrait.jpg --compare ben2-base,birefnet-lite,isnet-anime --prep shadow-lift --out-dir ./out
```

## 4. Use color keying on solid backgrounds

On uniform solid backgrounds (pure black, white, green/blue screen, or flat studio backdrops), color keying can be both faster and sharper than AI segmentation:

```bash
hasami cut sprite.png --method key --preview --out-dir ./out
```

By default `--method auto` inspects the outer border of the image: it switches to `key` automatically only when border coverage is ≥ 80% and dispersion is low, and uses `ai` otherwise (logging the decision and reason). You can force and tune `key` mode directly:

- `--method ai|key|auto` (default: `auto`): Force AI segmentation, border color keying, or automatic selection.
- `--key-color <hex|auto>` (default: `auto`): Use a specific hex color such as `#000000` or `#00ff00`, or `auto` to take the robust median of border samples.
- `--key-tolerance <0..1>` (default: `0.03`): Color distance threshold inside which border-connected pixels become background. Increase slightly (for example `0.06`–`0.10`) for JPEG compression around flat backgrounds.
- `--key-softness <0..1>` (default: `0.03`): Width of the smooth alpha ramp between background and foreground so edges do not alias.

Because keying uses a **border-connected flood fill**, interior regions matching the background color (for instance black pupils or shadows inside a dark outline) remain opaque as long as they are enclosed by the subject. If the background has gradients or heavy noise, `hasami cut --method key` warns you and recommends switching back to `--method ai`.

## 5. Clean up edges (`--decontaminate`, `--shrink`, `--feather`)

If the mask outline is mostly right but leaves a dark or bright fringe:

```bash
hasami cut photo.png --model birefnet-lite --shrink 1 --feather 1 --preview --out-dir ./out
```

- `--decontaminate on|off` (default: `on`): Repairs fringe RGB colors along semi-transparent edges.
- `--shrink <pixels>`: Erodes the mask slightly before feathering to trim thin halos.
- `--feather <pixels>`: Softens hard edges over the given pixel radius.

## 6. Manual touch-up (future desktop app)

When an image mixes difficult compression artifacts, transparent glass, and matching background/subject colors that no automatic pass separates cleanly, manual brush/eraser mask touch-up is planned for the **Phase 4 desktop app** so you can refine the generated alpha mask interactively on top of any automatic cutout.
