# Figma import checklist (manual)

**Status: not verified.** The SVG output follows common practice for import-friendly SVG (a
`viewBox`, inline fills, no `<style>`, filters or transforms), but this was not checked against
Figma's documentation or importer, and nobody has opened these files in Figma yet. This checklist is how
to find out. Please report the results (which items failed, with the SVG and a screenshot) so the
output can be fixed; until then, treat "works in Figma" as unconfirmed.

## Prepare the test files

Use your own images, and at least one of each kind below. Keep the originals next to the SVGs.

```bash
hasami analyze logo.png                    # note the type, the colors and the preset it recommends
hasami vectorize logo.png                  # -> logo_vector.svg
hasami vectorize logo.png --colors 4       # same, a smaller palette
hasami vectorize sprite.png                # pixel art (the analysis picks `pixelart`)
hasami vectorize lines.png                 # line art
hasami process logo_on_photo.png --cut --vectorize logo   # an SVG with a transparent background
```

Open the SVG in a text editor first and look at the first lines. Expected shape:

```xml
<svg xmlns="http://www.w3.org/2000/svg" width="512" height="512" viewBox="0 0 512 512">
<g id="layer-1-ffffff">
<path d="..." fill="#ffffff"/>
</g>
```

## In Figma

Import by dragging the `.svg` onto the canvas (or File > Place image). Then:

### 1. It opens

- [ ] The import finishes without an error or a warning dialog.
- [ ] The result is a frame or group at the size in the `width` and `height` attributes
      (check the width and height in the right-hand panel against the SVG).
- [ ] Nothing is cut off at the edges (the `viewBox` matches the drawing).

### 2. Layers are editable

- [ ] The layers panel shows one group per color, named `layer-N-rrggbb` (N counts from 1, the
      bottom layer; `rrggbb` is the fill color).
- [ ] Opening a group shows vector paths (not an embedded image or a single flattened object).
- [ ] Double-click a path: the nodes appear and can be moved.
- [ ] Select a path and change its fill: only that color area changes, and the shape does not
      change size.
- [ ] The number of layers looks reasonable for the artwork (a flat logo has a handful).

### 3. No extra backgrounds

- [ ] Put a colored rectangle behind the imported object: it shows through wherever the original
      was transparent or cut out (the result of `process --cut --vectorize` is the best test).
- [ ] There is no white or black rectangle as the first layer, unless the original image really
      had a white or black background (a plain white-background logo gives a white layer by
      design: delete it and see that the artwork stays intact).
- [ ] Holes (the inside of an `O` or a ring) are open: the background shows through them.

### 4. Colors match

- [ ] Take two or three flat areas and compare the fill hex in Figma with the same pixel in the
      original image (color picker on the original). Flat art should match exactly; a difference
      of a few levels points at a palette that was reduced too much (raise `--colors`).
- [ ] The number of colors is what you expected (the groups in the layers panel list them).
- [ ] No fill uses a gradient, filter, blur or effect (the Effects section is empty).

### 5. Shape fidelity

- [ ] Overlay the original image (50 % opacity) on the vector: edges line up.
- [ ] Curves look smooth, not faceted; corners that were sharp stay sharp.
- [ ] No stray specks or hairlines (raise `--despeckle`, or use `--smooth`, if there are).
- [ ] Pixel art only: pixels are square, sharp, and the sprite is shown at the enlarged size; no
      curves, no blurred edges when zoomed to 800 %.
- [ ] Line art only: strokes are solid black shapes (filled, not strokes), with no gray areas.

### 6. File quality

- [ ] The file size is sensible for the artwork (a flat logo is a few KB). Use `--max-size-kb`
      to be told when it is not.
- [ ] Export the vector from Figma again (SVG) and compare the look: nothing moved.

## Report

Copy this into an issue or a message:

```text
Hasami version / commit:
Figma (desktop or web) and version:
Image kind (logo / flat / lineart / pixelart):  preset used:
Items that failed (numbers from above):
What you saw instead:
SVG and original attached: yes / no
```
