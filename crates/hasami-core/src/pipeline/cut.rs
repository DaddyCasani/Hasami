//! Background removal: segmentation with an ONNX model (BEN2 / BiRefNet), auto-trim and
//! optional composition over a solid color.
//!
//! Flow of [`cut_background`]:
//!
//! All pre/postprocessing comes from the [`SegmentationSpec`] of the chosen model (`models.json`);
//! there are no constants in the code. When a [`CutSession`] is opened, the real ONNX types and
//! shape are compared with that contract ([`verify_session_io`]).
//!
//! 1. **Preprocessing**: RGB, resize to `[height, width]` (Lanczos3), per-channel normalization and
//!    an NCHW `[1, 3, H, W]` tensor in `f32` or `f16` depending on the model ([`preprocess`]).
//! 2. **Inference** with `ort`; the first output is taken as the mask.
//! 3. **Postprocessing**: sigmoid if logits, optional min-max normalization, conversion to `u8` and
//!    resize of the mask to the original size ([`postprocess_mask`]).
//! 4. Optional **shrink** and **feather** of the mask ([`refine_mask`]); the mask becomes the alpha
//!    channel of the original image ([`apply_mask`]).
//! 5. **Edge decontamination** of semi-transparent pixels ([`decontaminate`]).
//! 6. **Auto-trim** to the subject's bounding box ([`auto_trim`]) and optional solid **background**
//!    ([`composite_over`]).

use std::str::FromStr;

use std::{
    borrow::Cow,
    path::{Path, PathBuf},
};

use image::{DynamicImage, GrayImage, Rgba, RgbaImage, imageops::FilterType};
use ort::{
    inputs,
    session::Session,
    value::{DynValue, Tensor, TensorElementType, ValueType},
};

use super::key::KeyOptions;
use crate::{
    config::Device,
    error::{HasamiError, Result},
    models::{Dtype, OutputKind, SegmentationSpec},
    runtime::{Backend, create_session_with_backend},
};

/// Parses `#rgb`, `#rrggbb` (with or without `#`) into `[r, g, b]`.
pub(crate) fn parse_hex_rgb(s: &str) -> Result<[u8; 3]> {
    let hex = s.trim();
    let hex = hex.strip_prefix('#').unwrap_or(hex);
    let invalid = || HasamiError::InvalidColor(s.to_owned());
    if !hex.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err(invalid());
    }
    let nibble = |i: usize| u8::from_str_radix(&hex[i..=i], 16).map_err(|_| invalid());
    let byte = |i: usize| u8::from_str_radix(&hex[i..i + 2], 16).map_err(|_| invalid());
    match hex.len() {
        3 => Ok([nibble(0)? * 17, nibble(1)? * 17, nibble(2)? * 17]),
        6 => Ok([byte(0)?, byte(2)?, byte(4)?]),
        _ => Err(invalid()),
    }
}

/// Background of the final image.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Background {
    /// Real alpha channel (default).
    #[default]
    Transparent,
    /// Composited over an opaque RGB color.
    Solid([u8; 3]),
}

impl FromStr for Background {
    type Err = HasamiError;

    /// Accepts `transparent`, `none`, `#rgb`, `#rrggbb` (with or without `#`).
    fn from_str(s: &str) -> Result<Self> {
        let t = s.trim();
        if t.eq_ignore_ascii_case("transparent") || t.eq_ignore_ascii_case("none") {
            return Ok(Self::Transparent);
        }
        Ok(Self::Solid(parse_hex_rgb(s)?))
    }
}

/// Preprocessing applied **only** to the copy fed to the segmentation model; the output mask is
/// always applied to the original image colors.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PrepMode {
    /// Pass the original colors unchanged (default).
    #[default]
    None,
    /// Lift dark shadows via a luminance-preserving gamma curve before inference.
    ShadowLift,
    /// Apply [`Self::ShadowLift`] when the image is predominantly dark (see [`PrepThresholds`]).
    Auto,
}

/// Objective thresholds deciding when [`PrepMode::Auto`] treats an image as predominantly dark.
///
/// An image triggers shadow lifting when both its median Rec.709 luminance is below
/// `max_median_luma` (at least half the pixels lie in the shadows) and its overall mean luminance
/// is below `max_mean_luma`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PrepThresholds {
    /// Maximum mean Rec.709 luminance in `[0, 1]` to count as predominantly dark.
    pub max_mean_luma: f64,
    /// Maximum median Rec.709 luminance in `[0, 1]` to count as predominantly dark.
    pub max_median_luma: f64,
}

impl Default for PrepThresholds {
    fn default() -> Self {
        Self {
            max_mean_luma: 0.35,
            max_median_luma: 0.25,
        }
    }
}

/// Luminance summary used by [`PrepMode::Auto`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LumaStats {
    pub mean_luma: f64,
    pub median_luma: f64,
}

/// Background-removal options (independent of the model).
#[derive(Debug, Clone, PartialEq)]
pub struct CutOptions {
    /// Crops the canvas to the subject's bounding box.
    pub trim: bool,
    /// Margin in pixels around the subject after the trim (added as extra canvas).
    pub padding: u32,
    /// A pixel belongs to the subject if its alpha is **greater** than this threshold (0 = any alpha).
    pub trim_alpha_threshold: u8,
    /// Transparent or composited over a solid color.
    pub background: Background,
    /// Replaces the colors of semi-transparent pixels with an estimate of the true foreground
    /// color, removing the halo of the original background ([`decontaminate`]).
    pub decontaminate: bool,
    /// Erodes the mask by this many pixels (0 = off), before feathering.
    pub shrink: u32,
    /// Softens the mask edge; the transition is about this many pixels wide (0 = off).
    pub feather: u32,
    /// Memory budget in bytes for the edge decontamination (image included). Above it the image
    /// is processed in horizontal bands ([`decontaminate_with_limit`]).
    pub max_memory: u64,
    /// Preprocessing applied only to the model input copy (`none`, `shadow-lift` or `auto`).
    pub prep: PrepMode,
    /// Strength of shadow lifting in `[0.0, 1.0]` (gamma = `1.0 + 2.0 * strength`).
    pub prep_strength: f32,
    /// Thresholds used by [`PrepMode::Auto`].
    pub prep_thresholds: PrepThresholds,
    /// Color-keying parameters (used when `key` is selected).
    pub key: KeyOptions,
}

impl Default for CutOptions {
    fn default() -> Self {
        Self {
            trim: false,
            padding: 0,
            trim_alpha_threshold: 0,
            background: Background::Transparent,
            decontaminate: true,
            shrink: 0,
            feather: 0,
            max_memory: DEFAULT_MAX_MEMORY,
            prep: PrepMode::None,
            prep_strength: 0.5,
            prep_thresholds: PrepThresholds::default(),
            key: KeyOptions::default(),
        }
    }
}

/// Human-readable name of a tensor type for error messages.
pub(crate) fn element_type_label(ty: TensorElementType) -> String {
    match ty {
        TensorElementType::Float32 => "fp32".into(),
        TensorElementType::Float16 => "fp16".into(),
        other => format!("{other:?}"),
    }
}

pub(crate) fn dtype_matches(ty: TensorElementType, expected: Dtype) -> bool {
    matches!(
        (ty, expected),
        (TensorElementType::Float32, Dtype::Fp32) | (TensorElementType::Float16, Dtype::Fp16)
    )
}

/// Compares the real ONNX types and shape with the `models.json` contract.
///
/// Detects, before the first inference, a wrong file, an outdated catalog
/// or a model exported with another precision. Dynamic dimensions (`-1`) are not compared.
pub fn verify_session_io(session: &Session, spec: &SegmentationSpec) -> Result<()> {
    let mismatch = |msg: String| Err(HasamiError::ModelSpecMismatch(msg));

    let input = session
        .inputs()
        .first()
        .ok_or_else(|| HasamiError::ModelSpecMismatch("the model declares no inputs".into()))?;
    let ValueType::Tensor { ty, shape, .. } = input.dtype() else {
        return mismatch(format!("input `{}` is not a tensor", input.name()));
    };
    if !dtype_matches(*ty, spec.dtype.input) {
        return mismatch(format!(
            "input `{}` is {} but the catalog declares dtype.input = {}",
            input.name(),
            element_type_label(*ty),
            spec.dtype.input
        ));
    }
    let [h, w] = spec.input_size.map(i64::from);
    let expected = [-1, 3, h, w];
    let compatible = shape.len() == 4
        && shape
            .iter()
            .zip(expected)
            .skip(1)
            .all(|(actual, want)| *actual < 0 || *actual == want);
    if !compatible {
        return mismatch(format!(
            "input `{}` has shape {:?} but the catalog declares [1, 3, {h}, {w}] (input_size = [height, width])",
            input.name(),
            &shape[..]
        ));
    }

    let output = session
        .outputs()
        .first()
        .ok_or_else(|| HasamiError::ModelSpecMismatch("the model declares no outputs".into()))?;
    let ValueType::Tensor { ty, .. } = output.dtype() else {
        return mismatch(format!("output `{}` is not a tensor", output.name()));
    };
    if !dtype_matches(*ty, spec.dtype.output) {
        return mismatch(format!(
            "output `{}` is {} but the catalog declares dtype.output = {}",
            output.name(),
            element_type_label(*ty),
            spec.dtype.output
        ));
    }
    Ok(())
}

/// Converts the image into a flattened NCHW `[1, 3, H, W]` tensor (`f32`).
///
/// `[H, W] = spec.input_size`; each channel is scaled to `[0, 1]` and normalized with
/// `(v - mean) / std`.
pub fn preprocess(input: &DynamicImage, spec: &SegmentationSpec) -> Vec<f32> {
    let [height, width] = spec.input_size;
    let resized = image::imageops::resize(&input.to_rgb8(), width, height, FilterType::Lanczos3);
    let plane = (height as usize) * (width as usize);
    let mut data = vec![0.0f32; 3 * plane];
    for (i, pixel) in resized.pixels().enumerate() {
        for c in 0..3 {
            let v = f32::from(pixel[c]) / 255.0;
            data[c * plane + i] = (v - spec.mean[c]) / spec.std[c];
        }
    }
    data
}

/// Converts the raw model output into a `[0, 1]` mask.
///
/// `logits` go through a sigmoid; `probability` is left as is. With `min_max_normalize`, the
/// range is rescaled to `[0, 1]`. NaNs are treated as 0.
pub fn postprocess_mask(raw: &[f32], spec: &SegmentationSpec) -> Vec<f32> {
    let mut mask: Vec<f32> = raw
        .iter()
        .map(|v| if v.is_nan() { 0.0 } else { *v })
        .collect();

    if spec.output == OutputKind::Logits {
        for v in &mut mask {
            *v = 1.0 / (1.0 + (-*v).exp());
        }
    }

    if spec.min_max_normalize {
        let (min, max) = mask
            .iter()
            .fold((f32::MAX, f32::MIN), |(lo, hi), v| (lo.min(*v), hi.max(*v)));
        if max > min {
            let range = max - min;
            for v in &mut mask {
                *v = (*v - min) / range;
            }
        }
    }

    for v in &mut mask {
        *v = v.clamp(0.0, 1.0);
    }
    mask
}

/// `[0, 1]` mask (row by row, `w * h`) to an 8-bit image.
fn mask_to_gray(width: u32, height: u32, mask: &[f32]) -> Result<GrayImage> {
    let bytes: Vec<u8> = mask.iter().map(|v| (v * 255.0).round() as u8).collect();
    GrayImage::from_raw(width, height, bytes)
        .ok_or_else(|| HasamiError::ModelOutput("inconsistent mask dimensions".into()))
}

/// Extracts a tensor as `f32`, also accepting FP16 outputs (BEN2 exports in FP16).
pub(crate) fn extract_f32(value: &DynValue) -> Result<(Vec<i64>, Cow<'_, [f32]>)> {
    if let Ok((shape, data)) = value.try_extract_tensor::<f32>() {
        return Ok((shape.iter().copied().collect(), Cow::Borrowed(data)));
    }
    let (shape, data) = value.try_extract_tensor::<half::f16>().map_err(|_| {
        HasamiError::ModelOutput(format!(
            "unsupported output type ({:?}); expected float32 or float16",
            value.dtype()
        ))
    })?;
    Ok((
        shape.iter().copied().collect(),
        Cow::Owned(data.iter().map(|v| v.to_f32()).collect()),
    ))
}

/// Builds the input tensor in the type the model declares (f32 or f16).
fn input_tensor(data: Vec<f32>, spec: &SegmentationSpec) -> Result<DynValue> {
    let [h, w] = spec.input_size.map(i64::from);
    let shape = [1i64, 3, h, w];
    Ok(match spec.dtype.input {
        Dtype::Fp32 => Tensor::from_array((shape, data))?.into_dyn(),
        Dtype::Fp16 => {
            let half: Vec<half::f16> = data.into_iter().map(half::f16::from_f32).collect();
            Tensor::from_array((shape, half))?.into_dyn()
        }
    })
}

/// Runs the model and returns the mask at the native resolution of its output.
fn infer_mask(
    input: &DynamicImage,
    session: &mut Session,
    spec: &SegmentationSpec,
) -> Result<GrayImage> {
    let input_name = session
        .inputs()
        .first()
        .ok_or_else(|| HasamiError::ModelOutput("the model declares no inputs".into()))?
        .name()
        .to_owned();

    let tensor = input_tensor(preprocess(input, spec), spec)?;
    let outputs = session.run(inputs![input_name.as_str() => tensor])?;

    let (shape, raw) = extract_f32(&outputs[0])?;
    if shape.len() < 2 {
        return Err(HasamiError::ModelOutput(format!(
            "expected at least 2 dimensions, got shape {shape:?}"
        )));
    }
    let h = shape[shape.len() - 2];
    let w = shape[shape.len() - 1];
    if h <= 0 || w <= 0 || (h as usize) * (w as usize) != raw.len() {
        return Err(HasamiError::ModelOutput(format!(
            "expected a single-channel mask (shape [1, 1, H, W]), got shape {shape:?}"
        )));
    }

    let mask = postprocess_mask(&raw, spec);
    mask_to_gray(w as u32, h as u32, &mask)
}

/// Applies `mask` as the alpha channel of `original`, rescaling the mask to its size.
///
/// If the original image already had transparency, both alphas are multiplied.
pub fn apply_mask(original: &DynamicImage, mask: &GrayImage) -> RgbaImage {
    let mut rgba = original.to_rgba8();
    let (w, h) = rgba.dimensions();
    let resized;
    let mask = if mask.dimensions() == (w, h) {
        mask
    } else {
        resized = image::imageops::resize(mask, w, h, FilterType::Triangle);
        &resized
    };
    for (pixel, m) in rgba.pixels_mut().zip(mask.pixels()) {
        let a = u16::from(pixel[3]) * u16::from(m[0]);
        pixel[3] = ((a + 127) / 255) as u8;
    }
    rgba
}

// ---------------------------------------------------------------------------------------
// Edge quality: mask refinement and foreground color estimation
// ---------------------------------------------------------------------------------------

/// Resizes `mask` to `w x h` (a no-op if it already has that size).
fn fit_mask(mask: &GrayImage, w: u32, h: u32) -> GrayImage {
    if mask.dimensions() == (w, h) {
        mask.clone()
    } else {
        image::imageops::resize(mask, w, h, FilterType::Triangle)
    }
}

/// Applies `opts.shrink` (erosion) and then `opts.feather` (soft edge) to the mask.
pub fn refine_mask(mask: &GrayImage, opts: &CutOptions) -> GrayImage {
    let mut out = if opts.shrink > 0 {
        erode(mask, opts.shrink)
    } else {
        mask.clone()
    };
    if opts.feather > 0 {
        // The visible transition spans roughly +/- 2 sigma.
        out = image::imageops::blur(&out, opts.feather as f32 / 2.0);
    }
    out
}

/// Grayscale erosion by `px` pixels. It alternates a 3x3 cross and a 3x3 square, which gives a
/// near-circular (octagonal) structuring element. The image border does not erode the mask.
pub fn erode(mask: &GrayImage, px: u32) -> GrayImage {
    let (w, h) = (mask.width() as usize, mask.height() as usize);
    let mut cur = mask.as_raw().clone();
    let mut next = vec![0u8; cur.len()];
    for step in 0..px {
        let square = step % 2 == 1;
        for y in 0..h {
            let (y0, y1) = (y.saturating_sub(1), (y + 1).min(h - 1));
            for x in 0..w {
                let (x0, x1) = (x.saturating_sub(1), (x + 1).min(w - 1));
                let mut m = cur[y * w + x]
                    .min(cur[y * w + x0])
                    .min(cur[y * w + x1])
                    .min(cur[y0 * w + x])
                    .min(cur[y1 * w + x]);
                if square {
                    m = m
                        .min(cur[y0 * w + x0])
                        .min(cur[y0 * w + x1])
                        .min(cur[y1 * w + x0])
                        .min(cur[y1 * w + x1]);
                }
                next[y * w + x] = m;
            }
        }
        std::mem::swap(&mut cur, &mut next);
        if cur == next {
            break;
        }
    }
    GrayImage::from_raw(mask.width(), mask.height(), cur).expect("same dimensions")
}

/// Normalized box blur (mean over a `(2r+1)^2` window, clamped at the borders), separable and
/// independent of `r` in cost.
fn box_blur(src: &[f32], w: usize, h: usize, r: usize) -> Vec<f32> {
    let mut tmp = vec![0f32; w * h];
    let mut prefix = vec![0f64; w + 1];
    for y in 0..h {
        let row = &src[y * w..(y + 1) * w];
        for x in 0..w {
            prefix[x + 1] = prefix[x] + f64::from(row[x]);
        }
        for x in 0..w {
            let (lo, hi) = (x.saturating_sub(r), (x + r + 1).min(w));
            tmp[y * w + x] = ((prefix[hi] - prefix[lo]) / (hi - lo) as f64) as f32;
        }
    }
    let mut out = vec![0f32; w * h];
    let mut col = vec![0f64; w];
    for y in 0..=r.min(h - 1) {
        for x in 0..w {
            col[x] += f64::from(tmp[y * w + x]);
        }
    }
    for y in 0..h {
        let (lo, hi) = (y.saturating_sub(r), (y + r + 1).min(h));
        let n = (hi - lo) as f64;
        for x in 0..w {
            out[y * w + x] = (col[x] / n) as f32;
        }
        if y + r + 1 < h {
            for x in 0..w {
                col[x] += f64::from(tmp[(y + r + 1) * w + x]);
            }
        }
        if y >= r {
            for x in 0..w {
                col[x] -= f64::from(tmp[(y - r) * w + x]);
            }
        }
    }
    out
}

/// One Blur-Fusion pass on a single channel. Returns the new foreground estimate (clamped to
/// `[0, 1]`) and the blurred background estimate.
fn blur_fusion_pass(
    img: &[f32],
    fg: &[f32],
    bg: &[f32],
    alpha: &[f32],
    blurred_alpha: &[f32],
    (w, h, r): (usize, usize, usize),
) -> (Vec<f32>, Vec<f32>) {
    const EPS: f32 = 1e-5;
    let fa: Vec<f32> = fg.iter().zip(alpha).map(|(f, a)| f * a).collect();
    let b1a: Vec<f32> = bg.iter().zip(alpha).map(|(b, a)| b * (1.0 - a)).collect();
    let blurred_fa = box_blur(&fa, w, h, r);
    let blurred_b1a = box_blur(&b1a, w, h, r);
    let mut new_f = vec![0f32; img.len()];
    let mut new_b = vec![0f32; img.len()];
    for i in 0..img.len() {
        let a = alpha[i];
        let bf = blurred_fa[i] / (blurred_alpha[i] + EPS);
        let bb = blurred_b1a[i] / (1.0 - blurred_alpha[i] + EPS);
        new_b[i] = bb;
        new_f[i] = (bf + a * (img[i] - a * bf - (1.0 - a) * bb)).clamp(0.0, 1.0);
    }
    (new_f, new_b)
}

/// Default budget of [`decontaminate_with_limit`]: 1.5 GiB.
pub const DEFAULT_MAX_MEMORY: u64 = 3 << 29;

/// Peak number of `f32` image-sized planes alive during [`decontaminate`], measured with the
/// peak resident memory of the process (3 shared planes for alpha and its two blurs, plus the
/// working set of three channel threads of about 9 planes each, rounded up).
pub const DECONTAMINATE_PLANES: u64 = 32;

/// Smallest number of output rows of a band, whatever the budget says.
const MIN_BAND_ROWS: usize = 16;

/// Filter radii of the two Blur-Fusion passes for an image whose longest side is `max_dim`.
fn blur_fusion_radii(max_dim: usize) -> (usize, usize) {
    ((max_dim / 10).clamp(8, 90), (max_dim / 170).clamp(2, 8))
}

/// Estimated bytes needed by [`decontaminate`] on a `width x height` image: the pixels plus
/// [`DECONTAMINATE_PLANES`] planes of `f32` (`width * height * 4` bytes each).
pub fn decontaminate_memory(width: u32, height: u32) -> u64 {
    let pixels = u64::from(width) * u64::from(height);
    pixels * 4 + pixels * 4 * DECONTAMINATE_PLANES
}

/// Estimates the true foreground color of semi-transparent pixels and writes it into `img`,
/// keeping alpha unchanged (straight, non-premultiplied alpha).
///
/// A pixel on the subject's edge is `a*F + (1-a)*B`, with `B` the old background; the RGB of the
/// cutout still carries that `B`, which shows as a halo on any new background. The method is
/// Blur-Fusion (Marco Forte, "Approximate Fast Foreground Colour Estimation", ICIP 2021): it
/// is pure Rust, linear in the number of pixels and needs no linear solver, unlike the
/// multilevel estimator of Germer et al. (ICPR 2020), which is more exact but much heavier.
/// Two passes, a wide one (r1) and a narrow one (r2), refine `F` and the blurred background.
///
/// Fully opaque pixels are left bit-exact; fully transparent ones within reach of the wide pass
/// receive the color of the nearby subject, which avoids dark fringes when the image is later
/// resampled (beyond that reach they become black, which is invisible at alpha 0).
///
/// This processes the whole image at once; see [`decontaminate_with_limit`] for a memory cap.
pub fn decontaminate(img: &mut RgbaImage) {
    decontaminate_with_limit(img, u64::MAX);
}

/// [`decontaminate`] with a memory budget: if [`decontaminate_memory`] exceeds `max_memory`
/// bytes, the image is processed in horizontal bands.
///
/// Every pixel of the result depends only on pixels within `r1 + r2` rows (the reach of the two
/// passes), so each band is extended by that many rows on both sides (the "overlap") and only
/// its core is written back. The rows of the overlap are read from the *original* image, never
/// from already processed bands, so the result equals the whole-image one up to floating-point
/// summation order. The radii come from the whole image, not from the band.
///
/// The budget covers the image and the estimation planes. It cannot go below a band of
/// [`MIN_BAND_ROWS`] rows plus the overlap; if even that does not fit, that minimum is used and
/// a warning is logged. Returns the number of bands used (1 = whole image).
pub fn decontaminate_with_limit(img: &mut RgbaImage, max_memory: u64) -> usize {
    let (w, h) = (img.width() as usize, img.height() as usize);
    if w == 0 || h == 0 {
        return 1;
    }
    let radii = blur_fusion_radii(w.max(h));
    if decontaminate_memory(img.width(), img.height()) <= max_memory {
        decontaminate_region(img, radii);
        return 1;
    }

    let overlap = radii.0 + radii.1;
    tracing::info!(
        needed = decontaminate_memory(img.width(), img.height()),
        max_memory,
        "edge decontamination needs more than the memory budget; processing in bands"
    );
    let image_bytes = (w * h * 4) as u64;
    let row_cost = (w * 4) as u64 * DECONTAMINATE_PLANES;
    let rows_fit = (max_memory.saturating_sub(image_bytes) / row_cost) as usize;
    let core_rows = match rows_fit.checked_sub(2 * overlap) {
        Some(rows) if rows >= MIN_BAND_ROWS => rows,
        _ => {
            tracing::warn!(
                max_memory,
                "the memory limit is below the smallest band; using it anyway"
            );
            MIN_BAND_ROWS
        }
    };
    let row_bytes = w * 4;

    // Original rows `[tail_start, done)` of what has been processed, for the next overlap.
    let (mut tail, mut tail_start, mut done) = (Vec::<u8>::new(), 0usize, 0usize);
    let mut bands = 0;
    while done < h {
        let core_end = (done + core_rows).min(h);
        let region_start = done.saturating_sub(overlap);
        let region_end = (core_end + overlap).min(h);

        // Region of the ORIGINAL image: already processed rows come from `tail`.
        let mut data = Vec::with_capacity((region_end - region_start) * row_bytes);
        let from_tail = done.saturating_sub(region_start);
        let tail_offset = (region_start - tail_start) * row_bytes;
        data.extend_from_slice(&tail[tail_offset..tail_offset + from_tail * row_bytes]);
        data.extend_from_slice(&img.as_raw()[done * row_bytes..region_end * row_bytes]);
        // Keep the original rows the next band will need, before overwriting them.
        let keep_from = core_end.saturating_sub(overlap).max(region_start);
        let mut next_tail = Vec::with_capacity((core_end - keep_from) * row_bytes);
        next_tail.extend_from_slice(
            &data[(keep_from - region_start) * row_bytes..(core_end - region_start) * row_bytes],
        );

        let mut region = RgbaImage::from_raw(w as u32, (region_end - region_start) as u32, data)
            .expect("region buffer matches its dimensions");
        decontaminate_region(&mut region, radii);
        let core = (done - region_start) * row_bytes..(core_end - region_start) * row_bytes;
        let raw: &mut [u8] = &mut *img;
        raw[done * row_bytes..core_end * row_bytes].copy_from_slice(&region.as_raw()[core]);

        tail = next_tail;
        tail_start = keep_from;
        done = core_end;
        bands += 1;
    }
    bands
}

/// Blur-Fusion over a whole buffer with explicit radii.
fn decontaminate_region(img: &mut RgbaImage, (r1, r2): (usize, usize)) {
    let (w, h) = (img.width() as usize, img.height() as usize);
    if w == 0 || h == 0 {
        return;
    }

    let alpha: Vec<f32> = img.pixels().map(|p| f32::from(p[3]) / 255.0).collect();
    let blurred_a1 = box_blur(&alpha, w, h, r1);
    let blurred_a2 = box_blur(&alpha, w, h, r2);

    let channels: Vec<Vec<f32>> = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..3)
            .map(|c| {
                let (alpha, a1, a2) = (&alpha, &blurred_a1, &blurred_a2);
                let src: Vec<f32> = img.pixels().map(|p| f32::from(p[c]) / 255.0).collect();
                scope.spawn(move || {
                    let (f1, b1) = blur_fusion_pass(&src, &src, &src, alpha, a1, (w, h, r1));
                    let (f2, _) = blur_fusion_pass(&src, &f1, &b1, alpha, a2, (w, h, r2));
                    // The narrow pass knows nothing about pixels with no subject in reach
                    // (it would return black there): use the wide estimate instead.
                    f2.iter()
                        .zip(&f1)
                        .zip(a2)
                        .map(|((n, wide), reach)| if *reach < 1e-3 { *wide } else { *n })
                        .collect::<Vec<f32>>()
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|handle| handle.join().expect("blur-fusion worker panicked"))
            .collect()
    });

    for (i, p) in img.pixels_mut().enumerate() {
        if p[3] == 255 {
            continue;
        }
        for (c, plane) in channels.iter().enumerate() {
            p[c] = (plane[i] * 255.0).round() as u8;
        }
    }
}

/// Bounding box `(x, y, w, h)` of the pixels with alpha `> threshold`, if there is any.
pub fn subject_bounds(img: &RgbaImage, threshold: u8) -> Option<(u32, u32, u32, u32)> {
    let (mut min_x, mut min_y) = (u32::MAX, u32::MAX);
    let (mut max_x, mut max_y) = (0u32, 0u32);
    let mut found = false;
    for (x, y, p) in img.enumerate_pixels() {
        if p[3] > threshold {
            found = true;
            min_x = min_x.min(x);
            min_y = min_y.min(y);
            max_x = max_x.max(x);
            max_y = max_y.max(y);
        }
    }
    found.then(|| (min_x, min_y, max_x - min_x + 1, max_y - min_y + 1))
}

/// Crops the transparent excess around the subject.
///
/// The result measures `bbox + 2 * padding` on each axis: the margin is added as transparent
/// canvas, so `padding` is always exact even if the subject touches the edge.
/// If no pixel is above the threshold the image is returned unchanged.
pub fn auto_trim(img: &RgbaImage, padding: u32, threshold: u8) -> RgbaImage {
    let Some((x, y, w, h)) = subject_bounds(img, threshold) else {
        tracing::warn!("the mask is empty; skipping auto-trim");
        return img.clone();
    };
    let mut out = RgbaImage::from_pixel(w + 2 * padding, h + 2 * padding, Rgba([0, 0, 0, 0]));
    image::imageops::replace(
        &mut out,
        &image::imageops::crop_imm(img, x, y, w, h).to_image(),
        i64::from(padding),
        i64::from(padding),
    );
    out
}

/// Composites `img` over a solid color; the result is fully opaque.
pub fn composite_over(img: &RgbaImage, color: [u8; 3]) -> RgbaImage {
    let mut out = img.clone();
    for p in out.pixels_mut() {
        let a = u32::from(p[3]);
        for c in 0..3 {
            let v = u32::from(p[c]) * a + u32::from(color[c]) * (255 - a);
            p[c] = ((v + 127) / 255) as u8;
        }
        p[3] = 255;
    }
    out
}

/// Computes mean and median Rec.709 luminance in `[0, 1]` over the RGB pixels of `input`.
pub fn compute_luma_stats(input: &DynamicImage) -> LumaStats {
    let rgb = input.to_rgb8();
    let n = rgb.pixels().len();
    if n == 0 {
        return LumaStats {
            mean_luma: 0.0,
            median_luma: 0.0,
        };
    }
    let mut hist = [0u64; 256];
    let mut sum = 0.0f64;
    for p in rgb.pixels() {
        let y = (0.2126 * f64::from(p[0]) + 0.7152 * f64::from(p[1]) + 0.0722 * f64::from(p[2]))
            / 255.0;
        sum += y;
        let bin = (y * 255.0).round().clamp(0.0, 255.0) as usize;
        hist[bin] += 1;
    }
    let half = (n as u64).div_ceil(2);
    let mut acc = 0u64;
    let mut median_bin = 0usize;
    for (bin, &count) in hist.iter().enumerate() {
        acc += count;
        if acc >= half {
            median_bin = bin;
            break;
        }
    }
    LumaStats {
        mean_luma: sum / n as f64,
        median_luma: median_bin as f64 / 255.0,
    }
}

/// `true` when `stats` satisfies [`PrepThresholds`].
pub fn is_predominantly_dark(stats: LumaStats, th: &PrepThresholds) -> bool {
    stats.mean_luma < th.max_mean_luma && stats.median_luma < th.max_median_luma
}

/// Returns a shadow-lifted RGB copy using a luminance-preserving gamma curve (`gamma = 1 + 2 * strength`).
///
/// Scaling all three RGB channels by the same factor `min(y^(1/gamma) / y, 1 / max(r, g, b))`
/// boosts dark regions while preserving the original hue ratios without channel clipping.
pub fn lift_shadows(input: &DynamicImage, strength: f32) -> DynamicImage {
    let strength = strength.clamp(0.0, 1.0);
    if strength <= 0.0 {
        return input.clone();
    }
    let gamma = 1.0 + 2.0 * strength;
    let inv_gamma = 1.0 / gamma;
    let mut rgb = input.to_rgb8();
    for p in rgb.pixels_mut() {
        let r = f32::from(p[0]) / 255.0;
        let g = f32::from(p[1]) / 255.0;
        let b = f32::from(p[2]) / 255.0;
        let y = 0.2126 * r + 0.7152 * g + 0.0722 * b;
        if y <= 1e-6 {
            continue;
        }
        let max_c = r.max(g).max(b);
        if max_c <= 0.0 {
            continue;
        }
        let y_lifted = y.powf(inv_gamma);
        let scale = (y_lifted / y).min(1.0 / max_c);
        p[0] = (r * scale * 255.0).round().clamp(0.0, 255.0) as u8;
        p[1] = (g * scale * 255.0).round().clamp(0.0, 255.0) as u8;
        p[2] = (b * scale * 255.0).round().clamp(0.0, 255.0) as u8;
    }
    DynamicImage::ImageRgb8(rgb)
}

/// Chooses and prepares the image passed to the model according to `opts.prep` and returns
/// `(model_input, lifted)`.
pub fn prepare_model_input<'a>(
    input: &'a DynamicImage,
    opts: &CutOptions,
) -> (Cow<'a, DynamicImage>, bool) {
    let apply = match opts.prep {
        PrepMode::None => false,
        PrepMode::ShadowLift => true,
        PrepMode::Auto => {
            let stats = compute_luma_stats(input);
            let dark = is_predominantly_dark(stats, &opts.prep_thresholds);
            tracing::info!(
                mean_luma = format_args!("{:.3}", stats.mean_luma),
                median_luma = format_args!("{:.3}", stats.median_luma),
                shadow_lift = dark,
                "prep=auto evaluated image darkness"
            );
            dark
        }
    };
    if apply && opts.prep_strength > 0.0 {
        (Cow::Owned(lift_shadows(input, opts.prep_strength)), true)
    } else {
        (Cow::Borrowed(input), false)
    }
}

/// Applies `mask` (after resizing to `input`, `shrink` and `feather`), edge decontamination,
/// optional `trim` and optional solid `background`. Shared by AI segmentation and color keying.
pub(crate) fn finish_cut_with_mask(
    input: &DynamicImage,
    mask: &GrayImage,
    opts: &CutOptions,
) -> RgbaImage {
    let mask = refine_mask(&fit_mask(mask, input.width(), input.height()), opts);
    let mut result = apply_mask(input, &mask);
    if opts.decontaminate {
        decontaminate_with_limit(&mut result, opts.max_memory);
    }
    if opts.trim {
        result = auto_trim(&result, opts.padding, opts.trim_alpha_threshold);
    }
    if let Background::Solid(color) = opts.background {
        result = composite_over(&result, color);
    }
    result
}

/// Removes the background of `input` with the model of `session`.
///
/// Returns the RGBA image at the original resolution (or cropped with `opts.trim`), transparent or
/// composited over `opts.background`.
pub fn cut_background(
    input: &DynamicImage,
    session: &mut Session,
    spec: &SegmentationSpec,
    opts: &CutOptions,
) -> Result<RgbaImage> {
    let (model_input, _) = prepare_model_input(input, opts);
    let mask = infer_mask(model_input.as_ref(), session, spec)?;
    Ok(finish_cut_with_mask(input, &mask, opts))
}

/// `true` if an inference failure should be retried on the CPU.
///
/// Only with `--device auto` and WebGPU active: `gpu` must fail clearly and `cpu` has nothing
/// to fall back to. A WebGPU error in `run` is common on GPUs with low limits (e.g.
/// "Too many storage buffers in shader" on some Intel iGPUs with BiRefNet).
fn should_fall_back_to_cpu(device: Device, backend: Backend, err: &HasamiError) -> bool {
    device == Device::Auto && backend == Backend::WebGpu && matches!(err, HasamiError::Runtime(_))
}

/// Cut session with automatic degradation to the CPU.
///
/// Wraps a [`Session`] and, with `Device::Auto`, if WebGPU fails **during inference**
/// it recreates the session on the CPU and retries the same image; later ones already use the CPU.
pub struct CutSession {
    session: Session,
    backend: Backend,
    device: Device,
    model_path: PathBuf,
    spec: SegmentationSpec,
}

impl std::fmt::Debug for CutSession {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CutSession")
            .field("backend", &self.backend)
            .field("device", &self.device)
            .field("model_path", &self.model_path)
            .finish_non_exhaustive()
    }
}

impl CutSession {
    /// Opens the model according to the requested [`Device`] and verifies its I/O against `spec`.
    pub fn open(model_path: &Path, device: Device, spec: &SegmentationSpec) -> Result<Self> {
        let (session, backend) = Self::open_verified(model_path, device, spec)?;
        Ok(Self {
            session,
            backend,
            device,
            model_path: model_path.to_path_buf(),
            spec: spec.clone(),
        })
    }

    fn open_verified(
        model_path: &Path,
        device: Device,
        spec: &SegmentationSpec,
    ) -> Result<(Session, Backend)> {
        let (session, backend) = create_session_with_backend(model_path, device)?;
        verify_session_io(&session, spec)?;
        Ok((session, backend))
    }

    /// Backend active right now (it can go from WebGPU to CPU after a failure).
    pub fn backend(&self) -> Backend {
        self.backend
    }

    /// Removes the background of `input`; see [`cut_background`].
    pub fn cut(&mut self, input: &DynamicImage, opts: &CutOptions) -> Result<RgbaImage> {
        match cut_background(input, &mut self.session, &self.spec, opts) {
            Err(err) if should_fall_back_to_cpu(self.device, self.backend, &err) => {
                tracing::info!(error = %err, "WebGPU failed during inference; switching to CPU");
                let (session, backend) =
                    Self::open_verified(&self.model_path, Device::Cpu, &self.spec)?;
                self.session = session;
                self.backend = backend;
                cut_background(input, &mut self.session, &self.spec, opts)
            }
            Err(HasamiError::Runtime(msg))
                if self.device == Device::Gpu && self.backend == Backend::WebGpu =>
            {
                Err(HasamiError::GpuUnavailable(format!(
                    "{msg}. Try --device auto (falls back to CPU if the GPU cannot cope) or --device cpu"
                )))
            }
            other => other,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::runtime::create_session;

    const OPAQUE: Rgba<u8> = Rgba([200, 10, 10, 255]);

    fn block_image() -> RgbaImage {
        // 20x20 transparent with a 3x2 opaque block at (5, 4).
        let mut img = RgbaImage::from_pixel(20, 20, Rgba([0, 0, 0, 0]));
        for y in 4..6 {
            for x in 5..8 {
                img.put_pixel(x, y, OPAQUE);
            }
        }
        img
    }

    #[test]
    fn auto_trim_crops_to_subject() {
        let out = auto_trim(&block_image(), 0, 0);
        assert_eq!(out.dimensions(), (3, 2));
        assert!(out.pixels().all(|p| *p == OPAQUE));
    }

    #[test]
    fn auto_trim_adds_exact_padding() {
        let out = auto_trim(&block_image(), 2, 0);
        assert_eq!(out.dimensions(), (3 + 4, 2 + 4));
        assert_eq!(*out.get_pixel(2, 2), OPAQUE);
        assert_eq!(out.get_pixel(0, 0)[3], 0);
        assert_eq!(out.get_pixel(6, 5)[3], 0);
    }

    #[test]
    fn auto_trim_padding_is_exact_even_when_subject_touches_the_edge() {
        let img = RgbaImage::from_pixel(4, 4, OPAQUE);
        let out = auto_trim(&img, 3, 0);
        assert_eq!(out.dimensions(), (10, 10));
        assert_eq!(*out.get_pixel(3, 3), OPAQUE);
        assert_eq!(out.get_pixel(0, 0)[3], 0);
    }

    #[test]
    fn auto_trim_respects_alpha_threshold() {
        let mut img = block_image();
        img.put_pixel(15, 15, Rgba([1, 1, 1, 10])); // almost transparent noise
        assert_eq!(auto_trim(&img, 0, 0).dimensions(), (11, 12));
        assert_eq!(auto_trim(&img, 0, 10).dimensions(), (3, 2));
    }

    #[test]
    fn auto_trim_leaves_empty_masks_untouched() {
        let img = RgbaImage::from_pixel(8, 6, Rgba([0, 0, 0, 0]));
        assert_eq!(auto_trim(&img, 5, 0).dimensions(), (8, 6));
    }

    #[test]
    fn composite_over_white() {
        let mut img = RgbaImage::new(3, 1);
        img.put_pixel(0, 0, Rgba([255, 0, 0, 255])); // opaque: unchanged
        img.put_pixel(1, 0, Rgba([255, 0, 0, 128])); // semitransparente
        img.put_pixel(2, 0, Rgba([9, 9, 9, 0])); // transparent: pure background
        let out = composite_over(&img, [255, 255, 255]);
        assert_eq!(*out.get_pixel(0, 0), Rgba([255, 0, 0, 255]));
        assert_eq!(*out.get_pixel(1, 0), Rgba([255, 127, 127, 255]));
        assert_eq!(*out.get_pixel(2, 0), Rgba([255, 255, 255, 255]));
    }

    #[test]
    fn composite_over_arbitrary_color() {
        let img = RgbaImage::from_pixel(1, 1, Rgba([0, 0, 0, 0]));
        let out = composite_over(&img, [18, 52, 86]);
        assert_eq!(*out.get_pixel(0, 0), Rgba([18, 52, 86, 255]));
    }

    #[test]
    fn parses_backgrounds() {
        assert_eq!(
            "transparent".parse::<Background>().unwrap(),
            Background::Transparent
        );
        assert_eq!(
            "NONE".parse::<Background>().unwrap(),
            Background::Transparent
        );
        assert_eq!(
            "#ffffff".parse::<Background>().unwrap(),
            Background::Solid([255, 255, 255])
        );
        assert_eq!(
            "123456".parse::<Background>().unwrap(),
            Background::Solid([0x12, 0x34, 0x56])
        );
        assert_eq!(
            "#f80".parse::<Background>().unwrap(),
            Background::Solid([255, 136, 0])
        );
        for bad in ["", "#", "#ff", "#fffff", "#gggggg", "blue", "#ffffffff"] {
            assert!(bad.parse::<Background>().is_err(), "{bad:?} should fail");
        }
    }

    use crate::probe::testing;

    fn spec_with(output: OutputKind, min_max: bool) -> SegmentationSpec {
        SegmentationSpec {
            output,
            min_max_normalize: min_max,
            ..testing::spec(4, 4, Dtype::Fp32, Dtype::Fp32)
        }
    }

    #[test]
    fn preprocess_normalizes_per_channel_in_nchw_order() {
        let img =
            DynamicImage::ImageRgb8(image::RgbImage::from_pixel(2, 2, image::Rgb([255, 0, 51])));
        let spec = SegmentationSpec {
            mean: [0.5, 0.0, 0.2],
            std: [0.5, 1.0, 0.1],
            ..testing::spec(4, 4, Dtype::Fp32, Dtype::Fp32)
        };
        let data = preprocess(&img, &spec);
        assert_eq!(data.len(), 3 * 16);
        // R = 1.0 -> (1 - 0.5) / 0.5 = 1; G = 0 -> 0; B = 0.2 -> (0.2 - 0.2) / 0.1 = 0
        assert!(data[..16].iter().all(|v| (v - 1.0).abs() < 1e-5));
        assert!(data[16..32].iter().all(|v| v.abs() < 1e-5));
        assert!(data[32..].iter().all(|v| v.abs() < 1e-4));
    }

    #[test]
    fn preprocess_supports_non_square_input_as_height_by_width() {
        let img = DynamicImage::ImageRgb8(image::RgbImage::new(10, 10));
        let spec = testing::spec(6, 8, Dtype::Fp32, Dtype::Fp32);
        assert_eq!(preprocess(&img, &spec).len(), 3 * 6 * 8);
    }

    #[test]
    fn postprocess_follows_the_declared_output_kind() {
        // Probability: unchanged.
        let prob = spec_with(OutputKind::Probability, false);
        assert_eq!(postprocess_mask(&[0.0, 0.25, 1.0], &prob), [0.0, 0.25, 1.0]);
        // Logits: always a sigmoid (even with values inside [0, 1]).
        let logits = spec_with(OutputKind::Logits, false);
        let out = postprocess_mask(&[-10.0, 0.0, 10.0], &logits);
        assert!(out[0] < 0.001 && (out[1] - 0.5).abs() < 1e-6 && out[2] > 0.999);
        assert!((postprocess_mask(&[0.0], &logits)[0] - 0.5).abs() < 1e-6);
    }

    #[test]
    fn postprocess_min_max_and_nan() {
        let minmax = spec_with(OutputKind::Probability, true);
        let out = postprocess_mask(&[0.2, 0.4, 0.6], &minmax);
        assert!(
            (out[0]).abs() < 1e-6 && (out[1] - 0.5).abs() < 1e-6 && (out[2] - 1.0).abs() < 1e-6
        );
        // Constant mask: no division by zero.
        assert_eq!(postprocess_mask(&[0.3, 0.3], &minmax), [0.3, 0.3]);
        // NaN -> 0; out-of-range values are clamped.
        let plain = spec_with(OutputKind::Probability, false);
        assert_eq!(
            postprocess_mask(&[f32::NAN, 2.0, -1.0], &plain),
            [0.0, 1.0, 0.0]
        );
    }

    #[test]
    fn apply_mask_resizes_and_multiplies_alpha() {
        let original =
            DynamicImage::ImageRgba8(RgbaImage::from_pixel(4, 4, Rgba([10, 20, 30, 255])));
        let mut mask = GrayImage::new(2, 2);
        mask.put_pixel(0, 0, image::Luma([255]));
        let out = apply_mask(&original, &mask);
        assert_eq!(out.dimensions(), (4, 4));
        assert_eq!(*out.get_pixel(0, 0), Rgba([10, 20, 30, 255]));
        assert_eq!(out.get_pixel(3, 3)[3], 0);

        let half = DynamicImage::ImageRgba8(RgbaImage::from_pixel(1, 1, Rgba([1, 2, 3, 128])));
        let full = GrayImage::from_pixel(1, 1, image::Luma([255]));
        assert_eq!(apply_mask(&half, &full).get_pixel(0, 0)[3], 128);
    }

    // --- Full pipeline with a synthetic ONNX model (no downloads, CPU only) ------------

    /// CPU session over the synthetic model of `spec`.
    fn synthetic_session(spec: &SegmentationSpec) -> (Session, tempfile::TempDir) {
        let dir = tempfile::tempdir().unwrap();
        let path = testing::write_model(dir.path(), spec);
        let session = create_session(&path, Device::Cpu).expect("the synthetic ONNX must load");
        (session, dir)
    }

    fn fp32_spec() -> SegmentationSpec {
        testing::spec(32, 32, Dtype::Fp32, Dtype::Fp32)
    }

    /// 64x48 black with a 24x16 white rectangle at (20, 10).
    fn white_rect_on_black() -> DynamicImage {
        let mut img = image::RgbImage::new(64, 48);
        for y in 10..26 {
            for x in 20..44 {
                img.put_pixel(x, y, image::Rgb([255, 255, 255]));
            }
        }
        DynamicImage::ImageRgb8(img)
    }

    #[test]
    fn end_to_end_cut_with_synthetic_model() {
        let spec = fp32_spec();
        let (mut session, _dir) = synthetic_session(&spec);
        let input = white_rect_on_black();
        let out = cut_background(&input, &mut session, &spec, &CutOptions::default()).unwrap();

        // Same resolution as the original, transparent background and opaque subject.
        assert_eq!(out.dimensions(), (64, 48));
        assert!(out.get_pixel(32, 18)[3] > 250, "rectangle center");
        assert!(out.get_pixel(2, 2)[3] < 5, "background corner");
        // The original RGB is preserved.
        assert_eq!(out.get_pixel(32, 18).0[..3], [255, 255, 255]);
    }

    #[test]
    fn end_to_end_edge_options_reach_the_result() {
        let spec = fp32_spec();
        let (mut session, _dir) = synthetic_session(&spec);
        let input = white_rect_on_black();
        let mut run =
            |opts: CutOptions| cut_background(&input, &mut session, &spec, &opts).unwrap();
        let raw = run(CutOptions {
            decontaminate: false,
            ..CutOptions::default()
        });
        let clean = run(CutOptions::default());
        let shrunk = run(CutOptions {
            shrink: 2,
            ..CutOptions::default()
        });
        let soft = run(CutOptions {
            feather: 4,
            ..CutOptions::default()
        });

        // Without decontamination the RGB is exactly the original one (alpha aside).
        let rgb = |img: &RgbaImage| img.pixels().map(|p| [p[0], p[1], p[2]]).collect::<Vec<_>>();
        let original: Vec<[u8; 3]> = input.to_rgb8().pixels().map(|p| p.0).collect();
        assert_eq!(rgb(&raw), original);
        // With it (the default), the soft edge of a white subject over black gets white colors.
        assert_ne!(rgb(&clean), original);
        let edge_is_whiter = raw
            .pixels()
            .zip(clean.pixels())
            .any(|(r, c)| r[3] > 0 && r[3] < 255 && c[0] > r[0]);
        assert!(edge_is_whiter);
        // Alpha is identical with and without decontamination.
        let alpha = |img: &RgbaImage| img.pixels().map(|p| p[3]).collect::<Vec<_>>();
        assert_eq!(alpha(&raw), alpha(&clean));
        // Shrink removes opaque area; feather adds intermediate alpha values.
        let opaque = |img: &RgbaImage| img.pixels().filter(|p| p[3] > 250).count();
        assert!(opaque(&shrunk) < opaque(&clean));
        let partial = |img: &RgbaImage| img.pixels().filter(|p| p[3] > 5 && p[3] < 250).count();
        assert!(partial(&soft) > partial(&clean));
    }

    #[test]
    fn end_to_end_cut_with_every_dtype_combination() {
        // fp32/fp32, fp32/fp16 (official BEN2), fp16/fp32, and fp16/fp16.
        for input in [Dtype::Fp32, Dtype::Fp16] {
            for output in [Dtype::Fp32, Dtype::Fp16] {
                let spec = testing::spec(32, 32, input, output);
                let (mut session, _dir) = synthetic_session(&spec);
                let out = cut_background(
                    &white_rect_on_black(),
                    &mut session,
                    &spec,
                    &CutOptions::default(),
                )
                .unwrap_or_else(|e| panic!("{input}->{output}: {e}"));
                assert_eq!(out.dimensions(), (64, 48), "{input}->{output}");
                assert!(out.get_pixel(32, 18)[3] > 250, "{input}->{output}");
                assert!(out.get_pixel(2, 2)[3] < 5, "{input}->{output}");
            }
        }
    }

    #[test]
    fn end_to_end_non_square_input() {
        let spec = testing::spec(24, 40, Dtype::Fp32, Dtype::Fp32);
        let (mut session, _dir) = synthetic_session(&spec);
        let out = cut_background(
            &white_rect_on_black(),
            &mut session,
            &spec,
            &CutOptions::default(),
        )
        .unwrap();
        assert_eq!(out.dimensions(), (64, 48));
        assert!(out.get_pixel(32, 18)[3] > 250);
    }

    #[test]
    fn end_to_end_trim_and_solid_background() {
        let spec = fp32_spec();
        let (mut session, _dir) = synthetic_session(&spec);
        let input = white_rect_on_black();

        let mut opts = CutOptions {
            trim: true,
            trim_alpha_threshold: 128,
            padding: 4,
            ..CutOptions::default()
        };
        let trimmed = cut_background(&input, &mut session, &spec, &opts).unwrap();
        let (w, h) = trimmed.dimensions();
        // 24x16 rectangle (+/- 2 px from the resize smoothing) plus 4 px of margin.
        assert!((w as i32 - (24 + 8)).abs() <= 4, "width {w}");
        assert!((h as i32 - (16 + 8)).abs() <= 4, "alto {h}");
        assert_eq!(trimmed.get_pixel(0, 0)[3], 0, "the margin is transparent");

        opts.background = Background::Solid([255, 0, 0]);
        let solid = cut_background(&input, &mut session, &spec, &opts).unwrap();
        assert!(solid.pixels().all(|p| p[3] == 255), "opaque background");
        assert_eq!(solid.get_pixel(0, 0).0, [255, 0, 0, 255], "red margin");
        let (w, h) = solid.dimensions();
        assert_eq!(solid.get_pixel(w / 2, h / 2).0, [255, 255, 255, 255]);
    }

    // --- Edge quality: decontamination, shrink, feather --------------------------------

    const RED: [f32; 3] = [255.0, 0.0, 0.0];
    const GREEN: [f32; 3] = [0.0, 255.0, 0.0];

    /// A red disk with a 4 px soft edge photographed over a green background: the RGB of every
    /// edge pixel is the mix `a*red + (1-a)*green`, exactly what a real photo contains.
    /// Returns the straight RGBA cutout (contaminated) and the per-pixel alpha.
    fn contaminated_disk(size: u32) -> RgbaImage {
        let c = size as f32 / 2.0;
        let radius = size as f32 * 0.3;
        let mut img = RgbaImage::new(size, size);
        for (x, y, p) in img.enumerate_pixels_mut() {
            let d = ((x as f32 + 0.5 - c).powi(2) + (y as f32 + 0.5 - c).powi(2)).sqrt();
            let a = (0.5 - (d - radius) / 4.0).clamp(0.0, 1.0);
            let mix = |i: usize| (a * RED[i] + (1.0 - a) * GREEN[i]).round() as u8;
            *p = Rgba([mix(0), mix(1), mix(2), (a * 255.0).round() as u8]);
        }
        img
    }

    /// Mean absolute error, over the edge pixels, between the cutout composited on white and
    /// the ideal result (pure red subject with the same alpha on white).
    fn edge_error_on_white(cutout: &RgbaImage) -> f32 {
        let on_white = composite_over(cutout, [255, 255, 255]);
        let (mut sum, mut n) = (0.0f32, 0u32);
        for (p, q) in cutout.pixels().zip(on_white.pixels()) {
            if p[3] == 0 || p[3] == 255 {
                continue;
            }
            let a = f32::from(p[3]) / 255.0;
            for c in 0..3 {
                let ideal = a * RED[c] + (1.0 - a) * 255.0;
                sum += (f32::from(q[c]) - ideal).abs();
                n += 1;
            }
        }
        assert!(n > 100, "the test image needs plenty of edge pixels");
        sum / n as f32
    }

    #[test]
    fn decontaminate_removes_the_background_tint_from_the_edge() {
        let mut cutout = contaminated_disk(160);
        let before = edge_error_on_white(&cutout);
        decontaminate(&mut cutout);
        let after = edge_error_on_white(&cutout);
        // Before: the green of the old background leaks into the edge (tens of levels).
        assert!(before > 15.0, "before = {before}");
        // After: practically the ideal red-on-white edge.
        eprintln!("edge error on white: before = {before:.2}, after = {after:.2}");
        assert!(after < 4.0, "after = {after}");
        assert!(after < before / 5.0, "before = {before}, after = {after}");
    }

    /// A busy synthetic cutout: soft-edged discs of several colors on a noisy contaminated edge.
    fn busy_cutout(w: u32, h: u32) -> RgbaImage {
        RgbaImage::from_fn(w, h, |x, y| {
            let (fx, fy) = (x as f32, y as f32);
            let wave = ((fx * 0.05).sin() + (fy * 0.04).cos()) * 0.5;
            let a = (0.5 + wave * 1.4).clamp(0.0, 1.0);
            let mix = |fg: f32, bg: f32| (a * fg + (1.0 - a) * bg).round() as u8;
            Rgba([
                mix(200.0 + 40.0 * (fx * 0.01).sin(), 10.0),
                mix(60.0 + 50.0 * (fy * 0.013).cos(), 220.0),
                mix(90.0, 40.0),
                (a * 255.0).round() as u8,
            ])
        })
    }

    #[test]
    fn banded_decontamination_matches_the_whole_image() {
        let original = busy_cutout(173, 611);
        let mut whole = original.clone();
        decontaminate(&mut whole);
        assert_ne!(
            whole, original,
            "the test image must have an edge to repair"
        );

        let (w, h) = original.dimensions();
        // Budgets that force 2, several and very many bands (the last one hits the minimum).
        let rows = |n: u64| u64::from(w) * 4 * (1 + DECONTAMINATE_PLANES) * n;
        for budget in [rows(400), rows(250), rows(60), 1] {
            let mut banded = original.clone();
            let bands = decontaminate_with_limit(&mut banded, budget);
            assert!(bands > 1, "budget {budget} should need bands");
            let max_diff = whole
                .pixels()
                .zip(banded.pixels())
                .flat_map(|(a, b)| (0..4).map(move |c| a[c].abs_diff(b[c])))
                .max()
                .unwrap();
            assert!(
                max_diff <= 1,
                "{bands} bands over {h} rows differ by {max_diff} levels"
            );
        }
    }

    #[test]
    fn a_generous_budget_uses_a_single_pass_and_the_estimate_scales_with_pixels() {
        let mut img = busy_cutout(64, 64);
        let bands = decontaminate_with_limit(&mut img, decontaminate_memory(64, 64));
        assert_eq!(bands, 1);
        assert_eq!(
            decontaminate_memory(1000, 1000),
            4_000_000 * (1 + DECONTAMINATE_PLANES)
        );
        // 24 MP needs far more than the default budget, which is what bands are for.
        assert!(decontaminate_memory(6000, 4000) > DEFAULT_MAX_MEMORY);
    }

    #[test]
    fn decontaminate_keeps_alpha_and_opaque_pixels_exactly() {
        let original = contaminated_disk(96);
        let mut cutout = original.clone();
        decontaminate(&mut cutout);
        for (a, b) in original.pixels().zip(cutout.pixels()) {
            assert_eq!(a[3], b[3], "alpha is never touched");
            if a[3] == 255 {
                assert_eq!(a, b, "opaque pixels stay bit-exact");
            }
        }
    }

    #[test]
    fn decontaminate_gives_transparent_pixels_the_subject_color() {
        let mut cutout = contaminated_disk(160);
        decontaminate(&mut cutout);
        // Just outside the 4 px edge: alpha 0 but the color is red, not green or black.
        let (cx, cy) = (80u32, 80u32);
        let r = (160.0f32 * 0.3) as u32;
        let p = cutout.get_pixel(cx + r + 5, cy);
        assert_eq!(p[3], 0);
        assert!(p[0] > 200 && p[1] < 60, "{p:?}");
    }

    #[test]
    fn decontaminate_handles_degenerate_images() {
        let mut empty = RgbaImage::new(0, 0);
        decontaminate(&mut empty);
        let mut one = RgbaImage::from_pixel(1, 1, Rgba([10, 20, 30, 128]));
        decontaminate(&mut one);
        let mut transparent = RgbaImage::from_pixel(5, 3, Rgba([0, 0, 0, 0]));
        decontaminate(&mut transparent);
        assert!(transparent.pixels().all(|p| p[3] == 0));
    }

    #[test]
    fn box_blur_matches_a_naive_mean() {
        let (w, h, r) = (7usize, 5usize, 2usize);
        let src: Vec<f32> = (0..w * h).map(|i| ((i * 37) % 11) as f32).collect();
        let fast = box_blur(&src, w, h, r);
        for y in 0..h {
            for x in 0..w {
                let (mut sum, mut n) = (0.0, 0.0);
                for yy in y.saturating_sub(r)..=(y + r).min(h - 1) {
                    for xx in x.saturating_sub(r)..=(x + r).min(w - 1) {
                        sum += src[yy * w + xx];
                        n += 1.0;
                    }
                }
                assert!((fast[y * w + x] - sum / n).abs() < 1e-4, "({x}, {y})");
            }
        }
    }

    fn square_mask() -> GrayImage {
        // 40x40: a 20x20 square (rows/cols 10..30) of 255.
        let mut m = GrayImage::new(40, 40);
        for y in 10..30 {
            for x in 10..30 {
                m.put_pixel(x, y, image::Luma([255]));
            }
        }
        m
    }

    fn opaque_count(m: &GrayImage) -> usize {
        m.pixels().filter(|p| p[0] == 255).count()
    }

    #[test]
    fn shrink_erodes_by_the_requested_number_of_pixels() {
        let m = square_mask();
        let opts = |shrink| CutOptions {
            shrink,
            ..CutOptions::default()
        };
        assert_eq!(refine_mask(&m, &opts(0)), m);
        let eroded = refine_mask(&m, &opts(3));
        // A square loses exactly 3 px per side: 14 x 14.
        assert_eq!(opaque_count(&eroded), 14 * 14);
        assert_eq!(eroded.get_pixel(13, 20)[0], 255);
        assert_eq!(eroded.get_pixel(12, 20)[0], 0);
        assert_eq!(eroded.get_pixel(26, 20)[0], 255);
        assert_eq!(eroded.get_pixel(27, 20)[0], 0);
        // More than half of the square: it vanishes, no panic.
        assert_eq!(opaque_count(&refine_mask(&m, &opts(50))), 0);
    }

    #[test]
    fn shrink_does_not_erode_from_the_image_border() {
        let m = GrayImage::from_pixel(10, 10, image::Luma([255]));
        let opts = CutOptions {
            shrink: 4,
            ..CutOptions::default()
        };
        assert_eq!(refine_mask(&m, &opts), m);
    }

    #[test]
    fn feather_softens_the_edge_without_moving_the_core() {
        let m = square_mask();
        let opts = CutOptions {
            feather: 6,
            ..CutOptions::default()
        };
        let soft = refine_mask(&m, &opts);
        // Intermediate values appear around the edge...
        let mid = soft.pixels().filter(|p| p[0] > 10 && p[0] < 245).count();
        assert!(mid > 40, "{mid}");
        // ...the middle stays solid and the far background stays empty.
        assert_eq!(soft.get_pixel(20, 20)[0], 255);
        assert_eq!(soft.get_pixel(0, 0)[0], 0);
        // The edge midpoint sits where the original edge was (50 % at the border pixel line).
        let edge = soft.get_pixel(10, 20)[0];
        assert!((60..200).contains(&edge), "{edge}");
    }

    // --- I/O verification against the catalog ------------------------------------------

    fn open_with(
        model_spec: &SegmentationSpec,
        catalog_spec: &SegmentationSpec,
    ) -> Result<CutSession> {
        let dir = tempfile::tempdir().unwrap();
        let path = testing::write_model(dir.path(), model_spec);
        CutSession::open(&path, Device::Cpu, catalog_spec)
    }

    #[test]
    fn verification_accepts_a_matching_contract() {
        for (input, output) in [
            (Dtype::Fp32, Dtype::Fp32),
            (Dtype::Fp32, Dtype::Fp16),
            (Dtype::Fp16, Dtype::Fp16),
        ] {
            let spec = testing::spec(32, 32, input, output);
            open_with(&spec, &spec).unwrap_or_else(|e| panic!("{input}->{output}: {e}"));
        }
    }

    #[test]
    fn verification_rejects_wrong_input_dtype() {
        let model = testing::spec(32, 32, Dtype::Fp32, Dtype::Fp32);
        let catalog = testing::spec(32, 32, Dtype::Fp16, Dtype::Fp32);
        let err = open_with(&model, &catalog).unwrap_err();
        assert!(
            matches!(&err, HasamiError::ModelSpecMismatch(m) if m.contains("dtype.input")),
            "{err}"
        );
    }

    #[test]
    fn verification_rejects_wrong_output_dtype() {
        let model = testing::spec(32, 32, Dtype::Fp32, Dtype::Fp16);
        let catalog = testing::spec(32, 32, Dtype::Fp32, Dtype::Fp32);
        let err = open_with(&model, &catalog).unwrap_err();
        assert!(
            matches!(&err, HasamiError::ModelSpecMismatch(m) if m.contains("dtype.output")),
            "{err}"
        );
    }

    #[test]
    fn verification_rejects_wrong_input_size_and_swapped_height_width() {
        let model = testing::spec(24, 40, Dtype::Fp32, Dtype::Fp32);
        let wrong = testing::spec(32, 32, Dtype::Fp32, Dtype::Fp32);
        assert!(matches!(
            open_with(&model, &wrong).unwrap_err(),
            HasamiError::ModelSpecMismatch(_)
        ));
        // [height, width] != [width, height].
        let swapped = testing::spec(40, 24, Dtype::Fp32, Dtype::Fp32);
        assert!(matches!(
            open_with(&model, &swapped).unwrap_err(),
            HasamiError::ModelSpecMismatch(_)
        ));
        open_with(&model, &model).unwrap();
    }

    #[test]
    fn fallback_policy() {
        let rt = || HasamiError::Runtime("boom".into());
        // Only `auto` + WebGPU + runtime error.
        assert!(should_fall_back_to_cpu(
            Device::Auto,
            Backend::WebGpu,
            &rt()
        ));
        assert!(!should_fall_back_to_cpu(
            Device::Gpu,
            Backend::WebGpu,
            &rt()
        ));
        assert!(!should_fall_back_to_cpu(Device::Cpu, Backend::Cpu, &rt()));
        assert!(!should_fall_back_to_cpu(Device::Auto, Backend::Cpu, &rt()));
        let other = HasamiError::ModelOutput("x".into());
        assert!(!should_fall_back_to_cpu(
            Device::Auto,
            Backend::WebGpu,
            &other
        ));
    }

    #[test]
    fn cut_session_runs_on_cpu() {
        let spec = fp32_spec();
        let dir = tempfile::tempdir().unwrap();
        let path = testing::write_model(dir.path(), &spec);
        let mut session = CutSession::open(&path, Device::Cpu, &spec).unwrap();
        assert_eq!(session.backend(), Backend::Cpu);
        let out = session
            .cut(&white_rect_on_black(), &CutOptions::default())
            .unwrap();
        assert!(out.get_pixel(32, 18)[3] > 250);
        assert_eq!(session.backend(), Backend::Cpu);
    }

    fn iou_binary(cutout: &RgbaImage, expected_fg: &dyn Fn(u32, u32) -> bool) -> f64 {
        let (mut inter, mut union) = (0u64, 0u64);
        for (x, y, p) in cutout.enumerate_pixels() {
            let pred = p[3] >= 128;
            let gt = expected_fg(x, y);
            if pred && gt {
                inter += 1;
            }
            if pred || gt {
                union += 1;
            }
        }
        if union == 0 {
            1.0
        } else {
            inter as f64 / union as f64
        }
    }

    #[test]
    fn shadow_lift_improves_dark_subject_iou_and_preserves_original_colors() {
        use crate::probe::contrast_sensitive_mask;

        let dir = tempfile::tempdir().unwrap();
        let model_path = dir.path().join("contrast.onnx");
        std::fs::write(&model_path, contrast_sensitive_mask(32, 32, 0.15, 40.0)).unwrap();
        let spec = fp32_spec();
        let mut session = create_session(&model_path, Device::Cpu).unwrap();

        // Dark red [45, 5, 5] square at (16..48, 12..36) over pitch-black [0, 0, 0] background.
        let subject_rgb = [45u8, 5, 5];
        let mut rgb = image::RgbImage::new(64, 48);
        let in_fg = |x: u32, y: u32| (16..48).contains(&x) && (12..36).contains(&y);
        for (x, y, p) in rgb.enumerate_pixels_mut() {
            if in_fg(x, y) {
                *p = image::Rgb(subject_rgb);
            }
        }
        let input = DynamicImage::ImageRgb8(rgb);

        let no_prep = cut_background(
            &input,
            &mut session,
            &spec,
            &CutOptions {
                prep: PrepMode::None,
                decontaminate: false,
                ..CutOptions::default()
            },
        )
        .unwrap();
        let with_prep = cut_background(
            &input,
            &mut session,
            &spec,
            &CutOptions {
                prep: PrepMode::ShadowLift,
                prep_strength: 0.8,
                decontaminate: false,
                ..CutOptions::default()
            },
        )
        .unwrap();
        let with_auto = cut_background(
            &input,
            &mut session,
            &spec,
            &CutOptions {
                prep: PrepMode::Auto,
                prep_strength: 0.8,
                decontaminate: false,
                ..CutOptions::default()
            },
        )
        .unwrap();

        let iou_none = iou_binary(&no_prep, &in_fg);
        let iou_lift = iou_binary(&with_prep, &in_fg);
        let iou_auto = iou_binary(&with_auto, &in_fg);
        assert!(
            iou_none < 0.05,
            "expected miss without prep, got IoU={iou_none}"
        );
        assert!(
            iou_lift > 0.85,
            "expected clean mask with prep, got IoU={iou_lift}"
        );
        assert!(iou_lift > iou_none + 0.8);
        assert!((iou_auto - iou_lift).abs() < 1e-6);

        // The output RGB inside the subject must remain the exact original dark red, never lifted.
        for y in 16..32 {
            for x in 20..44 {
                let px = with_prep.get_pixel(x, y);
                assert!(px[3] >= 250, "interior pixel ({x},{y}) alpha={}", px[3]);
                assert_eq!(px.0[..3], subject_rgb, "color altered at ({x},{y})");
            }
        }
    }

    #[test]
    fn prep_auto_triggers_only_on_predominantly_dark_images() {
        let dark = DynamicImage::ImageRgb8(image::RgbImage::from_pixel(
            16,
            16,
            image::Rgb([20, 10, 10]),
        ));
        let bright = DynamicImage::ImageRgb8(image::RgbImage::from_pixel(
            16,
            16,
            image::Rgb([180, 180, 180]),
        ));

        let auto_opts = CutOptions {
            prep: PrepMode::Auto,
            prep_strength: 0.7,
            ..CutOptions::default()
        };
        let (dark_in, dark_lifted) = prepare_model_input(&dark, &auto_opts);
        let (bright_in, bright_lifted) = prepare_model_input(&bright, &auto_opts);

        assert!(dark_lifted);
        assert!(dark_in.to_rgb8().get_pixel(0, 0)[0] > 40);
        assert!(!bright_lifted);
        assert_eq!(bright_in.to_rgb8().get_pixel(0, 0).0, [180, 180, 180]);
    }
}
