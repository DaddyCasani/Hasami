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
//! 4. The mask becomes the alpha channel of the original image ([`apply_mask`]).
//! 5. **Auto-trim** to the subject's bounding box ([`auto_trim`]) and optional solid **background**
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

use crate::{
    config::Device,
    error::{HasamiError, Result},
    models::{Dtype, OutputKind, SegmentationSpec},
    runtime::{Backend, create_session_with_backend},
};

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
        let hex = t.strip_prefix('#').unwrap_or(t);
        let invalid = || HasamiError::InvalidColor(s.to_owned());
        if !hex.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err(invalid());
        }
        let nibble = |i: usize| u8::from_str_radix(&hex[i..=i], 16).map_err(|_| invalid());
        let byte = |i: usize| u8::from_str_radix(&hex[i..i + 2], 16).map_err(|_| invalid());
        match hex.len() {
            3 => Ok(Self::Solid([
                nibble(0)? * 17,
                nibble(1)? * 17,
                nibble(2)? * 17,
            ])),
            6 => Ok(Self::Solid([byte(0)?, byte(2)?, byte(4)?])),
            _ => Err(invalid()),
        }
    }
}

/// Background-removal options (independent of the model).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct CutOptions {
    /// Crops the canvas to the subject's bounding box.
    pub trim: bool,
    /// Margin in pixels around the subject after the trim (added as extra canvas).
    pub padding: u32,
    /// A pixel belongs to the subject if its alpha is **greater** than this threshold (0 = any alpha).
    pub trim_alpha_threshold: u8,
    /// Transparent or composited over a solid color.
    pub background: Background,
}

/// Human-readable name of a tensor type for error messages.
fn element_type_label(ty: TensorElementType) -> String {
    match ty {
        TensorElementType::Float32 => "fp32".into(),
        TensorElementType::Float16 => "fp16".into(),
        other => format!("{other:?}"),
    }
}

fn dtype_matches(ty: TensorElementType, expected: Dtype) -> bool {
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
fn extract_f32(value: &DynValue) -> Result<(Vec<i64>, Cow<'_, [f32]>)> {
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
    let mask = infer_mask(input, session, spec)?;
    let mut result = apply_mask(input, &mask);
    if opts.trim {
        result = auto_trim(&result, opts.padding, opts.trim_alpha_threshold);
    }
    if let Background::Solid(color) = opts.background {
        result = composite_over(&result, color);
    }
    Ok(result)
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
        img.put_pixel(15, 15, Rgba([1, 1, 1, 10])); // ruido casi transparente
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
        img.put_pixel(0, 0, Rgba([255, 0, 0, 255])); // opaco: no cambia
        img.put_pixel(1, 0, Rgba([255, 0, 0, 128])); // semitransparente
        img.put_pixel(2, 0, Rgba([9, 9, 9, 0])); // transparente: fondo puro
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
            assert!(bad.parse::<Background>().is_err(), "{bad:?} debería fallar");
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
        let session = create_session(&path, Device::Cpu).expect("el ONNX sintético debe cargar");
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
        assert!(out.get_pixel(32, 18)[3] > 250, "centro del rectángulo");
        assert!(out.get_pixel(2, 2)[3] < 5, "esquina de fondo");
        // The original RGB is preserved.
        assert_eq!(out.get_pixel(32, 18).0[..3], [255, 255, 255]);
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
        assert!((w as i32 - (24 + 8)).abs() <= 4, "ancho {w}");
        assert!((h as i32 - (16 + 8)).abs() <= 4, "alto {h}");
        assert_eq!(trimmed.get_pixel(0, 0)[3], 0, "el margen es transparente");

        opts.background = Background::Solid([255, 0, 0]);
        let solid = cut_background(&input, &mut session, &spec, &opts).unwrap();
        assert!(solid.pixels().all(|p| p[3] == 255), "fondo opaco");
        assert_eq!(solid.get_pixel(0, 0).0, [255, 0, 0, 255], "margen rojo");
        let (w, h) = solid.dimensions();
        assert_eq!(solid.get_pixel(w / 2, h / 2).0, [255, 255, 255, 255]);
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
}
