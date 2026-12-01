//! Upscaling with a super-resolution ONNX model (SPAN x4), tiled so that large images never
//! need more memory than a tile.
//!
//! - **RGB** goes through the model; **alpha** goes either through the same model (as a grey
//!   image) or through Lanczos3 ([`AlphaMode`]).
//! - **Tiling**: the image is cut into `tile_size` windows that overlap by `tile_overlap`; each
//!   window's output is blended with a linear ramp across the overlap, so there are no seams.
//!   Output is assembled row band by row band, so only a band is ever held as `f32`.
//! - **Scale**: the network has a fixed native factor (x4). Smaller factors run the network
//!   at x4 and shrink every tile with Lanczos3 **in linear light** before blending.
//! - **Robustness**: if WebGPU runs out of buffer space the tile is halved (with an event the
//!   caller can show); with `--device auto`, if that is not enough, it falls back to the CPU.

use std::path::{Path, PathBuf};

use image::{GrayImage, Rgb32FImage, RgbImage, RgbaImage, imageops::FilterType};
use ort::{
    inputs,
    session::Session,
    value::{DynValue, Tensor, ValueType},
};
use serde::{Deserialize, Serialize};

use crate::{
    config::Device,
    error::{HasamiError, Result},
    models::{Dtype, UpscaleSpec},
    pipeline::cut::{dtype_matches, element_type_label, extract_f32},
    runtime::{Backend, create_session_with_backend},
};

/// Smallest tile the automatic reduction goes down to.
pub const MIN_TILE: u32 = 64;
/// Largest output accepted (pixels): it must fit in memory as an 8-bit RGBA image.
pub const MAX_OUTPUT_PIXELS: u64 = 400_000_000;

/// How the alpha channel is scaled.
///
/// The default is [`AlphaMode::Lanczos`]: measured against full-resolution mattes, the model
/// sharpens edges a little (about +1 dB PSNR on real BEN2 mattes) but makes most of the fully
/// opaque interior slightly translucent (75-90 % of those pixels land at 229-254 instead of
/// 255), loses badly on soft mattes (-15 dB) and costs a second network pass. See
/// `tests/real_upscale.rs`, which reproduces the comparison.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AlphaMode {
    /// Through the same model, as a 3-channel grey image of which one channel is kept.
    Model,
    /// Lanczos3 on the alpha channel alone.
    #[default]
    Lanczos,
}

/// Upscaling options.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct UpscaleOptions {
    /// Model id; `None` = the task's default model.
    pub model: Option<String>,
    /// Final factor. It cannot exceed the model's native one; smaller factors shrink the result.
    pub scale: u32,
    /// Side (px) of the input windows fed to the model, to bound memory.
    pub tile_size: u32,
    /// Overlap (px) between neighboring windows, blended smoothly.
    pub tile_overlap: u32,
    /// How alpha is scaled (RGB always goes through the model).
    pub alpha_mode: AlphaMode,
}

impl Default for UpscaleOptions {
    fn default() -> Self {
        Self {
            model: None,
            scale: 4,
            tile_size: 256,
            tile_overlap: 16,
            alpha_mode: AlphaMode::default(),
        }
    }
}

impl UpscaleOptions {
    /// Validates sensible ranges before running.
    pub fn validate(&self) -> Result<()> {
        if !(2..=8).contains(&self.scale) {
            return Err(HasamiError::InvalidOptions(format!(
                "scale must be between 2 and 8 (got {})",
                self.scale
            )));
        }
        if self.tile_size < 32 || self.tile_overlap * 2 >= self.tile_size {
            return Err(HasamiError::InvalidOptions(
                "tile_size must be >= 32 and tile_overlap * 2 < tile_size".into(),
            ));
        }
        Ok(())
    }
}

/// Something the caller may want to show while an image is processed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum UpscaleEvent {
    /// `done` of `total` tiles are finished (RGB and, if applicable, alpha).
    Progress { done: usize, total: usize },
    /// The GPU ran out of buffer space: processing restarts with a smaller tile.
    TileReduced { from: u32, to: u32 },
    /// WebGPU kept failing and the CPU takes over (only with `--device auto`).
    FellBackToCpu,
}

// ---------------------------------------------------------------------------------------
// Tiling (independent of ONNX, so it can be tested with any model)
// ---------------------------------------------------------------------------------------

/// Runs the network on one tile.
pub(crate) trait TileModel {
    /// `input` is planar CHW (3 x `h` x `w`) in `[0, 1]`; the result is planar
    /// 3 x (`h * native`) x (`w * native`).
    fn infer(&mut self, input: &[f32], h: usize, w: usize) -> Result<Vec<f32>>;
}

/// Parameters of one tiled pass.
#[derive(Debug, Clone, Copy)]
pub(crate) struct TiledParams {
    /// Native scale of the network.
    pub native: usize,
    /// Scale of the result (`<= native`).
    pub target: usize,
    pub tile: usize,
    pub overlap: usize,
    /// Shrink in linear light (colors) instead of on the encoded values (alpha).
    pub linear_light: bool,
}

/// Window origins along an axis: every `stride`, plus a last window flush with the end.
fn tile_starts(len: usize, win: usize, stride: usize) -> Vec<usize> {
    if len <= win {
        return vec![0];
    }
    let mut starts = Vec::new();
    let mut s = 0;
    while s + win < len {
        starts.push(s);
        s += stride;
    }
    starts.push(len - win);
    starts
}

/// Number of tiles a `w x h` image needs.
pub fn tile_count(w: u32, h: u32, tile: u32, overlap: u32) -> usize {
    let (w, h, tile, overlap) = (w as usize, h as usize, tile as usize, overlap as usize);
    let stride = tile - overlap;
    tile_starts(w, tile.min(w), stride).len() * tile_starts(h, tile.min(h), stride).len()
}

/// Blend weights along one axis of a window: 1 in the middle and a linear ramp of `ramp` pixels
/// on each side that has a neighbor. Two neighbors' ramps add up to exactly 1 in the overlap.
fn axis_weights(len: usize, ramp: usize, has_prev: bool, has_next: bool) -> Vec<f32> {
    let mut w = vec![1.0f32; len];
    let ramp = ramp.min(len / 2);
    for k in 0..ramp {
        let v = (k + 1) as f32 / (ramp + 1) as f32;
        if has_prev {
            w[k] *= v;
        }
        if has_next {
            w[len - 1 - k] *= v;
        }
    }
    w
}

fn srgb_to_linear(v: f32) -> f32 {
    if v <= 0.04045 {
        v / 12.92
    } else {
        ((v + 0.055) / 1.055).powf(2.4)
    }
}

fn linear_to_srgb(v: f32) -> f32 {
    if v <= 0.003_130_8 {
        v * 12.92
    } else {
        1.055 * v.powf(1.0 / 2.4) - 0.055
    }
}

/// Shrinks a planar `3 x oh x ow` tile to `th x tw` with Lanczos3.
fn shrink_planar(
    data: &[f32],
    (ow, oh): (usize, usize),
    (tw, th): (usize, usize),
    linear_light: bool,
) -> Vec<f32> {
    let plane = ow * oh;
    let mut interleaved = Vec::with_capacity(plane * 3);
    for i in 0..plane {
        for c in 0..3 {
            let v = data[c * plane + i].clamp(0.0, 1.0);
            interleaved.push(if linear_light { srgb_to_linear(v) } else { v });
        }
    }
    let img = Rgb32FImage::from_raw(ow as u32, oh as u32, interleaved).expect("sized buffer");
    let small = image::imageops::resize(&img, tw as u32, th as u32, FilterType::Lanczos3);
    let small_plane = tw * th;
    let mut out = vec![0f32; small_plane * 3];
    for (i, px) in small.pixels().enumerate() {
        for c in 0..3 {
            let v = px[c].clamp(0.0, 1.0);
            out[c * small_plane + i] = if linear_light { linear_to_srgb(v) } else { v };
        }
    }
    out
}

/// Upscales `src` window by window and assembles the result without ever holding more than a
/// band of tiles as `f32`. `tick` is called after every tile.
pub(crate) fn upscale_tiled(
    model: &mut dyn TileModel,
    src: &RgbImage,
    p: &TiledParams,
    tick: &mut dyn FnMut(),
) -> Result<RgbImage> {
    let (w, h) = (src.width() as usize, src.height() as usize);
    let (out_w, out_h) = (w * p.target, h * p.target);
    let (win_w, win_h) = (p.tile.min(w), p.tile.min(h));
    let stride = p.tile - p.overlap;
    let xs = tile_starts(w, win_w, stride);
    let ys = tile_starts(h, win_h, stride);
    let ramp = p.overlap * p.target;
    let (tile_ow, tile_oh) = (win_w * p.target, win_h * p.target);

    // Accumulators for the rows of the current band: 3 color planes and the weight sum.
    let band_rows = tile_oh;
    let plane = band_rows * out_w;
    let mut acc = vec![0f32; 3 * plane];
    let mut norm = vec![0f32; plane];
    let mut band_y0 = 0usize;
    let mut out = RgbImage::new(out_w as u32, out_h as u32);

    let flush = |acc: &[f32], norm: &[f32], rows: usize, band_y0: usize, out: &mut RgbImage| {
        let raw: &mut [u8] = out;
        for r in 0..rows {
            for x in 0..out_w {
                let n = norm[r * out_w + x].max(f32::MIN_POSITIVE);
                let dst = ((band_y0 + r) * out_w + x) * 3;
                for c in 0..3 {
                    let v = (acc[c * plane + r * out_w + x] / n).clamp(0.0, 1.0);
                    raw[dst + c] = (v * 255.0).round() as u8;
                }
            }
        }
    };

    let mut input = vec![0f32; 3 * win_w * win_h];
    for &y0 in &ys {
        let oy0 = y0 * p.target;
        if oy0 > band_y0 {
            let delta = oy0 - band_y0;
            flush(&acc, &norm, delta, band_y0, &mut out);
            for c in 0..3 {
                acc.copy_within(
                    c * plane + delta * out_w..c * plane + band_rows * out_w,
                    c * plane,
                );
                acc[c * plane + (band_rows - delta) * out_w..(c + 1) * plane].fill(0.0);
            }
            norm.copy_within(delta * out_w..band_rows * out_w, 0);
            norm[(band_rows - delta) * out_w..].fill(0.0);
            band_y0 = oy0;
        }
        let wy = axis_weights(tile_oh, ramp, y0 > 0, y0 + win_h < h);
        for &x0 in &xs {
            for c in 0..3 {
                for ty in 0..win_h {
                    for tx in 0..win_w {
                        input[c * win_w * win_h + ty * win_w + tx] =
                            f32::from(src.get_pixel((x0 + tx) as u32, (y0 + ty) as u32)[c]) / 255.0;
                    }
                }
            }
            let native_out = model.infer(&input, win_h, win_w)?;
            let (nw, nh) = (win_w * p.native, win_h * p.native);
            if native_out.len() != 3 * nw * nh {
                return Err(HasamiError::ModelOutput(format!(
                    "expected a tile of 3 x {nh} x {nw} values, got {}",
                    native_out.len()
                )));
            }
            let shrunk;
            let tile_out: &[f32] = if p.target == p.native {
                &native_out
            } else {
                shrunk = shrink_planar(&native_out, (nw, nh), (tile_ow, tile_oh), p.linear_light);
                &shrunk
            };

            let wx = axis_weights(tile_ow, ramp, x0 > 0, x0 + win_w < w);
            let ox0 = x0 * p.target;
            for ry in 0..tile_oh {
                for rx in 0..tile_ow {
                    let weight = wy[ry] * wx[rx];
                    let idx = ry * out_w + ox0 + rx;
                    norm[idx] += weight;
                    for c in 0..3 {
                        acc[c * plane + idx] +=
                            tile_out[c * tile_ow * tile_oh + ry * tile_ow + rx] * weight;
                    }
                }
            }
            tick();
        }
    }
    flush(&acc, &norm, out_h - band_y0, band_y0, &mut out);
    Ok(out)
}

// ---------------------------------------------------------------------------------------
// Memory-limit recovery
// ---------------------------------------------------------------------------------------

/// `true` if a provider error message looks like a buffer/memory limit (as opposed to, say, a
/// corrupt model), which a smaller tile can fix.
pub(crate) fn looks_like_buffer_limit(message: &str) -> bool {
    let m = message.to_lowercase();
    ["buffer", "exceeds", "out of memory", "allocation", "limit"]
        .iter()
        .any(|k| m.contains(k))
}

/// The next smaller tile (and a compatible overlap), or `None` at the floor.
pub(crate) fn reduced_tile(tile: u32, overlap: u32) -> Option<(u32, u32)> {
    let smaller = (tile / 2).max(MIN_TILE);
    (smaller < tile).then(|| (smaller, overlap.min(smaller / 4)))
}

/// Runs `attempt` and, while it fails with a buffer-limit error (and `reducible`), retries it with
/// a smaller tile, reporting each reduction.
pub(crate) fn with_tile_reduction<T>(
    tile: u32,
    overlap: u32,
    reducible: bool,
    events: &mut dyn FnMut(UpscaleEvent),
    mut attempt: impl FnMut(u32, u32, &mut dyn FnMut(UpscaleEvent)) -> Result<T>,
) -> Result<T> {
    let (mut tile, mut overlap) = (tile, overlap);
    loop {
        match attempt(tile, overlap, events) {
            Err(HasamiError::Runtime(msg)) if reducible && looks_like_buffer_limit(&msg) => {
                let Some((smaller, new_overlap)) = reduced_tile(tile, overlap) else {
                    return Err(HasamiError::Runtime(msg));
                };
                tracing::warn!(from = tile, to = smaller, error = %msg, "GPU buffer limit hit; reducing the tile");
                events(UpscaleEvent::TileReduced {
                    from: tile,
                    to: smaller,
                });
                tile = smaller;
                overlap = new_overlap;
            }
            other => return other,
        }
    }
}

// ---------------------------------------------------------------------------------------
// ONNX session
// ---------------------------------------------------------------------------------------

/// Compares the real ONNX types and shape with the catalog contract.
///
/// The spatial axes must be dynamic: a model exported for a fixed size cannot be tiled.
pub fn verify_upscale_io(session: &Session, spec: &UpscaleSpec) -> Result<()> {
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
    let shape: Vec<i64> = shape.iter().copied().collect();
    let channels_ok = shape.len() == 4 && (shape[1] == 3 || shape[1] < 0);
    let dynamic_space = shape.len() == 4 && shape[2] < 0 && shape[3] < 0;
    if !channels_ok || !dynamic_space {
        return mismatch(format!(
            "input `{}` has shape {shape:?}; an upscaling model needs [N, 3, H, W] with dynamic H and W (export it with dynamic axes)",
            input.name()
        ));
    }
    let output = session
        .outputs()
        .first()
        .ok_or_else(|| HasamiError::ModelSpecMismatch("the model declares no outputs".into()))?;
    let ValueType::Tensor { ty, shape, .. } = output.dtype() else {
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
    if shape.len() != 4 || (shape[1] != 3 && shape[1] >= 0) {
        return mismatch(format!(
            "output `{}` has shape {:?}; expected [N, 3, H, W]",
            output.name(),
            &shape[..]
        ));
    }
    Ok(())
}

/// [`TileModel`] backed by an ONNX Runtime session.
struct OnnxTiles<'a> {
    session: &'a mut Session,
    input_name: &'a str,
    spec: &'a UpscaleSpec,
}

impl TileModel for OnnxTiles<'_> {
    fn infer(&mut self, input: &[f32], h: usize, w: usize) -> Result<Vec<f32>> {
        let shape = [1i64, 3, h as i64, w as i64];
        let tensor: DynValue = match self.spec.dtype.input {
            Dtype::Fp32 => Tensor::from_array((shape, input.to_vec()))?.into_dyn(),
            Dtype::Fp16 => {
                let half: Vec<half::f16> = input.iter().map(|v| half::f16::from_f32(*v)).collect();
                Tensor::from_array((shape, half))?.into_dyn()
            }
        };
        let outputs = self.session.run(inputs![self.input_name => tensor])?;
        let (out_shape, data) = extract_f32(&outputs[0])?;
        let s = i64::from(self.spec.scale);
        let expected = [1, 3, h as i64 * s, w as i64 * s];
        if out_shape != expected {
            return Err(HasamiError::ModelOutput(format!(
                "expected an output of shape {expected:?} (scale x{s}), got {out_shape:?}"
            )));
        }
        Ok(data.into_owned())
    }
}

/// Upscaling session with automatic degradation (smaller tiles, then CPU).
pub struct UpscaleSession {
    session: Session,
    backend: Backend,
    device: Device,
    model_path: PathBuf,
    spec: UpscaleSpec,
    input_name: String,
}

impl std::fmt::Debug for UpscaleSession {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("UpscaleSession")
            .field("backend", &self.backend)
            .field("device", &self.device)
            .field("model_path", &self.model_path)
            .finish_non_exhaustive()
    }
}

impl UpscaleSession {
    /// Opens the model on the requested [`Device`] and verifies its I/O against `spec`.
    pub fn open(model_path: &Path, device: Device, spec: &UpscaleSpec) -> Result<Self> {
        let (session, backend, input_name) = Self::open_verified(model_path, device, spec)?;
        Ok(Self {
            session,
            backend,
            device,
            model_path: model_path.to_path_buf(),
            spec: spec.clone(),
            input_name,
        })
    }

    fn open_verified(
        model_path: &Path,
        device: Device,
        spec: &UpscaleSpec,
    ) -> Result<(Session, Backend, String)> {
        let (session, backend) = create_session_with_backend(model_path, device)?;
        verify_upscale_io(&session, spec)?;
        let input_name = session
            .inputs()
            .first()
            .map(|i| i.name().to_owned())
            .ok_or_else(|| HasamiError::ModelSpecMismatch("the model declares no inputs".into()))?;
        Ok((session, backend, input_name))
    }

    /// Backend active right now (it can go from WebGPU to CPU after a failure).
    pub fn backend(&self) -> Backend {
        self.backend
    }

    /// Native scale of the loaded model.
    pub fn native_scale(&self) -> u32 {
        self.spec.scale
    }

    /// One tiled pass over `src` with the given tile geometry.
    fn pass(
        &mut self,
        src: &RgbImage,
        target: usize,
        (tile, overlap): (u32, u32),
        linear_light: bool,
        progress: &mut dyn FnMut(),
    ) -> Result<RgbImage> {
        let params = TiledParams {
            native: self.spec.scale as usize,
            target,
            tile: tile as usize,
            overlap: overlap as usize,
            linear_light,
        };
        let mut model = OnnxTiles {
            session: &mut self.session,
            input_name: &self.input_name,
            spec: &self.spec,
        };
        upscale_tiled(&mut model, src, &params, progress)
    }

    /// Complete upscale (RGB and alpha) with one tile geometry.
    fn upscale_once(
        &mut self,
        input: &RgbaImage,
        opts: &UpscaleOptions,
        geometry: (u32, u32),
        events: &mut dyn FnMut(UpscaleEvent),
    ) -> Result<RgbaImage> {
        let (w, h) = input.dimensions();
        let target = opts.scale as usize;
        let has_alpha = input.pixels().any(|p| p[3] != 255);
        let model_alpha = has_alpha && opts.alpha_mode == AlphaMode::Model;
        let per_pass = tile_count(w, h, geometry.0, geometry.1);
        let total = per_pass * (1 + usize::from(model_alpha));
        let mut done = 0usize;
        let mut tick = |events: &mut dyn FnMut(UpscaleEvent)| {
            done += 1;
            events(UpscaleEvent::Progress { done, total });
        };

        let rgb = RgbImage::from_fn(w, h, |x, y| {
            let p = input.get_pixel(x, y);
            image::Rgb([p[0], p[1], p[2]])
        });
        let up_rgb = self.pass(&rgb, target, geometry, true, &mut || tick(events))?;
        drop(rgb);

        let (out_w, out_h) = up_rgb.dimensions();
        let up_alpha: Option<GrayImage> = if !has_alpha {
            None
        } else if model_alpha {
            let grey = RgbImage::from_fn(w, h, |x, y| {
                let a = input.get_pixel(x, y)[3];
                image::Rgb([a, a, a])
            });
            let up = self.pass(&grey, target, geometry, false, &mut || tick(events))?;
            Some(GrayImage::from_fn(out_w, out_h, |x, y| {
                image::Luma([up.get_pixel(x, y)[0]])
            }))
        } else {
            let alpha = GrayImage::from_fn(w, h, |x, y| image::Luma([input.get_pixel(x, y)[3]]));
            Some(image::imageops::resize(
                &alpha,
                out_w,
                out_h,
                FilterType::Lanczos3,
            ))
        };

        Ok(RgbaImage::from_fn(out_w, out_h, |x, y| {
            let c = up_rgb.get_pixel(x, y);
            let a = up_alpha.as_ref().map_or(255, |a| a.get_pixel(x, y)[0]);
            image::Rgba([c[0], c[1], c[2], a])
        }))
    }

    /// Upscales `input` by `opts.scale`.
    ///
    /// Reports progress and recoveries through `events`.
    pub fn upscale(
        &mut self,
        input: &RgbaImage,
        opts: &UpscaleOptions,
        events: &mut dyn FnMut(UpscaleEvent),
    ) -> Result<RgbaImage> {
        opts.validate()?;
        if opts.scale > self.spec.scale {
            return Err(HasamiError::InvalidOptions(format!(
                "this model scales x{}; --scale {} is larger (use 2..={})",
                self.spec.scale, opts.scale, self.spec.scale
            )));
        }
        let pixels =
            u64::from(input.width()) * u64::from(input.height()) * u64::from(opts.scale).pow(2);
        if pixels > MAX_OUTPUT_PIXELS {
            return Err(HasamiError::InvalidOptions(format!(
                "the result would have {pixels} pixels (limit {MAX_OUTPUT_PIXELS}); use a smaller --scale or a smaller image"
            )));
        }

        let reducible = self.backend == Backend::WebGpu;
        let result = with_tile_reduction(
            opts.tile_size,
            opts.tile_overlap,
            reducible,
            events,
            |tile, overlap, ev| self.upscale_once(input, opts, (tile, overlap), ev),
        );
        match result {
            Err(HasamiError::Runtime(msg)) if self.backend == Backend::WebGpu => {
                if self.device == Device::Auto {
                    tracing::info!(error = %msg, "WebGPU failed during upscaling; switching to CPU");
                    let (session, backend, name) =
                        Self::open_verified(&self.model_path, Device::Cpu, &self.spec)?;
                    self.session = session;
                    self.backend = backend;
                    self.input_name = name;
                    events(UpscaleEvent::FellBackToCpu);
                    self.upscale_once(input, opts, (opts.tile_size, opts.tile_overlap), events)
                } else {
                    Err(HasamiError::GpuUnavailable(format!(
                        "{msg}. Try --device auto (falls back to CPU if the GPU cannot cope), a smaller --tile, or --device cpu"
                    )))
                }
            }
            other => other,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::ModelDtypes;
    use crate::probe::{UpsampleMode, upsample};

    fn spec(scale: u32, input: Dtype, output: Dtype) -> UpscaleSpec {
        UpscaleSpec {
            scale,
            dtype: ModelDtypes { input, output },
        }
    }

    /// Opens a CPU session over a synthetic `x4` model.
    fn open(
        mode: UpsampleMode,
        input: Dtype,
        output: Dtype,
    ) -> (UpscaleSession, tempfile::TempDir) {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("up.onnx");
        std::fs::write(&path, upsample(4, mode, input, output)).unwrap();
        let session = UpscaleSession::open(&path, Device::Cpu, &spec(4, input, output)).unwrap();
        (session, dir)
    }

    fn open_nearest() -> (UpscaleSession, tempfile::TempDir) {
        open(UpsampleMode::Nearest, Dtype::Fp32, Dtype::Fp32)
    }

    /// Deterministic pseudo-noise so every pixel differs from its neighbors.
    fn noise(w: u32, h: u32) -> RgbaImage {
        let mut state = 0x2545_f491_u32;
        RgbaImage::from_fn(w, h, |_, _| {
            let mut next = || {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                (state >> 24) as u8
            };
            image::Rgba([next(), next(), next(), 255])
        })
    }

    /// Smooth diagonal gradient.
    fn gradient(w: u32, h: u32) -> RgbaImage {
        RgbaImage::from_fn(w, h, |x, y| {
            let v = ((x * 255) / w.max(1)) as u8;
            image::Rgba([v, ((y * 255) / h.max(1)) as u8, 128, 255])
        })
    }

    fn opts(scale: u32, tile: u32, overlap: u32) -> UpscaleOptions {
        UpscaleOptions {
            scale,
            tile_size: tile,
            tile_overlap: overlap,
            ..UpscaleOptions::default()
        }
    }

    fn run(session: &mut UpscaleSession, img: &RgbaImage, o: &UpscaleOptions) -> RgbaImage {
        session.upscale(img, o, &mut |_| {}).unwrap()
    }

    fn max_diff(a: &RgbaImage, b: &RgbaImage) -> u8 {
        assert_eq!(a.dimensions(), b.dimensions());
        a.as_raw()
            .iter()
            .zip(b.as_raw())
            .map(|(x, y)| x.abs_diff(*y))
            .max()
            .unwrap_or(0)
    }

    // --- Options and policies ----------------------------------------------------------

    #[test]
    fn defaults_are_valid() {
        let o = UpscaleOptions::default();
        o.validate().unwrap();
        assert_eq!((o.scale, o.tile_size, o.tile_overlap), (4, 256, 16));
    }

    #[test]
    fn rejects_bad_options() {
        assert!(opts(1, 256, 16).validate().is_err());
        assert!(opts(9, 256, 16).validate().is_err());
        assert!(opts(4, 64, 32).validate().is_err());
        assert!(opts(4, 16, 0).validate().is_err());
    }

    #[test]
    fn alpha_mode_serde_roundtrip() {
        for mode in [AlphaMode::Model, AlphaMode::Lanczos] {
            let json = serde_json::to_string(&mode).unwrap();
            assert_eq!(serde_json::from_str::<AlphaMode>(&json).unwrap(), mode);
        }
        assert_eq!(
            serde_json::to_string(&AlphaMode::Lanczos).unwrap(),
            "\"lanczos\""
        );
    }

    #[test]
    fn tile_windows_cover_the_axis_exactly() {
        for len in 1..120usize {
            for (win, stride) in [(32usize, 24usize), (16, 16), (50, 10), (7, 5)] {
                let win = win.min(len);
                let starts = tile_starts(len, win, stride.min(win));
                assert_eq!(starts[0], 0, "len {len} win {win}");
                assert_eq!(starts.last().unwrap() + win, len, "len {len} win {win}");
                assert!(starts.windows(2).all(|p| p[0] < p[1] && p[1] - p[0] <= win));
            }
        }
    }

    #[test]
    fn neighbor_ramps_add_up_to_one() {
        let (len, ramp) = (40usize, 8usize);
        let first = axis_weights(len, ramp, false, true);
        let second = axis_weights(len, ramp, true, true);
        // Window 2 starts `len - ramp` after window 1: the overlap is `ramp` long.
        for k in 0..ramp {
            let sum = first[len - ramp + k] + second[k];
            assert!((sum - 1.0).abs() < 1e-6, "k = {k}: {sum}");
        }
        // Image edges (no neighbor) are untouched and no weight is ever zero.
        assert!(first[..len - ramp].iter().all(|w| *w == 1.0));
        assert!(second.iter().all(|w| *w > 0.0));
    }

    #[test]
    fn tile_count_matches_the_windows() {
        assert_eq!(tile_count(100, 100, 256, 16), 1);
        assert_eq!(tile_count(256, 256, 256, 16), 1);
        assert_eq!(tile_count(257, 256, 256, 16), 2);
        assert_eq!(tile_count(1000, 1000, 256, 16), 25);
    }

    #[test]
    fn buffer_limit_errors_are_recognized() {
        assert!(looks_like_buffer_limit(
            "Too many storage buffers in shader"
        ));
        assert!(looks_like_buffer_limit(
            "Buffer size 256 MiB exceeds the max buffer size limit"
        ));
        assert!(looks_like_buffer_limit("out of memory"));
        assert!(!looks_like_buffer_limit(
            "invalid graph: node `x` has no input"
        ));
    }

    #[test]
    fn tile_reduction_sequence_stops_at_the_floor() {
        assert_eq!(reduced_tile(256, 16), Some((128, 16)));
        assert_eq!(reduced_tile(128, 16), Some((64, 16)));
        assert_eq!(reduced_tile(64, 16), None);
        // The overlap is kept compatible (2 * overlap < tile).
        assert_eq!(reduced_tile(128, 60), Some((64, 16)));
        assert_eq!(reduced_tile(100, 20), Some((64, 16)));
    }

    #[test]
    fn a_buffer_limit_failure_restarts_with_a_smaller_tile() {
        let mut seen = Vec::new();
        let mut events = Vec::new();
        let got = with_tile_reduction(256, 16, true, &mut |e| events.push(e), |tile, _, _| {
            seen.push(tile);
            if tile > 100 {
                Err(HasamiError::Runtime("buffer size exceeds the limit".into()))
            } else {
                Ok(tile)
            }
        })
        .unwrap();
        assert_eq!(got, 64);
        assert_eq!(seen, [256, 128, 64]);
        assert_eq!(
            events,
            [
                UpscaleEvent::TileReduced { from: 256, to: 128 },
                UpscaleEvent::TileReduced { from: 128, to: 64 },
            ]
        );
    }

    #[test]
    fn other_failures_and_non_gpu_runs_are_not_retried() {
        let mut calls = 0;
        let err = with_tile_reduction(256, 16, true, &mut |_| {}, |_, _, _| -> Result<()> {
            calls += 1;
            Err(HasamiError::Runtime("invalid graph".into()))
        });
        assert!(err.is_err());
        assert_eq!(calls, 1);

        let mut calls = 0;
        let err = with_tile_reduction(256, 16, false, &mut |_| {}, |_, _, _| -> Result<()> {
            calls += 1;
            Err(HasamiError::Runtime("buffer limit".into()))
        });
        assert!(err.is_err());
        assert_eq!(calls, 1);

        // Always failing: it gives up at the floor, with the original error.
        let mut calls = 0;
        let err = with_tile_reduction(256, 16, true, &mut |_| {}, |_, _, _| -> Result<()> {
            calls += 1;
            Err(HasamiError::Runtime("buffer limit".into()))
        });
        assert!(matches!(err, Err(HasamiError::Runtime(m)) if m == "buffer limit"));
        assert_eq!(calls, 3);
    }

    // --- Output sizes and tiling equivalence (synthetic ONNX x4 model) -------------------

    #[test]
    fn output_sizes_follow_the_requested_scale() {
        let (mut session, _dir) = open_nearest();
        for (w, h) in [(1, 1), (5, 3), (40, 40), (70, 45)] {
            let img = noise(w, h);
            let x4 = run(&mut session, &img, &opts(4, 32, 8));
            assert_eq!(x4.dimensions(), (w * 4, h * 4), "{w}x{h} x4");
            let x2 = run(&mut session, &img, &opts(2, 32, 8));
            assert_eq!(x2.dimensions(), (w * 2, h * 2), "{w}x{h} x2");
        }
    }

    #[test]
    fn the_nearest_model_repeats_every_pixel_in_a_4x4_block() {
        let (mut session, _dir) = open_nearest();
        let img = noise(9, 7);
        let out = run(&mut session, &img, &opts(4, 256, 16));
        for (x, y, p) in out.enumerate_pixels() {
            assert_eq!(p, img.get_pixel(x / 4, y / 4), "({x}, {y})");
        }
    }

    #[test]
    fn tiled_output_equals_whole_image_output() {
        let (mut session, _dir) = open_nearest();
        // Sizes that are not multiples of the tile, with a 1-pixel and a wide image too.
        for (w, h) in [(70, 45), (33, 97), (31, 31), (130, 5), (1, 90)] {
            let img = noise(w, h);
            let whole = run(&mut session, &img, &opts(4, 256, 16));
            for (tile, overlap) in [(32, 8), (40, 4), (64, 16), (34, 0)] {
                let tiled = run(&mut session, &img, &opts(4, tile, overlap));
                assert_eq!(tiled, whole, "{w}x{h} tile {tile} overlap {overlap}");
            }
        }
    }

    #[test]
    fn tiled_equals_whole_with_an_interpolating_model() {
        let (mut session, _dir) = open(UpsampleMode::Linear, Dtype::Fp32, Dtype::Fp32);
        let img = gradient(90, 70);
        let whole = run(&mut session, &img, &opts(4, 256, 16));
        let tiled = run(&mut session, &img, &opts(4, 32, 8));
        // Bilinear tiles differ from the whole image only at their borders, which the blend
        // downweights: at most a couple of levels.
        assert!(
            max_diff(&whole, &tiled) <= 2,
            "{}",
            max_diff(&whole, &tiled)
        );
    }

    #[test]
    fn scale_2_is_the_x4_result_shrunk_with_lanczos() {
        let (mut session, _dir) = open_nearest();
        // A flat color stays exactly that color through the linear-light round trip.
        let flat = RgbaImage::from_pixel(20, 20, image::Rgba([200, 120, 30, 255]));
        let out = run(&mut session, &flat, &opts(2, 32, 8));
        assert_eq!(out.dimensions(), (40, 40));
        assert!(
            out.pixels().all(|p| p.0 == [200, 120, 30, 255]),
            "{:?}",
            out.get_pixel(5, 5)
        );

        // Tiled and whole x2 agree to within rounding on a smooth image.
        let img = gradient(75, 60);
        let whole = run(&mut session, &img, &opts(2, 256, 16));
        let tiled = run(&mut session, &img, &opts(2, 32, 8));
        assert!(
            max_diff(&whole, &tiled) <= 2,
            "{}",
            max_diff(&whole, &tiled)
        );
    }

    #[test]
    fn shrinking_colors_happens_in_linear_light() {
        // A 1-pixel black/white checkerboard averages to mid grey. In linear light that mean is
        // ~188 once encoded; a naive average of the encoded values would give 128.
        let (side, small) = (32usize, 16usize);
        let mut data = vec![0f32; 3 * side * side];
        for c in 0..3 {
            for y in 0..side {
                for x in 0..side {
                    data[c * side * side + y * side + x] = ((x + y) % 2) as f32;
                }
            }
        }
        let center = |v: &[f32]| (v[small * small / 2 + small / 2] * 255.0).round() as i32;
        let linear = shrink_planar(&data, (side, side), (small, small), true);
        let encoded = shrink_planar(&data, (side, side), (small, small), false);
        assert!((center(&linear) - 188).abs() <= 6, "{}", center(&linear));
        assert!((center(&encoded) - 128).abs() <= 6, "{}", center(&encoded));
    }

    #[test]
    fn fp16_models_work_too() {
        let (mut session, _dir) = open(UpsampleMode::Nearest, Dtype::Fp16, Dtype::Fp16);
        let img = noise(40, 30);
        let out = run(&mut session, &img, &opts(4, 32, 8));
        for (x, y, p) in out.enumerate_pixels() {
            let want = img.get_pixel(x / 4, y / 4);
            assert!(max_diff_px(p, want) <= 1, "({x}, {y})");
        }
    }

    fn max_diff_px(a: &image::Rgba<u8>, b: &image::Rgba<u8>) -> u8 {
        a.0.iter()
            .zip(b.0)
            .map(|(x, y)| x.abs_diff(y))
            .max()
            .unwrap()
    }

    // --- Seams ------------------------------------------------------------------------------

    /// Nearest x4 whose tiles are slightly wrong at their borders, like a real network that has
    /// less context there.
    struct BorderBias {
        scale: usize,
        bias: f32,
        ring: usize,
    }

    impl TileModel for BorderBias {
        fn infer(&mut self, input: &[f32], h: usize, w: usize) -> Result<Vec<f32>> {
            let (oh, ow) = (h * self.scale, w * self.scale);
            let mut out = vec![0f32; 3 * oh * ow];
            for c in 0..3 {
                for oy in 0..oh {
                    for ox in 0..ow {
                        let mut v = input[c * h * w + (oy / self.scale) * w + ox / self.scale];
                        let edge = oy < self.ring
                            || ox < self.ring
                            || oy >= oh - self.ring
                            || ox >= ow - self.ring;
                        if edge {
                            v += self.bias;
                        }
                        out[c * oh * ow + oy * ow + ox] = v;
                    }
                }
            }
            Ok(out)
        }
    }

    fn biased_run(overlap: usize) -> RgbImage {
        let gradient = RgbImage::from_fn(96, 40, |x, _| {
            let v = ((x as f32 / 95.0) * 200.0) as u8;
            image::Rgb([v, v, v])
        });
        let params = TiledParams {
            native: 4,
            target: 4,
            tile: 32,
            overlap,
            linear_light: false,
        };
        let mut model = BorderBias {
            scale: 4,
            bias: 0.1,
            ring: 2,
        };
        upscale_tiled(&mut model, &gradient, &params, &mut || {}).unwrap()
    }

    /// Largest jump between horizontally adjacent pixels away from the image border.
    fn max_horizontal_jump(img: &RgbImage) -> u8 {
        let (w, h) = img.dimensions();
        let mut worst = 0;
        for y in 8..h - 8 {
            for x in 8..w - 9 {
                worst = worst.max(img.get_pixel(x, y)[0].abs_diff(img.get_pixel(x + 1, y)[0]));
            }
        }
        worst
    }

    #[test]
    fn blending_hides_tile_borders_that_are_visible_without_it() {
        // The gradient climbs 200 levels over 96 pixels: ~2 per input pixel, 8 at a x4 block edge.
        // Without overlap the tile border bias shows as a jump of ~25 levels (0.1 * 255).
        let hard = max_horizontal_jump(&biased_run(0));
        assert!(hard >= 25, "control without blending: {hard}");
        // With a blended overlap the border bias is ramped away: only the gradient remains.
        let soft = max_horizontal_jump(&biased_run(8));
        assert!(soft <= 14, "with blending: {soft}");
    }

    // --- Alpha ------------------------------------------------------------------------------

    /// 40x40, a red disc with a soft alpha edge on transparent.
    fn soft_disc() -> RgbaImage {
        RgbaImage::from_fn(40, 40, |x, y| {
            let d = ((x as f32 - 19.5).powi(2) + (y as f32 - 19.5).powi(2)).sqrt();
            let a = (0.5 - (d - 12.0) / 3.0).clamp(0.0, 1.0);
            image::Rgba([220, 20, 20, (a * 255.0).round() as u8])
        })
    }

    #[test]
    fn alpha_modes_keep_alpha_and_differ_in_how_they_scale_it() {
        let (mut session, _dir) = open_nearest();
        let img = soft_disc();
        let model = run(
            &mut session,
            &img,
            &UpscaleOptions {
                alpha_mode: AlphaMode::Model,
                ..opts(4, 32, 8)
            },
        );
        let lanczos = run(
            &mut session,
            &img,
            &UpscaleOptions {
                alpha_mode: AlphaMode::Lanczos,
                ..opts(4, 32, 8)
            },
        );
        assert_eq!(model.dimensions(), (160, 160));
        assert_eq!(lanczos.dimensions(), (160, 160));
        // The "model" here is nearest: alpha is blocky. Lanczos interpolates smoothly.
        for (x, y, p) in model.enumerate_pixels() {
            assert_eq!(p[3], img.get_pixel(x / 4, y / 4)[3], "({x}, {y})");
        }
        assert!(max_diff(&model, &lanczos) > 5);
        // Inside the disc and far outside, both agree.
        for out in [&model, &lanczos] {
            assert_eq!(out.get_pixel(80, 80)[3], 255);
            assert_eq!(out.get_pixel(2, 2)[3], 0);
        }
    }

    #[test]
    fn lanczos_alpha_is_the_default_and_needs_no_second_pass() {
        assert_eq!(AlphaMode::default(), AlphaMode::Lanczos);
        let (mut session, _dir) = open_nearest();
        let mut events = Vec::new();
        session
            .upscale(&soft_disc(), &opts(4, 32, 8), &mut |e| events.push(e))
            .unwrap();
        assert_eq!(events.len(), tile_count(40, 40, 32, 8));
    }

    #[test]
    fn opaque_images_skip_the_alpha_pass() {
        let (mut session, _dir) = open_nearest();
        let img = noise(40, 40);
        let mut events = Vec::new();
        let out = session
            .upscale(&img, &opts(4, 32, 8), &mut |e| events.push(e))
            .unwrap();
        assert!(out.pixels().all(|p| p[3] == 255));
        let per_pass = tile_count(40, 40, 32, 8);
        assert_eq!(
            events.last(),
            Some(&UpscaleEvent::Progress {
                done: per_pass,
                total: per_pass
            })
        );
    }

    #[test]
    fn model_alpha_adds_a_second_pass_to_the_progress() {
        let (mut session, _dir) = open_nearest();
        let mut events = Vec::new();
        let model_alpha = UpscaleOptions {
            alpha_mode: AlphaMode::Model,
            ..opts(4, 32, 8)
        };
        session
            .upscale(&soft_disc(), &model_alpha, &mut |e| events.push(e))
            .unwrap();
        let per_pass = tile_count(40, 40, 32, 8);
        assert_eq!(events.len(), 2 * per_pass);
        assert_eq!(
            events.last(),
            Some(&UpscaleEvent::Progress {
                done: 2 * per_pass,
                total: 2 * per_pass
            })
        );
    }

    // --- Errors ---------------------------------------------------------------------------------

    #[test]
    fn asking_for_more_than_the_native_scale_is_an_error() {
        let (mut session, _dir) = open_nearest();
        let err = session
            .upscale(&noise(8, 8), &opts(8, 32, 8), &mut |_| {})
            .unwrap_err();
        assert!(matches!(err, HasamiError::InvalidOptions(_)), "{err}");
    }

    #[test]
    fn models_that_do_not_fit_the_contract_are_rejected_when_opened() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("m.onnx");

        // A segmentation-like model: fixed size and one output channel.
        std::fs::write(
            &path,
            crate::probe::mean_over_channels(32, 32, Dtype::Fp32, Dtype::Fp32),
        )
        .unwrap();
        let err = UpscaleSession::open(&path, Device::Cpu, &spec(4, Dtype::Fp32, Dtype::Fp32))
            .unwrap_err();
        assert!(matches!(err, HasamiError::ModelSpecMismatch(_)), "{err}");

        // The right graph but another precision than the catalog says.
        std::fs::write(
            &path,
            upsample(4, UpsampleMode::Nearest, Dtype::Fp32, Dtype::Fp32),
        )
        .unwrap();
        let err = UpscaleSession::open(&path, Device::Cpu, &spec(4, Dtype::Fp16, Dtype::Fp32))
            .unwrap_err();
        assert!(matches!(err, HasamiError::ModelSpecMismatch(m) if m.contains("dtype.input")));

        // A model whose real scale differs from the catalog fails at the first tile.
        let mut session =
            UpscaleSession::open(&path, Device::Cpu, &spec(2, Dtype::Fp32, Dtype::Fp32)).unwrap();
        let err = session
            .upscale(&noise(8, 8), &opts(2, 32, 8), &mut |_| {})
            .unwrap_err();
        assert!(matches!(err, HasamiError::ModelOutput(_)), "{err}");
    }

    #[test]
    fn a_missing_model_file_is_reported() {
        let err = UpscaleSession::open(
            Path::new("/nonexistent/model.onnx"),
            Device::Cpu,
            &spec(4, Dtype::Fp32, Dtype::Fp32),
        )
        .unwrap_err();
        assert!(matches!(err, HasamiError::ModelNotInstalled(_)));
    }

    #[test]
    fn oversized_results_are_refused_before_any_work() {
        let (mut session, _dir) = open_nearest();
        let huge = RgbaImage::new(30_000, 30_000); // x2 = 3.6e9 px
        let err = session
            .upscale(&huge, &opts(2, 256, 16), &mut |_| {})
            .unwrap_err();
        assert!(matches!(err, HasamiError::InvalidOptions(m) if m.contains("pixels")));
    }
}
