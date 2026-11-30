//! Quitafondos: segmentación con un modelo ONNX (BEN2 / BiRefNet), auto-trim y composición
//! sobre color sólido opcional.
//!
//! Flujo de [`cut_background`]:
//!
//! 1. **Preprocesado**: RGB, resize a `input_size`² (Lanczos3), normalización por canal y
//!    tensor NCHW `[1, 3, S, S]` en `f32` ([`preprocess`]).
//! 2. **Inferencia** con `ort`; se toma la primera salida como máscara.
//! 3. **Postprocesado**: sigmoide si son logits, normalización min-max opcional, paso a `u8` y
//!    resize de la máscara al tamaño original ([`postprocess_mask`]).
//! 4. La máscara pasa a ser el canal alfa de la imagen original ([`apply_mask`]).
//! 5. **Auto-trim** al bounding box del sujeto ([`auto_trim`]) y **fondo** sólido opcional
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
    value::{DynValue, Tensor},
};

use crate::{
    config::Device,
    error::{HasamiError, Result},
    models::{Activation, ModelEntry, PostprocessSpec, PreprocessSpec},
    runtime::{Backend, create_session_with_backend},
};

/// Fondo de la imagen final.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Background {
    /// Canal alfa real (por defecto).
    #[default]
    Transparent,
    /// Compuesto sobre un color RGB opaco.
    Solid([u8; 3]),
}

impl FromStr for Background {
    type Err = HasamiError;

    /// Acepta `transparent`, `none`, `#rgb`, `#rrggbb` (con o sin `#`).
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

/// Opciones del recorte de fondo.
#[derive(Debug, Clone, PartialEq)]
pub struct CutOptions {
    /// Preprocesado del modelo (tamaño de entrada, media y desviación).
    pub preprocess: PreprocessSpec,
    /// Postprocesado de la máscara.
    pub postprocess: PostprocessSpec,
    /// Recorta el lienzo al bounding box del sujeto.
    pub trim: bool,
    /// Margen en píxeles alrededor del sujeto tras el trim (se añade como lienzo extra).
    pub padding: u32,
    /// Un píxel pertenece al sujeto si su alfa es **mayor** que este umbral (0 = cualquier alfa).
    pub trim_alpha_threshold: u8,
    /// Transparente o compuesto sobre un color sólido.
    pub background: Background,
}

impl Default for CutOptions {
    fn default() -> Self {
        Self {
            preprocess: PreprocessSpec::default(),
            postprocess: PostprocessSpec::default(),
            trim: false,
            padding: 0,
            trim_alpha_threshold: 0,
            background: Background::Transparent,
        }
    }
}

impl CutOptions {
    /// Opciones con el pre/postprocesado propio de un modelo del catálogo.
    pub fn for_model(entry: &ModelEntry) -> Self {
        Self {
            preprocess: entry.preprocess_spec(),
            postprocess: entry.postprocess_spec(),
            ..Self::default()
        }
    }
}

/// Convierte la imagen a un tensor NCHW `[1, 3, S, S]` aplanado (`f32`).
///
/// `S = spec.input_size`; cada canal se escala a `[0, 1]` y se normaliza con `(v - mean) / std`.
pub fn preprocess(input: &DynamicImage, spec: &PreprocessSpec) -> Vec<f32> {
    let size = spec.input_size;
    let resized = image::imageops::resize(&input.to_rgb8(), size, size, FilterType::Lanczos3);
    let plane = (size as usize) * (size as usize);
    let mut data = vec![0.0f32; 3 * plane];
    for (i, pixel) in resized.pixels().enumerate() {
        for c in 0..3 {
            let v = f32::from(pixel[c]) / 255.0;
            data[c * plane + i] = (v - spec.mean[c]) / spec.std[c];
        }
    }
    data
}

/// Convierte la salida cruda del modelo en una máscara `[0, 1]`.
///
/// Aplica la activación indicada (en `Auto`, sigmoide solo si hay logits fuera de `[0, 1]`) y,
/// si `min_max_normalize`, reescala el rango a `[0, 1]`. Los NaN se tratan como 0.
pub fn postprocess_mask(raw: &[f32], spec: &PostprocessSpec) -> Vec<f32> {
    let mut mask: Vec<f32> = raw
        .iter()
        .map(|v| if v.is_nan() { 0.0 } else { *v })
        .collect();

    let apply_sigmoid = match spec.activation {
        Activation::Sigmoid => true,
        Activation::None => false,
        Activation::Auto => mask.iter().any(|v| !(0.0..=1.0).contains(v)),
    };
    if apply_sigmoid {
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

/// Máscara `[0, 1]` (fila a fila, `w * h`) a imagen de 8 bits.
fn mask_to_gray(width: u32, height: u32, mask: &[f32]) -> Result<GrayImage> {
    let bytes: Vec<u8> = mask.iter().map(|v| (v * 255.0).round() as u8).collect();
    GrayImage::from_raw(width, height, bytes)
        .ok_or_else(|| HasamiError::ModelOutput("dimensiones de máscara inconsistentes".into()))
}

/// Extrae un tensor como `f32`, aceptando también salidas FP16 (BEN2 exporta en FP16).
fn extract_f32(value: &DynValue) -> Result<(Vec<i64>, Cow<'_, [f32]>)> {
    if let Ok((shape, data)) = value.try_extract_tensor::<f32>() {
        return Ok((shape.iter().copied().collect(), Cow::Borrowed(data)));
    }
    let (shape, data) = value.try_extract_tensor::<half::f16>().map_err(|_| {
        HasamiError::ModelOutput(format!(
            "tipo de salida no soportado ({:?}); se esperaba float32 o float16",
            value.dtype()
        ))
    })?;
    Ok((
        shape.iter().copied().collect(),
        Cow::Owned(data.iter().map(|v| v.to_f32()).collect()),
    ))
}

/// Ejecuta el modelo y devuelve la máscara en la resolución nativa de su salida.
fn infer_mask(input: &DynamicImage, session: &mut Session, opts: &CutOptions) -> Result<GrayImage> {
    let size = i64::from(opts.preprocess.input_size);
    let input_name = session
        .inputs()
        .first()
        .ok_or_else(|| HasamiError::ModelOutput("el modelo no declara entradas".into()))?
        .name()
        .to_owned();

    let data = preprocess(input, &opts.preprocess);
    let tensor = Tensor::from_array(([1i64, 3, size, size], data))?;
    let outputs = session.run(inputs![input_name.as_str() => tensor])?;

    let (shape, raw) = extract_f32(&outputs[0])?;
    if shape.len() < 2 {
        return Err(HasamiError::ModelOutput(format!(
            "se esperaba al menos 2 dimensiones, forma recibida {shape:?}"
        )));
    }
    let h = shape[shape.len() - 2];
    let w = shape[shape.len() - 1];
    if h <= 0 || w <= 0 || (h as usize) * (w as usize) != raw.len() {
        return Err(HasamiError::ModelOutput(format!(
            "se esperaba una máscara de un solo canal (forma [1, 1, H, W]), forma recibida {shape:?}"
        )));
    }

    let mask = postprocess_mask(&raw, &opts.postprocess);
    mask_to_gray(w as u32, h as u32, &mask)
}

/// Aplica `mask` como canal alfa de `original`, reescalando la máscara a su tamaño.
///
/// Si la imagen original ya tenía transparencia, ambos alfas se multiplican.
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

/// Bounding box `(x, y, w, h)` de los píxeles con alfa `> threshold`, si existe alguno.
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

/// Recorta el exceso transparente alrededor del sujeto.
///
/// El resultado mide `bbox + 2 * padding` en cada eje: el margen se añade como lienzo
/// transparente, así que `padding` es siempre exacto aunque el sujeto toque el borde.
/// Si no hay ningún píxel por encima del umbral se devuelve la imagen sin cambios.
pub fn auto_trim(img: &RgbaImage, padding: u32, threshold: u8) -> RgbaImage {
    let Some((x, y, w, h)) = subject_bounds(img, threshold) else {
        tracing::warn!("la máscara está vacía; no se aplica auto-trim");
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

/// Compone `img` sobre un color sólido; el resultado es totalmente opaco.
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

/// Quita el fondo de `input` con el modelo de `session`.
///
/// Devuelve la imagen RGBA a resolución original (o recortada con `opts.trim`), transparente o
/// compuesta sobre `opts.background`.
pub fn cut_background(
    input: &DynamicImage,
    session: &mut Session,
    opts: &CutOptions,
) -> Result<RgbaImage> {
    let mask = infer_mask(input, session, opts)?;
    let mut result = apply_mask(input, &mask);
    if opts.trim {
        result = auto_trim(&result, opts.padding, opts.trim_alpha_threshold);
    }
    if let Background::Solid(color) = opts.background {
        result = composite_over(&result, color);
    }
    Ok(result)
}

/// `true` si un fallo de inferencia debe reintentarse en CPU.
///
/// Solo con `--device auto` y WebGPU activo: `gpu` debe fallar con claridad y `cpu` no tiene
/// a qué recurrir. Un error de WebGPU en `run` es frecuente en GPUs con límites bajos (p. ej.
/// "Too many storage buffers in shader" en algunas iGPU Intel con BiRefNet).
fn should_fall_back_to_cpu(device: Device, backend: Backend, err: &HasamiError) -> bool {
    device == Device::Auto && backend == Backend::WebGpu && matches!(err, HasamiError::Runtime(_))
}

/// Sesión de recorte con degradación automática a CPU.
///
/// Envuelve una [`Session`] y, con `Device::Auto`, si WebGPU falla **durante la inferencia**
/// recrea la sesión en CPU y reintenta la misma imagen; las siguientes ya usan CPU.
pub struct CutSession {
    session: Session,
    backend: Backend,
    device: Device,
    model_path: PathBuf,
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
    /// Abre el modelo según el [`Device`] solicitado.
    pub fn open(model_path: &Path, device: Device) -> Result<Self> {
        let (session, backend) = create_session_with_backend(model_path, device)?;
        Ok(Self {
            session,
            backend,
            device,
            model_path: model_path.to_path_buf(),
        })
    }

    /// Backend activo en este momento (puede pasar de WebGPU a CPU tras un fallo).
    pub fn backend(&self) -> Backend {
        self.backend
    }

    /// Quita el fondo de `input`; ver [`cut_background`].
    pub fn cut(&mut self, input: &DynamicImage, opts: &CutOptions) -> Result<RgbaImage> {
        match cut_background(input, &mut self.session, opts) {
            Err(err) if should_fall_back_to_cpu(self.device, self.backend, &err) => {
                tracing::info!(error = %err, "WebGPU falló durante la inferencia; cambiando a CPU");
                let (session, backend) =
                    create_session_with_backend(&self.model_path, Device::Cpu)?;
                self.session = session;
                self.backend = backend;
                cut_background(input, &mut self.session, opts)
            }
            Err(HasamiError::Runtime(msg))
                if self.device == Device::Gpu && self.backend == Backend::WebGpu =>
            {
                Err(HasamiError::GpuUnavailable(format!(
                    "{msg}. Prueba con --device auto (cae a CPU si la GPU no puede) o --device cpu"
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
        // 20x20 transparente con un bloque opaco 3x2 en (5, 4).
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

    #[test]
    fn preprocess_normalizes_per_channel_in_nchw_order() {
        let img =
            DynamicImage::ImageRgb8(image::RgbImage::from_pixel(2, 2, image::Rgb([255, 0, 51])));
        let spec = PreprocessSpec {
            input_size: 4,
            mean: [0.5, 0.0, 0.2],
            std: [0.5, 1.0, 0.1],
        };
        let data = preprocess(&img, &spec);
        assert_eq!(data.len(), 3 * 16);
        // R = 1.0 -> (1 - 0.5) / 0.5 = 1; G = 0 -> 0; B = 0.2 -> (0.2 - 0.2) / 0.1 = 0
        assert!(data[..16].iter().all(|v| (v - 1.0).abs() < 1e-5));
        assert!(data[16..32].iter().all(|v| v.abs() < 1e-5));
        assert!(data[32..].iter().all(|v| v.abs() < 1e-4));
    }

    #[test]
    fn postprocess_auto_applies_sigmoid_only_to_logits() {
        let auto = PostprocessSpec::default();
        // Ya son probabilidades: sin cambios.
        assert_eq!(postprocess_mask(&[0.0, 0.25, 1.0], &auto), [0.0, 0.25, 1.0]);
        // Logits: sigmoide.
        let out = postprocess_mask(&[-10.0, 0.0, 10.0], &auto);
        assert!(out[0] < 0.001 && (out[1] - 0.5).abs() < 1e-6 && out[2] > 0.999);
    }

    #[test]
    fn postprocess_forced_modes_and_min_max() {
        let sigmoid = PostprocessSpec {
            activation: Activation::Sigmoid,
            min_max_normalize: false,
        };
        assert!((postprocess_mask(&[0.0], &sigmoid)[0] - 0.5).abs() < 1e-6);

        let minmax = PostprocessSpec {
            activation: Activation::None,
            min_max_normalize: true,
        };
        let out = postprocess_mask(&[0.2, 0.4, 0.6], &minmax);
        assert!(
            (out[0]).abs() < 1e-6 && (out[1] - 0.5).abs() < 1e-6 && (out[2] - 1.0).abs() < 1e-6
        );
        // Máscara constante: no divide por cero.
        assert_eq!(postprocess_mask(&[0.3, 0.3], &minmax), [0.3, 0.3]);
        // NaN -> 0.
        assert_eq!(
            postprocess_mask(
                &[f32::NAN],
                &PostprocessSpec {
                    activation: Activation::None,
                    min_max_normalize: false
                }
            ),
            [0.0]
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

    // --- Pipeline completo con un modelo ONNX sintético (sin descargas, solo CPU) --------

    /// Serializador mínimo de protobuf para construir un ONNX de juguete en memoria.
    mod onnx {
        fn varint(mut v: u64, out: &mut Vec<u8>) {
            loop {
                let byte = (v & 0x7f) as u8;
                v >>= 7;
                if v == 0 {
                    out.push(byte);
                    return;
                }
                out.push(byte | 0x80);
            }
        }
        fn int(field: u64, v: i64, out: &mut Vec<u8>) {
            varint(field << 3, out);
            varint(v as u64, out);
        }
        fn bytes(field: u64, b: &[u8], out: &mut Vec<u8>) {
            varint((field << 3) | 2, out);
            varint(b.len() as u64, out);
            out.extend_from_slice(b);
        }
        fn string(field: u64, s: &str, out: &mut Vec<u8>) {
            bytes(field, s.as_bytes(), out);
        }
        fn value_info(name: &str, elem_type: i64, dims: &[i64]) -> Vec<u8> {
            let mut shape = Vec::new();
            for d in dims {
                let mut dim = Vec::new();
                int(1, *d, &mut dim); // Dimension.dim_value
                bytes(1, &dim, &mut shape); // TensorShapeProto.dim
            }
            let mut tensor = Vec::new();
            int(1, elem_type, &mut tensor); // 1 = FLOAT, 10 = FLOAT16
            bytes(2, &shape, &mut tensor);
            let mut ty = Vec::new();
            bytes(1, &tensor, &mut ty); // TypeProto.tensor_type
            let mut vi = Vec::new();
            string(1, name, &mut vi);
            bytes(2, &ty, &mut vi);
            vi
        }

        /// Modelo `y = ReduceMean(x, axes=[1], keepdims=1)`: `[1,3,S,S] -> [1,1,S,S]`.
        /// Con `fp16_output`, añade un `Cast` a FLOAT16 (como el ONNX oficial de BEN2).
        pub fn mean_over_channels(size: i64, fp16_output: bool) -> Vec<u8> {
            let mut axes = Vec::new();
            string(1, "axes", &mut axes);
            int(20, 7, &mut axes); // type = INTS
            int(8, 1, &mut axes); // ints = [1]
            let mut keepdims = Vec::new();
            string(1, "keepdims", &mut keepdims);
            int(20, 2, &mut keepdims); // type = INT
            int(3, 1, &mut keepdims);

            let mut node = Vec::new();
            string(1, "x", &mut node);
            string(2, if fp16_output { "m" } else { "y" }, &mut node);
            string(3, "mean", &mut node);
            string(4, "ReduceMean", &mut node);
            bytes(5, &axes, &mut node);
            bytes(5, &keepdims, &mut node);

            let mut graph = Vec::new();
            bytes(1, &node, &mut graph);
            if fp16_output {
                let mut to = Vec::new();
                string(1, "to", &mut to);
                int(20, 2, &mut to); // type = INT
                int(3, 10, &mut to); // FLOAT16
                let mut cast = Vec::new();
                string(1, "m", &mut cast);
                string(2, "y", &mut cast);
                string(3, "cast", &mut cast);
                string(4, "Cast", &mut cast);
                bytes(5, &to, &mut cast);
                bytes(1, &cast, &mut graph);
            }
            string(2, "g", &mut graph);
            bytes(11, &value_info("x", 1, &[1, 3, size, size]), &mut graph);
            let out_type = if fp16_output { 10 } else { 1 };
            bytes(
                12,
                &value_info("y", out_type, &[1, 1, size, size]),
                &mut graph,
            );

            let mut opset = Vec::new();
            string(1, "", &mut opset);
            int(2, 13, &mut opset);

            let mut model = Vec::new();
            int(1, 7, &mut model); // ir_version
            string(2, "hasami-test", &mut model);
            bytes(7, &graph, &mut model);
            bytes(8, &opset, &mut model);
            model
        }
    }

    fn synthetic_session() -> (Session, CutOptions, tempfile::TempDir) {
        synthetic_session_with(false)
    }

    fn synthetic_session_with(fp16_output: bool) -> (Session, CutOptions, tempfile::TempDir) {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("mean.onnx");
        std::fs::write(&path, onnx::mean_over_channels(32, fp16_output)).unwrap();
        let session = create_session(&path, Device::Cpu).expect("el ONNX sintético debe cargar");
        let opts = CutOptions {
            preprocess: PreprocessSpec {
                input_size: 32,
                mean: [0.0; 3],
                std: [1.0; 3],
            },
            postprocess: PostprocessSpec {
                activation: Activation::None,
                min_max_normalize: false,
            },
            ..CutOptions::default()
        };
        (session, opts, dir)
    }

    /// 64x48 negro con un rectángulo blanco de 24x16 en (20, 10).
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
        let (mut session, opts, _dir) = synthetic_session();
        let input = white_rect_on_black();
        let out = cut_background(&input, &mut session, &opts).unwrap();

        // Misma resolución que la original, fondo transparente y sujeto opaco.
        assert_eq!(out.dimensions(), (64, 48));
        assert!(out.get_pixel(32, 18)[3] > 250, "centro del rectángulo");
        assert!(out.get_pixel(2, 2)[3] < 5, "esquina de fondo");
        // El RGB original se conserva.
        assert_eq!(out.get_pixel(32, 18).0[..3], [255, 255, 255]);
    }

    #[test]
    fn end_to_end_cut_with_fp16_output_model() {
        // Regresión: el ONNX oficial de BEN2 devuelve la máscara en FLOAT16.
        let (mut session, opts, _dir) = synthetic_session_with(true);
        let out = cut_background(&white_rect_on_black(), &mut session, &opts).unwrap();
        assert_eq!(out.dimensions(), (64, 48));
        assert!(out.get_pixel(32, 18)[3] > 250);
        assert!(out.get_pixel(2, 2)[3] < 5);
    }

    #[test]
    fn end_to_end_trim_and_solid_background() {
        let (mut session, mut opts, _dir) = synthetic_session();
        let input = white_rect_on_black();

        opts.trim = true;
        opts.trim_alpha_threshold = 128;
        opts.padding = 4;
        let trimmed = cut_background(&input, &mut session, &opts).unwrap();
        let (w, h) = trimmed.dimensions();
        // Rectángulo de 24x16 (+/- 2 px por el suavizado del resize) más 4 px de margen.
        assert!((w as i32 - (24 + 8)).abs() <= 4, "ancho {w}");
        assert!((h as i32 - (16 + 8)).abs() <= 4, "alto {h}");
        assert_eq!(trimmed.get_pixel(0, 0)[3], 0, "el margen es transparente");

        opts.background = Background::Solid([255, 0, 0]);
        let solid = cut_background(&input, &mut session, &opts).unwrap();
        assert!(solid.pixels().all(|p| p[3] == 255), "fondo opaco");
        assert_eq!(solid.get_pixel(0, 0).0, [255, 0, 0, 255], "margen rojo");
        let (w, h) = solid.dimensions();
        assert_eq!(solid.get_pixel(w / 2, h / 2).0, [255, 255, 255, 255]);
    }

    #[test]
    fn fallback_policy() {
        let rt = || HasamiError::Runtime("boom".into());
        // Solo `auto` + WebGPU + error de runtime.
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
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("mean.onnx");
        std::fs::write(&path, onnx::mean_over_channels(32, false)).unwrap();
        let mut session = CutSession::open(&path, Device::Cpu).unwrap();
        assert_eq!(session.backend(), Backend::Cpu);
        let opts = CutOptions {
            preprocess: PreprocessSpec {
                input_size: 32,
                mean: [0.0; 3],
                std: [1.0; 3],
            },
            postprocess: PostprocessSpec {
                activation: Activation::None,
                min_max_normalize: false,
            },
            ..CutOptions::default()
        };
        let out = session.cut(&white_rect_on_black(), &opts).unwrap();
        assert!(out.get_pixel(32, 18)[3] > 250);
        assert_eq!(session.backend(), Backend::Cpu);
    }

    #[test]
    fn wrong_input_size_is_a_runtime_error() {
        let (mut session, mut opts, _dir) = synthetic_session();
        // Un tamaño de entrada distinto al del modelo hace fallar la inferencia con error claro.
        opts.preprocess.input_size = 16;
        let err = cut_background(&white_rect_on_black(), &mut session, &opts).unwrap_err();
        assert!(matches!(err, HasamiError::Runtime(_)), "{err}");
    }
}
