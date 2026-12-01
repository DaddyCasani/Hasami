//! Diagnóstico de backends (`hasami doctor`): cuánto tarda de verdad cada uno.
//!
//! Se separa la **primera ejecución** (en WebGPU incluye la compilación de shaders y la subida
//! de pesos) del **tiempo estable** (media de las siguientes ejecuciones).

use std::{path::Path, time::Duration, time::Instant};

use image::{DynamicImage, Rgb, RgbImage};

use crate::{
    config::Device,
    error::{HasamiError, Result},
    pipeline::cut::{CutOptions, CutSession},
    runtime::Backend,
};

/// Ejecuciones medidas tras la de calentamiento.
pub const STEADY_RUNS: usize = 3;

/// Tiempos de un backend con un modelo concreto.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BackendTiming {
    pub backend: Backend,
    /// Carga del ONNX y registro del proveedor de ejecución.
    pub session_create: Duration,
    /// Primera inferencia (en GPU, incluye compilación de shaders).
    pub first_run: Duration,
    /// Las [`STEADY_RUNS`] siguientes.
    pub steady: Vec<Duration>,
}

impl BackendTiming {
    /// Media de las ejecuciones estables.
    pub fn steady_mean(&self) -> Duration {
        if self.steady.is_empty() {
            return Duration::ZERO;
        }
        self.steady.iter().sum::<Duration>() / self.steady.len() as u32
    }
}

/// Imagen sintética determinista (degradado con un círculo y algo de textura).
pub fn synthetic_image(width: u32, height: u32) -> DynamicImage {
    let (cx, cy) = (width as f32 / 2.0, height as f32 / 2.0);
    let radius = width.min(height) as f32 * 0.3;
    DynamicImage::ImageRgb8(RgbImage::from_fn(width, height, |x, y| {
        let (dx, dy) = (x as f32 - cx, y as f32 - cy);
        let noise = (x.wrapping_mul(73) ^ y.wrapping_mul(151)) as u8 / 16;
        if dx * dx + dy * dy < radius * radius {
            Rgb([220u8.saturating_sub(noise), 90 + noise, 60])
        } else {
            Rgb([
                (x * 255 / width.max(1)) as u8,
                (y * 255 / height.max(1)) as u8,
                140 + noise,
            ])
        }
    }))
}

/// Mide un backend concreto (`Device::Gpu` o `Device::Cpu`; nunca `Auto`, que ocultaría el
/// fallback). Cada ejecución es el recorte completo: preproceso + inferencia + postproceso.
pub fn benchmark(
    model_path: &Path,
    opts: &CutOptions,
    device: Device,
    image: &DynamicImage,
) -> Result<BackendTiming> {
    if device == Device::Auto {
        return Err(HasamiError::InvalidOptions(
            "benchmark necesita un backend explícito (gpu o cpu)".into(),
        ));
    }

    let started = Instant::now();
    // `CutSession` con Gpu/Cpu no hace fallback: el error de WebGPU se propaga tal cual.
    let mut session = CutSession::open(model_path, device)?;
    let session_create = started.elapsed();

    let mut run = || -> Result<Duration> {
        let started = Instant::now();
        session.cut(image, opts)?;
        Ok(started.elapsed())
    };
    let first_run = run()?;
    let steady = (0..STEADY_RUNS)
        .map(|_| run())
        .collect::<Result<Vec<_>>>()?;

    Ok(BackendTiming {
        backend: session.backend(),
        session_create,
        first_run,
        steady,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::{Activation, PostprocessSpec, PreprocessSpec};

    #[test]
    fn steady_mean_is_the_average() {
        let t = BackendTiming {
            backend: Backend::Cpu,
            session_create: Duration::ZERO,
            first_run: Duration::from_secs(9),
            steady: vec![
                Duration::from_millis(100),
                Duration::from_millis(200),
                Duration::from_millis(300),
            ],
        };
        assert_eq!(t.steady_mean(), Duration::from_millis(200));
        let empty = BackendTiming {
            steady: vec![],
            ..t
        };
        assert_eq!(empty.steady_mean(), Duration::ZERO);
    }

    #[test]
    fn synthetic_image_is_deterministic() {
        assert_eq!(
            synthetic_image(32, 24).to_rgb8(),
            synthetic_image(32, 24).to_rgb8()
        );
        assert_eq!(synthetic_image(32, 24).to_rgb8().dimensions(), (32, 24));
    }

    #[test]
    fn benchmark_measures_cpu_with_the_probe_model_and_rejects_auto() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("probe.onnx");
        std::fs::write(&path, crate::probe::mean_over_channels(32, false)).unwrap();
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
        let image = synthetic_image(64, 64);

        let t = benchmark(&path, &opts, Device::Cpu, &image).unwrap();
        assert_eq!(t.backend, Backend::Cpu);
        assert_eq!(t.steady.len(), STEADY_RUNS);
        assert!(t.first_run > Duration::ZERO);

        assert!(benchmark(&path, &opts, Device::Auto, &image).is_err());
    }
}
