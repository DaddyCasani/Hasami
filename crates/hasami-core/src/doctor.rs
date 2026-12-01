//! Backend diagnostics (`hasami doctor`): how long each one really takes.
//!
//! The **first run** (on WebGPU it includes shader compilation and weight upload) is kept
//! apart from the **steady time** (mean of the following runs).

use std::{path::Path, time::Duration, time::Instant};

use image::{DynamicImage, Rgb, RgbImage};

use crate::{
    config::Device,
    error::{HasamiError, Result},
    models::{SegmentationSpec, UpscaleSpec},
    pipeline::{
        cut::{CutOptions, CutSession},
        upscale::{UpscaleOptions, UpscaleSession},
    },
    runtime::Backend,
};

/// Runs measured after the warm-up one.
pub const STEADY_RUNS: usize = 3;

/// Timings of a backend with a specific model.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BackendTiming {
    pub backend: Backend,
    /// ONNX load and execution provider registration.
    pub session_create: Duration,
    /// First inference (on GPU, includes shader compilation).
    pub first_run: Duration,
    /// The next [`STEADY_RUNS`].
    pub steady: Vec<Duration>,
}

impl BackendTiming {
    /// Mean of the steady runs.
    pub fn steady_mean(&self) -> Duration {
        if self.steady.is_empty() {
            return Duration::ZERO;
        }
        self.steady.iter().sum::<Duration>() / self.steady.len() as u32
    }
}

/// How much faster (as a fraction of the CPU time) the GPU must be to be recommended: below
/// this a tie goes to the CPU, which has no warm-up, no driver dependency and no buffer limits.
pub const GPU_MARGIN: f64 = 0.10;

/// The device to save for a task, from the timings measured for it.
///
/// Uses the **steady** mean (the first run includes one-off shader compilation). `None` if no
/// backend produced a timing.
pub fn recommend(timings: &[BackendTiming]) -> Option<Device> {
    let steady = |backend: Backend| {
        timings
            .iter()
            .find(|t| t.backend == backend)
            .map(|t| t.steady_mean().as_secs_f64())
    };
    match (steady(Backend::WebGpu), steady(Backend::Cpu)) {
        (Some(gpu), Some(cpu)) if gpu < cpu * (1.0 - GPU_MARGIN) => Some(Device::Gpu),
        (Some(_), Some(_)) | (None, Some(_)) => Some(Device::Cpu),
        (Some(_), None) => Some(Device::Gpu),
        (None, None) => None,
    }
}

/// Deterministic synthetic image (gradient with a circle and some texture).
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

/// Measures a specific backend (`Device::Gpu` or `Device::Cpu`; never `Auto`, which would hide the
/// fallback). Each run is the full cut: preprocessing + inference + postprocessing.
pub fn benchmark(
    model_path: &Path,
    spec: &SegmentationSpec,
    opts: &CutOptions,
    device: Device,
    image: &DynamicImage,
) -> Result<BackendTiming> {
    if device == Device::Auto {
        return Err(HasamiError::InvalidOptions(
            "benchmark needs an explicit backend (gpu or cpu)".into(),
        ));
    }

    let started = Instant::now();
    // `CutSession` with Gpu/Cpu does not fall back: the WebGPU error is propagated as is.
    let mut session = CutSession::open(model_path, device, spec)?;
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

/// Like [`benchmark`], for an upscaling model: each run upscales `image` by the model's native
/// factor (a single tile if the image fits in one), with Lanczos alpha so only the network is
/// measured.
pub fn benchmark_upscale(
    model_path: &Path,
    spec: &UpscaleSpec,
    device: Device,
    image: &DynamicImage,
) -> Result<BackendTiming> {
    if device == Device::Auto {
        return Err(HasamiError::InvalidOptions(
            "benchmark needs an explicit backend (gpu or cpu)".into(),
        ));
    }
    let started = Instant::now();
    let mut session = UpscaleSession::open(model_path, device, spec)?;
    let session_create = started.elapsed();

    let input = image.to_rgba8();
    let opts = UpscaleOptions {
        scale: spec.scale,
        ..UpscaleOptions::default()
    };
    let mut run = || -> Result<Duration> {
        let started = Instant::now();
        session.upscale(&input, &opts, &mut |_| {})?;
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
    use crate::{
        models::{Dtype, ModelDtypes},
        probe::{UpsampleMode, testing, upsample},
    };

    fn timing(backend: Backend, steady_ms: u64) -> BackendTiming {
        BackendTiming {
            backend,
            session_create: Duration::ZERO,
            first_run: Duration::from_secs(5),
            steady: vec![Duration::from_millis(steady_ms); 3],
        }
    }

    #[test]
    fn the_recommendation_follows_the_steady_time_with_a_margin() {
        let rec = |gpu: Option<u64>, cpu: Option<u64>| {
            let mut t = Vec::new();
            t.extend(gpu.map(|ms| timing(Backend::WebGpu, ms)));
            t.extend(cpu.map(|ms| timing(Backend::Cpu, ms)));
            recommend(&t)
        };
        assert_eq!(
            rec(Some(500), Some(1000)),
            Some(Device::Gpu),
            "clearly faster"
        );
        assert_eq!(
            rec(Some(950), Some(1000)),
            Some(Device::Cpu),
            "within the margin"
        );
        assert_eq!(rec(Some(2000), Some(1000)), Some(Device::Cpu), "slower");
        assert_eq!(rec(None, Some(1000)), Some(Device::Cpu), "no WebGPU");
        assert_eq!(
            rec(Some(1000), None),
            Some(Device::Gpu),
            "only the GPU worked"
        );
        assert_eq!(rec(None, None), None);
        // The one-off first run is ignored: a slow first GPU run does not count against it.
        let mut gpu = timing(Backend::WebGpu, 100);
        gpu.first_run = Duration::from_secs(60);
        assert_eq!(
            recommend(&[gpu, timing(Backend::Cpu, 1000)]),
            Some(Device::Gpu)
        );
    }

    #[test]
    fn benchmark_upscale_measures_cpu_with_a_synthetic_model_and_rejects_auto() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("up.onnx");
        std::fs::write(
            &path,
            upsample(4, UpsampleMode::Nearest, Dtype::Fp32, Dtype::Fp32),
        )
        .unwrap();
        let spec = UpscaleSpec {
            scale: 4,
            dtype: ModelDtypes {
                input: Dtype::Fp32,
                output: Dtype::Fp32,
            },
        };
        let image = synthetic_image(48, 40);
        let t = benchmark_upscale(&path, &spec, Device::Cpu, &image).unwrap();
        assert_eq!(t.backend, Backend::Cpu);
        assert_eq!(t.steady.len(), STEADY_RUNS);
        assert!(benchmark_upscale(&path, &spec, Device::Auto, &image).is_err());
    }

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
        let spec = testing::spec(32, 32, Dtype::Fp32, Dtype::Fp32);
        let path = testing::write_model(dir.path(), &spec);
        // Measure the model only: edge postprocessing would add the same CPU cost to both devices.
        let opts = CutOptions {
            decontaminate: false,
            ..CutOptions::default()
        };
        let image = synthetic_image(64, 64);

        let t = benchmark(&path, &spec, &opts, Device::Cpu, &image).unwrap();
        assert_eq!(t.backend, Backend::Cpu);
        assert_eq!(t.steady.len(), STEADY_RUNS);
        assert!(t.first_run > Duration::ZERO);

        assert!(benchmark(&path, &spec, &opts, Device::Auto, &image).is_err());
    }
}
