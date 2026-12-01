//! Tests with the **real upscaling model**. They are `#[ignore]`d (CI does not have the model)
//! and run by hand:
//!
//! ```text
//! HASAMI_UPSCALE_MODEL=/path/4xNomosUni_span_multijpg.onnx \
//!   cargo test -p hasami-core --release --test real_upscale -- --ignored --nocapture
//! ```
//!
//! The ONNX file comes from `tools/convert_nomos_to_onnx.py` (see `docs/CONVERT_MODELS.md`).
//! No image is versioned: everything is generated here.
//!
//! - `tiled_output_matches_the_whole_image`: the default tiling is practically invisible.
//! - `alpha_modes_on_synthetic_mattes`: the comparison that decided the default `AlphaMode`.
//! - `gpu_vs_cpu_timing`: wall-clock of a 1000x1000 -> 4000x4000 upscale per backend.

use std::{path::PathBuf, time::Instant};

use hasami_core::{
    Backend, Device,
    models::{Dtype, ModelDtypes, UpscaleSpec},
    pipeline::upscale::{AlphaMode, UpscaleOptions, UpscaleSession},
};
use image::{GrayImage, Luma, Rgba, RgbaImage};

fn model_path() -> Option<PathBuf> {
    let path = std::env::var_os("HASAMI_UPSCALE_MODEL").map(PathBuf::from);
    if path.is_none() {
        eprintln!("HASAMI_UPSCALE_MODEL is not set: skipping");
    }
    path
}

fn spec() -> UpscaleSpec {
    UpscaleSpec {
        scale: 4,
        dtype: ModelDtypes {
            input: Dtype::Fp32,
            output: Dtype::Fp32,
        },
    }
}

fn open(path: &std::path::Path, device: Device) -> UpscaleSession {
    UpscaleSession::open(path, device, &spec()).expect("the ONNX does not meet the contract")
}

/// Smooth scene with texture, so tile borders would show if the blend were wrong.
fn scene(w: u32, h: u32) -> RgbaImage {
    RgbaImage::from_fn(w, h, |x, y| {
        let n = ((x.wrapping_mul(73) ^ y.wrapping_mul(151)) % 40) as f32;
        let (fx, fy) = (x as f32 / 23.0, y as f32 / 31.0);
        Rgba([
            (128.0 + 100.0 * fx.sin() + n) as u8,
            (128.0 + 100.0 * fy.cos() + n) as u8,
            (((x + y) * 255) / (w + h)) as u8,
            255,
        ])
    })
}

fn run(session: &mut UpscaleSession, img: &RgbaImage, opts: &UpscaleOptions) -> RgbaImage {
    session.upscale(img, opts, &mut |_| {}).expect("upscale")
}

#[test]
#[ignore = "needs HASAMI_UPSCALE_MODEL"]
fn tiled_output_matches_the_whole_image() {
    let Some(path) = model_path() else { return };
    let mut session = open(&path, Device::Cpu);
    let img = scene(200, 170);
    let opts = |tile, overlap| UpscaleOptions {
        tile_size: tile,
        tile_overlap: overlap,
        ..UpscaleOptions::default()
    };
    let whole = run(&mut session, &img, &opts(2048, 16));
    let diff = |a: &RgbaImage, b: &RgbaImage| {
        a.as_raw()
            .iter()
            .zip(b.as_raw())
            .map(|(x, y)| x.abs_diff(*y))
            .max()
            .unwrap()
    };
    for (tile, overlap, allowed) in [(256, 16, 4), (64, 16, 10)] {
        let tiled = run(&mut session, &img, &opts(tile, overlap));
        let d = diff(&whole, &tiled);
        println!("tile {tile} overlap {overlap}: max difference {d} levels");
        assert!(d <= allowed, "tile {tile}: {d}");
    }
    // Without any overlap the borders are visibly different (the control of this test).
    let hard = diff(&whole, &run(&mut session, &img, &opts(64, 0)));
    println!("tile 64 overlap 0: max difference {hard} levels");
    assert!(hard > 10);
}

/// Antialiased coverage of `inside` at `(x, y)` by 4x4 supersampling.
fn coverage(x: u32, y: u32, inside: &dyn Fn(f32, f32) -> bool) -> u8 {
    let mut hits = 0;
    for sy in 0..4 {
        for sx in 0..4 {
            let (px, py) = (
                x as f32 + (sx as f32 + 0.5) / 4.0,
                y as f32 + (sy as f32 + 0.5) / 4.0,
            );
            hits += u32::from(inside(px, py));
        }
    }
    (hits * 255 / 16) as u8
}

/// Ground-truth mattes at 1024x1024: hard-edged shapes and a blurred (soft) one.
fn mattes() -> Vec<(&'static str, GrayImage)> {
    let hard = GrayImage::from_fn(1024, 1024, |x, y| {
        let inside = |px: f32, py: f32| {
            let d = ((px - 410.0).powi(2) + (py - 370.0).powi(2)).sqrt();
            let disc = d < 210.0 && d > 80.0;
            let bar = (600.0..940.0).contains(&px) && (620.0..660.0).contains(&py);
            let slant = (0..8).any(|i| {
                let x0 = 80.0 + i as f32 * 110.0 + (py - 700.0) * 50.0 / 280.0;
                (700.0..980.0).contains(&py) && (px - x0).abs() < (1.0 + i as f32) / 1.0
            });
            disc || bar || slant
        };
        Luma([coverage(x, y, &inside)])
    });
    // A disc with a smooth falloff, like the soft transitions of a matting model.
    let soft = GrayImage::from_fn(1024, 1024, |x, y| {
        let d = ((x as f32 - 512.0).powi(2) + (y as f32 - 512.0).powi(2)).sqrt();
        Luma([(255.0 * (0.5 - (d - 300.0) / 40.0).clamp(0.0, 1.0)) as u8])
    });
    vec![("hard shapes", hard), ("soft disc", soft)]
}

/// Box-downsamples a matte by 4 and gives it a constant color: the low-resolution input.
fn low_resolution(matte: &GrayImage) -> RgbaImage {
    RgbaImage::from_fn(256, 256, |x, y| {
        let mut sum = 0u32;
        for dy in 0..4 {
            for dx in 0..4 {
                sum += u32::from(matte.get_pixel(x * 4 + dx, y * 4 + dy)[0]);
            }
        }
        Rgba([200, 90, 40, (sum / 16) as u8])
    })
}

#[test]
#[ignore = "needs HASAMI_UPSCALE_MODEL"]
fn alpha_modes_on_synthetic_mattes() {
    let Some(path) = model_path() else { return };
    let mut session = open(&path, Device::Cpu);
    println!(
        "{:12} {:8} {:>7} {:>22} {:>16}",
        "matte", "mode", "PSNR", "opaque kept at 255", "background leak"
    );
    let mut results = Vec::new();
    for (name, truth) in mattes() {
        let lr = low_resolution(&truth);
        for mode in [AlphaMode::Model, AlphaMode::Lanczos] {
            let opts = UpscaleOptions {
                alpha_mode: mode,
                ..UpscaleOptions::default()
            };
            let up = run(&mut session, &lr, &opts);
            let (mut se, mut opaque, mut kept, mut empty, mut leaked) =
                (0.0f64, 0u32, 0u32, 0u32, 0u32);
            for (x, y, p) in up.enumerate_pixels() {
                let t = truth.get_pixel(x, y)[0];
                se += (f64::from(p[3]) - f64::from(t)).powi(2);
                if t == 255 {
                    opaque += 1;
                    kept += u32::from(p[3] == 255);
                }
                if t == 0 {
                    empty += 1;
                    leaked += u32::from(p[3] > 0);
                }
            }
            let rmse = (se / f64::from(up.width() * up.height())).sqrt() / 255.0;
            let psnr = 20.0 * (1.0 / rmse).log10();
            let kept_pct = 100.0 * f64::from(kept) / f64::from(opaque.max(1));
            let leak_pct = 100.0 * f64::from(leaked) / f64::from(empty.max(1));
            println!("{name:12} {mode:?}  {psnr:>7.2} {kept_pct:>21.1}% {leak_pct:>15.2}%");
            results.push((name, mode, psnr, kept_pct));
        }
    }
    // The reason for the default: Lanczos keeps opaque areas opaque, the model does not.
    for (name, _) in mattes() {
        let kept = |mode| {
            results
                .iter()
                .find(|(n, m, ..)| *n == name && *m == mode)
                .unwrap()
                .3
        };
        assert!(kept(AlphaMode::Lanczos) > kept(AlphaMode::Model), "{name}");
    }
    assert_eq!(UpscaleOptions::default().alpha_mode, AlphaMode::Lanczos);
}

#[test]
#[ignore = "needs HASAMI_UPSCALE_MODEL"]
fn gpu_vs_cpu_timing() {
    let Some(path) = model_path() else { return };
    let img = scene(1000, 1000);
    let opts = UpscaleOptions::default();
    let mut outputs = Vec::new();
    for device in [Device::Gpu, Device::Cpu] {
        let Ok(mut session) = UpscaleSession::open(&path, device, &spec()) else {
            println!("{device}: not available");
            continue;
        };
        assert_eq!(
            session.backend(),
            if device == Device::Gpu {
                Backend::WebGpu
            } else {
                Backend::Cpu
            }
        );
        // First run includes shader compilation on the GPU; the second is the steady state.
        for attempt in ["first run", "second run"] {
            let started = Instant::now();
            let out = run(&mut session, &img, &opts);
            println!(
                "{device} {attempt}: {:.2} s (1000x1000 -> {}x{})",
                started.elapsed().as_secs_f64(),
                out.width(),
                out.height()
            );
            if attempt == "second run" {
                outputs.push(out);
            }
        }
    }
    if let [gpu, cpu] = &outputs[..] {
        let max = gpu
            .as_raw()
            .iter()
            .zip(cpu.as_raw())
            .map(|(a, b)| a.abs_diff(*b))
            .max()
            .unwrap();
        println!("max difference GPU vs CPU: {max} levels");
        assert!(max <= 2);
    }
}
