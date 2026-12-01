//! Tests with the **real models**. They are marked `#[ignore]`: they do not run with
//! `cargo test --workspace` (CI) because they download ~200 MiB and are slow. They are run by hand with
//!
//! ```text
//! cargo test -p hasami-core --release --test real_model -- --ignored --nocapture
//! ```
//!
//! - If the model is not in Hasami's cache it is downloaded (and its SHA-256 verified).
//! - `HASAMI_HOME=/path` changes the cache; `HASAMI_TEST_IMAGE=/path/photo.jpg` replaces the
//!   synthetic image with a real photo (no image is versioned in the repository).
//!
//! What they check: that the real model loads and meets the `models.json` contract (I/O types and
//! shape), and that the mask is **soft**: there are intermediate alpha values, not only 0/255.

use hasami_core::{
    Config, Device, FsModelManager, ModelManager,
    imageio::load_image,
    pipeline::cut::{CutOptions, CutSession},
};
use image::{DynamicImage, Rgb, RgbImage};

/// Side of the model input: with an image of this size the mask is not rescaled,
/// so any intermediate alpha is produced by the model itself, not by interpolation.
const MODEL_SIDE: u32 = 1024;

/// Synthetic scene: gradient-and-noise background, and a rounded shaded subject.
fn synthetic_scene() -> DynamicImage {
    let c = f32::from(u16::try_from(MODEL_SIDE).unwrap()) / 2.0;
    DynamicImage::ImageRgb8(RgbImage::from_fn(MODEL_SIDE, MODEL_SIDE, |x, y| {
        let noise = ((x.wrapping_mul(73) ^ y.wrapping_mul(151)) % 24) as f32;
        let (dx, dy) = (x as f32 - c, y as f32 - c * 1.1);
        let r = (dx * dx + dy * dy).sqrt();
        if r < 300.0 {
            // Shaded sphere with a bit of texture.
            let shade = 1.0 - r / 420.0;
            Rgb([
                (230.0 * shade + noise) as u8,
                (140.0 * shade + noise) as u8,
                (60.0 * shade) as u8,
            ])
        } else {
            Rgb([
                (40.0 + x as f32 * 0.08 + noise) as u8,
                (90.0 + y as f32 * 0.06 + noise) as u8,
                (150.0 + noise) as u8,
            ])
        }
    }))
}

fn test_image() -> DynamicImage {
    match std::env::var_os("HASAMI_TEST_IMAGE") {
        Some(path) => load_image(path.as_ref()).expect("no se pudo abrir HASAMI_TEST_IMAGE"),
        None => synthetic_scene(),
    }
}

/// Cuts out with model `id` on the CPU and checks that the alpha is soft.
fn assert_soft_alpha(id: &str) {
    let config = Config::discover().expect("directorios de usuario");
    let manager = FsModelManager::from_config(config).expect("catálogo");
    let entry = manager.catalog().get(id).expect("modelo en el catálogo");
    let spec = entry.segmentation_spec().expect("contrato de E/S");

    // Downloads (with SHA-256 verification) if it is not in the cache.
    let model_path = tokio::runtime::Runtime::new()
        .unwrap()
        .block_on(manager.ensure_model(id))
        .expect("no se pudo obtener el modelo");

    // `open` compares the real ONNX types and shape with models.json.
    let mut session = CutSession::open(&model_path, Device::Cpu, &spec)
        .unwrap_or_else(|e| panic!("{id}: el ONNX real no cumple models.json: {e}"));

    let input = test_image();
    let out = session
        .cut(&input, &CutOptions::default())
        .unwrap_or_else(|e| panic!("{id}: fallo al recortar: {e}"));
    assert_eq!((out.width(), out.height()), (input.width(), input.height()));

    let total = out.pixels().len();
    let count = |keep: fn(u8) -> bool| out.pixels().filter(|p| keep(p[3])).count();
    let transparent = count(|a| a == 0);
    let opaque = count(|a| a == 255);
    let intermediate = total - transparent - opaque;
    println!(
        "{id}: {total} px | transparentes {transparent} | opacos {opaque} | intermedios {intermediate} ({:.3}%)",
        100.0 * intermediate as f64 / total as f64
    );

    // The mask really separates background and subject...
    assert!(
        count(|a| a < 16) > total / 100,
        "{id}: casi nada de fondo transparente"
    );
    assert!(
        count(|a| a > 239) > total / 100,
        "{id}: casi nada de sujeto opaco"
    );
    // ...and it is not a binary mask: there is intermediate alpha (soft edges).
    assert!(
        intermediate > 0,
        "{id}: el alfa solo contiene 0 y 255 (máscara binaria)"
    );
}

#[test]
#[ignore = "usa el modelo real (~200 MiB, lento); ejecutar con `cargo test -- --ignored`"]
fn ben2_base_produces_a_soft_alpha_mask() {
    assert_soft_alpha("ben2-base");
}

#[test]
#[ignore = "usa el modelo real (~200 MiB, lento); ejecutar con `cargo test -- --ignored`"]
fn birefnet_lite_produces_a_soft_alpha_mask() {
    assert_soft_alpha("birefnet-lite");
}
