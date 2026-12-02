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
        Some(path) => load_image(path.as_ref()).expect("could not open HASAMI_TEST_IMAGE"),
        None => synthetic_scene(),
    }
}

/// Cuts out `input` with model `id` on `device` and checks that the alpha is soft.
fn assert_soft_alpha_on(id: &str, device: Device, input: &DynamicImage) -> image::RgbaImage {
    let config = Config::discover().expect("user directories");
    let manager = FsModelManager::from_config(config).expect("catalog");
    let entry = manager.catalog().get(id).expect("model in the catalog");
    let spec = entry.segmentation_spec().expect("I/O contract");

    // Downloads (with SHA-256 verification) if it is not in the cache.
    let model_path = tokio::runtime::Runtime::new()
        .unwrap()
        .block_on(manager.ensure_model(id))
        .expect("could not get the model");

    // `open` compares the real ONNX types and shape with models.json.
    let mut session = CutSession::open(&model_path, device, &spec)
        .unwrap_or_else(|e| panic!("{id}: the real ONNX does not match models.json: {e}"));

    let out = session
        .cut(input, &CutOptions::default())
        .unwrap_or_else(|e| panic!("{id}: cutting failed: {e}"));
    assert_eq!((out.width(), out.height()), (input.width(), input.height()));

    let total = out.pixels().len();
    let count = |keep: fn(u8) -> bool| out.pixels().filter(|p| keep(p[3])).count();
    let transparent = count(|a| a == 0);
    let opaque = count(|a| a == 255);
    let intermediate = total - transparent - opaque;
    println!(
        "{id} ({}): {total} px | transparent {transparent} | opaque {opaque} | intermediate {intermediate} ({:.3}%)",
        session.backend(),
        100.0 * intermediate as f64 / total as f64
    );

    // The mask really separates background and subject...
    assert!(
        count(|a| a < 16) > total / 100,
        "{id}: almost no transparent background"
    );
    assert!(
        count(|a| a > 239) > total / 100,
        "{id}: almost no opaque subject"
    );
    // ...and it is not a binary mask: there is intermediate alpha (soft edges).
    assert!(
        intermediate > 0,
        "{id}: alpha only contains 0 and 255 (binary mask)"
    );
    out
}

fn assert_soft_alpha(id: &str) {
    assert_soft_alpha_on(id, Device::Cpu, &test_image());
}

#[test]
#[ignore = "uses the real model (~200 MiB, slow); run with `cargo test -- --ignored`"]
fn ben2_base_produces_a_soft_alpha_mask() {
    assert_soft_alpha("ben2-base");
}

#[test]
#[ignore = "uses the real model (~200 MiB, slow); run with `cargo test -- --ignored`"]
fn birefnet_lite_produces_a_soft_alpha_mask() {
    assert_soft_alpha("birefnet-lite");
}

/// Synthetic cel-shaded character with dark ink outlines, eyes, bangs and collar on a scenic
/// gradient background, to verify `isnet-anime` I/O range, tensor shapes and sanity.
fn synthetic_character_scene() -> DynamicImage {
    let mut img = RgbImage::from_fn(MODEL_SIDE, MODEL_SIDE, |_x, y| {
        let t = y as f32 / MODEL_SIDE as f32;
        Rgb([
            (70.0 + 40.0 * t) as u8,
            (130.0 + 50.0 * t) as u8,
            (190.0 + 40.0 * t) as u8,
        ])
    });
    let cx = 512.0f32;
    let cy = 370.0f32;
    let ink = Rgb([22, 16, 20]);
    for y in 0..MODEL_SIDE {
        for x in 0..MODEL_SIDE {
            let (fx, fy) = (x as f32, y as f32);

            // Outer back-hair silhouette
            let hair_back = ((fx - cx) / 185.0).powi(2) + ((fy - (cy - 10.0)) / 225.0).powi(2);
            // Torso jacket + collar
            let torso_half_w = 140.0 + (fy - 590.0).max(0.0) * 0.25;
            let in_torso = (590.0..=1020.0).contains(&fy) && (fx - cx).abs() <= torso_half_w;
            let torso_edge = (590.0..=1020.0).contains(&fy)
                && ((fx - cx).abs() >= torso_half_w - 5.0 || fy <= 595.0);
            // Neck
            let in_neck = (500.0..=610.0).contains(&fy) && (fx - cx).abs() <= 46.0;
            let neck_edge = in_neck && (fx - cx).abs() >= 41.0;
            // Face ellipse
            let face_r = ((fx - cx) / 138.0).powi(2) + ((fy - cy) / 162.0).powi(2);
            // Bangs zig-zag across forehead
            let zigzag = 275.0 + 55.0 * (((fx - cx) / 36.0).cos().abs());
            let in_bangs = face_r <= 1.04 && fy <= zigzag;
            let bangs_edge = face_r <= 1.04 && (fy - zigzag).abs() <= 4.0;

            if in_bangs {
                img.put_pixel(x, y, if bangs_edge { ink } else { Rgb([55, 24, 34]) });
            } else if face_r <= 1.0 {
                if face_r >= 0.93 {
                    img.put_pixel(x, y, ink);
                    continue;
                }
                let eye_l =
                    ((fx - (cx - 56.0)) / 28.0).powi(2) + ((fy - (cy + 12.0)) / 22.0).powi(2);
                let eye_r =
                    ((fx - (cx + 56.0)) / 28.0).powi(2) + ((fy - (cy + 12.0)) / 22.0).powi(2);
                let iris_l =
                    ((fx - (cx - 56.0)) / 15.0).powi(2) + ((fy - (cy + 14.0)) / 17.0).powi(2);
                let iris_r =
                    ((fx - (cx + 56.0)) / 15.0).powi(2) + ((fy - (cy + 14.0)) / 17.0).powi(2);
                let mouth = ((fx - cx) / 24.0).powi(2) + ((fy - (cy + 95.0)) / 9.0).powi(2);
                let color = if (0.76..=1.0).contains(&eye_l) || (0.76..=1.0).contains(&eye_r) {
                    ink
                } else if iris_l <= 0.35 || iris_r <= 0.35 {
                    Rgb([25, 16, 40])
                } else if iris_l <= 1.0 || iris_r <= 1.0 {
                    Rgb([92, 55, 145])
                } else if eye_l < 0.76 || eye_r < 0.76 {
                    Rgb([252, 252, 255])
                } else if (0.55..=1.0).contains(&mouth) && fy > cy + 94.0 {
                    Rgb([125, 55, 55])
                } else {
                    Rgb([248, 222, 206])
                };
                img.put_pixel(x, y, color);
            } else if in_neck {
                img.put_pixel(x, y, if neck_edge { ink } else { Rgb([238, 208, 190]) });
            } else if in_torso {
                let in_tie =
                    (595.0..=740.0).contains(&fy) && (fx - cx).abs() <= (740.0 - fy) * 0.45;
                let color = if torso_edge {
                    ink
                } else if in_tie {
                    Rgb([168, 36, 54])
                } else {
                    Rgb([48, 56, 84])
                };
                img.put_pixel(x, y, color);
            } else if hair_back <= 1.0 {
                img.put_pixel(
                    x,
                    y,
                    if hair_back >= 0.94 {
                        ink
                    } else {
                        Rgb([45, 20, 28])
                    },
                );
            }
        }
    }
    DynamicImage::ImageRgb8(img)
}

#[test]
#[ignore = "uses the real model (~176 MB, slow); run with `cargo test -- --ignored`"]
fn isnet_anime_produces_a_soft_alpha_mask_and_separates_character() {
    let character = match std::env::var_os("HASAMI_TEST_IMAGE") {
        Some(path) => load_image(path.as_ref()).expect("could not open HASAMI_TEST_IMAGE"),
        None => synthetic_character_scene(),
    };
    let out_cpu = assert_soft_alpha_on("isnet-anime", Device::Cpu, &character);
    let out_auto = assert_soft_alpha_on("isnet-anime", Device::Auto, &character);
    if std::env::var_os("HASAMI_TEST_IMAGE").is_none() {
        for out in [&out_cpu, &out_auto] {
            // Background corner should be transparent, character head/torso opaque.
            assert!(
                out.get_pixel(24, 24)[3] < 32,
                "corner alpha={}",
                out.get_pixel(24, 24)[3]
            );
            assert!(
                out.get_pixel(512, 360)[3] > 200,
                "face center alpha={}",
                out.get_pixel(512, 360)[3]
            );
            assert!(
                out.get_pixel(512, 700)[3] > 200,
                "torso center alpha={}",
                out.get_pixel(512, 700)[3]
            );
        }
    }
}
