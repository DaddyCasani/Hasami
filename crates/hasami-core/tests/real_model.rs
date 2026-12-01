//! Pruebas con los **modelos reales**. Están marcadas `#[ignore]`: no corren con
//! `cargo test --workspace` (CI) porque descargan ~200 MiB y son lentas. Se ejecutan a mano con
//!
//! ```text
//! cargo test -p hasami-core --release --test real_model -- --ignored --nocapture
//! ```
//!
//! - Si el modelo no está en la caché de Hasami se descarga (y se verifica su SHA-256).
//! - `HASAMI_HOME=/ruta` cambia la caché; `HASAMI_TEST_IMAGE=/ruta/foto.jpg` sustituye la
//!   imagen sintética por una foto real (no se versiona ninguna imagen en el repositorio).
//!
//! Qué comprueban: que el modelo real carga y cumple el contrato de `models.json` (tipos y forma
//! de E/S), y que la máscara es **suave**: hay valores de alfa intermedios, no solo 0/255.

use hasami_core::{
    Config, Device, FsModelManager, ModelManager,
    imageio::load_image,
    pipeline::cut::{CutOptions, CutSession},
};
use image::{DynamicImage, Rgb, RgbImage};

/// Lado de la entrada de los modelos: con una imagen de este tamaño la máscara no se reescala,
/// así que cualquier alfa intermedio lo produce el propio modelo, no la interpolación.
const MODEL_SIDE: u32 = 1024;

/// Escena sintética: fondo con degradado y ruido, y un sujeto redondeado con sombreado.
fn synthetic_scene() -> DynamicImage {
    let c = f32::from(u16::try_from(MODEL_SIDE).unwrap()) / 2.0;
    DynamicImage::ImageRgb8(RgbImage::from_fn(MODEL_SIDE, MODEL_SIDE, |x, y| {
        let noise = ((x.wrapping_mul(73) ^ y.wrapping_mul(151)) % 24) as f32;
        let (dx, dy) = (x as f32 - c, y as f32 - c * 1.1);
        let r = (dx * dx + dy * dy).sqrt();
        if r < 300.0 {
            // Esfera con sombreado y un poco de textura.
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

/// Recorta con el modelo `id` en CPU y comprueba que el alfa es suave.
fn assert_soft_alpha(id: &str) {
    let config = Config::discover().expect("directorios de usuario");
    let manager = FsModelManager::from_config(config).expect("catálogo");
    let entry = manager.catalog().get(id).expect("modelo en el catálogo");
    let spec = entry.segmentation_spec().expect("contrato de E/S");

    // Descarga (con verificación SHA-256) si no está en la caché.
    let model_path = tokio::runtime::Runtime::new()
        .unwrap()
        .block_on(manager.ensure_model(id))
        .expect("no se pudo obtener el modelo");

    // `open` compara los tipos y la forma reales del ONNX con models.json.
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

    // La máscara separa de verdad fondo y sujeto...
    assert!(
        count(|a| a < 16) > total / 100,
        "{id}: casi nada de fondo transparente"
    );
    assert!(
        count(|a| a > 239) > total / 100,
        "{id}: casi nada de sujeto opaco"
    );
    // ...y no es una máscara binaria: hay alfa intermedio (bordes suaves).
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
