//! Exportación optimizada. Fase 1: PNG y WebP (con calidad). AVIF y SVG llegan en la Fase 3.

use std::path::{Path, PathBuf};

use image::{
    ExtendedColorType, ImageEncoder, RgbaImage,
    codecs::png::{CompressionType, FilterType as PngFilter, PngEncoder},
};
use serde::{Deserialize, Serialize};

use crate::error::{HasamiError, Result};

/// Máximo de píxeles por lado que admite el formato WebP.
const WEBP_MAX_SIDE: u32 = 16_383;

/// Formato de salida.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ExportFormat {
    Png,
    Webp,
    Avif,
    Svg,
}

impl ExportFormat {
    pub const fn extension(self) -> &'static str {
        match self {
            Self::Png => "png",
            Self::Webp => "webp",
            Self::Avif => "avif",
            Self::Svg => "svg",
        }
    }

    pub const fn mime(self) -> &'static str {
        match self {
            Self::Png => "image/png",
            Self::Webp => "image/webp",
            Self::Avif => "image/avif",
            Self::Svg => "image/svg+xml",
        }
    }

    /// Deduce el formato por extensión de archivo.
    pub fn from_extension(ext: &str) -> Option<Self> {
        match ext.to_ascii_lowercase().as_str() {
            "png" => Some(Self::Png),
            "webp" => Some(Self::Webp),
            "avif" => Some(Self::Avif),
            "svg" => Some(Self::Svg),
            _ => None,
        }
    }

    pub const fn is_raster(self) -> bool {
        !matches!(self, Self::Svg)
    }
}

/// Opciones de exportación.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct ExportOptions {
    pub format: ExportFormat,
    /// Calidad 1-100 (por defecto 90). Solo afecta a WebP: con 100 se codifica **sin pérdida**.
    /// PNG siempre es sin pérdida y la ignora.
    pub quality: u8,
}

impl Default for ExportOptions {
    fn default() -> Self {
        Self {
            format: ExportFormat::Png,
            quality: 90,
        }
    }
}

impl ExportOptions {
    pub fn validate(&self) -> Result<()> {
        if !(1..=100).contains(&self.quality) {
            return Err(HasamiError::InvalidOptions(format!(
                "quality must be between 1 and 100 (got {})",
                self.quality
            )));
        }
        Ok(())
    }
}

/// Informe de un archivo exportado.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExportReport {
    pub path: PathBuf,
    pub format: ExportFormat,
    pub bytes: u64,
}

/// Codifica una imagen RGBA a bytes en el formato indicado.
///
/// La salida se genera siempre desde el búfer de píxeles: no se copian metadatos de la imagen
/// original (EXIF, GPS, XMP, perfil ICC...). Los colores se escriben tal cual, sin perfil.
pub fn encode_image(img: &RgbaImage, opts: &ExportOptions) -> Result<Vec<u8>> {
    opts.validate()?;
    match opts.format {
        ExportFormat::Png => {
            let mut buf = Vec::new();
            PngEncoder::new_with_quality(&mut buf, CompressionType::Best, PngFilter::Adaptive)
                .write_image(
                    img.as_raw(),
                    img.width(),
                    img.height(),
                    ExtendedColorType::Rgba8,
                )?;
            Ok(buf)
        }
        ExportFormat::Webp => {
            if img.width().max(img.height()) > WEBP_MAX_SIDE {
                return Err(HasamiError::InvalidOptions(format!(
                    "WebP supports at most {WEBP_MAX_SIDE}px per side ({}x{})",
                    img.width(),
                    img.height()
                )));
            }
            let encoder = webp::Encoder::from_rgba(img.as_raw(), img.width(), img.height());
            let mem = if opts.quality == 100 {
                encoder.encode_lossless()
            } else {
                encoder.encode(f32::from(opts.quality))
            };
            Ok(mem.to_vec())
        }
        ExportFormat::Avif => Err(HasamiError::not_implemented("export avif", "Phase 3")),
        ExportFormat::Svg => Err(HasamiError::not_implemented("export svg", "Phase 3")),
    }
}

/// Crea `path` solo si no existe (`create_new`, sin carreras) y escribe `bytes`.
///
/// Si la escritura falla a medias se borra el archivo parcial.
fn write_new(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    use std::io::Write;

    let mut file = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)?;
    if let Err(e) = file.write_all(bytes).and_then(|()| file.sync_all()) {
        drop(file);
        let _ = std::fs::remove_file(path);
        return Err(e);
    }
    Ok(())
}

fn ensure_parent_dir(out: &Path) -> Result<()> {
    if let Some(parent) = out.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent).map_err(|e| HasamiError::io(parent, e))?;
    }
    Ok(())
}

/// Codifica y escribe `img` en `out` (crea los directorios intermedios).
///
/// **No sobrescribe**: si `out` ya existe devuelve [`HasamiError::OutputExists`]. Para elegir un
/// nombre libre automáticamente usa [`export_image_unique`].
pub fn export_image(img: &RgbaImage, opts: &ExportOptions, out: &Path) -> Result<ExportReport> {
    let bytes = encode_image(img, opts)?;
    ensure_parent_dir(out)?;
    match write_new(out, &bytes) {
        Ok(()) => Ok(ExportReport {
            path: out.to_path_buf(),
            format: opts.format,
            bytes: bytes.len() as u64,
        }),
        Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
            Err(HasamiError::OutputExists(out.to_path_buf()))
        }
        Err(e) => Err(HasamiError::io(out, e)),
    }
}

/// Máximo de sufijos numéricos que se prueban en [`export_image_unique`].
const MAX_UNIQUE_SUFFIX: u32 = 9_999;

/// `foto_cut.png` + `n = 2` -> `foto_cut_2.png` (`n = 0` devuelve la ruta sin cambios).
pub fn numbered_path(path: &Path, n: u32) -> PathBuf {
    if n == 0 {
        return path.to_path_buf();
    }
    let stem = path.file_stem().unwrap_or_default().to_string_lossy();
    let name = match path.extension() {
        Some(ext) => format!("{stem}_{n}.{}", ext.to_string_lossy()),
        None => format!("{stem}_{n}"),
    };
    path.with_file_name(name)
}

/// Como [`export_image`], pero si `desired` existe prueba `_1`, `_2`... hasta hallar un nombre
/// libre. Nunca sobrescribe; la ruta realmente escrita va en [`ExportReport::path`].
pub fn export_image_unique(
    img: &RgbaImage,
    opts: &ExportOptions,
    desired: &Path,
) -> Result<ExportReport> {
    let bytes = encode_image(img, opts)?;
    ensure_parent_dir(desired)?;
    for n in 0..=MAX_UNIQUE_SUFFIX {
        let candidate = numbered_path(desired, n);
        match write_new(&candidate, &bytes) {
            Ok(()) => {
                return Ok(ExportReport {
                    path: candidate,
                    format: opts.format,
                    bytes: bytes.len() as u64,
                });
            }
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {}
            Err(e) => return Err(HasamiError::io(candidate, e)),
        }
    }
    Err(HasamiError::OutputExists(desired.to_path_buf()))
}

/// Resuelve la ruta de salida para `input` y garantiza que **nunca** sea el propio original.
///
/// - `out == None`: `<carpeta de input>/<nombre><suffix>.<ext>`.
/// - `out` es un directorio existente o termina en `/`: `<out>/<nombre><suffix>.<ext>`.
/// - En otro caso `out` es la ruta del archivo; si no tiene extensión se añade la del formato.
pub fn resolve_output_path(
    input: &Path,
    out: Option<&Path>,
    suffix: &str,
    format: ExportFormat,
) -> Result<PathBuf> {
    let stem = input
        .file_stem()
        .map_or_else(|| "output".into(), |s| s.to_string_lossy());
    let default_name = format!("{stem}{suffix}.{}", format.extension());

    let resolved = match out {
        None => input.with_file_name(&default_name),
        Some(out) => {
            let ends_with_sep = out
                .as_os_str()
                .to_string_lossy()
                .ends_with(std::path::is_separator);
            if out.is_dir() || ends_with_sep {
                out.join(&default_name)
            } else if out.extension().is_none() {
                out.with_extension(format.extension())
            } else {
                out.to_path_buf()
            }
        }
    };

    if same_file(input, &resolved) {
        return Err(HasamiError::OutputIsInput(resolved));
    }
    Ok(resolved)
}

/// `true` si ambas rutas apuntan al mismo archivo (resuelve enlaces simbólicos y `..`).
fn same_file(a: &Path, b: &Path) -> bool {
    let canon = |p: &Path| -> Option<PathBuf> {
        if let Ok(c) = p.canonicalize() {
            return Some(c);
        }
        // El destino puede no existir todavía: canonicaliza el directorio padre.
        let parent = p.parent().filter(|d| !d.as_os_str().is_empty());
        let parent = parent.map_or_else(|| PathBuf::from("."), Path::to_path_buf);
        Some(parent.canonicalize().ok()?.join(p.file_name()?))
    };
    match (canon(a), canon(b)) {
        (Some(a), Some(b)) => a == b,
        _ => a == b,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::Rgba;

    fn sample() -> RgbaImage {
        // Degradado con transparencia: 16x16.
        RgbaImage::from_fn(16, 16, |x, y| {
            Rgba([(x * 16) as u8, (y * 16) as u8, 128, (x * 16) as u8])
        })
    }

    #[test]
    fn format_extension_roundtrip() {
        for f in [
            ExportFormat::Png,
            ExportFormat::Webp,
            ExportFormat::Avif,
            ExportFormat::Svg,
        ] {
            assert_eq!(ExportFormat::from_extension(f.extension()), Some(f));
        }
        assert_eq!(ExportFormat::from_extension("PNG"), Some(ExportFormat::Png));
        assert_eq!(ExportFormat::from_extension("gif"), None);
    }

    #[test]
    fn rejects_invalid_quality() {
        for quality in [0, 101] {
            let o = ExportOptions {
                quality,
                ..Default::default()
            };
            assert!(o.validate().is_err());
        }
    }

    #[test]
    fn png_roundtrip_is_lossless_and_keeps_alpha() {
        let img = sample();
        let bytes = encode_image(&img, &ExportOptions::default()).unwrap();
        assert_eq!(&bytes[..8], b"\x89PNG\r\n\x1a\n");
        let decoded = image::load_from_memory_with_format(&bytes, image::ImageFormat::Png)
            .unwrap()
            .to_rgba8();
        assert_eq!(decoded, img);
    }

    #[test]
    fn webp_lossless_roundtrip_at_quality_100() {
        let img = sample();
        let opts = ExportOptions {
            format: ExportFormat::Webp,
            quality: 100,
        };
        let bytes = encode_image(&img, &opts).unwrap();
        assert_eq!(&bytes[..4], b"RIFF");
        assert_eq!(&bytes[8..12], b"WEBP");
        let decoded = image::load_from_memory_with_format(&bytes, image::ImageFormat::WebP)
            .unwrap()
            .to_rgba8();
        assert_eq!(decoded.dimensions(), (16, 16));
        // Sin pérdida: los píxeles visibles son idénticos (con alfa 0 el RGB puede perderse).
        for (a, b) in img.pixels().zip(decoded.pixels()) {
            if a[3] > 0 {
                assert_eq!(a, b);
            }
        }
    }

    /// 96x96 con ruido (para que la calidad se note en el tamaño) y un alfa con degradado:
    /// opaco a la izquierda, transparente a la derecha y valores intermedios en medio.
    fn noisy_with_alpha() -> RgbaImage {
        RgbaImage::from_fn(96, 96, |x, y| {
            let n = x
                .wrapping_mul(2_654_435_761)
                .wrapping_add(y.wrapping_mul(40_503))
                >> 7;
            let alpha = match x {
                0..32 => 255,
                32..64 => (255 - (x - 32) * 8) as u8, // 255 -> 7
                _ => 0,
            };
            Rgba([n as u8, (n >> 3) as u8, (n >> 5) as u8, alpha])
        })
    }

    fn webp_at(img: &RgbaImage, quality: u8) -> Vec<u8> {
        encode_image(
            img,
            &ExportOptions {
                format: ExportFormat::Webp,
                quality,
            },
        )
        .unwrap()
    }

    #[test]
    fn webp_quality_changes_the_file_size() {
        let img = noisy_with_alpha();
        let (q50, q95) = (webp_at(&img, 50), webp_at(&img, 95));
        assert!(
            q50.len() < q95.len(),
            "q50 {} !< q95 {}",
            q50.len(),
            q95.len()
        );
        // Y la calidad por defecto (90) queda entre ambas.
        let q90 = webp_at(&img, ExportOptions::default().quality);
        assert!(q50.len() < q90.len() && q90.len() < q95.len());
    }

    #[test]
    fn webp_default_quality_is_90() {
        assert_eq!(ExportOptions::default().quality, 90);
    }

    #[test]
    fn webp_keeps_alpha_at_any_quality_including_intermediate_values() {
        let img = noisy_with_alpha();
        for quality in [10, 50, 95] {
            let decoded = image::load_from_memory_with_format(
                &webp_at(&img, quality),
                image::ImageFormat::WebP,
            )
            .unwrap()
            .to_rgba8();
            assert_eq!(decoded.dimensions(), (96, 96));
            // libwebp comprime el alfa sin pérdida por defecto: coincide exactamente.
            for y in [0, 40, 95] {
                for x in 0..96 {
                    assert_eq!(
                        decoded.get_pixel(x, y)[3],
                        img.get_pixel(x, y)[3],
                        "calidad {quality}, píxel ({x}, {y})"
                    );
                }
            }
        }
    }

    #[test]
    fn webp_is_actually_lossy_below_100() {
        let img = noisy_with_alpha();
        let decoded =
            image::load_from_memory_with_format(&webp_at(&img, 50), image::ImageFormat::WebP)
                .unwrap()
                .to_rgba8();
        // Dentro de la zona opaca el color cambia (compresión con pérdida)...
        let differs =
            (0..32).any(|x| decoded.get_pixel(x, 20).0[..3] != img.get_pixel(x, 20).0[..3]);
        assert!(differs, "q50 debería alterar el RGB");
    }

    #[test]
    fn export_image_writes_file_and_creates_directories() {
        let tmp = tempfile::tempdir().unwrap();
        let out = tmp.path().join("a/b/out.png");
        let report = export_image(&sample(), &ExportOptions::default(), &out).unwrap();
        assert_eq!(report.path, out);
        assert_eq!(report.bytes, std::fs::metadata(&out).unwrap().len());
        assert_eq!(report.format, ExportFormat::Png);
    }

    #[test]
    fn unsupported_formats_report_not_implemented() {
        for format in [ExportFormat::Avif, ExportFormat::Svg] {
            let err = encode_image(
                &sample(),
                &ExportOptions {
                    format,
                    quality: 90,
                },
            )
            .unwrap_err();
            assert!(matches!(err, HasamiError::NotImplemented { .. }));
        }
    }

    #[test]
    fn default_output_sits_next_to_input() {
        let tmp = tempfile::tempdir().unwrap();
        let input = tmp.path().join("foto.jpg");
        std::fs::write(&input, b"x").unwrap();
        let out = resolve_output_path(&input, None, "_cut", ExportFormat::Webp).unwrap();
        assert_eq!(out, tmp.path().join("foto_cut.webp"));
    }

    #[test]
    fn output_directory_and_explicit_file() {
        let tmp = tempfile::tempdir().unwrap();
        let input = tmp.path().join("foto.png");
        std::fs::write(&input, b"x").unwrap();
        let dir = tmp.path().join("salida");
        std::fs::create_dir(&dir).unwrap();

        // Directorio existente.
        let out = resolve_output_path(&input, Some(&dir), "_cut", ExportFormat::Png).unwrap();
        assert_eq!(out, dir.join("foto_cut.png"));
        // Directorio (aún inexistente) indicado con barra final.
        let new_dir = format!("{}/nuevo/", tmp.path().display());
        let out = resolve_output_path(&input, Some(Path::new(&new_dir)), "_cut", ExportFormat::Png)
            .unwrap();
        assert_eq!(out, tmp.path().join("nuevo").join("foto_cut.png"));
        // Archivo explícito.
        let file = tmp.path().join("resultado.webp");
        assert_eq!(
            resolve_output_path(&input, Some(&file), "_cut", ExportFormat::Webp).unwrap(),
            file
        );
        // Archivo sin extensión: se añade la del formato.
        let bare = tmp.path().join("resultado");
        assert_eq!(
            resolve_output_path(&input, Some(&bare), "_cut", ExportFormat::Png).unwrap(),
            tmp.path().join("resultado.png")
        );
    }

    #[test]
    fn never_resolves_to_the_original_file() {
        let tmp = tempfile::tempdir().unwrap();
        let input = tmp.path().join("foto.png");
        std::fs::write(&input, b"x").unwrap();

        // Mismo archivo, incluso escrito con `..` o por enlace simbólico.
        let sneaky = tmp.path().join("sub/../foto.png");
        std::fs::create_dir(tmp.path().join("sub")).unwrap();
        for out in [&input, &sneaky] {
            assert!(matches!(
                resolve_output_path(&input, Some(out), "_cut", ExportFormat::Png),
                Err(HasamiError::OutputIsInput(_))
            ));
        }
        #[cfg(unix)]
        {
            let link = tmp.path().join("link.png");
            std::os::unix::fs::symlink(&input, &link).unwrap();
            assert!(matches!(
                resolve_output_path(&input, Some(&link), "_cut", ExportFormat::Png),
                Err(HasamiError::OutputIsInput(_))
            ));
        }
        // Sufijo vacío + mismo formato + misma carpeta apunta al original.
        assert!(matches!(
            resolve_output_path(&input, None, "", ExportFormat::Png),
            Err(HasamiError::OutputIsInput(_))
        ));
    }

    // --- Sin metadatos en la salida -----------------------------------------------------------

    /// Tipos de chunk de un PNG, en orden.
    fn png_chunk_types(png: &[u8]) -> Vec<String> {
        assert_eq!(&png[..8], b"\x89PNG\r\n\x1a\n");
        let mut chunks = Vec::new();
        let mut at = 8;
        while at + 8 <= png.len() {
            let len = u32::from_be_bytes(png[at..at + 4].try_into().unwrap()) as usize;
            chunks.push(String::from_utf8_lossy(&png[at + 4..at + 8]).into_owned());
            at += 12 + len;
        }
        chunks
    }

    /// Tipos de chunk de un contenedor RIFF/WebP.
    fn webp_chunk_types(webp: &[u8]) -> Vec<String> {
        assert!(&webp[..4] == b"RIFF" && &webp[8..12] == b"WEBP");
        let mut chunks = Vec::new();
        let mut at = 12;
        while at + 8 <= webp.len() {
            let len = u32::from_le_bytes(webp[at + 4..at + 8].try_into().unwrap()) as usize;
            chunks.push(String::from_utf8_lossy(&webp[at..at + 4]).into_owned());
            at += 8 + len + (len & 1);
        }
        chunks
    }

    fn contains(haystack: &[u8], needle: &[u8]) -> bool {
        haystack.windows(needle.len()).any(|w| w == needle)
    }

    #[test]
    fn exported_files_carry_no_exif_gps_or_other_metadata() {
        use crate::imageio::{load_from_memory, testing::*};

        // Entrada con EXIF completo (descripción, orientación y un IFD de GPS), en JPEG, PNG y WebP.
        let inputs = [
            jpeg_with_exif(&quadrants(), Some(6), true),
            png_with_exif(&quadrants(), Some(6), true),
            webp_with_exif(&quadrants(), Some(6), true),
        ];
        for input in inputs {
            assert!(
                contains(&input, SECRET.as_bytes()),
                "la entrada sí tiene los metadatos"
            );

            let img = load_from_memory(&input).unwrap().to_rgba8();
            for (format, quality) in [
                (ExportFormat::Png, 90),
                (ExportFormat::Webp, 90),
                (ExportFormat::Webp, 100),
            ] {
                let out = encode_image(&img, &ExportOptions { format, quality }).unwrap();

                assert!(!contains(&out, SECRET.as_bytes()), "{format:?}: texto EXIF");
                assert!(!contains(&out, b"Exif\0\0"), "{format:?}: cabecera Exif");
                match format {
                    ExportFormat::Png => {
                        let chunks = png_chunk_types(&out);
                        // Solo chunks críticos (y tRNS): sin eXIf, iCCP, tEXt, iTXt, zTXt, pHYs...
                        for chunk in &chunks {
                            assert!(
                                ["IHDR", "PLTE", "IDAT", "IEND", "tRNS"].contains(&chunk.as_str()),
                                "chunk PNG inesperado `{chunk}` en {chunks:?}"
                            );
                        }
                    }
                    ExportFormat::Webp => {
                        let chunks = webp_chunk_types(&out);
                        for chunk in &chunks {
                            assert!(
                                ["VP8 ", "VP8L", "VP8X", "ALPH"].contains(&chunk.as_str()),
                                "chunk WebP inesperado `{chunk}` en {chunks:?}"
                            );
                        }
                    }
                    _ => unreachable!(),
                }
            }
        }
    }

    #[test]
    fn icc_inputs_are_exported_as_plain_srgb_without_a_profile() {
        use crate::imageio::{IccOutcome, load_from_memory_with_report, testing::*};
        use image::ExtendedColorType::Rgb8;

        // Display P3 con un color saturado de P3 que cambia al pasar a sRGB.
        let icc = moxcms::ColorProfile::new_display_p3().encode().unwrap();
        let src = image::RgbImage::from_pixel(8, 8, image::Rgb([200, 120, 100]));
        let inputs = [
            ("png", png_with_icc(src.as_raw(), 8, 8, Rgb8, &icc)),
            ("jpeg", jpeg_with_icc(&src, &icc)),
            ("webp", webp_with_metadata(&src, Some(&icc), None)),
        ];
        for (name, input) in inputs {
            assert!(
                contains(&input, b"ICC_PROFILE")
                    || contains(&input, b"iCCP")
                    || contains(&input, b"ICCP"),
                "{name}: la entrada sí trae el perfil"
            );
            let loaded = load_from_memory_with_report(&input).unwrap();
            assert_eq!(loaded.icc, IccOutcome::Converted, "{name}");
            let img = loaded.image.to_rgba8();
            let converted = img.get_pixel(0, 0).0;
            assert!(
                converted[0] > 200 && converted[1] < 120 && converted[2] < 100,
                "{name}: el rojo de P3 es más saturado en sRGB: {converted:?}"
            );

            for format in [ExportFormat::Png, ExportFormat::Webp] {
                let out = encode_image(
                    &img,
                    &ExportOptions {
                        format,
                        quality: 100,
                    },
                )
                .unwrap();
                let chunks = match format {
                    ExportFormat::Png => png_chunk_types(&out),
                    _ => webp_chunk_types(&out),
                };
                assert!(
                    !chunks.iter().any(|c| c == "iCCP"
                        || c == "ICCP"
                        || c == "sRGB"
                        || c == "gAMA"
                        || c == "cHRM"),
                    "{name} -> {format:?}: el archivo no debe llevar perfil ni etiquetas de color: {chunks:?}"
                );
                assert!(!contains(&out, b"ICC_PROFILE"), "{name} -> {format:?}");

                // Los píxeles que se escriben son los ya convertidos (sRGB).
                let decoded = match format {
                    ExportFormat::Png => {
                        image::load_from_memory_with_format(&out, image::ImageFormat::Png)
                    }
                    _ => image::load_from_memory_with_format(&out, image::ImageFormat::WebP),
                }
                .unwrap()
                .to_rgba8();
                assert_eq!(decoded.get_pixel(0, 0).0, converted, "{name} -> {format:?}");
            }
        }
    }

    #[test]
    fn numbered_paths() {
        let p = Path::new("/o/foto_cut.png");
        assert_eq!(numbered_path(p, 0), p);
        assert_eq!(numbered_path(p, 1), Path::new("/o/foto_cut_1.png"));
        assert_eq!(numbered_path(p, 12), Path::new("/o/foto_cut_12.png"));
        assert_eq!(
            numbered_path(Path::new("/o/sin_ext"), 2),
            Path::new("/o/sin_ext_2")
        );
    }

    #[test]
    fn export_image_never_overwrites() {
        let tmp = tempfile::tempdir().unwrap();
        let out = tmp.path().join("a.png");
        std::fs::write(&out, b"original").unwrap();
        let err = export_image(&sample(), &ExportOptions::default(), &out).unwrap_err();
        assert!(matches!(err, HasamiError::OutputExists(_)), "{err}");
        assert_eq!(std::fs::read(&out).unwrap(), b"original");
    }

    #[test]
    fn export_image_unique_picks_the_next_free_name() {
        let tmp = tempfile::tempdir().unwrap();
        let desired = tmp.path().join("a_cut.png");
        let opts = ExportOptions::default();

        let first = export_image_unique(&sample(), &opts, &desired).unwrap();
        assert_eq!(first.path, desired);
        let second = export_image_unique(&sample(), &opts, &desired).unwrap();
        assert_eq!(second.path, tmp.path().join("a_cut_1.png"));
        // Un hueco: `_1` ocupado, `_2` libre.
        let third = export_image_unique(&sample(), &opts, &desired).unwrap();
        assert_eq!(third.path, tmp.path().join("a_cut_2.png"));
        assert!(first.path.is_file() && second.path.is_file() && third.path.is_file());
    }

    #[test]
    fn export_image_unique_keeps_foreign_files_untouched() {
        let tmp = tempfile::tempdir().unwrap();
        let desired = tmp.path().join("a_cut.png");
        std::fs::write(&desired, b"de otro programa").unwrap();
        std::fs::write(tmp.path().join("a_cut_1.png"), b"otro mas").unwrap();

        let report = export_image_unique(&sample(), &ExportOptions::default(), &desired).unwrap();
        assert_eq!(report.path, tmp.path().join("a_cut_2.png"));
        assert_eq!(std::fs::read(&desired).unwrap(), b"de otro programa");
        assert_eq!(
            std::fs::read(tmp.path().join("a_cut_1.png")).unwrap(),
            b"otro mas"
        );
    }
}
