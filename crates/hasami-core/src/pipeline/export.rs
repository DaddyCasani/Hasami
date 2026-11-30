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
                "quality debe estar entre 1 y 100 (recibido {})",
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
                    "WebP admite como máximo {WEBP_MAX_SIDE}px por lado ({}x{})",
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
        ExportFormat::Avif => Err(HasamiError::not_implemented("export avif", "Fase 3")),
        ExportFormat::Svg => Err(HasamiError::not_implemented("export svg", "Fase 3")),
    }
}

/// Codifica y escribe `img` en `out` (crea los directorios intermedios).
pub fn export_image(img: &RgbaImage, opts: &ExportOptions, out: &Path) -> Result<ExportReport> {
    let bytes = encode_image(img, opts)?;
    if let Some(parent) = out.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent).map_err(|e| HasamiError::io(parent, e))?;
    }
    std::fs::write(out, &bytes).map_err(|e| HasamiError::io(out, e))?;
    Ok(ExportReport {
        path: out.to_path_buf(),
        format: opts.format,
        bytes: bytes.len() as u64,
    })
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

    #[test]
    fn webp_lossy_quality_affects_size_and_keeps_alpha() {
        // Imagen con ruido para que la calidad se note en el tamaño.
        let img = RgbaImage::from_fn(96, 96, |x, y| {
            let n = x
                .wrapping_mul(2_654_435_761)
                .wrapping_add(y.wrapping_mul(40_503))
                >> 7;
            Rgba([
                n as u8,
                (n >> 3) as u8,
                (n >> 5) as u8,
                if x < 48 { 255 } else { 0 },
            ])
        });
        let size = |quality| {
            encode_image(
                &img,
                &ExportOptions {
                    format: ExportFormat::Webp,
                    quality,
                },
            )
            .unwrap()
        };
        let (low, high) = (size(20), size(95));
        assert!(low.len() < high.len(), "{} !< {}", low.len(), high.len());

        let decoded = image::load_from_memory_with_format(&high, image::ImageFormat::WebP)
            .unwrap()
            .to_rgba8();
        assert_eq!(decoded.dimensions(), (96, 96));
        assert_eq!(decoded.get_pixel(10, 10)[3], 255);
        assert_eq!(decoded.get_pixel(80, 10)[3], 0);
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
}
