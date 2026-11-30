//! Exportación optimizada: PNG / WebP / AVIF (raster) y SVG (vector).

use std::path::{Path, PathBuf};

use image::DynamicImage;
use serde::{Deserialize, Serialize};

use crate::error::{HasamiError, Result};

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
    /// Calidad 1-100 (WebP/AVIF con pérdida). Ignorada por PNG y SVG.
    pub quality: u8,
    /// Compresión sin pérdida (WebP lossless / PNG optimizado).
    pub lossless: bool,
    /// Redimensiona para que el lado mayor no exceda este valor (`None` = sin cambios).
    pub max_side: Option<u32>,
    /// Elimina metadatos (EXIF, etc.).
    pub strip_metadata: bool,
}

impl Default for ExportOptions {
    fn default() -> Self {
        Self {
            format: ExportFormat::Png,
            quality: 90,
            lossless: false,
            max_side: None,
            strip_metadata: true,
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
        if self.max_side == Some(0) {
            return Err(HasamiError::InvalidOptions("max_side debe ser > 0".into()));
        }
        Ok(())
    }
}

/// Lo que se exporta: raster o documento SVG ya generado.
#[derive(Debug, Clone)]
pub enum ExportSource<'a> {
    Raster(&'a DynamicImage),
    Svg(&'a str),
}

/// Informe de un archivo exportado.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExportReport {
    pub path: PathBuf,
    pub format: ExportFormat,
    pub bytes: u64,
}

/// Contrato de un exportador.
pub trait Exporter: Send + Sync {
    fn export(
        &self,
        source: ExportSource<'_>,
        options: &ExportOptions,
        out: &Path,
    ) -> Result<ExportReport>;
}

/// Exportador por defecto. **Esqueleto**: llega en la Fase 3.
#[derive(Debug, Default, Clone, Copy)]
pub struct DefaultExporter;

impl Exporter for DefaultExporter {
    fn export(
        &self,
        source: ExportSource<'_>,
        options: &ExportOptions,
        _out: &Path,
    ) -> Result<ExportReport> {
        options.validate()?;
        match (&source, options.format) {
            (ExportSource::Raster(_), ExportFormat::Svg)
            | (ExportSource::Svg(_), ExportFormat::Png | ExportFormat::Webp | ExportFormat::Avif) =>
            {
                return Err(HasamiError::InvalidOptions(format!(
                    "la fuente no es compatible con el formato {:?}",
                    options.format
                )));
            }
            _ => {}
        }
        Err(HasamiError::not_implemented("export", "Fase 3"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
        let o = ExportOptions {
            quality: 0,
            ..Default::default()
        };
        assert!(o.validate().is_err());
    }

    #[test]
    fn rejects_mismatched_source_and_format() {
        let img = DynamicImage::new_rgba8(1, 1);
        let opts = ExportOptions {
            format: ExportFormat::Svg,
            ..Default::default()
        };
        let err = DefaultExporter
            .export(ExportSource::Raster(&img), &opts, Path::new("x.svg"))
            .unwrap_err();
        assert!(matches!(err, HasamiError::InvalidOptions(_)));
    }
}
