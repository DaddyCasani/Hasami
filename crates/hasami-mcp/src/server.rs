//! Esqueleto del servidor MCP. Define las firmas (y el JSON Schema) de las seis tools.
//!
//! Estado actual:
//! - `list_images` y `analyze_image`: funcionales (solo lectura de metadatos).
//! - `cut_background`, `upscale`, `vectorize`, `export_assets`: devuelven un error de tool
//!   "no implementado" hasta que `hasami-core` implemente sus fases.

use std::path::{Path, PathBuf};

use hasami_core::{
    Config,
    pipeline::{
        cut::CutOptions,
        export::{ExportFormat, ExportOptions},
        upscale::UpscaleOptions,
        vectorize::VectorizePreset,
    },
};
use rmcp::{
    Json, ServerHandler,
    handler::server::{router::tool::ToolRouter, wrapper::Parameters},
    model::{Implementation, ServerCapabilities, ServerConfig},
    schemars::{self, JsonSchema},
    tool, tool_handler, tool_router,
};
use serde::{Deserialize, Serialize};

/// Extensiones de imagen que `list_images` reconoce.
pub const IMAGE_EXTENSIONS: &[&str] = &[
    "png", "jpg", "jpeg", "webp", "avif", "bmp", "gif", "tiff", "tif",
];

// ---------------------------------------------------------------------------
// Parámetros y respuestas de las tools
// ---------------------------------------------------------------------------

#[derive(Debug, Deserialize, JsonSchema)]
pub struct ListImagesParams {
    /// Directorio a inspeccionar.
    pub directory: String,
    /// Buscar también en subdirectorios (por defecto `false`).
    #[serde(default)]
    pub recursive: bool,
}

#[derive(Debug, Serialize, JsonSchema)]
pub struct ImageEntry {
    pub path: String,
    pub bytes: u64,
}

#[derive(Debug, Serialize, JsonSchema)]
pub struct ListImagesResponse {
    pub directory: String,
    pub count: usize,
    pub images: Vec<ImageEntry>,
}

#[derive(Debug, Deserialize, JsonSchema)]
pub struct AnalyzeImageParams {
    /// Ruta de la imagen.
    pub path: String,
}

#[derive(Debug, Serialize, JsonSchema)]
pub struct AnalyzeImageResponse {
    pub path: String,
    pub width: u32,
    pub height: u32,
    pub format: Option<String>,
    pub bytes: u64,
}

#[derive(Debug, Deserialize, JsonSchema)]
pub struct CutBackgroundParams {
    /// Imagen de entrada.
    pub input: String,
    /// Ruta de salida (por defecto `<input>-cut.png`).
    pub output: Option<String>,
    /// Id del modelo en `models.json` (por defecto el modelo por defecto de la tarea).
    pub model: Option<String>,
    /// Recortar el lienzo al sujeto (por defecto `false`).
    pub trim: Option<bool>,
    /// Margen en px alrededor del sujeto tras el trim (por defecto 0).
    pub padding: Option<u32>,
    /// `transparent` (por defecto) o un color hex como `#ffffff`.
    pub background: Option<String>,
}

#[derive(Debug, Deserialize, JsonSchema)]
pub struct UpscaleParams {
    /// Imagen de entrada.
    pub input: String,
    /// Ruta de salida (por defecto `<input>-x<scale>.png`).
    pub output: Option<String>,
    /// Id del modelo en `models.json`.
    pub model: Option<String>,
    /// Factor de escala entre 2 y 8 (por defecto 4).
    pub scale: Option<u32>,
}

/// Preset de vectorización.
#[derive(Debug, Clone, Copy, Deserialize, JsonSchema)]
#[serde(rename_all = "kebab-case")]
pub enum PresetParam {
    Logo,
    Flat,
    PixelArt,
}

impl From<PresetParam> for VectorizePreset {
    fn from(value: PresetParam) -> Self {
        match value {
            PresetParam::Logo => Self::Logo,
            PresetParam::Flat => Self::Flat,
            PresetParam::PixelArt => Self::PixelArt,
        }
    }
}

#[derive(Debug, Deserialize, JsonSchema)]
pub struct VectorizeParams {
    /// Imagen de entrada.
    pub input: String,
    /// Ruta del SVG de salida (por defecto `<input>.svg`).
    pub output: Option<String>,
    /// Preset: `logo` (por defecto), `flat` o `pixel-art`.
    pub preset: Option<PresetParam>,
}

/// Formato de exportación.
#[derive(Debug, Clone, Copy, Deserialize, JsonSchema)]
#[serde(rename_all = "lowercase")]
pub enum FormatParam {
    Png,
    Webp,
    Avif,
    Svg,
}

impl From<FormatParam> for ExportFormat {
    fn from(value: FormatParam) -> Self {
        match value {
            FormatParam::Png => Self::Png,
            FormatParam::Webp => Self::Webp,
            FormatParam::Avif => Self::Avif,
            FormatParam::Svg => Self::Svg,
        }
    }
}

#[derive(Debug, Deserialize, JsonSchema)]
pub struct ExportAssetsParams {
    /// Imagen (o SVG) de entrada.
    pub input: String,
    /// Directorio donde escribir los archivos exportados.
    pub output_dir: String,
    /// Formatos a generar (por defecto `["png"]`).
    pub formats: Option<Vec<FormatParam>>,
    /// Calidad 1-100 para formatos con pérdida (por defecto 90).
    pub quality: Option<u8>,
}

// ---------------------------------------------------------------------------
// Servidor
// ---------------------------------------------------------------------------

/// Servidor MCP de Hasami.
#[derive(Debug, Clone)]
pub struct HasamiServer {
    config: Config,
    tool_router: ToolRouter<Self>,
}

impl HasamiServer {
    pub fn new(config: Config) -> Self {
        Self {
            config,
            tool_router: Self::tool_router(),
        }
    }

    pub fn config(&self) -> &Config {
        &self.config
    }
}

#[tool_router]
impl HasamiServer {
    #[tool(description = "Lista las imágenes (png, jpg, webp, avif, ...) de un directorio.")]
    async fn list_images(
        &self,
        Parameters(p): Parameters<ListImagesParams>,
    ) -> Result<Json<ListImagesResponse>, String> {
        list_images_in(Path::new(&p.directory), p.recursive).map(Json)
    }

    #[tool(description = "Devuelve dimensiones, formato y tamaño en disco de una imagen.")]
    async fn analyze_image(
        &self,
        Parameters(p): Parameters<AnalyzeImageParams>,
    ) -> Result<Json<AnalyzeImageResponse>, String> {
        analyze_image_at(Path::new(&p.path)).map(Json)
    }

    #[tool(
        description = "Quita el fondo de una imagen con IA local (auto-trim y decontaminación de bordes opcionales). [No implementado aún]"
    )]
    async fn cut_background(
        &self,
        Parameters(p): Parameters<CutBackgroundParams>,
    ) -> Result<String, String> {
        let defaults = CutOptions::default();
        let _options = CutOptions {
            trim: p.trim.unwrap_or(defaults.trim),
            padding: p.padding.unwrap_or(defaults.padding),
            background: match p.background.as_deref() {
                Some(bg) => bg
                    .parse()
                    .map_err(|e: hasami_core::HasamiError| e.to_string())?,
                None => defaults.background,
            },
            ..defaults
        };
        let _ = (p.input, p.output, p.model);
        Err(not_implemented("cut_background", "Fase 1"))
    }

    #[tool(
        description = "Escala una imagen (RGB con modelo, alfa por separado). [No implementado aún]"
    )]
    async fn upscale(&self, Parameters(p): Parameters<UpscaleParams>) -> Result<String, String> {
        let defaults = UpscaleOptions::default();
        let options = UpscaleOptions {
            model: p.model,
            scale: p.scale.unwrap_or(defaults.scale),
            ..defaults
        };
        options.validate().map_err(|e| e.to_string())?;
        let _ = (p.input, p.output);
        Err(not_implemented("upscale", "Fase 2"))
    }

    #[tool(
        description = "Vectoriza una imagen a SVG limpio para Figma (presets: logo, flat, pixel-art). [No implementado aún]"
    )]
    async fn vectorize(
        &self,
        Parameters(p): Parameters<VectorizeParams>,
    ) -> Result<String, String> {
        let _preset: VectorizePreset = p.preset.map(Into::into).unwrap_or_default();
        let _ = (p.input, p.output);
        Err(not_implemented("vectorize", "Fase 3"))
    }

    #[tool(
        description = "Exporta una imagen o SVG a PNG/WebP/AVIF/SVG optimizados. [No implementado aún]"
    )]
    async fn export_assets(
        &self,
        Parameters(p): Parameters<ExportAssetsParams>,
    ) -> Result<String, String> {
        let formats: Vec<ExportFormat> = p
            .formats
            .unwrap_or_else(|| vec![FormatParam::Png])
            .into_iter()
            .map(Into::into)
            .collect();
        for format in formats {
            ExportOptions {
                format,
                quality: p.quality.unwrap_or(ExportOptions::default().quality),
            }
            .validate()
            .map_err(|e| e.to_string())?;
        }
        let _ = (p.input, p.output_dir);
        Err(not_implemented("export_assets", "Fase 3"))
    }
}

#[tool_handler(router = self.tool_router)]
impl ServerHandler for HasamiServer {
    fn get_info(&self) -> ServerConfig {
        ServerConfig::new(ServerCapabilities::builder().enable_tools().build())
            .with_server_info(Implementation::new("hasami", hasami_core::VERSION))
            .with_instructions(
                "Hasami (鋏): toolkit local para assets gráficos. Usa list_images/analyze_image \
                 para explorar, y cut_background, upscale, vectorize y export_assets para procesar.",
            )
    }
}

fn not_implemented(tool: &str, phase: &str) -> String {
    format!("la tool `{tool}` aún no está implementada (prevista para {phase})")
}

// ---------------------------------------------------------------------------
// Lógica de las tools funcionales (separada para poder testearla)
// ---------------------------------------------------------------------------

fn is_image(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| IMAGE_EXTENSIONS.contains(&e.to_ascii_lowercase().as_str()))
}

/// Lista imágenes de `dir` (orden alfabético estable).
pub fn list_images_in(dir: &Path, recursive: bool) -> Result<ListImagesResponse, String> {
    if !dir.is_dir() {
        return Err(format!("`{}` no es un directorio", dir.display()));
    }
    let mut found: Vec<(PathBuf, u64)> = Vec::new();
    let mut pending = vec![dir.to_path_buf()];
    while let Some(current) = pending.pop() {
        let entries =
            std::fs::read_dir(&current).map_err(|e| format!("{}: {e}", current.display()))?;
        for entry in entries.flatten() {
            let path = entry.path();
            let Ok(meta) = entry.metadata() else { continue };
            if meta.is_dir() {
                if recursive {
                    pending.push(path);
                }
            } else if meta.is_file() && is_image(&path) {
                found.push((path, meta.len()));
            }
        }
    }
    found.sort();
    let images: Vec<ImageEntry> = found
        .into_iter()
        .map(|(p, bytes)| ImageEntry {
            path: p.display().to_string(),
            bytes,
        })
        .collect();
    Ok(ListImagesResponse {
        directory: dir.display().to_string(),
        count: images.len(),
        images,
    })
}

/// Lee metadatos de una imagen sin decodificar los píxeles completos.
pub fn analyze_image_at(path: &Path) -> Result<AnalyzeImageResponse, String> {
    let meta = std::fs::metadata(path).map_err(|e| format!("{}: {e}", path.display()))?;
    if !meta.is_file() {
        return Err(format!("`{}` no es un archivo", path.display()));
    }
    let (width, height) =
        image::image_dimensions(path).map_err(|e| format!("{}: {e}", path.display()))?;
    Ok(AnalyzeImageResponse {
        path: path.display().to_string(),
        width,
        height,
        format: image::ImageFormat::from_path(path)
            .ok()
            .map(|f| format!("{f:?}").to_lowercase()),
        bytes: meta.len(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exposes_the_six_tools() {
        let server = HasamiServer::new(Config::with_data_dir("/tmp/hasami-mcp-test"));
        let mut names: Vec<String> = server
            .tool_router
            .list_all()
            .into_iter()
            .map(|t| t.name.to_string())
            .collect();
        names.sort();
        assert_eq!(
            names,
            [
                "analyze_image",
                "cut_background",
                "export_assets",
                "list_images",
                "upscale",
                "vectorize"
            ]
        );
    }

    #[test]
    fn list_and_analyze_images() {
        let tmp = tempfile::tempdir().unwrap();
        let img = image::RgbaImage::new(3, 2);
        img.save(tmp.path().join("a.png")).unwrap();
        std::fs::write(tmp.path().join("notes.txt"), "x").unwrap();
        std::fs::create_dir(tmp.path().join("sub")).unwrap();
        img.save(tmp.path().join("sub/b.png")).unwrap();

        let flat = list_images_in(tmp.path(), false).unwrap();
        assert_eq!(flat.count, 1);
        let deep = list_images_in(tmp.path(), true).unwrap();
        assert_eq!(deep.count, 2);

        let info = analyze_image_at(&tmp.path().join("a.png")).unwrap();
        assert_eq!((info.width, info.height), (3, 2));
        assert_eq!(info.format.as_deref(), Some("png"));

        assert!(list_images_in(&tmp.path().join("nope"), false).is_err());
    }
}
