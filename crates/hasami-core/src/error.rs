//! Errores tipados del motor.

use std::path::PathBuf;

use thiserror::Error;

/// Alias de resultado del crate.
pub type Result<T, E = HasamiError> = std::result::Result<T, E>;

/// Error unificado de `hasami-core`.
#[derive(Debug, Error)]
pub enum HasamiError {
    /// La funcionalidad existe como contrato pero aún no está implementada.
    #[error("`{feature}` aún no está implementado (previsto para {phase})")]
    NotImplemented {
        feature: &'static str,
        phase: &'static str,
    },

    #[error("error de E/S en `{path}`: {source}")]
    Io {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },

    #[error("no se pudo determinar el directorio de datos de usuario para este sistema")]
    NoHomeDir,

    #[error("valor de dispositivo inválido `{0}` (esperado: auto, gpu o cpu)")]
    InvalidDevice(String),

    // --- Catálogo de modelos -------------------------------------------------
    #[error("`models.json` inválido: {0}")]
    InvalidCatalog(String),

    #[error("modelo desconocido `{0}` (usa `hasami models list`)")]
    UnknownModel(String),

    #[error("no hay modelo por defecto para la tarea `{0}`")]
    NoDefaultModel(String),

    #[error(
        "el modelo `{id}` no tiene {field} verificado en models.json (placeholder `{value}`); \
         rellénalo con el artefacto exacto antes de descargar"
    )]
    UnverifiedModel {
        id: String,
        field: &'static str,
        value: String,
    },

    #[error("SHA-256 incorrecto para `{id}`: esperado {expected}, obtenido {actual}")]
    ChecksumMismatch {
        id: String,
        expected: String,
        actual: String,
    },

    #[error("descarga de `{id}` incompleta: {received} de {expected} bytes")]
    DownloadIncomplete {
        id: String,
        received: u64,
        expected: u64,
    },

    #[error("fallo de red al descargar `{id}`: {source}")]
    Download {
        id: String,
        #[source]
        source: reqwest::Error,
    },

    // --- Runtime / imágenes ---------------------------------------------------
    #[error("error de ONNX Runtime: {0}")]
    Runtime(String),

    #[error("--device gpu solicitado pero WebGPU no se pudo usar: {0}")]
    GpuUnavailable(String),

    #[error("la ruta de salida `{0}` es el propio archivo original; elige otra con --out")]
    OutputIsInput(PathBuf),

    #[error("el archivo de salida `{0}` ya existe y no se sobrescribe")]
    OutputExists(PathBuf),

    #[error("salida inesperada del modelo: {0}")]
    ModelOutput(String),

    #[error("el modelo ONNX no coincide con lo declarado en models.json: {0}")]
    ModelSpecMismatch(String),

    #[error("color inválido `{0}` (usa `transparent` o hex como `#ffffff`)")]
    InvalidColor(String),

    #[error("el archivo de modelo no existe: `{0}` (descárgalo con `hasami models pull`)")]
    ModelNotInstalled(PathBuf),

    #[error("error de imagen: {0}")]
    Image(#[from] image::ImageError),

    #[error("opciones inválidas: {0}")]
    InvalidOptions(String),

    #[error(transparent)]
    Json(#[from] serde_json::Error),
}

impl HasamiError {
    /// Atajo para construir [`HasamiError::Io`].
    pub fn io(path: impl Into<PathBuf>, source: std::io::Error) -> Self {
        Self::Io {
            path: path.into(),
            source,
        }
    }

    /// Atajo para construir [`HasamiError::NotImplemented`].
    pub const fn not_implemented(feature: &'static str, phase: &'static str) -> Self {
        Self::NotImplemented { feature, phase }
    }
}

impl From<ort::Error> for HasamiError {
    fn from(value: ort::Error) -> Self {
        Self::Runtime(value.to_string())
    }
}
