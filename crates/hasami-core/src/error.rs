//! Typed engine errors.

use std::path::PathBuf;

use thiserror::Error;

/// Result alias of the crate.
pub type Result<T, E = HasamiError> = std::result::Result<T, E>;

/// Unified error of `hasami-core`.
#[derive(Debug, Error)]
pub enum HasamiError {
    /// The functionality exists as a contract but is not implemented yet.
    #[error("`{feature}` is not implemented yet (planned for {phase})")]
    NotImplemented {
        feature: &'static str,
        phase: &'static str,
    },

    #[error("I/O error on `{path}`: {source}")]
    Io {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },

    #[error("could not determine the user data directory for this system")]
    NoHomeDir,

    #[error("invalid device `{0}` (expected: auto, gpu or cpu)")]
    InvalidDevice(String),

    // --- Model catalog -------------------------------------------------
    #[error("invalid `models.json`: {0}")]
    InvalidCatalog(String),

    #[error("unknown model `{0}` (see `hasami models list`)")]
    UnknownModel(String),

    #[error("there is no default model for task `{0}`")]
    NoDefaultModel(String),

    #[error(
        "model `{id}` has no verified {field} in models.json (placeholder `{value}`); \
         fill it in with the exact artifact before downloading"
    )]
    UnverifiedModel {
        id: String,
        field: &'static str,
        value: String,
    },

    #[error("SHA-256 mismatch for `{id}`: expected {expected}, got {actual}")]
    ChecksumMismatch {
        id: String,
        expected: String,
        actual: String,
    },

    #[error("download of `{id}` is incomplete: {received} of {expected} bytes")]
    DownloadIncomplete {
        id: String,
        received: u64,
        expected: u64,
    },

    #[error("network error while downloading `{id}`: {source}")]
    Download {
        id: String,
        #[source]
        source: reqwest::Error,
    },

    // --- Runtime / images ---------------------------------------------------
    #[error("ONNX Runtime error: {0}")]
    Runtime(String),

    #[error("--device gpu was requested but WebGPU could not be used: {0}")]
    GpuUnavailable(String),

    #[error("output path `{0}` is the original file itself; choose another one with --out")]
    OutputIsInput(PathBuf),

    #[error("output file `{0}` already exists and is not overwritten")]
    OutputExists(PathBuf),

    #[error("unexpected model output: {0}")]
    ModelOutput(String),

    #[error("the ONNX model does not match what models.json declares: {0}")]
    ModelSpecMismatch(String),

    #[error("invalid color `{0}` (use `transparent` or a hex color such as `#ffffff`)")]
    InvalidColor(String),

    #[error("model file does not exist: `{0}` (download it with `hasami models download <id>`)")]
    ModelNotInstalled(PathBuf),

    #[error("image error: {0}")]
    Image(#[from] image::ImageError),

    #[error("could not encode the image: {0}")]
    Encode(String),

    #[error("invalid options: {0}")]
    InvalidOptions(String),

    #[error(transparent)]
    Json(#[from] serde_json::Error),
}

impl HasamiError {
    /// Shortcut to build [`HasamiError::Io`].
    pub fn io(path: impl Into<PathBuf>, source: std::io::Error) -> Self {
        Self::Io {
            path: path.into(),
            source,
        }
    }

    /// Shortcut to build [`HasamiError::NotImplemented`].
    pub const fn not_implemented(feature: &'static str, phase: &'static str) -> Self {
        Self::NotImplemented { feature, phase }
    }
}

impl From<ort::Error> for HasamiError {
    fn from(value: ort::Error) -> Self {
        Self::Runtime(value.to_string())
    }
}
