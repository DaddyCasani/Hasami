//! # hasami-core
//!
//! Motor puro de **Hasami (鋏)**: sin dependencia de CLI ni de UI. Lo consumen
//! `hasami-cli`, `hasami-mcp` y (Fase 4) la app de escritorio Tauri v2.
//!
//! - [`config`]: rutas de caché por SO y selección de [`Device`](config::Device).
//! - [`imageio`]: carga de imágenes con orientación EXIF.
//! - [`models`]: catálogo `models.json` + descarga bajo demanda con SHA-256.
//! - [`doctor`]: diagnóstico y benchmark de backends.
//! - [`runtime`]: sesiones `ort` con WebGPU (Vulkan/D3D12/Metal) y fallback a CPU.
//! - [`pipeline`]: contratos de `cut`, `upscale`, `vectorize` y `export`.

pub mod config;
pub mod doctor;
pub mod download;
pub mod error;
pub mod imageio;
pub mod models;
pub mod pipeline;
#[doc(hidden)]
pub mod probe;
pub mod runtime;

pub use config::{Config, Device};
pub use error::{HasamiError, Result};
pub use models::{FsModelManager, ModelCatalog, ModelEntry, ModelManager, ModelTask};
pub use runtime::{Backend, create_session, create_session_with_backend};

/// Versión del crate (útil para `--version` y User-Agent).
pub const VERSION: &str = env!("CARGO_PKG_VERSION");
