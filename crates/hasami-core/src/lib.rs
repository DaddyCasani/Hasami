//! # hasami-core
//!
//! Pure engine of **Hasami (鋏)**: no dependency on the CLI or any UI. It is consumed by
//! `hasami-cli`, `hasami-mcp` and (Phase 4) the Tauri v2 desktop app.
//!
//! - [`config`]: per-OS cache paths and [`Device`](config::Device) selection.
//! - [`imageio`]: image loading with EXIF orientation.
//! - [`models`]: `models.json` catalog + on-demand download with SHA-256.
//! - [`doctor`]: backend diagnostics and benchmark.
//! - [`runtime`]: `ort` sessions with WebGPU (Vulkan/D3D12/Metal) and CPU fallback.
//! - [`pipeline`]: `cut`, `upscale`, `vectorize` and `export` contracts.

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

/// Crate version (useful for `--version` and User-Agent).
pub const VERSION: &str = env!("CARGO_PKG_VERSION");
