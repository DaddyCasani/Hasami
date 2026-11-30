//! Etapas del pipeline de assets. Cada módulo define un **contrato** (trait + opciones)
//! que se implementará en fases posteriores; por ahora las implementaciones por defecto
//! devuelven [`HasamiError::NotImplemented`](crate::error::HasamiError::NotImplemented).
//!
//! ```text
//! imagen ──► cut ──► upscale ──► vectorize ──► export
//!            (RGBA)   (RGB + α)    (SVG)        (PNG/WebP/AVIF/SVG)
//! ```

pub mod cut;
pub mod export;
pub mod upscale;
pub mod vectorize;

use serde::{Deserialize, Serialize};

/// Rectángulo en píxeles (origen arriba-izquierda).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Rect {
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
}

impl Rect {
    pub const fn new(x: u32, y: u32, width: u32, height: u32) -> Self {
        Self {
            x,
            y,
            width,
            height,
        }
    }

    pub const fn is_empty(&self) -> bool {
        self.width == 0 || self.height == 0
    }
}
