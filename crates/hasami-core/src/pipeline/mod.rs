//! Stages of the asset pipeline. Each module defines a **contract** (trait + options)
//! that is filled in as the phases land; stages that are not implemented yet
//! return [`HasamiError::NotImplemented`](crate::error::HasamiError::NotImplemented).
//!
//! ```text
//! image ──► cut ──► upscale ──► vectorize ──► export
//!            (RGBA)   (RGB + α)    (SVG)        (PNG/WebP/AVIF/SVG)
//! ```

pub mod analyze;
pub mod calibration;
pub mod cut;
pub mod export;
pub mod key;
pub mod preview;
pub mod upscale;
pub mod vectorize;

use serde::{Deserialize, Serialize};

/// Rectangle in pixels (origin top-left).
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
