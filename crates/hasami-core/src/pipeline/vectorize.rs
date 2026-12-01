//! Clean vectorization to SVG (meant to be pasted into Figma).
//!
//! Tracing with **VTracer** and SVG post-optimization with **oxvg**. Both
//! dependencies will be added in Phase 3; here only the contract and the presets are fixed.

use image::DynamicImage;
use serde::{Deserialize, Serialize};

use crate::error::{HasamiError, Result};

/// Presets designed for specific use cases.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum VectorizePreset {
    /// Logos: few colors, smooth curves, clean shapes.
    #[default]
    Logo,
    /// Flat illustration: more colors, medium detail.
    Flat,
    /// Line art: black-and-white strokes, adaptive threshold.
    #[serde(rename = "lineart")]
    LineArt,
    /// Pixel art: no smoothing, straight corners (each pixel is a square).
    #[serde(rename = "pixelart")]
    PixelArt,
    /// Photo posterization: limited palette, heavy output. Explicit opt-in only.
    PhotoPoster,
}

impl VectorizePreset {
    pub const ALL: [VectorizePreset; 5] = [
        Self::Logo,
        Self::Flat,
        Self::LineArt,
        Self::PixelArt,
        Self::PhotoPoster,
    ];

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Logo => "logo",
            Self::Flat => "flat",
            Self::LineArt => "lineart",
            Self::PixelArt => "pixelart",
            Self::PhotoPoster => "photo-poster",
        }
    }
}

/// Curve mode of the tracer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CurveMode {
    /// Straight polygons (pixel art).
    Polygon,
    /// Bezier splines (everything else).
    Spline,
}

/// Tracer parameters (equivalent to the VTracer configuration).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TraceParams {
    pub mode: CurveMode,
    /// Discards specks smaller than N px.
    pub filter_speckle: u32,
    /// Significant bits per color channel (1-8).
    pub color_precision: u32,
    /// Minimum difference between color layers.
    pub layer_difference: u32,
    /// Minimum angle (degrees) to consider a corner.
    pub corner_threshold: u32,
    /// Maximum segment length when fitting curves.
    pub length_threshold_x10: u32,
    /// Minimum angle (degrees) to split a spline.
    pub splice_threshold: u32,
    /// Stack shapes (`true`) or cut out (`false`) in the output.
    pub hierarchical_stacked: bool,
}

/// SVG optimizer (oxvg) parameters.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct SvgOptimize {
    pub enabled: bool,
    /// Maximum decimals in path coordinates.
    pub path_precision: u8,
    /// Removes unnecessary metadata/comments/ids for a clean SVG in Figma.
    pub strip_metadata: bool,
}

/// Vectorization options.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VectorizeOptions {
    pub preset: VectorizePreset,
    pub trace: TraceParams,
    pub optimize: SvgOptimize,
}

impl VectorizeOptions {
    /// Builds the canonical options of a preset.
    pub fn from_preset(preset: VectorizePreset) -> Self {
        let (trace, path_precision) = match preset {
            VectorizePreset::Logo => (
                TraceParams {
                    mode: CurveMode::Spline,
                    filter_speckle: 8,
                    color_precision: 5,
                    layer_difference: 32,
                    corner_threshold: 60,
                    length_threshold_x10: 40,
                    splice_threshold: 45,
                    hierarchical_stacked: true,
                },
                2,
            ),
            VectorizePreset::Flat => (
                TraceParams {
                    mode: CurveMode::Spline,
                    filter_speckle: 4,
                    color_precision: 6,
                    layer_difference: 16,
                    corner_threshold: 60,
                    length_threshold_x10: 40,
                    splice_threshold: 45,
                    hierarchical_stacked: true,
                },
                2,
            ),
            VectorizePreset::LineArt => (
                TraceParams {
                    mode: CurveMode::Spline,
                    filter_speckle: 4,
                    color_precision: 1,
                    layer_difference: 32,
                    corner_threshold: 60,
                    length_threshold_x10: 40,
                    splice_threshold: 45,
                    hierarchical_stacked: true,
                },
                2,
            ),
            VectorizePreset::PhotoPoster => (
                TraceParams {
                    mode: CurveMode::Spline,
                    filter_speckle: 16,
                    color_precision: 4,
                    layer_difference: 32,
                    corner_threshold: 60,
                    length_threshold_x10: 40,
                    splice_threshold: 45,
                    hierarchical_stacked: true,
                },
                1,
            ),
            VectorizePreset::PixelArt => (
                TraceParams {
                    mode: CurveMode::Polygon,
                    filter_speckle: 0,
                    color_precision: 8,
                    layer_difference: 0,
                    corner_threshold: 180,
                    length_threshold_x10: 40,
                    splice_threshold: 180,
                    hierarchical_stacked: false,
                },
                0,
            ),
        };
        Self {
            preset,
            trace,
            optimize: SvgOptimize {
                enabled: true,
                path_precision,
                strip_metadata: true,
            },
        }
    }
}

impl Default for VectorizeOptions {
    fn default() -> Self {
        Self::from_preset(VectorizePreset::default())
    }
}

/// Result: SVG document as text.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VectorizeOutput {
    pub svg: String,
    pub width: u32,
    pub height: u32,
}

/// Contract of a vectorizer.
pub trait Vectorizer: Send + Sync {
    fn vectorize(
        &self,
        input: &DynamicImage,
        options: &VectorizeOptions,
    ) -> Result<VectorizeOutput>;
}

/// VTracer + oxvg vectorizer. **Skeleton**: arrives in Phase 3.
#[derive(Debug, Default, Clone, Copy)]
pub struct VtracerVectorizer;

impl Vectorizer for VtracerVectorizer {
    fn vectorize(
        &self,
        _input: &DynamicImage,
        _options: &VectorizeOptions,
    ) -> Result<VectorizeOutput> {
        Err(HasamiError::not_implemented("vectorize", "Phase 3"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn presets_have_distinct_configs() {
        let logo = VectorizeOptions::from_preset(VectorizePreset::Logo);
        let flat = VectorizeOptions::from_preset(VectorizePreset::Flat);
        let pixel = VectorizeOptions::from_preset(VectorizePreset::PixelArt);
        assert_ne!(logo.trace, flat.trace);
        assert_eq!(pixel.trace.mode, CurveMode::Polygon);
        assert_eq!(logo.trace.mode, CurveMode::Spline);
        assert_eq!(pixel.optimize.path_precision, 0);
    }

    #[test]
    fn preset_names_match_the_cli() {
        assert_eq!(
            serde_json::to_string(&VectorizePreset::PixelArt).unwrap(),
            "\"pixelart\""
        );
        assert_eq!(
            serde_json::to_string(&VectorizePreset::PhotoPoster).unwrap(),
            "\"photo-poster\""
        );
        for p in VectorizePreset::ALL {
            assert_eq!(
                serde_json::to_string(&p).unwrap(),
                format!("\"{}\"", p.as_str())
            );
        }
    }
}
