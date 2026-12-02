//! Clean vectorization to SVG (meant to be pasted into Figma).
//!
//! The raster is prepared (hard alpha, light denoise, pixel-art block reduction or a black and
//! white conversion for line art), traced with **vtracer** 1.0, and the result is written by
//! [`svg::assemble`] as a small file: a `viewBox`, one group with a readable id per color layer,
//! inline fills, no comments, metadata, styles, classes, filters or transforms.
//!
//! See `docs/VECTORIZE.md` for the choices behind each preset.

mod prepare;
mod svg;

use std::collections::HashMap;

use image::{DynamicImage, RgbaImage};
use serde::{Deserialize, Serialize};
use vtracer::{ColorImage, Config, FitMode, Hierarchical};

use super::analyze::{ImageStats, compute_stats};
use crate::error::{HasamiError, Result};

pub use svg::SvgSummary;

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
    /// Digital illustration (anime, cel shading, painted game art): a limited palette of 16 to 48
    /// colors, small specks dropped, smooth curves. Heavy output compared with a logo.
    Illustration,
    /// Photo posterization: limited palette, heavy output. Explicit opt-in only.
    PhotoPoster,
}

impl VectorizePreset {
    pub const ALL: [VectorizePreset; 6] = [
        Self::Logo,
        Self::Flat,
        Self::LineArt,
        Self::PixelArt,
        Self::Illustration,
        Self::PhotoPoster,
    ];

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Logo => "logo",
            Self::Flat => "flat",
            Self::LineArt => "lineart",
            Self::PixelArt => "pixelart",
            Self::Illustration => "illustration",
            Self::PhotoPoster => "photo-poster",
        }
    }

    /// Presets whose palette size can be chosen (line art is always black and white, and pixel
    /// art keeps its exact colors unless `--colors` asks otherwise).
    pub const fn uses_colors(self) -> bool {
        !matches!(self, Self::LineArt)
    }
}

/// Curve mode of the tracer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CurveMode {
    /// Exact pixel outlines: horizontal and vertical segments only (pixel art).
    Pixel,
    /// Straight polygons.
    Polygon,
    /// Bezier splines (everything else).
    Spline,
}

/// Tracer parameters (the vtracer configuration, in integers so options stay comparable).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TraceParams {
    pub mode: CurveMode,
    /// Discards patches smaller than N x N px (`--despeckle`).
    pub filter_speckle: u32,
    /// Significant bits per color channel (1-8).
    pub color_precision: u32,
    /// Minimum difference between color layers.
    pub layer_difference: u32,
    /// Minimum angle (degrees) to consider a corner.
    pub corner_threshold: u32,
    /// Maximum segment length when fitting curves, times ten.
    pub length_threshold_x10: u32,
    /// Minimum angle (degrees) to split a spline.
    pub splice_threshold: u32,
    /// Curve simplification tolerance in tenths of a pixel (0 = off). It is scaled up for images
    /// longer than 1000 px.
    pub simplify_tenths: u32,
    /// Stack shapes (`true`) or tile them without overlap (`false`).
    pub hierarchical_stacked: bool,
}

/// SVG output parameters.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct SvgOptimize {
    /// Maximum decimals in path coordinates (`--precision`).
    pub path_precision: u8,
    /// One `<g id>` per color layer. Off writes a flat list of paths.
    pub group_layers: bool,
}

/// Vectorization options.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VectorizeOptions {
    pub preset: VectorizePreset,
    pub trace: TraceParams,
    pub optimize: SvgOptimize,
    /// Palette size (`--colors`). `None` keeps the colors the tracer finds (pixel art) or does not
    /// apply (line art).
    pub colors: Option<u32>,
    /// Smoother curves with fewer nodes: doubles the curve simplification (`--smooth`). Ignored
    /// by pixel art.
    pub smooth: bool,
}

/// Default palette of the illustration preset, and the range that works for it: fewer colors
/// lose the shading, more make the SVG grow quickly.
pub const ILLUSTRATION_COLORS: u32 = 32;
pub const ILLUSTRATION_COLORS_MIN: u32 = 16;
pub const ILLUSTRATION_COLORS_MAX: u32 = 48;
/// Largest palette `--colors` accepts.
pub const MAX_COLORS: u32 = 256;
/// Largest `--despeckle` accepted by the tracer.
pub const MAX_DESPECKLE: u32 = 128;
/// Largest `--precision`.
pub const MAX_PRECISION: u8 = 4;

impl VectorizeOptions {
    /// Builds the canonical options of a preset.
    pub fn from_preset(preset: VectorizePreset) -> Self {
        let spline = |speckle, colors, simplify| {
            (
                TraceParams {
                    mode: CurveMode::Spline,
                    filter_speckle: speckle,
                    color_precision: 8,
                    layer_difference: 8,
                    corner_threshold: 60,
                    length_threshold_x10: 40,
                    splice_threshold: 45,
                    simplify_tenths: simplify,
                    hierarchical_stacked: true,
                },
                colors,
            )
        };
        let ((trace, colors), path_precision) = match preset {
            VectorizePreset::Logo => (spline(4, Some(8), 10), 2),
            VectorizePreset::Flat => (spline(4, Some(24), 10), 2),
            VectorizePreset::LineArt => (spline(2, None, 8), 2),
            VectorizePreset::Illustration => (spline(6, Some(ILLUSTRATION_COLORS), 15), 1),
            VectorizePreset::PhotoPoster => (spline(10, Some(16), 20), 1),
            VectorizePreset::PixelArt => (
                (
                    TraceParams {
                        mode: CurveMode::Pixel,
                        filter_speckle: 0,
                        color_precision: 8,
                        layer_difference: 0,
                        corner_threshold: 180,
                        length_threshold_x10: 40,
                        splice_threshold: 180,
                        simplify_tenths: 0,
                        hierarchical_stacked: false,
                    },
                    None,
                ),
                0,
            ),
        };
        Self {
            preset,
            trace,
            optimize: SvgOptimize {
                path_precision,
                group_layers: true,
            },
            colors,
            smooth: false,
        }
    }

    /// Checks the ranges of the user-settable fields.
    pub fn validate(&self) -> Result<()> {
        if let Some(n) = self.colors
            && !(2..=MAX_COLORS).contains(&n)
        {
            return Err(HasamiError::InvalidOptions(format!(
                "colors must be between 2 and {MAX_COLORS}, got {n}"
            )));
        }
        if self.trace.filter_speckle > MAX_DESPECKLE {
            return Err(HasamiError::InvalidOptions(format!(
                "despeckle must be at most {MAX_DESPECKLE}, got {}",
                self.trace.filter_speckle
            )));
        }
        if self.optimize.path_precision > MAX_PRECISION {
            return Err(HasamiError::InvalidOptions(format!(
                "precision must be at most {MAX_PRECISION}, got {}",
                self.optimize.path_precision
            )));
        }
        Ok(())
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
    /// Size the SVG declares (the input size; for enlarged pixel art, the enlarged size).
    pub width: u32,
    pub height: u32,
    /// Shapes written.
    pub shapes: usize,
    /// Distinct fill colors.
    pub colors: usize,
}

/// Contract of a vectorizer.
pub trait Vectorizer: Send + Sync {
    fn vectorize(
        &self,
        input: &DynamicImage,
        options: &VectorizeOptions,
    ) -> Result<VectorizeOutput>;
}

/// vtracer-based vectorizer.
#[derive(Debug, Default, Clone, Copy)]
pub struct VtracerVectorizer;

impl Vectorizer for VtracerVectorizer {
    fn vectorize(
        &self,
        input: &DynamicImage,
        options: &VectorizeOptions,
    ) -> Result<VectorizeOutput> {
        vectorize_rgba(&input.to_rgba8(), options, None)
    }
}

/// Noise sigma above which the color presets denoise before tracing.
const DENOISE_SIGMA: f64 = 0.5;

/// Traces `img`. `stats` (from [`compute_stats`]) saves recomputing them when the caller has
/// already analyzed the image.
pub fn vectorize_rgba(
    img: &RgbaImage,
    options: &VectorizeOptions,
    stats: Option<&ImageStats>,
) -> Result<VectorizeOutput> {
    options.validate()?;
    let (width, height) = (img.width(), img.height());
    if width == 0 || height == 0 {
        return Err(HasamiError::InvalidOptions("the image is empty".into()));
    }
    let preset = options.preset;

    // --- Raster preparation ---------------------------------------------------------------
    let mut work = img.clone();
    prepare::harden_alpha(&mut work);
    let mut block = 1;
    match preset {
        VectorizePreset::LineArt => work = prepare::binarize_lineart(&work),
        VectorizePreset::PixelArt => {
            block = stats.map_or_else(|| compute_stats(&work).block_size, |s| s.block_size);
            work = prepare::downscale_blocks(&work, block);
        }
        _ => {
            let noise = stats.map_or_else(|| compute_stats(&work).noise_level, |s| s.noise_level);
            if noise >= DENOISE_SIGMA {
                work = prepare::median3(&work);
            }
        }
    }
    if work.pixels().all(|p| p[3] == 0) {
        return Err(HasamiError::InvalidOptions(
            "the image has nothing to trace (no visible content)".into(),
        ));
    }
    let transparent = prepare::has_transparency(&work);
    let (view_w, view_h) = (work.width(), work.height());

    // --- Tracing --------------------------------------------------------------------------
    let config = tracer_config(options, view_w.max(view_h));
    let mut doc = trace(&work, &config, transparent)?;
    doc.width = view_w;
    doc.height = view_h;
    if preset != VectorizePreset::LineArt {
        snap_fills_to_source(&mut doc, &work);
    }

    // --- SVG ------------------------------------------------------------------------------
    let size = if block > 1 {
        (view_w * block, view_h * block)
    } else {
        (width, height)
    };
    let (svg, summary) = svg::assemble(
        &doc,
        (view_w, view_h),
        size,
        u32::from(options.optimize.path_precision),
        options.optimize.group_layers,
    );
    if summary.shapes == 0 {
        return Err(HasamiError::InvalidOptions(
            "the image has nothing to trace (no visible content)".into(),
        ));
    }
    Ok(VectorizeOutput {
        svg,
        width: size.0,
        height: size.1,
        shapes: summary.shapes,
        colors: summary.colors,
    })
}

/// vtracer configuration for these options. `max_side` scales the curve simplification.
fn tracer_config(options: &VectorizeOptions, max_side: u32) -> Config {
    let t = &options.trace;
    let mut config = Config {
        filter_speckle: t.filter_speckle as usize,
        color_precision: t.color_precision as i32,
        layer_difference: t.layer_difference as i32,
        mode: match t.mode {
            CurveMode::Pixel => FitMode::Pixel,
            CurveMode::Polygon => FitMode::Polygon,
            CurveMode::Spline => FitMode::Spline,
        },
        corner_threshold: t.corner_threshold as i32,
        length_threshold: f64::from(t.length_threshold_x10) / 10.0,
        splice_threshold: t.splice_threshold as i32,
        hierarchical: if t.hierarchical_stacked {
            Hierarchical::Stacked
        } else {
            Hierarchical::Cutout
        },
        path_precision: Some(u32::from(options.optimize.path_precision)),
        optimize: 1,
        ..Config::default()
    };
    if options.preset == VectorizePreset::LineArt {
        // The raster is already pure black on white: any cutoff between them is the same.
        config.clustering = vtracer::Clustering::Binary;
        config.binary_threshold = 128;
    } else if options.preset.uses_colors() {
        config.max_colors = options.colors.map(|n| n as usize);
    }
    let smooth = options.smooth && options.preset != VectorizePreset::PixelArt;
    let tenths = match (t.simplify_tenths, smooth) {
        (0, false) => 0,
        (n, false) => n,
        (n, true) => (n * 2).max(15),
    };
    if tenths > 0 {
        let scale = (f64::from(max_side) / 1000.0).clamp(1.0, 4.0);
        config.simplify = Some(f64::from(tenths) / 10.0 * scale);
    }
    config
}

/// Largest per-channel distance at which a traced fill is replaced by a source color.
const SNAP_DISTANCE: u8 = 3;
/// Above this many distinct source colors the image is not flat art and fills are left alone.
const SNAP_MAX_SOURCE_COLORS: usize = 4096;

/// The tracer averages the pixels of each region, which lands a level or two off the exact color
/// of flat art (white comes out as `#fefefe`). Each fill is moved to the most frequent source
/// color within [`SNAP_DISTANCE`] levels of it, so designers get the colors they drew.
fn snap_fills_to_source(doc: &mut vtracer::VectorDoc, source: &RgbaImage) {
    let mut counts: HashMap<[u8; 3], u32> = HashMap::new();
    for p in source.pixels().filter(|p| p[3] == 255) {
        *counts.entry([p[0], p[1], p[2]]).or_default() += 1;
        if counts.len() > SNAP_MAX_SOURCE_COLORS {
            return;
        }
    }
    let mut cache: HashMap<[u8; 3], [u8; 3]> = HashMap::new();
    for shape in &mut doc.shapes {
        let vtracer::ir::Paint::Solid(c) = shape.paint;
        let from = [c.r, c.g, c.b];
        let to = *cache.entry(from).or_insert_with(|| {
            counts
                .iter()
                .filter(|(rgb, _)| (0..3).all(|i| rgb[i].abs_diff(from[i]) <= SNAP_DISTANCE))
                // Most frequent first; ties go to the closest, then to the lowest value so the
                // result does not depend on hash order.
                .max_by_key(|(rgb, n)| {
                    let dist: u32 = (0..3).map(|i| u32::from(rgb[i].abs_diff(from[i]))).sum();
                    (**n, std::cmp::Reverse(dist), std::cmp::Reverse(**rgb))
                })
                .map_or(from, |(rgb, _)| *rgb)
        });
        shape.paint = vtracer::ir::Paint::Solid(vtracer::Color::new(to[0], to[1], to[2]));
    }
}

/// Runs the tracer. Transparent pixels are kept transparent: the tracer drops them only when it
/// judges the image transparent enough by sampling a few rows, so one fully transparent row is
/// added on top (which always makes it key the image) and removed again from the geometry.
fn trace(img: &RgbaImage, config: &Config, transparent: bool) -> Result<vtracer::VectorDoc> {
    let (w, h) = (img.width() as usize, img.height() as usize);
    let pad = usize::from(transparent);
    let mut pixels = vec![0u8; w * pad * 4];
    pixels.extend_from_slice(img.as_raw());
    let color_image = ColorImage {
        pixels,
        width: w,
        height: h + pad,
    };
    // The tracer is third-party code that indexes pixels freely; a panic inside it on some odd
    // input must reach the caller as an error, not abort a whole batch.
    let traced = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        config
            .build()
            .and_then(|pipeline| pipeline.run(&color_image))
    }));
    let mut doc = match traced {
        Ok(result) => result.map_err(|e| HasamiError::Encode(format!("tracing failed: {e}")))?,
        Err(_) => {
            return Err(HasamiError::Encode(
                "the tracer failed on this image (internal error)".into(),
            ));
        }
    };
    if transparent {
        svg::translate(&mut doc, 0.0, -1.0);
    }
    Ok(doc)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn presets_have_distinct_configs() {
        let logo = VectorizeOptions::from_preset(VectorizePreset::Logo);
        let flat = VectorizeOptions::from_preset(VectorizePreset::Flat);
        let pixel = VectorizeOptions::from_preset(VectorizePreset::PixelArt);
        let poster = VectorizeOptions::from_preset(VectorizePreset::PhotoPoster);
        assert_ne!(logo.colors, flat.colors);
        assert_eq!(pixel.trace.mode, CurveMode::Pixel);
        assert_eq!(logo.trace.mode, CurveMode::Spline);
        assert_eq!(pixel.optimize.path_precision, 0);
        assert!(poster.trace.filter_speckle > logo.trace.filter_speckle);
        assert_eq!(pixel.colors, None);
        assert_eq!(
            VectorizeOptions::from_preset(VectorizePreset::LineArt).colors,
            None
        );
    }

    #[test]
    fn the_illustration_preset_sits_between_flat_art_and_a_poster() {
        let illustration = VectorizeOptions::from_preset(VectorizePreset::Illustration);
        let flat = VectorizeOptions::from_preset(VectorizePreset::Flat);
        let colors = illustration.colors.unwrap();
        assert!((ILLUSTRATION_COLORS_MIN..=ILLUSTRATION_COLORS_MAX).contains(&colors));
        assert_eq!(illustration.trace.mode, CurveMode::Spline);
        // Specks dropped and smoother curves than the flat preset.
        assert!(illustration.trace.filter_speckle > flat.trace.filter_speckle);
        assert!(illustration.trace.simplify_tenths > flat.trace.simplify_tenths);
        assert!(illustration.validate().is_ok());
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

    #[test]
    fn validate_rejects_out_of_range_values() {
        let mut o = VectorizeOptions::default();
        assert!(o.validate().is_ok());
        o.colors = Some(1);
        assert!(o.validate().is_err());
        o.colors = Some(257);
        assert!(o.validate().is_err());
        o.colors = Some(16);
        o.trace.filter_speckle = 129;
        assert!(o.validate().is_err());
        o.trace.filter_speckle = 4;
        o.optimize.path_precision = 5;
        assert!(o.validate().is_err());
    }

    #[test]
    fn empty_image_is_an_error_not_a_panic() {
        let err = vectorize_rgba(&RgbaImage::new(0, 0), &VectorizeOptions::default(), None);
        assert!(matches!(err, Err(HasamiError::InvalidOptions(_))));
        let err = vectorize_rgba(&RgbaImage::new(8, 8), &VectorizeOptions::default(), None);
        assert!(
            matches!(err, Err(HasamiError::InvalidOptions(_))),
            "{err:?}"
        );
    }
}
