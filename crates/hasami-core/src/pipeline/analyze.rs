//! Image analysis: objective statistics and a rule-based classification that decides whether an
//! image is worth vectorizing and with which preset.
//!
//! Everything here is deterministic, pure Rust and cheap (a handful of linear passes, no model).
//! The heuristics and every threshold are documented in `docs/ANALYZE.md`; the thresholds are
//! `pub const`s of this module so tests and docs refer to the same numbers.
//!
//! The classifier never panics: empty, single-color and tiny images get explicit answers with a
//! reduced confidence and a reason that says so.

use std::collections::{BTreeMap, HashSet};

use image::RgbaImage;
use serde::{Deserialize, Serialize};

use super::{
    key::{KeyColor, KeyThresholds, analyze_border, color_distance_norm},
    vectorize::{ILLUSTRATION_COLORS_MAX, ILLUSTRATION_COLORS_MIN, VectorizePreset},
};

/// Pixels with alpha below this count as transparent (invisible).
pub const VISIBLE_ALPHA: u8 = 16;
/// Side of the blocks used to tell flat, smooth and busy areas apart (the JPEG block size).
pub const BLOCK: u32 = 8;
/// The exact-color counter stops here (it only has to tell "few" from "many").
pub const EXACT_COLOR_CAP: usize = 65_536;
/// For white noise of standard deviation sigma the 4-neighbor Laplacian has mean absolute value
/// `sqrt(20) * sqrt(2 / pi) * sigma`, about 3.57 sigma.
const LAPLACIAN_TO_SIGMA: f64 = 3.57;
/// The block-boundary ratio is only meaningful when the steps inside blocks average at least this.
const MIN_INNER_STEP: f64 = 0.05;

/// Every number that decides what the analysis measures and what it concludes, in one place.
///
/// The defaults are the values documented in `docs/ANALYZE.md`. They were set on synthetic images
/// and a very small set of real ones, so they are provisional: pass another set to
/// [`analyze_with`] (the CLI reads it from a JSON file) instead of editing the code. Fields that
/// are missing from a JSON file keep their default.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct AnalyzeThresholds {
    // --- Measurement parameters ---------------------------------------------------------
    /// Largest channel difference between neighbors that counts as an edge.
    pub edge_step: u8,
    /// Edge steps at least this large are "hard" (a one-pixel jump, no anti-aliasing).
    pub hard_step: u8,
    /// A block whose channel range is at most this is flat (tolerates JPEG noise).
    pub flat_range: u8,
    /// A color bin (4 bits per channel) is a "palette color" above this share of visible pixels.
    pub palette_share: f64,
    /// Max channel distance to the background / ink color for a pixel to count as that tone.
    pub tone_distance: u8,
    /// Largest block size the run analysis looks for.
    pub max_block_size: u32,
    /// Share of same-color runs that must be multiples of k for a block size k to be detected.
    pub pixel_min_run_fraction: f64,
    /// Neighbor steps up to this many levels are noise, not gradient (JPEG and sensor noise).
    pub gradient_floor: u8,

    // --- Photo versus illustration: weighted evidence --------------------------------------
    /// Flat 8x8 blocks below this share look photographic (drawings have large flat areas).
    pub photo_max_flat_blocks: f64,
    /// Noise sigma (levels) above this looks photographic. Heavy JPEG compression removes grain, so
    /// with `jpeg_blockiness_min` reached a low value is not taken as evidence for a drawing.
    pub photo_min_noise: f64,
    /// Share of pixels with a soft step to a neighbor above which the image looks photographic.
    pub photo_min_soft_gradient: f64,
    /// Edge density above which the image is texture or noise whatever the other terms say.
    pub photo_min_edge_density: f64,
    /// With at least this share of busy blocks there is no smooth area left to measure the noise
    /// in, so the noise term gives no evidence either way.
    pub noise_unmeasurable_busy: f64,
    /// Weights of the three terms in the mean.
    pub evidence_weight_flat: f64,
    pub evidence_weight_noise: f64,
    pub evidence_weight_soft: f64,
    /// `jpeg_blockiness` at or above this means the file was JPEG compressed.
    pub jpeg_blockiness_min: f64,
    /// Below `photo_min_noise`, photo-vs-illustration verdicts with fewer flat blocks than this
    /// and soft gradients at or above `clean_ambiguous_min_soft` fall back to `uncertain` instead
    /// of guessing between a clean/recompressed photo and a painterly illustration.
    pub clean_ambiguous_max_flat: f64,
    pub clean_ambiguous_min_soft: f64,

    // --- No photographic look (required of logos and flat illustrations) ------------------
    /// Share of smooth (gradient or texture) blocks.
    pub photo_min_smooth_blocks: f64,
    /// Color entropy in bits.
    pub photo_min_entropy: f64,
    /// Estimated noise sigma (levels) at or above which non-edge areas count as noisy.
    pub noisy_sigma: f64,

    // --- Pixel art ------------------------------------------------------------------------
    pub pixel_max_exact_colors: u32,
    pub pixel_min_block: u32,
    pub pixel_min_block_change: f64,
    pub pixel_min_grid_side: u32,
    pub native_pixel_max_side: u32,
    pub native_pixel_max_colors: u32,
    pub native_pixel_min_change: f64,
    pub native_pixel_min_sharpness: f64,
    /// Native-resolution sprites are less certain than enlarged ones: their fit is capped here.
    pub native_pixel_fit_cap: f64,

    // --- Line art -------------------------------------------------------------------------
    pub line_min_two_tone: f64,
    pub line_max_ink: f64,
    /// Ink must cover at least this share of the canvas (a few stray dark pixels are not a drawing).
    pub line_min_ink: f64,
    pub line_min_stroke_px: f64,
    pub line_max_stroke_rel: f64,

    // --- Logo and flat illustration -------------------------------------------------------
    pub logo_max_palette: u32,
    pub logo_min_flat_blocks: f64,
    pub logo_min_dominant: f64,
    pub logo_min_transparent: f64,
    pub flat_max_palette: u32,
    pub flat_min_flat_blocks: f64,

    // --- Confidence -------------------------------------------------------------------------
    /// A gap between the best and the second-best class of this size or more gives confidence 1.
    pub confidence_full_gap: f64,
    /// Below this confidence the verdict is `uncertain` (the two candidates are reported).
    pub uncertain_below: f64,

    // --- Degenerate inputs ----------------------------------------------------------------
    /// Images with a side shorter than this are too small for the statistics to mean much.
    pub tiny_side: u32,
    /// Confidence cap for such images.
    pub tiny_max_confidence: f64,

    // --- Background removal hints (solid background & low-contrast dark subjects) ---------
    /// Border thickness in pixels sampled for `solid_background`.
    pub border_width: u32,
    /// Max normalized RGB distance (0..1) from the border background color for matching pixels.
    pub border_uniform_tolerance: f64,
    /// Minimum fraction of border pixels within `border_uniform_tolerance` for uniform background.
    pub border_min_coverage: f64,
    /// Maximum median distance among matching border pixels for uniform background.
    pub border_max_dispersion: f64,
    /// Rec.709 luminance ceiling (`0..1`) below which pixels count as dark shadows.
    pub low_contrast_luma_ceiling: f64,
    /// Minimum RGB distance (`0..1`) from `solid_background.color` so background pixels are excluded.
    pub low_contrast_min_dist: f64,
    /// Maximum RGB distance (`0..1`) from `solid_background.color` where dark subjects blend in.
    pub low_contrast_max_dist: f64,
    /// Minimum share of visible pixels in that dark low-contrast zone to flag `low_contrast_subject`.
    pub low_contrast_min_ratio: f64,

    // --- Mixed-content detection (tile voting) --------------------------------------------
    /// Tile grid dimension (`mixed_tile_grid x mixed_tile_grid`, default `3`).
    pub mixed_tile_grid: u32,
    /// Minimum pixel width/height per tile before mixed-content tiling runs.
    pub mixed_min_tile_side: u32,
    /// Minimum tile confidence required for a tile to cast a vote.
    pub mixed_min_tile_confidence: f64,
    /// Minimum minority vote share across informative tiles to trigger `mixed_content` (`uncertain`).
    pub mixed_disagreement_threshold: f64,
}

impl Default for AnalyzeThresholds {
    fn default() -> Self {
        Self {
            edge_step: 24,
            hard_step: 96,
            flat_range: 4,
            palette_share: 0.005,
            tone_distance: 96,
            max_block_size: 64,
            pixel_min_run_fraction: 0.98,
            gradient_floor: 3,
            photo_max_flat_blocks: 0.10,
            photo_min_noise: 2.0,
            photo_min_soft_gradient: 0.60,
            photo_min_edge_density: 0.35,
            noise_unmeasurable_busy: 0.95,
            evidence_weight_flat: 2.0,
            evidence_weight_noise: 1.0,
            evidence_weight_soft: 1.0,
            jpeg_blockiness_min: 1.25,
            clean_ambiguous_max_flat: 0.25,
            clean_ambiguous_min_soft: 0.40,
            photo_min_smooth_blocks: 0.20,
            photo_min_entropy: 6.5,
            noisy_sigma: 2.5,
            pixel_max_exact_colors: 256,
            pixel_min_block: 2,
            pixel_min_block_change: 0.08,
            pixel_min_grid_side: 8,
            native_pixel_max_side: 128,
            native_pixel_max_colors: 32,
            native_pixel_min_change: 0.15,
            native_pixel_min_sharpness: 0.9,
            native_pixel_fit_cap: 0.6,
            line_min_two_tone: 0.92,
            line_max_ink: 0.35,
            line_min_ink: 0.005,
            line_min_stroke_px: 4.0,
            line_max_stroke_rel: 0.006,
            logo_max_palette: 8,
            logo_min_flat_blocks: 0.50,
            logo_min_dominant: 0.35,
            logo_min_transparent: 0.20,
            flat_max_palette: 48,
            flat_min_flat_blocks: 0.40,
            confidence_full_gap: 1.0,
            uncertain_below: 0.60,
            tiny_side: 8,
            tiny_max_confidence: 0.55,
            border_width: 2,
            border_uniform_tolerance: 0.05,
            border_min_coverage: 0.80,
            border_max_dispersion: 0.02,
            low_contrast_luma_ceiling: 0.25,
            low_contrast_min_dist: 0.03,
            low_contrast_max_dist: 0.22,
            low_contrast_min_ratio: 0.08,
            mixed_tile_grid: 3,
            mixed_min_tile_side: 64,
            mixed_min_tile_confidence: 0.62,
            mixed_disagreement_threshold: 0.25,
        }
    }
}

/// What the image looks like.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ImageKind {
    /// Few flat colors on a plain or transparent background.
    Logo,
    /// Flat colors, more of them and filling the canvas.
    FlatIllustration,
    /// Thin strokes of one ink on a plain background.
    LineArt,
    /// Hard-edged blocks: a sprite, native or enlarged with nearest-neighbor.
    PixelArt,
    /// Digital art with defined regions and shading: anime, cel shading, painted game art.
    Illustration,
    /// Texture, grain and continuous tones.
    Photo,
    /// No class wins clearly: see [`Analysis::candidates`] for the two readings.
    Uncertain,
}

impl ImageKind {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Logo => "logo",
            Self::FlatIllustration => "flat_illustration",
            Self::LineArt => "line_art",
            Self::PixelArt => "pixel_art",
            Self::Illustration => "illustration",
            Self::Photo => "photo",
            Self::Uncertain => "uncertain",
        }
    }

    /// The kind a label names (`logo`, `flat_illustration`/`flat`, `line_art`/`lineart`,
    /// `pixel_art`/`pixelart`, `illustration`, `photo`), ignoring case. `uncertain` is a verdict,
    /// not a label, so it is not accepted.
    pub fn from_label(label: &str) -> Option<Self> {
        match label
            .trim()
            .to_ascii_lowercase()
            .replace(['-', ' '], "_")
            .as_str()
        {
            "logo" => Some(Self::Logo),
            "flat_illustration" | "flat" => Some(Self::FlatIllustration),
            "line_art" | "lineart" => Some(Self::LineArt),
            "pixel_art" | "pixelart" => Some(Self::PixelArt),
            "illustration" => Some(Self::Illustration),
            "photo" => Some(Self::Photo),
            _ => None,
        }
    }

    /// Every class a label can name, in the order the classifier prefers them.
    pub const LABELS: [ImageKind; 6] = [
        Self::PixelArt,
        Self::LineArt,
        Self::Logo,
        Self::FlatIllustration,
        Self::Illustration,
        Self::Photo,
    ];

    /// Whether tracing this kind gives a usable SVG (everything but a photo).
    pub const fn is_vectorizable(self) -> bool {
        !matches!(self, Self::Photo)
    }

    /// The preset that suits this kind, if there is exactly one.
    pub const fn preset(self) -> Option<VectorizePreset> {
        match self {
            Self::Logo => Some(VectorizePreset::Logo),
            Self::FlatIllustration => Some(VectorizePreset::Flat),
            Self::LineArt => Some(VectorizePreset::LineArt),
            Self::PixelArt => Some(VectorizePreset::PixelArt),
            Self::Illustration => Some(VectorizePreset::Illustration),
            Self::Photo | Self::Uncertain => None,
        }
    }
}

/// Objective measurements (see `docs/ANALYZE.md` for how each one is computed).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ImageStats {
    pub width: u32,
    pub height: u32,
    /// Some pixel is not fully opaque.
    pub has_alpha: bool,
    /// Share of pixels with alpha below [`VISIBLE_ALPHA`].
    pub transparent_ratio: f64,
    /// Distinct RGB values among visible pixels, capped at [`EXACT_COLOR_CAP`].
    pub exact_colors: u32,
    pub exact_colors_capped: bool,
    /// Color bins (4 bits per channel) holding at least [`th.palette_share`] of the visible pixels.
    pub palette_colors: u32,
    /// Shannon entropy in bits of the 5-bit-per-channel color histogram (0 to 15).
    pub color_entropy: f64,
    /// Share of visible pixels in the most common color bin.
    pub dominant_color_ratio: f64,
    /// Share of pixels with a neighbor differing by at least [`th.edge_step`].
    pub edge_density: f64,
    /// Share of those edges that are hard steps (at least [`th.hard_step`]).
    pub edge_sharpness: f64,
    /// Share of 8x8 blocks that are flat.
    pub flat_block_ratio: f64,
    /// Share of 8x8 blocks that vary softly: gradients or texture, no hard edge.
    pub smooth_block_ratio: f64,
    /// Share of 8x8 blocks that contain a hard edge.
    pub busy_block_ratio: f64,
    /// Share of pixels whose largest neighbor step is a soft gradient: at least `gradient_floor`
    /// and below `edge_step`.
    pub soft_gradient_ratio: f64,
    /// Mean soft step across the 8x8 block boundaries over the mean soft step inside the blocks.
    /// About 1 without JPEG compression, clearly above 1 with it (1 when too little to tell).
    pub jpeg_blockiness: f64,
    /// Noise sigma (levels) estimated from the mean absolute Laplacian over the pixels of flat
    /// and smooth blocks (0 for perfectly flat art, 1 to 2 for typical JPEG, more for grain).
    pub noise_level: f64,
    /// Share of visible pixels within [`th.tone_distance`] of the background or the ink color.
    pub two_tone_ratio: f64,
    /// Share of the canvas covered by ink (non-background pixels).
    pub ink_ratio: f64,
    /// Mean stroke width estimate in pixels: twice the ink area over its boundary length.
    pub stroke_width: Option<f64>,
    /// Detected block size (1 = none): the largest k such that nearly every same-color run is a
    /// multiple of k.
    pub block_size: u32,
    /// Share of adjacent blocks (adjacent pixels when `block_size` is 1) with different colors.
    pub block_change_ratio: f64,
}

/// Every reason code [`analyze`] can emit (front ends localize by these).
pub const REASON_CODES: [&str; 18] = [
    "empty",
    "single_color",
    "tiny",
    "pixel_blocks",
    "native_pixel_art",
    "thin_strokes",
    "few_flat_colors",
    "plain_background",
    "flat_areas",
    "illustration_regions",
    "illustration_heavy_svg",
    "no_flat_areas",
    "soft_gradients",
    "noise",
    "photo_not_vectorizable",
    "mixed_signals",
    "mixed_content",
    "close_call",
];

/// One machine-readable reason behind the verdict.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Reason {
    /// Stable identifier (`few_flat_colors`, `smooth_gradients`...). The CLI localizes by it.
    pub code: String,
    /// English sentence with the numbers filled in.
    pub message: String,
    /// The numbers used in `message`.
    pub values: BTreeMap<String, f64>,
}

/// One of the two classes closest to the image.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Candidate {
    pub kind: ImageKind,
    /// How well the image fits the class, -1 to 1 (see `docs/ANALYZE.md`).
    pub score: f64,
    pub vectorizable: bool,
    pub recommended_preset: Option<VectorizePreset>,
}

/// Every cut-hint code [`analyze`] can emit (front ends localize by these).
pub const CUT_HINT_CODES: [&str; 3] = ["use_key", "use_shadow_lift", "compare_anime_models"];

/// Outer-border evaluation for solid-color background keying.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SolidBackground {
    /// Estimated outer-border RGB color as `#rrggbb`.
    pub color: String,
    /// Share of outer border pixels matching `color` (`0.0..=1.0`).
    pub border_coverage: f64,
    /// Median normalized RGB distance inside the matching border cluster (`0.0..=1.0`).
    pub border_dispersion: f64,
    /// `true` when the border passes the uniform solid-background check (never `true` on mostly
    /// transparent borders).
    pub uniform: bool,
}

impl Default for SolidBackground {
    fn default() -> Self {
        Self {
            color: "#000000".to_owned(),
            border_coverage: 0.0,
            border_dispersion: 1.0,
            uniform: false,
        }
    }
}

/// Objective indicator of whether dark subject details sit too close to the background color.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LowContrastSubject {
    /// Mean Rec.709 luminance among visible pixels (`0.0..=1.0`).
    pub mean_luma: f64,
    /// Share of visible pixels with Rec.709 luminance `<= low_contrast_luma_ceiling`.
    pub dark_ratio: f64,
    /// Share of visible pixels that are dark (`luma <= ceiling`) and near the estimated border
    /// color (`low_contrast_min_dist < d <= low_contrast_max_dist`).
    pub dark_near_bg_ratio: f64,
    /// `true` when `dark_near_bg_ratio >= low_contrast_min_ratio`.
    pub detected: bool,
}

impl Default for LowContrastSubject {
    fn default() -> Self {
        Self {
            mean_luma: 0.0,
            dark_ratio: 0.0,
            dark_near_bg_ratio: 0.0,
            detected: false,
        }
    }
}

/// Actionable background-removal recommendation derived from image measurements.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CutHint {
    /// Stable identifier (`use_key`, `use_shadow_lift`, `compare_anime_models`).
    pub code: String,
    /// English summary and suggested flags.
    pub message: String,
    /// Numeric values referenced in `message`.
    #[serde(default)]
    pub values: BTreeMap<String, f64>,
}

/// The verdict.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Analysis {
    /// The winning class, or [`ImageKind::Uncertain`] when two classes are too close.
    pub kind: ImageKind,
    /// Whether tracing this image gives a good SVG. For `uncertain` it is true when one of the two
    /// candidates is vectorizable (the caller must then choose a preset).
    pub vectorizable: bool,
    /// 0.5 to 1: half plus half the gap between the best and the second-best class (a gap of
    /// `confidence_full_gap` or more gives 1.0). It is a margin, not a probability. Below
    /// `uncertain_below` the kind is `uncertain`.
    pub confidence: f64,
    /// `None` for photos and for `uncertain`: a photo needs an explicit opt-in preset.
    pub recommended_preset: Option<VectorizePreset>,
    /// Every class with its score, best first (empty for degenerate images). The first two are the
    /// readings an `uncertain` verdict reports.
    #[serde(default)]
    pub candidates: Vec<Candidate>,
    pub reasons: Vec<Reason>,
    /// Outer border solid-background assessment (for `--method key`).
    #[serde(default)]
    pub solid_background: SolidBackground,
    /// Objective indicator of dark low-contrast subject pixels near the background color.
    #[serde(default)]
    pub low_contrast_subject: LowContrastSubject,
    /// Suggested `hasami cut` options based on the measurements and image kind.
    #[serde(default)]
    pub cut_hints: Vec<CutHint>,
    pub stats: ImageStats,
}

// ---------------------------------------------------------------------------------------
// Statistics
// ---------------------------------------------------------------------------------------

/// Pixel as a comparable key; hidden pixels all collapse to 0 so their stray RGB is ignored.
#[inline]
fn key(p: &image::Rgba<u8>) -> u32 {
    if p[3] < VISIBLE_ALPHA {
        0
    } else {
        u32::from_le_bytes(p.0)
    }
}

/// Largest per-channel difference, treating two hidden pixels as equal.
#[inline]
fn diff(a: &image::Rgba<u8>, b: &image::Rgba<u8>) -> u8 {
    let (ha, hb) = (a[3] < VISIBLE_ALPHA, b[3] < VISIBLE_ALPHA);
    if ha && hb {
        return 0;
    }
    (0..4).map(|c| a[c].abs_diff(b[c])).max().unwrap_or(0)
}

#[inline]
fn color_distance(p: &image::Rgba<u8>, c: [f64; 3]) -> f64 {
    (0..3)
        .map(|i| (f64::from(p[i]) - c[i]).abs())
        .fold(0.0, f64::max)
}

fn ratio(n: u64, d: u64) -> f64 {
    if d == 0 { 0.0 } else { n as f64 / d as f64 }
}

/// Computes every statistic. Total on any size, including empty images.
pub fn compute_stats(img: &RgbaImage) -> ImageStats {
    compute_stats_with(img, &AnalyzeThresholds::default())
}

/// [`compute_stats`] with explicit measurement parameters.
pub fn compute_stats_with(img: &RgbaImage, th: &AnalyzeThresholds) -> ImageStats {
    let (w, h) = (img.width(), img.height());
    let total = u64::from(w) * u64::from(h);
    let mut stats = ImageStats {
        width: w,
        height: h,
        has_alpha: false,
        transparent_ratio: 0.0,
        exact_colors: 0,
        exact_colors_capped: false,
        palette_colors: 0,
        color_entropy: 0.0,
        dominant_color_ratio: 0.0,
        edge_density: 0.0,
        edge_sharpness: 0.0,
        flat_block_ratio: 0.0,
        smooth_block_ratio: 0.0,
        busy_block_ratio: 0.0,
        soft_gradient_ratio: 0.0,
        jpeg_blockiness: 1.0,
        noise_level: 0.0,
        two_tone_ratio: 0.0,
        ink_ratio: 0.0,
        stroke_width: None,
        block_size: 1,
        block_change_ratio: 0.0,
    };
    if total == 0 {
        return stats;
    }

    // --- Pass 1: alpha, histograms, exact colors --------------------------------------------
    let mut hist4 = vec![0u32; 4096];
    let mut hist5 = vec![0u32; 32768];
    let mut exact: HashSet<u32> = HashSet::new();
    let (mut visible, mut transparent) = (0u64, 0u64);
    for p in img.pixels() {
        if p[3] < 255 {
            stats.has_alpha = true;
        }
        if p[3] < VISIBLE_ALPHA {
            transparent += 1;
            continue;
        }
        visible += 1;
        let (r, g, b) = (usize::from(p[0]), usize::from(p[1]), usize::from(p[2]));
        hist4[(r >> 4) << 8 | (g >> 4) << 4 | (b >> 4)] += 1;
        hist5[(r >> 3) << 10 | (g >> 3) << 5 | (b >> 3)] += 1;
        if exact.len() < EXACT_COLOR_CAP {
            exact.insert(u32::from_le_bytes([p[0], p[1], p[2], 0]));
        } else if !stats.exact_colors_capped
            && !exact.contains(&u32::from_le_bytes([p[0], p[1], p[2], 0]))
        {
            stats.exact_colors_capped = true;
        }
    }
    stats.transparent_ratio = ratio(transparent, total);
    stats.exact_colors = exact.len() as u32;
    if visible == 0 {
        return stats;
    }
    let min_count = (th.palette_share * visible as f64).ceil().max(1.0) as u32;
    stats.palette_colors = hist4.iter().filter(|&&c| c >= min_count).count() as u32;
    stats.color_entropy = hist5
        .iter()
        .filter(|&&c| c > 0)
        .map(|&c| {
            let p = f64::from(c) / visible as f64;
            -p * p.log2()
        })
        .sum();
    let (dominant_bin, dominant_count) = hist4
        .iter()
        .enumerate()
        .max_by_key(|&(_, &c)| c)
        .map(|(i, &c)| (i, c))
        .unwrap_or((0, 0));
    stats.dominant_color_ratio = ratio(u64::from(dominant_count), visible);

    // --- Pass 2: edges, gradient distribution and block-boundary steps ------------------------
    let (mut edges, mut hard) = (0u64, 0u64);
    let mut soft_pixels = 0u64;
    // Soft steps (below the edge step) across 8x8 block boundaries and inside blocks.
    let (mut bound_sum, mut bound_n, mut inner_sum, mut inner_n) = (0f64, 0u64, 0f64, 0u64);
    for y in 0..h {
        for x in 0..w {
            let p = img.get_pixel(x, y);
            let (mut dr, mut dd) = (0u8, 0u8);
            if x + 1 < w {
                dr = diff(p, img.get_pixel(x + 1, y));
                if dr < th.edge_step {
                    if (x + 1) % BLOCK == 0 {
                        bound_sum += f64::from(dr);
                        bound_n += 1;
                    } else {
                        inner_sum += f64::from(dr);
                        inner_n += 1;
                    }
                }
            }
            if y + 1 < h {
                dd = diff(p, img.get_pixel(x, y + 1));
                if dd < th.edge_step {
                    if (y + 1) % BLOCK == 0 {
                        bound_sum += f64::from(dd);
                        bound_n += 1;
                    } else {
                        inner_sum += f64::from(dd);
                        inner_n += 1;
                    }
                }
            }
            let d = dr.max(dd);
            if d >= th.edge_step {
                edges += 1;
                if d >= th.hard_step {
                    hard += 1;
                }
            } else if d >= th.gradient_floor {
                soft_pixels += 1;
            }
        }
    }
    stats.edge_density = ratio(edges, total);
    stats.edge_sharpness = ratio(hard, edges);
    stats.soft_gradient_ratio = ratio(soft_pixels, total);
    let (bound_mean, inner_mean) = (
        bound_sum / bound_n.max(1) as f64,
        inner_sum / inner_n.max(1) as f64,
    );
    stats.jpeg_blockiness = if inner_mean >= MIN_INNER_STEP && bound_n > 0 {
        bound_mean / inner_mean
    } else {
        1.0
    };

    // --- Pass 3: blocks and noise -----------------------------------------------------------
    block_statistics(img, &mut stats, th);

    // --- Pass 4: ink, tones and stroke width ------------------------------------------------
    tone_statistics(img, &mut stats, dominant_bin, visible, th);

    // --- Pass 5: blocks of identical color (pixel art) --------------------------------------
    pixel_block_statistics(img, &mut stats, th);
    stats
}

/// Flat / smooth / busy classification of `BLOCK`x`BLOCK` blocks, and the noise level.
fn block_statistics(img: &RgbaImage, stats: &mut ImageStats, th: &AnalyzeThresholds) {
    let (w, h) = (img.width(), img.height());
    // Images smaller than a block get one block covering everything.
    let (bw, bh) = (BLOCK.min(w), BLOCK.min(h));
    let (nx, ny) = (w / bw, h / bh);
    let (mut flat, mut smooth, mut busy) = (0u64, 0u64, 0u64);
    let (mut lap_sum, mut lap_n) = (0f64, 0u64);
    for by in 0..ny {
        for bx in 0..nx {
            let (x0, y0) = (bx * bw, by * bh);
            let (x1, y1) = (
                if bx + 1 == nx { w } else { x0 + bw },
                if by + 1 == ny { h } else { y0 + bh },
            );
            let mut lo = [255u8; 4];
            let mut hi = [0u8; 4];
            let mut max_step = 0u8;
            let mut any_visible = false;
            for y in y0..y1 {
                for x in x0..x1 {
                    let p = img.get_pixel(x, y);
                    if p[3] >= VISIBLE_ALPHA {
                        any_visible = true;
                    }
                    for c in 0..4 {
                        lo[c] = lo[c].min(p[c]);
                        hi[c] = hi[c].max(p[c]);
                    }
                    if x + 1 < x1 {
                        max_step = max_step.max(diff(p, img.get_pixel(x + 1, y)));
                    }
                    if y + 1 < y1 {
                        max_step = max_step.max(diff(p, img.get_pixel(x, y + 1)));
                    }
                }
            }
            let range = (0..4).map(|c| hi[c] - lo[c]).max().unwrap_or(0);
            if max_step >= th.edge_step {
                busy += 1;
                continue;
            }
            if !any_visible || range <= th.flat_range {
                flat += 1;
            } else {
                smooth += 1;
            }
            // Laplacian over the interior of this (non-busy) block.
            for y in y0.max(1)..y1.min(h.saturating_sub(1)) {
                for x in x0.max(1)..x1.min(w.saturating_sub(1)) {
                    // JPEG artifacts pile up on the 8x8 grid lines: only the pixels whose
                    // neighbors are all inside the same grid cell estimate the noise.
                    if !(1..BLOCK - 1).contains(&(x % BLOCK))
                        || !(1..BLOCK - 1).contains(&(y % BLOCK))
                    {
                        continue;
                    }
                    let c = img.get_pixel(x, y);
                    if c[3] < VISIBLE_ALPHA {
                        continue;
                    }
                    let (l, r) = (img.get_pixel(x - 1, y), img.get_pixel(x + 1, y));
                    let (u, d) = (img.get_pixel(x, y - 1), img.get_pixel(x, y + 1));
                    let lap = (0..3)
                        .map(|i| {
                            (4 * i32::from(c[i])
                                - i32::from(l[i])
                                - i32::from(r[i])
                                - i32::from(u[i])
                                - i32::from(d[i]))
                            .unsigned_abs()
                        })
                        .max()
                        .unwrap_or(0);
                    lap_sum += f64::from(lap);
                    lap_n += 1;
                }
            }
        }
    }
    let blocks = u64::from(nx) * u64::from(ny);
    stats.flat_block_ratio = ratio(flat, blocks);
    stats.smooth_block_ratio = ratio(smooth, blocks);
    stats.busy_block_ratio = ratio(busy, blocks);
    stats.noise_level = if lap_n == 0 {
        0.0
    } else {
        lap_sum / lap_n as f64 / LAPLACIAN_TO_SIGMA
    };
}

/// Background / ink separation: ink ratio, two-tone ratio and stroke width.
fn tone_statistics(
    img: &RgbaImage,
    stats: &mut ImageStats,
    dominant_bin: usize,
    visible: u64,
    th: &AnalyzeThresholds,
) {
    let (w, h) = (img.width(), img.height());
    let total = u64::from(w) * u64::from(h);
    let transparent_background = stats.transparent_ratio >= 0.5;

    // Background color: the mean color of the dominant bin (unused with a transparent background).
    let background = if transparent_background {
        None
    } else {
        let (mut sum, mut n) = ([0f64; 3], 0f64);
        for p in img.pixels() {
            if p[3] < VISIBLE_ALPHA {
                continue;
            }
            let bin = (usize::from(p[0]) >> 4) << 8
                | (usize::from(p[1]) >> 4) << 4
                | (usize::from(p[2]) >> 4);
            if bin == dominant_bin {
                for (s, c) in sum.iter_mut().zip(&p.0[..3]) {
                    *s += f64::from(*c);
                }
                n += 1.0;
            }
        }
        Some([sum[0] / n, sum[1] / n, sum[2] / n])
    };

    // Ink mask: visible pixels that are not background.
    let mut ink = vec![false; (total as usize).max(1)];
    let (mut ink_n, mut ink_sum) = (0u64, [0f64; 3]);
    for (i, p) in img.pixels().enumerate() {
        let is_ink = p[3] >= VISIBLE_ALPHA
            && background.is_none_or(|bg| color_distance(p, bg) > f64::from(th.tone_distance));
        if is_ink {
            ink[i] = true;
            ink_n += 1;
            for (s, c) in ink_sum.iter_mut().zip(&p.0[..3]) {
                *s += f64::from(*c);
            }
        }
    }
    stats.ink_ratio = ratio(ink_n, total);
    if ink_n == 0 {
        // Nothing but background: it is one tone.
        stats.two_tone_ratio = 1.0;
        return;
    }
    let ink_color = [
        ink_sum[0] / ink_n as f64,
        ink_sum[1] / ink_n as f64,
        ink_sum[2] / ink_n as f64,
    ];

    // Two-tone ratio: visible pixels close to the background or to the ink color.
    let mut near = 0u64;
    for p in img.pixels() {
        if p[3] < VISIBLE_ALPHA {
            continue;
        }
        let d_ink = color_distance(p, ink_color);
        let d_bg = background.map_or(f64::MAX, |bg| color_distance(p, bg));
        if d_ink.min(d_bg) <= f64::from(th.tone_distance) {
            near += 1;
        }
    }
    stats.two_tone_ratio = ratio(near, visible);

    // Boundary: ink pixels with at least one 4-neighbor that is not ink (or the image border
    // does NOT count as a boundary: a shape cut by the canvas edge is not thin because of it).
    let at = |x: u32, y: u32| ink[(y as usize) * (w as usize) + x as usize];
    let mut boundary = 0u64;
    for y in 0..h {
        for x in 0..w {
            if !at(x, y) {
                continue;
            }
            let open = (x > 0 && !at(x - 1, y))
                || (x + 1 < w && !at(x + 1, y))
                || (y > 0 && !at(x, y - 1))
                || (y + 1 < h && !at(x, y + 1));
            if open {
                boundary += 1;
            }
        }
    }
    stats.stroke_width = (boundary > 0).then(|| (2.0 * ink_n as f64 / boundary as f64).max(1.0));
    if boundary == 0 {
        // The ink fills the canvas: not a stroke at all.
        stats.stroke_width = Some(f64::from(w.max(h)));
    }
}

/// Run-length analysis: finds the block size of nearest-neighbor enlarged pixel art.
fn pixel_block_statistics(img: &RgbaImage, stats: &mut ImageStats, th: &AnalyzeThresholds) {
    let (w, h) = (img.width() as usize, img.height() as usize);
    if w == 0 || h == 0 {
        return;
    }
    // weights[len] = pixels covered by runs of exactly `len` identical pixels.
    let mut weights = vec![0u64; w.max(h) + 1];
    let raw = img.as_raw();
    let px = |x: usize, y: usize| -> u32 {
        let i = (y * w + x) * 4;
        key(&image::Rgba([raw[i], raw[i + 1], raw[i + 2], raw[i + 3]]))
    };
    // The first and the last run of every line are cut by the edge of the canvas (a crop of an
    // enlarged sprite starts in the middle of a block), so their length says nothing about the
    // block size: they are left out.
    for y in 0..h {
        let (mut run, mut first) = (1usize, true);
        for x in 1..w {
            if px(x, y) == px(x - 1, y) {
                run += 1;
            } else {
                if !first {
                    weights[run] += run as u64;
                }
                (run, first) = (1, false);
            }
        }
    }
    for x in 0..w {
        let (mut run, mut first) = (1usize, true);
        for y in 1..h {
            if px(x, y) == px(x, y - 1) {
                run += 1;
            } else {
                if !first {
                    weights[run] += run as u64;
                }
                (run, first) = (1, false);
            }
        }
    }
    let total: u64 = weights.iter().sum();
    let max_k = (th.max_block_size as usize).min(w.min(h));
    let mut best = 1usize;
    for k in 2..=max_k {
        let multiples: u64 = weights
            .iter()
            .enumerate()
            .filter(|&(len, _)| len % k == 0)
            .map(|(_, &wgt)| wgt)
            .sum();
        if ratio(multiples, total) >= th.pixel_min_run_fraction {
            best = k;
        }
    }
    stats.block_size = best as u32;

    // How often adjacent blocks differ (adjacent pixels when there is no block structure).
    let k = best;
    let (gw, gh) = (w / k, h / k);
    if gw == 0 || gh == 0 {
        return;
    }
    let (mut changes, mut pairs) = (0u64, 0u64);
    for gy in 0..gh {
        for gx in 0..gw {
            let here = px(gx * k, gy * k);
            if gx + 1 < gw {
                pairs += 1;
                changes += u64::from(here != px((gx + 1) * k, gy * k));
            }
            if gy + 1 < gh {
                pairs += 1;
                changes += u64::from(here != px(gx * k, (gy + 1) * k));
            }
        }
    }
    stats.block_change_ratio = ratio(changes, pairs);
}

// ---------------------------------------------------------------------------------------
// Classification
// ---------------------------------------------------------------------------------------

/// Normalized margin of `value >= threshold`, in [-1, 1].
fn margin_ge(value: f64, threshold: f64, span: f64) -> f64 {
    ((value - threshold) / span).clamp(-1.0, 1.0)
}

/// Normalized margin of `value <= threshold`, in [-1, 1].
fn margin_le(value: f64, threshold: f64, span: f64) -> f64 {
    ((threshold - value) / span).clamp(-1.0, 1.0)
}

fn min_of(margins: &[f64]) -> f64 {
    margins.iter().copied().fold(1.0, f64::min)
}

struct Reasons(Vec<Reason>);

impl Reasons {
    fn add(&mut self, code: &str, message: String, values: &[(&str, f64)]) {
        self.0.push(Reason {
            code: code.to_owned(),
            message,
            values: values.iter().map(|(k, v)| ((*k).to_owned(), *v)).collect(),
        });
    }
}

fn pct(v: f64) -> f64 {
    (v * 1000.0).round() / 10.0
}

fn tenth(v: f64) -> f64 {
    (v * 10.0).round() / 10.0
}

/// Photographic evidence, each term in [-1, 1] (positive: looks like a photograph).
#[derive(Debug, Clone, Copy)]
struct Evidence {
    /// Few flat areas (drawings have large ones).
    flat: f64,
    /// Grain in the smooth areas.
    noise: f64,
    /// Many pixels that change softly between neighbors (texture, shading).
    soft: f64,
    /// Weighted mean of the three.
    photo: f64,
}

fn photo_evidence(s: &ImageStats, th: &AnalyzeThresholds) -> Evidence {
    let flat = margin_le(
        s.flat_block_ratio,
        th.photo_max_flat_blocks,
        th.photo_max_flat_blocks,
    );
    let mut noise = margin_ge(s.noise_level, th.photo_min_noise, th.photo_min_noise);
    if s.jpeg_blockiness >= th.jpeg_blockiness_min
        || s.busy_block_ratio >= th.noise_unmeasurable_busy
    {
        // JPEG compression removes grain, so a clean look proves nothing about the source; and
        // with no smooth area left there is nothing to measure.
        noise = noise.max(0.0);
    }
    let soft = margin_ge(
        s.soft_gradient_ratio,
        th.photo_min_soft_gradient,
        1.0 - th.photo_min_soft_gradient,
    );
    let (wf, wn, ws) = (
        th.evidence_weight_flat,
        th.evidence_weight_noise,
        th.evidence_weight_soft,
    );
    let mean = (wf * flat + wn * noise + ws * soft) / (wf + wn + ws);
    // An image that is nearly all edges is texture or noise, not a drawing.
    let texture = margin_ge(
        s.edge_density,
        th.photo_min_edge_density,
        1.0 - th.photo_min_edge_density,
    );
    Evidence {
        flat,
        noise,
        soft,
        photo: if texture > 0.0 {
            mean.max(texture)
        } else {
            mean
        },
    }
}

/// Position of each class in [`Scores`], in priority order.
const CLASS_ORDER: [ImageKind; 6] = [
    ImageKind::PixelArt,
    ImageKind::LineArt,
    ImageKind::Logo,
    ImageKind::FlatIllustration,
    ImageKind::Illustration,
    ImageKind::Photo,
];

/// How well the image fits each class.
///
/// The raw fit of class `i` is the smallest normalized margin of the conditions of class `i`: positive when all of
/// them hold, and larger the further from every threshold. `effective[i]` also requires that no
/// class of higher priority fits (`min(raw[i], -max(raw of the higher classes))`), which is what
/// makes "a logo is a logo even though it also meets the flat-art conditions" a clear result and a
/// borderline logo a close call.
struct Scores {
    effective: [f64; 6],
    evidence: Evidence,
}

fn pixel_fit(s: &ImageStats, th: &AnalyzeThresholds) -> f64 {
    let grid_side = f64::from(s.width.min(s.height) / s.block_size.max(1));
    let enlarged = min_of(&[
        margin_ge(
            f64::from(s.block_size),
            f64::from(th.pixel_min_block) - 0.5,
            1.5,
        ),
        margin_ge(s.block_change_ratio, th.pixel_min_block_change, 0.2),
        margin_le(
            f64::from(s.exact_colors),
            f64::from(th.pixel_max_exact_colors),
            f64::from(th.pixel_max_exact_colors),
        ),
        margin_ge(grid_side, f64::from(th.pixel_min_grid_side), 16.0),
    ]);
    let native = min_of(&[
        margin_le(
            f64::from(s.width.max(s.height)),
            f64::from(th.native_pixel_max_side),
            f64::from(th.native_pixel_max_side),
        ),
        margin_le(
            f64::from(s.exact_colors),
            f64::from(th.native_pixel_max_colors),
            f64::from(th.native_pixel_max_colors),
        ),
        margin_ge(f64::from(s.palette_colors), 1.5, 1.0),
        margin_le(f64::from(s.block_size), 1.5, 1.5),
        margin_ge(s.block_change_ratio, th.native_pixel_min_change, 0.3),
        margin_ge(s.edge_sharpness, th.native_pixel_min_sharpness, 0.1),
    ])
    .min(th.native_pixel_fit_cap);
    enlarged.max(native)
}

fn line_limit(s: &ImageStats, th: &AnalyzeThresholds) -> f64 {
    th.line_min_stroke_px
        .max(th.line_max_stroke_rel * f64::from(s.width.max(s.height)))
}

fn line_fit(s: &ImageStats, th: &AnalyzeThresholds) -> f64 {
    let Some(stroke) = s.stroke_width else {
        return -1.0;
    };
    let limit = line_limit(s, th);
    min_of(&[
        margin_ge(s.ink_ratio, th.line_min_ink, th.line_min_ink),
        margin_le(s.ink_ratio, th.line_max_ink, th.line_max_ink),
        margin_ge(s.two_tone_ratio, th.line_min_two_tone, 0.08),
        margin_le(stroke, limit, limit),
    ])
}

/// Conditions shared by logos and flat illustrations: no photographic look.
fn no_photo_margins(s: &ImageStats, th: &AnalyzeThresholds) -> [f64; 3] {
    [
        margin_le(
            s.smooth_block_ratio,
            th.photo_min_smooth_blocks,
            th.photo_min_smooth_blocks,
        ),
        margin_le(s.color_entropy, th.photo_min_entropy, th.photo_min_entropy),
        margin_le(s.noise_level, th.noisy_sigma, th.noisy_sigma),
    ]
}

fn plain_background_margin(s: &ImageStats, th: &AnalyzeThresholds) -> f64 {
    margin_ge(
        s.dominant_color_ratio,
        th.logo_min_dominant,
        th.logo_min_dominant,
    )
    .max(margin_ge(
        s.transparent_ratio,
        th.logo_min_transparent,
        th.logo_min_transparent,
    ))
}

fn logo_fit(s: &ImageStats, th: &AnalyzeThresholds) -> f64 {
    let np = no_photo_margins(s, th);
    min_of(&[
        margin_le(
            f64::from(s.palette_colors),
            f64::from(th.logo_max_palette),
            f64::from(th.logo_max_palette),
        ),
        margin_ge(
            s.flat_block_ratio,
            th.logo_min_flat_blocks,
            th.logo_min_flat_blocks,
        ),
        plain_background_margin(s, th),
        np[0],
        np[1],
        np[2],
    ])
}

fn flat_fit(s: &ImageStats, th: &AnalyzeThresholds) -> f64 {
    let np = no_photo_margins(s, th);
    min_of(&[
        margin_le(
            f64::from(s.palette_colors),
            f64::from(th.flat_max_palette),
            f64::from(th.flat_max_palette),
        ),
        margin_ge(
            s.flat_block_ratio,
            th.flat_min_flat_blocks,
            th.flat_min_flat_blocks,
        ),
        np[0],
        np[1],
        np[2],
    ])
}

fn score(s: &ImageStats, th: &AnalyzeThresholds) -> Scores {
    let evidence = photo_evidence(s, th);
    let raw = [
        pixel_fit(s, th),
        line_fit(s, th),
        logo_fit(s, th),
        flat_fit(s, th),
        -evidence.photo,
        evidence.photo,
    ];
    let mut effective = raw;
    for i in 1..raw.len() {
        let higher = raw[..i].iter().copied().fold(f64::MIN, f64::max);
        effective[i] = raw[i].min(-higher);
    }
    Scores {
        effective,
        evidence,
    }
}

/// Computes solid-background and dark-low-contrast metrics directly from the image pixels.
pub fn measure_cut_profile(
    img: &RgbaImage,
    th: &AnalyzeThresholds,
) -> (SolidBackground, LowContrastSubject) {
    let key_th = KeyThresholds {
        border_width: th.border_width,
        uniform_tolerance: th.border_uniform_tolerance,
        min_border_coverage: th.border_min_coverage,
        max_border_dispersion: th.border_max_dispersion,
    };
    let border = analyze_border(img, KeyColor::Auto, &key_th);
    let solid = SolidBackground {
        color: format!(
            "#{:02x}{:02x}{:02x}",
            border.color[0], border.color[1], border.color[2]
        ),
        border_coverage: (border.coverage * 1000.0).round() / 1000.0,
        border_dispersion: (border.dispersion * 10000.0).round() / 10000.0,
        uniform: border.uniform && !border.mostly_transparent,
    };

    let (mut visible, mut luma_sum, mut dark_n, mut near_bg_n) = (0u64, 0.0f64, 0u64, 0u64);
    for p in img.pixels() {
        if p[3] < VISIBLE_ALPHA {
            continue;
        }
        visible += 1;
        let y = (0.2126 * f64::from(p[0]) + 0.7152 * f64::from(p[1]) + 0.0722 * f64::from(p[2]))
            / 255.0;
        luma_sum += y;
        if y <= th.low_contrast_luma_ceiling {
            dark_n += 1;
            let d = color_distance_norm([p[0], p[1], p[2]], border.color);
            if d > th.low_contrast_min_dist && d <= th.low_contrast_max_dist {
                near_bg_n += 1;
            }
        }
    }
    let mean_luma = if visible == 0 {
        0.0
    } else {
        (luma_sum / visible as f64 * 1000.0).round() / 1000.0
    };
    let dark_ratio = (ratio(dark_n, visible) * 1000.0).round() / 1000.0;
    let dark_near_bg_ratio = if border.coverage >= 0.20 {
        (ratio(near_bg_n, visible) * 1000.0).round() / 1000.0
    } else {
        0.0
    };
    let low_contrast = LowContrastSubject {
        mean_luma,
        dark_ratio,
        dark_near_bg_ratio,
        detected: visible > 0
            && border.coverage >= 0.20
            && ratio(near_bg_n, visible) >= th.low_contrast_min_ratio,
    };
    (solid, low_contrast)
}

fn build_cut_hints(
    kind: ImageKind,
    candidates: &[Candidate],
    stats: &ImageStats,
    solid: &SolidBackground,
    low: &LowContrastSubject,
) -> Vec<CutHint> {
    let mut hints = Vec::new();
    let empty_or_single = stats.transparent_ratio >= 1.0
        || stats.exact_colors <= 1
        || (stats.palette_colors <= 1 && stats.exact_colors <= 2);
    if solid.uniform && !empty_or_single {
        let mut values = BTreeMap::new();
        values.insert("coverage".to_owned(), pct(solid.border_coverage));
        hints.push(CutHint {
            code: "use_key".to_owned(),
            message: format!(
                "Uniform solid background ({}, {:.1} % border coverage): `hasami cut --method key` removes it cleanly without an AI model (automatic under `--method auto`).",
                solid.color,
                pct(solid.border_coverage)
            ),
            values,
        });
    }
    if low.detected && !empty_or_single {
        let mut values = BTreeMap::new();
        values.insert("dark_near_bg_ratio".to_owned(), pct(low.dark_near_bg_ratio));
        hints.push(CutHint {
            code: "use_shadow_lift".to_owned(),
            message: format!(
                "Dark low-contrast regions near the background ({:.1} % of visible pixels): if AI cuts clip dark edges, try `hasami cut --prep shadow-lift`.",
                pct(low.dark_near_bg_ratio)
            ),
            values,
        });
    }
    let anime_like = matches!(
        kind,
        ImageKind::Illustration | ImageKind::FlatIllustration | ImageKind::LineArt
    ) || (kind == ImageKind::Uncertain
        && candidates.iter().take(2).any(|c| {
            matches!(
                c.kind,
                ImageKind::Illustration | ImageKind::FlatIllustration
            )
        }));
    if anime_like && !empty_or_single {
        hints.push(CutHint {
            code: "compare_anime_models".to_owned(),
            message: "Drawing or anime illustration: compare general and anime segmentation with `hasami cut --compare ben2-base,isnet-anime` (or add `birefnet-lite`).".to_owned(),
            values: BTreeMap::new(),
        });
    }
    hints
}

/// Detects strongly conflicting photographic vs vectorizable regions across a `grid x grid`
/// tiling of the image and overrides the verdict to `uncertain` with reason `mixed_content`.
fn detect_mixed_content(img: &RgbaImage, th: &AnalyzeThresholds, analysis: &mut Analysis) {
    let grid = th.mixed_tile_grid;
    if th.uncertain_below <= 0.0 || grid < 2 || th.mixed_disagreement_threshold >= 1.0 {
        return;
    }
    let (w, h) = (img.width(), img.height());
    if w / grid < th.mixed_min_tile_side || h / grid < th.mixed_min_tile_side {
        return;
    }
    if analysis
        .reasons
        .iter()
        .any(|r| r.code == "empty" || r.code == "single_color")
    {
        return;
    }

    let mut photo_tiles = 0usize;
    let mut drawing_tiles = 0usize;
    let mut drawing_counts: BTreeMap<ImageKind, usize> = BTreeMap::new();
    let mut min_noise = f64::INFINITY;
    let mut max_noise = f64::NEG_INFINITY;
    let mut min_busy = f64::INFINITY;
    let mut max_busy = f64::NEG_INFINITY;

    for ty in 0..grid {
        for tx in 0..grid {
            let x0 = tx * w / grid;
            let x1 = (tx + 1) * w / grid;
            let y0 = ty * h / grid;
            let y1 = (ty + 1) * h / grid;
            let tile = image::imageops::crop_imm(img, x0, y0, x1 - x0, y1 - y0).to_image();
            let tile_res = classify_with(compute_stats_with(&tile, th), th);
            if tile_res
                .reasons
                .iter()
                .any(|r| r.code == "empty" || r.code == "single_color")
                || tile_res.stats.transparent_ratio >= 0.90
                || tile_res.kind == ImageKind::Uncertain
                || tile_res.confidence < th.mixed_min_tile_confidence
            {
                continue;
            }
            min_noise = min_noise.min(tile_res.stats.noise_level);
            max_noise = max_noise.max(tile_res.stats.noise_level);
            min_busy = min_busy.min(tile_res.stats.busy_block_ratio);
            max_busy = max_busy.max(tile_res.stats.busy_block_ratio);
            if tile_res.kind == ImageKind::Photo {
                photo_tiles += 1;
            } else {
                drawing_tiles += 1;
                *drawing_counts.entry(tile_res.kind).or_default() += 1;
            }
        }
    }

    let informative = photo_tiles + drawing_tiles;
    let minority = photo_tiles.min(drawing_tiles);
    let signal_contrast = (max_noise - min_noise) >= 1.5 || (max_busy - min_busy) >= 0.5;
    if informative < 4 || minority < 2 || !signal_contrast {
        return;
    }
    let disagreement = minority as f64 / informative as f64;
    if disagreement <= th.mixed_disagreement_threshold {
        return;
    }

    let was_uncertain = analysis.kind == ImageKind::Uncertain;
    let top_drawing = drawing_counts
        .into_iter()
        .max_by_key(|&(_, count)| count)
        .map_or(ImageKind::Illustration, |(kind, _)| kind);
    analysis.kind = ImageKind::Uncertain;
    analysis.vectorizable = true;
    analysis.recommended_preset = None;
    analysis.confidence = (th.uncertain_below - 0.05).max(0.50);

    // Ensure the top two readings reflect the conflicting tile buckets (`photo` vs `top_drawing`).
    let mut ordered = Vec::new();
    let (first_kind, second_kind) = if photo_tiles >= drawing_tiles {
        (ImageKind::Photo, top_drawing)
    } else {
        (top_drawing, ImageKind::Photo)
    };
    if let Some(c) = analysis.candidates.iter().find(|c| c.kind == first_kind) {
        ordered.push(c.clone());
    }
    if let Some(c) = analysis.candidates.iter().find(|c| c.kind == second_kind) {
        ordered.push(c.clone());
    }
    for c in &analysis.candidates {
        if c.kind != first_kind && c.kind != second_kind {
            ordered.push(c.clone());
        }
    }
    analysis.candidates = ordered;

    let mut values = BTreeMap::new();
    values.insert("grid".to_owned(), f64::from(grid));
    values.insert("photo_tiles".to_owned(), photo_tiles as f64);
    values.insert("drawing_tiles".to_owned(), drawing_tiles as f64);
    values.insert("disagreement".to_owned(), pct(disagreement));
    let mixed_reason = Reason {
        code: "mixed_content".to_owned(),
        message: format!(
            "Mixed content across {grid}x{grid} tiles ({photo_tiles} photo vs {drawing_tiles} vectorizable tiles, {:.1}% disagreement): review region by region before cutting or vectorizing.",
            pct(disagreement)
        ),
        values,
    };
    if was_uncertain {
        analysis.reasons.retain(|r| r.code != "mixed_content");
        analysis.reasons.insert(0, mixed_reason);
    } else {
        analysis.reasons = vec![mixed_reason];
    }
}

/// Analyzes an image: statistics plus the verdict.
pub fn analyze(img: &RgbaImage) -> Analysis {
    analyze_with(img, &AnalyzeThresholds::default())
}

/// [`analyze`] with explicit thresholds.
pub fn analyze_with(img: &RgbaImage, th: &AnalyzeThresholds) -> Analysis {
    let mut analysis = classify_with(compute_stats_with(img, th), th);
    detect_mixed_content(img, th, &mut analysis);
    let (solid, low_contrast) = measure_cut_profile(img, th);
    analysis.cut_hints = build_cut_hints(
        analysis.kind,
        &analysis.candidates,
        &analysis.stats,
        &solid,
        &low_contrast,
    );
    analysis.solid_background = solid;
    analysis.low_contrast_subject = low_contrast;
    analysis
}

/// The decision rules, separated from the statistics so they can be tested on their own.
pub fn classify(stats: ImageStats) -> Analysis {
    classify_with(stats, &AnalyzeThresholds::default())
}

fn candidate(kind: ImageKind, score: f64) -> Candidate {
    Candidate {
        kind,
        score: (score * 1000.0).round() / 1000.0,
        vectorizable: kind.is_vectorizable(),
        recommended_preset: kind.preset(),
    }
}

/// [`classify`] with explicit thresholds.
pub fn classify_with(stats: ImageStats, th: &AnalyzeThresholds) -> Analysis {
    let s = &stats;
    let mut reasons = Reasons(Vec::new());
    let tiny = s.width.min(s.height) < th.tiny_side;

    let finish = |kind: ImageKind,
                  confidence: f64,
                  candidates: Vec<Candidate>,
                  mut reasons: Reasons,
                  stats: ImageStats| {
        if tiny {
            reasons.add(
                "tiny",
                format!(
                    "The image is very small ({}x{}), so the measurements are unreliable.",
                    stats.width, stats.height
                ),
                &[
                    ("width", f64::from(stats.width)),
                    ("height", f64::from(stats.height)),
                ],
            );
        }
        let vectorizable = match kind {
            ImageKind::Uncertain => candidates.iter().any(|c| c.vectorizable),
            other => other.is_vectorizable(),
        };
        let solid_background = SolidBackground::default();
        let low_contrast_subject = LowContrastSubject::default();
        let cut_hints = build_cut_hints(
            kind,
            &candidates,
            &stats,
            &solid_background,
            &low_contrast_subject,
        );
        Analysis {
            kind,
            vectorizable,
            confidence: if tiny {
                confidence.min(th.tiny_max_confidence)
            } else {
                confidence
            },
            recommended_preset: kind.preset(),
            candidates,
            reasons: reasons.0,
            solid_background,
            low_contrast_subject,
            cut_hints,
            stats,
        }
    };

    // --- Degenerate inputs ------------------------------------------------------------------
    if s.width == 0 || s.height == 0 || s.transparent_ratio >= 1.0 || s.exact_colors == 0 {
        reasons.add("empty", "The image has no visible pixels.".to_owned(), &[]);
        let mut a = finish(ImageKind::Photo, 0.5, Vec::new(), reasons, stats);
        a.confidence = 0.5;
        return a;
    }
    if s.palette_colors <= 1 && s.exact_colors <= 2 {
        reasons.add(
            "single_color",
            "The image is a single flat color.".to_owned(),
            &[("exact_colors", f64::from(s.exact_colors))],
        );
        return finish(ImageKind::Logo, 0.6, Vec::new(), reasons, stats);
    }

    // --- Scores -----------------------------------------------------------------------------
    let scores = score(s, th);
    let mut order: Vec<usize> = (0..CLASS_ORDER.len()).collect();
    order.sort_by(|&a, &b| {
        scores.effective[b]
            .total_cmp(&scores.effective[a])
            .then(a.cmp(&b))
    });
    let (first, second) = (order[0], order[1]);
    let gap = scores.effective[first] - scores.effective[second];
    let mut confidence = 0.5 + 0.5 * (gap / th.confidence_full_gap).clamp(0.0, 1.0);
    if tiny {
        confidence = confidence.min(th.tiny_max_confidence);
    }
    let candidates: Vec<Candidate> = order
        .iter()
        .map(|&i| candidate(CLASS_ORDER[i], scores.effective[i]))
        .collect();
    let ev = scores.evidence;
    let pair = (CLASS_ORDER[first], CLASS_ORDER[second]);
    let photo_vs_drawing = matches!(
        pair,
        (ImageKind::Photo, ImageKind::Illustration) | (ImageKind::Illustration, ImageKind::Photo)
    );
    // Clean, well-lit, or JPEG-smoothed photographs overlap with painterly illustrations when
    // grain is below `photo_min_noise`, flat blocks stay below `clean_ambiguous_max_flat`, and
    // continuous gradients are neither minimal nor near-100%-ramp with zero flat blocks. Return
    // honest `uncertain` instead of forcing a confident guess on insufficient evidence.
    let extreme_pure_photo_ramp = s.flat_block_ratio <= 0.02 && s.soft_gradient_ratio >= 0.85;
    let clean_photo_ambiguous = !tiny
        && photo_vs_drawing
        && s.noise_level < th.photo_min_noise
        && s.edge_density < th.photo_min_edge_density
        && s.flat_block_ratio < th.clean_ambiguous_max_flat
        && s.soft_gradient_ratio >= th.clean_ambiguous_min_soft
        && !extreme_pure_photo_ramp;

    // --- No clear winner --------------------------------------------------------------------
    if scores.effective[first] < 0.0 || confidence < th.uncertain_below || clean_photo_ambiguous {
        if clean_photo_ambiguous && confidence >= th.uncertain_below {
            confidence = (th.uncertain_below - 0.01).max(0.5);
        }
        if photo_vs_drawing {
            reasons.add(
                "mixed_signals",
                format!(
                    "Mixed signals ({:.1}% flat areas, noise {:.1}, {:.1}% soft gradients): some are typical of photographs and some of drawings.",
                    pct(s.flat_block_ratio),
                    s.noise_level,
                    pct(s.soft_gradient_ratio)
                ),
                &[
                    ("flat_block_ratio", pct(s.flat_block_ratio)),
                    ("noise_level", tenth(s.noise_level)),
                    ("soft_gradient_ratio", pct(s.soft_gradient_ratio)),
                    ("jpeg_blockiness", (s.jpeg_blockiness * 100.0).round() / 100.0),
                ],
            );
        } else {
            reasons.add(
                "close_call",
                format!(
                    "The image fits two kinds almost equally well (scores {:.2} and {:.2}).",
                    scores.effective[first], scores.effective[second]
                ),
                &[
                    ("first_score", scores.effective[first]),
                    ("second_score", scores.effective[second]),
                ],
            );
        }
        return finish(ImageKind::Uncertain, confidence, candidates, reasons, stats);
    }

    // --- A winner: say why ------------------------------------------------------------------
    let kind = CLASS_ORDER[first];
    match kind {
        ImageKind::PixelArt => {
            if s.block_size >= th.pixel_min_block {
                reasons.add(
                    "pixel_blocks",
                    format!(
                        "The image is made of {0}x{0} blocks of a single color ({1} colors): nearest-neighbor enlarged pixel art.",
                        s.block_size, s.exact_colors
                    ),
                    &[
                        ("block_size", f64::from(s.block_size)),
                        ("exact_colors", f64::from(s.exact_colors)),
                    ],
                );
            } else {
                reasons.add(
                    "native_pixel_art",
                    format!(
                        "A small image ({}x{}) with only {} exact colors and hard, unblurred edges: native-resolution pixel art.",
                        s.width, s.height, s.exact_colors
                    ),
                    &[
                        ("width", f64::from(s.width)),
                        ("height", f64::from(s.height)),
                        ("exact_colors", f64::from(s.exact_colors)),
                        ("edge_sharpness", pct(s.edge_sharpness)),
                    ],
                );
            }
        }
        ImageKind::LineArt => {
            reasons.add(
                "thin_strokes",
                format!(
                    "One ink color on a plain background, covering {:.1}% of the canvas with thin strokes (about {:.1} px wide).",
                    pct(s.ink_ratio),
                    s.stroke_width.unwrap_or(0.0)
                ),
                &[
                    ("ink_ratio", pct(s.ink_ratio)),
                    ("stroke_width", tenth(s.stroke_width.unwrap_or(0.0))),
                ],
            );
        }
        ImageKind::Logo => {
            reasons.add(
                "few_flat_colors",
                format!(
                    "Only {} significant flat colors; {:.1}% of the image is perfectly flat.",
                    s.palette_colors,
                    pct(s.flat_block_ratio)
                ),
                &[
                    ("palette_colors", f64::from(s.palette_colors)),
                    ("flat_block_ratio", pct(s.flat_block_ratio)),
                ],
            );
            reasons.add(
                "plain_background",
                format!(
                    "A plain background ({:.1}% in one color, {:.1}% transparent) around compact shapes.",
                    pct(s.dominant_color_ratio),
                    pct(s.transparent_ratio)
                ),
                &[
                    ("dominant_color_ratio", pct(s.dominant_color_ratio)),
                    ("transparent_ratio", pct(s.transparent_ratio)),
                ],
            );
        }
        ImageKind::FlatIllustration => {
            reasons.add(
                "flat_areas",
                format!(
                    "{} flat colors fill the canvas ({:.1}% of it is perfectly flat).",
                    s.palette_colors,
                    pct(s.flat_block_ratio)
                ),
                &[
                    ("palette_colors", f64::from(s.palette_colors)),
                    ("flat_block_ratio", pct(s.flat_block_ratio)),
                ],
            );
        }
        ImageKind::Illustration => {
            reasons.add(
                "illustration_regions",
                format!(
                    "Defined regions: {:.1}% flat areas, little grain (noise {:.1}) and {:.1}% soft gradients, the profile of a drawing or a digital painting.",
                    pct(s.flat_block_ratio),
                    s.noise_level,
                    pct(s.soft_gradient_ratio)
                ),
                &[
                    ("flat_block_ratio", pct(s.flat_block_ratio)),
                    ("noise_level", tenth(s.noise_level)),
                    ("soft_gradient_ratio", pct(s.soft_gradient_ratio)),
                ],
            );
            reasons.add(
                "illustration_heavy_svg",
                format!(
                    "Tracing keeps the shading as flat color layers, so the SVG will be large; {ILLUSTRATION_COLORS_MIN} to {ILLUSTRATION_COLORS_MAX} colors work best."
                ),
                &[
                    ("min_colors", f64::from(ILLUSTRATION_COLORS_MIN)),
                    ("max_colors", f64::from(ILLUSTRATION_COLORS_MAX)),
                ],
            );
        }
        ImageKind::Photo => {
            if ev.flat > 0.0 {
                reasons.add(
                    "no_flat_areas",
                    format!(
                        "Only {:.1}% of the image is flat color; drawings usually have large flat areas.",
                        pct(s.flat_block_ratio)
                    ),
                    &[("flat_block_ratio", pct(s.flat_block_ratio))],
                );
            }
            if ev.soft > 0.0 {
                reasons.add(
                    "soft_gradients",
                    format!(
                        "{:.1}% of the pixels change softly from one neighbor to the next (texture or shading).",
                        pct(s.soft_gradient_ratio)
                    ),
                    &[("soft_gradient_ratio", pct(s.soft_gradient_ratio))],
                );
            }
            if ev.noise > 0.0 {
                reasons.add(
                    "noise",
                    format!(
                        "Fine noise or grain is present (estimated sigma {:.1} levels).",
                        s.noise_level
                    ),
                    &[("noise_level", tenth(s.noise_level))],
                );
            }
            reasons.add(
                "photo_not_vectorizable",
                "Tracing this kind of image gives a huge SVG that looks worse than the original; a raster format (WebP or AVIF) is the better output.".to_owned(),
                &[],
            );
        }
        ImageKind::Uncertain => unreachable!("handled above"),
    }
    finish(kind, confidence, candidates, reasons, stats)
}

#[cfg(test)]
mod tests {
    use image::Rgba;

    use super::*;

    const WHITE: Rgba<u8> = Rgba([255, 255, 255, 255]);
    const BLACK: Rgba<u8> = Rgba([0, 0, 0, 255]);

    /// Small deterministic generator so the fixtures are reproducible.
    struct Rng(u64);

    impl Rng {
        fn next(&mut self) -> u32 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            (self.0 >> 32) as u32
        }
    }

    fn solid(w: u32, h: u32, color: Rgba<u8>) -> RgbaImage {
        RgbaImage::from_pixel(w, h, color)
    }

    /// Anti-aliased coverage (4x4 supersampling) of a shape given as a predicate on
    /// continuous coordinates.
    fn paint(img: &mut RgbaImage, color: Rgba<u8>, inside: impl Fn(f64, f64) -> bool) {
        for y in 0..img.height() {
            for x in 0..img.width() {
                let mut hits = 0;
                for sy in 0..4 {
                    for sx in 0..4 {
                        let (fx, fy) = (
                            f64::from(x) + (f64::from(sx) + 0.5) / 4.0,
                            f64::from(y) + (f64::from(sy) + 0.5) / 4.0,
                        );
                        hits += u32::from(inside(fx, fy));
                    }
                }
                if hits == 0 {
                    continue;
                }
                let a = f64::from(hits) / 16.0;
                let p = img.get_pixel_mut(x, y);
                // Blend over what is there (also valid for transparent backgrounds).
                let (pa, ca) = (f64::from(p[3]) / 255.0, a);
                let out_a = ca + pa * (1.0 - ca);
                for c in 0..3 {
                    let v = (f64::from(color[c]) * ca + f64::from(p[c]) * pa * (1.0 - ca))
                        / out_a.max(1e-9);
                    p[c] = v.round() as u8;
                }
                p[3] = (out_a * 255.0).round() as u8;
            }
        }
    }

    fn flat_logo(size: u32, background: Rgba<u8>) -> RgbaImage {
        let mut img = solid(size, size, background);
        let s = f64::from(size);
        paint(&mut img, Rgba([220, 40, 40, 255]), |x, y| {
            let (dx, dy) = (x - 0.35 * s, y - 0.4 * s);
            dx * dx + dy * dy < (0.22 * s).powi(2)
        });
        paint(&mut img, Rgba([30, 90, 200, 255]), |x, y| {
            x > 0.45 * s && x < 0.85 * s && y > 0.5 * s && y < 0.8 * s
        });
        paint(&mut img, Rgba([250, 200, 30, 255]), |x, y| {
            // Triangle.
            y > 0.12 * s && y < 0.4 * s && (x - 0.7 * s).abs() < (y - 0.12 * s) * 0.6
        });
        img
    }

    fn noise(w: u32, h: u32, seed: u64) -> RgbaImage {
        let mut rng = Rng(seed);
        RgbaImage::from_fn(w, h, |_, _| {
            let v = rng.next();
            Rgba([v as u8, (v >> 8) as u8, (v >> 16) as u8, 255])
        })
    }

    fn gradient(w: u32, h: u32) -> RgbaImage {
        RgbaImage::from_fn(w, h, |x, y| {
            Rgba([
                (x * 255 / w.max(1)) as u8,
                (y * 255 / h.max(1)) as u8,
                ((x + y) * 255 / (w + h).max(1)) as u8,
                255,
            ])
        })
    }

    /// A 16x16 sprite with a few colors, enlarged with nearest-neighbor.
    fn sprite(scale: u32) -> RgbaImage {
        let palette = [
            Rgba([0, 0, 0, 255]),
            Rgba([255, 255, 255, 255]),
            Rgba([200, 30, 30, 255]),
            Rgba([40, 160, 70, 255]),
            Rgba([60, 60, 220, 255]),
        ];
        let mut rng = Rng(7);
        let mut small = RgbaImage::from_pixel(16, 16, palette[1]);
        for y in 0..16 {
            for x in 0..8 {
                if !rng.next().is_multiple_of(3) {
                    let c = palette[(rng.next() % 5) as usize];
                    small.put_pixel(x, y, c);
                    small.put_pixel(15 - x, y, c); // symmetric, sprite-like
                }
            }
        }
        image::imageops::resize(&small, 16 * scale, 16 * scale, image::imageops::Nearest)
    }

    /// Thin dark strokes on white: a diagonal, a circle outline and a horizontal rule.
    fn line_art(size: u32) -> RgbaImage {
        let mut img = solid(size, size, WHITE);
        let s = f64::from(size);
        paint(&mut img, BLACK, |x, y| ((x - y) - 0.1 * s).abs() < 1.2);
        paint(&mut img, BLACK, |x, y| {
            let r = ((x - 0.5 * s).powi(2) + (y - 0.5 * s).powi(2)).sqrt();
            (r - 0.3 * s).abs() < 1.2
        });
        paint(&mut img, BLACK, |x, y| {
            (y - 0.9 * s).abs() < 1.0 && x > 0.1 * s && x < 0.9 * s
        });
        img
    }

    fn kind_of(img: &RgbaImage) -> Analysis {
        analyze(img)
    }

    #[test]
    fn flat_shapes_are_logo_or_flat_illustration() {
        for background in [WHITE, Rgba([0, 0, 0, 0])] {
            let a = kind_of(&flat_logo(512, background));
            assert!(
                matches!(a.kind, ImageKind::Logo | ImageKind::FlatIllustration),
                "{:?} {:#?}",
                a.kind,
                a.stats
            );
            assert!(a.vectorizable);
            assert!(a.recommended_preset.is_some());
            assert!((0.5..=1.0).contains(&a.confidence));
            assert!(!a.reasons.is_empty());
        }
    }

    #[test]
    fn flat_logo_on_transparent_background_reports_alpha() {
        let a = kind_of(&flat_logo(512, Rgba([0, 0, 0, 0])));
        assert!(a.stats.has_alpha);
        assert!(a.stats.transparent_ratio > 0.3);
        assert_eq!(a.kind, ImageKind::Logo);
    }

    #[test]
    fn mildly_noisy_flat_logo_is_still_a_logo() {
        // JPEG-like jitter of +-2 levels on top of the flat logo.
        let mut img = flat_logo(512, WHITE);
        let mut rng = Rng(99);
        for p in img.pixels_mut() {
            for c in 0..3 {
                let j = (rng.next() % 5) as i32 - 2;
                p[c] = (i32::from(p[c]) + j).clamp(0, 255) as u8;
            }
        }
        let a = kind_of(&img);
        assert!(
            matches!(a.kind, ImageKind::Logo | ImageKind::FlatIllustration),
            "{:?} {:#?}",
            a.kind,
            a.stats
        );
    }

    #[test]
    fn rectangles_with_round_dimensions_are_not_pixel_art() {
        // Every run is a multiple of 10: the block test alone would say "10x10 pixels".
        let mut img = solid(400, 400, WHITE);
        for y in 100..300 {
            for x in 50..250 {
                img.put_pixel(x, y, Rgba([200, 30, 30, 255]));
            }
        }
        for y in 200..350 {
            for x in 200..350 {
                img.put_pixel(x, y, Rgba([30, 30, 200, 255]));
            }
        }
        let a = kind_of(&img);
        assert_ne!(a.kind, ImageKind::PixelArt, "{:#?}", a.stats);
        assert!(a.vectorizable);
    }

    #[test]
    fn noise_is_a_photo() {
        let a = kind_of(&noise(256, 256, 1));
        assert_eq!(a.kind, ImageKind::Photo);
        assert!(!a.vectorizable);
        assert_eq!(a.recommended_preset, None);
        assert!(a.reasons.iter().any(|r| r.code == "photo_not_vectorizable"));
    }

    #[test]
    fn smooth_gradients_are_a_photo() {
        // A pure ramp is neither a photograph nor a drawing: it must not come out as a confident
        // vectorizable class.
        let a = kind_of(&gradient(256, 256));
        assert!(
            matches!(a.kind, ImageKind::Photo | ImageKind::Uncertain),
            "{:?} {:#?} {:#?}",
            a.kind,
            a.candidates,
            a.stats
        );
    }

    #[test]
    fn gradient_with_light_noise_is_a_photo() {
        let mut img = gradient(256, 256);
        let mut rng = Rng(5);
        for p in img.pixels_mut() {
            for c in 0..3 {
                let j = (rng.next() % 9) as i32 - 4;
                p[c] = (i32::from(p[c]) + j).clamp(0, 255) as u8;
            }
        }
        assert_eq!(kind_of(&img).kind, ImageKind::Photo);
    }

    #[test]
    fn enlarged_sprite_is_pixel_art() {
        for scale in [4, 8, 16] {
            let a = kind_of(&sprite(scale));
            assert_eq!(a.kind, ImageKind::PixelArt, "scale {scale}: {:#?}", a.stats);
            assert!(a.stats.block_size >= scale.min(4));
            assert_eq!(a.recommended_preset, Some(VectorizePreset::PixelArt));
        }
    }

    #[test]
    fn native_resolution_sprite_is_pixel_art() {
        let a = kind_of(&sprite(1));
        assert_eq!(a.kind, ImageKind::PixelArt, "{:#?}", a.stats);
        assert!(a.reasons.iter().any(|r| r.code == "native_pixel_art"));
    }

    #[test]
    fn thin_black_lines_are_line_art() {
        for size in [512, 1024] {
            let a = kind_of(&line_art(size));
            assert_eq!(a.kind, ImageKind::LineArt, "size {size}: {:#?}", a.stats);
            assert!(a.vectorizable);
            assert_eq!(a.recommended_preset, Some(VectorizePreset::LineArt));
        }
    }

    #[test]
    fn thick_black_shapes_are_not_line_art() {
        let mut img = solid(512, 512, WHITE);
        paint(&mut img, BLACK, |x, y| {
            let r = ((x - 256.0).powi(2) + (y - 256.0).powi(2)).sqrt();
            r < 150.0
        });
        let a = kind_of(&img);
        assert_ne!(a.kind, ImageKind::LineArt, "{:#?}", a.stats);
        assert!(a.vectorizable);
    }

    #[test]
    fn single_color_image_does_not_panic() {
        let a = kind_of(&solid(64, 64, Rgba([10, 120, 200, 255])));
        assert_eq!(a.kind, ImageKind::Logo);
        assert!(a.reasons.iter().any(|r| r.code == "single_color"));
        assert_eq!(a.stats.palette_colors, 1);
        assert!((a.stats.dominant_color_ratio - 1.0).abs() < 1e-9);
    }

    #[test]
    fn tiny_and_empty_images_do_not_panic() {
        for (w, h) in [
            (0, 0),
            (0, 5),
            (5, 0),
            (1, 1),
            (2, 3),
            (1, 100),
            (100, 1),
            (7, 7),
        ] {
            let img =
                RgbaImage::from_fn(w, h, |x, y| Rgba([(x * 40) as u8, (y * 40) as u8, 9, 255]));
            let a = analyze(&img);
            assert!((0.0..=1.0).contains(&a.confidence), "{w}x{h}");
            assert_eq!(a.stats.width, w);
            assert_eq!(a.stats.height, h);
        }
        let a = analyze(&solid(1, 1, BLACK));
        assert!(a.reasons.iter().any(|r| r.code == "tiny"));
        assert!(a.confidence <= 0.55);
    }

    #[test]
    fn fully_transparent_image_is_reported_empty() {
        let a = kind_of(&solid(32, 32, Rgba([0, 0, 0, 0])));
        assert!(a.reasons.iter().any(|r| r.code == "empty"));
        assert!(!a.vectorizable);
        assert!(a.stats.has_alpha);
        assert!((a.stats.transparent_ratio - 1.0).abs() < 1e-9);
    }

    #[test]
    fn statistics_are_consistent() {
        let a = kind_of(&flat_logo(256, WHITE));
        let s = &a.stats;
        assert_eq!((s.width, s.height), (256, 256));
        assert!(!s.has_alpha);
        assert!(s.palette_colors >= 4); // white + three shapes
        assert!(s.exact_colors > s.palette_colors); // anti-aliasing adds exact colors
        assert!(
            s.color_entropy > 0.0
                && s.color_entropy < AnalyzeThresholds::default().photo_min_entropy
        );
        assert!(s.dominant_color_ratio > 0.4);
        for ratio in [
            s.edge_density,
            s.edge_sharpness,
            s.flat_block_ratio,
            s.smooth_block_ratio,
            s.busy_block_ratio,
        ] {
            assert!((0.0..=1.0).contains(&ratio));
        }
        let blocks = s.flat_block_ratio + s.smooth_block_ratio + s.busy_block_ratio;
        assert!((blocks - 1.0).abs() < 1e-9);
    }

    #[test]
    fn exact_color_counter_saturates() {
        // 256x256 distinct colors (> 65535 once the blue channel varies too).
        let img = RgbaImage::from_fn(512, 512, |x, y| {
            let n = y * 512 + x;
            Rgba([(n >> 10) as u8, (n >> 5) as u8, n as u8, 255])
        });
        let s = compute_stats(&img);
        assert!(s.exact_colors as usize <= EXACT_COLOR_CAP);
    }

    #[test]
    fn analysis_serializes_with_english_keys() {
        let a = kind_of(&flat_logo(128, WHITE));
        let v = serde_json::to_value(&a).unwrap();
        for k in [
            "kind",
            "vectorizable",
            "confidence",
            "recommended_preset",
            "reasons",
            "stats",
        ] {
            assert!(v.get(k).is_some(), "missing {k}");
        }
        assert!(v["stats"].get("palette_colors").is_some());
        assert!(v["reasons"][0].get("code").is_some());
        let kind = v["kind"].as_str().unwrap();
        assert!(["logo", "flat_illustration"].contains(&kind));
        let back: Analysis = serde_json::from_value(v).unwrap();
        assert_eq!(back.kind, a.kind);
    }

    #[test]
    fn emitted_reason_codes_are_declared() {
        let images = [
            flat_logo(256, WHITE),
            noise(128, 128, 3),
            gradient(128, 128),
            sprite(1),
            sprite(8),
            line_art(512),
            solid(32, 32, BLACK),
            solid(32, 32, Rgba([0, 0, 0, 0])),
            solid(1, 1, WHITE),
        ];
        for img in &images {
            for reason in analyze(img).reasons {
                assert!(
                    REASON_CODES.contains(&reason.code.as_str()),
                    "undeclared reason code {}",
                    reason.code
                );
                assert!(!reason.message.is_empty());
            }
        }
    }

    #[test]
    fn photo_has_no_recommended_preset() {
        assert_eq!(ImageKind::Photo.preset(), None);
        for k in [
            ImageKind::Logo,
            ImageKind::FlatIllustration,
            ImageKind::LineArt,
            ImageKind::PixelArt,
        ] {
            assert!(k.preset().is_some());
        }
    }

    #[test]
    fn thresholds_come_from_one_struct_and_can_be_overridden() {
        // A partial JSON keeps every other default.
        let th: AnalyzeThresholds = serde_json::from_str(r#"{ "logo_max_palette": 3 }"#).unwrap();
        assert_eq!(th.logo_max_palette, 3);
        assert_eq!(
            th.flat_max_palette,
            AnalyzeThresholds::default().flat_max_palette
        );

        // The override changes the verdict: a 4-color logo is no longer a logo.
        let img = flat_logo(256, WHITE);
        assert_eq!(analyze(&img).kind, ImageKind::Logo);
        assert_ne!(analyze_with(&img, &th).kind, ImageKind::Logo);

        // Unknown names are a mistake worth reporting, not ignoring.
        assert!(serde_json::from_str::<AnalyzeThresholds>(r#"{ "logo_max_palete": 3 }"#).is_err());
    }

    /// Round trip through JPEG at `quality`, the way a re-saved file would look.
    fn jpeg(img: &RgbaImage, quality: u8) -> RgbaImage {
        let rgb = image::DynamicImage::ImageRgba8(img.clone()).to_rgb8();
        let mut bytes = Vec::new();
        image::codecs::jpeg::JpegEncoder::new_with_quality(&mut bytes, quality)
            .encode_image(&rgb)
            .unwrap();
        image::load_from_memory_with_format(&bytes, image::ImageFormat::Jpeg)
            .unwrap()
            .to_rgba8()
    }

    #[test]
    fn gradient_distribution_tells_edges_from_soft_ramps() {
        // Steep enough that neighbors differ by more than the noise floor.
        let ramp = compute_stats(&gradient(48, 48));
        let logo = compute_stats(&flat_logo(256, WHITE));
        assert!(
            ramp.soft_gradient_ratio > 0.5,
            "{}",
            ramp.soft_gradient_ratio
        );
        assert!(
            logo.soft_gradient_ratio < 0.05,
            "{}",
            logo.soft_gradient_ratio
        );
    }

    #[test]
    fn jpeg_blocking_is_detected_and_does_not_count_as_grain() {
        let clean = flat_logo(256, WHITE);
        let before = compute_stats(&clean);
        assert!(before.jpeg_blockiness < 1.1, "{}", before.jpeg_blockiness);
        for quality in [60, 80, 95] {
            let after = compute_stats(&jpeg(&clean, quality));
            // The artifacts sit on the 8x8 grid and around edges: the noise estimate that feeds
            // the photo decision stays at JPEG level, far below the grain limit.
            assert!(
                after.noise_level < AnalyzeThresholds::default().noisy_sigma / 2.0,
                "q{quality}: {}",
                after.noise_level
            );
        }
        // Real grain is still measured.
        let mut grainy = clean.clone();
        let mut rng = Rng(11);
        for p in grainy.pixels_mut() {
            for c in 0..3 {
                let j = (rng.next() % 17) as i32 - 8;
                p[c] = (i32::from(p[c]) + j).clamp(0, 255) as u8;
            }
        }
        assert!(compute_stats(&grainy).noise_level > 3.0);
    }

    #[test]
    fn solid_background_and_low_contrast_subject_emit_cut_hints() {
        // Dark red subject on uniform black background: both `solid_background.uniform` and
        // `low_contrast_subject.detected` trigger, producing `use_key` and `use_shadow_lift`.
        let mut dark_on_black = solid(128, 128, BLACK);
        for y in 24..104 {
            for x in 24..104 {
                dark_on_black.put_pixel(x, y, Rgba([45, 5, 5, 255]));
            }
        }
        let a = analyze(&dark_on_black);
        assert!(a.solid_background.uniform);
        assert_eq!(a.solid_background.color, "#000000");
        assert!(a.solid_background.border_coverage > 0.99);
        assert!(a.low_contrast_subject.detected);
        assert!(a.low_contrast_subject.dark_near_bg_ratio > 0.25);
        assert!(a.cut_hints.iter().any(|h| h.code == "use_key"));
        assert!(a.cut_hints.iter().any(|h| h.code == "use_shadow_lift"));

        // High-contrast white subject on black is NOT low contrast.
        let mut white_on_black = solid(128, 128, BLACK);
        for y in 24..104 {
            for x in 24..104 {
                white_on_black.put_pixel(x, y, WHITE);
            }
        }
        let b = analyze(&white_on_black);
        assert!(b.solid_background.uniform);
        assert!(!b.low_contrast_subject.detected);
        assert!(b.cut_hints.iter().any(|h| h.code == "use_key"));
        assert!(!b.cut_hints.iter().any(|h| h.code == "use_shadow_lift"));

        // Gradient is neither uniform solid background nor low contrast.
        let g = analyze(&gradient(128, 128));
        assert!(!g.solid_background.uniform);
        assert!(!g.low_contrast_subject.detected);

        // Illustration/anime scene (> logo_max_palette colors, flat+shaded regions) suggests
        // comparing general vs anime models.
        let palette: [[u8; 3]; 12] = [
            [235, 220, 190],
            [120, 170, 210],
            [60, 120, 80],
            [200, 90, 60],
            [250, 200, 70],
            [90, 60, 120],
            [40, 40, 50],
            [170, 200, 120],
            [220, 140, 160],
            [70, 150, 170],
            [150, 100, 60],
            [30, 80, 140],
        ];
        let illus = RgbaImage::from_fn(256, 256, |x, y| {
            let idx = ((x / 64) * 3 + (y / 64)) as usize % palette.len();
            let c = palette[idx];
            Rgba([c[0], c[1], c[2], 255])
        });
        let c = analyze(&illus);
        assert_eq!(c.kind, ImageKind::FlatIllustration);
        assert!(c.cut_hints.iter().any(|h| h.code == "compare_anime_models"));
    }

    #[test]
    fn clean_low_noise_photo_vs_illustration_overlap_is_honestly_uncertain() {
        // Simulated clean / denoised studio photo with smooth bokeh (14% flat blocks, low noise
        // 0.5, 65% soft gradients) must return `uncertain` with photo & illustration candidates,
        // instead of forcing `illustration` at high confidence.
        let base = compute_stats(&gradient(256, 256));
        let clean_bokeh_photo = ImageStats {
            flat_block_ratio: 0.14,
            smooth_block_ratio: 0.80,
            busy_block_ratio: 0.06,
            soft_gradient_ratio: 0.65,
            noise_level: 0.5,
            edge_density: 0.04,
            jpeg_blockiness: 1.0,
            ..base.clone()
        };
        let a = classify(clean_bokeh_photo);
        assert_eq!(a.kind, ImageKind::Uncertain);
        assert!(a.confidence < AnalyzeThresholds::default().uncertain_below);
        assert!(a.reasons.iter().any(|r| r.code == "mixed_signals"));
        let top2: Vec<ImageKind> = a.candidates.iter().take(2).map(|c| c.kind).collect();
        assert!(top2.contains(&ImageKind::Photo));
        assert!(top2.contains(&ImageKind::Illustration));

        // Clear flat-block drawing (55% flat, 18% soft) must remain `illustration`.
        let clear_cel_art = ImageStats {
            flat_block_ratio: 0.55,
            smooth_block_ratio: 0.30,
            busy_block_ratio: 0.15,
            soft_gradient_ratio: 0.18,
            noise_level: 0.4,
            edge_density: 0.03,
            jpeg_blockiness: 1.0,
            ..base
        };
        assert_eq!(classify(clear_cel_art).kind, ImageKind::Illustration);
    }

    #[test]
    fn half_photo_half_flat_drawing_is_uncertain_mixed_content() {
        // Left half: smooth photograph-like gradient with noise; right half: flat logo drawing.
        let (w, h) = (384, 384);
        let mut mixed = solid(w, h, WHITE);
        let mut rng = Rng(42);
        for y in 0..h {
            for x in 0..(w / 2) {
                let fx = f64::from(x) / f64::from(w);
                let fy = f64::from(y) / f64::from(h);
                let n = (rng.next() % 17) as i32 - 8;
                let r = ((128.0 + 90.0 * (fx * 9.0).sin()) as i32 + n).clamp(0, 255) as u8;
                let g = ((128.0 + 90.0 * (fy * 11.0).cos()) as i32 + n).clamp(0, 255) as u8;
                let b = ((128.0 + 90.0 * ((fx + fy) * 7.0).sin()) as i32 + n).clamp(0, 255) as u8;
                mixed.put_pixel(x, y, Rgba([r, g, b, 255]));
            }
        }
        // Paint crisp multi-color flat shapes on the right half (like a vector/flat drawing).
        let flat_palette = [
            Rgba([220, 40, 40, 255]),
            Rgba([30, 90, 200, 255]),
            Rgba([250, 200, 30, 255]),
            Rgba([50, 150, 90, 255]),
            Rgba([140, 70, 180, 255]),
        ];
        for y in 0..h {
            for x in (w / 2)..w {
                let band = ((x - w / 2) / 37 + (y / 53) * 2) as usize % flat_palette.len();
                mixed.put_pixel(x, y, flat_palette[band]);
            }
        }
        paint(&mut mixed, Rgba([220, 40, 40, 255]), |x, y| {
            (x - 288.0).powi(2) + (y - 120.0).powi(2) < 42.0 * 42.0
        });

        let a = analyze(&mixed);
        assert_eq!(a.kind, ImageKind::Uncertain, "{:#?}", a.reasons);
        assert!(a.vectorizable);
        assert!(a.reasons.iter().any(|r| r.code == "mixed_content"));
        let msg = a
            .reasons
            .iter()
            .find(|r| r.code == "mixed_content")
            .unwrap()
            .message
            .to_ascii_lowercase();
        assert!(msg.contains("mixed content"), "{msg}");
        assert!(msg.contains("region by region"), "{msg}");

        // Setting the disagreement threshold above 100% disables the mixed-content override cleanly.
        let no_mixed = AnalyzeThresholds {
            mixed_disagreement_threshold: 1.0,
            ..AnalyzeThresholds::default()
        };
        let without_override = analyze_with(&mixed, &no_mixed);
        assert!(
            !without_override
                .reasons
                .iter()
                .any(|r| r.code == "mixed_content")
        );
        assert_ne!(without_override.kind, ImageKind::Uncertain);
    }
}
