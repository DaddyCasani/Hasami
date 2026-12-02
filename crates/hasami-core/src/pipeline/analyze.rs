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

use super::vectorize::VectorizePreset;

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
/// The quantization error is measured on at most this many visible pixels.
const QUANT_SAMPLES: usize = 160_000;
/// PSNR reported when the reduced palette reproduces the sample exactly.
pub const QUANT_PSNR_CAP: f64 = 60.0;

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
    /// Number of colors of the palette the quantization-error measure reconstructs the image with.
    pub quant_colors: u32,

    // --- Photo signals (any of them makes the image a photo) ----------------------------
    /// Share of smooth (gradient or texture) blocks.
    pub photo_min_smooth_blocks: f64,
    /// Palette colors above which the image counts as photographic.
    pub photo_min_palette: u32,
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

    // --- Line art -------------------------------------------------------------------------
    pub line_min_two_tone: f64,
    pub line_max_ink: f64,
    pub line_min_stroke_px: f64,
    pub line_max_stroke_rel: f64,

    // --- Logo and flat illustration -------------------------------------------------------
    pub logo_max_palette: u32,
    pub logo_min_flat_blocks: f64,
    pub logo_min_dominant: f64,
    pub logo_min_transparent: f64,
    pub flat_max_palette: u32,
    pub flat_min_flat_blocks: f64,

    // --- Degenerate inputs ----------------------------------------------------------------
    /// Images with a side shorter than this are too small for the statistics to mean much.
    pub tiny_side: u32,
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
            quant_colors: 32,
            photo_min_smooth_blocks: 0.20,
            photo_min_palette: 48,
            photo_min_entropy: 6.5,
            noisy_sigma: 2.5,
            pixel_max_exact_colors: 256,
            pixel_min_block: 2,
            pixel_min_block_change: 0.08,
            pixel_min_grid_side: 12,
            native_pixel_max_side: 128,
            native_pixel_max_colors: 32,
            native_pixel_min_change: 0.15,
            native_pixel_min_sharpness: 0.9,
            line_min_two_tone: 0.92,
            line_max_ink: 0.35,
            line_min_stroke_px: 4.0,
            line_max_stroke_rel: 0.006,
            logo_max_palette: 8,
            logo_min_flat_blocks: 0.50,
            logo_min_dominant: 0.35,
            logo_min_transparent: 0.20,
            flat_max_palette: 48,
            flat_min_flat_blocks: 0.40,
            tiny_side: 8,
        }
    }
}

/// What the image looks like.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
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
    /// Anything with gradients, texture or noise.
    Photo,
}

impl ImageKind {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Logo => "logo",
            Self::FlatIllustration => "flat_illustration",
            Self::LineArt => "line_art",
            Self::PixelArt => "pixel_art",
            Self::Photo => "photo",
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
    /// PSNR in dB between the image and a copy reduced to `quant_colors` colors (median cut plus
    /// two refinement passes), over a sample of at most 160,000 visible pixels. High for art made
    /// of few colors, low for photographs. Capped at 60.
    pub quant_psnr: f64,
    /// Share of pixels whose largest neighbor step is a soft gradient: at least `gradient_floor`
    /// and below `edge_step`.
    pub soft_gradient_ratio: f64,
    /// Share of the total gradient (sum of neighbor steps above `gradient_floor`) that sits on
    /// hard edges (steps of at least `edge_step`) instead of on soft gradients.
    pub edge_energy_share: f64,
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
pub const REASON_CODES: [&str; 15] = [
    "empty",
    "single_color",
    "tiny",
    "pixel_blocks",
    "native_pixel_art",
    "smooth_gradients",
    "many_colors",
    "high_entropy",
    "noise",
    "photo_not_vectorizable",
    "thin_strokes",
    "few_flat_colors",
    "plain_background",
    "flat_areas",
    "not_flat_enough",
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

/// The verdict.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Analysis {
    pub kind: ImageKind,
    /// Whether tracing this image gives a good, light SVG.
    pub vectorizable: bool,
    /// 0.5 to 1: half plus half the smallest normalized margin of the rule that fired. It is a
    /// measure of how far the image is from the decision boundary, not a probability.
    pub confidence: f64,
    /// `None` for photos: they need an explicit opt-in preset.
    pub recommended_preset: Option<VectorizePreset>,
    pub reasons: Vec<Reason>,
    pub stats: ImageStats,
}

impl ImageKind {
    /// The preset that suits this kind, if any.
    pub const fn preset(self) -> Option<VectorizePreset> {
        match self {
            Self::Logo => Some(VectorizePreset::Logo),
            Self::FlatIllustration => Some(VectorizePreset::Flat),
            Self::LineArt => Some(VectorizePreset::LineArt),
            Self::PixelArt => Some(VectorizePreset::PixelArt),
            Self::Photo => None,
        }
    }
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
        quant_psnr: 0.0,
        soft_gradient_ratio: 0.0,
        edge_energy_share: 0.0,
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
    let (mut soft_pixels, mut soft_energy, mut edge_energy) = (0u64, 0f64, 0f64);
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
                edge_energy += f64::from(d);
                if d >= th.hard_step {
                    hard += 1;
                }
            } else if d >= th.gradient_floor {
                soft_pixels += 1;
                soft_energy += f64::from(d);
            }
        }
    }
    stats.edge_density = ratio(edges, total);
    stats.edge_sharpness = ratio(hard, edges);
    stats.soft_gradient_ratio = ratio(soft_pixels, total);
    stats.edge_energy_share = if edge_energy + soft_energy > 0.0 {
        edge_energy / (edge_energy + soft_energy)
    } else {
        1.0
    };
    let (bound_mean, inner_mean) = (
        bound_sum / bound_n.max(1) as f64,
        inner_sum / inner_n.max(1) as f64,
    );
    stats.jpeg_blockiness = if inner_mean >= MIN_INNER_STEP && bound_n > 0 {
        bound_mean / inner_mean
    } else {
        1.0
    };

    // --- Pass 2b: reconstruction error with a reduced palette ---------------------------------
    stats.quant_psnr = quantization_psnr(img, th.quant_colors as usize);

    // --- Pass 3: blocks and noise -----------------------------------------------------------
    block_statistics(img, &mut stats, th);

    // --- Pass 4: ink, tones and stroke width ------------------------------------------------
    tone_statistics(img, &mut stats, dominant_bin, visible, th);

    // --- Pass 5: blocks of identical color (pixel art) --------------------------------------
    pixel_block_statistics(img, &mut stats, th);
    stats
}

/// PSNR (dB) between the visible pixels (sampled) and the same pixels reduced to `colors` colors
/// with median cut followed by two Lloyd refinement passes.
fn quantization_psnr(img: &RgbaImage, colors: usize) -> f64 {
    let (w, h) = (img.width() as usize, img.height() as usize);
    let total = w * h;
    if total == 0 || colors == 0 {
        return QUANT_PSNR_CAP;
    }
    // A step coprime with the width, so the sample does not stay on a few columns.
    let mut step = (total / QUANT_SAMPLES).max(1);
    while step > 1 && gcd(step, w) != 1 {
        step += 1;
    }
    let raw = img.as_raw();
    let mut samples: Vec<[u8; 3]> = Vec::with_capacity(total.min(QUANT_SAMPLES + 1024));
    let mut i = 0;
    while i < total {
        let o = i * 4;
        if raw[o + 3] >= VISIBLE_ALPHA {
            samples.push([raw[o], raw[o + 1], raw[o + 2]]);
        }
        i += step;
    }
    if samples.len() <= colors {
        return QUANT_PSNR_CAP;
    }

    // Median cut: repeatedly split the box with the largest squared error along its widest
    // channel, at the median.
    let sse = |px: &[[u8; 3]]| -> (f64, usize) {
        let n = px.len() as f64;
        let mut best = (0.0, 0);
        for c in 0..3 {
            let mean = px.iter().map(|p| f64::from(p[c])).sum::<f64>() / n;
            let var = px
                .iter()
                .map(|p| (f64::from(p[c]) - mean).powi(2))
                .sum::<f64>();
            if var > best.0 {
                best = (var, c);
            }
        }
        best
    };
    let mut boxes: Vec<(usize, usize)> = vec![(0, samples.len())];
    while boxes.len() < colors {
        let pick = boxes
            .iter()
            .enumerate()
            .filter(|&(_, &(a, b))| b - a >= 2)
            .map(|(k, &(a, b))| (k, sse(&samples[a..b])))
            .max_by(|x, y| x.1.0.total_cmp(&y.1.0));
        let Some((k, (var, channel))) = pick else {
            break;
        };
        if var <= 0.0 {
            break;
        }
        let (a, b) = boxes[k];
        samples[a..b].sort_unstable_by_key(|p| p[channel]);
        let mid = a + (b - a) / 2;
        boxes[k] = (a, mid);
        boxes.push((mid, b));
    }
    let mut palette: Vec<[f64; 3]> = boxes
        .iter()
        .map(|&(a, b)| {
            let n = (b - a) as f64;
            let mut m = [0.0; 3];
            for p in &samples[a..b] {
                for c in 0..3 {
                    m[c] += f64::from(p[c]);
                }
            }
            [m[0] / n, m[1] / n, m[2] / n]
        })
        .collect();

    let nearest = |palette: &[[f64; 3]], p: &[u8; 3]| -> (usize, f64) {
        let mut best = (0, f64::MAX);
        for (k, q) in palette.iter().enumerate() {
            let d: f64 = (0..3).map(|c| (f64::from(p[c]) - q[c]).powi(2)).sum();
            if d < best.1 {
                best = (k, d);
            }
        }
        best
    };
    for _ in 0..2 {
        let mut sums = vec![[0.0f64; 3]; palette.len()];
        let mut counts = vec![0u64; palette.len()];
        for p in &samples {
            let (k, _) = nearest(&palette, p);
            counts[k] += 1;
            for c in 0..3 {
                sums[k][c] += f64::from(p[c]);
            }
        }
        for (k, q) in palette.iter_mut().enumerate() {
            if counts[k] > 0 {
                let n = counts[k] as f64;
                *q = [sums[k][0] / n, sums[k][1] / n, sums[k][2] / n];
            }
        }
    }
    let sq_err: f64 = samples.iter().map(|p| nearest(&palette, p).1).sum();
    let mse = sq_err / (3.0 * samples.len() as f64);
    if mse < 1e-9 {
        QUANT_PSNR_CAP
    } else {
        (10.0 * (255.0f64 * 255.0 / mse).log10()).min(QUANT_PSNR_CAP)
    }
}

fn gcd(a: usize, b: usize) -> usize {
    if b == 0 { a } else { gcd(b, a % b) }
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
    for y in 0..h {
        let mut run = 1usize;
        for x in 1..w {
            if px(x, y) == px(x - 1, y) {
                run += 1;
            } else {
                weights[run] += run as u64;
                run = 1;
            }
        }
        weights[run] += run as u64;
    }
    for x in 0..w {
        let mut run = 1usize;
        for y in 1..h {
            if px(x, y) == px(x, y - 1) {
                run += 1;
            } else {
                weights[run] += run as u64;
                run = 1;
            }
        }
        weights[run] += run as u64;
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

fn confidence_from(margins: &[f64]) -> f64 {
    let m = margins.iter().copied().fold(1.0, f64::min).clamp(0.0, 1.0);
    0.5 + 0.5 * m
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

/// Analyzes an image: statistics plus the verdict.
pub fn analyze(img: &RgbaImage) -> Analysis {
    analyze_with(img, &AnalyzeThresholds::default())
}

/// [`analyze`] with explicit thresholds.
pub fn analyze_with(img: &RgbaImage, th: &AnalyzeThresholds) -> Analysis {
    classify_with(compute_stats_with(img, th), th)
}

/// The decision rules, separated from the statistics so they can be tested on their own.
pub fn classify(stats: ImageStats) -> Analysis {
    classify_with(stats, &AnalyzeThresholds::default())
}

/// [`classify`] with explicit thresholds.
pub fn classify_with(stats: ImageStats, th: &AnalyzeThresholds) -> Analysis {
    let s = &stats;
    let mut reasons = Reasons(Vec::new());
    let tiny = s.width.min(s.height) < th.tiny_side;

    let verdict = |kind: ImageKind, confidence: f64, mut reasons: Reasons, stats: ImageStats| {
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
        Analysis {
            kind,
            vectorizable: kind != ImageKind::Photo,
            confidence: if tiny {
                confidence.min(0.55)
            } else {
                confidence
            },
            recommended_preset: kind.preset(),
            reasons: reasons.0,
            stats,
        }
    };

    // --- Degenerate inputs ------------------------------------------------------------------
    if s.width == 0 || s.height == 0 || s.transparent_ratio >= 1.0 || s.exact_colors == 0 {
        reasons.add("empty", "The image has no visible pixels.".to_owned(), &[]);
        let mut a = verdict(ImageKind::Photo, 0.5, reasons, stats);
        a.confidence = 0.5;
        return a;
    }
    if s.palette_colors <= 1 && s.exact_colors <= 2 {
        reasons.add(
            "single_color",
            "The image is a single flat color.".to_owned(),
            &[("exact_colors", f64::from(s.exact_colors))],
        );
        return verdict(ImageKind::Logo, 0.6, reasons, stats);
    }

    // --- Pixel art --------------------------------------------------------------------------
    let grid_side = s.width.min(s.height) / s.block_size.max(1);
    if s.block_size >= th.pixel_min_block
        && s.exact_colors <= th.pixel_max_exact_colors
        && s.block_change_ratio >= th.pixel_min_block_change
        && grid_side >= th.pixel_min_grid_side
    {
        let confidence = confidence_from(&[
            margin_ge(s.block_change_ratio, th.pixel_min_block_change, 0.2),
            margin_le(
                f64::from(s.exact_colors),
                f64::from(th.pixel_max_exact_colors),
                f64::from(th.pixel_max_exact_colors),
            ),
            margin_ge(
                f64::from(grid_side),
                f64::from(th.pixel_min_grid_side),
                16.0,
            ),
        ]);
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
        return verdict(ImageKind::PixelArt, confidence, reasons, stats);
    }
    if s.width.max(s.height) <= th.native_pixel_max_side
        && s.exact_colors <= th.native_pixel_max_colors
        && s.palette_colors >= 2
        && s.block_size == 1
        && s.block_change_ratio >= th.native_pixel_min_change
        && s.edge_sharpness >= th.native_pixel_min_sharpness
    {
        let confidence = confidence_from(&[
            margin_ge(s.block_change_ratio, th.native_pixel_min_change, 0.3),
            margin_ge(s.edge_sharpness, th.native_pixel_min_sharpness, 0.1),
        ])
        .min(0.8);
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
        return verdict(ImageKind::PixelArt, confidence, reasons, stats);
    }

    // --- Photo signals ----------------------------------------------------------------------
    let signals = [
        (
            "smooth_gradients",
            margin_ge(s.smooth_block_ratio, th.photo_min_smooth_blocks, 0.4),
            format!(
                "{:.1}% of the image varies softly (gradients, shading or texture) instead of being flat.",
                pct(s.smooth_block_ratio)
            ),
            vec![("smooth_block_ratio", pct(s.smooth_block_ratio))],
        ),
        (
            "many_colors",
            margin_ge(
                f64::from(s.palette_colors),
                f64::from(th.photo_min_palette),
                f64::from(th.photo_min_palette),
            ),
            format!("The image uses {} significant colors.", s.palette_colors),
            vec![("palette_colors", f64::from(s.palette_colors))],
        ),
        (
            "high_entropy",
            margin_ge(s.color_entropy, th.photo_min_entropy, 4.0),
            format!(
                "The color distribution is very spread out (entropy {:.1} bits).",
                s.color_entropy
            ),
            vec![("color_entropy", (s.color_entropy * 10.0).round() / 10.0)],
        ),
        (
            "noise",
            margin_ge(s.noise_level, th.noisy_sigma, 5.0),
            format!(
                "Fine noise or grain is present (estimated sigma {:.1} levels).",
                s.noise_level
            ),
            vec![("noise_level", (s.noise_level * 10.0).round() / 10.0)],
        ),
    ];
    let firing: Vec<_> = signals.iter().filter(|(_, m, _, _)| *m >= 0.0).collect();
    if !firing.is_empty() {
        let best = firing.iter().map(|(_, m, _, _)| *m).fold(0.0, f64::max);
        for (code, _, message, values) in &firing {
            reasons.add(code, message.clone(), values);
        }
        reasons.add(
            "photo_not_vectorizable",
            "Tracing this kind of image gives a huge SVG that looks worse than the original; a raster format (WebP or AVIF) is the better output.".to_owned(),
            &[],
        );
        return verdict(ImageKind::Photo, 0.5 + 0.5 * best, reasons, stats);
    }

    // --- Line art ---------------------------------------------------------------------------
    let stroke_limit = th
        .line_min_stroke_px
        .max(th.line_max_stroke_rel * f64::from(s.width.max(s.height)));
    if let Some(stroke) = s.stroke_width
        && s.ink_ratio > 0.0
        && s.ink_ratio <= th.line_max_ink
        && s.two_tone_ratio >= th.line_min_two_tone
        && stroke <= stroke_limit
    {
        let confidence = confidence_from(&[
            margin_ge(s.two_tone_ratio, th.line_min_two_tone, 0.08),
            margin_le(s.ink_ratio, th.line_max_ink, th.line_max_ink),
            margin_le(stroke, stroke_limit, stroke_limit),
        ]);
        reasons.add(
            "thin_strokes",
            format!(
                "One ink color on a plain background, covering {:.1}% of the canvas with thin strokes (about {:.1} px wide).",
                pct(s.ink_ratio),
                stroke
            ),
            &[
                ("ink_ratio", pct(s.ink_ratio)),
                ("stroke_width", (stroke * 10.0).round() / 10.0),
            ],
        );
        return verdict(ImageKind::LineArt, confidence, reasons, stats);
    }

    // --- Logo / flat illustration -----------------------------------------------------------
    let flat_margins = |palette_max: u32, flat_min: f64| {
        [
            margin_le(
                f64::from(s.palette_colors),
                f64::from(palette_max),
                f64::from(palette_max),
            ),
            margin_ge(s.flat_block_ratio, flat_min, flat_min),
            margin_le(
                s.smooth_block_ratio,
                th.photo_min_smooth_blocks,
                th.photo_min_smooth_blocks,
            ),
            margin_le(s.color_entropy, th.photo_min_entropy, th.photo_min_entropy),
        ]
    };
    let plain_background = s.dominant_color_ratio >= th.logo_min_dominant
        || s.transparent_ratio >= th.logo_min_transparent;
    if s.palette_colors <= th.logo_max_palette
        && s.flat_block_ratio >= th.logo_min_flat_blocks
        && plain_background
    {
        reasons.add(
            "few_flat_colors",
            format!(
                "Only {} significant flat colors, {:.1}% of the image is perfectly flat.",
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
        let confidence =
            confidence_from(&flat_margins(th.logo_max_palette, th.logo_min_flat_blocks));
        return verdict(ImageKind::Logo, confidence, reasons, stats);
    }
    if s.palette_colors <= th.flat_max_palette && s.flat_block_ratio >= th.flat_min_flat_blocks {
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
        let confidence =
            confidence_from(&flat_margins(th.flat_max_palette, th.flat_min_flat_blocks));
        return verdict(ImageKind::FlatIllustration, confidence, reasons, stats);
    }

    // --- Nothing flat enough ----------------------------------------------------------------
    reasons.add(
        "not_flat_enough",
        format!(
            "Not enough flat areas ({:.1}% flat blocks, {} colors) to trace cleanly.",
            pct(s.flat_block_ratio),
            s.palette_colors
        ),
        &[
            ("flat_block_ratio", pct(s.flat_block_ratio)),
            ("palette_colors", f64::from(s.palette_colors)),
        ],
    );
    reasons.add(
        "photo_not_vectorizable",
        "Tracing this kind of image gives a huge SVG that looks worse than the original; a raster format (WebP or AVIF) is the better output.".to_owned(),
        &[],
    );
    verdict(ImageKind::Photo, 0.5, reasons, stats)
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
        let a = kind_of(&gradient(256, 256));
        assert_eq!(a.kind, ImageKind::Photo, "{:#?}", a.stats);
        assert!(a.reasons.iter().any(|r| r.code == "smooth_gradients"));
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
    fn quantization_error_is_small_for_flat_art_and_large_for_noise() {
        let logo = compute_stats(&flat_logo(256, WHITE));
        let grain = compute_stats(&noise(256, 256, 4));
        assert!(logo.quant_psnr > 40.0, "{}", logo.quant_psnr);
        assert!(grain.quant_psnr < 25.0, "{}", grain.quant_psnr);
        // A two-color image is reproduced exactly with 32 colors.
        let two = compute_stats(&line_art(128));
        assert!(two.quant_psnr > 30.0, "{}", two.quant_psnr);
        assert!(compute_stats(&solid(16, 16, WHITE)).quant_psnr <= QUANT_PSNR_CAP);
    }

    #[test]
    fn gradient_distribution_tells_edges_from_soft_ramps() {
        // Steep enough that neighbors differ by more than the noise floor.
        let ramp = compute_stats(&gradient(48, 48));
        let logo = compute_stats(&flat_logo(256, WHITE));
        assert!(ramp.soft_gradient_ratio > 0.0 && ramp.edge_energy_share < 0.1);
        assert!(logo.edge_energy_share > 0.8, "{}", logo.edge_energy_share);
        assert!(logo.soft_gradient_ratio < 0.05);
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
}
