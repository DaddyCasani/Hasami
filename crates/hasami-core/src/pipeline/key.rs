//! Color-based background removal (chroma/border keying) for images with uniform solid
//! backgrounds, plus automatic `ai` vs `key` method selection.

use std::{collections::VecDeque, str::FromStr};

use image::{DynamicImage, GrayImage, RgbaImage};

use super::{
    analyze::VISIBLE_ALPHA,
    cut::{CutOptions, finish_cut_with_mask, parse_hex_rgb},
};
use crate::error::{HasamiError, Result};

/// Method used to separate foreground from background.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CutMethod {
    /// Always run an ONNX segmentation model.
    Ai,
    /// Always use border color keying (no AI model).
    Key,
    /// Choose `Key` when the outer border is sufficiently uniform, otherwise `Ai` (default).
    #[default]
    Auto,
}

/// Target background color for color keying.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum KeyColor {
    /// Estimate robustly from the outer border of the image (default).
    #[default]
    Auto,
    /// Use an explicit RGB color (still checked for border coverage when warning).
    Solid([u8; 3]),
}

impl FromStr for KeyColor {
    type Err = HasamiError;

    /// Accepts `auto`, `#rgb`, `#rrggbb` (with or without `#`).
    fn from_str(s: &str) -> Result<Self> {
        let t = s.trim();
        if t.eq_ignore_ascii_case("auto") {
            return Ok(Self::Auto);
        }
        Ok(Self::Solid(parse_hex_rgb(s)?))
    }
}

/// Objective thresholds deciding when an image border counts as a uniform solid background.
///
/// The defaults require at least 80 % of the outer 2 px frame to be visible and within
/// `uniform_tolerance` (`0.05` normalized RMS RGB distance, about 13 levels) of the estimated
/// background color, with median dispersion at most `0.02` (~5 levels) inside that cluster. That
/// absorbs typical JPEG compression noise while rejecting gradients, textures and photos.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KeyThresholds {
    /// Width in pixels of the outer border frame sampled for background color and uniformity.
    pub border_width: u32,
    /// Maximum normalized RMS RGB distance (`0..1`) from the background color for a border pixel
    /// to count as matching the background.
    pub uniform_tolerance: f64,
    /// Minimum fraction of border pixels matching the background color for uniformity.
    pub min_border_coverage: f64,
    /// Maximum median distance (`0..1`) among matching border pixels.
    pub max_border_dispersion: f64,
}

impl Default for KeyThresholds {
    fn default() -> Self {
        Self {
            border_width: 2,
            uniform_tolerance: 0.05,
            min_border_coverage: 0.80,
            max_border_dispersion: 0.02,
        }
    }
}

/// Options for color keying (`--method key` or when `--method auto` selects `key`).
#[derive(Debug, Clone, PartialEq)]
pub struct KeyOptions {
    /// Background color (`auto` estimates robustly from border samples).
    pub color: KeyColor,
    /// Normalized RGB distance (`0..1`) at or below which reachable pixels become transparent.
    pub tolerance: f64,
    /// Width of the soft alpha ramp above `tolerance` (`0..1`). Pixels with distance in
    /// `[tolerance, tolerance + softness]` transition smoothly from `0` to `255`.
    pub softness: f64,
    /// Border uniformity thresholds.
    pub thresholds: KeyThresholds,
}

impl Default for KeyOptions {
    fn default() -> Self {
        Self {
            color: KeyColor::Auto,
            tolerance: 0.03,
            softness: 0.03,
            thresholds: KeyThresholds::default(),
        }
    }
}

/// Summary of the outer border of an image relative to a solid background color.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BorderAnalysis {
    /// Estimated (or requested) background RGB color.
    pub color: [u8; 3],
    /// Share of border pixels that are visible (`alpha >= 16`) and within `uniform_tolerance` of `color`.
    pub coverage: f64,
    /// Median normalized distance to `color` among matching border pixels (`1.0` if none match).
    pub dispersion: f64,
    /// `true` when the border passes every [`KeyThresholds`] check.
    pub uniform: bool,
    /// `true` when more than half of the border is already transparent.
    pub mostly_transparent: bool,
}

/// Actual method picked after evaluating [`CutMethod`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChosenMethod {
    Ai,
    Key,
}

/// Why [`decide_method`] chose `ai` or `key`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum MethodReason {
    /// User passed `--method ai`.
    ExplicitAi,
    /// User passed `--method key`.
    ExplicitKey { uniform: bool },
    /// `--method auto`, but an explicit `--model` was supplied.
    ExplicitModel,
    /// `--method auto` saw a uniform solid border.
    UniformBorder,
    /// `--method auto` saw a non-uniform or already transparent border.
    NonUniformBorder,
}

/// Decision returned by [`decide_method`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MethodDecision {
    pub chosen: ChosenMethod,
    pub border: BorderAnalysis,
    pub reason: MethodReason,
}

/// Result of [`cut_with_key`].
#[derive(Debug, Clone)]
pub struct KeyCutResult {
    pub image: RgbaImage,
    pub border: BorderAnalysis,
}

/// Normalized RMS per-channel RGB distance in `[0, 1]`.
#[inline]
pub fn color_distance_norm(a: [u8; 3], b: [u8; 3]) -> f64 {
    let dr = f64::from(a[0]) - f64::from(b[0]);
    let dg = f64::from(a[1]) - f64::from(b[1]);
    let db = f64::from(a[2]) - f64::from(b[2]);
    ((dr * dr + dg * dg + db * db) / 3.0).sqrt() / 255.0
}

fn component_median(samples: &[[u8; 3]]) -> [u8; 3] {
    if samples.is_empty() {
        return [0, 0, 0];
    }
    let mut out = [0u8; 3];
    for (c, slot) in out.iter_mut().enumerate() {
        let mut hist = [0u32; 256];
        for s in samples {
            hist[usize::from(s[c])] += 1;
        }
        let target = samples.len().div_ceil(2);
        let mut acc = 0usize;
        for (val, &count) in hist.iter().enumerate() {
            acc += count as usize;
            if acc >= target {
                *slot = val as u8;
                break;
            }
        }
    }
    out
}

fn median_f64(values: &mut [f64]) -> f64 {
    if values.is_empty() {
        return 1.0;
    }
    values.sort_by(f64::total_cmp);
    let mid = values.len() / 2;
    if values.len().is_multiple_of(2) {
        0.5 * (values[mid - 1] + values[mid])
    } else {
        values[mid]
    }
}

fn collect_border_pixels(img: &RgbaImage, border_width: u32) -> (Vec<[u8; 3]>, usize) {
    let (w, h) = img.dimensions();
    if w == 0 || h == 0 {
        return (Vec::new(), 0);
    }
    let bw = border_width.clamp(1, (w.min(h) / 4).max(1));
    let mut visible = Vec::new();
    let mut total = 0usize;
    for y in 0..h {
        for x in 0..w {
            if x < bw || x + bw >= w || y < bw || y + bw >= h {
                total += 1;
                let p = img.get_pixel(x, y);
                if p[3] >= VISIBLE_ALPHA {
                    visible.push([p[0], p[1], p[2]]);
                }
            }
        }
    }
    (visible, total)
}

/// Estimates the dominant border color via a mode-anchored robust median (handles subjects that
/// touch part of one edge without pulling the median into midtones).
fn estimate_border_color(visible: &[[u8; 3]], cluster_radius: f64) -> [u8; 3] {
    if visible.is_empty() {
        return [0, 0, 0];
    }
    let mut bins = vec![0u32; 4096];
    let bin_of = |rgb: [u8; 3]| {
        (usize::from(rgb[0]) >> 4) << 8
            | (usize::from(rgb[1]) >> 4) << 4
            | (usize::from(rgb[2]) >> 4)
    };
    for &p in visible {
        bins[bin_of(p)] += 1;
    }
    let dom_bin = bins
        .iter()
        .enumerate()
        .max_by_key(|&(_, &c)| c)
        .map_or(0, |(idx, _)| idx);
    let in_dom: Vec<[u8; 3]> = visible
        .iter()
        .copied()
        .filter(|&p| bin_of(p) == dom_bin)
        .collect();
    let seed = component_median(&in_dom);
    let near: Vec<[u8; 3]> = visible
        .iter()
        .copied()
        .filter(|&p| color_distance_norm(p, seed) <= cluster_radius)
        .collect();
    if near.is_empty() {
        seed
    } else {
        component_median(&near)
    }
}

/// Analyzes the image border to measure background color, coverage and uniformity.
pub fn analyze_border(img: &RgbaImage, color: KeyColor, th: &KeyThresholds) -> BorderAnalysis {
    let (visible, total) = collect_border_pixels(img, th.border_width);
    if total == 0 || visible.is_empty() || visible.len() * 2 < total {
        let fallback = match color {
            KeyColor::Solid(c) => c,
            KeyColor::Auto => [0, 0, 0],
        };
        return BorderAnalysis {
            color: fallback,
            coverage: 0.0,
            dispersion: 1.0,
            uniform: false,
            mostly_transparent: total > 0 && visible.len() * 2 < total,
        };
    }

    let bg = match color {
        KeyColor::Auto => estimate_border_color(&visible, th.uniform_tolerance.max(0.06)),
        KeyColor::Solid(c) => c,
    };

    let mut matching_dists = Vec::new();
    for &p in &visible {
        let d = color_distance_norm(p, bg);
        if d <= th.uniform_tolerance {
            matching_dists.push(d);
        }
    }
    let coverage = matching_dists.len() as f64 / total as f64;
    let dispersion = median_f64(&mut matching_dists);
    let uniform = coverage >= th.min_border_coverage && dispersion <= th.max_border_dispersion;

    BorderAnalysis {
        color: bg,
        coverage,
        dispersion,
        uniform,
        mostly_transparent: false,
    }
}

/// Decides between `ai` and `key` according to `method`, border uniformity and whether an explicit
/// `--model` was passed, always logging the reasoning via `tracing`.
pub fn decide_method(
    img: &RgbaImage,
    method: CutMethod,
    key_opts: &KeyOptions,
    explicit_model: bool,
) -> MethodDecision {
    let border = analyze_border(img, key_opts.color, &key_opts.thresholds);
    let (chosen, reason) = match method {
        CutMethod::Ai => (ChosenMethod::Ai, MethodReason::ExplicitAi),
        CutMethod::Key => (
            ChosenMethod::Key,
            MethodReason::ExplicitKey {
                uniform: border.uniform,
            },
        ),
        CutMethod::Auto => {
            if explicit_model {
                (ChosenMethod::Ai, MethodReason::ExplicitModel)
            } else if border.uniform {
                (ChosenMethod::Key, MethodReason::UniformBorder)
            } else {
                (ChosenMethod::Ai, MethodReason::NonUniformBorder)
            }
        }
    };
    tracing::info!(
        chosen = ?chosen,
        reason = ?reason,
        bg = format_args!("#{:02x}{:02x}{:02x}", border.color[0], border.color[1], border.color[2]),
        coverage = format_args!("{:.3}", border.coverage),
        dispersion = format_args!("{:.4}", border.dispersion),
        uniform = border.uniform,
        "cut method decision"
    );
    MethodDecision {
        chosen,
        border,
        reason,
    }
}

/// Builds the keying alpha mask (`0` = transparent background, `255` = foreground) by flood-filling
/// from the image border so enclosed pockets matching the background color stay opaque.
pub fn key_mask(img: &RgbaImage, opts: &KeyOptions) -> (GrayImage, BorderAnalysis) {
    let border = analyze_border(img, opts.color, &opts.thresholds);
    let (w, h) = (img.width() as usize, img.height() as usize);
    if w == 0 || h == 0 {
        return (GrayImage::new(img.width(), img.height()), border);
    }

    let tolerance = opts.tolerance.clamp(0.0, 1.0);
    let softness = opts.softness.clamp(0.0, 1.0);
    let reach = (tolerance + softness).min(1.0);
    let n = w * h;

    let dists: Vec<f64> = img
        .pixels()
        .map(|px| {
            if px[3] < VISIBLE_ALPHA {
                0.0
            } else {
                color_distance_norm([px[0], px[1], px[2]], border.color)
            }
        })
        .collect();

    let reachable_pixel = |d: f64| -> bool {
        if softness > 0.0 {
            d < reach
        } else {
            d <= tolerance
        }
    };

    let mut visited = vec![false; n];
    let mut queue = VecDeque::new();
    for x in 0..w {
        for y in [0usize, h - 1] {
            let idx = y * w + x;
            if !visited[idx] && reachable_pixel(dists[idx]) {
                visited[idx] = true;
                queue.push_back(idx);
            }
        }
    }
    for y in 0..h {
        for x in [0usize, w - 1] {
            let idx = y * w + x;
            if !visited[idx] && reachable_pixel(dists[idx]) {
                visited[idx] = true;
                queue.push_back(idx);
            }
        }
    }

    while let Some(idx) = queue.pop_front() {
        let x = idx % w;
        let y = idx / w;
        let neighbors = [
            (x > 0).then(|| idx - 1),
            (x + 1 < w).then(|| idx + 1),
            (y > 0).then(|| idx - w),
            (y + 1 < h).then(|| idx + w),
        ];
        for n_idx in neighbors.into_iter().flatten() {
            if !visited[n_idx] && reachable_pixel(dists[n_idx]) {
                visited[n_idx] = true;
                queue.push_back(n_idx);
            }
        }
    }

    let mask_bytes: Vec<u8> = img
        .pixels()
        .enumerate()
        .map(|(i, px)| {
            if px[3] == 0 {
                return 0;
            }
            if !visited[i] {
                return 255;
            }
            let d = dists[i];
            let a = if d <= tolerance {
                0.0
            } else if softness <= 0.0 || d >= reach {
                1.0
            } else {
                ((d - tolerance) / softness).clamp(0.0, 1.0)
            };
            (a * 255.0).round() as u8
        })
        .collect();

    let mask = GrayImage::from_raw(img.width(), img.height(), mask_bytes)
        .expect("mask dimensions match image");
    (mask, border)
}

/// Removes a uniform solid background via color keying and reuses the standard edge refinement,
/// decontamination, trim and solid background compositing steps.
pub fn cut_with_key(input: &DynamicImage, opts: &CutOptions) -> KeyCutResult {
    let rgba = input.to_rgba8();
    let (mask, border) = key_mask(&rgba, &opts.key);
    let image = finish_cut_with_mask(input, &mask, opts);
    KeyCutResult { image, border }
}

#[cfg(test)]
mod tests {
    use image::{Rgb, RgbImage, Rgba};

    use super::*;

    fn iou_mask(cutout: &RgbaImage, fg: &dyn Fn(u32, u32) -> bool) -> f64 {
        let (mut inter, mut union) = (0u64, 0u64);
        for (x, y, p) in cutout.enumerate_pixels() {
            let pred = p[3] >= 128;
            let gt = fg(x, y);
            if pred && gt {
                inter += 1;
            }
            if pred || gt {
                union += 1;
            }
        }
        if union == 0 {
            1.0
        } else {
            inter as f64 / union as f64
        }
    }

    #[test]
    fn dark_red_subject_on_black_background_matches_ground_truth_with_high_iou() {
        let subject_rgb = [45u8, 5, 5];
        let fg = |x: u32, y: u32| (20..60).contains(&x) && (15..45).contains(&y);
        let img = DynamicImage::ImageRgb8(RgbImage::from_fn(80, 60, |x, y| {
            if fg(x, y) {
                Rgb(subject_rgb)
            } else {
                Rgb([0, 0, 0])
            }
        }));

        let res = cut_with_key(
            &img,
            &CutOptions {
                decontaminate: false,
                ..CutOptions::default()
            },
        );
        assert!(res.border.uniform);
        assert_eq!(res.border.color, [0, 0, 0]);
        let iou = iou_mask(&res.image, &fg);
        assert!(iou > 0.99, "expected near-1.0 IoU, got {iou}");
        assert_eq!(res.image.get_pixel(40, 30).0, [45, 5, 5, 255]);
        assert_eq!(res.image.get_pixel(2, 2)[3], 0);
    }

    #[test]
    fn enclosed_background_color_pocket_stays_opaque() {
        // Outer black background; white ring (14..50, 14..50) enclosing a black interior (22..42).
        let img = DynamicImage::ImageRgb8(RgbImage::from_fn(64, 64, |x, y| {
            let in_outer_ring = (14..50).contains(&x) && (14..50).contains(&y);
            let in_pocket = (22..42).contains(&x) && (22..42).contains(&y);
            if in_outer_ring && !in_pocket {
                Rgb([240, 240, 240])
            } else {
                Rgb([0, 0, 0])
            }
        }));

        let res = cut_with_key(
            &img,
            &CutOptions {
                decontaminate: false,
                ..CutOptions::default()
            },
        );
        // Outside background is transparent.
        assert_eq!(res.image.get_pixel(2, 2)[3], 0);
        // White outline is opaque.
        assert_eq!(res.image.get_pixel(16, 16)[3], 255);
        // Interior black pocket must remain completely opaque.
        for y in 23..41 {
            for x in 23..41 {
                assert_eq!(
                    res.image.get_pixel(x, y)[3],
                    255,
                    "interior pocket erased at ({x},{y})"
                );
            }
        }
    }

    #[test]
    fn gradient_and_noisy_backgrounds_are_flagged_as_non_uniform_for_ai() {
        // Smooth sky gradient across the whole frame.
        let gradient = RgbaImage::from_fn(64, 64, |x, y| {
            let r = (x * 4).min(255) as u8;
            let b = (y * 4).min(255) as u8;
            Rgba([r, 120, b, 255])
        });
        let dec_grad = decide_method(&gradient, CutMethod::Auto, &KeyOptions::default(), false);
        assert!(!dec_grad.border.uniform);
        assert_eq!(dec_grad.chosen, ChosenMethod::Ai);
        assert_eq!(dec_grad.reason, MethodReason::NonUniformBorder);

        let key_grad = decide_method(&gradient, CutMethod::Key, &KeyOptions::default(), false);
        assert_eq!(key_grad.chosen, ChosenMethod::Key);
        assert_eq!(
            key_grad.reason,
            MethodReason::ExplicitKey { uniform: false }
        );

        // Strong noise background (deterministic xorshift).
        let mut s = 0x9e37_79b9_7f4a_7c15u64;
        let noisy = RgbaImage::from_fn(64, 64, |_, _| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            Rgba([
                (s & 0xff) as u8,
                ((s >> 8) & 0xff) as u8,
                ((s >> 16) & 0xff) as u8,
                255,
            ])
        });
        let dec_noise = decide_method(&noisy, CutMethod::Auto, &KeyOptions::default(), false);
        assert!(!dec_noise.border.uniform);
        assert_eq!(dec_noise.chosen, ChosenMethod::Ai);
    }

    #[test]
    fn soft_edges_produce_smooth_gradual_alpha_ramp_without_steps() {
        // Red disk [200, 0, 0] with a wide 12 px soft anti-aliased edge on a green [0, 200, 0]
        // background (so the entire outer border is green).
        let (size, c, radius, edge) = (96u32, 48.0f32, 22.0f32, 12.0f32);
        let img = DynamicImage::ImageRgb8(RgbImage::from_fn(size, size, |x, y| {
            let d = ((x as f32 + 0.5 - c).powi(2) + (y as f32 + 0.5 - c).powi(2)).sqrt();
            let t = (0.5 - (d - radius) / edge).clamp(0.0, 1.0);
            let r = (t * 200.0).round() as u8;
            let g = ((1.0 - t) * 200.0).round() as u8;
            Rgb([r, g, 0])
        }));

        let res = cut_with_key(
            &img,
            &CutOptions {
                decontaminate: false,
                key: KeyOptions {
                    tolerance: 0.04,
                    softness: 0.50,
                    ..KeyOptions::default()
                },
                ..CutOptions::default()
            },
        );
        assert_eq!(res.border.color, [0, 200, 0]);
        assert!(res.border.uniform);

        // Scan radially along y = 48 from the outer green background into the disk center.
        let profile: Vec<u8> = (4..48).map(|x| res.image.get_pixel(x, 48)[3]).collect();
        assert_eq!(profile[0], 0);
        assert_eq!(*profile.last().unwrap(), 255);
        let mut intermediate = 0;
        for w in profile.windows(2) {
            assert!(w[1] >= w[0], "alpha not monotonic: {profile:?}");
            assert!(
                w[1] - w[0] <= 40,
                "abrupt step in soft edge ({} -> {}): {profile:?}",
                w[0],
                w[1]
            );
            if w[0] > 0 && w[0] < 255 {
                intermediate += 1;
            }
        }
        assert!(intermediate >= 6, "too few soft edge steps: {profile:?}");
    }
}
