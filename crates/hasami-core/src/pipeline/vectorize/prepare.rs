//! Raster pre-processing before tracing: transparency, light denoise, pixel-art block
//! reduction and the black-and-white conversion of line art.

use image::{Rgba, RgbaImage};

use super::super::analyze::VISIBLE_ALPHA;

/// Alpha at or above which a pixel is kept (and made fully opaque).
pub const ALPHA_CUTOFF: u8 = 128;
/// Alpha at or above which the color of a pixel is trusted (it is not a blended fringe).
const TRUSTED_ALPHA: u8 = 200;
/// How far (in pixels) the trusted colors are spread into the fringe.
const FRINGE_REACH: usize = 3;

/// Hard black used for ink and hard white for paper in the line-art conversion.
const INK: Rgba<u8> = Rgba([0, 0, 0, 255]);
const PAPER: Rgba<u8> = Rgba([255, 255, 255, 255]);

/// Local-threshold sensitivity: a pixel is ink when it is this much darker than the mean of its
/// neighborhood (Bradley-Roth).
const ADAPTIVE_T: f64 = 0.15;
/// A pixel at or below this luma is always ink, whatever its surroundings (so solid black areas
/// larger than the window are not hollowed out).
const ALWAYS_INK_LUMA: f64 = 72.0;
/// A pixel at or above this luma is never ink (so paper noise on a bright page is not traced).
const NEVER_INK_LUMA: f64 = 200.0;

/// `true` if some pixel is not fully opaque.
pub fn has_transparency(img: &RgbaImage) -> bool {
    img.pixels().any(|p| p[3] < 255)
}

/// Turns soft alpha into hard alpha, the way a tracer needs it.
///
/// A tracer paints flat shapes, so each pixel is either in (alpha 255) or out (alpha 0, RGB 0).
/// The color of the semi-transparent edge pixels is untrustworthy (it may be premultiplied or
/// contaminated by the old background), so it is replaced by the average of the trusted opaque
/// colors around it, spread a few pixels out. Pixels that were never touched by transparency are
/// left exactly as they are.
pub fn harden_alpha(img: &mut RgbaImage) {
    let (w, h) = (img.width() as usize, img.height() as usize);
    if w == 0 || h == 0 || !has_transparency(img) {
        return;
    }
    let idx = |x: usize, y: usize| y * w + x;
    let mut known: Vec<bool> = img.pixels().map(|p| p[3] >= TRUSTED_ALPHA).collect();
    let keep: Vec<bool> = img.pixels().map(|p| p[3] >= ALPHA_CUTOFF).collect();

    for _ in 0..FRINGE_REACH {
        let mut updates: Vec<(usize, [u8; 3])> = Vec::new();
        for y in 0..h {
            for x in 0..w {
                let i = idx(x, y);
                if known[i] || !keep[i] {
                    continue;
                }
                let (mut sum, mut n) = ([0u32; 3], 0u32);
                for dy in -1i32..=1 {
                    for dx in -1i32..=1 {
                        let (nx, ny) = (x as i32 + dx, y as i32 + dy);
                        if (dx == 0 && dy == 0)
                            || nx < 0
                            || ny < 0
                            || nx as usize >= w
                            || ny as usize >= h
                        {
                            continue;
                        }
                        let j = idx(nx as usize, ny as usize);
                        if known[j] {
                            let p = img.get_pixel(nx as u32, ny as u32);
                            for c in 0..3 {
                                sum[c] += u32::from(p[c]);
                            }
                            n += 1;
                        }
                    }
                }
                if let (Some(r), Some(g), Some(b)) = (
                    sum[0].checked_div(n),
                    sum[1].checked_div(n),
                    sum[2].checked_div(n),
                ) {
                    updates.push((i, [r as u8, g as u8, b as u8]));
                }
            }
        }
        if updates.is_empty() {
            break;
        }
        for (i, rgb) in updates {
            let (x, y) = ((i % w) as u32, (i / w) as u32);
            let p = img.get_pixel_mut(x, y);
            p.0[..3].copy_from_slice(&rgb);
            known[i] = true;
        }
    }

    for (i, p) in img.pixels_mut().enumerate() {
        if keep[i] {
            p[3] = 255;
        } else {
            *p = Rgba([0, 0, 0, 0]);
        }
    }
}

/// 3x3 per-channel median over the opaque neighbors: removes grain, JPEG speckle and isolated
/// pixels while keeping edges in place. Transparent pixels are left alone.
pub fn median3(img: &RgbaImage) -> RgbaImage {
    let (w, h) = (img.width(), img.height());
    let mut out = img.clone();
    let mut window = [[0u8; 9]; 3];
    for y in 0..h {
        for x in 0..w {
            if img.get_pixel(x, y)[3] < VISIBLE_ALPHA {
                continue;
            }
            let mut n = 0;
            for dy in -1i64..=1 {
                for dx in -1i64..=1 {
                    let (nx, ny) = (i64::from(x) + dx, i64::from(y) + dy);
                    if nx < 0 || ny < 0 || nx >= i64::from(w) || ny >= i64::from(h) {
                        continue;
                    }
                    let p = img.get_pixel(nx as u32, ny as u32);
                    if p[3] < VISIBLE_ALPHA {
                        continue;
                    }
                    for c in 0..3 {
                        window[c][n] = p[c];
                    }
                    n += 1;
                }
            }
            let o = out.get_pixel_mut(x, y);
            for c in 0..3 {
                let slice = &mut window[c][..n];
                slice.sort_unstable();
                o[c] = slice[n / 2];
            }
        }
    }
    out
}

/// Samples the center of every `k` x `k` block: the native-resolution version of pixel art that
/// was enlarged with nearest-neighbor. The trailing partial block (if any) is dropped.
pub fn downscale_blocks(img: &RgbaImage, k: u32) -> RgbaImage {
    if k <= 1 {
        return img.clone();
    }
    let (gw, gh) = ((img.width() / k).max(1), (img.height() / k).max(1));
    RgbaImage::from_fn(gw, gh, |gx, gy| {
        let x = (gx * k + k / 2).min(img.width() - 1);
        let y = (gy * k + k / 2).min(img.height() - 1);
        *img.get_pixel(x, y)
    })
}

fn luma(p: &Rgba<u8>) -> f64 {
    0.299 * f64::from(p[0]) + 0.587 * f64::from(p[1]) + 0.114 * f64::from(p[2])
}

/// Converts line art to pure black on white with a local (adaptive) threshold, so uneven lighting
/// in a scan does not eat the lines.
///
/// Transparent pixels are first composited on white (or on black when the visible pixels are
/// mostly light, so white lines on a transparent background survive). The result is opaque.
pub fn binarize_lineart(img: &RgbaImage) -> RgbaImage {
    let (w, h) = (img.width() as usize, img.height() as usize);
    if w == 0 || h == 0 {
        return img.clone();
    }
    // Background to composite on.
    let (mut sum, mut n) = (0.0, 0u64);
    for p in img.pixels().filter(|p| p[3] >= VISIBLE_ALPHA) {
        sum += luma(p);
        n += 1;
    }
    let on_black = has_transparency(img) && n > 0 && sum / n as f64 > 200.0;
    let gray: Vec<f64> = img
        .pixels()
        .map(|p| {
            let a = f64::from(p[3]) / 255.0;
            let bg = if on_black { 0.0 } else { 255.0 };
            luma(p) * a + bg * (1.0 - a)
        })
        .collect();

    // Integral image for the local mean.
    let stride = w + 1;
    let mut integral = vec![0.0f64; stride * (h + 1)];
    for y in 0..h {
        let mut row = 0.0;
        for x in 0..w {
            row += gray[y * w + x];
            integral[(y + 1) * stride + x + 1] = integral[y * stride + x + 1] + row;
        }
    }
    let window = ((w.min(h) / 8) | 1).max(15);
    let half = window / 2;
    let mut out = RgbaImage::new(w as u32, h as u32);
    for y in 0..h {
        for x in 0..w {
            let (x0, x1) = (x.saturating_sub(half), (x + half + 1).min(w));
            let (y0, y1) = (y.saturating_sub(half), (y + half + 1).min(h));
            let area = ((x1 - x0) * (y1 - y0)) as f64;
            let total = integral[y1 * stride + x1]
                - integral[y0 * stride + x1]
                - integral[y1 * stride + x0]
                + integral[y0 * stride + x0];
            let local_mean = total / area;
            let g = gray[y * w + x];
            let ink = if on_black {
                // Light lines on a dark ground: mirror the rule.
                let g = 255.0 - g;
                let mean = 255.0 - local_mean;
                g <= ALWAYS_INK_LUMA || (g < mean * (1.0 - ADAPTIVE_T) && g < NEVER_INK_LUMA)
            } else {
                g <= ALWAYS_INK_LUMA || (g < local_mean * (1.0 - ADAPTIVE_T) && g < NEVER_INK_LUMA)
            };
            out.put_pixel(x as u32, y as u32, if ink { INK } else { PAPER });
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn harden_alpha_makes_alpha_binary_and_repairs_the_fringe() {
        // Red disc-ish block with a contaminated (dark) semi-transparent ring.
        let mut img = RgbaImage::from_pixel(9, 9, Rgba([0, 0, 0, 0]));
        for y in 2..7 {
            for x in 2..7 {
                let edge = x == 2 || x == 6 || y == 2 || y == 6;
                img.put_pixel(
                    x,
                    y,
                    if edge {
                        Rgba([60, 10, 10, 150]) // dark, half transparent
                    } else {
                        Rgba([220, 30, 30, 255])
                    },
                );
            }
        }
        img.put_pixel(0, 0, Rgba([255, 255, 255, 20])); // faint speck: must vanish
        harden_alpha(&mut img);
        assert!(img.pixels().all(|p| p[3] == 0 || p[3] == 255));
        assert_eq!(*img.get_pixel(0, 0), Rgba([0, 0, 0, 0]));
        // The ring is kept (alpha 150 >= 128) and now has the interior color, not the dark one.
        let ring = img.get_pixel(2, 4);
        assert_eq!(ring[3], 255);
        assert!(ring[0] > 200 && ring[1] < 60, "{ring:?}");
        assert_eq!(*img.get_pixel(4, 4), Rgba([220, 30, 30, 255]));
    }

    #[test]
    fn harden_alpha_leaves_opaque_images_alone() {
        let img = RgbaImage::from_fn(5, 5, |x, y| Rgba([x as u8 * 40, y as u8 * 40, 7, 255]));
        let mut copy = img.clone();
        harden_alpha(&mut copy);
        assert_eq!(copy, img);
    }

    #[test]
    fn median_removes_isolated_noise_but_keeps_edges() {
        let mut img = RgbaImage::from_fn(12, 12, |x, _| {
            if x < 6 {
                Rgba([200, 0, 0, 255])
            } else {
                Rgba([0, 0, 200, 255])
            }
        });
        img.put_pixel(2, 5, Rgba([255, 255, 255, 255])); // salt
        let out = median3(&img);
        assert_eq!(*out.get_pixel(2, 5), Rgba([200, 0, 0, 255]));
        assert_eq!(*out.get_pixel(5, 5), Rgba([200, 0, 0, 255]));
        assert_eq!(*out.get_pixel(6, 5), Rgba([0, 0, 200, 255]));
    }

    #[test]
    fn downscale_blocks_recovers_the_native_sprite() {
        let small = RgbaImage::from_fn(5, 4, |x, y| Rgba([(x * 50) as u8, (y * 60) as u8, 9, 255]));
        let big = image::imageops::resize(&small, 50, 40, image::imageops::Nearest);
        assert_eq!(downscale_blocks(&big, 10), small);
        assert_eq!(downscale_blocks(&big, 1), big);
    }

    #[test]
    fn lineart_binarization_survives_uneven_lighting() {
        // Dark strokes on a page that goes from bright to dim, plus a big solid black square.
        let mut img = RgbaImage::from_fn(200, 200, |x, _| {
            let page = 250 - (x as i32 * 90 / 200);
            Rgba([page as u8, page as u8, page as u8, 255])
        });
        for x in 20..180 {
            for dy in 0..3 {
                let page = img.get_pixel(x, 40 + dy)[0];
                let ink = (page as f64 * 0.45) as u8;
                img.put_pixel(x, 40 + dy, Rgba([ink, ink, ink, 255]));
            }
        }
        for y in 100..180 {
            for x in 100..180 {
                img.put_pixel(x, y, Rgba([5, 5, 5, 255]));
            }
        }
        let bw = binarize_lineart(&img);
        assert!(bw.pixels().all(|p| *p == INK || *p == PAPER));
        // Stroke is ink at both ends, page between strokes is paper.
        assert_eq!(*bw.get_pixel(30, 41), INK);
        assert_eq!(*bw.get_pixel(170, 41), INK);
        assert_eq!(*bw.get_pixel(30, 60), PAPER);
        assert_eq!(*bw.get_pixel(170, 60), PAPER);
        // The solid square keeps its interior.
        assert_eq!(*bw.get_pixel(140, 140), INK);
    }

    #[test]
    fn lineart_on_a_transparent_background_keeps_dark_lines() {
        let mut img = RgbaImage::from_pixel(60, 60, Rgba([0, 0, 0, 0]));
        for x in 10..50 {
            img.put_pixel(x, 30, Rgba([0, 0, 0, 255]));
        }
        let bw = binarize_lineart(&img);
        assert_eq!(*bw.get_pixel(30, 30), INK);
        assert_eq!(*bw.get_pixel(30, 10), PAPER);
    }

    #[test]
    fn light_lines_on_transparent_background_are_not_lost() {
        let mut img = RgbaImage::from_pixel(60, 60, Rgba([0, 0, 0, 0]));
        for x in 10..50 {
            img.put_pixel(x, 30, Rgba([255, 255, 255, 255]));
            img.put_pixel(x, 31, Rgba([255, 255, 255, 255]));
        }
        let bw = binarize_lineart(&img);
        assert_eq!(*bw.get_pixel(30, 30), INK);
        assert_eq!(*bw.get_pixel(30, 10), PAPER);
    }
}
