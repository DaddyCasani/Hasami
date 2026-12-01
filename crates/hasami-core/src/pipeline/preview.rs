//! Preview sheet for a cutout: the same image on white, black and a checkerboard, side by
//! side, each panel with a short label. It makes edge halos and holes obvious at a glance.

use image::{Rgba, RgbaImage, imageops::FilterType};

/// Largest side of one panel; bigger cutouts are scaled down (never up).
pub const MAX_PANEL_SIDE: u32 = 480;
/// Space around and between panels.
pub const GAP: u32 = 12;
/// Height reserved for the label above each panel.
pub const LABEL_HEIGHT: u32 = 24;
/// Side of a checkerboard square.
pub const CHECKER_SQUARE: u32 = 8;

const SHEET_BG: Rgba<u8> = Rgba([200, 200, 200, 255]);
const LABEL_INK: Rgba<u8> = Rgba([30, 30, 30, 255]);
const WHITE: [u8; 3] = [255, 255, 255];
const BLACK: [u8; 3] = [0, 0, 0];
const CHECKER_DARK: [u8; 3] = [204, 204, 204];
const CHECKER_LIGHT: [u8; 3] = [255, 255, 255];

/// Panel size for a `w x h` cutout.
pub fn panel_size(w: u32, h: u32) -> (u32, u32) {
    let longest = w.max(h).max(1);
    if longest <= MAX_PANEL_SIDE {
        return (w.max(1), h.max(1));
    }
    let scale = f64::from(MAX_PANEL_SIDE) / f64::from(longest);
    (
        ((f64::from(w) * scale).round() as u32).max(1),
        ((f64::from(h) * scale).round() as u32).max(1),
    )
}

/// Size of the whole sheet for a `w x h` cutout.
pub fn preview_size(w: u32, h: u32) -> (u32, u32) {
    let (pw, ph) = panel_size(w, h);
    (GAP + 3 * (pw + GAP), GAP + LABEL_HEIGHT + ph + GAP)
}

/// Background color of the checkerboard at `(x, y)`.
fn checker(x: u32, y: u32) -> [u8; 3] {
    if (x / CHECKER_SQUARE + y / CHECKER_SQUARE).is_multiple_of(2) {
        CHECKER_DARK
    } else {
        CHECKER_LIGHT
    }
}

fn blend(fg: &Rgba<u8>, bg: [u8; 3]) -> Rgba<u8> {
    let a = u32::from(fg[3]);
    let mix = |c: usize| ((u32::from(fg[c]) * a + u32::from(bg[c]) * (255 - a) + 127) / 255) as u8;
    Rgba([mix(0), mix(1), mix(2), 255])
}

/// Renders the sheet. `labels` are the texts for the white, black and checkerboard panels
/// (see [`draw_text`] for the supported characters).
pub fn render_preview(cutout: &RgbaImage, labels: [&str; 3]) -> RgbaImage {
    let (pw, ph) = panel_size(cutout.width(), cutout.height());
    let scaled;
    let panel = if cutout.dimensions() == (pw, ph) {
        cutout
    } else {
        scaled = image::imageops::resize(cutout, pw, ph, FilterType::Lanczos3);
        &scaled
    };

    let (sw, sh) = preview_size(cutout.width(), cutout.height());
    let mut sheet = RgbaImage::from_pixel(sw, sh, SHEET_BG);
    for (i, label) in labels.iter().enumerate() {
        let ox = GAP + i as u32 * (pw + GAP);
        let oy = GAP + LABEL_HEIGHT;
        for (x, y, p) in panel.enumerate_pixels() {
            let bg = match i {
                0 => WHITE,
                1 => BLACK,
                _ => checker(x, y),
            };
            sheet.put_pixel(ox + x, oy + y, blend(p, bg));
        }
        draw_text(&mut sheet, ox, GAP + 4, label, 2, pw);
    }
    sheet
}

/// 5x7 bitmap glyph (rows top to bottom, 5 bits each, bit 4 = leftmost column).
fn glyph(c: char) -> [u8; 7] {
    match c {
        'A' => [
            0b01110, 0b10001, 0b10001, 0b11111, 0b10001, 0b10001, 0b10001,
        ],
        'B' => [
            0b11110, 0b10001, 0b10001, 0b11110, 0b10001, 0b10001, 0b11110,
        ],
        'C' => [
            0b01110, 0b10001, 0b10000, 0b10000, 0b10000, 0b10001, 0b01110,
        ],
        'D' => [
            0b11110, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b11110,
        ],
        'E' => [
            0b11111, 0b10000, 0b10000, 0b11110, 0b10000, 0b10000, 0b11111,
        ],
        'F' => [
            0b11111, 0b10000, 0b10000, 0b11110, 0b10000, 0b10000, 0b10000,
        ],
        'G' => [
            0b01110, 0b10001, 0b10000, 0b10111, 0b10001, 0b10001, 0b01111,
        ],
        'H' => [
            0b10001, 0b10001, 0b10001, 0b11111, 0b10001, 0b10001, 0b10001,
        ],
        'I' => [
            0b01110, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110,
        ],
        'J' => [
            0b00111, 0b00010, 0b00010, 0b00010, 0b00010, 0b10010, 0b01100,
        ],
        'K' => [
            0b10001, 0b10010, 0b10100, 0b11000, 0b10100, 0b10010, 0b10001,
        ],
        'L' => [
            0b10000, 0b10000, 0b10000, 0b10000, 0b10000, 0b10000, 0b11111,
        ],
        'M' => [
            0b10001, 0b11011, 0b10101, 0b10101, 0b10001, 0b10001, 0b10001,
        ],
        'N' => [
            0b10001, 0b11001, 0b10101, 0b10101, 0b10011, 0b10001, 0b10001,
        ],
        'O' => [
            0b01110, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01110,
        ],
        'P' => [
            0b11110, 0b10001, 0b10001, 0b11110, 0b10000, 0b10000, 0b10000,
        ],
        'Q' => [
            0b01110, 0b10001, 0b10001, 0b10001, 0b10101, 0b10010, 0b01101,
        ],
        'R' => [
            0b11110, 0b10001, 0b10001, 0b11110, 0b10100, 0b10010, 0b10001,
        ],
        'S' => [
            0b01111, 0b10000, 0b10000, 0b01110, 0b00001, 0b00001, 0b11110,
        ],
        'T' => [
            0b11111, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100,
        ],
        'U' => [
            0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01110,
        ],
        'V' => [
            0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01010, 0b00100,
        ],
        'W' => [
            0b10001, 0b10001, 0b10001, 0b10101, 0b10101, 0b10101, 0b01010,
        ],
        'X' => [
            0b10001, 0b10001, 0b01010, 0b00100, 0b01010, 0b10001, 0b10001,
        ],
        'Y' => [
            0b10001, 0b10001, 0b01010, 0b00100, 0b00100, 0b00100, 0b00100,
        ],
        'Z' => [
            0b11111, 0b00001, 0b00010, 0b00100, 0b01000, 0b10000, 0b11111,
        ],
        _ => [0; 7],
    }
}

/// Uppercase ASCII letter for `c` (accents dropped), or a space for anything unsupported.
fn normalize(c: char) -> char {
    match c {
        'a'..='z' => c.to_ascii_uppercase(),
        'A'..='Z' => c,
        'á' | 'à' | 'â' | 'ä' | 'Á' | 'À' | 'Â' | 'Ä' => 'A',
        'é' | 'è' | 'ê' | 'ë' | 'É' | 'È' | 'Ê' | 'Ë' => 'E',
        'í' | 'ì' | 'î' | 'ï' | 'Í' | 'Ì' | 'Î' | 'Ï' => 'I',
        'ó' | 'ò' | 'ô' | 'ö' | 'Ó' | 'Ò' | 'Ô' | 'Ö' => 'O',
        'ú' | 'ù' | 'û' | 'ü' | 'Ú' | 'Ù' | 'Û' | 'Ü' => 'U',
        'ñ' | 'Ñ' => 'N',
        _ => ' ',
    }
}

/// Draws `text` (uppercase letters; everything else is a gap) with its top-left corner at
/// `(x, y)`, magnified `scale` times and clipped to `max_width` pixels.
pub fn draw_text(img: &mut RgbaImage, x: u32, y: u32, text: &str, scale: u32, max_width: u32) {
    let advance = 6 * scale;
    for (i, c) in text.chars().enumerate() {
        let gx = x + i as u32 * advance;
        if gx + 5 * scale > x + max_width {
            break;
        }
        for (row, bits) in glyph(normalize(c)).iter().enumerate() {
            for col in 0..5u32 {
                if bits & (1 << (4 - col)) == 0 {
                    continue;
                }
                for dy in 0..scale {
                    for dx in 0..scale {
                        let (px, py) = (gx + col * scale + dx, y + row as u32 * scale + dy);
                        if px < img.width() && py < img.height() {
                            img.put_pixel(px, py, LABEL_INK);
                        }
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 40x30 with a red disc-ish block in the middle and a transparent border.
    fn cutout() -> RgbaImage {
        let mut img = RgbaImage::from_pixel(40, 30, Rgba([0, 0, 0, 0]));
        for y in 8..22 {
            for x in 10..30 {
                img.put_pixel(x, y, Rgba([220, 20, 20, 255]));
            }
        }
        // A half-transparent pixel to check blending.
        img.put_pixel(5, 5, Rgba([255, 0, 0, 128]));
        img
    }

    fn panel_origin(i: u32, pw: u32) -> (u32, u32) {
        (GAP + i * (pw + GAP), GAP + LABEL_HEIGHT)
    }

    #[test]
    fn the_sheet_has_the_expected_size() {
        // 3 panels of 40x30, a gap before, between and after, and the label row above.
        let sheet = render_preview(&cutout(), ["WHITE", "BLACK", "CHECKER"]);
        assert_eq!(sheet.dimensions(), (12 + 3 * (40 + 12), 12 + 24 + 30 + 12));
        assert_eq!(sheet.dimensions(), preview_size(40, 30));
    }

    #[test]
    fn large_cutouts_are_scaled_down_and_small_ones_are_not() {
        assert_eq!(panel_size(40, 30), (40, 30));
        assert_eq!(panel_size(480, 100), (480, 100));
        assert_eq!(panel_size(4000, 3000), (480, 360));
        assert_eq!(panel_size(1000, 2000), (240, 480));
        let big = RgbaImage::from_pixel(1000, 500, Rgba([0, 0, 0, 0]));
        assert_eq!(
            render_preview(&big, ["", "", ""]).dimensions(),
            preview_size(1000, 500)
        );
    }

    #[test]
    fn the_three_backgrounds_differ() {
        let sheet = render_preview(&cutout(), ["WHITE", "BLACK", "CHECKER"]);
        // A fully transparent pixel (0, 0) of each panel shows its own background.
        let at = |i: u32, x: u32, y: u32| {
            let (ox, oy) = panel_origin(i, 40);
            *sheet.get_pixel(ox + x, oy + y)
        };
        assert_eq!(at(0, 0, 0), Rgba([255, 255, 255, 255]));
        assert_eq!(at(1, 0, 0), Rgba([0, 0, 0, 255]));
        assert_eq!(at(2, 0, 0), Rgba([204, 204, 204, 255]));
        let corners = [at(0, 0, 0), at(1, 0, 0), at(2, 0, 0)];
        assert!(corners[0] != corners[1] && corners[1] != corners[2] && corners[0] != corners[2]);
        // The checkerboard really alternates, with squares of CHECKER_SQUARE pixels.
        assert_eq!(at(2, CHECKER_SQUARE, 0), Rgba([255, 255, 255, 255]));
        assert_eq!(
            at(2, CHECKER_SQUARE, CHECKER_SQUARE),
            Rgba([204, 204, 204, 255])
        );
        // The opaque subject is identical in all three panels.
        for i in 0..3 {
            assert_eq!(at(i, 20, 15), Rgba([220, 20, 20, 255]));
        }
        // Semi-transparent pixels blend with each panel's background.
        assert_eq!(at(0, 5, 5), Rgba([255, 127, 127, 255]));
        assert_eq!(at(1, 5, 5), Rgba([128, 0, 0, 255]));
    }

    #[test]
    fn labels_are_drawn_above_each_panel_and_do_not_touch_the_images() {
        let with = render_preview(&cutout(), ["WHITE", "BLACK", "CHECKER"]);
        let without = render_preview(&cutout(), ["", "", ""]);
        let label_rows = GAP..GAP + LABEL_HEIGHT;
        let mut inked = [0usize; 3];
        for (x, y, p) in with.enumerate_pixels() {
            let q = without.get_pixel(x, y);
            if label_rows.contains(&y) {
                if p != q {
                    let panel = ((x.saturating_sub(GAP)) / (40 + GAP)).min(2) as usize;
                    inked[panel] += 1;
                }
            } else {
                assert_eq!(p, q, "only the label row may change ({x}, {y})");
            }
        }
        assert!(inked.iter().all(|&n| n > 20), "{inked:?}");
    }

    #[test]
    fn text_handles_accents_lowercase_and_unsupported_characters() {
        assert_eq!(normalize('ñ'), 'N');
        assert_eq!(normalize('é'), 'E');
        assert_eq!(normalize('z'), 'Z');
        assert_eq!(normalize('7'), ' ');
        let mut a = RgbaImage::from_pixel(60, 12, SHEET_BG);
        let mut b = a.clone();
        draw_text(&mut a, 0, 0, "Ajedréz", 1, 60);
        draw_text(&mut b, 0, 0, "AJEDREZ", 1, 60);
        assert_eq!(a, b);
        assert_ne!(a, RgbaImage::from_pixel(60, 12, SHEET_BG));
    }

    #[test]
    fn long_labels_are_clipped_to_the_panel_width() {
        let mut img = RgbaImage::from_pixel(100, 10, SHEET_BG);
        draw_text(&mut img, 0, 0, "WWWWWWWWWWWWWWWWWWWW", 1, 20);
        assert!(
            img.enumerate_pixels()
                .all(|(x, _, p)| x < 20 || *p == SHEET_BG)
        );
    }
}
