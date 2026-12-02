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
const ERROR_BG: Rgba<u8> = Rgba([244, 218, 218, 255]);
const ERROR_BORDER: Rgba<u8> = Rgba([185, 65, 65, 255]);
const ERROR_INK: Rgba<u8> = Rgba([140, 25, 25, 255]);
const WHITE: [u8; 3] = [255, 255, 255];
const BLACK: [u8; 3] = [0, 0, 0];
const CHECKER_DARK: [u8; 3] = [204, 204, 204];
const CHECKER_LIGHT: [u8; 3] = [255, 255, 255];

/// Result of one model in a comparison contact sheet (`--compare`).
#[derive(Debug, Clone, Copy)]
pub enum CompareRowResult<'a> {
    /// Cutout produced by the model.
    Ok(&'a RgbaImage),
    /// Error message when the model failed to open or run.
    Error(&'a str),
}

/// One row of a comparison contact sheet (`--compare`).
#[derive(Debug, Clone, Copy)]
pub struct CompareRow<'a> {
    /// Header rendered above the row (model id, device, timing or failure notice).
    pub header: &'a str,
    pub result: CompareRowResult<'a>,
}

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

/// Size of a model-comparison contact sheet for an input of `w x h` and `rows` models.
pub fn compare_size(w: u32, h: u32, rows: usize) -> (u32, u32) {
    let (pw, ph) = panel_size(w, h);
    let rows = u32::try_from(rows.max(1)).unwrap_or(u32::MAX);
    (
        GAP + 3 * (pw + GAP),
        GAP + LABEL_HEIGHT + rows * (LABEL_HEIGHT + ph + GAP),
    )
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

/// Fits `cutout` inside `(pw, ph)`: direct resize when the aspect matches, centered fit when
/// `--trim` changed the proportions.
fn fit_panel(cutout: &RgbaImage, pw: u32, ph: u32) -> RgbaImage {
    let (cw, ch) = cutout.dimensions();
    if (cw, ch) == (pw, ph) {
        return cutout.clone();
    }
    if u64::from(cw) * u64::from(ph) == u64::from(ch) * u64::from(pw) {
        return image::imageops::resize(cutout, pw, ph, FilterType::Lanczos3);
    }
    let scale = (f64::from(pw) / f64::from(cw.max(1))).min(f64::from(ph) / f64::from(ch.max(1)));
    let nw = ((f64::from(cw) * scale).round() as u32).clamp(1, pw);
    let nh = ((f64::from(ch) * scale).round() as u32).clamp(1, ph);
    let resized = image::imageops::resize(cutout, nw, nh, FilterType::Lanczos3);
    let mut canvas = RgbaImage::from_pixel(pw, ph, Rgba([0, 0, 0, 0]));
    image::imageops::replace(
        &mut canvas,
        &resized,
        i64::from((pw - nw) / 2),
        i64::from((ph - nh) / 2),
    );
    canvas
}

fn paint_panel(sheet: &mut RgbaImage, panel: &RgbaImage, ox: u32, oy: u32, col: usize) {
    for (x, y, p) in panel.enumerate_pixels() {
        let bg = match col {
            0 => WHITE,
            1 => BLACK,
            _ => checker(x, y),
        };
        sheet.put_pixel(ox + x, oy + y, blend(p, bg));
    }
}

fn paint_error_band(sheet: &mut RgbaImage, ox: u32, oy: u32, width: u32, height: u32, msg: &str) {
    for y in oy..oy + height {
        for x in ox..ox + width {
            let on_border = x == ox || y == oy || x + 1 == ox + width || y + 1 == oy + height;
            sheet.put_pixel(x, y, if on_border { ERROR_BORDER } else { ERROR_BG });
        }
    }
    let pad = 6;
    if width <= pad * 2 || height <= pad * 2 {
        return;
    }
    let inner_w = width - pad * 2;
    let scale = if height >= 28 && inner_w >= 240 { 2 } else { 1 };
    let char_w = 6 * scale;
    let line_h = 9 * scale;
    let chars_per_line = (inner_w / char_w).max(1) as usize;
    let mut y = oy + pad;
    let mut rest = msg.trim();
    while !rest.is_empty() && y + 7 * scale <= oy + height - pad {
        let take: String = rest.chars().take(chars_per_line).collect();
        let bytes_taken = take.len();
        draw_text_with(
            sheet,
            ox + pad,
            y,
            &take,
            scale,
            inner_w,
            ERROR_INK,
            normalize_label,
        );
        rest = rest[bytes_taken..].trim_start();
        y += line_h;
    }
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
        paint_panel(&mut sheet, panel, ox, oy, i);
        draw_text(&mut sheet, ox, GAP + 4, label, 2, pw);
    }
    sheet
}

/// Renders a multi-model comparison sheet: column headers (`WHITE`, `BLACK`, `CHECKER`) at the top
/// and one row per model (`header` + 3 panels, or an error banner if that model failed).
pub fn render_compare(
    base_dims: (u32, u32),
    col_labels: [&str; 3],
    rows: &[CompareRow<'_>],
) -> RgbaImage {
    let (pw, ph) = panel_size(base_dims.0, base_dims.1);
    let (sw, sh) = compare_size(base_dims.0, base_dims.1, rows.len());
    let mut sheet = RgbaImage::from_pixel(sw, sh, SHEET_BG);

    for (i, label) in col_labels.iter().enumerate() {
        let ox = GAP + i as u32 * (pw + GAP);
        draw_text(&mut sheet, ox, GAP + 4, label, 2, pw);
    }

    let full_row_w = sw - 2 * GAP;
    for (r, row) in rows.iter().enumerate() {
        let row_top = GAP + LABEL_HEIGHT + r as u32 * (LABEL_HEIGHT + ph + GAP);
        let header_scale = if row.header.chars().count() as u32 * 12 <= full_row_w {
            2
        } else {
            1
        };
        let header_y = row_top + (LABEL_HEIGHT - 7 * header_scale) / 2;
        draw_text_with(
            &mut sheet,
            GAP,
            header_y,
            row.header,
            header_scale,
            full_row_w,
            LABEL_INK,
            normalize_label,
        );

        let panel_y = row_top + LABEL_HEIGHT;
        match row.result {
            CompareRowResult::Ok(cutout) => {
                let panel = fit_panel(cutout, pw, ph);
                for i in 0..3 {
                    let ox = GAP + i as u32 * (pw + GAP);
                    paint_panel(&mut sheet, &panel, ox, panel_y, i);
                }
            }
            CompareRowResult::Error(msg) => {
                paint_error_band(&mut sheet, GAP, panel_y, full_row_w, ph, msg);
            }
        }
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
        '0' => [
            0b01110, 0b10001, 0b10011, 0b10101, 0b11001, 0b10001, 0b01110,
        ],
        '1' => [
            0b00100, 0b01100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110,
        ],
        '2' => [
            0b01110, 0b10001, 0b00001, 0b00110, 0b01000, 0b10000, 0b11111,
        ],
        '3' => [
            0b11110, 0b00001, 0b00001, 0b01110, 0b00001, 0b00001, 0b11110,
        ],
        '4' => [
            0b00010, 0b00110, 0b01010, 0b10010, 0b11111, 0b00010, 0b00010,
        ],
        '5' => [
            0b11111, 0b10000, 0b11110, 0b00001, 0b00001, 0b10001, 0b01110,
        ],
        '6' => [
            0b01110, 0b10000, 0b10000, 0b11110, 0b10001, 0b10001, 0b01110,
        ],
        '7' => [
            0b11111, 0b00001, 0b00010, 0b00100, 0b01000, 0b01000, 0b01000,
        ],
        '8' => [
            0b01110, 0b10001, 0b10001, 0b01110, 0b10001, 0b10001, 0b01110,
        ],
        '9' => [
            0b01110, 0b10001, 0b10001, 0b01111, 0b00001, 0b00001, 0b01110,
        ],
        '-' => [
            0b00000, 0b00000, 0b00000, 0b11111, 0b00000, 0b00000, 0b00000,
        ],
        '_' => [
            0b00000, 0b00000, 0b00000, 0b00000, 0b00000, 0b00000, 0b11111,
        ],
        '.' => [
            0b00000, 0b00000, 0b00000, 0b00000, 0b00000, 0b01100, 0b01100,
        ],
        ',' => [
            0b00000, 0b00000, 0b00000, 0b00000, 0b01100, 0b00100, 0b01000,
        ],
        ':' => [
            0b00000, 0b01100, 0b01100, 0b00000, 0b01100, 0b01100, 0b00000,
        ],
        '|' => [
            0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100,
        ],
        '/' => [
            0b00001, 0b00010, 0b00010, 0b00100, 0b01000, 0b01000, 0b10000,
        ],
        '(' => [
            0b00010, 0b00100, 0b01000, 0b01000, 0b01000, 0b00100, 0b00010,
        ],
        ')' => [
            0b01000, 0b00100, 0b00010, 0b00010, 0b00010, 0b00100, 0b01000,
        ],
        '+' => [
            0b00000, 0b00100, 0b00100, 0b11111, 0b00100, 0b00100, 0b00000,
        ],
        '=' => [
            0b00000, 0b00000, 0b11111, 0b00000, 0b11111, 0b00000, 0b00000,
        ],
        '!' => [
            0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b00000, 0b00100,
        ],
        '?' => [
            0b01110, 0b10001, 0b00010, 0b00100, 0b00100, 0b00000, 0b00100,
        ],
        '\'' => [
            0b00100, 0b00100, 0b01000, 0b00000, 0b00000, 0b00000, 0b00000,
        ],
        '%' => [
            0b11001, 0b11010, 0b00010, 0b00100, 0b01000, 0b01011, 0b10011,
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

/// Normalizes letters, digits and basic punctuation for compare headers and error banners.
fn normalize_label(c: char) -> char {
    match c {
        '0'..='9'
        | '-'
        | '_'
        | '.'
        | ','
        | ':'
        | '|'
        | '/'
        | '('
        | ')'
        | '+'
        | '='
        | '!'
        | '?'
        | '\''
        | '%' => c,
        other => normalize(other),
    }
}

/// Draws `text` (uppercase letters; everything else is a gap) with its top-left corner at
/// `(x, y)`, magnified `scale` times and clipped to `max_width` pixels.
pub fn draw_text(img: &mut RgbaImage, x: u32, y: u32, text: &str, scale: u32, max_width: u32) {
    draw_text_with(img, x, y, text, scale, max_width, LABEL_INK, normalize);
}

#[allow(clippy::too_many_arguments)]
fn draw_text_with(
    img: &mut RgbaImage,
    x: u32,
    y: u32,
    text: &str,
    scale: u32,
    max_width: u32,
    ink: Rgba<u8>,
    map_char: fn(char) -> char,
) {
    let advance = 6 * scale;
    for (i, c) in text.chars().enumerate() {
        let gx = x + i as u32 * advance;
        if gx + 5 * scale > x + max_width {
            break;
        }
        for (row, bits) in glyph(map_char(c)).iter().enumerate() {
            for col in 0..5u32 {
                if bits & (1 << (4 - col)) == 0 {
                    continue;
                }
                for dy in 0..scale {
                    for dx in 0..scale {
                        let (px, py) = (gx + col * scale + dx, y + row as u32 * scale + dy);
                        if px < img.width() && py < img.height() {
                            img.put_pixel(px, py, ink);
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

    #[test]
    fn compare_sheet_has_expected_size_and_one_row_per_model() {
        let cut_a = cutout();
        let mut cut_b = cutout();
        cut_b.put_pixel(20, 15, Rgba([20, 220, 20, 255]));
        let rows = [
            CompareRow {
                header: "model-a | webgpu | 1.20 s",
                result: CompareRowResult::Ok(&cut_a),
            },
            CompareRow {
                header: "model-b | failed",
                result: CompareRowResult::Error("WebGPU shader limit exceeded"),
            },
            CompareRow {
                header: "model-c | cpu | 3.45 s",
                result: CompareRowResult::Ok(&cut_b),
            },
        ];
        let sheet = render_compare((40, 30), ["WHITE", "BLACK", "CHECKER"], &rows);
        assert_eq!(sheet.dimensions(), compare_size(40, 30, 3));
        assert_eq!(
            sheet.dimensions(),
            (12 + 3 * (40 + 12), 12 + 24 + 3 * (24 + 30 + 12))
        );
        // Row 0 panel 0 pixel (20, 15) is red; row 1 shows the error banner; row 2 is green.
        let panel_y = |r: u32| GAP + LABEL_HEIGHT + r * (LABEL_HEIGHT + 30 + GAP) + LABEL_HEIGHT;
        assert_eq!(
            *sheet.get_pixel(GAP + 20, panel_y(0) + 15),
            Rgba([220, 20, 20, 255])
        );
        assert_eq!(*sheet.get_pixel(GAP, panel_y(1)), ERROR_BORDER);
        assert_eq!(
            *sheet.get_pixel(GAP + 20, panel_y(2) + 15),
            Rgba([20, 220, 20, 255])
        );
    }
}
