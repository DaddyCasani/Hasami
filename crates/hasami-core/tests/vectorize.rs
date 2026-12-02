//! End-to-end tests of the vectorizer on synthetic images.
//!
//! The SVG is rasterized with `resvg` (a dev-dependency only) and compared with the source.
//! Set `HASAMI_TEST_OUT` to a folder to keep the generated SVG and PNG files for inspection.

use std::{fmt::Write as _, path::PathBuf};

use hasami_core::pipeline::{
    analyze::{ImageKind, analyze},
    vectorize::{VectorizeOptions, VectorizeOutput, VectorizePreset, vectorize_rgba},
};
use image::{Rgba, RgbaImage};

const WHITE: Rgba<u8> = Rgba([255, 255, 255, 255]);
const CLEAR: Rgba<u8> = Rgba([0, 0, 0, 0]);

// --- Fixtures ----------------------------------------------------------------------------

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 32) as u32
    }
}

/// Paints an anti-aliased shape (4x4 supersampling) over what is already there.
fn paint(img: &mut RgbaImage, color: Rgba<u8>, inside: impl Fn(f64, f64) -> bool) {
    for y in 0..img.height() {
        for x in 0..img.width() {
            let mut hits = 0;
            for sy in 0..4 {
                for sx in 0..4 {
                    let fx = f64::from(x) + (f64::from(sx) + 0.5) / 4.0;
                    let fy = f64::from(y) + (f64::from(sy) + 0.5) / 4.0;
                    hits += u32::from(inside(fx, fy));
                }
            }
            if hits == 0 {
                continue;
            }
            let ca = f64::from(hits) / 16.0;
            let p = img.get_pixel_mut(x, y);
            let pa = f64::from(p[3]) / 255.0;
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

/// Three flat shapes (disc, rounded-ish box, triangle) on `background`.
fn flat_logo(size: u32, background: Rgba<u8>) -> RgbaImage {
    let mut img = RgbaImage::from_pixel(size, size, background);
    let s = f64::from(size);
    paint(&mut img, Rgba([220, 40, 40, 255]), |x, y| {
        let (dx, dy) = (x - 0.35 * s, y - 0.4 * s);
        dx * dx + dy * dy < (0.22 * s).powi(2)
    });
    paint(&mut img, Rgba([30, 90, 200, 255]), |x, y| {
        x > 0.45 * s && x < 0.85 * s && y > 0.5 * s && y < 0.8 * s
    });
    paint(&mut img, Rgba([250, 200, 30, 255]), |x, y| {
        y > 0.12 * s && y < 0.4 * s && (x - 0.7 * s).abs() < (y - 0.12 * s) * 0.6
    });
    img
}

/// Smooth shading plus grain: a stand-in for a photograph.
fn photo(w: u32, h: u32) -> RgbaImage {
    let mut rng = Rng(11);
    RgbaImage::from_fn(w, h, |x, y| {
        let (fx, fy) = (f64::from(x), f64::from(y));
        let noise = |r: &mut Rng| f64::from(r.next() % 13) - 6.0;
        let v = |base: f64, r: &mut Rng| (base + noise(r)).clamp(0.0, 255.0) as u8;
        Rgba([
            v(128.0 + 100.0 * (fx / 60.0).sin(), &mut rng),
            v(128.0 + 100.0 * (fy / 45.0).cos(), &mut rng),
            v(128.0 + 90.0 * ((fx + fy) / 80.0).sin(), &mut rng),
            255,
        ])
    })
}

/// A 16x16 symmetric sprite, enlarged with nearest-neighbor.
fn sprite(scale: u32) -> RgbaImage {
    let palette = [
        Rgba([255, 255, 255, 255]),
        Rgba([0, 0, 0, 255]),
        Rgba([200, 30, 30, 255]),
        Rgba([40, 160, 70, 255]),
        Rgba([60, 60, 220, 255]),
    ];
    let mut rng = Rng(7);
    let mut small = RgbaImage::from_pixel(16, 16, palette[0]);
    for y in 0..16 {
        for x in 0..8 {
            if !rng.next().is_multiple_of(3) {
                let c = palette[(rng.next() % 5) as usize];
                small.put_pixel(x, y, c);
                small.put_pixel(15 - x, y, c);
            }
        }
    }
    image::imageops::resize(&small, 16 * scale, 16 * scale, image::imageops::Nearest)
}

/// Thin dark strokes on white.
fn line_art(size: u32) -> RgbaImage {
    let mut img = RgbaImage::from_pixel(size, size, WHITE);
    let s = f64::from(size);
    let black = Rgba([0, 0, 0, 255]);
    paint(&mut img, black, |x, y| ((x - y) - 0.1 * s).abs() < 1.2);
    paint(&mut img, black, |x, y| {
        let r = ((x - 0.5 * s).powi(2) + (y - 0.5 * s).powi(2)).sqrt();
        (r - 0.3 * s).abs() < 1.2
    });
    img
}

/// A red ring (transparent hole) with a blue dot in the hole, on a transparent background.
fn ring(size: u32) -> RgbaImage {
    let mut img = RgbaImage::from_pixel(size, size, CLEAR);
    let s = f64::from(size);
    let r = |x: f64, y: f64| ((x - 0.5 * s).powi(2) + (y - 0.5 * s).powi(2)).sqrt();
    paint(&mut img, Rgba([200, 30, 30, 255]), |x, y| {
        (0.2 * s..0.45 * s).contains(&r(x, y))
    });
    paint(&mut img, Rgba([30, 30, 200, 255]), |x, y| r(x, y) < 0.1 * s);
    img
}

// --- Measurement -------------------------------------------------------------------------

/// Rasterizes an SVG to straight (non-premultiplied) RGBA at its declared size.
fn rasterize(svg: &str) -> RgbaImage {
    let tree =
        resvg::usvg::Tree::from_str(svg, &resvg::usvg::Options::default()).expect("the SVG parses");
    let size = tree.size().to_int_size();
    let mut pixmap = resvg::tiny_skia::Pixmap::new(size.width(), size.height()).unwrap();
    resvg::render(
        &tree,
        resvg::tiny_skia::Transform::identity(),
        &mut pixmap.as_mut(),
    );
    RgbaImage::from_fn(size.width(), size.height(), |x, y| {
        let c = pixmap.pixel(x, y).unwrap().demultiply();
        Rgba([c.red(), c.green(), c.blue(), c.alpha()])
    })
}

/// Composites over white and returns the RGB values 0..=1.
fn over_white(img: &RgbaImage) -> Vec<f64> {
    let mut v = Vec::with_capacity(img.pixels().len() * 3);
    for p in img.pixels() {
        let a = f64::from(p[3]) / 255.0;
        for c in 0..3 {
            v.push((f64::from(p[c]) / 255.0) * a + (1.0 - a));
        }
    }
    v
}

/// Mean squared error over RGB (0..=1), both images composited on white.
fn mse(a: &RgbaImage, b: &RgbaImage) -> f64 {
    assert_eq!(a.dimensions(), b.dimensions());
    let (va, vb) = (over_white(a), over_white(b));
    va.iter()
        .zip(&vb)
        .map(|(x, y)| (x - y).powi(2))
        .sum::<f64>()
        / va.len() as f64
}

fn psnr(mse: f64) -> f64 {
    if mse <= 0.0 {
        f64::INFINITY
    } else {
        10.0 * (1.0 / mse).log10()
    }
}

/// Share of pixels whose alpha is on the same side of 50% in both images.
fn alpha_agreement(a: &RgbaImage, b: &RgbaImage) -> f64 {
    assert_eq!(a.dimensions(), b.dimensions());
    let same = a
        .pixels()
        .zip(b.pixels())
        .filter(|(p, q)| (p[3] >= 128) == (q[3] >= 128))
        .count();
    same as f64 / a.pixels().len() as f64
}

fn trace(img: &RgbaImage, preset: VectorizePreset) -> VectorizeOutput {
    trace_with(img, VectorizeOptions::from_preset(preset))
}

fn trace_with(img: &RgbaImage, options: VectorizeOptions) -> VectorizeOutput {
    let stats = analyze(img).stats;
    vectorize_rgba(img, &options, Some(&stats)).expect("vectorizes")
}

/// Keeps `name.svg` (and its rasterization) when `HASAMI_TEST_OUT` is set.
fn keep(name: &str, source: &RgbaImage, out: &VectorizeOutput) {
    let Some(dir) = std::env::var_os("HASAMI_TEST_OUT") else {
        return;
    };
    let dir = PathBuf::from(dir);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join(format!("{name}.svg")), &out.svg).unwrap();
    source.save(dir.join(format!("{name}_source.png"))).unwrap();
    rasterize(&out.svg)
        .save(dir.join(format!("{name}_raster.png")))
        .unwrap();
}

/// What an SVG must not contain for Figma, and what it must.
fn figma_problems(svg: &str) -> Vec<String> {
    let mut problems = Vec::new();
    let doc = match roxmltree::Document::parse(svg) {
        Ok(d) => d,
        Err(e) => return vec![format!("not valid XML: {e}")],
    };
    let root = doc.root_element();
    if root.tag_name().name() != "svg" {
        problems.push("root is not <svg>".into());
    }
    if root.attribute("viewBox").is_none() {
        problems.push("no viewBox".into());
    }
    if !svg.trim_start().starts_with("<svg") {
        problems.push("content before <svg> (XML declaration or comment)".into());
    }
    if svg.contains("<!--") {
        problems.push("has comments".into());
    }
    let allowed = ["svg", "g", "path"];
    let mut ids = std::collections::HashSet::new();
    for node in doc.descendants().filter(roxmltree::Node::is_element) {
        let name = node.tag_name().name();
        if !allowed.contains(&name) {
            problems.push(format!("unsupported element <{name}>"));
        }
        for attr in node.attributes() {
            let a = attr.name();
            if matches!(
                a,
                "style" | "class" | "filter" | "mask" | "clip-path" | "transform"
            ) {
                problems.push(format!("<{name}> has `{a}`"));
            }
        }
        if name == "g"
            && let Some(id) = node.attribute("id")
            && !ids.insert(id.to_owned())
        {
            problems.push(format!("duplicate id {id}"));
        }
        if name == "g" && node.attribute("id").is_none() {
            problems.push("group without id".into());
        }
        if name == "path" {
            match node.attribute("fill") {
                Some(f) if f.starts_with('#') && f.len() == 7 => {}
                other => problems.push(format!("path fill is not inline hex: {other:?}")),
            }
        }
    }
    problems
}

/// Decimals of the most precise number in the path data of `svg`.
fn max_decimals(svg: &str) -> usize {
    let doc = roxmltree::Document::parse(svg).unwrap();
    let mut max = 0;
    for d in doc.descendants().filter_map(|n| n.attribute("d")) {
        let mut run = String::new();
        for ch in d.chars().chain(std::iter::once(' ')) {
            if ch.is_ascii_digit() || ch == '.' {
                run.push(ch);
            } else {
                if let Some((_, frac)) = run.split_once('.') {
                    max = max.max(frac.len());
                }
                run.clear();
            }
        }
    }
    max
}

fn fills(svg: &str) -> std::collections::BTreeSet<String> {
    roxmltree::Document::parse(svg)
        .unwrap()
        .descendants()
        .filter(|n| n.tag_name().name() == "path")
        .filter_map(|n| n.attribute("fill").map(str::to_owned))
        .collect()
}

// --- Tests -------------------------------------------------------------------------------

#[test]
fn every_preset_writes_valid_figma_friendly_xml() {
    let cases: [(VectorizePreset, RgbaImage); 5] = [
        (VectorizePreset::Logo, flat_logo(256, WHITE)),
        (VectorizePreset::Flat, flat_logo(256, WHITE)),
        (VectorizePreset::LineArt, line_art(256)),
        (VectorizePreset::PixelArt, sprite(8)),
        (VectorizePreset::PhotoPoster, photo(96, 96)),
    ];
    for (preset, img) in cases {
        let out = trace(&img, preset);
        keep(&format!("valid_{}", preset.as_str()), &img, &out);
        let problems = figma_problems(&out.svg);
        assert!(
            problems.is_empty(),
            "{}: {problems:?}\n{}",
            preset.as_str(),
            out.svg
        );
        assert!(out.shapes > 0 && out.colors > 0);
    }
}

#[test]
fn rasterized_logo_resembles_the_source() {
    let img = flat_logo(512, WHITE);
    let out = trace(&img, VectorizePreset::Logo);
    keep("logo", &img, &out);
    let raster = rasterize(&out.svg);
    assert_eq!(raster.dimensions(), img.dimensions());
    let e = mse(&img, &raster);
    println!(
        "logo: mse {e:.6}, psnr {:.1} dB, {} bytes, {} shapes, {} colors",
        psnr(e),
        out.svg.len(),
        out.shapes,
        out.colors
    );
    assert!(psnr(e) >= 28.0, "psnr {:.1} dB", psnr(e));
    assert!(out.colors <= 8);
    // The fills are the exact colors that were drawn, not averages a level or two off.
    let drawn: std::collections::BTreeSet<String> = ["#ffffff", "#dc2828", "#1e5ac8", "#fac81e"]
        .iter()
        .map(|s| (*s).to_owned())
        .collect();
    assert_eq!(fills(&out.svg), drawn);
}

#[test]
fn flat_logo_is_much_smaller_than_a_forced_photo() {
    let logo = trace(&flat_logo(256, WHITE), VectorizePreset::Logo);
    let img = photo(256, 256);
    // The classifier refuses this image; tracing it needs the explicit opt-in preset.
    assert_eq!(analyze(&img).kind, ImageKind::Photo);
    let forced = trace(&img, VectorizePreset::PhotoPoster);
    keep("photo_forced", &img, &forced);
    println!(
        "sizes: logo {} B, forced photo {} B",
        logo.svg.len(),
        forced.svg.len()
    );
    assert!(
        forced.svg.len() > 8 * logo.svg.len(),
        "logo {} B vs photo {} B",
        logo.svg.len(),
        forced.svg.len()
    );
}

#[test]
fn transparent_input_gives_no_background() {
    let img = flat_logo(256, CLEAR);
    let out = trace(&img, VectorizePreset::Logo);
    keep("logo_alpha", &img, &out);
    let raster = rasterize(&out.svg);
    // Corners and the empty band are transparent, and the shape of the alpha matches.
    for (x, y) in [(0, 0), (255, 0), (0, 255), (255, 255), (5, 128)] {
        assert_eq!(
            raster.get_pixel(x, y)[3],
            0,
            "pixel {x},{y} is not transparent"
        );
    }
    let agreement = alpha_agreement(&img, &raster);
    assert!(agreement > 0.99, "alpha agreement {agreement}");
    // No fill paints the whole canvas: every fill is one of the logo's colors.
    for fill in fills(&out.svg) {
        assert_ne!(fill, "#ffffff");
        assert_ne!(fill, "#000000");
    }
    // The alpha edge is hard in the SVG and soft in the source, which costs a few dB.
    assert!(psnr(mse(&img, &raster)) >= 26.0);
}

#[test]
fn a_few_transparent_corners_are_still_transparent() {
    // An opaque icon with only its four corners cut: the tracer alone would trace them black.
    let mut img = flat_logo(256, WHITE);
    for (cx, cy) in [(0, 0), (255, 0), (0, 255), (255, 255)] {
        for dy in 0..6 {
            for dx in 0..6 {
                let (x, y) = (
                    if cx == 0 { dx } else { 255 - dx },
                    if cy == 0 { dy } else { 255 - dy },
                );
                img.put_pixel(x, y, CLEAR);
            }
        }
    }
    let out = trace(&img, VectorizePreset::Logo);
    keep("corners", &img, &out);
    let raster = rasterize(&out.svg);
    for (x, y) in [(0, 0), (255, 0), (0, 255), (255, 255)] {
        assert_eq!(raster.get_pixel(x, y)[3], 0, "corner {x},{y}");
    }
    assert!(alpha_agreement(&img, &raster) > 0.999);
}

#[test]
fn a_hole_in_a_shape_stays_transparent() {
    let img = ring(256);
    let out = trace(&img, VectorizePreset::Logo);
    keep("ring", &img, &out);
    let raster = rasterize(&out.svg);
    assert!(raster.get_pixel(128, 128)[2] > 150, "blue dot is kept");
    // Between the dot (r < 0.1) and the ring (r from 0.2): transparent.
    assert_eq!(raster.get_pixel(128 + 38, 128)[3], 0, "the gap is filled");
    assert_eq!(raster.get_pixel(5, 5)[3], 0);
    assert!(alpha_agreement(&img, &raster) > 0.99);
}

#[test]
fn pixel_art_has_no_curves_and_matches_exactly() {
    let img = sprite(16);
    assert_eq!(analyze(&img).kind, ImageKind::PixelArt);
    let out = trace(&img, VectorizePreset::PixelArt);
    keep("sprite", &img, &out);
    assert_eq!((out.width, out.height), (256, 256));
    let doc = roxmltree::Document::parse(&out.svg).unwrap();
    assert_eq!(doc.root_element().attribute("viewBox"), Some("0 0 16 16"));
    for d in doc.descendants().filter_map(|n| n.attribute("d")) {
        for ch in d.chars().filter(char::is_ascii_alphabetic) {
            assert!(
                "MmLlHhVvZz".contains(ch),
                "pixel art path has a `{ch}` command (curves or smoothing)"
            );
        }
    }
    let raster = rasterize(&out.svg);
    let e = mse(&img, &raster);
    println!("sprite: mse {e:.6}, {} bytes", out.svg.len());
    // Anti-aliasing at the block boundaries may touch a pixel or two, never more.
    assert!(e < 0.002, "mse {e}");
    // The colors are the sprite's own, not blends.
    let allowed: std::collections::BTreeSet<String> =
        ["#ffffff", "#000000", "#c81e1e", "#28a046", "#3c3cdc"]
            .iter()
            .map(|s| (*s).to_owned())
            .collect();
    assert!(fills(&out.svg).is_subset(&allowed), "{:?}", fills(&out.svg));
}

#[test]
fn pixel_art_at_native_resolution_traces_without_scaling() {
    let img = sprite(1);
    let out = trace(&img, VectorizePreset::PixelArt);
    assert_eq!((out.width, out.height), (16, 16));
    let raster = rasterize(&out.svg);
    assert!(mse(&img, &raster) < 0.002);
}

#[test]
fn line_art_is_black_only_with_no_paper_rectangle() {
    let img = line_art(512);
    let out = trace(&img, VectorizePreset::LineArt);
    keep("lineart", &img, &out);
    assert_eq!(fills(&out.svg), ["#000000".to_owned()].into());
    let raster = rasterize(&out.svg);
    let e = mse(&img, &raster);
    println!(
        "lineart: mse {e:.6}, psnr {:.1} dB, {} bytes",
        psnr(e),
        out.svg.len()
    );
    assert!(psnr(e) >= 20.0, "psnr {:.1}", psnr(e));
    // The paper stays transparent (no white rectangle).
    assert_eq!(raster.get_pixel(10, 500)[3], 0);
}

#[test]
fn colors_flag_limits_the_palette() {
    let img = flat_logo(256, WHITE);
    let mut options = VectorizeOptions::from_preset(VectorizePreset::Flat);
    options.colors = Some(2);
    let out = trace_with(&img, options);
    assert!(
        out.colors <= 2,
        "{} colors: {:?}",
        out.colors,
        fills(&out.svg)
    );
}

#[test]
fn precision_flag_limits_decimals() {
    let img = flat_logo(256, WHITE);
    for p in [0u8, 1, 3] {
        let mut options = VectorizeOptions::from_preset(VectorizePreset::Logo);
        options.optimize.path_precision = p;
        let out = trace_with(&img, options);
        assert!(
            max_decimals(&out.svg) <= usize::from(p),
            "precision {p}: found {} decimals",
            max_decimals(&out.svg)
        );
    }
}

#[test]
fn despeckle_flag_removes_specks() {
    let mut img = flat_logo(256, WHITE);
    for (x, y) in [
        (10, 10),
        (11, 10),
        (10, 11),
        (11, 11),
        (240, 20),
        (241, 20),
        (240, 21),
    ] {
        img.put_pixel(x, y, Rgba([0, 0, 0, 255]));
    }
    let mut keep_specks = VectorizeOptions::from_preset(VectorizePreset::Logo);
    keep_specks.trace.filter_speckle = 0;
    let with = trace_with(&img, keep_specks);
    let mut drop_specks = VectorizeOptions::from_preset(VectorizePreset::Logo);
    drop_specks.trace.filter_speckle = 8;
    let without = trace_with(&img, drop_specks);
    assert!(
        without.shapes < with.shapes,
        "{} shapes with despeckle 8 vs {} without",
        without.shapes,
        with.shapes
    );
}

#[test]
fn smooth_flag_does_not_make_the_file_bigger() {
    let img = flat_logo(512, WHITE);
    let plain = trace(&img, VectorizePreset::Logo);
    let mut options = VectorizeOptions::from_preset(VectorizePreset::Logo);
    options.smooth = true;
    let smooth = trace_with(&img, options);
    keep("logo_smooth", &img, &smooth);
    println!("smooth: {} B vs {} B", smooth.svg.len(), plain.svg.len());
    assert!(smooth.svg.len() <= plain.svg.len());
    assert!(psnr(mse(&img, &rasterize(&smooth.svg))) >= 26.0);
    assert!(
        smooth.svg.len() < plain.svg.len(),
        "smoothing should save nodes"
    );
}

#[test]
fn noisy_logo_still_traces_cleanly() {
    let mut img = flat_logo(256, WHITE);
    let mut rng = Rng(3);
    for p in img.pixels_mut() {
        for c in 0..3 {
            let j = (rng.next() % 5) as i32 - 2;
            p[c] = (i32::from(p[c]) + j).clamp(0, 255) as u8;
        }
    }
    let clean = trace(&flat_logo(256, WHITE), VectorizePreset::Logo);
    let out = trace(&img, VectorizePreset::Logo);
    keep("logo_noisy", &img, &out);
    assert!(out.colors <= 8);
    assert!(
        out.svg.len() < 4 * clean.svg.len(),
        "{} vs {}",
        out.svg.len(),
        clean.svg.len()
    );
    assert!(psnr(mse(&flat_logo(256, WHITE), &rasterize(&out.svg))) >= 24.0);
}

#[test]
fn reports_for_the_final_summary() {
    // Not an assertion test: prints sizes per preset when run with --nocapture.
    let mut line = String::new();
    let cases: [(&str, VectorizePreset, RgbaImage); 5] = [
        ("logo", VectorizePreset::Logo, flat_logo(512, WHITE)),
        ("flat", VectorizePreset::Flat, flat_logo(512, WHITE)),
        ("lineart", VectorizePreset::LineArt, line_art(512)),
        ("sprite", VectorizePreset::PixelArt, sprite(16)),
        ("photo", VectorizePreset::PhotoPoster, photo(256, 256)),
    ];
    for (name, preset, img) in cases {
        let out = trace(&img, preset);
        let _ = write!(line, "{name}/{}: {} B; ", preset.as_str(), out.svg.len());
    }
    println!("{line}");
}

#[test]
fn degenerate_images_return_results_or_errors_never_panics() {
    let mut rng = Rng(21);
    let mut sizes = vec![(1, 1), (2, 2), (3, 1), (1, 7), (5, 5), (9, 3)];
    sizes.push((64, 64));
    for (w, h) in sizes {
        let variants = [
            RgbaImage::from_pixel(w, h, WHITE),
            RgbaImage::from_pixel(w, h, CLEAR),
            RgbaImage::from_fn(w, h, |_, _| {
                Rgba([rng.next() as u8, rng.next() as u8, 0, 255])
            }),
            RgbaImage::from_fn(w, h, |x, _| if x % 2 == 0 { WHITE } else { CLEAR }),
        ];
        for img in variants {
            for preset in VectorizePreset::ALL {
                // Either an SVG that parses or a clean error: the call must return.
                let result = vectorize_rgba(&img, &VectorizeOptions::from_preset(preset), None);
                if let Ok(out) = result {
                    assert!(
                        roxmltree::Document::parse(&out.svg).is_ok(),
                        "{w}x{h} {}: invalid XML",
                        preset.as_str()
                    );
                }
            }
        }
    }
}
