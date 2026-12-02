//! How `analyze` holds up when the same picture is re-saved, shrunk, cropped or made noisier, and
//! on degenerate inputs. Every image is synthetic and made here: no real image is needed.
//!
//! `table` only prints every verdict (`cargo test -p hasami-core --test analyze_robustness --
//! --ignored --nocapture table`); the other tests pin down what must hold.

use hasami_core::pipeline::analyze::{
    Analysis, AnalyzeThresholds, ImageKind, analyze, analyze_with,
};
use image::{DynamicImage, Rgba, RgbaImage};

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

    /// Roughly normal, mean 0, standard deviation `sigma`.
    fn gauss(&mut self, sigma: f64) -> f64 {
        let sum: f64 = (0..4).map(|_| f64::from(self.next() % 1000) / 1000.0).sum();
        (sum - 2.0) * sigma * 1.732
    }
}

// ---------------------------------------------------------------------------------------
// Generators, one per class
// ---------------------------------------------------------------------------------------

/// Anti-aliased (4x4 supersampling) shape painted over what is there.
fn paint(img: &mut RgbaImage, color: Rgba<u8>, inside: impl Fn(f64, f64) -> bool) {
    for y in 0..img.height() {
        for x in 0..img.width() {
            let hits = (0..16)
                .filter(|i| {
                    inside(
                        f64::from(x) + (f64::from(i % 4) + 0.5) / 4.0,
                        f64::from(y) + (f64::from(i / 4) + 0.5) / 4.0,
                    )
                })
                .count();
            if hits == 0 {
                continue;
            }
            let a = hits as f64 / 16.0;
            let p = img.get_pixel_mut(x, y);
            for c in 0..3 {
                p[c] = (f64::from(color[c]) * a + f64::from(p[c]) * (1.0 - a)).round() as u8;
            }
            p[3] = 255;
        }
    }
}

fn logo(size: u32) -> RgbaImage {
    let mut img = RgbaImage::from_pixel(size, size, WHITE);
    let s = f64::from(size);
    paint(&mut img, Rgba([220, 40, 40, 255]), |x, y| {
        (x - 0.35 * s).powi(2) + (y - 0.4 * s).powi(2) < (0.22 * s).powi(2)
    });
    paint(&mut img, Rgba([30, 90, 200, 255]), |x, y| {
        x > 0.45 * s && x < 0.85 * s && y > 0.5 * s && y < 0.8 * s
    });
    paint(&mut img, Rgba([250, 200, 30, 255]), |x, y| {
        y > 0.12 * s && y < 0.4 * s && (x - 0.7 * s).abs() < (y - 0.12 * s) * 0.6
    });
    img
}

/// Fourteen flat colors filling the whole canvas: a patchwork of regions and a disc.
fn flat_illustration(size: u32) -> RgbaImage {
    let palette: [[u8; 3]; 14] = [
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
        [250, 245, 235],
        [30, 80, 140],
        [190, 60, 100],
    ];
    let s = f64::from(size);
    RgbaImage::from_fn(size, size, |x, y| {
        let (fx, fy) = (f64::from(x) / s, f64::from(y) / s);
        let cell = ((fx * 3.0) as usize) * 3 + ((fy * 3.0) as usize) * 5;
        let index = if (fx - 0.5).powi(2) + (fy - 0.5).powi(2) < 0.04 {
            13 - cell % 3
        } else {
            cell % 11
        };
        let [r, g, b] = palette[index];
        Rgba([r, g, b, 255])
    })
}

fn line_art(size: u32) -> RgbaImage {
    let mut img = RgbaImage::from_pixel(size, size, WHITE);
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

fn pixel_art(scale: u32) -> RgbaImage {
    let palette = [
        BLACK,
        WHITE,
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
                small.put_pixel(15 - x, y, c);
            }
        }
    }
    image::imageops::resize(&small, 16 * scale, 16 * scale, image::imageops::Nearest)
}

/// Digital art: a sky that fades smoothly, a sun, a figure with a sharp outline and soft shading,
/// and a large flat ground. No grain.
fn illustration(size: u32) -> RgbaImage {
    let s = f64::from(size);
    RgbaImage::from_fn(size, size, |x, y| {
        let (fx, fy) = (f64::from(x) / s, f64::from(y) / s);
        let rgb = if fy > 0.7 {
            [70.0, 110.0, 70.0]
        } else if (fx - 0.78).powi(2) + (fy - 0.2).powi(2) < 0.01 {
            [252.0, 214.0, 90.0]
        } else if (fx - 0.35).powi(2) / 0.04 + (fy - 0.5).powi(2) / 0.07 < 1.0 {
            // Soft shading inside a sharp outline.
            let d = ((fx - 0.3).powi(2) / 0.04 + (fy - 0.42).powi(2) / 0.07).min(1.0);
            [225.0 - 70.0 * d, 110.0 - 40.0 * d, 90.0 - 30.0 * d]
        } else if fx > 0.62 && fx < 0.72 && fy > 0.4 && fy < 0.8 {
            [40.0, 40.0, 60.0]
        } else {
            let t = fy / 0.7;
            [40.0 + 190.0 * t, 90.0 + 130.0 * t, 255.0 - 135.0 * t]
        };
        Rgba([rgb[0] as u8, rgb[1] as u8, rgb[2] as u8, 255])
    })
}

/// A photograph stand-in: layered smooth fields, texture at several scales and sensor grain.
fn photo(size: u32, seed: u64) -> RgbaImage {
    let mut rng = Rng(seed);
    // Random waves at a few frequencies for each channel.
    let waves: Vec<[f64; 4]> = (0..24)
        .map(|i| {
            let f = 1.0 + f64::from(i % 8) * 2.5;
            [
                f * (0.5 + f64::from(rng.next() % 100) / 100.0),
                f * (0.5 + f64::from(rng.next() % 100) / 100.0),
                f64::from(rng.next() % 628) / 100.0,
                f64::from(rng.next() % 100) / 100.0 + 0.2,
            ]
        })
        .collect();
    let s = f64::from(size);
    RgbaImage::from_fn(size, size, |x, y| {
        let (fx, fy) = (f64::from(x) / s, f64::from(y) / s);
        let mut px = [0.0; 3];
        for (c, v) in px.iter_mut().enumerate() {
            let mut acc = 0.0;
            for w in waves.iter().skip(c).step_by(3) {
                acc += w[3]
                    * (w[0] * fx * std::f64::consts::TAU
                        + w[1] * fy * std::f64::consts::TAU
                        + w[2])
                        .sin()
                    / (1.0 + w[0] / 6.0);
            }
            *v = 128.0 + 38.0 * acc + rng.gauss(4.5);
        }
        Rgba([
            px[0].clamp(0.0, 255.0) as u8,
            px[1].clamp(0.0, 255.0) as u8,
            px[2].clamp(0.0, 255.0) as u8,
            255,
        ])
    })
}

// ---------------------------------------------------------------------------------------
// Variations
// ---------------------------------------------------------------------------------------

fn jpeg(img: &RgbaImage, quality: u8) -> RgbaImage {
    let rgb = DynamicImage::ImageRgba8(img.clone()).to_rgb8();
    let mut bytes = Vec::new();
    image::codecs::jpeg::JpegEncoder::new_with_quality(&mut bytes, quality)
        .encode_image(&rgb)
        .unwrap();
    image::load_from_memory_with_format(&bytes, image::ImageFormat::Jpeg)
        .unwrap()
        .to_rgba8()
}

fn half(img: &RgbaImage) -> RgbaImage {
    image::imageops::resize(
        img,
        img.width() / 2,
        img.height() / 2,
        image::imageops::FilterType::Triangle,
    )
}

fn half_nearest(img: &RgbaImage) -> RgbaImage {
    image::imageops::resize(
        img,
        img.width() / 2,
        img.height() / 2,
        image::imageops::FilterType::Nearest,
    )
}

/// Gaussian noise of standard deviation `sigma` levels on every channel.
fn noisy(img: &RgbaImage, sigma: f64, seed: u64) -> RgbaImage {
    let mut rng = Rng(seed);
    let mut out = img.clone();
    for p in out.pixels_mut() {
        for c in 0..3 {
            let v = f64::from(p[c]) + rng.gauss(sigma);
            p[c] = v.round().clamp(0.0, 255.0) as u8;
        }
    }
    out
}

/// The central 70 % of the image.
fn crop(img: &RgbaImage) -> RgbaImage {
    let (w, h) = (img.width() * 7 / 10, img.height() * 7 / 10);
    image::imageops::crop_imm(img, img.width() / 10, img.height() / 10, w, h).to_image()
}

type Variation = (&'static str, fn(&RgbaImage) -> RgbaImage);

const VARIATIONS: [Variation; 9] = [
    ("original", |i| i.clone()),
    ("jpeg q95", |i| jpeg(i, 95)),
    ("jpeg q80", |i| jpeg(i, 80)),
    ("jpeg q60", |i| jpeg(i, 60)),
    ("half size", half),
    ("half nearest", half_nearest),
    ("light noise", |i| noisy(i, 0.6, 3)),
    ("grain 1.5", |i| noisy(i, 1.5, 3)),
    ("crop 70%", crop),
];

fn classes() -> Vec<(ImageKind, RgbaImage)> {
    vec![
        (ImageKind::Logo, logo(256)),
        (ImageKind::FlatIllustration, flat_illustration(256)),
        (ImageKind::LineArt, line_art(256)),
        (ImageKind::PixelArt, pixel_art(16)),
        (ImageKind::Illustration, illustration(384)),
        (ImageKind::Photo, photo(384, 21)),
    ]
}

fn verdict(a: &Analysis) -> String {
    format!(
        "{} {:.2}",
        a.kind.as_str(),
        a.candidates.first().map_or(0.0, |c| c.score)
    )
}

/// Combinations the classifier is not expected to keep, and why. Anything not listed here must
/// keep its class (see `docs/ANALYZE.md`).
fn excused(kind: ImageKind, variation: &str) -> Option<&'static str> {
    match (kind, variation) {
        (ImageKind::PixelArt, "half size") => {
            Some("smooth resampling blurs the blocks: the result is no longer pixel art")
        }
        (ImageKind::PixelArt, "light noise") => {
            Some("noise destroys the exact colors and runs that define pixel art")
        }
        (
            ImageKind::Logo
            | ImageKind::FlatIllustration
            | ImageKind::PixelArt
            | ImageKind::Illustration,
            "grain 1.5",
        ) => Some("grain on a flat drawing is what a photographed or scanned print looks like"),
        _ => None,
    }
}

/// Same class, or an honest `uncertain` that still lists the right class among the two readings.
fn holds(expected: ImageKind, a: &Analysis) -> bool {
    a.kind == expected
        || (a.kind == ImageKind::Uncertain
            && a.candidates.iter().take(2).any(|c| c.kind == expected))
}

#[test]
#[ignore = "prints the table of verdicts"]
fn table() {
    for (kind, img) in classes() {
        println!("\n{}", kind.as_str());
        for (name, variation) in VARIATIONS {
            let a = analyze(&variation(&img));
            println!(
                "  {name:<12} -> {:<28} conf {:.2}  flat {:.2} noise {:.1} soft {:.2} edges {:.2} colors {}  {}",
                verdict(&a),
                a.confidence,
                a.stats.flat_block_ratio,
                a.stats.noise_level,
                a.stats.soft_gradient_ratio,
                a.stats.edge_density,
                a.stats.palette_colors,
                excused(kind, name).unwrap_or("")
            );
        }
    }
}

#[test]
fn every_class_survives_resaving_shrinking_noise_and_cropping() {
    let mut wrong = Vec::new();
    let mut strict = (0, 0);
    for (kind, img) in classes() {
        for (name, variation) in VARIATIONS {
            if excused(kind, name).is_some() {
                continue;
            }
            let a = analyze(&variation(&img));
            strict.1 += 1;
            strict.0 += usize::from(a.kind == kind);
            if !holds(kind, &a) {
                wrong.push(format!("{} / {name}: {}", kind.as_str(), verdict(&a)));
            }
        }
    }
    assert!(wrong.is_empty(), "class changed:\n{}", wrong.join("\n"));
    // An `uncertain` that keeps the right reading is allowed, but it must stay the exception.
    assert!(
        strict.0 * 10 >= strict.1 * 9,
        "only {} of {} verdicts kept the exact class",
        strict.0,
        strict.1
    );
}

#[test]
fn excused_variations_still_produce_a_valid_verdict() {
    for (kind, img) in classes() {
        for (name, variation) in VARIATIONS {
            if excused(kind, name).is_none() {
                continue;
            }
            let a = analyze(&variation(&img));
            assert!(
                (0.5..=1.0).contains(&a.confidence),
                "{name}: {}",
                a.confidence
            );
            assert!(!a.candidates.is_empty() && !a.reasons.is_empty());
        }
    }
}

/// Half illustration, half photograph: the kind of image no single class describes.
fn composite() -> RgbaImage {
    let (art, pic) = (illustration(384), photo(384, 9));
    RgbaImage::from_fn(384, 384, |x, y| {
        if x < 192 {
            *art.get_pixel(x, y)
        } else {
            *pic.get_pixel(x, y)
        }
    })
}

/// Verdicts of `base` with more and more grain, from none to clearly photographic.
fn grain_sweep(base: &RgbaImage) -> Vec<(f64, Analysis)> {
    (0..=60)
        .map(|i| {
            let sigma = f64::from(i) * 0.05;
            (sigma, analyze(&noisy(base, sigma, 5)))
        })
        .collect()
}

#[test]
fn between_a_clean_drawing_and_a_grainy_one_the_verdict_is_uncertain() {
    // Grain at the edge of what the measures can tell apart: neither a clean drawing nor clearly
    // a photograph. Somewhere along the way the classifier must say so instead of picking a side.
    for (name, base) in [("illustration", illustration(384)), ("logo", logo(256))] {
        let sweep = grain_sweep(&base);
        let uncertain: Vec<&(f64, Analysis)> = sweep
            .iter()
            .filter(|(_, a)| a.kind == ImageKind::Uncertain)
            .collect();
        assert!(!uncertain.is_empty(), "{name}: never uncertain");
        for (sigma, a) in uncertain {
            assert!(
                a.confidence < AnalyzeThresholds::default().uncertain_below,
                "{name} {sigma}"
            );
            // Two readings are offered, the second one different from the first.
            assert_ne!(a.candidates[0].kind, a.candidates[1].kind);
            assert_eq!(a.recommended_preset, None, "{name} {sigma}");
            assert!(
                a.reasons
                    .iter()
                    .any(|r| r.code == "close_call" || r.code == "mixed_signals")
            );
        }
        // Clean at one end, photograph at the other, and no going back in between.
        assert!(holds(
            if name == "logo" {
                ImageKind::Logo
            } else {
                ImageKind::Illustration
            },
            &sweep[0].1
        ));
        assert_eq!(sweep.last().unwrap().1.kind, ImageKind::Photo, "{name}");
        let first_photo = sweep
            .iter()
            .position(|(_, a)| a.kind == ImageKind::Photo)
            .unwrap();
        assert!(
            sweep[first_photo..]
                .iter()
                .all(|(_, a)| a.kind == ImageKind::Photo),
            "{name}: the verdict went back from photo as the grain grew"
        );
        // Light dither is not enough to call it a photograph.
        assert!(
            sweep
                .iter()
                .take_while(|(s, _)| *s <= 0.5)
                .all(|(_, a)| a.kind != ImageKind::Photo),
            "{name}"
        );
    }
}

#[test]
fn the_uncertainty_threshold_is_configurable() {
    let img = logo(256);
    let default = analyze(&img);
    assert_eq!(default.kind, ImageKind::Logo);
    // Demand more margin than the logo has: the verdict becomes uncertain, with the logo reading
    // first, and the class it would otherwise have had stays in the candidates.
    let strict = AnalyzeThresholds {
        uncertain_below: default.confidence + 0.05,
        ..AnalyzeThresholds::default()
    };
    let a = analyze_with(&img, &strict);
    assert_eq!(a.kind, ImageKind::Uncertain);
    assert_eq!(a.candidates[0].kind, ImageKind::Logo);
    assert!((a.confidence - default.confidence).abs() < 1e-9);
    // And accepting any margin never gives uncertain for a picture that has a best class.
    let lax = AnalyzeThresholds {
        uncertain_below: 0.0,
        ..AnalyzeThresholds::default()
    };
    assert_eq!(
        analyze_with(&composite(), &lax).kind,
        analyze(&composite()).candidates[0].kind
    );
}

// ---------------------------------------------------------------------------------------
// Degenerate inputs
// ---------------------------------------------------------------------------------------

fn assert_sane(name: &str, a: &Analysis) {
    assert!(
        (0.5..=1.0).contains(&a.confidence),
        "{name}: confidence {}",
        a.confidence
    );
    assert!(a.candidates.len() <= 6, "{name}");
    assert!(!a.reasons.is_empty(), "{name}: no reason given");
    let stats = serde_json::to_string(&a.stats).unwrap();
    assert!(
        !stats.contains("null") || stats.contains("stroke_width"),
        "{name}: {stats}"
    );
}

#[test]
fn degenerate_images_never_panic_and_always_explain_themselves() {
    let gray = |v: u8| Rgba([v, v, v, 255]);
    let cases: Vec<(&str, RgbaImage)> = vec![
        (
            "one color",
            RgbaImage::from_pixel(200, 120, Rgba([12, 200, 90, 255])),
        ),
        ("one pixel", RgbaImage::from_pixel(1, 1, WHITE)),
        (
            "two pixels",
            RgbaImage::from_fn(2, 1, |x, _| if x == 0 { WHITE } else { BLACK }),
        ),
        (
            "tiny",
            RgbaImage::from_fn(5, 5, |x, y| gray((x * 50 + y * 5) as u8)),
        ),
        (
            "one row",
            RgbaImage::from_fn(500, 1, |x, _| gray((x % 256) as u8)),
        ),
        (
            "one column",
            RgbaImage::from_fn(1, 500, |_, y| gray((y % 256) as u8)),
        ),
        (
            "very wide",
            RgbaImage::from_fn(2000, 9, |x, _| gray((x / 8) as u8)),
        ),
        (
            "fully transparent",
            RgbaImage::from_pixel(64, 64, Rgba([0, 0, 0, 0])),
        ),
        (
            "hidden color noise",
            RgbaImage::from_fn(64, 64, |x, y| Rgba([x as u8 * 4, y as u8 * 4, 9, 0])),
        ),
        (
            "half transparent",
            RgbaImage::from_fn(64, 64, |x, _| {
                Rgba([200, 30, 30, if x < 32 { 0 } else { 255 }])
            }),
        ),
        (
            "soft alpha",
            RgbaImage::from_fn(64, 64, |x, y| {
                Rgba([200, 30, 30, ((x + y) * 2).min(255) as u8])
            }),
        ),
        (
            "grayscale gradient",
            RgbaImage::from_fn(128, 128, |x, _| gray((x * 2) as u8)),
        ),
        ("black", RgbaImage::from_pixel(32, 32, BLACK)),
    ];
    for (name, img) in &cases {
        assert_sane(name, &analyze(img));
        // And with unusual thresholds.
        assert_sane(
            name,
            &analyze_with(
                img,
                &AnalyzeThresholds {
                    uncertain_below: 0.99,
                    ..AnalyzeThresholds::default()
                },
            ),
        );
    }
    // A zero-sized image is not an image, but it must not take the process down either.
    assert_sane("empty", &analyze(&RgbaImage::new(0, 0)));
}

#[test]
fn a_transparent_logo_and_its_grayscale_version_keep_their_class() {
    let mut transparent = RgbaImage::from_pixel(256, 256, Rgba([0, 0, 0, 0]));
    let s = 256.0;
    paint_over_transparent(&mut transparent, s);
    let a = analyze(&transparent);
    assert!(a.stats.has_alpha);
    assert!(holds(ImageKind::Logo, &a), "{:?}", a.kind);

    let gray = image::imageops::grayscale_alpha(&transparent);
    let gray = DynamicImage::ImageLumaA8(gray).to_rgba8();
    assert!(
        holds(ImageKind::Logo, &analyze(&gray)),
        "{:?}",
        analyze(&gray).kind
    );

    // Grayscale line art and a grayscale photograph.
    let line = DynamicImage::ImageRgba8(line_art(256))
        .grayscale()
        .to_rgba8();
    assert!(holds(ImageKind::LineArt, &analyze(&line)));
    let pic = DynamicImage::ImageRgba8(photo(384, 4))
        .grayscale()
        .to_rgba8();
    assert!(
        holds(ImageKind::Photo, &analyze(&pic)),
        "{:?}",
        analyze(&pic).kind
    );
}

fn paint_over_transparent(img: &mut RgbaImage, s: f64) {
    for y in 0..img.height() {
        for x in 0..img.width() {
            let (fx, fy) = (f64::from(x) / s, f64::from(y) / s);
            let color = if (fx - 0.4).powi(2) + (fy - 0.4).powi(2) < 0.05 {
                Some([220, 40, 40])
            } else if fx > 0.5 && fx < 0.85 && fy > 0.5 && fy < 0.8 {
                Some([30, 90, 200])
            } else {
                None
            };
            if let Some([r, g, b]) = color {
                img.put_pixel(x, y, Rgba([r, g, b, 255]));
            }
        }
    }
}
