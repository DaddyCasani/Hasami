//! Optimized export. PNG, WebP (with quality) and AVIF (with quality and speed); SVG arrives later.

use std::path::{Path, PathBuf};

use image::{
    ExtendedColorType, ImageEncoder, RgbaImage,
    codecs::png::{CompressionType, FilterType as PngFilter, PngEncoder},
};
use serde::{Deserialize, Serialize};

use crate::error::{HasamiError, Result};

/// Maximum pixels per side supported by the WebP format.
const WEBP_MAX_SIDE: u32 = 16_383;

/// Quality used for AVIF when the caller does not choose one. (WebP and the generic default
/// are 90; AVIF reaches comparable visual quality at a lower setting.)
pub const AVIF_DEFAULT_QUALITY: u8 = 80;

/// Encoder effort for AVIF: 1 = slowest and smallest, 10 = fastest and largest.
pub const AVIF_DEFAULT_SPEED: u8 = 6;

/// Quality of the AVIF alpha plane is never below this, whatever the color quality is: alpha is
/// mostly flat regions, so the extra precision is cheap, and a coarse matte edge is very visible.
const AVIF_MIN_ALPHA_QUALITY: u8 = 90;

/// Output format.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ExportFormat {
    Png,
    Webp,
    Avif,
    Svg,
}

impl ExportFormat {
    pub const fn extension(self) -> &'static str {
        match self {
            Self::Png => "png",
            Self::Webp => "webp",
            Self::Avif => "avif",
            Self::Svg => "svg",
        }
    }

    pub const fn mime(self) -> &'static str {
        match self {
            Self::Png => "image/png",
            Self::Webp => "image/webp",
            Self::Avif => "image/avif",
            Self::Svg => "image/svg+xml",
        }
    }

    /// Deduces the format from the file extension.
    pub fn from_extension(ext: &str) -> Option<Self> {
        match ext.to_ascii_lowercase().as_str() {
            "png" => Some(Self::Png),
            "webp" => Some(Self::Webp),
            "avif" => Some(Self::Avif),
            "svg" => Some(Self::Svg),
            _ => None,
        }
    }

    pub const fn is_raster(self) -> bool {
        !matches!(self, Self::Svg)
    }
}

/// Export options.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct ExportOptions {
    pub format: ExportFormat,
    /// Quality 1-100 (default 90). WebP: with 100 it is encoded **losslessly**. AVIF: always lossy,
    /// 100 is near-lossless ([`AVIF_DEFAULT_QUALITY`] is the usual choice). PNG is always lossless
    /// and ignores it.
    pub quality: u8,
}

impl Default for ExportOptions {
    fn default() -> Self {
        Self {
            format: ExportFormat::Png,
            quality: 90,
        }
    }
}

impl ExportOptions {
    pub fn validate(&self) -> Result<()> {
        if !(1..=100).contains(&self.quality) {
            return Err(HasamiError::InvalidOptions(format!(
                "quality must be between 1 and 100 (got {})",
                self.quality
            )));
        }
        Ok(())
    }
}

/// Encoder settings that do not belong to every format. Kept apart from [`ExportOptions`] so that
/// code that builds `ExportOptions` literally keeps compiling.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct EncoderTuning {
    /// AVIF effort, 1-10 ([`AVIF_DEFAULT_SPEED`]). Ignored by the other formats.
    pub avif_speed: u8,
}

impl Default for EncoderTuning {
    fn default() -> Self {
        Self {
            avif_speed: AVIF_DEFAULT_SPEED,
        }
    }
}

impl EncoderTuning {
    pub fn validate(&self) -> Result<()> {
        if !(1..=10).contains(&self.avif_speed) {
            return Err(HasamiError::InvalidOptions(format!(
                "AVIF speed must be between 1 and 10 (got {})",
                self.avif_speed
            )));
        }
        Ok(())
    }
}

/// Report of an exported file.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExportReport {
    pub path: PathBuf,
    pub format: ExportFormat,
    pub bytes: u64,
}

/// Encodes an RGBA image to bytes in the given format, with default [`EncoderTuning`].
///
/// The output is always generated from the pixel buffer: no metadata from the original image
/// is copied (EXIF, GPS, XMP, ICC profile...). Colors are written as is, without a profile
/// (AVIF declares sRGB primaries and transfer function in its container instead).
pub fn encode_image(img: &RgbaImage, opts: &ExportOptions) -> Result<Vec<u8>> {
    encode_image_tuned(img, opts, &EncoderTuning::default())
}

/// [`encode_image`] with explicit encoder settings.
pub fn encode_image_tuned(
    img: &RgbaImage,
    opts: &ExportOptions,
    tuning: &EncoderTuning,
) -> Result<Vec<u8>> {
    opts.validate()?;
    tuning.validate()?;
    match opts.format {
        ExportFormat::Png => {
            let mut buf = Vec::new();
            PngEncoder::new_with_quality(&mut buf, CompressionType::Best, PngFilter::Adaptive)
                .write_image(
                    img.as_raw(),
                    img.width(),
                    img.height(),
                    ExtendedColorType::Rgba8,
                )?;
            Ok(buf)
        }
        ExportFormat::Webp => {
            if img.width().max(img.height()) > WEBP_MAX_SIDE {
                return Err(HasamiError::InvalidOptions(format!(
                    "WebP supports at most {WEBP_MAX_SIDE}px per side ({}x{})",
                    img.width(),
                    img.height()
                )));
            }
            let encoder = webp::Encoder::from_rgba(img.as_raw(), img.width(), img.height());
            let mem = if opts.quality == 100 {
                encoder.encode_lossless()
            } else {
                encoder.encode(f32::from(opts.quality))
            };
            Ok(mem.to_vec())
        }
        ExportFormat::Avif => encode_avif(img, opts.quality, tuning.avif_speed),
        ExportFormat::Svg => Err(HasamiError::Encode(
            "SVG is written by the vectorizer, not by the raster encoder".into(),
        )),
    }
}

/// AVIF through `ravif` (rav1e, pure Rust), straight alpha, full-resolution color (4:4:4).
fn encode_avif(img: &RgbaImage, quality: u8, speed: u8) -> Result<Vec<u8>> {
    let pixels: Vec<ravif::RGBA8> = img
        .pixels()
        .map(|p| ravif::RGBA8::new(p[0], p[1], p[2], p[3]))
        .collect();
    let frame = ravif::Img::new(
        pixels.as_slice(),
        img.width() as usize,
        img.height() as usize,
    );
    // No `with_exif`: nothing from the original is carried over. The default alpha mode
    // (`UnassociatedClean`) only rewrites the color of fully transparent pixels, which nobody sees.
    let encoded = ravif::Encoder::new()
        .with_quality(f32::from(quality))
        .with_alpha_quality(f32::from(quality.max(AVIF_MIN_ALPHA_QUALITY)))
        .with_speed(speed)
        .encode_rgba(frame)
        .map_err(|e| HasamiError::Encode(format!("AVIF: {e}")))?;
    Ok(encoded.avif_file)
}

/// Creates `path` only if it does not exist (`create_new`, race-free) and writes `bytes`.
///
/// If the write fails halfway the partial file is deleted.
fn write_new(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    use std::io::Write;

    let mut file = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)?;
    if let Err(e) = file.write_all(bytes).and_then(|()| file.sync_all()) {
        drop(file);
        let _ = std::fs::remove_file(path);
        return Err(e);
    }
    Ok(())
}

fn ensure_parent_dir(out: &Path) -> Result<()> {
    if let Some(parent) = out.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent).map_err(|e| HasamiError::io(parent, e))?;
    }
    Ok(())
}

/// Encodes and writes `img` to `out` (creates intermediate directories).
///
/// **Does not overwrite**: if `out` already exists it returns [`HasamiError::OutputExists`]. To pick a
/// free name automatically use [`export_image_unique`].
pub fn export_image(img: &RgbaImage, opts: &ExportOptions, out: &Path) -> Result<ExportReport> {
    let bytes = encode_image(img, opts)?;
    ensure_parent_dir(out)?;
    match write_new(out, &bytes) {
        Ok(()) => Ok(ExportReport {
            path: out.to_path_buf(),
            format: opts.format,
            bytes: bytes.len() as u64,
        }),
        Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
            Err(HasamiError::OutputExists(out.to_path_buf()))
        }
        Err(e) => Err(HasamiError::io(out, e)),
    }
}

/// Maximum numeric suffixes tried in [`export_image_unique`].
const MAX_UNIQUE_SUFFIX: u32 = 9_999;

/// `photo_cut.png` + `n = 2` -> `photo_cut_2.png` (`n = 0` returns the path unchanged).
pub fn numbered_path(path: &Path, n: u32) -> PathBuf {
    if n == 0 {
        return path.to_path_buf();
    }
    let stem = path.file_stem().unwrap_or_default().to_string_lossy();
    let name = match path.extension() {
        Some(ext) => format!("{stem}_{n}.{}", ext.to_string_lossy()),
        None => format!("{stem}_{n}"),
    };
    path.with_file_name(name)
}

/// Like [`export_image`], but if `desired` exists it tries `_1`, `_2`... until a free name
/// is found. It never overwrites; the path actually written is in [`ExportReport::path`].
pub fn export_image_unique(
    img: &RgbaImage,
    opts: &ExportOptions,
    desired: &Path,
) -> Result<ExportReport> {
    export_image_unique_tuned(img, opts, &EncoderTuning::default(), desired)
}

/// [`export_image_unique`] with explicit encoder settings.
pub fn export_image_unique_tuned(
    img: &RgbaImage,
    opts: &ExportOptions,
    tuning: &EncoderTuning,
    desired: &Path,
) -> Result<ExportReport> {
    let bytes = encode_image_tuned(img, opts, tuning)?;
    write_unique_bytes(&bytes, opts.format, desired)
}

/// Writes already encoded `bytes` to `desired`, or to `desired_1`, `desired_2`... if that name is
/// taken: nothing is ever overwritten. This is how SVG text gets to disk.
pub fn write_unique_bytes(
    bytes: &[u8],
    format: ExportFormat,
    desired: &Path,
) -> Result<ExportReport> {
    ensure_parent_dir(desired)?;
    for n in 0..=MAX_UNIQUE_SUFFIX {
        let candidate = numbered_path(desired, n);
        match write_new(&candidate, bytes) {
            Ok(()) => {
                return Ok(ExportReport {
                    path: candidate,
                    format,
                    bytes: bytes.len() as u64,
                });
            }
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {}
            Err(e) => return Err(HasamiError::io(candidate, e)),
        }
    }
    Err(HasamiError::OutputExists(desired.to_path_buf()))
}

/// Resolves the output path for `input` and guarantees it is **never** the original file itself.
///
/// - `out == None`: `<input folder>/<name><suffix>.<ext>`.
/// - `out` is an existing directory or ends in `/`: `<out>/<name><suffix>.<ext>`.
/// - Otherwise `out` is the file path; if it has no extension the format's is added.
pub fn resolve_output_path(
    input: &Path,
    out: Option<&Path>,
    suffix: &str,
    format: ExportFormat,
) -> Result<PathBuf> {
    let stem = input
        .file_stem()
        .map_or_else(|| "output".into(), |s| s.to_string_lossy());
    let default_name = format!("{stem}{suffix}.{}", format.extension());

    let resolved = match out {
        None => input.with_file_name(&default_name),
        Some(out) => {
            let ends_with_sep = out
                .as_os_str()
                .to_string_lossy()
                .ends_with(std::path::is_separator);
            if out.is_dir() || ends_with_sep {
                out.join(&default_name)
            } else if out.extension().is_none() {
                out.with_extension(format.extension())
            } else {
                out.to_path_buf()
            }
        }
    };

    if same_file(input, &resolved) {
        return Err(HasamiError::OutputIsInput(resolved));
    }
    Ok(resolved)
}

/// `true` if both paths point to the same file (resolves symlinks and `..`).
fn same_file(a: &Path, b: &Path) -> bool {
    let canon = |p: &Path| -> Option<PathBuf> {
        if let Ok(c) = p.canonicalize() {
            return Some(c);
        }
        // The destination may not exist yet: canonicalizes the parent directory.
        let parent = p.parent().filter(|d| !d.as_os_str().is_empty());
        let parent = parent.map_or_else(|| PathBuf::from("."), Path::to_path_buf);
        Some(parent.canonicalize().ok()?.join(p.file_name()?))
    };
    match (canon(a), canon(b)) {
        (Some(a), Some(b)) => a == b,
        _ => a == b,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::Rgba;

    fn sample() -> RgbaImage {
        // Gradient with transparency: 16x16.
        RgbaImage::from_fn(16, 16, |x, y| {
            Rgba([(x * 16) as u8, (y * 16) as u8, 128, (x * 16) as u8])
        })
    }

    #[test]
    fn format_extension_roundtrip() {
        for f in [
            ExportFormat::Png,
            ExportFormat::Webp,
            ExportFormat::Avif,
            ExportFormat::Svg,
        ] {
            assert_eq!(ExportFormat::from_extension(f.extension()), Some(f));
        }
        assert_eq!(ExportFormat::from_extension("PNG"), Some(ExportFormat::Png));
        assert_eq!(ExportFormat::from_extension("gif"), None);
    }

    #[test]
    fn rejects_invalid_quality() {
        for quality in [0, 101] {
            let o = ExportOptions {
                quality,
                ..Default::default()
            };
            assert!(o.validate().is_err());
        }
    }

    #[test]
    fn png_roundtrip_is_lossless_and_keeps_alpha() {
        let img = sample();
        let bytes = encode_image(&img, &ExportOptions::default()).unwrap();
        assert_eq!(&bytes[..8], b"\x89PNG\r\n\x1a\n");
        let decoded = image::load_from_memory_with_format(&bytes, image::ImageFormat::Png)
            .unwrap()
            .to_rgba8();
        assert_eq!(decoded, img);
    }

    #[test]
    fn webp_lossless_roundtrip_at_quality_100() {
        let img = sample();
        let opts = ExportOptions {
            format: ExportFormat::Webp,
            quality: 100,
        };
        let bytes = encode_image(&img, &opts).unwrap();
        assert_eq!(&bytes[..4], b"RIFF");
        assert_eq!(&bytes[8..12], b"WEBP");
        let decoded = image::load_from_memory_with_format(&bytes, image::ImageFormat::WebP)
            .unwrap()
            .to_rgba8();
        assert_eq!(decoded.dimensions(), (16, 16));
        // Lossless: the visible pixels are identical (with alpha 0 the RGB may be lost).
        for (a, b) in img.pixels().zip(decoded.pixels()) {
            if a[3] > 0 {
                assert_eq!(a, b);
            }
        }
    }

    /// 96x96 with noise (so quality shows in the size) and a gradient alpha:
    /// opaque on the left, transparent on the right and intermediate values in the middle.
    fn noisy_with_alpha() -> RgbaImage {
        RgbaImage::from_fn(96, 96, |x, y| {
            let n = x
                .wrapping_mul(2_654_435_761)
                .wrapping_add(y.wrapping_mul(40_503))
                >> 7;
            let alpha = match x {
                0..32 => 255,
                32..64 => (255 - (x - 32) * 8) as u8, // 255 -> 7
                _ => 0,
            };
            Rgba([n as u8, (n >> 3) as u8, (n >> 5) as u8, alpha])
        })
    }

    fn webp_at(img: &RgbaImage, quality: u8) -> Vec<u8> {
        encode_image(
            img,
            &ExportOptions {
                format: ExportFormat::Webp,
                quality,
            },
        )
        .unwrap()
    }

    #[test]
    fn webp_quality_changes_the_file_size() {
        let img = noisy_with_alpha();
        let (q50, q95) = (webp_at(&img, 50), webp_at(&img, 95));
        assert!(
            q50.len() < q95.len(),
            "q50 {} !< q95 {}",
            q50.len(),
            q95.len()
        );
        // And the default quality (90) falls between both.
        let q90 = webp_at(&img, ExportOptions::default().quality);
        assert!(q50.len() < q90.len() && q90.len() < q95.len());
    }

    #[test]
    fn webp_default_quality_is_90() {
        assert_eq!(ExportOptions::default().quality, 90);
    }

    #[test]
    fn webp_keeps_alpha_at_any_quality_including_intermediate_values() {
        let img = noisy_with_alpha();
        for quality in [10, 50, 95] {
            let decoded = image::load_from_memory_with_format(
                &webp_at(&img, quality),
                image::ImageFormat::WebP,
            )
            .unwrap()
            .to_rgba8();
            assert_eq!(decoded.dimensions(), (96, 96));
            // libwebp compresses alpha losslessly by default: it matches exactly.
            for y in [0, 40, 95] {
                for x in 0..96 {
                    assert_eq!(
                        decoded.get_pixel(x, y)[3],
                        img.get_pixel(x, y)[3],
                        "quality {quality}, pixel ({x}, {y})"
                    );
                }
            }
        }
    }

    #[test]
    fn webp_is_actually_lossy_below_100() {
        let img = noisy_with_alpha();
        let decoded =
            image::load_from_memory_with_format(&webp_at(&img, 50), image::ImageFormat::WebP)
                .unwrap()
                .to_rgba8();
        // Inside the opaque area the color changes (lossy compression)...
        let differs =
            (0..32).any(|x| decoded.get_pixel(x, 20).0[..3] != img.get_pixel(x, 20).0[..3]);
        assert!(differs, "q50 should alter the RGB");
    }

    #[test]
    fn export_image_writes_file_and_creates_directories() {
        let tmp = tempfile::tempdir().unwrap();
        let out = tmp.path().join("a/b/out.png");
        let report = export_image(&sample(), &ExportOptions::default(), &out).unwrap();
        assert_eq!(report.path, out);
        assert_eq!(report.bytes, std::fs::metadata(&out).unwrap().len());
        assert_eq!(report.format, ExportFormat::Png);
    }

    // --- AVIF --------------------------------------------------------------------------------

    /// Smooth synthetic art: a diagonal color gradient inside a disc with a soft alpha edge.
    /// Nothing here is noise, so a good lossy codec must beat PNG by a wide margin.
    fn gradient_disc(side: u32) -> RgbaImage {
        let c = f64::from(side) / 2.0;
        RgbaImage::from_fn(side, side, |x, y| {
            let d = (f64::from(x) - c).hypot(f64::from(y) - c);
            let alpha = ((c - d) / 4.0).clamp(0.0, 1.0);
            let t = f64::from(x + y) / f64::from(2 * side);
            Rgba([
                (255.0 * t) as u8,
                (255.0 * (1.0 - t)) as u8,
                (90.0 + 80.0 * t) as u8,
                (255.0 * alpha) as u8,
            ])
        })
    }

    fn avif_options(quality: u8) -> ExportOptions {
        ExportOptions {
            format: ExportFormat::Avif,
            quality,
        }
    }

    fn fast() -> EncoderTuning {
        EncoderTuning { avif_speed: 10 }
    }

    #[test]
    fn avif_is_a_valid_container_with_the_right_size() {
        let img = gradient_disc(64);
        let bytes = encode_image_tuned(&img, &avif_options(80), &fast()).unwrap();

        // ISO BMFF: `ftyp` box with the `avif` brand.
        assert_eq!(&bytes[4..8], b"ftyp");
        assert_eq!(&bytes[8..12], b"avif");

        let data = avif_parse::read_avif(&mut bytes.as_slice()).unwrap();
        let meta = data.primary_item_metadata().unwrap();
        assert_eq!(
            (meta.max_frame_width.get(), meta.max_frame_height.get()),
            (64, 64)
        );
        assert_eq!(
            meta.chroma_subsampling,
            (false, false),
            "full-resolution color"
        );
        assert!(!data.premultiplied_alpha, "straight alpha");
    }

    #[test]
    fn avif_keeps_the_alpha_channel_and_drops_it_when_unused() {
        let img = gradient_disc(64);
        let bytes = encode_image_tuned(&img, &avif_options(80), &fast()).unwrap();
        let data = avif_parse::read_avif(&mut bytes.as_slice()).unwrap();
        let alpha = data
            .alpha_item_metadata()
            .unwrap()
            .expect("an image with transparency has an alpha plane");
        assert_eq!(
            (alpha.max_frame_width.get(), alpha.max_frame_height.get()),
            (64, 64)
        );
        assert!(alpha.monochrome);

        // A fully opaque image gets no alpha plane (it would only cost bytes).
        let opaque = RgbaImage::from_fn(64, 64, |x, y| Rgba([x as u8 * 4, y as u8 * 4, 9, 255]));
        let bytes = encode_image_tuned(&opaque, &avif_options(80), &fast()).unwrap();
        let data = avif_parse::read_avif(&mut bytes.as_slice()).unwrap();
        assert!(data.alpha_item.is_none());
    }

    #[test]
    fn avif_is_smaller_than_png_on_a_synthetic_gradient() {
        let img = gradient_disc(256);
        let png = encode_image(&img, &ExportOptions::default()).unwrap();
        let avif = encode_image_tuned(&img, &avif_options(AVIF_DEFAULT_QUALITY), &fast()).unwrap();
        // PNG already does well on a clean gradient, so only "smaller" is asserted here; on
        // photographic content the gap is far larger.
        assert!(
            avif.len() < png.len(),
            "AVIF {} bytes vs PNG {} bytes",
            avif.len(),
            png.len()
        );
    }

    #[test]
    fn avif_quality_trades_size_and_speed_only_changes_effort() {
        let img = gradient_disc(128);
        let low = encode_image_tuned(&img, &avif_options(20), &fast()).unwrap();
        let high = encode_image_tuned(&img, &avif_options(95), &fast()).unwrap();
        assert!(low.len() < high.len(), "{} vs {}", low.len(), high.len());

        // Every speed is valid and produces a readable file of the same dimensions.
        for speed in [1, 6, 10] {
            let tuning = EncoderTuning { avif_speed: speed };
            let bytes = encode_image_tuned(&gradient_disc(32), &avif_options(80), &tuning).unwrap();
            let data = avif_parse::read_avif(&mut bytes.as_slice()).unwrap();
            assert_eq!(
                data.primary_item_metadata().unwrap().max_frame_width.get(),
                32
            );
        }
    }

    #[test]
    fn avif_speed_out_of_range_is_rejected() {
        for speed in [0, 11] {
            let err = encode_image_tuned(
                &sample(),
                &avif_options(80),
                &EncoderTuning { avif_speed: speed },
            )
            .unwrap_err();
            assert!(matches!(err, HasamiError::InvalidOptions(_)), "{err:?}");
        }
    }

    #[test]
    fn avif_carries_no_metadata_and_no_color_profile() {
        use crate::imageio::{load_from_memory, testing::*};

        let input = jpeg_with_exif(&quadrants(), Some(6), true);
        assert!(contains(&input, SECRET.as_bytes()));
        let img = load_from_memory(&input).unwrap().to_rgba8();
        let out = encode_image_tuned(&img, &avif_options(80), &fast()).unwrap();

        assert!(!contains(&out, SECRET.as_bytes()), "EXIF text");
        assert!(!contains(&out, b"Exif"), "Exif item");
        assert!(!contains(&out, b"mime"), "XMP item");
        assert!(
            !contains(&out, b"rICC") && !contains(&out, b"prof"),
            "ICC profile"
        );
        // No `colr` box at all: the AVIF default is sRGB (BT.709 primaries, sRGB transfer, full
        // range), which is also what the AV1 stream itself declares. A profile would need a box.
        assert!(!contains(&out, b"colr"));
    }

    #[test]
    fn avif_roundtrips_through_the_unique_exporter() {
        let tmp = tempfile::tempdir().unwrap();
        let desired = tmp.path().join("a.avif");
        let img = gradient_disc(32);
        let opts = avif_options(80);
        let first = export_image_unique_tuned(&img, &opts, &fast(), &desired).unwrap();
        let second = export_image_unique_tuned(&img, &opts, &fast(), &desired).unwrap();
        assert_eq!(first.path, desired);
        assert_eq!(second.path, tmp.path().join("a_1.avif"));
        assert_eq!(first.format, ExportFormat::Avif);
        assert_eq!(first.bytes, std::fs::metadata(&desired).unwrap().len());
    }

    #[test]
    fn the_raster_encoder_refuses_svg() {
        let err = encode_image(
            &sample(),
            &ExportOptions {
                format: ExportFormat::Svg,
                quality: 90,
            },
        )
        .unwrap_err();
        assert!(matches!(err, HasamiError::Encode(_)));
    }

    #[test]
    fn default_output_sits_next_to_input() {
        let tmp = tempfile::tempdir().unwrap();
        let input = tmp.path().join("photo.jpg");
        std::fs::write(&input, b"x").unwrap();
        let out = resolve_output_path(&input, None, "_cut", ExportFormat::Webp).unwrap();
        assert_eq!(out, tmp.path().join("photo_cut.webp"));
    }

    #[test]
    fn output_directory_and_explicit_file() {
        let tmp = tempfile::tempdir().unwrap();
        let input = tmp.path().join("photo.png");
        std::fs::write(&input, b"x").unwrap();
        let dir = tmp.path().join("out");
        std::fs::create_dir(&dir).unwrap();

        // Existing directory.
        let out = resolve_output_path(&input, Some(&dir), "_cut", ExportFormat::Png).unwrap();
        assert_eq!(out, dir.join("photo_cut.png"));
        // (Not yet existing) directory given with a trailing slash.
        let new_dir = format!("{}/new/", tmp.path().display());
        let out = resolve_output_path(&input, Some(Path::new(&new_dir)), "_cut", ExportFormat::Png)
            .unwrap();
        assert_eq!(out, tmp.path().join("new").join("photo_cut.png"));
        // Explicit file.
        let file = tmp.path().join("result.webp");
        assert_eq!(
            resolve_output_path(&input, Some(&file), "_cut", ExportFormat::Webp).unwrap(),
            file
        );
        // File without extension: the format's is added.
        let bare = tmp.path().join("result");
        assert_eq!(
            resolve_output_path(&input, Some(&bare), "_cut", ExportFormat::Png).unwrap(),
            tmp.path().join("result.png")
        );
    }

    #[test]
    fn never_resolves_to_the_original_file() {
        let tmp = tempfile::tempdir().unwrap();
        let input = tmp.path().join("photo.png");
        std::fs::write(&input, b"x").unwrap();

        // Same file, even when written with `..` or through a symlink.
        let sneaky = tmp.path().join("sub/../photo.png");
        std::fs::create_dir(tmp.path().join("sub")).unwrap();
        for out in [&input, &sneaky] {
            assert!(matches!(
                resolve_output_path(&input, Some(out), "_cut", ExportFormat::Png),
                Err(HasamiError::OutputIsInput(_))
            ));
        }
        #[cfg(unix)]
        {
            let link = tmp.path().join("link.png");
            std::os::unix::fs::symlink(&input, &link).unwrap();
            assert!(matches!(
                resolve_output_path(&input, Some(&link), "_cut", ExportFormat::Png),
                Err(HasamiError::OutputIsInput(_))
            ));
        }
        // Empty suffix + same format + same folder points to the original.
        assert!(matches!(
            resolve_output_path(&input, None, "", ExportFormat::Png),
            Err(HasamiError::OutputIsInput(_))
        ));
    }

    // --- No metadata in the output -----------------------------------------------------------

    /// Chunk types of a PNG, in order.
    fn png_chunk_types(png: &[u8]) -> Vec<String> {
        assert_eq!(&png[..8], b"\x89PNG\r\n\x1a\n");
        let mut chunks = Vec::new();
        let mut at = 8;
        while at + 8 <= png.len() {
            let len = u32::from_be_bytes(png[at..at + 4].try_into().unwrap()) as usize;
            chunks.push(String::from_utf8_lossy(&png[at + 4..at + 8]).into_owned());
            at += 12 + len;
        }
        chunks
    }

    /// Chunk types of a RIFF/WebP container.
    fn webp_chunk_types(webp: &[u8]) -> Vec<String> {
        assert!(&webp[..4] == b"RIFF" && &webp[8..12] == b"WEBP");
        let mut chunks = Vec::new();
        let mut at = 12;
        while at + 8 <= webp.len() {
            let len = u32::from_le_bytes(webp[at + 4..at + 8].try_into().unwrap()) as usize;
            chunks.push(String::from_utf8_lossy(&webp[at..at + 4]).into_owned());
            at += 8 + len + (len & 1);
        }
        chunks
    }

    fn contains(haystack: &[u8], needle: &[u8]) -> bool {
        haystack.windows(needle.len()).any(|w| w == needle)
    }

    #[test]
    fn exported_files_carry_no_exif_gps_or_other_metadata() {
        use crate::imageio::{load_from_memory, testing::*};

        // Input with full EXIF (description, orientation and a GPS IFD), in JPEG, PNG and WebP.
        let inputs = [
            jpeg_with_exif(&quadrants(), Some(6), true),
            png_with_exif(&quadrants(), Some(6), true),
            webp_with_exif(&quadrants(), Some(6), true),
        ];
        for input in inputs {
            assert!(
                contains(&input, SECRET.as_bytes()),
                "the input does carry the metadata"
            );

            let img = load_from_memory(&input).unwrap().to_rgba8();
            for (format, quality) in [
                (ExportFormat::Png, 90),
                (ExportFormat::Webp, 90),
                (ExportFormat::Webp, 100),
            ] {
                let out = encode_image(&img, &ExportOptions { format, quality }).unwrap();

                assert!(!contains(&out, SECRET.as_bytes()), "{format:?}: EXIF text");
                assert!(!contains(&out, b"Exif\0\0"), "{format:?}: cabecera Exif");
                match format {
                    ExportFormat::Png => {
                        let chunks = png_chunk_types(&out);
                        // Only critical chunks (and tRNS): no eXIf, iCCP, tEXt, iTXt, zTXt, pHYs...
                        for chunk in &chunks {
                            assert!(
                                ["IHDR", "PLTE", "IDAT", "IEND", "tRNS"].contains(&chunk.as_str()),
                                "unexpected PNG chunk `{chunk}` in {chunks:?}"
                            );
                        }
                    }
                    ExportFormat::Webp => {
                        let chunks = webp_chunk_types(&out);
                        for chunk in &chunks {
                            assert!(
                                ["VP8 ", "VP8L", "VP8X", "ALPH"].contains(&chunk.as_str()),
                                "unexpected WebP chunk `{chunk}` in {chunks:?}"
                            );
                        }
                    }
                    _ => unreachable!(),
                }
            }
        }
    }

    #[test]
    fn icc_inputs_are_exported_as_plain_srgb_without_a_profile() {
        use crate::imageio::{IccOutcome, load_from_memory_with_report, testing::*};
        use image::ExtendedColorType::Rgb8;

        // Display P3 with a saturated P3 color that changes when converted to sRGB.
        let icc = moxcms::ColorProfile::new_display_p3().encode().unwrap();
        let src = image::RgbImage::from_pixel(8, 8, image::Rgb([200, 120, 100]));
        let inputs = [
            ("png", png_with_icc(src.as_raw(), 8, 8, Rgb8, &icc)),
            ("jpeg", jpeg_with_icc(&src, &icc)),
            ("webp", webp_with_metadata(&src, Some(&icc), None)),
        ];
        for (name, input) in inputs {
            assert!(
                contains(&input, b"ICC_PROFILE")
                    || contains(&input, b"iCCP")
                    || contains(&input, b"ICCP"),
                "{name}: the input does carry the profile"
            );
            let loaded = load_from_memory_with_report(&input).unwrap();
            assert_eq!(loaded.icc, IccOutcome::Converted, "{name}");
            let img = loaded.image.to_rgba8();
            let converted = img.get_pixel(0, 0).0;
            assert!(
                converted[0] > 200 && converted[1] < 120 && converted[2] < 100,
                "{name}: P3 red is more saturated in sRGB: {converted:?}"
            );

            for format in [ExportFormat::Png, ExportFormat::Webp] {
                let out = encode_image(
                    &img,
                    &ExportOptions {
                        format,
                        quality: 100,
                    },
                )
                .unwrap();
                let chunks = match format {
                    ExportFormat::Png => png_chunk_types(&out),
                    _ => webp_chunk_types(&out),
                };
                assert!(
                    !chunks.iter().any(|c| c == "iCCP"
                        || c == "ICCP"
                        || c == "sRGB"
                        || c == "gAMA"
                        || c == "cHRM"),
                    "{name} -> {format:?}: the file must carry no profile or color tags: {chunks:?}"
                );
                assert!(!contains(&out, b"ICC_PROFILE"), "{name} -> {format:?}");

                // The pixels that are written are the already converted ones (sRGB).
                let decoded = match format {
                    ExportFormat::Png => {
                        image::load_from_memory_with_format(&out, image::ImageFormat::Png)
                    }
                    _ => image::load_from_memory_with_format(&out, image::ImageFormat::WebP),
                }
                .unwrap()
                .to_rgba8();
                assert_eq!(decoded.get_pixel(0, 0).0, converted, "{name} -> {format:?}");
            }
        }
    }

    #[test]
    fn numbered_paths() {
        let p = Path::new("/o/photo_cut.png");
        assert_eq!(numbered_path(p, 0), p);
        assert_eq!(numbered_path(p, 1), Path::new("/o/photo_cut_1.png"));
        assert_eq!(numbered_path(p, 12), Path::new("/o/photo_cut_12.png"));
        assert_eq!(
            numbered_path(Path::new("/o/no_ext"), 2),
            Path::new("/o/no_ext_2")
        );
    }

    #[test]
    fn export_image_never_overwrites() {
        let tmp = tempfile::tempdir().unwrap();
        let out = tmp.path().join("a.png");
        std::fs::write(&out, b"original").unwrap();
        let err = export_image(&sample(), &ExportOptions::default(), &out).unwrap_err();
        assert!(matches!(err, HasamiError::OutputExists(_)), "{err}");
        assert_eq!(std::fs::read(&out).unwrap(), b"original");
    }

    #[test]
    fn export_image_unique_picks_the_next_free_name() {
        let tmp = tempfile::tempdir().unwrap();
        let desired = tmp.path().join("a_cut.png");
        let opts = ExportOptions::default();

        let first = export_image_unique(&sample(), &opts, &desired).unwrap();
        assert_eq!(first.path, desired);
        let second = export_image_unique(&sample(), &opts, &desired).unwrap();
        assert_eq!(second.path, tmp.path().join("a_cut_1.png"));
        // A gap: `_1` taken, `_2` free.
        let third = export_image_unique(&sample(), &opts, &desired).unwrap();
        assert_eq!(third.path, tmp.path().join("a_cut_2.png"));
        assert!(first.path.is_file() && second.path.is_file() && third.path.is_file());
    }

    #[test]
    fn export_image_unique_keeps_foreign_files_untouched() {
        let tmp = tempfile::tempdir().unwrap();
        let desired = tmp.path().join("a_cut.png");
        std::fs::write(&desired, b"from another program").unwrap();
        std::fs::write(tmp.path().join("a_cut_1.png"), b"one more").unwrap();

        let report = export_image_unique(&sample(), &ExportOptions::default(), &desired).unwrap();
        assert_eq!(report.path, tmp.path().join("a_cut_2.png"));
        assert_eq!(std::fs::read(&desired).unwrap(), b"from another program");
        assert_eq!(
            std::fs::read(tmp.path().join("a_cut_1.png")).unwrap(),
            b"one more"
        );
    }
}
