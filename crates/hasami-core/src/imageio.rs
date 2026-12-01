//! Image loading: format by content, EXIF orientation and ICC color profile.
//!
//! Photos from phones and cameras are often stored "sideways" with an EXIF orientation tag.
//! If it is not applied before processing, the model sees the rotated photo, the mask comes out
//! rotated and the result does not match what the user sees. That is why [`load_image`] applies
//! the orientation to the pixels **before** any processing.
//!
//! The same goes for color: an image with an ICC profile other than sRGB (Display P3,
//! Adobe RGB...) has pixels that mean other colors. On load they are converted to sRGB
//! (see [`IccOutcome`]); since export writes no profile, the result stays sRGB and the
//! colors look the same in any viewer.
//!
//! Export (see `pipeline::export`) always encodes from a pixel buffer, so
//! no metadata (EXIF, GPS, ICC profile, XMP) reaches the output file.

use std::{
    io::{BufRead, Seek},
    path::Path,
};

use image::{DynamicImage, ImageDecoder, ImageReader, RgbImage, RgbaImage, metadata::Orientation};
use moxcms::{ColorProfile, DataColorSpace, Layout, TransformOptions};

use crate::error::{HasamiError, Result};

/// What happened to an image's color profile when it was loaded.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum IccOutcome {
    /// The image has no ICC profile: sRGB is assumed.
    Absent,
    /// It has a profile equivalent to sRGB: the pixels are left untouched.
    AlreadySrgb,
    /// It has another profile (Display P3, Adobe RGB, gray...): the pixels were converted to sRGB.
    Converted,
    /// The profile could not be read or is not a supported kind: sRGB is assumed and loading continues.
    /// `reason` is a technical English text (for logs; the CLI shows a localized warning).
    Unsupported { reason: String },
}

/// Loaded image together with what happened to its color profile.
#[derive(Debug, Clone)]
pub struct LoadedImage {
    pub image: DynamicImage,
    pub icc: IccOutcome,
}

/// Levels per channel of the grid used to check whether a profile is equivalent to sRGB.
const PROBE_LEVELS: [u8; 6] = [0, 51, 102, 153, 204, 255];
/// Maximum difference (in 8-bit levels) to consider a profile to "be" sRGB.
const SRGB_TOLERANCE: i16 = 1;

/// Converts `img` from its `icc` profile to sRGB.
///
/// `Ok(None)` if the profile is already equivalent to sRGB (nothing to convert). Supports RGB
/// profiles (matrix/TRC or LUT) and gray ones; the rest (CMYK, Lab...) return `Err` with the reason.
fn convert_to_srgb(
    img: &DynamicImage,
    icc: &[u8],
) -> std::result::Result<Option<DynamicImage>, String> {
    let source =
        ColorProfile::new_from_slice(icc).map_err(|e| format!("unreadable ICC profile: {e}"))?;
    let srgb = ColorProfile::new_srgb();
    let options = TransformOptions::default();
    let has_alpha = img.color().has_alpha();
    let transform_error = |e: moxcms::CmsError| format!("cannot build the ICC transform: {e}");
    let size_error = || "image is too large to convert".to_owned();

    match source.color_space {
        DataColorSpace::Rgb => {
            // Is it equivalent to sRGB? It is measured instead of trusting the profile name. The same
            // transform (RGB -> RGB) is later reused for images without alpha.
            let probe = source
                .create_transform_8bit(Layout::Rgb, &srgb, Layout::Rgb, options)
                .map_err(transform_error)?;
            let samples: Vec<u8> = PROBE_LEVELS
                .iter()
                .flat_map(|&r| {
                    PROBE_LEVELS
                        .iter()
                        .flat_map(move |&g| PROBE_LEVELS.iter().flat_map(move |&b| [r, g, b]))
                })
                .collect();
            let mut mapped = vec![0u8; samples.len()];
            probe
                .transform(&samples, &mut mapped)
                .map_err(transform_error)?;
            let max_diff = samples
                .iter()
                .zip(&mapped)
                .map(|(a, b)| (i16::from(*a) - i16::from(*b)).abs())
                .max()
                .unwrap_or(0);
            if max_diff <= SRGB_TOLERANCE {
                return Ok(None);
            }

            let (w, h) = (img.width(), img.height());
            if has_alpha {
                let src = img.to_rgba8();
                let transform = source
                    .create_transform_8bit(Layout::Rgba, &srgb, Layout::Rgba, options)
                    .map_err(transform_error)?;
                let mut out = vec![0u8; src.as_raw().len()];
                transform
                    .transform(src.as_raw(), &mut out)
                    .map_err(transform_error)?;
                let out = RgbaImage::from_raw(w, h, out).ok_or_else(size_error)?;
                Ok(Some(DynamicImage::ImageRgba8(out)))
            } else {
                let src = img.to_rgb8();
                let mut out = vec![0u8; src.as_raw().len()];
                probe
                    .transform(src.as_raw(), &mut out)
                    .map_err(transform_error)?;
                let out = RgbImage::from_raw(w, h, out).ok_or_else(size_error)?;
                Ok(Some(DynamicImage::ImageRgb8(out)))
            }
        }
        DataColorSpace::Gray if img.color().channel_count() <= 2 => {
            let (w, h) = (img.width(), img.height());
            if has_alpha {
                let src = img.to_luma_alpha8();
                let transform = source
                    .create_transform_8bit(Layout::GrayAlpha, &srgb, Layout::Rgba, options)
                    .map_err(transform_error)?;
                let mut out = vec![0u8; src.as_raw().len() * 2];
                transform
                    .transform(src.as_raw(), &mut out)
                    .map_err(transform_error)?;
                let out = RgbaImage::from_raw(w, h, out).ok_or_else(size_error)?;
                Ok(Some(DynamicImage::ImageRgba8(out)))
            } else {
                let src = img.to_luma8();
                let transform = source
                    .create_transform_8bit(Layout::Gray, &srgb, Layout::Rgb, options)
                    .map_err(transform_error)?;
                let mut out = vec![0u8; src.as_raw().len() * 3];
                transform
                    .transform(src.as_raw(), &mut out)
                    .map_err(transform_error)?;
                let out = RgbImage::from_raw(w, h, out).ok_or_else(size_error)?;
                Ok(Some(DynamicImage::ImageRgb8(out)))
            }
        }
        DataColorSpace::Gray => {
            Err("a gray ICC profile on a color image is not supported".to_owned())
        }
        other => Err(format!("{other:?} ICC profiles are not supported")),
    }
}

/// Applies the `icc` profile (if any) to `img` and describes the outcome.
fn apply_icc(img: DynamicImage, icc: Option<&[u8]>) -> (DynamicImage, IccOutcome) {
    let Some(icc) = icc.filter(|p| !p.is_empty()) else {
        return (img, IccOutcome::Absent);
    };
    match convert_to_srgb(&img, icc) {
        Ok(Some(converted)) => (converted, IccOutcome::Converted),
        Ok(None) => (img, IccOutcome::AlreadySrgb),
        Err(reason) => (img, IccOutcome::Unsupported { reason }),
    }
}

/// Decodes `reader`, converts the ICC profile to sRGB and applies the EXIF orientation.
///
/// An unreadable or invalid orientation is treated as "no transform". An unsupported ICC
/// profile is not an error: sRGB is assumed and it is reflected in [`LoadedImage::icc`].
pub fn decode_with_report<R: BufRead + Seek>(reader: ImageReader<R>) -> Result<LoadedImage> {
    let mut decoder = reader.into_decoder()?;
    let orientation = decoder.orientation().unwrap_or_else(|e| {
        tracing::debug!(error = %e, "unreadable EXIF orientation; ignoring it");
        Orientation::NoTransforms
    });
    let icc = decoder.icc_profile().unwrap_or_else(|e| {
        tracing::debug!(error = %e, "unreadable ICC profile; assuming sRGB");
        None
    });
    let img = DynamicImage::from_decoder(decoder)?;

    let (mut img, icc) = apply_icc(img, icc.as_deref());
    match &icc {
        IccOutcome::Absent => {}
        IccOutcome::AlreadySrgb => {
            tracing::debug!("ICC profile is equivalent to sRGB; pixels kept")
        }
        IccOutcome::Converted => tracing::info!("converted the image from its ICC profile to sRGB"),
        IccOutcome::Unsupported { reason } => {
            tracing::info!(%reason, "unsupported ICC profile; assuming sRGB");
        }
    }

    if orientation != Orientation::NoTransforms {
        tracing::debug!(
            exif_orientation = orientation.to_exif(),
            "applying EXIF orientation"
        );
        img.apply_orientation(orientation);
    }
    Ok(LoadedImage { image: img, icc })
}

/// Like [`decode_with_report`], without the profile report.
pub fn decode_oriented<R: BufRead + Seek>(reader: ImageReader<R>) -> Result<DynamicImage> {
    decode_with_report(reader).map(|loaded| loaded.image)
}

/// Opens an image detecting the format from its content (not from the extension, so a
/// `.jpg` that is really a PNG or WebP is also read), with the color profile report.
pub fn load_image_with_report(path: &Path) -> Result<LoadedImage> {
    let reader = ImageReader::open(path)
        .and_then(ImageReader::with_guessed_format)
        .map_err(|e| HasamiError::io(path, e))?;
    decode_with_report(reader)
}

/// Opens an image: format by content, color in sRGB and EXIF orientation applied.
pub fn load_image(path: &Path) -> Result<DynamicImage> {
    load_image_with_report(path).map(|loaded| loaded.image)
}

/// Same as [`load_image_with_report`] but from memory.
pub fn load_from_memory_with_report(bytes: &[u8]) -> Result<LoadedImage> {
    let reader = ImageReader::new(std::io::Cursor::new(bytes))
        .with_guessed_format()
        .map_err(|e| HasamiError::io("<memory>", e))?;
    decode_with_report(reader)
}

/// Same as [`load_image`] but from memory.
pub fn load_from_memory(bytes: &[u8]) -> Result<DynamicImage> {
    load_from_memory_with_report(bytes).map(|loaded| loaded.image)
}

#[cfg(test)]
pub(crate) mod testing {
    //! Synthetic images with EXIF metadata (without depending on sample files).

    use image::{Rgb, RgbImage};

    /// Colors of the quadrants of the stored image (saturated, to survive JPEG).
    pub const RED: [u8; 3] = [255, 0, 0];
    pub const GREEN: [u8; 3] = [0, 255, 0];
    pub const BLUE: [u8; 3] = [0, 0, 255];
    pub const YELLOW: [u8; 3] = [255, 255, 0];

    /// Recognizable text inside the EXIF to check that it does not reach the output.
    pub const SECRET: &str = "HASAMI-SECRET-GPS-DESCRIPTION";

    /// 32x16: top-left red, top-right green, bottom-left blue, bottom-right
    /// yellow.
    pub fn quadrants() -> RgbImage {
        RgbImage::from_fn(32, 16, |x, y| {
            Rgb(match (x < 16, y < 8) {
                (true, true) => RED,
                (false, true) => GREEN,
                (true, false) => BLUE,
                (false, false) => YELLOW,
            })
        })
    }

    /// Primary color closest to `pixel`.
    pub fn classify(pixel: [u8; 3]) -> [u8; 3] {
        [RED, GREEN, BLUE, YELLOW]
            .into_iter()
            .min_by_key(|c| {
                c.iter()
                    .zip(pixel)
                    .map(|(a, b)| (i32::from(*a) - i32::from(b)).pow(2))
                    .sum::<i32>()
            })
            .unwrap()
    }

    fn put16(out: &mut Vec<u8>, v: u16) {
        out.extend_from_slice(&v.to_be_bytes());
    }

    fn put32(out: &mut Vec<u8>, v: u32) {
        out.extend_from_slice(&v.to_be_bytes());
    }

    fn entry(out: &mut Vec<u8>, tag: u16, ty: u16, count: u32, value: [u8; 4]) {
        put16(out, tag);
        put16(out, ty);
        put32(out, count);
        out.extend_from_slice(&value);
    }

    /// TIFF/EXIF block (big-endian) with image description, optional orientation and a GPS
    /// IFD. It does not include the `Exif\0\0` header or the container marker.
    pub fn exif_tiff(orientation: Option<u16>, with_gps: bool) -> Vec<u8> {
        let description = format!("{SECRET}\0");
        let mut entries: Vec<(u16, u16, u32, [u8; 4])> = Vec::new();

        // Layout: header (8) | IFD0 | description | GPS IFD
        let n = 1 + usize::from(orientation.is_some()) + usize::from(with_gps);
        let ifd0_len = 2 + n * 12 + 4;
        let desc_offset = 8 + ifd0_len;
        let gps_offset = (desc_offset + description.len()).next_multiple_of(2);

        entries.push((
            0x010E,
            2,
            description.len() as u32,
            (desc_offset as u32).to_be_bytes(),
        ));
        if let Some(o) = orientation {
            entries.push((0x0112, 3, 1, [(o >> 8) as u8, o as u8, 0, 0]));
        }
        if with_gps {
            entries.push((0x8825, 4, 1, (gps_offset as u32).to_be_bytes()));
        }

        let mut out = b"MM\0*\0\0\0\x08".to_vec();
        put16(&mut out, entries.len() as u16);
        for (tag, ty, count, value) in &entries {
            entry(&mut out, *tag, *ty, *count, *value);
        }
        put32(&mut out, 0); // sin IFD siguiente
        out.extend_from_slice(description.as_bytes());
        if with_gps {
            out.resize(gps_offset, 0);
            put16(&mut out, 2);
            entry(&mut out, 0x0001, 2, 2, *b"N\0\0\0"); // GPSLatitudeRef
            entry(&mut out, 0x0003, 2, 2, *b"W\0\0\0"); // GPSLongitudeRef
            put32(&mut out, 0);
        }
        out
    }

    /// JPEG of `img` with an APP1 Exif segment right after SOI.
    pub fn jpeg_with_exif(img: &RgbImage, orientation: Option<u16>, with_gps: bool) -> Vec<u8> {
        use image::{ExtendedColorType, ImageEncoder, codecs::jpeg::JpegEncoder};

        let mut jpeg = Vec::new();
        JpegEncoder::new_with_quality(&mut jpeg, 100)
            .write_image(
                img.as_raw(),
                img.width(),
                img.height(),
                ExtendedColorType::Rgb8,
            )
            .unwrap();
        assert_eq!(&jpeg[..2], [0xFF, 0xD8], "SOI");

        let mut payload = b"Exif\0\0".to_vec();
        payload.extend_from_slice(&exif_tiff(orientation, with_gps));
        let mut app1 = vec![0xFF, 0xE1];
        app1.extend_from_slice(&((payload.len() + 2) as u16).to_be_bytes());
        app1.extend_from_slice(&payload);

        let mut out = jpeg[..2].to_vec();
        out.extend_from_slice(&app1);
        out.extend_from_slice(&jpeg[2..]);
        out
    }

    fn crc32(data: &[u8]) -> u32 {
        let mut crc = !0u32;
        for byte in data {
            crc ^= u32::from(*byte);
            for _ in 0..8 {
                crc = if crc & 1 == 1 {
                    (crc >> 1) ^ 0xEDB8_8320
                } else {
                    crc >> 1
                };
            }
        }
        !crc
    }

    /// PNG of `img` with an `eXIf` chunk before `IDAT`.
    pub fn png_with_exif(img: &RgbImage, orientation: Option<u16>, with_gps: bool) -> Vec<u8> {
        use image::{ExtendedColorType, ImageEncoder, codecs::png::PngEncoder};

        let mut png = Vec::new();
        PngEncoder::new(&mut png)
            .write_image(
                img.as_raw(),
                img.width(),
                img.height(),
                ExtendedColorType::Rgb8,
            )
            .unwrap();

        let tiff = exif_tiff(orientation, with_gps);
        let mut chunk = (tiff.len() as u32).to_be_bytes().to_vec();
        let mut body = b"eXIf".to_vec();
        body.extend_from_slice(&tiff);
        chunk.extend_from_slice(&body);
        chunk.extend_from_slice(&crc32(&body).to_be_bytes());

        // After the signature (8) and IHDR (4 + 4 + 13 + 4 = 25).
        let at = 8 + 25;
        let mut out = png[..at].to_vec();
        out.extend_from_slice(&chunk);
        out.extend_from_slice(&png[at..]);
        out
    }

    /// PNG of `raw` (8 bits, `color`) with an embedded ICC profile (`iCCP`).
    pub fn png_with_icc(
        raw: &[u8],
        width: u32,
        height: u32,
        color: image::ExtendedColorType,
        icc: &[u8],
    ) -> Vec<u8> {
        use image::{ImageEncoder, codecs::png::PngEncoder};

        let mut png = Vec::new();
        let mut encoder = PngEncoder::new(&mut png);
        encoder.set_icc_profile(icc.to_vec()).unwrap();
        encoder.write_image(raw, width, height, color).unwrap();
        png
    }

    /// JPEG of `img` with the `icc` profile in an APP2 `ICC_PROFILE` segment after SOI.
    pub fn jpeg_with_icc(img: &RgbImage, icc: &[u8]) -> Vec<u8> {
        use image::{ExtendedColorType, ImageEncoder, codecs::jpeg::JpegEncoder};

        let mut jpeg = Vec::new();
        JpegEncoder::new_with_quality(&mut jpeg, 100)
            .write_image(
                img.as_raw(),
                img.width(),
                img.height(),
                ExtendedColorType::Rgb8,
            )
            .unwrap();

        // A single fragment (sequence 1 of 1): enough for small profiles.
        let mut payload = b"ICC_PROFILE\0".to_vec();
        payload.extend_from_slice(&[1, 1]);
        payload.extend_from_slice(icc);
        assert!(payload.len() + 2 <= usize::from(u16::MAX));
        let mut app2 = vec![0xFF, 0xE2];
        app2.extend_from_slice(&((payload.len() + 2) as u16).to_be_bytes());
        app2.extend_from_slice(&payload);

        let mut out = jpeg[..2].to_vec();
        out.extend_from_slice(&app2);
        out.extend_from_slice(&jpeg[2..]);
        out
    }

    fn riff_chunk(fourcc: &[u8; 4], data: &[u8]) -> Vec<u8> {
        let mut chunk = fourcc.to_vec();
        chunk.extend_from_slice(&(data.len() as u32).to_le_bytes());
        chunk.extend_from_slice(data);
        if data.len() % 2 == 1 {
            chunk.push(0);
        }
        chunk
    }

    /// Lossless WebP of `img` in an extended container (`VP8X`), with an `ICCP` profile and/or an
    /// `EXIF` chunk (TIFF without the `Exif\0\0` header, as the specification requires).
    pub fn webp_with_metadata(img: &RgbImage, icc: Option<&[u8]>, exif: Option<&[u8]>) -> Vec<u8> {
        use image::{ExtendedColorType, ImageEncoder, codecs::webp::WebPEncoder};

        let mut plain = Vec::new();
        WebPEncoder::new_lossless(&mut plain)
            .write_image(
                img.as_raw(),
                img.width(),
                img.height(),
                ExtendedColorType::Rgb8,
            )
            .unwrap();
        assert!(&plain[..4] == b"RIFF" && &plain[8..12] == b"WEBP");
        let image_chunks = &plain[12..];
        assert_ne!(&image_chunks[..4], b"VP8X", "se esperaba un WebP simple");

        let flags = u8::from(exif.is_some()) << 3 | u8::from(icc.is_some()) << 5;
        let mut vp8x = vec![flags, 0, 0, 0];
        vp8x.extend_from_slice(&(img.width() - 1).to_le_bytes()[..3]);
        vp8x.extend_from_slice(&(img.height() - 1).to_le_bytes()[..3]);

        let mut body = b"WEBP".to_vec();
        body.extend_from_slice(&riff_chunk(b"VP8X", &vp8x));
        if let Some(icc) = icc {
            body.extend_from_slice(&riff_chunk(b"ICCP", icc));
        }
        body.extend_from_slice(image_chunks);
        if let Some(exif) = exif {
            body.extend_from_slice(&riff_chunk(b"EXIF", exif));
        }
        let mut out = b"RIFF".to_vec();
        out.extend_from_slice(&(body.len() as u32).to_le_bytes());
        out.extend_from_slice(&body);
        out
    }

    /// WebP with EXIF (see [`exif_tiff`]).
    pub fn webp_with_exif(img: &RgbImage, orientation: Option<u16>, with_gps: bool) -> Vec<u8> {
        webp_with_metadata(img, None, Some(&exif_tiff(orientation, with_gps)))
    }
}

#[cfg(test)]
mod tests {
    use super::testing::*;
    use super::*;

    /// Colors (TL, TR, BL, BR) of the **displayed** image and its dimensions, for each EXIF
    /// orientation value, starting from the stored image [`quadrants`] (32x16).
    #[allow(clippy::type_complexity)]
    fn expected(orientation: u16) -> ((u32, u32), [[u8; 3]; 4]) {
        match orientation {
            1 => ((32, 16), [RED, GREEN, BLUE, YELLOW]),
            2 => ((32, 16), [GREEN, RED, YELLOW, BLUE]), // espejo horizontal
            3 => ((32, 16), [YELLOW, BLUE, GREEN, RED]), // 180 grados
            4 => ((32, 16), [BLUE, YELLOW, RED, GREEN]), // espejo vertical
            5 => ((16, 32), [RED, BLUE, GREEN, YELLOW]), // transpuesta
            6 => ((16, 32), [BLUE, RED, YELLOW, GREEN]), // 90 grados horario
            7 => ((16, 32), [YELLOW, GREEN, BLUE, RED]), // transversa
            8 => ((16, 32), [GREEN, YELLOW, RED, BLUE]), // 90 grados antihorario
            _ => unreachable!(),
        }
    }

    /// Dominant color at the center of each quadrant: TL, TR, BL, BR.
    fn corners(img: &DynamicImage) -> [[u8; 3]; 4] {
        let rgb = img.to_rgb8();
        let (w, h) = rgb.dimensions();
        let at = |x: u32, y: u32| classify(rgb.get_pixel(x, y).0);
        [
            at(w / 4, h / 4),
            at(3 * w / 4, h / 4),
            at(w / 4, 3 * h / 4),
            at(3 * w / 4, 3 * h / 4),
        ]
    }

    #[test]
    fn jpeg_exif_orientation_is_applied_for_every_value() {
        for orientation in 1..=8u16 {
            let bytes = jpeg_with_exif(&quadrants(), Some(orientation), false);
            let img = load_from_memory(&bytes).unwrap();
            let (dims, colors) = expected(orientation);
            assert_eq!(
                (img.width(), img.height()),
                dims,
                "EXIF {orientation}: dimensiones"
            );
            assert_eq!(corners(&img), colors, "EXIF {orientation}: contenido");
        }
    }

    #[test]
    fn png_exif_orientation_is_applied() {
        for orientation in [1u16, 3, 6, 8] {
            let bytes = png_with_exif(&quadrants(), Some(orientation), false);
            let img = load_from_memory(&bytes).unwrap();
            let (dims, colors) = expected(orientation);
            assert_eq!((img.width(), img.height()), dims, "EXIF {orientation}");
            assert_eq!(corners(&img), colors, "EXIF {orientation}");
        }
    }

    #[test]
    fn images_without_orientation_are_left_alone() {
        // JPEG without an orientation EXIF, with EXIF but without the tag, and invalid orientation.
        let plain = jpeg_with_exif(&quadrants(), None, false);
        let img = load_from_memory(&plain).unwrap();
        assert_eq!((img.width(), img.height()), (32, 16));
        assert_eq!(corners(&img), [RED, GREEN, BLUE, YELLOW]);

        for invalid in [0u16, 9, 200] {
            let bytes = jpeg_with_exif(&quadrants(), Some(invalid), false);
            let img = load_from_memory(&bytes).unwrap();
            assert_eq!((img.width(), img.height()), (32, 16), "valor {invalid}");
        }
    }

    #[test]
    fn webp_exif_orientation_is_applied() {
        for orientation in [1u16, 3, 6, 8] {
            let bytes = webp_with_exif(&quadrants(), Some(orientation), false);
            let img = load_from_memory(&bytes).unwrap();
            let (dims, colors) = expected(orientation);
            assert_eq!((img.width(), img.height()), dims, "EXIF {orientation}");
            assert_eq!(corners(&img), colors, "EXIF {orientation}");
        }
    }

    // --- ICC color profiles --------------------------------------------------------------

    /// Display P3 (D65, sRGB TRC) to sRGB, computed by hand with the published P3 to
    /// linear sRGB matrix: an oracle independent of moxcms. Clips out-of-gamut values.
    fn p3_to_srgb(p3: [u8; 3]) -> [u8; 3] {
        let decode = |v: u8| {
            let c = f64::from(v) / 255.0;
            if c <= 0.04045 {
                c / 12.92
            } else {
                ((c + 0.055) / 1.055).powf(2.4)
            }
        };
        let encode = |l: f64| {
            let l = l.clamp(0.0, 1.0);
            let c = if l <= 0.003_130_8 {
                12.92 * l
            } else {
                1.055 * l.powf(1.0 / 2.4) - 0.055
            };
            (c * 255.0).round() as u8
        };
        let [r, g, b] = p3.map(decode);
        [
            encode(1.224_940_1 * r - 0.224_940_4 * g),
            encode(-0.042_056_9 * r + 1.042_057_1 * g),
            encode(-0.019_637_6 * r - 0.078_636_1 * g + 1.098_273_5 * b),
        ]
    }

    /// Display P3 colors that fall inside sRGB (the conversion does not clip) and that change
    /// noticeably when converted.
    const P3_PATCHES: [[u8; 3]; 4] = [
        [200, 120, 100],
        [90, 140, 200],
        [60, 170, 90],
        [128, 128, 128],
    ];

    fn p3_profile() -> Vec<u8> {
        ColorProfile::new_display_p3().encode().unwrap()
    }

    fn patches_image() -> RgbImage {
        RgbImage::from_fn(P3_PATCHES.len() as u32, 1, |x, _| {
            image::Rgb(P3_PATCHES[x as usize])
        })
    }

    fn assert_close(actual: [u8; 3], expected: [u8; 3], context: &str) {
        for (a, e) in actual.iter().zip(expected) {
            assert!(
                (i16::from(*a) - i16::from(e)).abs() <= 2,
                "{context}: got {actual:?}, expected {expected:?}"
            );
        }
    }

    #[test]
    fn the_oracle_really_moves_colors() {
        // If the oracle did not change the colors, the conversion tests would prove nothing.
        assert!(P3_PATCHES.iter().take(3).all(|p| {
            let out = p3_to_srgb(*p);
            out.iter()
                .zip(p)
                .any(|(a, b)| (i16::from(*a) - i16::from(*b)).abs() >= 8)
        }));
    }

    #[test]
    fn display_p3_png_is_converted_to_srgb() {
        let src = patches_image();
        let bytes = png_with_icc(
            src.as_raw(),
            src.width(),
            src.height(),
            image::ExtendedColorType::Rgb8,
            &p3_profile(),
        );
        let loaded = load_from_memory_with_report(&bytes).unwrap();

        assert_eq!(loaded.icc, IccOutcome::Converted);
        let out = loaded.image.to_rgb8();
        for (x, patch) in P3_PATCHES.iter().enumerate() {
            assert_close(
                out.get_pixel(x as u32, 0).0,
                p3_to_srgb(*patch),
                &format!("{patch:?}"),
            );
        }
        // No profile in what loading returns: they are untagged sRGB pixels.
        assert!(loaded.image.color().channel_count() >= 3);
    }

    #[test]
    fn display_p3_jpeg_and_webp_are_converted_too() {
        let src = patches_image();
        let jpeg = load_from_memory_with_report(&jpeg_with_icc(&src, &p3_profile())).unwrap();
        let webp =
            load_from_memory_with_report(&webp_with_metadata(&src, Some(&p3_profile()), None))
                .unwrap();
        for (name, loaded) in [("jpeg", jpeg), ("webp", webp)] {
            assert_eq!(loaded.icc, IccOutcome::Converted, "{name}");
            let out = loaded.image.to_rgb8();
            for (x, patch) in P3_PATCHES.iter().enumerate() {
                // JPEG adds its own quantization error.
                let tolerance_ctx = format!("{name} {patch:?}");
                let got = out.get_pixel(x as u32, 0).0;
                let want = p3_to_srgb(*patch);
                for (a, e) in got.iter().zip(want) {
                    assert!(
                        (i16::from(*a) - i16::from(e)).abs() <= 6,
                        "{tolerance_ctx}: got {got:?}, expected {want:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn conversion_keeps_the_alpha_channel() {
        let src = image::RgbaImage::from_fn(4, 1, |x, _| {
            let [r, g, b] = P3_PATCHES[x as usize];
            image::Rgba([r, g, b, [0, 64, 200, 255][x as usize]])
        });
        let bytes = png_with_icc(
            src.as_raw(),
            4,
            1,
            image::ExtendedColorType::Rgba8,
            &p3_profile(),
        );
        let loaded = load_from_memory_with_report(&bytes).unwrap();
        assert_eq!(loaded.icc, IccOutcome::Converted);
        let out = loaded.image.to_rgba8();
        for x in 0..4u32 {
            let px = out.get_pixel(x, 0).0;
            assert_eq!(px[3], [0, 64, 200, 255][x as usize], "alpha {x}");
            if px[3] > 0 {
                assert_close(
                    [px[0], px[1], px[2]],
                    p3_to_srgb(P3_PATCHES[x as usize]),
                    &format!("{x}"),
                );
            }
        }
    }

    #[test]
    fn an_srgb_profile_leaves_pixels_untouched() {
        let src = patches_image();
        let icc = ColorProfile::new_srgb().encode().unwrap();
        let bytes = png_with_icc(
            src.as_raw(),
            src.width(),
            src.height(),
            image::ExtendedColorType::Rgb8,
            &icc,
        );
        let loaded = load_from_memory_with_report(&bytes).unwrap();
        assert_eq!(loaded.icc, IccOutcome::AlreadySrgb);
        assert_eq!(loaded.image.to_rgb8(), src);
    }

    #[test]
    fn images_without_a_profile_are_reported_as_absent() {
        let src = patches_image();
        let bytes = png_with_exif(&src, None, false);
        let loaded = load_from_memory_with_report(&bytes).unwrap();
        assert_eq!(loaded.icc, IccOutcome::Absent);
        assert_eq!(loaded.image.to_rgb8(), src);
    }

    #[test]
    fn an_unsupported_profile_is_reported_and_the_image_is_kept_as_srgb() {
        let src = patches_image();
        let rgb = image::ExtendedColorType::Rgb8;
        let gray_on_color = ColorProfile::new_gray_with_gamma(2.2).encode().unwrap();
        for (name, icc) in [
            ("garbage", b"this is not an ICC profile".to_vec()),
            ("truncated", p3_profile()[..60].to_vec()),
            ("gray profile on a color image", gray_on_color),
        ] {
            let bytes = png_with_icc(src.as_raw(), src.width(), src.height(), rgb, &icc);
            let loaded = load_from_memory_with_report(&bytes).unwrap();
            let IccOutcome::Unsupported { reason } = &loaded.icc else {
                panic!("{name}: {:?}", loaded.icc);
            };
            assert!(!reason.is_empty(), "{name}");
            // It continues assuming sRGB: the pixels stay as they were.
            assert_eq!(loaded.image.to_rgb8(), src, "{name}");
        }
    }

    #[test]
    fn a_gray_profile_on_a_gray_image_is_converted_to_srgb() {
        // Linear gray (gamma 1.0): 128 in the file is 50 % light, which encodes to ~188 in sRGB.
        let icc = ColorProfile::new_gray_with_gamma(1.0).encode().unwrap();
        let raw = [0u8, 64, 128, 255];
        let bytes = png_with_icc(&raw, 4, 1, image::ExtendedColorType::L8, &icc);
        let loaded = load_from_memory_with_report(&bytes).unwrap();
        assert_eq!(loaded.icc, IccOutcome::Converted);
        let out = loaded.image.to_rgb8();
        let encode = |v: u8| {
            let l = f64::from(v) / 255.0;
            let c = if l <= 0.003_130_8 {
                12.92 * l
            } else {
                1.055 * l.powf(1.0 / 2.4) - 0.055
            };
            (c * 255.0).round() as u8
        };
        for (x, v) in raw.iter().enumerate() {
            let [r, g, b] = out.get_pixel(x as u32, 0).0;
            assert!(r == g && g == b, "gris en RGB: {r},{g},{b}");
            assert!(
                (i16::from(r) - i16::from(encode(*v))).abs() <= 2,
                "{v} -> {r}"
            );
        }
        assert!(
            out.get_pixel(2, 0).0[0] > 170,
            "la conversión debe aclarar el gris medio"
        );
    }

    #[test]
    fn load_image_sniffs_content_and_applies_orientation_from_disk() {
        let dir = tempfile::tempdir().unwrap();
        // A PNG with a .jpg extension and orientation 6.
        let path = dir.path().join("foto.jpg");
        std::fs::write(&path, png_with_exif(&quadrants(), Some(6), false)).unwrap();
        let img = load_image(&path).unwrap();
        assert_eq!((img.width(), img.height()), (16, 32));

        assert!(matches!(
            load_image(&dir.path().join("nope.png")),
            Err(HasamiError::Io { .. })
        ));
        std::fs::write(dir.path().join("roto.png"), b"no es una imagen").unwrap();
        assert!(load_image(&dir.path().join("roto.png")).is_err());
    }
}
