//! Carga de imágenes: detección de formato por contenido y orientación EXIF.
//!
//! Las fotos de móviles y cámaras suelen guardarse "de lado" con una etiqueta EXIF de
//! orientación. Si no se aplica antes de procesar, el modelo ve la foto girada, la máscara sale
//! girada y el resultado no coincide con lo que el usuario ve. Por eso [`load_image`] aplica la
//! orientación a los píxeles **antes** de cualquier procesado.
//!
//! La exportación (ver `pipeline::export`) codifica siempre desde un búfer de píxeles, así que
//! ningún metadato (EXIF, GPS, perfil ICC, XMP) llega al archivo de salida.

use std::{
    io::{BufRead, Seek},
    path::Path,
};

use image::{DynamicImage, ImageDecoder, ImageReader, metadata::Orientation};

use crate::error::{HasamiError, Result};

/// Decodifica `reader` y aplica la orientación EXIF que declare (JPEG, PNG `eXIf`, WebP).
///
/// Una orientación ilegible o inválida se trata como "sin transformación".
pub fn decode_oriented<R: BufRead + Seek>(reader: ImageReader<R>) -> Result<DynamicImage> {
    let mut decoder = reader.into_decoder()?;
    let orientation = decoder.orientation().unwrap_or_else(|e| {
        tracing::debug!(error = %e, "unreadable EXIF orientation; ignoring it");
        Orientation::NoTransforms
    });
    let mut img = DynamicImage::from_decoder(decoder)?;
    if orientation != Orientation::NoTransforms {
        tracing::debug!(
            exif_orientation = orientation.to_exif(),
            "applying EXIF orientation"
        );
        img.apply_orientation(orientation);
    }
    Ok(img)
}

/// Abre una imagen detectando el formato por su contenido (no por la extensión, de modo que un
/// `.jpg` que en realidad es PNG o WebP también se lee) y aplica la orientación EXIF.
pub fn load_image(path: &Path) -> Result<DynamicImage> {
    let reader = ImageReader::open(path)
        .and_then(ImageReader::with_guessed_format)
        .map_err(|e| HasamiError::io(path, e))?;
    decode_oriented(reader)
}

/// Igual que [`load_image`] pero desde memoria.
pub fn load_from_memory(bytes: &[u8]) -> Result<DynamicImage> {
    let reader = ImageReader::new(std::io::Cursor::new(bytes))
        .with_guessed_format()
        .map_err(|e| HasamiError::io("<memory>", e))?;
    decode_oriented(reader)
}

#[cfg(test)]
pub(crate) mod testing {
    //! Imágenes sintéticas con metadatos EXIF (sin depender de archivos de ejemplo).

    use image::{Rgb, RgbImage};

    /// Colores de los cuadrantes de la imagen almacenada (saturados, para resistir a JPEG).
    pub const RED: [u8; 3] = [255, 0, 0];
    pub const GREEN: [u8; 3] = [0, 255, 0];
    pub const BLUE: [u8; 3] = [0, 0, 255];
    pub const YELLOW: [u8; 3] = [255, 255, 0];

    /// Texto reconocible dentro del EXIF para comprobar que no llega a la salida.
    pub const SECRET: &str = "HASAMI-SECRET-GPS-DESCRIPTION";

    /// 32x16: arriba-izquierda rojo, arriba-derecha verde, abajo-izquierda azul, abajo-derecha
    /// amarillo.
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

    /// Color primario más cercano a `pixel`.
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

    /// Bloque TIFF/EXIF (big-endian) con descripción de imagen, orientación opcional y un IFD de
    /// GPS. No incluye la cabecera `Exif\0\0` ni el marcador de contenedor.
    pub fn exif_tiff(orientation: Option<u16>, with_gps: bool) -> Vec<u8> {
        let description = format!("{SECRET}\0");
        let mut entries: Vec<(u16, u16, u32, [u8; 4])> = Vec::new();

        // Disposición: cabecera (8) | IFD0 | descripción | IFD GPS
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

    /// JPEG de `img` con un segmento APP1 Exif justo después de SOI.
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

    /// PNG de `img` con un chunk `eXIf` antes de `IDAT`.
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

        // Tras la firma (8) y IHDR (4 + 4 + 13 + 4 = 25).
        let at = 8 + 25;
        let mut out = png[..at].to_vec();
        out.extend_from_slice(&chunk);
        out.extend_from_slice(&png[at..]);
        out
    }
}

#[cfg(test)]
mod tests {
    use super::testing::*;
    use super::*;

    /// Colores (TL, TR, BL, BR) de la imagen **mostrada** y sus dimensiones, para cada valor EXIF
    /// de orientación, partiendo de la imagen almacenada [`quadrants`] (32x16).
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

    /// Color dominante en el centro de cada cuadrante: TL, TR, BL, BR.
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
        // JPEG sin EXIF de orientación, con EXIF pero sin la etiqueta, y orientación inválida.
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
    fn load_image_sniffs_content_and_applies_orientation_from_disk() {
        let dir = tempfile::tempdir().unwrap();
        // Un PNG con extensión .jpg y orientación 6.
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
