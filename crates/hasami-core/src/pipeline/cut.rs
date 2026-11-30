//! Quitafondos: segmentación con IA, auto-trim y decontaminación de color en bordes.

use image::{DynamicImage, GrayImage, RgbaImage};
use serde::{Deserialize, Serialize};

use super::Rect;
use crate::error::{HasamiError, Result};

/// Opciones del recorte de fondo.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct CutOptions {
    /// Id del modelo en `models.json`; `None` = modelo por defecto de la tarea.
    pub model: Option<String>,
    /// Recorta el lienzo al bounding box del sujeto (alfa > `trim_alpha_threshold`).
    pub auto_trim: bool,
    /// Margen en píxeles alrededor del sujeto tras el auto-trim.
    pub trim_padding: u32,
    /// Umbral de alfa (0-255) para considerar un píxel como parte del sujeto en el trim.
    pub trim_alpha_threshold: u8,
    /// Elimina el "halo" del color de fondo en los bordes semitransparentes.
    pub decontaminate: bool,
    /// Radio (px) de la zona de borde sobre la que se decontamina.
    pub decontaminate_radius: u32,
}

impl Default for CutOptions {
    fn default() -> Self {
        Self {
            model: None,
            auto_trim: true,
            trim_padding: 0,
            trim_alpha_threshold: 8,
            decontaminate: true,
            decontaminate_radius: 3,
        }
    }
}

/// Resultado del recorte.
#[derive(Debug, Clone)]
pub struct CutOutput {
    /// Imagen RGBA con el fondo transparente.
    pub image: RgbaImage,
    /// Máscara alfa de salida (misma dimensión que `image`).
    pub mask: GrayImage,
    /// Caja aplicada en el auto-trim respecto a la imagen original (si hubo).
    pub trim_box: Option<Rect>,
    /// Id del modelo usado.
    pub model_id: String,
}

/// Contrato de un quitafondos.
pub trait BackgroundRemover: Send + Sync {
    fn cut(&self, input: &DynamicImage, options: &CutOptions) -> Result<CutOutput>;
}

/// Quitafondos basado en ONNX (BEN2 / BiRefNet). **Esqueleto**: la inferencia llega en la Fase 1.
#[derive(Debug, Default, Clone, Copy)]
pub struct OnnxBackgroundRemover;

impl BackgroundRemover for OnnxBackgroundRemover {
    fn cut(&self, _input: &DynamicImage, _options: &CutOptions) -> Result<CutOutput> {
        Err(HasamiError::not_implemented(
            "cut (background removal)",
            "Fase 1",
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults_enable_trim_and_decontamination() {
        let o = CutOptions::default();
        assert!(o.auto_trim && o.decontaminate && o.model.is_none());
    }

    #[test]
    fn partial_json_uses_defaults() {
        let o: CutOptions = serde_json::from_str(r#"{"auto_trim": false}"#).unwrap();
        assert!(!o.auto_trim);
        assert!(o.decontaminate);
    }

    #[test]
    fn stub_reports_not_implemented() {
        let img = DynamicImage::new_rgba8(2, 2);
        let err = OnnxBackgroundRemover
            .cut(&img, &CutOptions::default())
            .unwrap_err();
        assert!(matches!(err, HasamiError::NotImplemented { .. }));
    }
}
