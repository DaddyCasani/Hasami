//! Escalado (upscaling). El canal RGB se procesa con el modelo y el alfa por separado,
//! para evitar artefactos de halo en los bordes semitransparentes.

use image::DynamicImage;
use serde::{Deserialize, Serialize};

use crate::error::{HasamiError, Result};

/// Filtro de remuestreo clásico (para el canal alfa o como fallback).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ResampleFilter {
    Bilinear,
    Bicubic,
    #[default]
    Lanczos3,
}

/// Cómo se escala el canal alfa.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", tag = "kind", content = "filter")]
pub enum AlphaStrategy {
    /// Alfa escalado con un filtro clásico (rápido y sin ringing con Lanczos/bicúbico).
    Resample(ResampleFilter),
    /// Alfa pasado por el mismo modelo (replicado a 3 canales) y vuelto a 1 canal.
    Model,
}

impl Default for AlphaStrategy {
    fn default() -> Self {
        Self::Resample(ResampleFilter::Lanczos3)
    }
}

/// Opciones del escalado.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct UpscaleOptions {
    /// Id del modelo; `None` = modelo por defecto de la tarea.
    pub model: Option<String>,
    /// Factor final deseado. Si difiere del nativo del modelo se reescala el resultado.
    pub scale: u32,
    /// Lado del tile (px) para inferencia por bloques y acotar la VRAM.
    pub tile_size: u32,
    /// Solapamiento entre tiles (px) para evitar costuras.
    pub tile_overlap: u32,
    /// Estrategia para el canal alfa (RGB siempre va por el modelo).
    pub alpha: AlphaStrategy,
}

impl Default for UpscaleOptions {
    fn default() -> Self {
        Self {
            model: None,
            scale: 4,
            tile_size: 256,
            tile_overlap: 16,
            alpha: AlphaStrategy::default(),
        }
    }
}

impl UpscaleOptions {
    /// Valida rangos razonables antes de ejecutar.
    pub fn validate(&self) -> Result<()> {
        if !(2..=8).contains(&self.scale) {
            return Err(HasamiError::InvalidOptions(format!(
                "scale must be between 2 and 8 (got {})",
                self.scale
            )));
        }
        if self.tile_size < 32 || self.tile_overlap * 2 >= self.tile_size {
            return Err(HasamiError::InvalidOptions(
                "tile_size must be >= 32 and tile_overlap * 2 < tile_size".into(),
            ));
        }
        Ok(())
    }
}

/// Resultado del escalado.
#[derive(Debug, Clone)]
pub struct UpscaleOutput {
    pub image: DynamicImage,
    pub scale: u32,
    pub model_id: String,
}

/// Contrato de un escalador.
pub trait Upscaler: Send + Sync {
    fn upscale(&self, input: &DynamicImage, options: &UpscaleOptions) -> Result<UpscaleOutput>;
}

/// Escalador ONNX (SPAN x4). **Esqueleto**: la inferencia llega en la Fase 2.
#[derive(Debug, Default, Clone, Copy)]
pub struct OnnxUpscaler;

impl Upscaler for OnnxUpscaler {
    fn upscale(&self, _input: &DynamicImage, options: &UpscaleOptions) -> Result<UpscaleOutput> {
        options.validate()?;
        Err(HasamiError::not_implemented("upscale", "Phase 2"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults_are_valid() {
        UpscaleOptions::default().validate().unwrap();
    }

    #[test]
    fn rejects_bad_options() {
        let o = UpscaleOptions {
            scale: 1,
            ..Default::default()
        };
        assert!(o.validate().is_err());
        let o = UpscaleOptions {
            tile_size: 64,
            tile_overlap: 32,
            ..Default::default()
        };
        assert!(o.validate().is_err());
    }

    #[test]
    fn alpha_strategy_serde_roundtrip() {
        let s = AlphaStrategy::Resample(ResampleFilter::Bicubic);
        let json = serde_json::to_string(&s).unwrap();
        assert_eq!(serde_json::from_str::<AlphaStrategy>(&json).unwrap(), s);
    }
}
