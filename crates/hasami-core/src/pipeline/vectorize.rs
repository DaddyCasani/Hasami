//! Vectorización limpia a SVG (pensada para pegar en Figma).
//!
//! Trazado con **VTracer** y optimización posterior del SVG con **oxvg**. Ambas
//! dependencias se añadirán en la Fase 3; aquí solo se fijan el contrato y los presets.

use image::DynamicImage;
use serde::{Deserialize, Serialize};

use crate::error::{HasamiError, Result};

/// Presets pensados para casos de uso concretos.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum VectorizePreset {
    /// Logotipos: pocos colores, curvas suaves, formas limpias.
    #[default]
    Logo,
    /// Ilustración plana: más colores, detalle medio.
    Flat,
    /// Pixel art: sin suavizado, esquinas rectas (cada píxel es un cuadrado).
    PixelArt,
}

impl VectorizePreset {
    pub const ALL: [VectorizePreset; 3] = [Self::Logo, Self::Flat, Self::PixelArt];

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Logo => "logo",
            Self::Flat => "flat",
            Self::PixelArt => "pixel-art",
        }
    }
}

/// Modo de curva del trazador.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CurveMode {
    /// Polígonos rectos (pixel art).
    Polygon,
    /// Splines Bézier (resto de casos).
    Spline,
}

/// Parámetros del trazador (equivalentes a la configuración de VTracer).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TraceParams {
    pub mode: CurveMode,
    /// Descarta manchas menores a N px.
    pub filter_speckle: u32,
    /// Bits significativos por canal de color (1-8).
    pub color_precision: u32,
    /// Diferencia mínima entre capas de color.
    pub layer_difference: u32,
    /// Ángulo mínimo (grados) para considerar una esquina.
    pub corner_threshold: u32,
    /// Longitud máxima de segmento al ajustar curvas.
    pub length_threshold_x10: u32,
    /// Ángulo mínimo (grados) para dividir un spline.
    pub splice_threshold: u32,
    /// Apilar formas (`true`) o recortar (`false`) en la salida.
    pub hierarchical_stacked: bool,
}

/// Parámetros del optimizador SVG (oxvg).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct SvgOptimize {
    pub enabled: bool,
    /// Decimales máximos en coordenadas de paths.
    pub path_precision: u8,
    /// Elimina metadatos/comentarios/ids innecesarios para un SVG limpio en Figma.
    pub strip_metadata: bool,
}

/// Opciones de vectorización.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VectorizeOptions {
    pub preset: VectorizePreset,
    pub trace: TraceParams,
    pub optimize: SvgOptimize,
}

impl VectorizeOptions {
    /// Construye las opciones canónicas de un preset.
    pub fn from_preset(preset: VectorizePreset) -> Self {
        let (trace, path_precision) = match preset {
            VectorizePreset::Logo => (
                TraceParams {
                    mode: CurveMode::Spline,
                    filter_speckle: 8,
                    color_precision: 5,
                    layer_difference: 32,
                    corner_threshold: 60,
                    length_threshold_x10: 40,
                    splice_threshold: 45,
                    hierarchical_stacked: true,
                },
                2,
            ),
            VectorizePreset::Flat => (
                TraceParams {
                    mode: CurveMode::Spline,
                    filter_speckle: 4,
                    color_precision: 6,
                    layer_difference: 16,
                    corner_threshold: 60,
                    length_threshold_x10: 40,
                    splice_threshold: 45,
                    hierarchical_stacked: true,
                },
                2,
            ),
            VectorizePreset::PixelArt => (
                TraceParams {
                    mode: CurveMode::Polygon,
                    filter_speckle: 0,
                    color_precision: 8,
                    layer_difference: 0,
                    corner_threshold: 180,
                    length_threshold_x10: 40,
                    splice_threshold: 180,
                    hierarchical_stacked: false,
                },
                0,
            ),
        };
        Self {
            preset,
            trace,
            optimize: SvgOptimize {
                enabled: true,
                path_precision,
                strip_metadata: true,
            },
        }
    }
}

impl Default for VectorizeOptions {
    fn default() -> Self {
        Self::from_preset(VectorizePreset::default())
    }
}

/// Resultado: documento SVG en texto.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VectorizeOutput {
    pub svg: String,
    pub width: u32,
    pub height: u32,
}

/// Contrato de un vectorizador.
pub trait Vectorizer: Send + Sync {
    fn vectorize(
        &self,
        input: &DynamicImage,
        options: &VectorizeOptions,
    ) -> Result<VectorizeOutput>;
}

/// Vectorizador VTracer + oxvg. **Esqueleto**: llega en la Fase 3.
#[derive(Debug, Default, Clone, Copy)]
pub struct VtracerVectorizer;

impl Vectorizer for VtracerVectorizer {
    fn vectorize(
        &self,
        _input: &DynamicImage,
        _options: &VectorizeOptions,
    ) -> Result<VectorizeOutput> {
        Err(HasamiError::not_implemented("vectorize", "Phase 3"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn presets_have_distinct_configs() {
        let logo = VectorizeOptions::from_preset(VectorizePreset::Logo);
        let flat = VectorizeOptions::from_preset(VectorizePreset::Flat);
        let pixel = VectorizeOptions::from_preset(VectorizePreset::PixelArt);
        assert_ne!(logo.trace, flat.trace);
        assert_eq!(pixel.trace.mode, CurveMode::Polygon);
        assert_eq!(logo.trace.mode, CurveMode::Spline);
        assert_eq!(pixel.optimize.path_precision, 0);
    }

    #[test]
    fn preset_names_are_kebab_case() {
        assert_eq!(
            serde_json::to_string(&VectorizePreset::PixelArt).unwrap(),
            "\"pixel-art\""
        );
        for p in VectorizePreset::ALL {
            assert_eq!(
                serde_json::to_string(&p).unwrap(),
                format!("\"{}\"", p.as_str())
            );
        }
    }
}
