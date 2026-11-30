//! Configuración: rutas de caché por plataforma y selección de dispositivo.
//!
//! Rutas de modelos por defecto (vía `directories`, sin `qualifier` ni `organization`):
//!
//! | SO      | Ruta                                                  |
//! |---------|-------------------------------------------------------|
//! | Linux   | `~/.local/share/hasami/models` (respeta `XDG_DATA_HOME`) |
//! | macOS   | `~/Library/Application Support/hasami/models`         |
//! | Windows | `%APPDATA%\hasami\data\models`                        |
//!
//! La variable de entorno `HASAMI_HOME` sobrescribe el directorio base de datos y de
//! configuración (útil para tests y entornos portables).
//!
//! Directorio de configuración (override opcional de `models.json`):
//! `~/.config/hasami/models.json` en Linux, `~/Library/Application Support/hasami/` en macOS y
//! `%APPDATA%\hasami\config\` en Windows.

use std::{fmt, path::PathBuf, str::FromStr};

use directories::ProjectDirs;
use serde::{Deserialize, Serialize};

use crate::error::{HasamiError, Result};

/// Variable de entorno para sobrescribir el directorio base de datos de Hasami.
pub const ENV_HOME: &str = "HASAMI_HOME";
/// Variable de entorno para sobrescribir el dispositivo (`auto`, `gpu`, `cpu`).
pub const ENV_DEVICE: &str = "HASAMI_DEVICE";

/// Dispositivo de cómputo solicitado por el usuario.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Device {
    /// WebGPU si está disponible; si no, CPU (fallback silencioso).
    #[default]
    Auto,
    /// Prefiere WebGPU y avisa (log `warn`) si tiene que caer a CPU.
    Gpu,
    /// Solo CPU.
    Cpu,
}

impl Device {
    pub const ALL: [Device; 3] = [Device::Auto, Device::Gpu, Device::Cpu];

    pub const fn as_str(self) -> &'static str {
        match self {
            Device::Auto => "auto",
            Device::Gpu => "gpu",
            Device::Cpu => "cpu",
        }
    }
}

impl fmt::Display for Device {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for Device {
    type Err = HasamiError;

    fn from_str(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "auto" => Ok(Device::Auto),
            "gpu" => Ok(Device::Gpu),
            "cpu" => Ok(Device::Cpu),
            other => Err(HasamiError::InvalidDevice(other.to_owned())),
        }
    }
}

/// Configuración resuelta del motor.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Config {
    /// Directorio base de datos (`.../hasami`).
    pub data_dir: PathBuf,
    /// Directorio de configuración del usuario (puede contener un `models.json` propio).
    pub config_dir: PathBuf,
    /// Directorio donde viven los pesos `.onnx` descargados.
    pub models_dir: PathBuf,
    /// Dispositivo solicitado.
    pub device: Device,
}

impl Config {
    /// Construye una configuración con rutas por defecto del SO (o `HASAMI_HOME`).
    pub fn discover() -> Result<Self> {
        if let Some(home) = home_override() {
            return Ok(Self::with_data_dir(home));
        }
        let dirs = ProjectDirs::from("", "", "hasami").ok_or(HasamiError::NoHomeDir)?;
        let mut config = Self::with_data_dir(dirs.data_dir());
        config.config_dir = dirs.config_dir().to_path_buf();
        Ok(config)
    }

    /// Construye una configuración a partir de un directorio base explícito
    /// (datos y configuración comparten directorio).
    pub fn with_data_dir(data_dir: impl Into<PathBuf>) -> Self {
        let data_dir = data_dir.into();
        let models_dir = data_dir.join("models");
        Self {
            config_dir: data_dir.clone(),
            data_dir,
            models_dir,
            device: Device::Auto,
        }
    }

    /// Cambia el dispositivo solicitado.
    #[must_use]
    pub fn with_device(mut self, device: Device) -> Self {
        self.device = device;
        self
    }

    /// Ruta donde el usuario puede colocar su propio `models.json` (override del embebido).
    pub fn catalog_override_path(&self) -> PathBuf {
        self.config_dir.join("models.json")
    }

    /// Ruta absoluta esperada para el archivo de un modelo.
    pub fn model_path(&self, filename: &str) -> PathBuf {
        self.models_dir.join(filename)
    }
}

fn home_override() -> Option<PathBuf> {
    std::env::var_os(ENV_HOME)
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
}

/// Directorio base de datos: `HASAMI_HOME` o el estándar del SO.
pub fn default_data_dir() -> Result<PathBuf> {
    if let Some(custom) = home_override() {
        return Ok(custom);
    }
    ProjectDirs::from("", "", "hasami")
        .map(|dirs| dirs.data_dir().to_path_buf())
        .ok_or(HasamiError::NoHomeDir)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn device_parses_case_insensitive() {
        assert_eq!("AUTO".parse::<Device>().unwrap(), Device::Auto);
        assert_eq!(" gpu ".parse::<Device>().unwrap(), Device::Gpu);
        assert_eq!("cpu".parse::<Device>().unwrap(), Device::Cpu);
        assert!("tpu".parse::<Device>().is_err());
    }

    #[test]
    fn device_display_roundtrip() {
        for d in Device::ALL {
            assert_eq!(d.to_string().parse::<Device>().unwrap(), d);
        }
    }

    #[test]
    fn models_dir_is_under_data_dir() {
        let cfg = Config::with_data_dir("/tmp/hasami-test");
        assert_eq!(cfg.models_dir, PathBuf::from("/tmp/hasami-test/models"));
        assert_eq!(
            cfg.model_path("x.onnx"),
            PathBuf::from("/tmp/hasami-test/models/x.onnx")
        );
        assert_eq!(cfg.device, Device::Auto);
        assert_eq!(
            cfg.catalog_override_path(),
            PathBuf::from("/tmp/hasami-test/models.json")
        );
    }
}
