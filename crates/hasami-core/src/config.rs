//! Configuration: per-platform cache paths and device selection.
//!
//! Default model paths (via `directories`, without `qualifier` or `organization`):
//!
//! | SO      | Ruta                                                  |
//! |---------|-------------------------------------------------------|
//! | Linux   | `~/.local/share/hasami/models` (honors `XDG_DATA_HOME`) |
//! | macOS   | `~/Library/Application Support/hasami/models`         |
//! | Windows | `%APPDATA%\hasami\data\models`                        |
//!
//! The `HASAMI_HOME` environment variable overrides the base data and
//! configuration directory (useful for tests and portable setups).
//!
//! Configuration directory (optional `models.json` override):
//! `~/.config/hasami/models.json` on Linux, `~/Library/Application Support/hasami/` on macOS and
//! `%APPDATA%\hasami\config\` on Windows.

use std::{fmt, path::PathBuf, str::FromStr};

use directories::ProjectDirs;
use serde::{Deserialize, Serialize};

use crate::error::{HasamiError, Result};

/// Environment variable to override Hasami's base data directory.
pub const ENV_HOME: &str = "HASAMI_HOME";
/// Environment variable to override the device (`auto`, `gpu`, `cpu`).
pub const ENV_DEVICE: &str = "HASAMI_DEVICE";

/// Compute device requested by the user.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Device {
    /// WebGPU if available; otherwise CPU (silent fallback).
    #[default]
    Auto,
    /// Prefers WebGPU and warns (`warn` log) if it has to fall back to the CPU.
    Gpu,
    /// CPU only.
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

/// Resolved engine configuration.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Config {
    /// Base data directory (`.../hasami`).
    pub data_dir: PathBuf,
    /// User configuration directory (may contain its own `models.json`).
    pub config_dir: PathBuf,
    /// Directory where the downloaded `.onnx` weights live.
    pub models_dir: PathBuf,
    /// Requested device.
    pub device: Device,
}

impl Config {
    /// Builds a configuration with the OS default paths (or `HASAMI_HOME`).
    pub fn discover() -> Result<Self> {
        if let Some(home) = home_override() {
            return Ok(Self::with_data_dir(home));
        }
        let dirs = ProjectDirs::from("", "", "hasami").ok_or(HasamiError::NoHomeDir)?;
        let mut config = Self::with_data_dir(dirs.data_dir());
        config.config_dir = dirs.config_dir().to_path_buf();
        Ok(config)
    }

    /// Builds a configuration from an explicit base directory
    /// (data and configuration share the directory).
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

    /// Changes the requested device.
    #[must_use]
    pub fn with_device(mut self, device: Device) -> Self {
        self.device = device;
        self
    }

    /// Path where the user can place their own `models.json` (override of the embedded one).
    pub fn catalog_override_path(&self) -> PathBuf {
        self.config_dir.join("models.json")
    }

    /// Expected absolute path of a model's file.
    pub fn model_path(&self, filename: &str) -> PathBuf {
        self.models_dir.join(filename)
    }
}

fn home_override() -> Option<PathBuf> {
    std::env::var_os(ENV_HOME)
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
}

/// Base data directory: `HASAMI_HOME` or the OS standard.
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
