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

use std::{
    collections::BTreeMap,
    fmt,
    path::{Path, PathBuf},
    str::FromStr,
};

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

    /// Path of the saved per-task device preferences (written by `hasami doctor --save`).
    pub fn preferences_path(&self) -> PathBuf {
        self.config_dir.join(PREFERENCES_FILE)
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

/// File name of the saved preferences, inside the configuration directory.
pub const PREFERENCES_FILE: &str = "preferences.json";

/// Task ids used as keys of [`Preferences::devices`] (the same as in `models.json`).
pub const TASK_BACKGROUND_REMOVAL: &str = "background_removal";
pub const TASK_UPSCALE: &str = "upscale";

/// Per-user settings saved by `hasami doctor --save`.
///
/// For each task, the device that measured fastest on this machine. `--device auto` follows
/// it; an explicit `--device gpu` or `--device cpu` never does. No entry means "keep the
/// default behavior" (WebGPU first, silent fallback to the CPU).
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct Preferences {
    /// Always `1` for now.
    pub schema_version: u32,
    /// Recommended device per task id; only `gpu` and `cpu` are ever stored.
    pub devices: BTreeMap<String, Device>,
}

impl Preferences {
    pub const SCHEMA_VERSION: u32 = 1;

    /// Loads the preferences; a missing file is not an error (it yields the defaults).
    pub fn load(path: &Path) -> Result<Self> {
        let text = match std::fs::read_to_string(path) {
            Ok(text) => text,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Self::default()),
            Err(e) => return Err(HasamiError::io(path, e)),
        };
        let prefs: Self = serde_json::from_str(&text)?;
        if prefs.devices.values().any(|d| *d == Device::Auto) {
            return Err(HasamiError::InvalidOptions(
                "preferences must name a concrete device (gpu or cpu), not `auto`".into(),
            ));
        }
        Ok(prefs)
    }

    /// Writes the preferences (creating the directory), through a temporary file so a crash
    /// never leaves a half-written one.
    pub fn save(&self, path: &Path) -> Result<()> {
        if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
            std::fs::create_dir_all(parent).map_err(|e| HasamiError::io(parent, e))?;
        }
        let mut body = serde_json::to_string_pretty(&Self {
            schema_version: Self::SCHEMA_VERSION,
            devices: self.devices.clone(),
        })?;
        body.push('\n');
        let tmp = path.with_extension("json.tmp");
        std::fs::write(&tmp, body).map_err(|e| HasamiError::io(&tmp, e))?;
        std::fs::rename(&tmp, path).map_err(|e| HasamiError::io(path, e))
    }

    /// The device to use for `task` when the user asked for `requested`, and the saved
    /// preference that decided it (if any).
    ///
    /// Only `auto` follows a preference: a saved `cpu` becomes [`Device::Cpu`]; a saved `gpu`
    /// stays [`Device::Auto`] (WebGPU first, falling back to the CPU if it fails at run time,
    /// which is what a user who measured the GPU as faster still wants).
    pub fn resolve(&self, requested: Device, task: &str) -> (Device, Option<Device>) {
        if requested != Device::Auto {
            return (requested, None);
        }
        match self.devices.get(task).copied() {
            Some(Device::Cpu) => (Device::Cpu, Some(Device::Cpu)),
            Some(Device::Gpu) => (Device::Auto, Some(Device::Gpu)),
            _ => (Device::Auto, None),
        }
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
    fn preferences_roundtrip_and_a_missing_file_means_defaults() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("sub").join(PREFERENCES_FILE);
        assert_eq!(Preferences::load(&path).unwrap(), Preferences::default());

        let mut prefs = Preferences::default();
        prefs
            .devices
            .insert(TASK_BACKGROUND_REMOVAL.into(), Device::Cpu);
        prefs.devices.insert(TASK_UPSCALE.into(), Device::Gpu);
        prefs.save(&path).unwrap();
        let loaded = Preferences::load(&path).unwrap();
        assert_eq!(loaded.devices, prefs.devices);
        assert_eq!(loaded.schema_version, Preferences::SCHEMA_VERSION);
        assert!(!path.with_extension("json.tmp").exists());
    }

    #[test]
    fn invalid_preferences_are_errors() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join(PREFERENCES_FILE);
        std::fs::write(&path, "{ not json").unwrap();
        assert!(Preferences::load(&path).is_err());
        std::fs::write(&path, r#"{"devices": {"upscale": "auto"}}"#).unwrap();
        assert!(Preferences::load(&path).is_err());
        std::fs::write(&path, r#"{"devices": {"upscale": "tpu"}}"#).unwrap();
        assert!(Preferences::load(&path).is_err());
    }

    #[test]
    fn only_auto_follows_the_saved_preference() {
        let mut prefs = Preferences::default();
        prefs
            .devices
            .insert(TASK_BACKGROUND_REMOVAL.into(), Device::Cpu);
        prefs.devices.insert(TASK_UPSCALE.into(), Device::Gpu);

        // Saved cpu: auto becomes cpu. Saved gpu: auto stays auto (with the GPU-first fallback).
        assert_eq!(
            prefs.resolve(Device::Auto, TASK_BACKGROUND_REMOVAL),
            (Device::Cpu, Some(Device::Cpu))
        );
        assert_eq!(
            prefs.resolve(Device::Auto, TASK_UPSCALE),
            (Device::Auto, Some(Device::Gpu))
        );
        // Explicit choices win, and there is no preference for unknown tasks.
        assert_eq!(
            prefs.resolve(Device::Gpu, TASK_BACKGROUND_REMOVAL),
            (Device::Gpu, None)
        );
        assert_eq!(
            prefs.resolve(Device::Cpu, TASK_UPSCALE),
            (Device::Cpu, None)
        );
        assert_eq!(
            prefs.resolve(Device::Auto, "vectorize"),
            (Device::Auto, None)
        );
        // Nothing saved: today's behavior.
        assert_eq!(
            Preferences::default().resolve(Device::Auto, TASK_UPSCALE),
            (Device::Auto, None)
        );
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
            cfg.preferences_path(),
            PathBuf::from("/tmp/hasami-test/preferences.json")
        );
        assert_eq!(
            cfg.catalog_override_path(),
            PathBuf::from("/tmp/hasami-test/models.json")
        );
    }
}
