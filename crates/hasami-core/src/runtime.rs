//! ONNX Runtime sessions (`ort` v2) with cross-platform GPU acceleration.
//!
//! WebGPU uses Dawn: Vulkan (Linux), D3D12 (Windows) and Metal (macOS).
//!
//! | `Device` | Behavior                                                                  |
//! |----------|-----------------------------------------------------------------------------|
//! | `Auto`   | Tries WebGPU; if it cannot be registered, CPU (the reason is logged)         |
//! | `Gpu`    | Requires WebGPU: if it cannot be registered returns [`HasamiError::GpuUnavailable`] |
//! | `Cpu`    | CPU only, never touches the GPU                                              |
//!
//! WebGPU is registered with `error_on_failure`, so ONNX Runtime does not silently degrade
//! and we know for certain which backend ended up active. Nodes the WebGPU EP does not support
//! run on the CPU EP that ONNX Runtime always adds.

use std::{
    path::Path,
    sync::Mutex,
    time::{Duration, Instant},
};

use ort::{
    environment::Environment,
    ep::{self, ExecutionProvider},
    session::Session,
};

use crate::{
    config::Device,
    error::{HasamiError, Result},
    models::Dtype,
    probe,
};

/// Compute backend that ended up active in a session.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Backend {
    WebGpu,
    Cpu,
}

impl Backend {
    pub const fn as_str(self) -> &'static str {
        match self {
            Backend::WebGpu => "webgpu",
            Backend::Cpu => "cpu",
        }
    }
}

impl std::fmt::Display for Backend {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.pad(self.as_str())
    }
}

/// Backend preference order for a [`Device`] (pure logic, testable without a GPU).
pub fn backend_preference(device: Device) -> &'static [Backend] {
    match device {
        Device::Auto => &[Backend::WebGpu, Backend::Cpu],
        Device::Gpu => &[Backend::WebGpu],
        Device::Cpu => &[Backend::Cpu],
    }
}

/// `true` if the ONNX Runtime build includes the WebGPU EP.
///
/// Being compiled in does not guarantee a usable Vulkan/D3D12/Metal adapter.
pub fn webgpu_compiled() -> bool {
    ep::WebGPU::is_available().unwrap_or(false)
}

/// Runtime information for diagnostics (`hasami doctor`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RuntimeInfo {
    /// ONNX Runtime build string (version, commit, flags).
    pub ort_build_info: String,
    /// ONNX Runtime API version `ort` was compiled against (`1.<n>`).
    pub ort_api_version: u32,
    pub webgpu_compiled: bool,
    pub os: &'static str,
    pub arch: &'static str,
    /// Graphics API Dawn uses on this system.
    pub graphics_api: &'static str,
}

pub fn runtime_info() -> RuntimeInfo {
    RuntimeInfo {
        ort_build_info: ort::info().to_owned(),
        ort_api_version: ort::MINOR_VERSION,
        webgpu_compiled: webgpu_compiled(),
        os: std::env::consts::OS,
        arch: std::env::consts::ARCH,
        graphics_api: graphics_api(),
    }
}

const fn graphics_api() -> &'static str {
    if cfg!(target_os = "windows") {
        "Direct3D 12"
    } else if cfg!(target_os = "macos") {
        "Metal"
    } else {
        "Vulkan"
    }
}

/// Actionable hint when WebGPU could not be registered.
fn gpu_hint() -> &'static str {
    if cfg!(target_os = "windows") {
        "Update the GPU driver (Direct3D 12) or use --device cpu"
    } else if cfg!(target_os = "macos") {
        "WebGPU uses Metal: check that macOS supports your GPU, or use --device cpu"
    } else {
        "Comprueba que Vulkan funciona (`vulkaninfo --summary` debe listar tu GPU), que el \
         driver Mesa/NVIDIA/AMD está instalado y que tu usuario puede acceder a /dev/dri; \
         o usa --device cpu"
    }
}

static ENVIRONMENT: Mutex<Option<Environment>> = Mutex::new(None);

/// ONNX Runtime only supports one `Environment` per process; it is shared between sessions.
fn shared_environment() -> Result<Environment> {
    let mut slot = ENVIRONMENT
        .lock()
        .map_err(|_| HasamiError::Runtime("ONNX environment mutex is poisoned".into()))?;
    if let Some(env) = slot.as_ref() {
        return Ok(env.clone());
    }
    let env = ort::init()
        .with_name("hasami")
        .with_telemetry(false)
        .build()?;
    *slot = Some(env.clone());
    Ok(env)
}

/// Origin of the ONNX graph.
#[derive(Clone, Copy)]
enum ModelSource<'a> {
    File(&'a Path),
    Memory(&'a [u8]),
}

fn build_session(env: &Environment, source: ModelSource<'_>, backend: Backend) -> Result<Session> {
    let mut builder = Session::builder(env)?;
    let provider = match backend {
        // `error_on_failure`: if the EP cannot be registered (no Vulkan, no adapter...)
        // ONNX Runtime returns an error instead of silently degrading.
        Backend::WebGpu => ep::WebGPU::default().build().error_on_failure(),
        Backend::Cpu => ep::CPU::default().build(),
    };
    builder = builder
        .with_execution_providers([provider])
        .map_err(|e| HasamiError::Runtime(e.to_string()))?;
    Ok(match source {
        ModelSource::File(path) => builder.commit_from_file(path)?,
        ModelSource::Memory(bytes) => builder.commit_from_memory(bytes)?,
    })
}

/// Creates a session and also returns the backend that ended up active.
pub fn create_session_with_backend(
    model_path: &Path,
    device: Device,
) -> Result<(Session, Backend)> {
    if !model_path.is_file() {
        return Err(HasamiError::ModelNotInstalled(model_path.to_path_buf()));
    }
    let env = shared_environment()?;
    let source = ModelSource::File(model_path);

    let (session, backend) = match device {
        Device::Cpu => (build_session(&env, source, Backend::Cpu)?, Backend::Cpu),
        Device::Gpu => {
            let session = build_session(&env, source, Backend::WebGpu).map_err(|e| {
                tracing::info!(error = %e, "WebGPU could not be registered (--device gpu)");
                HasamiError::GpuUnavailable(format!("{e}. {}", gpu_hint()))
            })?;
            (session, Backend::WebGpu)
        }
        Device::Auto => match build_session(&env, source, Backend::WebGpu) {
            Ok(session) => {
                tracing::info!("WebGPU registered successfully; the GPU will be used");
                (session, Backend::WebGpu)
            }
            Err(e) => {
                tracing::info!(reason = %e, "WebGPU unavailable; falling back to CPU");
                (build_session(&env, source, Backend::Cpu)?, Backend::Cpu)
            }
        },
    };

    tracing::info!(
        model = %model_path.display(),
        requested = %device,
        provider = %backend,
        "active execution provider"
    );
    Ok((session, backend))
}

/// Creates an ONNX session for `model_path` according to the requested [`Device`].
///
/// Logs (`info`) which execution provider ended up active; use
/// [`create_session_with_backend`] if you need to know it programmatically.
pub fn create_session(model_path: &Path, device: Device) -> Result<Session> {
    create_session_with_backend(model_path, device).map(|(session, _)| session)
}

/// Checks that `backend` registers correctly using a minimal in-memory model
/// (no downloaded weights required). Returns how long creating the session took.
pub fn probe_backend(backend: Backend) -> Result<Duration> {
    let env = shared_environment()?;
    let model = probe::mean_over_channels(8, 8, Dtype::Fp32, Dtype::Fp32);
    let started = Instant::now();
    build_session(&env, ModelSource::Memory(&model), backend)?;
    Ok(started.elapsed())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preference_per_device() {
        assert_eq!(
            backend_preference(Device::Auto),
            &[Backend::WebGpu, Backend::Cpu]
        );
        assert_eq!(backend_preference(Device::Gpu), &[Backend::WebGpu]);
        assert_eq!(backend_preference(Device::Cpu), &[Backend::Cpu]);
    }

    #[test]
    fn missing_model_is_reported_before_touching_the_runtime() {
        for device in Device::ALL {
            let err = create_session(Path::new("/nonexistent/model.onnx"), device).unwrap_err();
            assert!(matches!(err, HasamiError::ModelNotInstalled(_)));
        }
    }

    #[test]
    fn webgpu_is_compiled_in() {
        // The `ort` `webgpu` feature must be enabled in this build.
        assert!(webgpu_compiled());
        assert!(runtime_info().webgpu_compiled);
    }

    #[test]
    fn runtime_info_reports_ort_build() {
        let info = runtime_info();
        assert!(info.ort_build_info.contains("ORT Build Info"));
        assert!(info.ort_api_version >= 17);
        assert!(!info.os.is_empty() && !info.arch.is_empty());
    }

    #[test]
    fn cpu_probe_always_registers() {
        // Probe without real weights: the minimal session is created on the CPU.
        probe_backend(Backend::Cpu).expect("el CPU EP siempre se registra");
    }

    #[test]
    fn gpu_error_message_is_actionable() {
        let hint = gpu_hint();
        assert!(hint.contains("--device cpu"));
        if cfg!(target_os = "linux") {
            assert!(hint.contains("vulkaninfo --summary"));
        }
    }
}
