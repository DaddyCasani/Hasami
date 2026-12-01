//! Sesiones ONNX Runtime (`ort` v2) con aceleración GPU multiplataforma.
//!
//! WebGPU usa Dawn: Vulkan (Linux), D3D12 (Windows) y Metal (macOS).
//!
//! | `Device` | Comportamiento                                                              |
//! |----------|-----------------------------------------------------------------------------|
//! | `Auto`   | Intenta WebGPU; si no se puede registrar, CPU (el motivo queda en el log)    |
//! | `Gpu`    | Exige WebGPU: si no se puede registrar devuelve [`HasamiError::GpuUnavailable`] |
//! | `Cpu`    | Solo CPU, nunca toca la GPU                                                 |
//!
//! WebGPU se registra con `error_on_failure`, de modo que ONNX Runtime no degrada en silencio
//! y sabemos con certeza qué backend quedó activo. Los nodos que el EP de WebGPU no soporte se
//! ejecutan en el CPU EP que ONNX Runtime añade siempre.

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

/// Backend de cómputo que quedó activo en una sesión.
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

/// Orden de preferencia de backends para un [`Device`] (lógica pura, testeable sin GPU).
pub fn backend_preference(device: Device) -> &'static [Backend] {
    match device {
        Device::Auto => &[Backend::WebGpu, Backend::Cpu],
        Device::Gpu => &[Backend::WebGpu],
        Device::Cpu => &[Backend::Cpu],
    }
}

/// `true` si la build de ONNX Runtime incluye el EP WebGPU.
///
/// Que esté compilado no garantiza que haya un adaptador Vulkan/D3D12/Metal utilizable.
pub fn webgpu_compiled() -> bool {
    ep::WebGPU::is_available().unwrap_or(false)
}

/// Información del runtime para diagnóstico (`hasami doctor`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RuntimeInfo {
    /// Cadena de build de ONNX Runtime (versión, commit, flags).
    pub ort_build_info: String,
    /// Versión de la API de ONNX Runtime con la que se compiló `ort` (`1.<n>`).
    pub ort_api_version: u32,
    pub webgpu_compiled: bool,
    pub os: &'static str,
    pub arch: &'static str,
    /// API gráfica que usa Dawn en este sistema.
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

/// Sugerencia accionable cuando WebGPU no se pudo registrar.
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

/// ONNX Runtime solo admite un `Environment` por proceso; se comparte entre sesiones.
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

/// Origen del grafo ONNX.
#[derive(Clone, Copy)]
enum ModelSource<'a> {
    File(&'a Path),
    Memory(&'a [u8]),
}

fn build_session(env: &Environment, source: ModelSource<'_>, backend: Backend) -> Result<Session> {
    let mut builder = Session::builder(env)?;
    let provider = match backend {
        // `error_on_failure`: si el EP no se puede registrar (sin Vulkan, sin adaptador...)
        // ONNX Runtime devuelve error en lugar de degradar sin avisar.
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

/// Crea una sesión y devuelve también el backend que quedó activo.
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

/// Crea una sesión ONNX para `model_path` según el [`Device`] solicitado.
///
/// Registra en el log (`info`) qué proveedor de ejecución quedó activo; usa
/// [`create_session_with_backend`] si necesitas conocerlo programáticamente.
pub fn create_session(model_path: &Path, device: Device) -> Result<Session> {
    create_session_with_backend(model_path, device).map(|(session, _)| session)
}

/// Comprueba que `backend` se registra correctamente usando un modelo mínimo en memoria
/// (no requiere pesos descargados). Devuelve lo que tardó crear la sesión.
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
        // El feature `webgpu` de `ort` debe estar activo en esta build.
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
        // Sonda sin pesos reales: la sesión mínima se crea en CPU.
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
