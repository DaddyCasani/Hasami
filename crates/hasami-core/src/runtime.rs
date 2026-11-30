//! Sesiones ONNX Runtime (`ort` v2) con aceleración GPU multiplataforma.
//!
//! WebGPU usa Dawn: Vulkan (Linux), D3D12 (Windows) y Metal (macOS).
//!
//! | `Device` | Comportamiento                                                              |
//! |----------|-----------------------------------------------------------------------------|
//! | `Auto`   | Intenta WebGPU; si no se puede registrar, CPU en silencio (log `debug`)      |
//! | `Gpu`    | Exige WebGPU: si no está disponible devuelve [`HasamiError::GpuUnavailable`] |
//! | `Cpu`    | Solo CPU, nunca toca la GPU                                                 |
//!
//! Los nodos que el EP de WebGPU no soporte se ejecutan en el CPU EP que ONNX Runtime añade
//! siempre; "WebGPU activo" significa que el EP se registró y es el preferido.

use std::{path::Path, sync::Mutex};

use ort::{
    environment::Environment,
    ep::{self, ExecutionProvider},
    session::Session,
};

use crate::{
    config::Device,
    error::{HasamiError, Result},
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

static ENVIRONMENT: Mutex<Option<Environment>> = Mutex::new(None);

/// ONNX Runtime solo admite un `Environment` por proceso; se comparte entre sesiones.
fn shared_environment() -> Result<Environment> {
    let mut slot = ENVIRONMENT
        .lock()
        .map_err(|_| HasamiError::Runtime("mutex del entorno ONNX envenenado".into()))?;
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

fn build_session(env: &Environment, model_path: &Path, backend: Backend) -> Result<Session> {
    let mut builder = Session::builder(env)?;
    if backend == Backend::WebGpu {
        // `error_on_failure`: si el EP no se puede registrar (sin Vulkan, sin adaptador...)
        // ONNX Runtime devuelve error en lugar de degradar sin avisar. Así sabemos con
        // certeza qué backend quedó activo.
        builder = builder
            .with_execution_providers([ep::WebGPU::default().build().error_on_failure()])
            .map_err(|e| HasamiError::Runtime(e.to_string()))?;
    } else {
        builder = builder
            .with_execution_providers([ep::CPU::default().build()])
            .map_err(|e| HasamiError::Runtime(e.to_string()))?;
    }
    Ok(builder.commit_from_file(model_path)?)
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

    let (session, backend) = match device {
        Device::Cpu => (build_session(&env, model_path, Backend::Cpu)?, Backend::Cpu),
        Device::Gpu => {
            let session = build_session(&env, model_path, Backend::WebGpu).map_err(|e| {
                HasamiError::GpuUnavailable(format!(
                    "{e}. Comprueba el driver Vulkan (`vulkaninfo --summary`) o usa --device cpu"
                ))
            })?;
            (session, Backend::WebGpu)
        }
        Device::Auto => match build_session(&env, model_path, Backend::WebGpu) {
            Ok(session) => (session, Backend::WebGpu),
            Err(e) => {
                tracing::debug!(error = %e, "WebGPU no disponible; usando CPU");
                (build_session(&env, model_path, Backend::Cpu)?, Backend::Cpu)
            }
        },
    };

    tracing::info!(
        model = %model_path.display(),
        requested = %device,
        provider = %backend,
        "proveedor de ejecución activo"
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
    }
}
