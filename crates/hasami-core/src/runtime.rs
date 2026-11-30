//! Inicializador de sesiones ONNX Runtime (`ort` v2) con aceleración GPU multiplataforma.
//!
//! Orden de proveedores de ejecución (EP):
//!
//! | `Device` | EPs registrados        | Comportamiento                                   |
//! |----------|------------------------|--------------------------------------------------|
//! | `Auto`   | `[WebGPU, CPU]`        | Fallback silencioso a CPU                        |
//! | `Gpu`    | `[WebGPU, CPU]`        | Fallback a CPU con `tracing::warn!`              |
//! | `Cpu`    | `[CPU]`                | Nunca toca la GPU                                |
//!
//! WebGPU usa Dawn: Vulkan (Linux), D3D12 (Windows) y Metal (macOS). ONNX Runtime ignora los
//! EP que no puede registrar y continúa con el siguiente, de modo que la falta de driver
//! gráfico nunca es un error fatal.

use std::{
    path::Path,
    sync::{Arc, Mutex},
};

use ort::{
    environment::Environment,
    ep::{self, ExecutionProvider, ExecutionProviderDispatch},
    session::Session,
};

use crate::{
    config::Device,
    error::{HasamiError, Result},
};

/// Backend de cómputo concreto.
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

/// Orden de preferencia de backends para un [`Device`] (lógica pura, testeable sin GPU).
pub fn backend_preference(device: Device) -> &'static [Backend] {
    match device {
        Device::Auto | Device::Gpu => &[Backend::WebGpu, Backend::Cpu],
        Device::Cpu => &[Backend::Cpu],
    }
}

/// `true` si la build de ONNX Runtime incluye el EP WebGPU.
///
/// Que esté compilado no garantiza que haya un adaptador Vulkan/D3D12/Metal utilizable;
/// en ese caso ONNX Runtime degrada a CPU al crear la sesión.
pub fn webgpu_available() -> bool {
    ep::WebGPU::is_available().unwrap_or(false)
}

fn dispatch_for(device: Device) -> Vec<ExecutionProviderDispatch> {
    backend_preference(device)
        .iter()
        .map(|backend| match backend {
            Backend::WebGpu => ep::WebGPU::default().build(),
            Backend::Cpu => ep::CPU::default().build(),
        })
        .collect()
}

static ENVIRONMENT: Mutex<Option<Environment>> = Mutex::new(None);

/// ONNX Runtime solo admite un `Environment` por proceso; se comparte entre `Runtime`s.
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

/// Fábrica de sesiones ONNX configuradas según el [`Device`] solicitado.
#[derive(Clone)]
pub struct Runtime {
    env: Environment,
    device: Device,
}

impl std::fmt::Debug for Runtime {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Runtime")
            .field("device", &self.device)
            .finish()
    }
}

impl Runtime {
    /// Inicializa (o reutiliza) el entorno de ONNX Runtime del proceso.
    pub fn new(device: Device) -> Result<Arc<Self>> {
        let env = shared_environment()?;
        if device == Device::Gpu && !webgpu_available() {
            tracing::warn!("--device gpu solicitado pero WebGPU no está disponible; usando CPU");
        }
        Ok(Arc::new(Self { env, device }))
    }

    pub fn device(&self) -> Device {
        self.device
    }

    /// Backends que se intentarán, en orden.
    pub fn backends(&self) -> &'static [Backend] {
        backend_preference(self.device)
    }

    /// Crea una sesión a partir de un archivo `.onnx` ya descargado y verificado.
    pub fn session_from_file(&self, model_path: &Path) -> Result<Session> {
        if !model_path.is_file() {
            return Err(HasamiError::ModelNotInstalled(model_path.to_path_buf()));
        }
        let mut builder = Session::builder(&self.env)?
            .with_execution_providers(dispatch_for(self.device))
            .map_err(|e| HasamiError::Runtime(e.to_string()))?;
        let session = builder.commit_from_file(model_path)?;
        tracing::debug!(model = %model_path.display(), device = %self.device, "sesión ONNX creada");
        Ok(session)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn auto_and_gpu_prefer_webgpu_then_cpu() {
        for d in [Device::Auto, Device::Gpu] {
            assert_eq!(backend_preference(d), &[Backend::WebGpu, Backend::Cpu]);
        }
    }

    #[test]
    fn cpu_never_uses_gpu() {
        assert_eq!(backend_preference(Device::Cpu), &[Backend::Cpu]);
    }

    #[test]
    fn runtime_initializes_and_reports_missing_model() {
        // Comprueba que ONNX Runtime enlaza y se inicializa; no requiere GPU ni modelos.
        let rt = Runtime::new(Device::Cpu).expect("ONNX Runtime debe inicializarse");
        assert_eq!(rt.device(), Device::Cpu);
        // Segunda inicialización en el mismo proceso: debe reutilizar el entorno.
        Runtime::new(Device::Auto).expect("el entorno se comparte");
        let err = rt
            .session_from_file(Path::new("/nonexistent/model.onnx"))
            .unwrap_err();
        assert!(matches!(err, HasamiError::ModelNotInstalled(_)));
        eprintln!("webgpu compilado en ORT: {}", webgpu_available());
    }

    #[test]
    fn cpu_is_always_last_resort() {
        for d in Device::ALL {
            assert_eq!(backend_preference(d).last(), Some(&Backend::Cpu));
        }
    }
}
