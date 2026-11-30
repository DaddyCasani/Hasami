//! Catálogo de modelos (`models.json`) y gestor de descargas con verificación SHA-256.
//!
//! Principio de licencias: el repositorio solo contiene **código MIT**. Los pesos de los
//! modelos jamás se versionan; se descargan bajo demanda a la caché del usuario y se
//! verifican contra el `sha256` declarado en `models.json`.
//!
//! El catálogo por defecto va embebido en el binario; si existe un `models.json` en el
//! directorio de configuración del usuario ([`Config::catalog_override_path`]) lo reemplaza.

use std::{
    collections::HashSet,
    fmt,
    future::Future,
    path::{Path, PathBuf},
    sync::Arc,
    time::Duration,
};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use tokio::io::AsyncWriteExt;

use crate::{
    config::Config,
    error::{HasamiError, Result},
};

/// Versión del esquema de `models.json` soportada por este build.
pub const SUPPORTED_SCHEMA_VERSION: u32 = 1;

/// Valor marcador: el hash aún no se ha verificado contra el artefacto real.
pub const PLACEHOLDER_SHA256: &str = "TODO_VERIFY_SHA256";
/// Valor marcador: la URL de descarga aún no se ha verificado.
pub const PLACEHOLDER_URL: &str = "TODO_VERIFY_URL";

/// Catálogo oficial embebido en el binario (copia de `models.json` en la raíz).
const EMBEDDED_CATALOG: &str = include_str!("../../../models.json");

/// Tarea que resuelve un modelo.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ModelTask {
    BackgroundRemoval,
    Upscale,
}

impl ModelTask {
    pub const fn as_str(self) -> &'static str {
        match self {
            ModelTask::BackgroundRemoval => "background_removal",
            ModelTask::Upscale => "upscale",
        }
    }
}

impl fmt::Display for ModelTask {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.pad(self.as_str())
    }
}

/// Parámetros de preprocesado de entrada de un modelo de segmentación.
///
/// Cada modelo se entrenó con su propia normalización (p. ej. BEN2 usa RGB en `[0, 1]` sin
/// media/desviación, BiRefNet usa las de ImageNet), por eso viven en el catálogo.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PreprocessSpec {
    /// Lado (px) del cuadrado de entrada del modelo.
    pub input_size: u32,
    /// Media por canal RGB aplicada tras escalar a `[0, 1]`.
    pub mean: [f32; 3],
    /// Desviación por canal RGB.
    pub std: [f32; 3],
}

impl Default for PreprocessSpec {
    /// 1024x1024 con normalización ImageNet.
    fn default() -> Self {
        Self {
            input_size: 1024,
            mean: [0.485, 0.456, 0.406],
            std: [0.229, 0.224, 0.225],
        }
    }
}

/// Cómo interpretar la salida del modelo.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Activation {
    /// Aplica sigmoide solo si hay valores fuera de `[0, 1]` (logits).
    #[default]
    Auto,
    /// Aplica sigmoide siempre.
    Sigmoid,
    /// La salida ya es una probabilidad.
    None,
}

/// Parámetros de postprocesado de la máscara.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PostprocessSpec {
    #[serde(default)]
    pub activation: Activation,
    /// Reescala la máscara para que su mínimo sea 0 y su máximo 1.
    #[serde(default)]
    pub min_max_normalize: bool,
}

/// Entrada del catálogo.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModelEntry {
    pub id: String,
    #[serde(default)]
    pub name: Option<String>,
    pub task: ModelTask,
    /// Identificador SPDX de la licencia de los **pesos** (no del código de Hasami).
    pub license: String,
    pub commercial_use: bool,
    #[serde(default)]
    pub default: bool,
    /// Repositorio origen (p. ej. `PramaLLC/BEN2`).
    #[serde(default)]
    pub repo: Option<String>,
    /// Fuente alternativa (p. ej. `OpenModelDB/...`).
    #[serde(default)]
    pub source: Option<String>,
    /// Nombre de archivo local dentro del directorio de modelos.
    pub filename: String,
    pub download_url: String,
    pub sha256: String,
    #[serde(default)]
    pub size_bytes: Option<u64>,
    /// Factor de escala (solo `upscale`).
    #[serde(default)]
    pub scale: Option<u32>,
    /// Preprocesado (solo `background_removal`; por defecto ImageNet 1024x1024).
    #[serde(default)]
    pub preprocess: Option<PreprocessSpec>,
    /// Postprocesado (solo `background_removal`).
    #[serde(default)]
    pub postprocess: Option<PostprocessSpec>,
    /// Texto de atribución requerido por la licencia (p. ej. CC-BY-4.0).
    #[serde(default)]
    pub attribution: Option<String>,
    #[serde(default)]
    pub notes: Option<String>,
}

impl ModelEntry {
    /// Nombre legible (cae al `id` si no hay `name`).
    pub fn display_name(&self) -> &str {
        self.name.as_deref().unwrap_or(&self.id)
    }

    /// `true` si el hash ya no es el placeholder.
    pub fn has_verified_sha256(&self) -> bool {
        is_hex_sha256(&self.sha256)
    }

    /// `true` si la URL ya no es el placeholder.
    pub fn has_verified_url(&self) -> bool {
        self.download_url != PLACEHOLDER_URL && !self.download_url.is_empty()
    }

    /// `true` si hay una URL real desde la que descargar.
    pub fn is_downloadable(&self) -> bool {
        self.has_verified_url()
    }

    /// Preprocesado efectivo (el del catálogo o el valor por defecto).
    pub fn preprocess_spec(&self) -> PreprocessSpec {
        self.preprocess.clone().unwrap_or_default()
    }

    /// Postprocesado efectivo.
    pub fn postprocess_spec(&self) -> PostprocessSpec {
        self.postprocess.unwrap_or_default()
    }
}

/// Origen del catálogo cargado.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CatalogSource {
    /// Catálogo embebido en el binario.
    Embedded,
    /// `models.json` del usuario.
    UserOverride(PathBuf),
}

/// Catálogo completo (`schema_version` + `models[]`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModelCatalog {
    pub schema_version: u32,
    pub models: Vec<ModelEntry>,
}

impl ModelCatalog {
    /// Catálogo oficial embebido en el binario.
    pub fn embedded() -> Result<Self> {
        Self::from_json(EMBEDDED_CATALOG)
    }

    /// Carga el catálogo del usuario si existe; si no, el embebido.
    ///
    /// Un `models.json` de usuario inválido es un error (no se ignora en silencio).
    pub fn load(config: &Config) -> Result<(Self, CatalogSource)> {
        let path = config.catalog_override_path();
        if path.is_file() {
            let catalog = Self::from_file(&path)?;
            tracing::info!(path = %path.display(), "usando models.json del usuario");
            Ok((catalog, CatalogSource::UserOverride(path)))
        } else {
            Ok((Self::embedded()?, CatalogSource::Embedded))
        }
    }

    /// Parsea y valida un catálogo desde JSON.
    pub fn from_json(json: &str) -> Result<Self> {
        let catalog: Self = serde_json::from_str(json)
            .map_err(|e| HasamiError::InvalidCatalog(format!("JSON inválido: {e}")))?;
        catalog.validate()?;
        Ok(catalog)
    }

    /// Carga y valida un catálogo desde un archivo.
    pub fn from_file(path: &Path) -> Result<Self> {
        let json = std::fs::read_to_string(path).map_err(|e| HasamiError::io(path, e))?;
        Self::from_json(&json)
            .map_err(|e| HasamiError::InvalidCatalog(format!("{}: {e}", path.display())))
    }

    pub fn get(&self, id: &str) -> Result<&ModelEntry> {
        self.models
            .iter()
            .find(|m| m.id == id)
            .ok_or_else(|| HasamiError::UnknownModel(id.to_owned()))
    }

    /// Modelo por defecto de una tarea.
    pub fn default_for(&self, task: ModelTask) -> Result<&ModelEntry> {
        self.models
            .iter()
            .find(|m| m.task == task && m.default)
            .ok_or_else(|| HasamiError::NoDefaultModel(task.to_string()))
    }

    pub fn by_task(&self, task: ModelTask) -> impl Iterator<Item = &ModelEntry> {
        self.models.iter().filter(move |m| m.task == task)
    }

    /// Reglas de integridad del catálogo.
    pub fn validate(&self) -> Result<()> {
        let bad = |msg: String| Err(HasamiError::InvalidCatalog(msg));

        if self.schema_version != SUPPORTED_SCHEMA_VERSION {
            return bad(format!(
                "schema_version {} no soportado (esperado {SUPPORTED_SCHEMA_VERSION})",
                self.schema_version
            ));
        }
        if self.models.is_empty() {
            return bad("`models` está vacío".into());
        }

        let mut ids = HashSet::new();
        for m in &self.models {
            if m.id.trim().is_empty() {
                return bad("hay un modelo con `id` vacío".into());
            }
            if !ids.insert(m.id.as_str()) {
                return bad(format!("id duplicado `{}`", m.id));
            }
            if m.license.trim().is_empty() {
                return bad(format!("`{}`: falta `license`", m.id));
            }
            if m.repo.is_none() && m.source.is_none() {
                return bad(format!("`{}`: requiere `repo` o `source`", m.id));
            }
            // Evita path traversal al construir la ruta local.
            if m.filename.is_empty()
                || m.filename.contains(['/', '\\'])
                || m.filename == "."
                || m.filename == ".."
            {
                return bad(format!(
                    "`{}`: `filename` inválido `{}` (solo nombre de archivo)",
                    m.id, m.filename
                ));
            }
            if m.sha256 != PLACEHOLDER_SHA256 && !is_hex_sha256(&m.sha256) {
                return bad(format!(
                    "`{}`: `sha256` debe ser 64 hex en minúsculas o `{PLACEHOLDER_SHA256}`",
                    m.id
                ));
            }
            if m.has_verified_url() && !m.download_url.starts_with("https://") {
                return bad(format!("`{}`: `download_url` debe usar https", m.id));
            }
            if m.task == ModelTask::Upscale && m.scale.is_none_or(|s| s < 2) {
                return bad(format!(
                    "`{}`: los modelos `upscale` requieren `scale` >= 2",
                    m.id
                ));
            }
            if m.task == ModelTask::BackgroundRemoval {
                let pre = m.preprocess_spec();
                if !(32..=4096).contains(&pre.input_size) {
                    return bad(format!("`{}`: `input_size` fuera de rango (32-4096)", m.id));
                }
                if pre.std.iter().any(|s| !s.is_finite() || *s <= 0.0)
                    || pre.mean.iter().any(|v| !v.is_finite())
                {
                    return bad(format!("`{}`: `mean`/`std` inválidos (std > 0)", m.id));
                }
            }
        }

        for task in [ModelTask::BackgroundRemoval, ModelTask::Upscale] {
            let defaults = self.by_task(task).filter(|m| m.default).count();
            if defaults > 1 {
                return bad(format!(
                    "la tarea `{task}` tiene {defaults} modelos por defecto"
                ));
            }
        }
        Ok(())
    }
}

/// Estado local de un modelo.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ModelStatus {
    /// No existe el archivo en la caché.
    NotInstalled,
    /// Existe en disco (no se ha re-hasheado; ver [`ModelManager::verify`]).
    Installed { path: PathBuf, size_bytes: u64 },
}

/// Progreso de una descarga.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DownloadProgress {
    pub id: String,
    /// Bytes descargados hasta ahora.
    pub downloaded: u64,
    /// Tamaño total si el servidor lo informa.
    pub total: Option<u64>,
    /// `true` en la última notificación (descarga completa, antes de verificar).
    pub finished: bool,
}

impl DownloadProgress {
    /// Porcentaje 0-100 si se conoce el total.
    pub fn percent(&self) -> Option<u8> {
        let total = self.total.filter(|t| *t > 0)?;
        Some((self.downloaded.saturating_mul(100) / total).min(100) as u8)
    }
}

/// Callback de progreso de descarga.
pub type ProgressCallback = Arc<dyn Fn(&DownloadProgress) + Send + Sync>;

/// Resultado de [`ModelManager::download_model`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DownloadReport {
    pub id: String,
    pub path: PathBuf,
    /// SHA-256 calculado del archivo en disco.
    pub sha256: String,
    pub bytes: u64,
    /// El archivo ya estaba en disco y no se descargó.
    pub already_present: bool,
    /// Hash declarado en el catálogo (`None` si es placeholder).
    pub expected_sha256: Option<String>,
}

impl DownloadReport {
    /// `true` solo si el catálogo tiene hash real y coincide.
    pub fn verified(&self) -> bool {
        self.expected_sha256.as_deref() == Some(self.sha256.as_str())
    }
}

/// Contrato del gestor de modelos (descarga bajo demanda + verificación).
pub trait ModelManager: Send + Sync {
    fn catalog(&self) -> &ModelCatalog;

    /// Ruta local esperada del modelo (exista o no).
    fn local_path(&self, id: &str) -> Result<PathBuf>;

    /// Estado en disco, sin tocar la red.
    fn status(&self, id: &str) -> Result<ModelStatus>;

    /// Re-calcula el SHA-256 del archivo instalado y lo compara con el catálogo.
    fn verify(&self, id: &str) -> impl Future<Output = Result<()>> + Send;

    /// Si el `.onnx` existe devuelve su ruta (sin re-hashear); si no, lo descarga.
    fn ensure_model(&self, id: &str) -> impl Future<Output = Result<PathBuf>> + Send;

    /// Descarga el modelo (o, si ya existe y `force` es `false`, solo calcula su hash).
    fn download_model(
        &self,
        id: &str,
        force: bool,
    ) -> impl Future<Output = Result<DownloadReport>> + Send;
}

/// Implementación sobre el sistema de archivos local.
#[derive(Clone)]
pub struct FsModelManager {
    config: Config,
    catalog: ModelCatalog,
    client: reqwest::Client,
    progress: Option<ProgressCallback>,
}

impl fmt::Debug for FsModelManager {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("FsModelManager")
            .field("config", &self.config)
            .field("models", &self.catalog.models.len())
            .finish_non_exhaustive()
    }
}

impl FsModelManager {
    pub fn new(config: Config, catalog: ModelCatalog) -> Self {
        let client = reqwest::Client::builder()
            .user_agent(concat!("hasami/", env!("CARGO_PKG_VERSION")))
            .connect_timeout(Duration::from_secs(30))
            .read_timeout(Duration::from_secs(60))
            .build()
            .unwrap_or_default();
        Self {
            config,
            catalog,
            client,
            progress: None,
        }
    }

    /// Carga el catálogo (override de usuario o embebido) a partir de la configuración.
    pub fn from_config(config: Config) -> Result<Self> {
        let (catalog, _source) = ModelCatalog::load(&config)?;
        Ok(Self::new(config, catalog))
    }

    /// Atajo con el catálogo embebido.
    pub fn with_embedded_catalog(config: Config) -> Result<Self> {
        Ok(Self::new(config, ModelCatalog::embedded()?))
    }

    /// Registra un callback de progreso (además del log de `tracing`).
    #[must_use]
    pub fn with_progress(mut self, callback: ProgressCallback) -> Self {
        self.progress = Some(callback);
        self
    }

    pub fn config(&self) -> &Config {
        &self.config
    }

    fn notify(&self, progress: &DownloadProgress) {
        if let Some(cb) = &self.progress {
            cb(progress);
        }
    }

    async fn download_to(&self, entry: &ModelEntry, dest: &Path) -> Result<(String, u64)> {
        let mk_err = |source| HasamiError::Download {
            id: entry.id.clone(),
            source,
        };

        let mut response = self
            .client
            .get(&entry.download_url)
            .send()
            .await
            .and_then(reqwest::Response::error_for_status)
            .map_err(mk_err)?;
        let total = response.content_length().or(entry.size_bytes);

        let part = dest.with_extension("onnx.part");
        let mut file = tokio::fs::File::create(&part)
            .await
            .map_err(|e| HasamiError::io(&part, e))?;
        let mut hasher = Sha256::new();
        let mut downloaded = 0u64;
        let mut last_notified = 0u64;
        let mut last_logged_decile = 0u8;

        // Hash en streaming: no se carga el modelo completo en memoria.
        let result: Result<()> = async {
            while let Some(chunk) = response.chunk().await.map_err(mk_err)? {
                hasher.update(&chunk);
                file.write_all(&chunk)
                    .await
                    .map_err(|e| HasamiError::io(&part, e))?;
                downloaded += chunk.len() as u64;

                // Notifica como mucho cada ~256 KiB para no saturar la salida.
                if downloaded - last_notified >= 256 * 1024 {
                    last_notified = downloaded;
                    let progress = DownloadProgress {
                        id: entry.id.clone(),
                        downloaded,
                        total,
                        finished: false,
                    };
                    if let Some(pct) = progress.percent() {
                        let decile = pct / 10;
                        if decile > last_logged_decile {
                            last_logged_decile = decile;
                            tracing::info!(model = %entry.id, percent = pct, "descargando");
                        }
                    }
                    self.notify(&progress);
                }
            }
            file.flush().await.map_err(|e| HasamiError::io(&part, e))?;
            Ok(())
        }
        .await;
        drop(file);

        if let Err(e) = result {
            let _ = tokio::fs::remove_file(&part).await;
            return Err(e);
        }

        self.notify(&DownloadProgress {
            id: entry.id.clone(),
            downloaded,
            total,
            finished: true,
        });

        let actual = to_hex(&hasher.finalize());
        if entry.has_verified_sha256() {
            if actual != entry.sha256 {
                let _ = tokio::fs::remove_file(&part).await;
                return Err(HasamiError::ChecksumMismatch {
                    id: entry.id.clone(),
                    expected: entry.sha256.clone(),
                    actual,
                });
            }
            tracing::info!(model = %entry.id, sha256 = %actual, "SHA-256 verificado");
        } else {
            // Placeholder: se informa el hash para poder fijarlo en models.json.
            tracing::warn!(
                model = %entry.id,
                sha256 = %actual,
                "models.json no tiene sha256 verificado; fija este valor en `sha256`"
            );
        }

        tokio::fs::rename(&part, dest)
            .await
            .map_err(|e| HasamiError::io(dest, e))?;
        Ok((actual, downloaded))
    }
}

impl ModelManager for FsModelManager {
    fn catalog(&self) -> &ModelCatalog {
        &self.catalog
    }

    fn local_path(&self, id: &str) -> Result<PathBuf> {
        Ok(self.config.model_path(&self.catalog.get(id)?.filename))
    }

    fn status(&self, id: &str) -> Result<ModelStatus> {
        let path = self.local_path(id)?;
        match std::fs::metadata(&path) {
            Ok(meta) if meta.is_file() => Ok(ModelStatus::Installed {
                path,
                size_bytes: meta.len(),
            }),
            Ok(_) => Ok(ModelStatus::NotInstalled),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(ModelStatus::NotInstalled),
            Err(e) => Err(HasamiError::io(path, e)),
        }
    }

    async fn verify(&self, id: &str) -> Result<()> {
        let entry = self.catalog.get(id)?;
        if !entry.has_verified_sha256() {
            return Err(HasamiError::UnverifiedModel {
                id: entry.id.clone(),
                field: "sha256",
                value: entry.sha256.clone(),
            });
        }
        let path = self.local_path(id)?;
        if !path.is_file() {
            return Err(HasamiError::ModelNotInstalled(path));
        }
        let actual = sha256_file(&path).await?;
        if actual == entry.sha256 {
            Ok(())
        } else {
            Err(HasamiError::ChecksumMismatch {
                id: entry.id.clone(),
                expected: entry.sha256.clone(),
                actual,
            })
        }
    }

    async fn ensure_model(&self, id: &str) -> Result<PathBuf> {
        let path = self.local_path(id)?;
        if path.is_file() {
            tracing::debug!(model = id, path = %path.display(), "modelo ya instalado");
            return Ok(path);
        }
        Ok(self.download_model(id, false).await?.path)
    }

    async fn download_model(&self, id: &str, force: bool) -> Result<DownloadReport> {
        let entry = self.catalog.get(id)?;
        let path = self.local_path(id)?;
        let expected_sha256 = entry.has_verified_sha256().then(|| entry.sha256.clone());

        if path.is_file() && !force {
            let sha256 = sha256_file(&path).await?;
            let bytes = tokio::fs::metadata(&path)
                .await
                .map_err(|e| HasamiError::io(&path, e))?
                .len();
            return Ok(DownloadReport {
                id: entry.id.clone(),
                path,
                sha256,
                bytes,
                already_present: true,
                expected_sha256,
            });
        }

        if !entry.has_verified_url() {
            return Err(HasamiError::UnverifiedModel {
                id: entry.id.clone(),
                field: "download_url",
                value: entry.download_url.clone(),
            });
        }

        tokio::fs::create_dir_all(&self.config.models_dir)
            .await
            .map_err(|e| HasamiError::io(&self.config.models_dir, e))?;
        tracing::info!(model = %entry.id, url = %entry.download_url, "descargando modelo");
        let (sha256, bytes) = self.download_to(entry, &path).await?;
        Ok(DownloadReport {
            id: entry.id.clone(),
            path,
            sha256,
            bytes,
            already_present: false,
            expected_sha256,
        })
    }
}

/// SHA-256 (hex minúsculas) de un archivo, leído en streaming.
pub async fn sha256_file(path: &Path) -> Result<String> {
    use tokio::io::AsyncReadExt;

    let mut file = tokio::fs::File::open(path)
        .await
        .map_err(|e| HasamiError::io(path, e))?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 1 << 20];
    loop {
        let n = file
            .read(&mut buf)
            .await
            .map_err(|e| HasamiError::io(path, e))?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(to_hex(&hasher.finalize()))
}

/// SHA-256 (hex minúsculas) de un buffer en memoria.
pub fn sha256_bytes(bytes: &[u8]) -> String {
    to_hex(&Sha256::digest(bytes))
}

fn to_hex(bytes: &[u8]) -> String {
    use std::fmt::Write;
    bytes
        .iter()
        .fold(String::with_capacity(bytes.len() * 2), |mut s, b| {
            let _ = write!(s, "{b:02x}");
            s
        })
}

fn is_hex_sha256(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn embedded_models_json_parses_and_validates() {
        let catalog = ModelCatalog::embedded().expect("models.json debe ser válido");
        assert_eq!(catalog.schema_version, SUPPORTED_SCHEMA_VERSION);
        assert_eq!(catalog.models.len(), 3);

        let ben2 = catalog.get("ben2-base").unwrap();
        assert_eq!(ben2.task, ModelTask::BackgroundRemoval);
        assert_eq!(ben2.license, "MIT");
        assert!(ben2.commercial_use && ben2.default);
        assert_eq!(ben2.repo.as_deref(), Some("PramaLLC/BEN2"));
        assert!(ben2.has_verified_sha256() && ben2.is_downloadable());
        assert!(ben2.download_url.contains("huggingface.co/PramaLLC/BEN2"));

        let lite = catalog.get("birefnet-lite").unwrap();
        assert_eq!(lite.license, "MIT");
        assert!(lite.commercial_use && !lite.default);
        assert_eq!(lite.repo.as_deref(), Some("ZhengPeng7/BiRefNet"));
        assert!(lite.has_verified_sha256() && lite.is_downloadable());

        let span = catalog.get("span-4x-nomos").unwrap();
        assert_eq!(span.task, ModelTask::Upscale);
        assert_eq!(span.license, "CC-BY-4.0");
        assert!(span.commercial_use && span.default);
        assert_eq!(
            span.source.as_deref(),
            Some("OpenModelDB/4xNomosUni_span_multijpg")
        );
        assert_eq!(span.scale, Some(4));
        // Todavía sin artefacto verificado (Fase 2).
        assert!(!span.has_verified_sha256() && !span.is_downloadable());
    }

    #[test]
    fn defaults_resolve_per_task() {
        let catalog = ModelCatalog::embedded().unwrap();
        assert_eq!(
            catalog
                .default_for(ModelTask::BackgroundRemoval)
                .unwrap()
                .id,
            "ben2-base"
        );
        assert_eq!(
            catalog.default_for(ModelTask::Upscale).unwrap().id,
            "span-4x-nomos"
        );
    }

    #[test]
    fn model_specific_preprocessing() {
        let catalog = ModelCatalog::embedded().unwrap();
        let ben2 = catalog.get("ben2-base").unwrap();
        assert_eq!(ben2.preprocess_spec().std, [1.0; 3]);
        assert!(ben2.postprocess_spec().min_max_normalize);
        let lite = catalog.get("birefnet-lite").unwrap();
        assert_eq!(lite.preprocess_spec(), PreprocessSpec::default());
        assert_eq!(lite.preprocess_spec().input_size, 1024);
    }

    #[test]
    fn rejects_invalid_catalogs() {
        let base = ModelCatalog::embedded().unwrap();

        let mut c = base.clone();
        c.schema_version = 99;
        assert!(c.validate().is_err());

        let mut c = base.clone();
        c.models[1].id = c.models[0].id.clone();
        assert!(c.validate().is_err(), "ids duplicados");

        let mut c = base.clone();
        c.models[0].filename = "../evil.onnx".into();
        assert!(c.validate().is_err(), "path traversal");

        let mut c = base.clone();
        c.models[0].sha256 = "abc".into();
        assert!(c.validate().is_err(), "sha256 mal formado");

        let mut c = base.clone();
        c.models[1].default = true;
        assert!(c.validate().is_err(), "dos defaults para la misma tarea");

        let mut c = base.clone();
        c.models[0].preprocess = Some(PreprocessSpec {
            std: [0.0, 1.0, 1.0],
            ..PreprocessSpec::default()
        });
        assert!(c.validate().is_err(), "std = 0");

        let mut c = base.clone();
        c.models[0].download_url = "http://example.com/m.onnx".into();
        assert!(c.validate().is_err(), "solo https");

        assert!(ModelCatalog::from_json(r#"{"schema_version":1,"models":[],"x":1}"#).is_err());
    }

    #[test]
    fn user_override_replaces_embedded_catalog() {
        let tmp = tempfile::tempdir().unwrap();
        let config = Config::with_data_dir(tmp.path());

        let (_, source) = ModelCatalog::load(&config).unwrap();
        assert_eq!(source, CatalogSource::Embedded);

        let mut custom = ModelCatalog::embedded().unwrap();
        custom.models.truncate(1);
        std::fs::write(
            config.catalog_override_path(),
            serde_json::to_string(&custom).unwrap(),
        )
        .unwrap();
        let (catalog, source) = ModelCatalog::load(&config).unwrap();
        assert_eq!(catalog.models.len(), 1);
        assert!(matches!(source, CatalogSource::UserOverride(_)));

        // Un override inválido es un error explícito, no un fallback silencioso.
        std::fs::write(config.catalog_override_path(), "{ not json").unwrap();
        assert!(matches!(
            ModelCatalog::load(&config),
            Err(HasamiError::InvalidCatalog(_))
        ));
    }

    #[test]
    fn sha256_known_vector() {
        assert_eq!(
            sha256_bytes(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
    }

    #[test]
    fn progress_percent() {
        let p = |downloaded, total| DownloadProgress {
            id: "x".into(),
            downloaded,
            total,
            finished: false,
        };
        assert_eq!(p(50, Some(200)).percent(), Some(25));
        assert_eq!(p(500, Some(200)).percent(), Some(100));
        assert_eq!(p(5, None).percent(), None);
        assert_eq!(p(5, Some(0)).percent(), None);
    }

    #[tokio::test]
    async fn ensure_model_returns_existing_file_without_network() {
        let tmp = tempfile::tempdir().unwrap();
        let config = Config::with_data_dir(tmp.path());
        let mgr = FsModelManager::with_embedded_catalog(config.clone()).unwrap();

        assert_eq!(mgr.status("ben2-base").unwrap(), ModelStatus::NotInstalled);

        std::fs::create_dir_all(&config.models_dir).unwrap();
        let path = mgr.local_path("ben2-base").unwrap();
        std::fs::write(&path, b"fake weights").unwrap();

        // No re-hashea ni descarga aunque el contenido no coincida con el catálogo.
        assert_eq!(mgr.ensure_model("ben2-base").await.unwrap(), path);
        assert!(matches!(
            mgr.status("ben2-base").unwrap(),
            ModelStatus::Installed { size_bytes: 12, .. }
        ));
        // `verify` sí detecta la discrepancia.
        assert!(matches!(
            mgr.verify("ben2-base").await,
            Err(HasamiError::ChecksumMismatch { .. })
        ));
        // `download_model` sin force reporta el hash calculado sin tocar la red.
        let report = mgr.download_model("ben2-base", false).await.unwrap();
        assert!(report.already_present && !report.verified());
        assert_eq!(report.sha256, sha256_bytes(b"fake weights"));
    }

    #[tokio::test]
    async fn unknown_and_undownloadable_models_fail_cleanly() {
        let tmp = tempfile::tempdir().unwrap();
        let mgr = FsModelManager::with_embedded_catalog(Config::with_data_dir(tmp.path())).unwrap();
        assert!(matches!(
            mgr.ensure_model("nope").await,
            Err(HasamiError::UnknownModel(_))
        ));
        // span-4x-nomos aún tiene download_url placeholder.
        assert!(matches!(
            mgr.ensure_model("span-4x-nomos").await,
            Err(HasamiError::UnverifiedModel {
                field: "download_url",
                ..
            })
        ));
    }

    /// Servidor HTTP mínimo (una conexión por petición) que sirve `body` en `127.0.0.1`.
    async fn serve_once(body: Vec<u8>, requests: usize) -> String {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            for _ in 0..requests {
                let (mut sock, _) = listener.accept().await.unwrap();
                let mut buf = [0u8; 2048];
                let _ = sock.read(&mut buf).await;
                let head = format!(
                    "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                    body.len()
                );
                sock.write_all(head.as_bytes()).await.unwrap();
                // En trozos, para ejercitar el streaming y el progreso.
                for chunk in body.chunks(100_000) {
                    sock.write_all(chunk).await.unwrap();
                }
                let _ = sock.shutdown().await;
            }
        });
        format!("http://{addr}/model.onnx")
    }

    fn local_manager(
        tmp: &Path,
        url: String,
        sha256: &str,
    ) -> (
        FsModelManager,
        std::sync::Arc<std::sync::Mutex<Vec<DownloadProgress>>>,
    ) {
        let mut catalog = ModelCatalog::embedded().unwrap();
        // Se modifica tras validar: el gestor no exige https, solo el catálogo cargado.
        catalog.models[0].download_url = url;
        catalog.models[0].sha256 = sha256.to_owned();
        let events = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let sink = events.clone();
        let mgr = FsModelManager::new(Config::with_data_dir(tmp), catalog)
            .with_progress(Arc::new(move |p| sink.lock().unwrap().push(p.clone())));
        (mgr, events)
    }

    #[tokio::test]
    async fn downloads_streams_progress_and_verifies_sha256() {
        let body: Vec<u8> = (0..450_000u32).map(|i| (i % 251) as u8).collect();
        let url = serve_once(body.clone(), 1).await;
        let tmp = tempfile::tempdir().unwrap();
        let (mgr, events) = local_manager(tmp.path(), url, &sha256_bytes(&body));

        let path = mgr.ensure_model("ben2-base").await.unwrap();
        assert_eq!(std::fs::read(&path).unwrap(), body);
        assert!(!path.with_extension("onnx.part").exists());

        let events = events.lock().unwrap();
        assert!(events.len() >= 2, "debe haber notificaciones de progreso");
        let last = events.last().unwrap();
        assert!(last.finished && last.downloaded == body.len() as u64);
        assert_eq!(last.percent(), Some(100));
        assert!(
            events
                .windows(2)
                .all(|w| w[0].downloaded <= w[1].downloaded)
        );
    }

    #[tokio::test]
    async fn checksum_mismatch_deletes_the_download() {
        let url = serve_once(b"contenido inesperado".to_vec(), 1).await;
        let tmp = tempfile::tempdir().unwrap();
        let (mgr, _) = local_manager(tmp.path(), url, &sha256_bytes(b"otra cosa"));

        let err = mgr.ensure_model("ben2-base").await.unwrap_err();
        assert!(matches!(err, HasamiError::ChecksumMismatch { .. }), "{err}");
        let path = mgr.local_path("ben2-base").unwrap();
        assert!(!path.exists(), "el archivo corrupto se elimina");
        assert!(!path.with_extension("onnx.part").exists());
    }

    #[tokio::test]
    async fn placeholder_sha256_reports_the_computed_hash() {
        let body = b"pesos de prueba".to_vec();
        let url = serve_once(body.clone(), 1).await;
        let tmp = tempfile::tempdir().unwrap();
        let (mgr, _) = local_manager(tmp.path(), url, PLACEHOLDER_SHA256);

        let report = mgr.download_model("ben2-base", false).await.unwrap();
        assert!(!report.already_present);
        assert_eq!(report.sha256, sha256_bytes(&body));
        assert_eq!(report.expected_sha256, None);
        assert!(!report.verified());
        assert!(
            report.path.is_file(),
            "con placeholder el archivo se conserva"
        );
    }

    #[tokio::test]
    async fn http_errors_do_not_leave_partial_files() {
        // Puerto sin servidor: la conexión falla.
        let tmp = tempfile::tempdir().unwrap();
        let (mgr, _) = local_manager(
            tmp.path(),
            "http://127.0.0.1:9/m.onnx".into(),
            PLACEHOLDER_SHA256,
        );
        assert!(matches!(
            mgr.ensure_model("ben2-base").await,
            Err(HasamiError::Download { .. })
        ));
        let path = mgr.local_path("ben2-base").unwrap();
        assert!(!path.exists() && !path.with_extension("onnx.part").exists());
    }

    #[tokio::test]
    async fn verify_matches_when_hash_is_correct() {
        let tmp = tempfile::tempdir().unwrap();
        let config = Config::with_data_dir(tmp.path());
        let mut catalog = ModelCatalog::embedded().unwrap();
        catalog.models[0].sha256 = sha256_bytes(b"pesos-falsos");
        let filename = catalog.models[0].filename.clone();
        let id = catalog.models[0].id.clone();

        let mgr = FsModelManager::new(config.clone(), catalog);
        std::fs::create_dir_all(&config.models_dir).unwrap();
        std::fs::write(config.model_path(&filename), b"pesos-falsos").unwrap();
        mgr.verify(&id).await.expect("hash correcto");
        let report = mgr.download_model(&id, false).await.unwrap();
        assert!(report.verified());

        std::fs::write(config.model_path(&filename), b"corrupto").unwrap();
        assert!(matches!(
            mgr.verify(&id).await,
            Err(HasamiError::ChecksumMismatch { .. })
        ));
    }
}
