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
};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::{
    config::Config,
    download::{self, DownloadPolicy},
    error::{HasamiError, Result},
};

/// Versión del esquema de `models.json` soportada por este build.
pub const SUPPORTED_SCHEMA_VERSION: u32 = 2;

/// Valor marcador: el hash aún no se ha verificado contra el artefacto real.
pub const PLACEHOLDER_SHA256: &str = "TODO_VERIFY_SHA256";
/// Valor marcador: la URL de descarga aún no se ha verificado.
pub const PLACEHOLDER_URL: &str = "TODO_VERIFY_URL";

/// Comprueba que una URL de descarga apunta a una revisión inmutable.
///
/// En Hugging Face debe ser `/<owner>/<repo>/resolve/<revision>/<archivo>` con `<revision>` igual
/// al `revision` del catálogo y siendo un commit completo (40 hex); `main`/`master` no valen
/// porque el contenido cambiaría bajo los pies del SHA-256.
fn check_pinned_url(url: &str, revision: &str) -> std::result::Result<(), String> {
    if ["main", "master"].iter().any(|branch| {
        url.contains(&format!("/resolve/{branch}/")) || url.contains(&format!("/raw/{branch}/"))
    }) {
        return Err("apunta a una rama (`main`/`master`), usa `/resolve/<commit>/`".into());
    }
    let Some(path) = url.strip_prefix("https://huggingface.co/") else {
        return Ok(()); // Otros orígenes: solo se descartan las ramas obvias.
    };
    let segments: Vec<&str> = path.split('/').collect();
    let [_owner, _repo, "resolve", url_revision, _file, ..] = segments.as_slice() else {
        return Err(
            "en Hugging Face debe ser `/<owner>/<repo>/resolve/<revision>/<archivo>`".into(),
        );
    };
    if *url_revision != revision {
        return Err(format!(
            "la revisión de la URL (`{url_revision}`) no coincide con `revision` (`{revision}`)"
        ));
    }
    if url_revision.len() != 40 || !url_revision.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err(format!(
            "`{url_revision}` no es un commit completo de 40 caracteres hexadecimales"
        ));
    }
    Ok(())
}

/// `schema_version` declarado en un JSON, sin exigir que el resto sea válido.
fn declared_schema_version(json: &str) -> Option<u32> {
    serde_json::from_str::<serde_json::Value>(json)
        .ok()?
        .get("schema_version")?
        .as_u64()
        .and_then(|v| u32::try_from(v).ok())
}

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

/// Tipo de dato de un tensor del modelo.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Dtype {
    Fp32,
    Fp16,
}

impl Dtype {
    pub const fn as_str(self) -> &'static str {
        match self {
            Dtype::Fp32 => "fp32",
            Dtype::Fp16 => "fp16",
        }
    }
}

impl fmt::Display for Dtype {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.pad(self.as_str())
    }
}

/// Tipos de dato de entrada y salida del grafo ONNX.
///
/// Pueden diferir: el ONNX oficial de BEN2 recibe `fp32` pero devuelve `fp16`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModelDtypes {
    pub input: Dtype,
    pub output: Dtype,
}

/// Qué representa la salida del modelo.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum OutputKind {
    /// Valores sin acotar: hay que aplicar sigmoide para obtener la probabilidad.
    Logits,
    /// Ya es una probabilidad en `[0, 1]`.
    Probability,
}

/// Contrato de E/S de un modelo de segmentación, tal como lo declara el catálogo.
///
/// Es la **única** fuente de verdad del pre/postprocesado: no hay constantes en el código.
#[derive(Debug, Clone, PartialEq)]
pub struct SegmentationSpec {
    /// `[alto, ancho]` de la entrada del modelo.
    pub input_size: [u32; 2],
    /// Media por canal RGB aplicada tras escalar a `[0, 1]`.
    pub mean: [f32; 3],
    /// Desviación por canal RGB.
    pub std: [f32; 3],
    pub output: OutputKind,
    pub dtype: ModelDtypes,
    /// Reescala la máscara para que su mínimo sea 0 y su máximo 1.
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
    pub file_name: String,
    /// Commit (o etiqueta) inmutable del artefacto en su origen (p. ej. commit de Hugging Face).
    pub revision: String,
    pub download_url: String,
    pub sha256: String,
    #[serde(default)]
    pub size_bytes: Option<u64>,
    /// Factor de escala (solo `upscale`).
    #[serde(default)]
    pub scale: Option<u32>,
    /// `[alto, ancho]` de entrada (obligatorio en `background_removal`).
    #[serde(default)]
    pub input_size: Option<[u32; 2]>,
    /// Media RGB (obligatorio en `background_removal`).
    #[serde(default)]
    pub mean: Option<[f32; 3]>,
    /// Desviación RGB (obligatorio en `background_removal`).
    #[serde(default)]
    pub std: Option<[f32; 3]>,
    /// `logits` o `probability` (obligatorio en `background_removal`).
    #[serde(default)]
    pub output: Option<OutputKind>,
    /// Tipos de entrada/salida del ONNX (obligatorio en `background_removal`).
    #[serde(default)]
    pub dtype: Option<ModelDtypes>,
    /// Normalización min-max de la máscara (BEN2 la aplica en su script de referencia).
    #[serde(default)]
    pub min_max_normalize: bool,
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

    /// Contrato de E/S de un modelo `background_removal`.
    ///
    /// Falla si falta algún campo obligatorio o tiene un valor inválido.
    pub fn segmentation_spec(&self) -> Result<SegmentationSpec> {
        let bad = |msg: &str| HasamiError::InvalidCatalog(format!("`{}`: {msg}", self.id));
        let missing = |field: &str| {
            bad(&format!(
                "falta `{field}` (obligatorio en {})",
                ModelTask::BackgroundRemoval
            ))
        };

        let input_size = self.input_size.ok_or_else(|| missing("input_size"))?;
        let mean = self.mean.ok_or_else(|| missing("mean"))?;
        let std = self.std.ok_or_else(|| missing("std"))?;
        let output = self.output.ok_or_else(|| missing("output"))?;
        let dtype = self.dtype.ok_or_else(|| missing("dtype"))?;

        if input_size.iter().any(|d| !(32..=4096).contains(d)) {
            return Err(bad("`input_size` [alto, ancho] fuera de rango (32-4096)"));
        }
        if std.iter().any(|s| !s.is_finite() || *s <= 0.0) || mean.iter().any(|v| !v.is_finite()) {
            return Err(bad("`mean`/`std` inválidos (finitos y std > 0)"));
        }
        Ok(SegmentationSpec {
            input_size,
            mean,
            std,
            output,
            dtype,
            min_max_normalize: self.min_max_normalize,
        })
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
    /// Un `models.json` de usuario con un `schema_version` **anterior** (p. ej. el v1 de la
    /// Fase 1) se ignora con un aviso y se usa el embebido, porque no tiene los campos que el
    /// motor necesita ahora. Uno inválido o de una versión **posterior** es un error.
    pub fn load(config: &Config) -> Result<(Self, CatalogSource)> {
        let path = config.catalog_override_path();
        if !path.is_file() {
            return Ok((Self::embedded()?, CatalogSource::Embedded));
        }
        let json = std::fs::read_to_string(&path).map_err(|e| HasamiError::io(&path, e))?;
        if let Some(version) = declared_schema_version(&json)
            && version < SUPPORTED_SCHEMA_VERSION
        {
            tracing::warn!(
                path = %path.display(),
                found = version,
                expected = SUPPORTED_SCHEMA_VERSION,
                "models.json del usuario usa un esquema antiguo y se ignora; se usa el catálogo \
                 embebido. Actualízalo o bórralo"
            );
            return Ok((Self::embedded()?, CatalogSource::Embedded));
        }
        let catalog = Self::from_json(&json)
            .map_err(|e| HasamiError::InvalidCatalog(format!("{}: {e}", path.display())))?;
        tracing::info!(path = %path.display(), "usando models.json del usuario");
        Ok((catalog, CatalogSource::UserOverride(path)))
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

    /// Campos que aún son placeholder (`sha256`, `download_url`, `revision`), como `id.campo`.
    ///
    /// Un catálogo así no está listo para publicar una versión (ver el test de release).
    pub fn unpinned_fields(&self) -> Vec<String> {
        let mut missing = Vec::new();
        for m in &self.models {
            if !m.has_verified_sha256() {
                missing.push(format!("{}.sha256 = {}", m.id, m.sha256));
            }
            if !m.has_verified_url() {
                missing.push(format!("{}.download_url = {}", m.id, m.download_url));
            }
            if m.revision.starts_with("TODO_") {
                missing.push(format!("{}.revision = {}", m.id, m.revision));
            }
        }
        missing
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
            if m.revision.trim().is_empty() {
                return bad(format!("`{}`: falta `revision`", m.id));
            }
            if m.repo.is_none() && m.source.is_none() {
                return bad(format!("`{}`: requiere `repo` o `source`", m.id));
            }
            // Evita path traversal al construir la ruta local.
            if m.file_name.is_empty()
                || m.file_name.contains(['/', '\\'])
                || m.file_name == "."
                || m.file_name == ".."
            {
                return bad(format!(
                    "`{}`: `file_name` inválido `{}` (solo nombre de archivo)",
                    m.id, m.file_name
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
            if m.has_verified_url()
                && let Err(why) = check_pinned_url(&m.download_url, &m.revision)
            {
                return bad(format!("`{}`: `download_url` no está fijada: {why}", m.id));
            }
            if m.task == ModelTask::Upscale && m.scale.is_none_or(|s| s < 2) {
                return bad(format!(
                    "`{}`: los modelos `upscale` requieren `scale` >= 2",
                    m.id
                ));
            }
            if m.task == ModelTask::BackgroundRemoval {
                m.segmentation_spec()?;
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
    policy: DownloadPolicy,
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
        let policy = DownloadPolicy::default();
        Self {
            config,
            catalog,
            client: policy.client(),
            policy,
            progress: None,
        }
    }

    /// Cambia timeouts y política de reintentos de las descargas.
    #[must_use]
    pub fn with_policy(mut self, policy: DownloadPolicy) -> Self {
        self.client = policy.client();
        self.policy = policy;
        self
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
        let notify = |progress: &DownloadProgress| self.notify(progress);
        download::download_file(&self.client, entry, dest, &self.policy, &notify).await
    }
}

impl ModelManager for FsModelManager {
    fn catalog(&self) -> &ModelCatalog {
        &self.catalog
    }

    fn local_path(&self, id: &str) -> Result<PathBuf> {
        Ok(self.config.model_path(&self.catalog.get(id)?.file_name))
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
    use std::time::Duration;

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
    fn model_specific_io_contract() {
        let catalog = ModelCatalog::embedded().unwrap();

        let ben2 = catalog
            .get("ben2-base")
            .unwrap()
            .segmentation_spec()
            .unwrap();
        assert_eq!(ben2.input_size, [1024, 1024]);
        assert_eq!((ben2.mean, ben2.std), ([0.0; 3], [1.0; 3]));
        assert_eq!(ben2.output, OutputKind::Probability);
        assert_eq!(
            ben2.dtype,
            ModelDtypes {
                input: Dtype::Fp32,
                output: Dtype::Fp16
            }
        );
        assert!(ben2.min_max_normalize);

        let lite = catalog
            .get("birefnet-lite")
            .unwrap()
            .segmentation_spec()
            .unwrap();
        assert_eq!(lite.mean, [0.485, 0.456, 0.406]);
        assert_eq!(lite.std, [0.229, 0.224, 0.225]);
        assert_eq!(lite.output, OutputKind::Logits);
        assert_eq!(lite.dtype.input, Dtype::Fp32);
        assert!(!lite.min_max_normalize);
    }

    /// Lee el JSON crudo para comprobar el esquema tal como está escrito en `models.json`
    /// (no solo lo que serde acepta con valores por defecto).
    #[test]
    fn schema_v2_mandatory_fields_are_present_in_the_raw_json() {
        let raw: serde_json::Value = serde_json::from_str(EMBEDDED_CATALOG).unwrap();
        assert_eq!(raw["schema_version"], 2);

        for model in raw["models"].as_array().unwrap() {
            let id = model["id"].as_str().unwrap();
            for field in [
                "id",
                "task",
                "license",
                "commercial_use",
                "file_name",
                "revision",
                "download_url",
                "sha256",
            ] {
                assert!(!model[field].is_null(), "{id}: falta `{field}`");
            }
            if model["task"] != "background_removal" {
                continue;
            }
            for field in ["input_size", "mean", "std", "output", "dtype"] {
                assert!(!model[field].is_null(), "{id}: falta `{field}`");
            }
            let input_size = model["input_size"].as_array().unwrap();
            assert_eq!(input_size.len(), 2, "{id}: input_size es [alto, ancho]");
            assert!(
                input_size
                    .iter()
                    .all(|d| d.as_u64().is_some_and(|d| (32..=4096).contains(&d)))
            );
            for field in ["mean", "std"] {
                let values = model[field].as_array().unwrap();
                assert_eq!(values.len(), 3, "{id}: `{field}` necesita 3 valores (RGB)");
                assert!(values.iter().all(|v| v.is_number()));
            }
            assert!(
                model["std"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .all(|v| v.as_f64().unwrap() > 0.0),
                "{id}: std > 0"
            );
            assert!(matches!(
                model["output"].as_str(),
                Some("logits" | "probability")
            ));
            for side in ["input", "output"] {
                assert!(
                    matches!(model["dtype"][side].as_str(), Some("fp32" | "fp16")),
                    "{id}: dtype.{side}"
                );
            }
        }
    }

    #[test]
    fn background_models_require_every_io_field() {
        let base = ModelCatalog::embedded().unwrap();
        type Clear = fn(&mut ModelEntry);
        let cases: [(&str, Clear); 5] = [
            ("input_size", |m| m.input_size = None),
            ("mean", |m| m.mean = None),
            ("std", |m| m.std = None),
            ("output", |m| m.output = None),
            ("dtype", |m| m.dtype = None),
        ];
        for (field, clear) in cases {
            let mut c = base.clone();
            clear(&mut c.models[0]);
            let err = c.validate().unwrap_err().to_string();
            assert!(err.contains(field), "{field}: {err}");
        }
    }

    #[test]
    fn input_size_and_normalization_are_validated() {
        let base = ModelCatalog::embedded().unwrap();
        for size in [[0, 1024], [1024, 8], [1024, 5000]] {
            let mut c = base.clone();
            c.models[0].input_size = Some(size);
            assert!(c.validate().is_err(), "{size:?}");
        }
        let mut c = base.clone();
        c.models[0].std = Some([0.0, 1.0, 1.0]);
        assert!(c.validate().is_err(), "std = 0");
        let mut c = base.clone();
        c.models[0].mean = Some([f32::NAN, 0.0, 0.0]);
        assert!(c.validate().is_err(), "mean NaN");
        // Rectangular es válido.
        let mut c = base;
        c.models[0].input_size = Some([512, 768]);
        c.validate().unwrap();
    }

    #[test]
    fn unknown_dtype_or_output_values_are_rejected_at_parse_time() {
        let json = EMBEDDED_CATALOG.replace("\"probability\"", "\"softmax\"");
        assert!(ModelCatalog::from_json(&json).is_err());
        let json = EMBEDDED_CATALOG.replacen("\"fp16\"", "\"bf16\"", 1);
        assert!(ModelCatalog::from_json(&json).is_err());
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
        c.models[0].file_name = "../evil.onnx".into();
        assert!(c.validate().is_err(), "path traversal");

        let mut c = base.clone();
        c.models[0].sha256 = "abc".into();
        assert!(c.validate().is_err(), "sha256 mal formado");

        let mut c = base.clone();
        c.models[1].default = true;
        assert!(c.validate().is_err(), "dos defaults para la misma tarea");

        let mut c = base.clone();
        c.models[0].revision = " ".into();
        assert!(c.validate().is_err(), "revision vacía");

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
    fn huggingface_urls_must_be_pinned_to_the_declared_commit() {
        const COMMIT: &str = "e48a20765fb421d19dcdb0bf3cc61e802ca5ec8f";
        let hf = |rev: &str| {
            format!("https://huggingface.co/PramaLLC/BEN2/resolve/{rev}/BEN2_Base.onnx")
        };

        assert!(check_pinned_url(&hf(COMMIT), COMMIT).is_ok());
        // Ramas: nunca.
        for branch in ["main", "master"] {
            assert!(check_pinned_url(&hf(branch), branch).is_err(), "{branch}");
        }
        // La URL y `revision` deben coincidir.
        assert!(check_pinned_url(&hf(COMMIT), "otro").is_err());
        // Un commit abreviado o una etiqueta no son suficientes.
        assert!(check_pinned_url(&hf("e48a207"), "e48a207").is_err());
        assert!(check_pinned_url(&hf("v1.0"), "v1.0").is_err());
        // Forma inesperada.
        assert!(check_pinned_url("https://huggingface.co/PramaLLC/BEN2", COMMIT).is_err());
        assert!(check_pinned_url("https://huggingface.co/a/b/blob/x/f.onnx", COMMIT).is_err());
        // Otros orígenes: solo se rechazan las ramas obvias.
        assert!(check_pinned_url("https://example.com/m.onnx", "r1").is_ok());
        assert!(check_pinned_url("https://example.com/resolve/main/m.onnx", "r1").is_err());
    }

    #[test]
    fn catalog_rejects_unpinned_huggingface_urls() {
        let base = ModelCatalog::embedded().unwrap();
        let mut c = base.clone();
        c.models[0].download_url =
            "https://huggingface.co/PramaLLC/BEN2/resolve/main/BEN2_Base.onnx".into();
        assert!(c.validate().is_err(), "/main/");

        let mut c = base;
        c.models[0].revision = "0000000000000000000000000000000000000000".into();
        assert!(c.validate().is_err(), "revision distinta de la URL");
    }

    #[test]
    fn every_embedded_huggingface_url_is_pinned() {
        for m in &ModelCatalog::embedded().unwrap().models {
            if m.download_url.contains("huggingface.co") {
                assert!(
                    m.download_url
                        .contains(&format!("/resolve/{}/", m.revision)),
                    "{}: URL sin revisión fijada",
                    m.id
                );
                assert!(!m.download_url.contains("/main/"), "{}", m.id);
            }
        }
    }

    #[test]
    fn unpinned_fields_lists_placeholders() {
        let mut c = ModelCatalog::embedded().unwrap();
        c.models.retain(|m| m.id != "span-4x-nomos");
        assert!(c.unpinned_fields().is_empty(), "{:?}", c.unpinned_fields());

        c.models[0].sha256 = PLACEHOLDER_SHA256.into();
        c.models[1].download_url = PLACEHOLDER_URL.into();
        c.models[1].revision = "TODO_VERIFY_REVISION".into();
        let missing = c.unpinned_fields();
        assert_eq!(missing.len(), 3, "{missing:?}");
        assert!(missing[0].starts_with("ben2-base.sha256"));
    }

    /// `true` si el workflow corre sobre una etiqueta de versión (`refs/tags/*`).
    fn is_release_ref(github_ref: Option<&str>) -> bool {
        github_ref.is_some_and(|r| r.starts_with("refs/tags/"))
    }

    #[test]
    fn release_ref_detection() {
        assert!(is_release_ref(Some("refs/tags/v0.2.0")));
        assert!(!is_release_ref(Some("refs/heads/main")));
        assert!(!is_release_ref(Some("refs/pull/3/merge")));
        assert!(!is_release_ref(None));
    }

    /// Bloquea publicar una versión con modelos sin fijar (`TODO_VERIFY_*`).
    ///
    /// Solo actúa cuando el workflow corre sobre una etiqueta (`GITHUB_REF=refs/tags/...`);
    /// en ramas y PRs los placeholders están permitidos.
    #[test]
    fn release_tags_require_a_fully_pinned_catalog() {
        let github_ref = std::env::var("GITHUB_REF").ok();
        if !is_release_ref(github_ref.as_deref()) {
            return;
        }
        let missing = ModelCatalog::embedded().unwrap().unpinned_fields();
        assert!(
            missing.is_empty(),
            "no se puede publicar {}: models.json aún tiene placeholders: {missing:#?}",
            github_ref.unwrap_or_default()
        );
    }

    #[test]
    fn outdated_user_catalog_is_ignored_in_favor_of_the_embedded_one() {
        let tmp = tempfile::tempdir().unwrap();
        let config = Config::with_data_dir(tmp.path());
        // Catálogo v1 de la Fase 1 (campos `filename`, `preprocess`...).
        std::fs::write(
            config.catalog_override_path(),
            r#"{"schema_version":1,"models":[{"id":"viejo","filename":"x.onnx"}]}"#,
        )
        .unwrap();
        let (catalog, source) = ModelCatalog::load(&config).unwrap();
        assert_eq!(source, CatalogSource::Embedded);
        assert!(catalog.get("ben2-base").is_ok());
        assert!(catalog.get("viejo").is_err());
        // Como catálogo directo, un v1 no se acepta.
        assert!(ModelCatalog::from_json(r#"{"schema_version":1,"models":[]}"#).is_err());

        // Uno de una versión posterior no se ignora: es un error explícito.
        std::fs::write(
            config.catalog_override_path(),
            r#"{"schema_version":99,"models":[]}"#,
        )
        .unwrap();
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
        assert!(!download::part_path(&path).exists());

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
        assert!(!download::part_path(&path).exists());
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
        let mgr = mgr.with_policy(DownloadPolicy {
            base_delay: Duration::from_millis(1),
            ..DownloadPolicy::default()
        });
        assert!(matches!(
            mgr.ensure_model("ben2-base").await,
            Err(HasamiError::Download { .. })
        ));
        let path = mgr.local_path("ben2-base").unwrap();
        assert!(!path.exists() && !download::part_path(&path).exists());
    }

    #[tokio::test]
    async fn verify_matches_when_hash_is_correct() {
        let tmp = tempfile::tempdir().unwrap();
        let config = Config::with_data_dir(tmp.path());
        let mut catalog = ModelCatalog::embedded().unwrap();
        catalog.models[0].sha256 = sha256_bytes(b"pesos-falsos");
        let filename = catalog.models[0].file_name.clone();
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
