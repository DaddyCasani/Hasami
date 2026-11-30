//! Catálogo de modelos (`models.json`) y gestor de descargas con verificación SHA-256.
//!
//! Principio de licencias: el repositorio solo contiene **código MIT**. Los pesos de los
//! modelos jamás se versionan; se descargan bajo demanda a la caché del usuario y se
//! verifican contra el `sha256` declarado en `models.json`.

use std::{
    collections::HashSet,
    fmt,
    future::Future,
    path::{Path, PathBuf},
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
        f.write_str(self.as_str())
    }
}

/// Entrada del catálogo.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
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

    /// `true` si se puede descargar de forma segura (hash y URL reales).
    pub fn is_downloadable(&self) -> bool {
        self.has_verified_sha256() && self.has_verified_url()
    }
}

/// Catálogo completo (`schema_version` + `models[]`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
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

    /// Parsea y valida un catálogo desde JSON.
    pub fn from_json(json: &str) -> Result<Self> {
        let catalog: Self = serde_json::from_str(json)?;
        catalog.validate()?;
        Ok(catalog)
    }

    /// Carga y valida un catálogo desde un archivo (override del catálogo embebido).
    pub fn from_file(path: &Path) -> Result<Self> {
        let json = std::fs::read_to_string(path).map_err(|e| HasamiError::io(path, e))?;
        Self::from_json(&json)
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

/// Contrato del gestor de modelos (descarga bajo demanda + verificación).
pub trait ModelManager: Send + Sync {
    fn catalog(&self) -> &ModelCatalog;

    /// Ruta local esperada del modelo (exista o no).
    fn local_path(&self, id: &str) -> Result<PathBuf>;

    /// Estado en disco, sin tocar la red.
    fn status(&self, id: &str) -> Result<ModelStatus>;

    /// Re-calcula el SHA-256 del archivo instalado y lo compara con el catálogo.
    fn verify(&self, id: &str) -> impl Future<Output = Result<()>> + Send;

    /// Garantiza que el modelo está instalado y verificado; lo descarga si hace falta.
    fn ensure(&self, id: &str) -> impl Future<Output = Result<PathBuf>> + Send;
}

/// Implementación sobre el sistema de archivos local.
#[derive(Debug, Clone)]
pub struct FsModelManager {
    config: Config,
    catalog: ModelCatalog,
    client: reqwest::Client,
}

impl FsModelManager {
    pub fn new(config: Config, catalog: ModelCatalog) -> Self {
        let client = reqwest::Client::builder()
            .user_agent(concat!("hasami/", env!("CARGO_PKG_VERSION")))
            .build()
            .unwrap_or_default();
        Self {
            config,
            catalog,
            client,
        }
    }

    /// Atajo con el catálogo embebido.
    pub fn with_embedded_catalog(config: Config) -> Result<Self> {
        Ok(Self::new(config, ModelCatalog::embedded()?))
    }

    pub fn config(&self) -> &Config {
        &self.config
    }

    async fn download(&self, entry: &ModelEntry, dest: &Path) -> Result<()> {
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

        let part = dest.with_extension("onnx.part");
        let mut file = tokio::fs::File::create(&part)
            .await
            .map_err(|e| HasamiError::io(&part, e))?;
        let mut hasher = Sha256::new();

        // Hash en streaming: no se carga el modelo completo en memoria.
        let result: Result<()> = async {
            while let Some(chunk) = response.chunk().await.map_err(mk_err)? {
                hasher.update(&chunk);
                file.write_all(&chunk)
                    .await
                    .map_err(|e| HasamiError::io(&part, e))?;
            }
            file.flush().await.map_err(|e| HasamiError::io(&part, e))?;
            Ok(())
        }
        .await;

        if let Err(e) = result {
            drop(file);
            let _ = tokio::fs::remove_file(&part).await;
            return Err(e);
        }
        drop(file);

        let actual = to_hex(&hasher.finalize());
        if actual != entry.sha256 {
            let _ = tokio::fs::remove_file(&part).await;
            return Err(HasamiError::ChecksumMismatch {
                id: entry.id.clone(),
                expected: entry.sha256.clone(),
                actual,
            });
        }

        tokio::fs::rename(&part, dest)
            .await
            .map_err(|e| HasamiError::io(dest, e))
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
        ensure_verified_hash(entry)?;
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

    async fn ensure(&self, id: &str) -> Result<PathBuf> {
        let entry = self.catalog.get(id)?;
        ensure_verified_hash(entry)?;
        let path = self.local_path(id)?;

        if path.is_file() && self.verify(id).await.is_ok() {
            return Ok(path);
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
        self.download(entry, &path).await?;
        Ok(path)
    }
}

fn ensure_verified_hash(entry: &ModelEntry) -> Result<()> {
    if entry.has_verified_sha256() {
        Ok(())
    } else {
        Err(HasamiError::UnverifiedModel {
            id: entry.id.clone(),
            field: "sha256",
            value: entry.sha256.clone(),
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

        let lite = catalog.get("birefnet-lite").unwrap();
        assert_eq!(lite.license, "MIT");
        assert!(lite.commercial_use && !lite.default);
        assert_eq!(lite.repo.as_deref(), Some("ZhengPeng7/BiRefNet"));

        let span = catalog.get("span-4x-nomos").unwrap();
        assert_eq!(span.task, ModelTask::Upscale);
        assert_eq!(span.license, "CC-BY-4.0");
        assert!(span.commercial_use && span.default);
        assert_eq!(
            span.source.as_deref(),
            Some("OpenModelDB/4xNomosUni_span_multijpg")
        );
        assert_eq!(span.scale, Some(4));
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
    fn placeholders_are_flagged_as_unverified() {
        let catalog = ModelCatalog::embedded().unwrap();
        assert!(catalog.models.iter().all(|m| !m.is_downloadable()));
        assert!(
            catalog
                .models
                .iter()
                .all(|m| m.sha256 == PLACEHOLDER_SHA256)
        );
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

        assert!(ModelCatalog::from_json(r#"{"schema_version":1,"models":[],"x":1}"#).is_err());
    }

    #[test]
    fn sha256_known_vector() {
        assert_eq!(
            sha256_bytes(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
    }

    #[tokio::test]
    async fn manager_refuses_unverified_models_without_network() {
        let tmp = tempfile::tempdir().unwrap();
        let mgr = FsModelManager::with_embedded_catalog(Config::with_data_dir(tmp.path())).unwrap();

        assert_eq!(mgr.status("ben2-base").unwrap(), ModelStatus::NotInstalled);
        assert!(matches!(
            mgr.ensure("ben2-base").await,
            Err(HasamiError::UnverifiedModel {
                field: "sha256",
                ..
            })
        ));
        assert!(matches!(
            mgr.ensure("nope").await,
            Err(HasamiError::UnknownModel(_))
        ));
    }

    #[tokio::test]
    async fn verify_detects_checksum_mismatch_and_match() {
        let tmp = tempfile::tempdir().unwrap();
        let config = Config::with_data_dir(tmp.path());
        let mut catalog = ModelCatalog::embedded().unwrap();
        let entry = &mut catalog.models[0];
        entry.sha256 = sha256_bytes(b"pesos-falsos");
        let filename = entry.filename.clone();
        let id = entry.id.clone();

        let mgr = FsModelManager::new(config.clone(), catalog);
        std::fs::create_dir_all(&config.models_dir).unwrap();
        std::fs::write(config.model_path(&filename), b"pesos-falsos").unwrap();
        mgr.verify(&id).await.expect("hash correcto");
        assert!(matches!(
            mgr.status(&id).unwrap(),
            ModelStatus::Installed { size_bytes: 12, .. }
        ));

        std::fs::write(config.model_path(&filename), b"corrupto").unwrap();
        assert!(matches!(
            mgr.verify(&id).await,
            Err(HasamiError::ChecksumMismatch { .. })
        ));
    }
}
