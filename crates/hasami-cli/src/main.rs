//! Binario `hasami`: CLI sobre `hasami-core` y `hasami-mcp`.

use std::{
    io::{IsTerminal, Write},
    path::{Path, PathBuf},
    sync::Arc,
    time::{Duration, Instant},
};

use anyhow::{Context, Result, bail};
use clap::{Args, Parser, Subcommand, ValueEnum};
use hasami_core::{
    Backend, Config, Device, FsModelManager, ModelEntry, ModelManager, ModelTask,
    doctor::{self, BackendTiming},
    download,
    models::{DownloadProgress, ModelStatus},
    pipeline::{
        cut::{Background, CutOptions, CutSession},
        export::{ExportFormat, ExportOptions, export_image_unique, resolve_output_path},
        upscale::{OnnxUpscaler, UpscaleOptions, Upscaler},
        vectorize::{VectorizeOptions, VectorizePreset, Vectorizer, VtracerVectorizer},
    },
};

/// Sufijo de los archivos generados por `hasami cut`.
const CUT_SUFFIX: &str = "_cut";
/// Extensiones de entrada aceptadas al procesar una carpeta.
const INPUT_EXTENSIONS: &[&str] = &["jpg", "jpeg", "png", "webp"];

#[derive(Debug, Parser)]
#[command(
    name = "hasami",
    version,
    about = "Hasami (鋏): toolkit local-first para assets gráficos (recorte de fondo, upscaling, SVG, export)",
    long_about = None,
    propagate_version = true
)]
struct Cli {
    /// Dispositivo de cómputo. `auto` usa WebGPU (Vulkan/D3D12/Metal) y cae a CPU en silencio;
    /// `gpu` exige WebGPU y falla si no está disponible; `cpu` fuerza CPU.
    #[arg(long, global = true, value_enum, env = "HASAMI_DEVICE", default_value_t = DeviceArg::Auto)]
    device: DeviceArg,

    /// Aumenta la verbosidad de los logs (-v info de Hasami, -vv debug + ONNX Runtime, -vvv trace). Los logs van a stderr.
    #[arg(short, long, global = true, action = clap::ArgAction::Count)]
    verbose: u8,

    #[command(subcommand)]
    command: Command,
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum DeviceArg {
    Auto,
    Gpu,
    Cpu,
}

impl From<DeviceArg> for Device {
    fn from(value: DeviceArg) -> Self {
        match value {
            DeviceArg::Auto => Device::Auto,
            DeviceArg::Gpu => Device::Gpu,
            DeviceArg::Cpu => Device::Cpu,
        }
    }
}

#[derive(Debug, Subcommand)]
enum Command {
    /// Quita el fondo de una imagen (o de todas las de una carpeta) con IA local.
    Cut(CutArgs),
    /// Escala una imagen (Fase 2; aún no implementado).
    Upscale(UpscaleArgs),
    /// Vectoriza una imagen a SVG (Fase 3; aún no implementado).
    Vectorize(VectorizeArgs),
    /// Gestiona el catálogo y la caché de modelos.
    #[command(subcommand)]
    Models(ModelsCommand),
    /// Diagnostica el runtime: ONNX Runtime, registro de WebGPU y tiempos reales GPU vs CPU.
    Doctor(DoctorArgs),
    /// Arranca el servidor MCP por stdio.
    Mcp,
}

#[derive(Debug, Args)]
struct DoctorArgs {
    /// Modelo con el que medir (debe estar descargado). Por defecto, el de `background_removal`.
    #[arg(short, long)]
    model: Option<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
enum FormatArg {
    Png,
    Webp,
}

impl From<FormatArg> for ExportFormat {
    fn from(value: FormatArg) -> Self {
        match value {
            FormatArg::Png => ExportFormat::Png,
            FormatArg::Webp => ExportFormat::Webp,
        }
    }
}

#[derive(Debug, Args)]
struct CutArgs {
    /// Imagen de entrada, o carpeta (procesa todos los jpg/jpeg/png/webp que contenga).
    input: PathBuf,

    /// Archivo de salida (solo con una imagen de entrada; para carpetas usa --out-dir).
    /// Por defecto `<nombre>_cut.<ext>` junto al original. Nunca sobrescribe nada: si el
    /// archivo existe se usa `_1`, `_2`...
    #[arg(short, long = "out", conflicts_with = "out_dir")]
    out: Option<PathBuf>,

    /// Carpeta de salida (se crea si no existe). Sirve para una imagen o para una carpeta de
    /// entrada. Nunca sobrescribe nada: si un archivo existe se usa `_1`, `_2`...
    #[arg(long)]
    out_dir: Option<PathBuf>,

    /// Formato de salida. Por defecto se deduce de la extensión de `--out`, o `png`.
    #[arg(short, long, value_enum)]
    format: Option<FormatArg>,

    /// Calidad 1-100 (solo WebP; 100 = sin pérdida).
    #[arg(short, long, default_value_t = 90, value_parser = clap::value_parser!(u8).range(1..=100))]
    quality: u8,

    /// Recorta el lienzo al sujeto (bounding box de los píxeles no transparentes).
    #[arg(long)]
    trim: bool,

    /// Margen en píxeles alrededor del sujeto (requiere --trim).
    #[arg(long, default_value_t = 0, requires = "trim")]
    padding: u32,

    /// `transparent` (por defecto) o un color hex sobre el que componer, p. ej. `#ffffff`.
    #[arg(long, default_value = "transparent", value_parser = parse_background)]
    bg: Background,

    /// Id del modelo (ver `hasami models list`). Por defecto el modelo por defecto de la tarea.
    #[arg(short, long)]
    model: Option<String>,
}

fn parse_background(s: &str) -> Result<Background, String> {
    s.parse::<Background>().map_err(|e| e.to_string())
}

#[derive(Debug, Args)]
struct UpscaleArgs {
    /// Imagen de entrada.
    input: PathBuf,
    /// Archivo de salida.
    #[arg(short, long)]
    output: Option<PathBuf>,
    /// Id del modelo (ver `hasami models list`).
    #[arg(short, long)]
    model: Option<String>,
    /// Factor de escala (2-8).
    #[arg(short, long, default_value_t = 4)]
    scale: u32,
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum PresetArg {
    Logo,
    Flat,
    PixelArt,
}

impl From<PresetArg> for VectorizePreset {
    fn from(value: PresetArg) -> Self {
        match value {
            PresetArg::Logo => Self::Logo,
            PresetArg::Flat => Self::Flat,
            PresetArg::PixelArt => Self::PixelArt,
        }
    }
}

#[derive(Debug, Args)]
struct VectorizeArgs {
    /// Imagen de entrada.
    input: PathBuf,
    /// Archivo SVG de salida.
    #[arg(short, long)]
    output: Option<PathBuf>,
    /// Preset de trazado.
    #[arg(short, long, value_enum, default_value_t = PresetArg::Logo)]
    preset: PresetArg,
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum TaskArg {
    BackgroundRemoval,
    Upscale,
}

impl From<TaskArg> for ModelTask {
    fn from(value: TaskArg) -> Self {
        match value {
            TaskArg::BackgroundRemoval => ModelTask::BackgroundRemoval,
            TaskArg::Upscale => ModelTask::Upscale,
        }
    }
}

#[derive(Debug, Subcommand)]
enum ModelsCommand {
    /// Lista los modelos del catálogo y si están descargados.
    List {
        /// Filtra por tarea.
        #[arg(long, value_enum)]
        task: Option<TaskArg>,
    },
    /// Descarga un modelo (verifica SHA-256 y lo muestra).
    #[command(alias = "pull")]
    Download {
        id: String,
        /// Vuelve a descargar aunque ya exista.
        #[arg(long)]
        force: bool,
    },
    /// Imprime la ruta local de un modelo.
    Path { id: String },
    /// Re-verifica el SHA-256 de un modelo instalado.
    Verify { id: String },
}

fn init_tracing(verbose: u8) {
    use tracing_subscriber::EnvFilter;
    // ONNX Runtime/WebGPU es muy verboso a nivel info: solo se activa desde -vv.
    let default = match verbose {
        0 => "warn,ort=error",
        1 => "warn,hasami=info,hasami_core=info,hasami_mcp=info",
        2 => "info,hasami=debug,hasami_core=debug,hasami_mcp=debug",
        _ => "trace",
    };
    let filter = EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new(default));
    // stdout está reservado (salida de comandos y protocolo MCP): logs siempre a stderr.
    tracing_subscriber::fmt()
        .with_env_filter(filter)
        .with_writer(std::io::stderr)
        .init();
}

#[tokio::main]
async fn main() -> Result<()> {
    let cli = Cli::parse();
    init_tracing(cli.verbose);

    let device = Device::from(cli.device);
    let config = Config::discover()?.with_device(device);

    match cli.command {
        Command::Cut(args) => cmd_cut(config, args).await,
        Command::Upscale(args) => cmd_upscale(args),
        Command::Vectorize(args) => cmd_vectorize(args),
        Command::Models(cmd) => cmd_models(config, cmd).await,
        Command::Doctor(args) => cmd_doctor(config, args),
        Command::Mcp => hasami_mcp::serve_stdio(config).await,
    }
}

// ---------------------------------------------------------------------------------------
// cut
// ---------------------------------------------------------------------------------------

/// Una imagen a procesar y su destino ya resuelto.
#[derive(Debug, PartialEq, Eq)]
struct Job {
    input: PathBuf,
    output: PathBuf,
}

fn is_supported_input(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| INPUT_EXTENSIONS.contains(&e.to_ascii_lowercase().as_str()))
}

/// Imágenes encontradas y cuántas se descartaron por ser resultados previos.
#[derive(Debug, PartialEq, Eq)]
struct Inputs {
    files: Vec<PathBuf>,
    /// Archivos `*_cut.*` ignorados (resultados de ejecuciones anteriores).
    skipped_results: usize,
}

/// `true` si `path` está dentro de `dir` (o es `dir`), resolviendo enlaces y `..`.
fn is_inside(path: &Path, dir: &Path) -> bool {
    match (path.canonicalize(), dir.canonicalize()) {
        (Ok(path), Ok(dir)) => path.starts_with(dir),
        _ => false,
    }
}

/// Archivo único, o imágenes de una carpeta (sin recursión, ordenadas).
///
/// En modo carpeta se ignoran los `*_cut.*` (para no reprocesar resultados anteriores) y todo lo
/// que esté dentro de `exclude_dir` (la carpeta de salida, si es distinta de la de entrada).
fn collect_inputs(input: &Path, exclude_dir: Option<&Path>) -> Result<Inputs> {
    if input.is_file() {
        return Ok(Inputs {
            files: vec![input.to_path_buf()],
            skipped_results: 0,
        });
    }
    if !input.is_dir() {
        bail!("`{}` no existe", input.display());
    }
    let exclude = exclude_dir.filter(|d| !same_dir(d, input));

    let mut skipped_results = 0;
    let mut files: Vec<PathBuf> = std::fs::read_dir(input)
        .with_context(|| format!("no se pudo leer la carpeta `{}`", input.display()))?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.is_file() && is_supported_input(p))
        .filter(|p| !exclude.is_some_and(|dir| is_inside(p, dir)))
        .filter(|p| {
            let is_result = p
                .file_stem()
                .is_some_and(|s| s.to_string_lossy().ends_with(CUT_SUFFIX));
            skipped_results += usize::from(is_result);
            !is_result
        })
        .collect();
    files.sort();
    if files.is_empty() {
        bail!(
            "no hay imágenes jpg/jpeg/png/webp nuevas en `{}` (los `*{CUT_SUFFIX}.*` se ignoran)",
            input.display()
        );
    }
    Ok(Inputs {
        files,
        skipped_results,
    })
}

fn same_dir(a: &Path, b: &Path) -> bool {
    matches!((a.canonicalize(), b.canonicalize()), (Ok(a), Ok(b)) if a == b)
}

/// Formato de salida: `--format`, o la extensión de `--out` (si es un archivo), o PNG.
fn determine_format(
    explicit: Option<FormatArg>,
    out: Option<&Path>,
    batch: bool,
) -> Result<ExportFormat> {
    let from_out = match out {
        Some(path) if !batch && !path.is_dir() => {
            let ends_with_sep = path
                .as_os_str()
                .to_string_lossy()
                .ends_with(std::path::is_separator);
            match path.extension().and_then(|e| e.to_str()) {
                Some(ext) if !ends_with_sep => Some(
                    ExportFormat::from_extension(ext)
                        .filter(|f| matches!(f, ExportFormat::Png | ExportFormat::Webp))
                        .with_context(|| {
                            format!("extensión `.{ext}` no soportada en --out (usa .png o .webp)")
                        })?,
                ),
                _ => None,
            }
        }
        _ => None,
    };
    match (explicit.map(ExportFormat::from), from_out) {
        (Some(a), Some(b)) if a != b => bail!(
            "--format {} contradice la extensión de --out (.{})",
            a.extension(),
            b.extension()
        ),
        (Some(f), _) | (None, Some(f)) => Ok(f),
        (None, None) => Ok(ExportFormat::Png),
    }
}

/// Plan de trabajo: qué imágenes procesar y cuántos resultados previos se ignoraron.
#[derive(Debug, PartialEq, Eq)]
struct Plan {
    jobs: Vec<Job>,
    skipped_results: usize,
}

/// Resuelve (y valida) todas las rutas de salida antes de cargar el modelo.
///
/// Los destinos son los *deseados*: al escribir, [`export_image_unique`] añade `_1`, `_2`... si
/// ya existen, de modo que nada se sobrescribe.
fn plan_jobs(args: &CutArgs, format: ExportFormat) -> Result<Plan> {
    let batch = args.input.is_dir();

    if batch && args.out.is_some() {
        bail!("con una carpeta de entrada usa --out-dir (--out es para un único archivo)");
    }
    if let Some(out) = &args.out {
        let ends_with_sep = out
            .as_os_str()
            .to_string_lossy()
            .ends_with(std::path::is_separator);
        if out.is_dir() || ends_with_sep {
            bail!(
                "--out debe ser un archivo (`{}` es una carpeta); para una carpeta usa --out-dir",
                out.display()
            );
        }
    }
    if let Some(dir) = &args.out_dir {
        if dir.is_file() {
            bail!(
                "--out-dir `{}` es un archivo, no una carpeta",
                dir.display()
            );
        }
        std::fs::create_dir_all(dir)
            .with_context(|| format!("no se pudo crear `{}`", dir.display()))?;
    }

    let inputs = collect_inputs(&args.input, args.out_dir.as_deref())?;
    let target = args.out_dir.as_deref().or(args.out.as_deref());
    let jobs = inputs
        .files
        .into_iter()
        .map(|input| {
            let output = resolve_output_path(&input, target, CUT_SUFFIX, format)?;
            Ok(Job { input, output })
        })
        .collect::<Result<Vec<_>>>()?;
    Ok(Plan {
        jobs,
        skipped_results: inputs.skipped_results,
    })
}

/// Resultado de procesar una lista de trabajos.
#[derive(Debug, Default)]
struct BatchSummary {
    total: usize,
    succeeded: usize,
    /// Entrada y mensaje de cada fallo.
    failures: Vec<(PathBuf, String)>,
}

/// Ejecuta `process` sobre cada trabajo mostrando el progreso `n/total`.
///
/// Un fallo no detiene el lote: se anota y se continúa. `announce` imprime (en `err`) qué
/// imagen se empieza, útil porque cada una puede tardar varios segundos.
fn run_batch(
    jobs: &[Job],
    announce: bool,
    out: &mut impl Write,
    err: &mut impl Write,
    mut process: impl FnMut(&Job) -> Result<hasami_core::pipeline::export::ExportReport>,
) -> BatchSummary {
    let total = jobs.len();
    let mut summary = BatchSummary {
        total,
        ..BatchSummary::default()
    };
    for (i, job) in jobs.iter().enumerate() {
        let n = i + 1;
        if announce {
            let _ = writeln!(err, "[{n}/{total}] procesando {}", job.input.display());
        }
        let started = Instant::now();
        match process(job) {
            Ok(report) => {
                summary.succeeded += 1;
                let _ = writeln!(
                    out,
                    "[{n}/{total}] {} -> {} ({:.1} KiB, {:.2}s)",
                    job.input.display(),
                    report.path.display(),
                    report.bytes as f64 / 1024.0,
                    started.elapsed().as_secs_f64()
                );
            }
            Err(e) => {
                // Con una sola imagen el error se muestra una vez, al terminar.
                if total > 1 {
                    let _ = writeln!(err, "[{n}/{total}] {}: error: {e:#}", job.input.display());
                }
                summary.failures.push((job.input.clone(), format!("{e:#}")));
            }
        }
    }
    summary
}

impl BatchSummary {
    /// Escribe el resumen de errores y devuelve `Err` si algo falló (código de salida != 0).
    fn finish(&self, err: &mut impl Write) -> Result<()> {
        if self.failures.is_empty() {
            return Ok(());
        }
        if self.total == 1 {
            // Con una sola imagen el error ya se mostró: se propaga tal cual.
            bail!("{}", self.failures[0].1);
        }
        let _ = writeln!(
            err,
            "\nResumen: {} de {} imágenes procesadas, {} con error:",
            self.succeeded,
            self.total,
            self.failures.len()
        );
        for (input, message) in &self.failures {
            let _ = writeln!(err, "  - {}: {message}", input.display());
        }
        bail!(
            "{} de {} imágenes fallaron",
            self.failures.len(),
            self.total
        );
    }
}

fn mib(bytes: u64) -> f64 {
    bytes as f64 / (1024.0 * 1024.0)
}

/// Callback de progreso: barra en una línea si stderr es un terminal; silencioso si no.
fn download_progress() -> hasami_core::models::ProgressCallback {
    let interactive = std::io::stderr().is_terminal();
    Arc::new(move |p: &DownloadProgress| {
        if !interactive {
            return;
        }
        let mut err = std::io::stderr().lock();
        match (p.percent(), p.total) {
            (Some(pct), Some(total)) => {
                let _ = write!(
                    err,
                    "\r  {}: {pct:>3}%  ({:.1}/{:.1} MiB)",
                    p.id,
                    mib(p.downloaded),
                    mib(total)
                );
            }
            _ => {
                let _ = write!(err, "\r  {}: {:.1} MiB", p.id, mib(p.downloaded));
            }
        }
        if p.finished {
            let _ = writeln!(err);
        }
        let _ = err.flush();
    })
}

fn select_background_model<'a>(
    manager: &'a FsModelManager,
    requested: Option<&str>,
) -> Result<&'a ModelEntry> {
    let entry = match requested {
        Some(id) => manager.catalog().get(id)?,
        None => manager
            .catalog()
            .default_for(ModelTask::BackgroundRemoval)?,
    };
    if entry.task != ModelTask::BackgroundRemoval {
        bail!(
            "el modelo `{}` es de tarea `{}`, no de `background_removal`",
            entry.id,
            entry.task
        );
    }
    Ok(entry)
}

async fn cmd_cut(config: Config, args: CutArgs) -> Result<()> {
    let device = config.device;
    let manager = FsModelManager::from_config(config)?.with_progress(download_progress());
    let entry = select_background_model(&manager, args.model.as_deref())?.clone();

    let batch = args.input.is_dir();
    let format = determine_format(args.format, args.out.as_deref(), batch)?;
    let Plan {
        jobs,
        skipped_results,
    } = plan_jobs(&args, format)?;
    if skipped_results > 0 {
        eprintln!(
            "Se ignoran {skipped_results} archivos `*{CUT_SUFFIX}.*` (resultados anteriores)."
        );
    }

    if matches!(manager.status(&entry.id)?, ModelStatus::NotInstalled) {
        let size = entry
            .size_bytes
            .map(|b| format!(" ({:.0} MiB)", mib(b)))
            .unwrap_or_default();
        eprintln!(
            "Descargando el modelo `{}`{size} a {}",
            entry.id,
            manager.config().models_dir.display()
        );
    }
    let model_path = manager.ensure_model(&entry.id).await?;

    let spec = entry.segmentation_spec()?;
    let mut session = CutSession::open(&model_path, device, &spec)?;
    let backend = session.backend();
    eprintln!(
        "Modelo: {} | proveedor de ejecución: {backend} (--device {device})",
        entry.id
    );
    if device == Device::Auto && backend == Backend::Cpu {
        eprintln!(
            "Aviso: WebGPU no estaba disponible, se usa CPU. Usa `--device gpu -v` para ver el motivo."
        );
    }

    let cut_opts = CutOptions {
        trim: args.trim,
        padding: args.padding,
        background: args.bg,
        ..CutOptions::default()
    };
    let export_opts = ExportOptions {
        format,
        quality: args.quality,
    };

    let mut backend_in_use = backend;
    let announce = jobs.len() > 1;
    let summary = run_batch(
        &jobs,
        announce,
        &mut std::io::stdout(),
        &mut std::io::stderr(),
        |job| {
            let result = (|| -> Result<_> {
                let img = load_image(&job.input)?;
                let cut = session.cut(&img, &cut_opts)?;
                Ok(export_image_unique(&cut, &export_opts, &job.output)?)
            })();
            if session.backend() != backend_in_use {
                backend_in_use = session.backend();
                eprintln!(
                    "Aviso: WebGPU falló durante la inferencia; se continúa en CPU \
                     (usa -vv para ver el error)."
                );
            }
            result
        },
    );
    summary.finish(&mut std::io::stderr())
}

// ---------------------------------------------------------------------------------------
// upscale / vectorize (stubs hasta sus fases)
// ---------------------------------------------------------------------------------------

/// Abre una imagen (formato por contenido) aplicando su orientación EXIF.
fn load_image(path: &Path) -> Result<image::DynamicImage> {
    hasami_core::imageio::load_image(path)
        .map_err(|e| anyhow::anyhow!("no se pudo abrir la imagen `{}`: {e}", path.display()))
}

fn cmd_upscale(args: UpscaleArgs) -> Result<()> {
    let img = load_image(&args.input)?;
    let options = UpscaleOptions {
        model: args.model,
        scale: args.scale,
        ..UpscaleOptions::default()
    };
    let _ = args.output;
    let _out = OnnxUpscaler.upscale(&img, &options)?;
    Ok(())
}

fn cmd_vectorize(args: VectorizeArgs) -> Result<()> {
    let img = load_image(&args.input)?;
    let options = VectorizeOptions::from_preset(args.preset.into());
    let _ = args.output;
    let _out = VtracerVectorizer.vectorize(&img, &options)?;
    Ok(())
}

// ---------------------------------------------------------------------------------------
// doctor
// ---------------------------------------------------------------------------------------

fn fmt_duration(d: Duration) -> String {
    if d.as_secs() >= 1 {
        format!("{:.2} s", d.as_secs_f64())
    } else {
        format!("{} ms", d.as_millis())
    }
}

fn print_timing(t: &BackendTiming) {
    let note = if t.backend == Backend::WebGpu {
        " (incluye compilación de shaders)"
    } else {
        ""
    };
    println!(
        "  {:<7} sesión {:>9} | 1ª ejecución {:>9}{note} | estable {:>9} (media de {})",
        t.backend.as_str(),
        fmt_duration(t.session_create),
        fmt_duration(t.first_run),
        fmt_duration(t.steady_mean()),
        t.steady.len()
    );
}

/// Extrae `rel-1.31.0 (402979a)` de la cadena de build de ONNX Runtime.
fn ort_version_label(build_info: &str) -> String {
    let field = |key: &str| {
        build_info
            .split([',', ' '])
            .find_map(|part| part.strip_prefix(key))
    };
    match (field("git-branch="), field("git-commit-id=")) {
        (Some(branch), Some(commit)) => format!("{branch} ({commit})"),
        (Some(branch), None) => branch.to_owned(),
        _ => build_info.to_owned(),
    }
}

fn cmd_doctor(config: Config, args: DoctorArgs) -> Result<()> {
    use hasami_core::runtime::{probe_backend, runtime_info};

    let info = runtime_info();
    println!("Hasami doctor (hasami {})", hasami_core::VERSION);
    println!("Sistema:        {} {}", info.os, info.arch);
    println!(
        "ONNX Runtime:   {} (API 1.{})",
        ort_version_label(&info.ort_build_info),
        info.ort_api_version
    );
    println!(
        "Compilado con:  WebGPU: {} | CPU: si",
        if info.webgpu_compiled { "si" } else { "no" }
    );
    println!("API gráfica:    {} (vía Dawn)", info.graphics_api);

    println!("\nRegistro de proveedores (modelo mínimo en memoria):");
    let mut webgpu_ok = false;
    for backend in [Backend::WebGpu, Backend::Cpu] {
        match probe_backend(backend) {
            Ok(d) => {
                println!(
                    "  {:<7} OK, registrado en {}",
                    backend.as_str(),
                    fmt_duration(d)
                );
                webgpu_ok |= backend == Backend::WebGpu;
            }
            Err(e) => {
                println!("  {:<7} FALLO: {e}", backend.as_str());
                if backend == Backend::WebGpu {
                    println!(
                        "          Prueba `vulkaninfo --summary` o fuerza CPU con --device cpu."
                    );
                }
            }
        }
    }

    // Benchmark con el modelo real, si está instalado.
    let manager = FsModelManager::from_config(config)?;
    let entry = select_background_model(&manager, args.model.as_deref())?.clone();
    let ModelStatus::Installed { path, .. } = manager.status(&entry.id)? else {
        println!(
            "\nModelo `{}` no instalado: se omite el benchmark. Descárgalo con `hasami models download {}`.",
            entry.id, entry.id
        );
        return Ok(());
    };

    const SIZE: u32 = 512;
    println!(
        "\nBenchmark con `{}` (imagen sintética {SIZE}x{SIZE}; cada ejecución = preproceso + inferencia + postproceso):",
        entry.id
    );
    let spec = entry.segmentation_spec()?;
    let opts = CutOptions::default();
    let image = doctor::synthetic_image(SIZE, SIZE);
    let mut results: Vec<BackendTiming> = Vec::new();
    for device in [Device::Gpu, Device::Cpu] {
        if device == Device::Gpu && !webgpu_ok {
            println!("  webgpu  omitido (no se registró en el paso anterior)");
            continue;
        }
        match doctor::benchmark(&path, &spec, &opts, device, &image) {
            Ok(t) => {
                print_timing(&t);
                results.push(t);
            }
            Err(e) => println!(
                "  {:<7} FALLO: {e}",
                device.as_str().replace("gpu", "webgpu")
            ),
        }
    }

    if let [gpu, cpu] = results.as_slice() {
        let (g, c) = (
            gpu.steady_mean().as_secs_f64(),
            cpu.steady_mean().as_secs_f64(),
        );
        if g > 0.0 {
            let verdict = if c > g { "más rápida" } else { "más lenta" };
            println!(
                "\nEn régimen estable la GPU (WebGPU) es {:.1}x {verdict} que la CPU para este modelo.",
                if c > g { c / g } else { g / c }
            );
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------------------
// models
// ---------------------------------------------------------------------------------------

/// Tabla de texto con columnas alineadas.
fn render_table(header: &[&str], rows: &[Vec<String>]) -> String {
    let mut widths: Vec<usize> = header.iter().map(|h| h.chars().count()).collect();
    for row in rows {
        for (w, cell) in widths.iter_mut().zip(row) {
            *w = (*w).max(cell.chars().count());
        }
    }
    let line = |cells: Vec<&str>| {
        cells
            .iter()
            .zip(&widths)
            .map(|(c, w)| format!("{c:<w$}"))
            .collect::<Vec<_>>()
            .join("  ")
            .trim_end()
            .to_owned()
    };
    let mut out = line(header.to_vec());
    for row in rows {
        out.push('\n');
        out.push_str(&line(row.iter().map(String::as_str).collect()));
    }
    out
}

async fn cmd_models(config: Config, cmd: ModelsCommand) -> Result<()> {
    let manager = FsModelManager::from_config(config)?.with_progress(download_progress());
    match cmd {
        ModelsCommand::List { task } => {
            let task = task.map(ModelTask::from);
            let mut rows = Vec::new();
            for m in manager
                .catalog()
                .models
                .iter()
                .filter(|m| task.is_none_or(|t| m.task == t))
            {
                let downloaded = match manager.status(&m.id)? {
                    ModelStatus::Installed { .. } => "si",
                    ModelStatus::NotInstalled if !m.is_downloadable() => "no (sin URL)",
                    // Una descarga interrumpida deja un `.part` que `download` reanuda.
                    ModelStatus::NotInstalled
                        if download::part_path(&manager.local_path(&m.id)?).exists() =>
                    {
                        "parcial (reanudable)"
                    }
                    ModelStatus::NotInstalled => "no",
                };
                rows.push(vec![
                    m.id.clone(),
                    m.task.to_string(),
                    m.license.clone(),
                    if m.default { "si" } else { "no" }.to_owned(),
                    downloaded.to_owned(),
                ]);
            }
            println!(
                "{}",
                render_table(&["ID", "TAREA", "LICENCIA", "DEFAULT", "DESCARGADO"], &rows)
            );
            println!("\nCaché: {}", manager.config().models_dir.display());
        }
        ModelsCommand::Download { id, force } => {
            let report = manager.download_model(&id, force).await?;
            if report.already_present {
                println!("{id} ya estaba descargado (usa --force para volver a descargarlo)");
            }
            println!("Ruta:    {}", report.path.display());
            println!("Tamaño:  {:.1} MiB", mib(report.bytes));
            println!("SHA-256: {}", report.sha256);
            match &report.expected_sha256 {
                Some(_) if report.verified() => {
                    println!("Verificación: OK (coincide con models.json)")
                }
                Some(expected) => bail!(
                    "el SHA-256 NO coincide con models.json (esperado {expected}); \
                     vuelve a descargarlo con `hasami models download {id} --force`"
                ),
                None => eprintln!(
                    "AVISO: modelo SIN VERIFICAR. models.json no tiene un sha256 real para `{id}`, \
                     así que la integridad no se ha comprobado. Si confías en el origen, fija el \
                     SHA-256 de arriba en el campo `sha256`."
                ),
            }
        }
        ModelsCommand::Path { id } => println!("{}", manager.local_path(&id)?.display()),
        ModelsCommand::Verify { id } => {
            manager.verify(&id).await?;
            println!("{id}: SHA-256 correcto");
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ort_version_label_is_extracted() {
        assert_eq!(
            ort_version_label(
                "ORT Build Info: git-branch=rel-1.31.0, git-commit-id=402979a, build type=Release"
            ),
            "rel-1.31.0 (402979a)"
        );
        assert_eq!(ort_version_label("desconocido"), "desconocido");
    }

    fn cut_args(input: &Path) -> CutArgs {
        cut_args_with(input, &[])
    }

    fn cut_args_with(input: &Path, extra: &[&str]) -> CutArgs {
        let mut argv = vec!["hasami", "cut", input.to_str().unwrap()];
        argv.extend_from_slice(extra);
        let Cli {
            command: Command::Cut(args),
            ..
        } = Cli::try_parse_from(argv).unwrap()
        else {
            unreachable!()
        };
        args
    }

    fn touch(dir: &Path, name: &str) {
        std::fs::write(dir.join(name), b"x").unwrap();
    }

    #[test]
    fn cli_definition_is_consistent() {
        use clap::CommandFactory;
        Cli::command().debug_assert();
    }

    #[test]
    fn parses_full_cut_command() {
        let cli = Cli::try_parse_from([
            "hasami",
            "cut",
            "foto.jpg",
            "--out",
            "o.webp",
            "--format",
            "webp",
            "--quality",
            "75",
            "--trim",
            "--padding",
            "8",
            "--bg",
            "#ffffff",
            "--model",
            "birefnet-lite",
            "--device",
            "gpu",
        ])
        .unwrap();
        assert!(matches!(cli.device, DeviceArg::Gpu));
        let Command::Cut(a) = cli.command else {
            panic!("se esperaba `cut`")
        };
        assert_eq!(a.quality, 75);
        assert!(a.trim);
        assert_eq!(a.padding, 8);
        assert_eq!(a.bg, Background::Solid([255, 255, 255]));
        assert_eq!(a.model.as_deref(), Some("birefnet-lite"));
        assert_eq!(a.format, Some(FormatArg::Webp));
    }

    #[test]
    fn cut_defaults_and_validation() {
        let a = cut_args(Path::new("x.png"));
        assert_eq!(a.quality, 90);
        assert!(!a.trim);
        assert_eq!(a.bg, Background::Transparent);
        assert!(Cli::try_parse_from(["hasami", "cut", "x.png", "--quality", "0"]).is_err());
        assert!(Cli::try_parse_from(["hasami", "cut", "x.png", "--quality", "101"]).is_err());
        assert!(Cli::try_parse_from(["hasami", "cut", "x.png", "--bg", "rojo"]).is_err());
        assert!(Cli::try_parse_from(["hasami", "cut", "x.png", "--padding", "4"]).is_err());
        assert!(Cli::try_parse_from(["hasami", "cut", "x.png", "--format", "gif"]).is_err());
    }

    #[test]
    fn parses_global_device_after_subcommand() {
        let cli = Cli::try_parse_from(["hasami", "cut", "a.png", "--device", "cpu"]).unwrap();
        assert!(matches!(cli.device, DeviceArg::Cpu));
    }

    #[test]
    fn models_download_has_pull_alias() {
        assert!(Cli::try_parse_from(["hasami", "models", "download", "ben2-base"]).is_ok());
        assert!(Cli::try_parse_from(["hasami", "models", "pull", "ben2-base"]).is_ok());
    }

    #[test]
    fn collects_single_file_or_folder_contents() {
        let tmp = tempfile::tempdir().unwrap();
        for name in [
            "b.PNG",
            "a.jpg",
            "c.jpeg",
            "d.webp",
            "notes.txt",
            "e.gif",
            "a_cut.png",
            "z_cut.webp",
        ] {
            touch(tmp.path(), name);
        }
        std::fs::create_dir(tmp.path().join("sub")).unwrap();
        touch(&tmp.path().join("sub"), "nested.png");

        let found = collect_inputs(tmp.path(), None).unwrap();
        let names: Vec<String> = found
            .files
            .iter()
            .map(|p| p.file_name().unwrap().to_string_lossy().into_owned())
            .collect();
        // Ordenadas, sin recursión, sin otros formatos y sin resultados previos (*_cut.*).
        assert_eq!(names, ["a.jpg", "b.PNG", "c.jpeg", "d.webp"]);
        assert_eq!(found.skipped_results, 2);

        let single = tmp.path().join("e.gif");
        assert_eq!(collect_inputs(&single, None).unwrap().files, vec![single]);
        assert!(collect_inputs(&tmp.path().join("nope"), None).is_err());

        let empty = tempfile::tempdir().unwrap();
        assert!(collect_inputs(empty.path(), None).is_err());
        // Solo resultados previos: nada nuevo que procesar.
        let only_results = tempfile::tempdir().unwrap();
        touch(only_results.path(), "a_cut.png");
        assert!(collect_inputs(only_results.path(), None).is_err());
    }

    #[test]
    fn output_folder_contents_are_never_inputs() {
        let tmp = tempfile::tempdir().unwrap();
        touch(tmp.path(), "a.png");
        let out = tmp.path().join("salida");
        std::fs::create_dir(&out).unwrap();
        touch(&out, "previo.png");

        let names = |inputs: Inputs| -> Vec<String> {
            inputs
                .files
                .iter()
                .map(|p| p.file_name().unwrap().to_string_lossy().into_owned())
                .collect()
        };
        assert_eq!(
            names(collect_inputs(tmp.path(), Some(&out)).unwrap()),
            ["a.png"]
        );

        // Si la carpeta de salida es la propia de entrada no se excluye nada.
        assert_eq!(
            names(collect_inputs(tmp.path(), Some(tmp.path())).unwrap()),
            ["a.png"]
        );
        assert!(is_inside(&out.join("previo.png"), &out));
        assert!(!is_inside(&tmp.path().join("a.png"), &out));
    }

    #[test]
    fn format_resolution() {
        let f = |explicit, out: Option<&str>, batch| {
            determine_format(explicit, out.map(Path::new), batch)
        };
        assert_eq!(f(None, None, false).unwrap(), ExportFormat::Png);
        assert_eq!(f(None, Some("o.webp"), false).unwrap(), ExportFormat::Webp);
        assert_eq!(f(None, Some("o.PNG"), false).unwrap(), ExportFormat::Png);
        assert_eq!(
            f(Some(FormatArg::Webp), None, false).unwrap(),
            ExportFormat::Webp
        );
        assert_eq!(
            f(Some(FormatArg::Webp), Some("o.webp"), false).unwrap(),
            ExportFormat::Webp
        );
        // Contradicción y extensiones no soportadas.
        assert!(f(Some(FormatArg::Png), Some("o.webp"), false).is_err());
        assert!(f(None, Some("o.jpg"), false).is_err());
        // Carpetas (batch o barra final): la extensión no cuenta.
        assert_eq!(f(None, Some("salida"), true).unwrap(), ExportFormat::Png);
        assert_eq!(f(None, Some("salida/"), false).unwrap(), ExportFormat::Png);
        assert_eq!(
            f(Some(FormatArg::Webp), Some("salida"), true).unwrap(),
            ExportFormat::Webp
        );
    }

    #[test]
    fn plans_jobs_next_to_originals_by_default() {
        let tmp = tempfile::tempdir().unwrap();
        touch(tmp.path(), "a.jpg");
        touch(tmp.path(), "b.png");
        touch(tmp.path(), "b_cut.png"); // resultado previo: se ignora
        let args = cut_args(tmp.path());
        let plan = plan_jobs(&args, ExportFormat::Webp).unwrap();
        assert_eq!(plan.skipped_results, 1);
        assert_eq!(
            plan.jobs,
            vec![
                Job {
                    input: tmp.path().join("a.jpg"),
                    output: tmp.path().join("a_cut.webp")
                },
                Job {
                    input: tmp.path().join("b.png"),
                    output: tmp.path().join("b_cut.webp")
                },
            ]
        );
    }

    #[test]
    fn plans_jobs_into_out_dir_and_never_onto_originals() {
        let tmp = tempfile::tempdir().unwrap();
        touch(tmp.path(), "a.png");
        let dir = tmp.path().join("resultados");
        let args = cut_args_with(tmp.path(), &["--out-dir", dir.to_str().unwrap()]);
        let plan = plan_jobs(&args, ExportFormat::Png).unwrap();
        assert_eq!(plan.jobs[0].output, dir.join("a_cut.png"));
        assert!(dir.is_dir(), "--out-dir se crea");

        // --out apuntando al propio original: error.
        let input = tmp.path().join("a.png");
        let args = cut_args_with(&input, &["--out", input.to_str().unwrap()]);
        assert!(plan_jobs(&args, ExportFormat::Png).is_err());
    }

    #[test]
    fn out_and_out_dir_have_distinct_roles() {
        let tmp = tempfile::tempdir().unwrap();
        touch(tmp.path(), "a.png");
        let file = tmp.path().join("a.png");
        let dir = tmp.path().join("d");
        std::fs::create_dir(&dir).unwrap();

        // No se pueden combinar.
        assert!(
            Cli::try_parse_from(["hasami", "cut", "x.png", "--out", "a", "--out-dir", "b"])
                .is_err()
        );
        // --out con una carpeta de entrada: error (usa --out-dir).
        let args = cut_args_with(tmp.path(), &["--out", "todo.png"]);
        assert!(plan_jobs(&args, ExportFormat::Png).is_err());
        // --out que es una carpeta: error (usa --out-dir).
        let args = cut_args_with(&file, &["--out", dir.to_str().unwrap()]);
        assert!(plan_jobs(&args, ExportFormat::Png).is_err());
        // --out-dir que es un archivo: error.
        let args = cut_args_with(tmp.path(), &["--out-dir", file.to_str().unwrap()]);
        assert!(plan_jobs(&args, ExportFormat::Png).is_err());
        // --out con un archivo y una sola imagen: bien.
        let args = cut_args_with(&file, &["--out", dir.join("x.png").to_str().unwrap()]);
        assert_eq!(
            plan_jobs(&args, ExportFormat::Png).unwrap().jobs[0].output,
            dir.join("x.png")
        );
    }

    // --- run_batch: progreso, continuar tras errores, resumen ---------------------------------

    fn job(name: &str) -> Job {
        Job {
            input: PathBuf::from(name),
            output: PathBuf::from(format!("{name}.out")),
        }
    }

    fn fake_report(path: &str) -> hasami_core::pipeline::export::ExportReport {
        hasami_core::pipeline::export::ExportReport {
            path: PathBuf::from(path),
            format: ExportFormat::Png,
            bytes: 2048,
        }
    }

    #[test]
    fn batch_reports_progress_continues_after_errors_and_summarizes() {
        let jobs = [job("a.png"), job("rota.png"), job("c.png")];
        let (mut out, mut err) = (Vec::new(), Vec::new());
        let summary = run_batch(&jobs, true, &mut out, &mut err, |job| {
            if job.input.to_str() == Some("rota.png") {
                bail!("imagen corrupta")
            }
            Ok(fake_report(job.output.to_str().unwrap()))
        });
        let (out, err) = (
            String::from_utf8(out).unwrap(),
            String::from_utf8(err).unwrap(),
        );

        assert_eq!((summary.total, summary.succeeded), (3, 2));
        assert_eq!(summary.failures.len(), 1);
        // Progreso n/total antes de cada imagen y resultado de las correctas.
        assert!(err.contains("[1/3] procesando a.png") && err.contains("[3/3] procesando c.png"));
        assert!(
            out.contains("[1/3] a.png -> a.png.out") && out.contains("[3/3] c.png -> c.png.out")
        );
        assert!(!out.contains("rota.png"));
        assert!(err.contains("[2/3] rota.png: error: imagen corrupta"));

        // El resumen lista los fallos y el resultado es un error (código de salida != 0).
        let mut summary_text = Vec::new();
        let result = summary.finish(&mut summary_text);
        let text = String::from_utf8(summary_text).unwrap();
        assert!(
            text.contains("2 de 3 imágenes procesadas, 1 con error"),
            "{text}"
        );
        assert!(text.contains("- rota.png: imagen corrupta"), "{text}");
        assert_eq!(result.unwrap_err().to_string(), "1 de 3 imágenes fallaron");
    }

    #[test]
    fn batch_without_failures_is_ok_and_single_failure_propagates_the_error() {
        let ok = run_batch(
            &[job("a.png")],
            false,
            &mut Vec::new(),
            &mut Vec::new(),
            |j| Ok(fake_report(j.output.to_str().unwrap())),
        );
        assert!(ok.finish(&mut Vec::new()).is_ok());

        let mut err = Vec::new();
        let single = run_batch(&[job("a.png")], false, &mut Vec::new(), &mut err, |_| {
            bail!("no se pudo abrir")
        });
        assert!(err.is_empty(), "un solo error no se duplica en el log");
        assert_eq!(
            single.finish(&mut Vec::new()).unwrap_err().to_string(),
            "no se pudo abrir"
        );
    }

    // --- `hasami cut` de extremo a extremo con un modelo ONNX sintético (sin descargas) ------

    /// Entorno aislado con un modelo `probe` (ONNX mínimo en memoria) como único del catálogo.
    fn probe_config(root: &Path) -> Config {
        use hasami_core::{models::Dtype, probe::mean_over_channels};

        let mut config = Config::with_data_dir(root.join("data"));
        config.device = Device::Cpu;
        std::fs::create_dir_all(&config.models_dir).unwrap();
        std::fs::write(
            config.model_path("probe.onnx"),
            mean_over_channels(32, 32, Dtype::Fp32, Dtype::Fp32),
        )
        .unwrap();
        std::fs::create_dir_all(config.catalog_override_path().parent().unwrap()).unwrap();
        std::fs::write(
            config.catalog_override_path(),
            r#"{"schema_version": 2, "models": [{
                "id": "probe", "task": "background_removal", "license": "MIT",
                "commercial_use": true, "default": true, "repo": "local/probe",
                "file_name": "probe.onnx", "revision": "local",
                "download_url": "TODO_VERIFY_URL", "sha256": "TODO_VERIFY_SHA256",
                "input_size": [32, 32], "mean": [0, 0, 0], "std": [1, 1, 1],
                "output": "probability", "dtype": {"input": "fp32", "output": "fp32"}
            }]}"#,
        )
        .unwrap();
        config
    }

    /// 64x48: rectángulo blanco sobre fondo negro.
    fn write_subject(path: &Path) {
        let mut img = image::RgbImage::new(64, 48);
        for y in 10..30 {
            for x in 16..48 {
                img.put_pixel(x, y, image::Rgb([255, 255, 255]));
            }
        }
        img.save(path).unwrap();
    }

    fn run_cut(config: &Config, input: &Path, extra: &[&str]) -> Result<()> {
        let args = cut_args_with(input, extra);
        tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap()
            .block_on(cmd_cut(config.clone(), args))
    }

    fn file_names(dir: &Path) -> Vec<String> {
        let mut names: Vec<String> = std::fs::read_dir(dir)
            .unwrap()
            .filter_map(|e| e.ok())
            .filter(|e| e.path().is_file())
            .map(|e| e.file_name().to_string_lossy().into_owned())
            .collect();
        names.sort();
        names
    }

    #[test]
    fn batch_ignores_previous_results_and_never_overwrites() {
        let tmp = tempfile::tempdir().unwrap();
        let config = probe_config(tmp.path());
        let photos = tmp.path().join("fotos");
        std::fs::create_dir(&photos).unwrap();
        write_subject(&photos.join("a.png"));
        write_subject(&photos.join("b.jpg"));
        std::fs::write(photos.join("notas.txt"), b"no es imagen").unwrap();
        // Un resultado previo de otro momento: no debe procesarse ni tocarse.
        std::fs::write(photos.join("vieja_cut.png"), b"resultado anterior").unwrap();

        run_cut(&config, &photos, &[]).unwrap();
        assert_eq!(
            file_names(&photos),
            [
                "a.png",
                "a_cut.png",
                "b.jpg",
                "b_cut.png",
                "notas.txt",
                "vieja_cut.png"
            ]
        );
        assert_eq!(
            std::fs::read(photos.join("vieja_cut.png")).unwrap(),
            b"resultado anterior"
        );
        let first = std::fs::read(photos.join("a_cut.png")).unwrap();
        assert!(first.starts_with(b"\x89PNG"));

        // Segunda pasada: los `*_cut.png` (incluidos los recién creados) se ignoran como
        // entrada y los resultados nuevos no pisan a los anteriores.
        run_cut(&config, &photos, &[]).unwrap();
        assert_eq!(
            file_names(&photos),
            [
                "a.png",
                "a_cut.png",
                "a_cut_1.png",
                "b.jpg",
                "b_cut.png",
                "b_cut_1.png",
                "notas.txt",
                "vieja_cut.png"
            ]
        );
        assert_eq!(std::fs::read(photos.join("a_cut.png")).unwrap(), first);
        assert_eq!(
            std::fs::read(photos.join("vieja_cut.png")).unwrap(),
            b"resultado anterior"
        );
    }

    #[test]
    fn batch_with_out_dir_writes_there_and_does_not_overwrite_between_runs() {
        let tmp = tempfile::tempdir().unwrap();
        let config = probe_config(tmp.path());
        let photos = tmp.path().join("fotos");
        std::fs::create_dir(&photos).unwrap();
        write_subject(&photos.join("a.png"));
        let out = photos.join("recortes"); // dentro de la carpeta de entrada
        let out_arg = out.to_str().unwrap();

        run_cut(&config, &photos, &["--out-dir", out_arg]).unwrap();
        run_cut(&config, &photos, &["--out-dir", out_arg]).unwrap();
        assert_eq!(
            file_names(&photos),
            ["a.png"],
            "nada junto a los originales"
        );
        assert_eq!(file_names(&out), ["a_cut.png", "a_cut_1.png"]);
    }

    #[test]
    fn batch_continues_after_a_failure_and_exits_with_an_error() {
        let tmp = tempfile::tempdir().unwrap();
        let config = probe_config(tmp.path());
        let photos = tmp.path().join("fotos");
        std::fs::create_dir(&photos).unwrap();
        write_subject(&photos.join("a.png"));
        std::fs::write(photos.join("b_rota.png"), b"esto no es un png").unwrap();
        write_subject(&photos.join("c.png"));

        let err = run_cut(&config, &photos, &[]).unwrap_err();
        assert_eq!(err.to_string(), "1 de 3 imágenes fallaron");
        // Las buenas se procesaron, antes y después de la rota.
        assert_eq!(
            file_names(&photos),
            ["a.png", "a_cut.png", "b_rota.png", "c.png", "c_cut.png"]
        );
    }

    #[test]
    fn single_image_with_existing_output_gets_a_numbered_name() {
        let tmp = tempfile::tempdir().unwrap();
        let config = probe_config(tmp.path());
        let input = tmp.path().join("x.png");
        write_subject(&input);
        let out = tmp.path().join("resultado.png");
        std::fs::write(&out, b"importante").unwrap();

        run_cut(&config, &input, &["--out", out.to_str().unwrap()]).unwrap();
        assert_eq!(std::fs::read(&out).unwrap(), b"importante");
        assert!(tmp.path().join("resultado_1.png").is_file());
    }

    #[test]
    fn table_aligns_columns() {
        let t = render_table(
            &["ID", "X"],
            &[
                vec!["largo-id".into(), "1".into()],
                vec!["a".into(), "22".into()],
            ],
        );
        let lines: Vec<&str> = t.lines().collect();
        assert_eq!(lines[0], "ID        X");
        assert_eq!(lines[1], "largo-id  1");
        assert_eq!(lines[2], "a         22");
    }
}
