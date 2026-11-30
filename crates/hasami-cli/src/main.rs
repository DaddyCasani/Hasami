//! Binario `hasami`: CLI sobre `hasami-core` y `hasami-mcp`.

use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use clap::{Args, Parser, Subcommand, ValueEnum};
use hasami_core::{
    Config, Device, FsModelManager, ModelCatalog, ModelManager, ModelTask,
    models::ModelStatus,
    pipeline::{
        cut::{BackgroundRemover, CutOptions, OnnxBackgroundRemover},
        upscale::{OnnxUpscaler, UpscaleOptions, Upscaler},
        vectorize::{VectorizeOptions, VectorizePreset, Vectorizer, VtracerVectorizer},
    },
};

#[derive(Debug, Parser)]
#[command(
    name = "hasami",
    version,
    about = "Hasami (鋏): toolkit local-first para assets gráficos (recorte de fondo, upscaling, SVG, export)",
    long_about = None,
    propagate_version = true
)]
struct Cli {
    /// Dispositivo de cómputo. `auto` usa WebGPU (Vulkan/D3D12/Metal) y cae a CPU en silencio.
    #[arg(long, global = true, value_enum, env = "HASAMI_DEVICE", default_value_t = DeviceArg::Auto)]
    device: DeviceArg,

    /// Aumenta la verbosidad de los logs (-v info, -vv debug, -vvv trace). Los logs van a stderr.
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
    /// Quita el fondo de una imagen con IA (auto-trim + decontaminación de bordes).
    Cut(CutArgs),
    /// Escala una imagen (RGB con modelo, alfa por separado).
    Upscale(UpscaleArgs),
    /// Vectoriza una imagen a SVG limpio para Figma.
    Vectorize(VectorizeArgs),
    /// Gestiona el catálogo y la caché de modelos.
    #[command(subcommand)]
    Models(ModelsCommand),
    /// Arranca el servidor MCP por stdio.
    Mcp,
}

#[derive(Debug, Args)]
struct CutArgs {
    /// Imagen de entrada.
    input: PathBuf,
    /// Archivo de salida (por defecto `<input>-cut.png`).
    #[arg(short, long)]
    output: Option<PathBuf>,
    /// Id del modelo (ver `hasami models list`).
    #[arg(short, long)]
    model: Option<String>,
    /// No recortar el lienzo al sujeto.
    #[arg(long)]
    no_trim: bool,
    /// Margen (px) tras el auto-trim.
    #[arg(long, default_value_t = 0)]
    padding: u32,
    /// No decontaminar el color del fondo en los bordes.
    #[arg(long)]
    no_decontaminate: bool,
}

#[derive(Debug, Args)]
struct UpscaleArgs {
    /// Imagen de entrada.
    input: PathBuf,
    /// Archivo de salida (por defecto `<input>-x<scale>.png`).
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
    /// Archivo SVG de salida (por defecto `<input>.svg`).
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
    /// Lista los modelos del catálogo y su estado local.
    List {
        /// Filtra por tarea.
        #[arg(long, value_enum)]
        task: Option<TaskArg>,
    },
    /// Imprime la ruta local de un modelo.
    Path { id: String },
    /// Descarga un modelo (verifica SHA-256).
    Pull { id: String },
    /// Re-verifica el SHA-256 de un modelo instalado.
    Verify { id: String },
}

fn init_tracing(verbose: u8) {
    use tracing_subscriber::EnvFilter;
    let default = match verbose {
        0 => "warn",
        1 => "info",
        2 => "debug",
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
        Command::Cut(args) => cmd_cut(args),
        Command::Upscale(args) => cmd_upscale(args),
        Command::Vectorize(args) => cmd_vectorize(args),
        Command::Models(cmd) => cmd_models(config, cmd).await,
        Command::Mcp => hasami_mcp::serve_stdio(config).await,
    }
}

fn load_image(path: &Path) -> Result<image::DynamicImage> {
    image::open(path).with_context(|| format!("no se pudo abrir la imagen `{}`", path.display()))
}

fn cmd_cut(args: CutArgs) -> Result<()> {
    let img = load_image(&args.input)?;
    let defaults = CutOptions::default();
    let options = CutOptions {
        model: args.model,
        auto_trim: !args.no_trim,
        trim_padding: args.padding,
        decontaminate: !args.no_decontaminate,
        ..defaults
    };
    let _output = args
        .output
        .unwrap_or_else(|| suffixed(&args.input, "-cut", "png"));
    let _out = OnnxBackgroundRemover.cut(&img, &options)?;
    Ok(())
}

fn cmd_upscale(args: UpscaleArgs) -> Result<()> {
    let img = load_image(&args.input)?;
    let options = UpscaleOptions {
        model: args.model,
        scale: args.scale,
        ..UpscaleOptions::default()
    };
    let _output = args
        .output
        .unwrap_or_else(|| suffixed(&args.input, &format!("-x{}", args.scale), "png"));
    let _out = OnnxUpscaler.upscale(&img, &options)?;
    Ok(())
}

fn cmd_vectorize(args: VectorizeArgs) -> Result<()> {
    let img = load_image(&args.input)?;
    let options = VectorizeOptions::from_preset(args.preset.into());
    let _output = args
        .output
        .unwrap_or_else(|| args.input.with_extension("svg"));
    let _out = VtracerVectorizer.vectorize(&img, &options)?;
    Ok(())
}

async fn cmd_models(config: Config, cmd: ModelsCommand) -> Result<()> {
    let manager = FsModelManager::new(config, ModelCatalog::embedded()?);
    match cmd {
        ModelsCommand::List { task } => {
            let task = task.map(ModelTask::from);
            println!(
                "{:<16} {:<19} {:<10} {:<8} {:<10} ESTADO",
                "ID", "TAREA", "LICENCIA", "DEFAULT", "COMERCIAL"
            );
            for m in manager
                .catalog()
                .models
                .iter()
                .filter(|m| task.is_none_or(|t| m.task == t))
            {
                let state = match manager.status(&m.id)? {
                    ModelStatus::Installed { .. } => "instalado",
                    ModelStatus::NotInstalled if !m.is_downloadable() => {
                        "sin verificar (placeholder)"
                    }
                    ModelStatus::NotInstalled => "no instalado",
                };
                println!(
                    "{:<16} {:<19} {:<10} {:<8} {:<10} {}",
                    m.id,
                    m.task.as_str(),
                    m.license,
                    if m.default { "sí" } else { "no" },
                    if m.commercial_use { "sí" } else { "no" },
                    state
                );
            }
            println!("\nCaché: {}", manager.config().models_dir.display());
        }
        ModelsCommand::Path { id } => println!("{}", manager.local_path(&id)?.display()),
        ModelsCommand::Pull { id } => {
            let path = manager.ensure(&id).await?;
            println!("{} listo en {}", id, path.display());
        }
        ModelsCommand::Verify { id } => {
            manager.verify(&id).await?;
            println!("{id}: SHA-256 correcto");
        }
    }
    Ok(())
}

/// `foto.jpg` + (`-cut`, `png`) => `foto-cut.png` en el mismo directorio.
fn suffixed(input: &Path, suffix: &str, ext: &str) -> PathBuf {
    let stem = input
        .file_stem()
        .map_or_else(|| "output".into(), |s| s.to_string_lossy());
    input.with_file_name(format!("{stem}{suffix}.{ext}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cli_definition_is_consistent() {
        use clap::CommandFactory;
        Cli::command().debug_assert();
    }

    #[test]
    fn parses_global_device_after_subcommand() {
        let cli = Cli::try_parse_from(["hasami", "cut", "a.png", "--device", "cpu"]).unwrap();
        assert!(matches!(cli.device, DeviceArg::Cpu));
    }

    #[test]
    fn default_output_names() {
        assert_eq!(
            suffixed(Path::new("/x/foto.jpg"), "-cut", "png"),
            PathBuf::from("/x/foto-cut.png")
        );
    }
}
