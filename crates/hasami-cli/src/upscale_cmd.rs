//! `hasami upscale`: super-resolution of one image or a folder with a local ONNX model.

use std::{
    io::{IsTerminal, Write},
    path::{Path, PathBuf},
};

use anyhow::{Result, bail};
use clap::{Args, ValueEnum};
use hasami_core::{
    Backend, Config, Device, FsModelManager, ModelEntry, ModelManager, ModelTask,
    models::ModelStatus,
    pipeline::{
        export::{ExportOptions, export_image_unique},
        upscale::{AlphaMode, UpscaleEvent, UpscaleOptions, UpscaleSession},
    },
};

use crate::{
    Done, IoArgs, Plan, announce_skipped, determine_format, download_progress, i18n::t, load_image,
    mib, plan_jobs, run_batch,
};

/// Terminal control sequence: carriage return and erase to the end of the line.
const CLEAR_LINE: &str = "\r\x1b[K";

/// Output suffixes of `hasami upscale` (one per supported factor).
pub const UPSCALE_SUFFIXES: [&str; 2] = ["_x2", "_x4"];

/// How alpha is scaled (CLI mirror of [`AlphaMode`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum AlphaModeArg {
    /// Through the model, as a grey image.
    Model,
    /// Lanczos3 on the alpha channel alone.
    Lanczos,
}

impl AlphaModeArg {
    /// The default of the engine, as a CLI value.
    pub const fn engine_default() -> Self {
        Self::Lanczos
    }
}

impl From<AlphaModeArg> for AlphaMode {
    fn from(value: AlphaModeArg) -> Self {
        match value {
            AlphaModeArg::Model => AlphaMode::Model,
            AlphaModeArg::Lanczos => AlphaMode::Lanczos,
        }
    }
}

/// Parses `2` or `4`.
pub fn parse_scale(s: &str) -> Result<u32, String> {
    match s {
        "2" => Ok(2),
        "4" => Ok(4),
        other => Err(format!("`{other}` is not a supported scale (use 2 or 4)")),
    }
}

/// Tiling and alpha flags shared by `upscale` and `process`.
#[derive(Debug, Args)]
pub struct UpscaleTuning {
    /// Side in pixels of the windows fed to the model. Smaller uses less memory.
    #[arg(long, default_value_t = 256, value_parser = clap::value_parser!(u32).range(32..=2048))]
    pub tile: u32,

    /// Overlap in pixels between neighboring windows, blended smoothly (must be less than half
    /// of --tile).
    #[arg(long, default_value_t = 16, value_parser = clap::value_parser!(u32).range(0..=1024))]
    pub overlap: u32,

    /// How the alpha channel is scaled: `lanczos` resamples it classically (keeps opaque areas
    /// exactly opaque); `model` runs it through the network as a grey image (sharper edges on
    /// hard-edged shapes, but slightly translucent interiors).
    #[arg(long, value_enum, default_value_t = AlphaModeArg::engine_default())]
    pub alpha_mode: AlphaModeArg,

    /// Use this local ONNX file instead of downloading the catalog model (it must match the
    /// catalog entry's scale and precision).
    #[arg(long)]
    pub model_path: Option<PathBuf>,
}

#[derive(Debug, Args)]
pub struct UpscaleArgs {
    #[command(flatten)]
    pub io: IoArgs,

    /// Scale factor: 4 is native; 2 runs at 4x and shrinks with Lanczos3 in linear light.
    #[arg(short, long, default_value = "4", value_parser = parse_scale)]
    pub scale: u32,

    /// Upscaling model id (see `hasami models list`). Defaults to the task default model.
    #[arg(short, long)]
    pub model: Option<String>,

    #[command(flatten)]
    pub tuning: UpscaleTuning,
}

impl UpscaleTuning {
    /// Options for the engine; fails with a localized message on an impossible tile geometry.
    pub fn options(&self, scale: u32) -> Result<UpscaleOptions> {
        if self.overlap * 2 >= self.tile {
            bail!(t!(
                "upscale.err_tile_overlap",
                overlap = self.overlap,
                tile = self.tile
            ));
        }
        Ok(UpscaleOptions {
            model: None,
            scale,
            tile_size: self.tile,
            tile_overlap: self.overlap,
            alpha_mode: self.alpha_mode.into(),
        })
    }
}

fn select_upscale_model<'a>(
    manager: &'a FsModelManager,
    requested: Option<&str>,
) -> Result<&'a ModelEntry> {
    let entry = match requested {
        Some(id) => manager.catalog().get(id)?,
        None => manager.catalog().default_for(ModelTask::Upscale)?,
    };
    if entry.task != ModelTask::Upscale {
        bail!(t!(
            "upscale.err_task_mismatch",
            id = entry.id,
            task = entry.task
        ));
    }
    Ok(entry)
}

/// Checks the model choice before any planning or work.
pub fn check_model(manager: &FsModelManager, requested: Option<&str>) -> Result<()> {
    select_upscale_model(manager, requested).map(|_| ())
}

/// Resolves the model file (downloading it if needed) and opens the session.
pub async fn open_session(
    manager: &FsModelManager,
    device: Device,
    requested: Option<&str>,
    model_path: Option<&Path>,
) -> Result<UpscaleSession> {
    let entry = select_upscale_model(manager, requested)?.clone();
    let spec = entry.upscale_spec()?;
    let path = match model_path {
        Some(path) => {
            if !path.is_file() {
                bail!(t!("upscale.err_model_path_missing", path = path.display()));
            }
            path.to_path_buf()
        }
        None => {
            let installed = !matches!(manager.status(&entry.id)?, ModelStatus::NotInstalled);
            if !installed && !entry.is_downloadable() {
                bail!(t!("upscale.err_unpublished", id = entry.id));
            }
            if !installed {
                let size = entry
                    .size_bytes
                    .map(|b| t!("cut.model_download_size", mib = format!("{:.0}", mib(b))))
                    .unwrap_or_default();
                eprintln!(
                    "{}",
                    t!(
                        "cut.model_download",
                        id = entry.id,
                        size = size,
                        dir = manager.config().models_dir.display()
                    )
                );
            }
            manager.ensure_model(&entry.id).await?
        }
    };

    let session = UpscaleSession::open(&path, device, &spec)?;
    let backend = session.backend();
    match model_path {
        Some(path) => eprintln!(
            "{}",
            t!(
                "upscale.model_info_local",
                id = entry.id,
                scale = spec.scale,
                path = path.display(),
                backend = backend,
                device = device
            )
        ),
        None => eprintln!(
            "{}",
            t!(
                "upscale.model_info",
                id = entry.id,
                scale = spec.scale,
                backend = backend,
                device = device
            )
        ),
    }
    if device == Device::Auto && backend == Backend::Cpu {
        eprintln!("{}", t!("cut.warn_cpu_fallback"));
    }
    Ok(session)
}

/// Localized text for the recoveries the engine reports (`None` for plain progress).
pub fn event_message(event: &UpscaleEvent) -> Option<String> {
    match event {
        UpscaleEvent::Progress { .. } => None,
        UpscaleEvent::TileReduced { from, to } => {
            Some(t!("upscale.warn_tile_reduced", from = from, to = to))
        }
        UpscaleEvent::FellBackToCpu => Some(t!("upscale.warn_cpu_fallback_runtime")),
    }
}

/// Shows tile progress (only on a terminal) and the engine's warnings on stderr.
pub struct EventPrinter {
    interactive: bool,
    line_open: bool,
}

impl EventPrinter {
    pub fn new() -> Self {
        Self {
            interactive: std::io::stderr().is_terminal(),
            line_open: false,
        }
    }

    pub fn handle(&mut self, event: UpscaleEvent) {
        let mut err = std::io::stderr().lock();
        if let UpscaleEvent::Progress { done, total } = event {
            if self.interactive {
                let _ = write!(
                    err,
                    "\r{}",
                    t!("upscale.progress", done = done, total = total)
                );
                let _ = err.flush();
                self.line_open = true;
            }
            return;
        }
        self.clear_line(&mut err);
        if let Some(message) = event_message(&event) {
            let _ = writeln!(err, "{message}");
        }
    }

    /// Erases the progress line.
    pub fn finish(&mut self) {
        let mut err = std::io::stderr().lock();
        self.clear_line(&mut err);
    }

    fn clear_line(&mut self, err: &mut impl Write) {
        if self.line_open {
            let _ = err.write_all(CLEAR_LINE.as_bytes());
            let _ = err.flush();
            self.line_open = false;
        }
    }
}

pub async fn run(config: Config, args: UpscaleArgs) -> Result<()> {
    let device = config.device;
    let manager = FsModelManager::from_config(config)?.with_progress(download_progress());
    check_model(&manager, args.model.as_deref())?;
    let opts = args.tuning.options(args.scale)?;

    let batch = args.io.input.is_dir();
    let format = determine_format(args.io.format, args.io.out.as_deref(), batch)?;
    let suffix = UPSCALE_SUFFIXES[usize::from(args.scale == 4)];
    let Plan {
        jobs,
        skipped_results,
    } = plan_jobs(&args.io, suffix, format)?;
    announce_skipped(skipped_results);

    let mut session = open_session(
        &manager,
        device,
        args.model.as_deref(),
        args.tuning.model_path.as_deref(),
    )
    .await?;
    let export_opts = ExportOptions {
        format,
        quality: args.io.quality,
    };

    let mut printer = EventPrinter::new();
    let announce = jobs.len() > 1;
    let summary = run_batch(
        &jobs,
        announce,
        &mut std::io::stdout(),
        &mut std::io::stderr(),
        |job| {
            let result = (|| -> Result<Done> {
                let img = load_image(&job.input)?.to_rgba8();
                let up = session.upscale(&img, &opts, &mut |e| printer.handle(e))?;
                printer.finish();
                Ok(export_image_unique(&up, &export_opts, &job.output)?.into())
            })();
            printer.finish();
            result
        },
    );
    summary.finish(&mut std::io::stderr())
}
