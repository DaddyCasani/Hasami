//! `hasami analyze <folder> --labels <csv>`: checks `analyze` against images a person has labeled.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use clap::Args;
use hasami_core::pipeline::analyze::{AnalyzeThresholds, ImageKind, analyze_with};
use hasami_core::pipeline::calibration::{
    CalibrationReport, LabelError, LabelProblem, MIN_IMAGES_PER_CLASS, Miss, RejectionReason,
    Sample, SourcesAuditReport, audit_calibration_sources, evaluate, matrix_columns, parse_labels,
    publish_cc0_fixtures,
};

use crate::analyze_cmd::kind_label;
use crate::i18n::t;
use crate::{is_supported_input, load_image};

/// CLI arguments for `hasami calibrate <FOLDER>`.
#[derive(Debug, Args)]
pub struct CalibrateArgs {
    /// Root folder with one subfolder per class (`logo`, `flat`, `lineart`, `pixelart`,
    /// `illustration`, `photo`).
    pub folder: PathBuf,

    /// Audit `SOURCES.md` files: list publishable CC0/Public-Domain images, local-only images, and
    /// reject any image lacking declared license metadata.
    #[arg(long)]
    pub check_sources: bool,

    /// Copy verified CC0/Public-Domain images from `<folder>` into `DIR` (typically
    /// `tests/fixtures/real`) and write `LICENSES.md`. Fails if any image lacks declared license
    /// metadata.
    #[arg(long, value_name = "DIR")]
    pub publish_fixtures: Option<PathBuf>,

    /// Print the result as JSON (English keys).
    #[arg(long)]
    pub json: bool,
}

/// Runs `hasami calibrate <FOLDER>`.
pub fn run_command(args: CalibrateArgs) -> Result<()> {
    if !args.folder.is_dir() {
        bail!(t!("calibrate.err_not_dir", path = args.folder.display()));
    }

    if let Some(dest) = &args.publish_fixtures {
        let audit = audit_calibration_sources(&args.folder)?;
        let report = publish_cc0_fixtures(&args.folder, dest).map_err(|e| {
            anyhow::anyhow!(t!(
                "calibrate.err_publish_failed",
                dest = dest.display(),
                error = e
            ))
        })?;
        if args.json {
            let value = serde_json::json!({
                "folder": args.folder.display().to_string(),
                "destination": dest.display().to_string(),
                "published": report,
                "audit": audit,
            });
            println!("{}", serde_json::to_string_pretty(&value)?);
        } else {
            print_sources_audit(&args.folder, &audit);
            println!(
                "{}",
                t!(
                    "calibrate.published_ok",
                    count = report.copied,
                    dest = dest.display(),
                    licenses = report.licenses_file.display()
                )
            );
        }
        return Ok(());
    }

    let _ = args.check_sources;
    let audit = audit_calibration_sources(&args.folder)?;
    if args.json {
        let value = serde_json::json!({
            "folder": args.folder.display().to_string(),
            "audit": audit,
        });
        println!("{}", serde_json::to_string_pretty(&value)?);
    } else {
        print_sources_audit(&args.folder, &audit);
    }
    if !audit.rejected.is_empty() {
        bail!(t!(
            "calibrate.err_sources_rejected",
            count = audit.rejected.len()
        ));
    }
    Ok(())
}

fn rejection_text(reason: RejectionReason) -> String {
    match reason {
        RejectionReason::MissingFromSources => t!("calibrate.sources_reason_missing_entry"),
        RejectionReason::UndeclaredLicense => t!("calibrate.sources_reason_undeclared_license"),
        RejectionReason::MissingSource => t!("calibrate.sources_reason_missing_source"),
        RejectionReason::DuplicateEntry => t!("calibrate.sources_reason_duplicate"),
    }
}

fn print_sources_audit(folder: &Path, audit: &SourcesAuditReport) {
    println!(
        "{}",
        t!(
            "calibrate.sources_summary",
            folder = folder.display(),
            total = audit.total_images,
            publishable = audit.publishable.len(),
            local_only = audit.local_only.len(),
            rejected = audit.rejected.len()
        )
    );
    if !audit.unknown_dirs.is_empty() {
        println!(
            "{}",
            t!(
                "calibrate.sources_unknown_dirs",
                dirs = audit.unknown_dirs.join(", ")
            )
        );
    }
    if !audit.publishable.is_empty() {
        println!();
        println!(
            "{}",
            t!(
                "calibrate.sources_publishable_title",
                count = audit.publishable.len()
            )
        );
        for item in &audit.publishable {
            println!(
                "  - {}",
                t!(
                    "calibrate.sources_item",
                    path = item.relative_path,
                    license = item.license,
                    source = item.source
                )
            );
        }
    }
    if !audit.local_only.is_empty() {
        println!();
        println!(
            "{}",
            t!(
                "calibrate.sources_local_title",
                count = audit.local_only.len()
            )
        );
        for item in &audit.local_only {
            println!(
                "  - {}",
                t!(
                    "calibrate.sources_item",
                    path = item.relative_path,
                    license = item.license,
                    source = item.source
                )
            );
        }
    }
    if !audit.rejected.is_empty() {
        println!();
        println!(
            "{}",
            t!(
                "calibrate.sources_rejected_title",
                count = audit.rejected.len()
            )
        );
        for item in &audit.rejected {
            println!(
                "  - {}",
                t!(
                    "calibrate.sources_rejected_item",
                    path = item.relative_path,
                    reason = rejection_text(item.reason)
                )
            );
        }
    }
}

/// Loads `AnalyzeThresholds` from a JSON file. Missing fields keep their default; unknown ones are
/// an error.
pub fn load_thresholds(path: &Path) -> Result<AnalyzeThresholds> {
    let text = std::fs::read_to_string(path)
        .with_context(|| t!("calibrate.err_read_thresholds", path = path.display()))?;
    serde_json::from_str(&text).map_err(|e| {
        anyhow::anyhow!(t!(
            "calibrate.err_thresholds",
            path = path.display(),
            error = e
        ))
    })
}

fn problem_text(error: &LabelError) -> String {
    let line = error.line;
    match &error.problem {
        LabelProblem::MissingHeader => t!("calibrate.label.missing_header", line = line),
        LabelProblem::Columns => t!("calibrate.label.columns", line = line),
        LabelProblem::UnknownKind(kind) => t!(
            "calibrate.label.unknown_kind",
            line = line,
            kind = kind,
            valid = valid_kinds()
        ),
        LabelProblem::Duplicate(file) => t!("calibrate.label.duplicate", line = line, file = file),
        LabelProblem::OpenQuote => t!("calibrate.label.open_quote", line = line),
    }
}

/// The names a label accepts.
pub fn valid_kinds() -> String {
    ImageKind::LABELS
        .iter()
        .map(|k| k.as_str())
        .collect::<Vec<_>>()
        .join(", ")
}

/// Supported images directly inside `dir`, by file name, sorted.
fn image_names(dir: &Path) -> Result<Vec<String>> {
    let mut names: Vec<String> = std::fs::read_dir(dir)
        .with_context(|| t!("cut.err_read_dir", path = dir.display()))?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.is_file() && is_supported_input(p))
        .filter_map(|p| p.file_name().map(|n| n.to_string_lossy().into_owned()))
        .collect();
    names.sort();
    Ok(names)
}

pub fn run(
    dir: &Path,
    labels_path: &Path,
    thresholds: &AnalyzeThresholds,
    json: bool,
) -> Result<()> {
    if !dir.is_dir() {
        bail!(t!("calibrate.err_not_dir", path = dir.display()));
    }
    let text = std::fs::read_to_string(labels_path)
        .with_context(|| t!("calibrate.err_read_labels", path = labels_path.display()))?;
    let labels = parse_labels(&text).map_err(|errors| {
        anyhow::anyhow!(t!(
            "calibrate.err_labels",
            path = labels_path.display(),
            problems = errors
                .iter()
                .map(|e| format!("\n  - {}", problem_text(e)))
                .collect::<String>()
        ))
    })?;

    let on_disk = image_names(dir)?;
    let labeled: BTreeSet<&str> = labels.iter().map(|l| l.file.as_str()).collect();
    let unlabeled: Vec<&String> = on_disk
        .iter()
        .filter(|n| !labeled.contains(n.as_str()))
        .collect();
    let present: BTreeSet<&str> = on_disk.iter().map(String::as_str).collect();
    let missing: Vec<&str> = labels
        .iter()
        .map(|l| l.file.as_str())
        .filter(|f| !present.contains(f))
        .collect();

    let mut samples = Vec::new();
    for label in labels.iter().filter(|l| present.contains(l.file.as_str())) {
        let img = load_image(&dir.join(&label.file))?.to_rgba8();
        samples.push(Sample {
            file: label.file.clone(),
            expected: label.kind,
            analysis: analyze_with(&img, thresholds),
        });
    }
    let report = evaluate(&samples);

    if json {
        let value = serde_json::json!({
            "folder": dir.display().to_string(),
            "labels": labels_path.display().to_string(),
            "min_images_per_class": MIN_IMAGES_PER_CLASS,
            "report": report,
            "unlabeled": unlabeled,
            "missing": missing,
        });
        println!("{}", serde_json::to_string_pretty(&value)?);
    } else {
        print_report(dir, labels_path, &report, &unlabeled, &missing);
    }
    Ok(())
}

fn short(kind: ImageKind) -> &'static str {
    match kind {
        ImageKind::PixelArt => "pixel",
        ImageKind::LineArt => "line",
        ImageKind::Logo => "logo",
        ImageKind::FlatIllustration => "flat",
        ImageKind::Illustration => "illus",
        ImageKind::Photo => "photo",
        ImageKind::Uncertain => "uncrt",
    }
}

fn score(v: f64) -> String {
    format!("{v:+.2}")
}

fn print_miss(m: &Miss) {
    println!(
        "  - {}",
        t!(
            "calibrate.miss",
            file = m.file,
            expected = kind_label(m.expected),
            got = kind_label(m.got),
            confidence = format!("{:.0}", m.confidence * 100.0)
        )
    );
    println!(
        "      {}",
        t!(
            "calibrate.miss_scores",
            expected = kind_label(m.expected),
            expected_score = score(m.expected_score),
            best_score = score(m.best_score),
            gap = format!("{:.2}", m.gap)
        )
    );
    let s = &m.stats;
    println!(
        "      {}",
        t!(
            "calibrate.miss_stats",
            flat = format!("{:.1}", s.flat_block_ratio * 100.0),
            soft = format!("{:.1}", s.soft_gradient_ratio * 100.0),
            noise = format!("{:.1}", s.noise_level),
            blockiness = format!("{:.2}", s.jpeg_blockiness),
            edges = format!("{:.1}", s.edge_density * 100.0),
            colors = s.palette_colors
        )
    );
}

fn print_report(
    dir: &Path,
    labels: &Path,
    report: &CalibrationReport,
    unlabeled: &[&String],
    missing: &[&str],
) {
    println!(
        "{}",
        t!(
            "calibrate.title",
            folder = dir.display(),
            labels = labels.display(),
            total = report.total
        )
    );
    if report.total == 0 {
        println!("{}", t!("calibrate.nothing"));
    } else {
        println!(
            "{}",
            t!(
                "calibrate.accuracy",
                correct = report.correct,
                total = report.total,
                percent = format!("{:.1}", report.accuracy * 100.0),
                uncertain = report.uncertain
            )
        );
        println!();
        println!("{}", t!("calibrate.matrix_title"));
        let columns = matrix_columns();
        print!("  {:<18}", "");
        for c in &columns {
            print!("{:>7}", short(*c));
        }
        println!();
        for (row, kind) in ImageKind::LABELS.iter().enumerate() {
            print!("  {:<18}", kind.as_str());
            for count in &report.matrix[row] {
                print!("{count:>7}");
            }
            println!();
        }
        println!();
        println!(
            "{}",
            t!(
                "calibrate.per_class",
                list = report
                    .per_class
                    .iter()
                    .map(|(k, n)| format!("{}: {n}", k.as_str()))
                    .collect::<Vec<_>>()
                    .join(", ")
            )
        );
        if !report.provisional.is_empty() {
            println!(
                "{}",
                t!(
                    "calibrate.provisional",
                    min = MIN_IMAGES_PER_CLASS,
                    classes = report
                        .provisional
                        .iter()
                        .map(|k| k.as_str())
                        .collect::<Vec<_>>()
                        .join(", ")
                )
            );
        }
        println!();
        if report.misclassified.is_empty() {
            println!("{}", t!("calibrate.no_misses"));
        } else {
            println!(
                "{}",
                t!("calibrate.misses_title", count = report.misclassified.len())
            );
            for miss in &report.misclassified {
                print_miss(miss);
            }
        }
    }
    if !unlabeled.is_empty() {
        println!();
        println!(
            "{}",
            t!("calibrate.unlabeled_title", count = unlabeled.len())
        );
        for name in unlabeled {
            println!("  - {name}");
        }
    }
    if !missing.is_empty() {
        println!();
        println!("{}", t!("calibrate.missing_title", count = missing.len()));
        for name in missing {
            println!("  - {name}");
        }
    }
}

#[cfg(test)]
mod tests {
    use image::{Rgba, RgbaImage};

    use super::*;

    fn write_png(dir: &Path, name: &str) {
        RgbaImage::from_pixel(48, 48, Rgba([200, 30, 30, 255]))
            .save(dir.join(name))
            .unwrap();
    }

    #[test]
    fn scores_labeled_files_and_lists_the_rest_without_guessing() {
        let dir = tempfile::tempdir().unwrap();
        write_png(dir.path(), "a.png");
        write_png(dir.path(), "unlabeled.png");
        let labels = dir.path().join("labels.csv");
        std::fs::write(&labels, "file,kind\na.png,logo\ngone.png,photo\n").unwrap();
        run(dir.path(), &labels, &AnalyzeThresholds::default(), true).unwrap();
        run(dir.path(), &labels, &AnalyzeThresholds::default(), false).unwrap();
    }

    #[test]
    fn an_empty_template_is_accepted_and_scores_nothing() {
        let dir = tempfile::tempdir().unwrap();
        write_png(dir.path(), "a.png");
        let labels = dir.path().join("labels.csv");
        std::fs::write(&labels, "file,kind\n").unwrap();
        run(dir.path(), &labels, &AnalyzeThresholds::default(), false).unwrap();
    }

    #[test]
    fn bad_labels_are_all_reported() {
        let dir = tempfile::tempdir().unwrap();
        let labels = dir.path().join("labels.csv");
        std::fs::write(&labels, "file,kind\na.png,painting\nb.png\n").unwrap();
        let err = run(dir.path(), &labels, &AnalyzeThresholds::default(), false).unwrap_err();
        let text = err.to_string();
        assert!(text.contains("painting"), "{text}");
        assert!(text.contains("line 3"), "{text}");
    }

    #[test]
    fn thresholds_files_may_be_partial_but_not_misspelled() {
        let dir = tempfile::tempdir().unwrap();
        let ok = dir.path().join("ok.json");
        std::fs::write(&ok, r#"{ "uncertain_below": 0.7 }"#).unwrap();
        assert!((load_thresholds(&ok).unwrap().uncertain_below - 0.7).abs() < 1e-9);
        let bad = dir.path().join("bad.json");
        std::fs::write(&bad, r#"{ "uncertain_belw": 0.7 }"#).unwrap();
        assert!(load_thresholds(&bad).is_err());
    }

    #[test]
    fn check_sources_lists_publishable_and_rejects_unlicensed() {
        let dir = tempfile::tempdir().unwrap();
        let photo = dir.path().join("photo");
        std::fs::create_dir_all(&photo).unwrap();
        write_png(&photo, "a.png");
        write_png(&photo, "b.png");
        std::fs::write(
            photo.join("SOURCES.md"),
            "| file | source | license |\n| --- | --- | --- |\n| a.png | Wikimedia | CC0 |\n",
        )
        .unwrap();

        let err = run_command(CalibrateArgs {
            folder: dir.path().to_path_buf(),
            check_sources: true,
            publish_fixtures: None,
            json: false,
        })
        .unwrap_err();
        assert!(err.to_string().contains("1"));

        std::fs::write(
            photo.join("SOURCES.md"),
            "| file | source | license |\n| --- | --- | --- |\n| a.png | Wikimedia | CC0 |\n| b.png | Artist | CC-BY-4.0 |\n",
        )
        .unwrap();

        let dest = tempfile::tempdir().unwrap();
        run_command(CalibrateArgs {
            folder: dir.path().to_path_buf(),
            check_sources: false,
            publish_fixtures: Some(dest.path().to_path_buf()),
            json: false,
        })
        .unwrap();
        assert!(dest.path().join("photo/a.png").is_file());
        assert!(!dest.path().join("photo/b.png").exists());
        assert!(dest.path().join("LICENSES.md").is_file());
    }
}
