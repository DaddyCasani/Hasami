//! `hasami analyze <folder> --labels <csv>`: checks `analyze` against images a person has labeled.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use clap::Args;
use hasami_core::pipeline::analyze::{
    AnalyzeThresholds, ImageKind, analyze_with, compute_stats_with,
};
use hasami_core::pipeline::calibration::{
    CalibrationReport, CandidateDiscardReason, ClassSplitSummary, FolderCalibrationResult,
    LabelError, LabelProblem, MIN_CLASS_FOR_CALIBRATION, MIN_CLASS_FOR_RELIABLE_SPLIT,
    MIN_IMAGES_PER_CLASS, Miss, PreparedImage, RejectionReason, Sample, SourcesAuditReport,
    audit_calibration_sources, calibrate_prepared_dataset, evaluate, matrix_columns, parse_labels,
    publish_cc0_fixtures, scan_calibration_folder,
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

    /// JSON file with starting `AnalyzeThresholds` (missing fields keep their defaults).
    #[arg(long, value_name = "JSON")]
    pub thresholds: Option<PathBuf>,

    /// Save calibrated thresholds to this JSON file (nothing is written unless `--write` is given).
    #[arg(long, value_name = "JSON")]
    pub write: Option<PathBuf>,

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

    if args.check_sources {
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
        return Ok(());
    }

    let initial = match &args.thresholds {
        Some(path) => load_thresholds(path)?,
        None => AnalyzeThresholds::default(),
    };
    let scanned = scan_calibration_folder(&args.folder)?;
    let mut prepared = Vec::with_capacity(scanned.entries.len());
    for entry in scanned.entries {
        let img = load_image(&entry.path)?.to_rgba8();
        let stats = compute_stats_with(&img, &initial);
        prepared.push(PreparedImage {
            relative_path: entry.relative_path,
            sha256: entry.sha256,
            expected: entry.kind,
            image: img,
            stats,
        });
    }

    let result = calibrate_prepared_dataset(&prepared, &initial);

    if let Some(write_path) = &args.write {
        if let Some(parent) = write_path.parent().filter(|p| !p.as_os_str().is_empty()) {
            std::fs::create_dir_all(parent).with_context(|| {
                t!(
                    "calibrate.err_write_thresholds",
                    path = write_path.display()
                )
            })?;
        }
        let body = serde_json::to_string_pretty(&result.thresholds_after)?;
        std::fs::write(write_path, body).with_context(|| {
            t!(
                "calibrate.err_write_thresholds",
                path = write_path.display()
            )
        })?;
    }

    if args.json {
        let value = serde_json::json!({
            "folder": args.folder.display().to_string(),
            "total": prepared.len(),
            "unknown_dirs": scanned.unknown_dirs,
            "result": result,
            "written_to": args.write.as_ref().map(|p| p.display().to_string()),
        });
        println!("{}", serde_json::to_string_pretty(&value)?);
    } else {
        print_folder_calibration(
            &args.folder,
            prepared.len(),
            &scanned.unknown_dirs,
            &result,
            args.write.as_deref(),
        );
    }

    Ok(())
}

fn split_status_label(row: &ClassSplitSummary) -> String {
    if row.total == 0 {
        t!("calibrate.status_absent")
    } else if row.skipped_calibration {
        t!(
            "calibrate.status_skipped_unreliable",
            min_calibrate = MIN_CLASS_FOR_CALIBRATION,
            min_reliable = MIN_CLASS_FOR_RELIABLE_SPLIT
        )
    } else if row.unreliable_split {
        t!(
            "calibrate.status_unreliable",
            min_reliable = MIN_CLASS_FOR_RELIABLE_SPLIT
        )
    } else {
        t!("calibrate.status_ok")
    }
}

fn fmt_opt_pct(v: Option<f64>) -> String {
    match v {
        Some(x) => format!("{:.1} %", x * 100.0),
        None => t!("calibrate.na"),
    }
}

fn print_confusion_matrix(report: &CalibrationReport) {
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
}

fn print_folder_calibration(
    folder: &Path,
    total: usize,
    unknown_dirs: &[String],
    res: &FolderCalibrationResult,
    wrote_path: Option<&Path>,
) {
    println!(
        "{}",
        t!(
            "calibrate.run_title",
            folder = folder.display(),
            total = total
        )
    );
    if !unknown_dirs.is_empty() {
        println!(
            "{}",
            t!(
                "calibrate.sources_unknown_dirs",
                dirs = unknown_dirs.join(", ")
            )
        );
    }
    println!();
    println!("{}", t!("calibrate.split_title"));
    for row in &res.split_summary {
        println!(
            "  - {}",
            t!(
                "calibrate.split_row",
                class = row.kind.as_str(),
                total = row.total,
                train = row.train,
                test = row.test,
                status = split_status_label(row)
            )
        );
    }

    println!();
    if res.optimization_skipped {
        println!(
            "{}",
            t!(
                "calibrate.warn_opt_skipped",
                min = MIN_CLASS_FOR_CALIBRATION
            )
        );
    } else {
        println!(
            "{}",
            t!(
                "calibrate.cost_line",
                formula = res.cost_formula,
                before = format!("{:.4}", res.train_cost_before),
                after = format!("{:.4}", res.train_cost_after)
            )
        );
    }

    if res.threshold_changes.is_empty() {
        println!("{}", t!("calibrate.diff_none"));
    } else {
        println!();
        println!("{}", t!("calibrate.diff_title"));
        for ch in &res.threshold_changes {
            println!(
                "  - {}",
                t!(
                    "calibrate.diff_item",
                    field = ch.field,
                    before = format!("{:.4}", ch.before),
                    after = format!("{:.4}", ch.after)
                )
            );
        }
    }

    println!();
    println!(
        "{}",
        t!("calibrate.test_section", total = res.test_report.total)
    );
    if res.test_report.total == 0 {
        println!("{}", t!("calibrate.nothing"));
    } else {
        println!(
            "{}",
            t!(
                "calibrate.test_accuracy",
                correct = res.test_report.correct,
                total = res.test_report.total,
                percent = format!("{:.1}", res.test_report.accuracy * 100.0),
                baseline = format!("{:.1}", res.test_baseline_accuracy * 100.0),
                uncertain = res.test_report.uncertain
            )
        );

        println!();
        println!("{}", t!("calibrate.pr_title"));
        println!(
            "  {:<18} {:>6} {:>6} {:>10} {:>10}",
            t!("calibrate.pr_header_class"),
            t!("calibrate.pr_header_support"),
            t!("calibrate.pr_header_pred"),
            t!("calibrate.pr_header_precision"),
            t!("calibrate.pr_header_recall")
        );
        for row in &res.per_class_test {
            println!(
                "  {:<18} {:>6} {:>6} {:>10} {:>10}",
                row.kind.as_str(),
                row.support,
                row.predicted,
                fmt_opt_pct(row.precision),
                fmt_opt_pct(row.recall)
            );
        }

        println!();
        print_confusion_matrix(&res.test_report);

        println!();
        if res.test_report.misclassified.is_empty() {
            println!("{}", t!("calibrate.no_misses"));
        } else {
            println!(
                "{}",
                t!(
                    "calibrate.misses_title",
                    count = res.test_report.misclassified.len()
                )
            );
            for miss in &res.test_report.misclassified {
                print_miss(miss);
            }
        }

        println!();
        println!(
            "{}",
            t!(
                "calibrate.robustness_title",
                baseline = format!("{:.1}", res.test_report.accuracy * 100.0)
            )
        );
        for row in &res.robustness {
            println!(
                "  - {}",
                t!(
                    "calibrate.robustness_row",
                    variant = row.variant,
                    correct = row.correct,
                    total = row.total,
                    percent = format!("{:.1}", row.accuracy * 100.0),
                    drop = format!("{:+.1}", row.drop_pp)
                )
            );
        }
    }

    if !res.separation_table.is_empty() {
        println!();
        println!("{}", t!("calibrate.sep_title"));
        println!(
            "  {:<23} {:<24} {:<16} {:>7} {:<10}",
            t!("calibrate.sep_header_measure"),
            t!("calibrate.sep_header_pair"),
            t!("calibrate.sep_header_means"),
            t!("calibrate.sep_header_margin"),
            t!("calibrate.sep_header_status")
        );
        for row in &res.separation_table {
            let means = format!("{:.2} / {:.2}", row.class_low_mean, row.class_high_mean);
            let status = if row.separates {
                t!("calibrate.sep_yes")
            } else {
                t!("calibrate.sep_no")
            };
            println!(
                "  {:<23} {:<24} {:<16} {:>+7.2} {:<10}",
                row.measure, row.best_pair, means, row.margin, status
            );
        }
    }

    if !res.candidate_features.is_empty() {
        println!();
        println!("{}", t!("calibrate.cand_title"));
        for c in &res.candidate_features {
            if c.kept {
                let thr = c
                    .threshold_on_train
                    .map_or_else(|| t!("calibrate.na"), |v| format!("{v:.3}"));
                println!(
                    "  - {}",
                    t!(
                        "calibrate.cand_kept",
                        measure = c.measure,
                        test_delta = format!("{:+.1}", c.test_accuracy_delta_pp),
                        train_delta = format!("{:+.1}", c.train_accuracy_delta_pp),
                        thr = thr
                    )
                );
            } else {
                let reason = match c.discard_reason {
                    Some(CandidateDiscardReason::InsufficientTestSamples) | None => {
                        t!("calibrate.cand_reason_insufficient")
                    }
                    Some(CandidateDiscardReason::NoTestImprovement) => {
                        t!("calibrate.cand_reason_no_gain")
                    }
                    Some(CandidateDiscardReason::DegradedTestAccuracy) => {
                        t!("calibrate.cand_reason_degraded")
                    }
                };
                println!(
                    "  - {}",
                    t!(
                        "calibrate.cand_discarded",
                        measure = c.measure,
                        reason = reason,
                        test_delta = format!("{:+.1}", c.test_accuracy_delta_pp),
                        train_delta = format!("{:+.1}", c.train_accuracy_delta_pp)
                    )
                );
            }
        }
    }

    if let Some(path) = wrote_path {
        println!();
        println!(
            "{}",
            t!("calibrate.wrote_thresholds", path = path.display())
        );
    }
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
            thresholds: None,
            write: None,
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
            thresholds: None,
            write: None,
            check_sources: false,
            publish_fixtures: Some(dest.path().to_path_buf()),
            json: false,
        })
        .unwrap();
        assert!(dest.path().join("photo/a.png").is_file());
        assert!(!dest.path().join("photo/b.png").exists());
        assert!(dest.path().join("LICENSES.md").is_file());
    }

    #[test]
    fn calibrate_runs_70_30_split_and_only_writes_thresholds_with_write_flag() {
        let dir = tempfile::tempdir().unwrap();
        let logo = dir.path().join("logo");
        let photo = dir.path().join("photo");
        std::fs::create_dir_all(&logo).unwrap();
        std::fs::create_dir_all(&photo).unwrap();

        for i in 0..8 {
            let mut img = RgbaImage::from_pixel(64, 64, Rgba([255, 255, 255, 255]));
            for y in 16..48 {
                for x in (10 + i)..(40 + i) {
                    img.put_pixel(x, y, Rgba([220, 40, 40, 255]));
                }
            }
            img.save(logo.join(format!("l{i}.png"))).unwrap();

            let mut s: u64 = 100 + u64::from(i);
            let pic = RgbaImage::from_fn(64, 64, |x, y| {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                let n = ((s & 0xff) as i32 % 25) - 12;
                Rgba([
                    ((x * 3) as i32 + n).clamp(0, 255) as u8,
                    ((y * 3) as i32 + n).clamp(0, 255) as u8,
                    (((x + y) * 2) as i32 + n).clamp(0, 255) as u8,
                    255,
                ])
            });
            pic.save(photo.join(format!("p{i}.png"))).unwrap();
        }

        let start = dir.path().join("start.json");
        std::fs::write(&start, r#"{ "logo_max_palette": 1 }"#).unwrap();

        // Dry run without --write must succeed without writing any file.
        let out_file = dir.path().join("tuned.json");
        run_command(CalibrateArgs {
            folder: dir.path().to_path_buf(),
            thresholds: Some(start.clone()),
            write: None,
            check_sources: false,
            publish_fixtures: None,
            json: true,
        })
        .unwrap();
        assert!(!out_file.exists());

        // With --write, tuned thresholds are written and loadable back with load_thresholds.
        run_command(CalibrateArgs {
            folder: dir.path().to_path_buf(),
            thresholds: Some(start),
            write: Some(out_file.clone()),
            check_sources: false,
            publish_fixtures: None,
            json: false,
        })
        .unwrap();
        let tuned = load_thresholds(&out_file).unwrap();
        assert!(tuned.logo_max_palette >= 2);
    }
}
