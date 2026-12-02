//! `hasami analyze <folder> --labels <csv>`: checks `analyze` against images a person has labeled.

use std::collections::BTreeSet;
use std::path::Path;

use anyhow::{Context, Result, bail};
use hasami_core::pipeline::analyze::{AnalyzeThresholds, ImageKind, analyze_with};
use hasami_core::pipeline::calibration::{
    CalibrationReport, LabelError, LabelProblem, MIN_IMAGES_PER_CLASS, Miss, Sample, evaluate,
    matrix_columns, parse_labels,
};

use crate::analyze_cmd::kind_label;
use crate::i18n::t;
use crate::{is_supported_input, load_image};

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
}
