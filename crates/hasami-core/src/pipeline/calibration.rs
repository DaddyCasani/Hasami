//! Calibration of `analyze` against images a person has labeled.
//!
//! Pure data in, pure data out: reading a labels file, then scoring a list of verdicts against the
//! labels (accuracy, confusion matrix, the images that came out wrong and by how much). Loading
//! images and printing are the caller's business.
//!
//! Labels file format (`file,kind`, UTF-8, one image per line):
//!
//! ```text
//! file,kind
//! # lines starting with # and blank lines are ignored
//! first.png,logo
//! "name, with comma.jpg",photo
//! ```

use std::collections::BTreeMap;

use serde::Serialize;

use super::analyze::{Analysis, Candidate, ImageKind, ImageStats};

/// Fewer labeled images than this in a class and the thresholds for it are provisional.
pub const MIN_IMAGES_PER_CLASS: usize = 5;

/// A file and the class its owner says it is.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Label {
    pub file: String,
    pub kind: ImageKind,
}

/// What is wrong with a line of the labels file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LabelProblem {
    /// The first line is not `file,kind`.
    MissingHeader,
    /// The line does not have exactly two fields.
    Columns,
    /// The `kind` names no class (`uncertain` is a verdict, not a label).
    UnknownKind(String),
    /// The file is already labeled on an earlier line.
    Duplicate(String),
    /// A quote was opened and never closed.
    OpenQuote,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LabelError {
    /// 1-based line number in the file.
    pub line: usize,
    pub problem: LabelProblem,
}

/// Splits one CSV line into fields, honoring `"quoted, fields"` and `""` as an escaped quote.
fn split_fields(line: &str) -> Result<Vec<String>, LabelProblem> {
    let mut fields = Vec::new();
    let mut field = String::new();
    let mut quoted = false;
    let mut chars = line.chars().peekable();
    while let Some(c) = chars.next() {
        match (c, quoted) {
            ('"', true) if chars.peek() == Some(&'"') => {
                field.push('"');
                chars.next();
            }
            ('"', true) => quoted = false,
            ('"', false) if field.is_empty() => quoted = true,
            (',', false) => fields.push(std::mem::take(&mut field)),
            (c, _) => field.push(c),
        }
    }
    if quoted {
        return Err(LabelProblem::OpenQuote);
    }
    fields.push(field);
    Ok(fields.into_iter().map(|f| f.trim().to_owned()).collect())
}

/// Parses a labels file. Every problem is reported (with its line), not just the first one, so a
/// file can be fixed in one pass.
pub fn parse_labels(text: &str) -> Result<Vec<Label>, Vec<LabelError>> {
    let mut labels: Vec<Label> = Vec::new();
    let mut errors = Vec::new();
    let mut header_seen = false;
    for (index, raw) in text.trim_start_matches('\u{feff}').lines().enumerate() {
        let line = index + 1;
        let trimmed = raw.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let fields = match split_fields(trimmed) {
            Ok(f) => f,
            Err(problem) => {
                errors.push(LabelError { line, problem });
                continue;
            }
        };
        if !header_seen {
            header_seen = true;
            let is_header = fields.len() == 2
                && fields[0].eq_ignore_ascii_case("file")
                && fields[1].eq_ignore_ascii_case("kind");
            if !is_header {
                errors.push(LabelError {
                    line,
                    problem: LabelProblem::MissingHeader,
                });
            }
            continue;
        }
        let [file, kind] = fields.as_slice() else {
            errors.push(LabelError {
                line,
                problem: LabelProblem::Columns,
            });
            continue;
        };
        let Some(kind) = ImageKind::from_label(kind) else {
            errors.push(LabelError {
                line,
                problem: LabelProblem::UnknownKind(kind.clone()),
            });
            continue;
        };
        if file.is_empty() {
            errors.push(LabelError {
                line,
                problem: LabelProblem::Columns,
            });
            continue;
        }
        if labels.iter().any(|l| &l.file == file) {
            errors.push(LabelError {
                line,
                problem: LabelProblem::Duplicate(file.clone()),
            });
            continue;
        }
        labels.push(Label {
            file: file.clone(),
            kind,
        });
    }
    if errors.is_empty() {
        Ok(labels)
    } else {
        Err(errors)
    }
}

/// A labeled image together with what `analyze` said about it.
#[derive(Debug, Clone)]
pub struct Sample {
    pub file: String,
    pub expected: ImageKind,
    pub analysis: Analysis,
}

/// An image whose verdict is not its label.
#[derive(Debug, Clone, Serialize)]
pub struct Miss {
    pub file: String,
    pub expected: ImageKind,
    /// The verdict (may be `uncertain`).
    pub got: ImageKind,
    pub confidence: f64,
    /// Score of the labeled class.
    pub expected_score: f64,
    /// Score of the best class.
    pub best_score: f64,
    /// `best_score - expected_score`: how far the labeled class is from winning (0 when it was
    /// the best class but the verdict was `uncertain`).
    pub gap: f64,
    /// Every class with its score, best first.
    pub candidates: Vec<Candidate>,
    pub stats: ImageStats,
}

/// How a labeled set fared.
#[derive(Debug, Clone, Serialize)]
pub struct CalibrationReport {
    pub total: usize,
    /// Verdicts equal to the label. `uncertain` counts as wrong.
    pub correct: usize,
    pub accuracy: f64,
    /// Verdicts that were `uncertain`.
    pub uncertain: usize,
    /// Rows: the label, in [`ImageKind::LABELS`] order. Columns: the verdict, in the same order
    /// followed by `uncertain`.
    pub matrix: Vec<Vec<usize>>,
    /// Labeled images per class, in [`ImageKind::LABELS`] order.
    pub per_class: Vec<(ImageKind, usize)>,
    /// Classes with fewer than [`MIN_IMAGES_PER_CLASS`] labeled images (zero included).
    pub provisional: Vec<ImageKind>,
    pub misclassified: Vec<Miss>,
}

/// Columns of the confusion matrix: the labels, then `uncertain`.
pub fn matrix_columns() -> Vec<ImageKind> {
    ImageKind::LABELS
        .into_iter()
        .chain([ImageKind::Uncertain])
        .collect()
}

fn score_of(candidates: &[Candidate], kind: ImageKind) -> f64 {
    candidates
        .iter()
        .find(|c| c.kind == kind)
        .map_or(f64::NAN, |c| c.score)
}

/// Scores `samples` against their labels.
pub fn evaluate(samples: &[Sample]) -> CalibrationReport {
    let columns = matrix_columns();
    let mut matrix = vec![vec![0; columns.len()]; ImageKind::LABELS.len()];
    let mut counts: BTreeMap<usize, usize> = BTreeMap::new();
    let mut misclassified = Vec::new();
    let mut correct = 0;
    let mut uncertain = 0;
    for s in samples {
        let row = ImageKind::LABELS
            .iter()
            .position(|k| *k == s.expected)
            .expect("labels are always one of the six classes");
        let column = columns
            .iter()
            .position(|k| *k == s.analysis.kind)
            .expect("a verdict is always a class or uncertain");
        matrix[row][column] += 1;
        *counts.entry(row).or_default() += 1;
        uncertain += usize::from(s.analysis.kind == ImageKind::Uncertain);
        if s.analysis.kind == s.expected {
            correct += 1;
            continue;
        }
        let best_score = s.analysis.candidates.first().map_or(f64::NAN, |c| c.score);
        let expected_score = score_of(&s.analysis.candidates, s.expected);
        misclassified.push(Miss {
            file: s.file.clone(),
            expected: s.expected,
            got: s.analysis.kind,
            confidence: s.analysis.confidence,
            expected_score,
            best_score,
            gap: (best_score - expected_score).max(0.0),
            candidates: s.analysis.candidates.clone(),
            stats: s.analysis.stats.clone(),
        });
    }
    let per_class: Vec<(ImageKind, usize)> = ImageKind::LABELS
        .iter()
        .enumerate()
        .map(|(row, kind)| (*kind, counts.get(&row).copied().unwrap_or(0)))
        .collect();
    let provisional = per_class
        .iter()
        .filter(|(_, n)| *n < MIN_IMAGES_PER_CLASS)
        .map(|(k, _)| *k)
        .collect();
    CalibrationReport {
        total: samples.len(),
        correct,
        accuracy: if samples.is_empty() {
            0.0
        } else {
            correct as f64 / samples.len() as f64
        },
        uncertain,
        matrix,
        per_class,
        provisional,
        misclassified,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pipeline::analyze::analyze;

    #[test]
    fn parses_header_comments_quotes_and_aliases() {
        let text = "\u{feff}file,kind\n# a comment\n\nlogo.png, Logo \n\"a, b.jpg\",PHOTO\n\"say \"\"hi\"\".png\",pixel-art\nf.png,flat\n";
        let labels = parse_labels(text).unwrap();
        let got: Vec<(&str, ImageKind)> =
            labels.iter().map(|l| (l.file.as_str(), l.kind)).collect();
        assert_eq!(
            got,
            [
                ("logo.png", ImageKind::Logo),
                ("a, b.jpg", ImageKind::Photo),
                ("say \"hi\".png", ImageKind::PixelArt),
                ("f.png", ImageKind::FlatIllustration),
            ]
        );
    }

    #[test]
    fn an_empty_template_has_no_labels() {
        assert_eq!(parse_labels("file,kind\n# photo\n").unwrap(), []);
        assert_eq!(parse_labels("").unwrap(), []);
    }

    #[test]
    fn every_problem_is_reported_with_its_line() {
        let text = "name,class\na.png,photo\nb.png,painting\nc.png\na.png,logo\nd.png,uncertain\n\"e.png,photo\n";
        let errors = parse_labels(text).unwrap_err();
        let got: Vec<(usize, LabelProblem)> =
            errors.into_iter().map(|e| (e.line, e.problem)).collect();
        assert_eq!(
            got,
            [
                (1, LabelProblem::MissingHeader),
                (3, LabelProblem::UnknownKind("painting".into())),
                (4, LabelProblem::Columns),
                (5, LabelProblem::Duplicate("a.png".into())),
                (6, LabelProblem::UnknownKind("uncertain".into())),
                (7, LabelProblem::OpenQuote),
            ]
        );
    }

    fn sample(file: &str, expected: ImageKind, img: &image::RgbaImage) -> Sample {
        Sample {
            file: file.into(),
            expected,
            analysis: analyze(img),
        }
    }

    #[test]
    fn matrix_accuracy_and_misses_add_up() {
        let flat = image::RgbaImage::from_pixel(64, 64, image::Rgba([9, 9, 9, 255]));
        let samples = [
            sample("a", ImageKind::Logo, &flat),
            sample("b", ImageKind::Photo, &flat),
        ];
        let got = samples[0].analysis.kind;
        let report = evaluate(&samples);
        assert_eq!(report.total, 2);
        // Both are the same picture: exactly one of the two labels can be right.
        assert_eq!(report.correct, 1);
        assert!((report.accuracy - 0.5).abs() < 1e-9);
        assert_eq!(report.matrix.iter().flatten().sum::<usize>(), 2);
        assert_eq!(report.misclassified.len(), 1);
        let miss = &report.misclassified[0];
        assert_eq!(miss.got, got);
        assert_ne!(miss.expected, miss.got);
        // Every class is below the minimum with two images.
        assert_eq!(report.provisional.len(), ImageKind::LABELS.len());
        assert_eq!(report.per_class.iter().map(|(_, n)| n).sum::<usize>(), 2);
    }

    #[test]
    fn an_empty_set_is_not_a_division_by_zero() {
        let report = evaluate(&[]);
        assert_eq!(report.total, 0);
        assert_eq!(report.accuracy, 0.0);
        assert!(report.misclassified.is_empty());
    }
}
