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
use std::io;
use std::path::{Path, PathBuf};

use image::{DynamicImage, RgbaImage};
use serde::Serialize;
use sha2::{Digest, Sha256};

use super::analyze::{
    Analysis, AnalyzeThresholds, BLOCK, Candidate, ImageKind, ImageStats, VISIBLE_ALPHA,
    classify_with, compute_stats_with,
};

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

// ---------------------------------------------------------------------------------------
// Folder-based dataset (`<root>/<class>/`) and `SOURCES.md` license audit
// ---------------------------------------------------------------------------------------

/// Canonical calibration folder names matching each class.
pub const CALIBRATION_CLASS_DIRS: [(&str, ImageKind); 6] = [
    ("logo", ImageKind::Logo),
    ("flat", ImageKind::FlatIllustration),
    ("lineart", ImageKind::LineArt),
    ("pixelart", ImageKind::PixelArt),
    ("illustration", ImageKind::Illustration),
    ("photo", ImageKind::Photo),
];

const SUPPORTED_IMAGE_EXTS: [&str; 4] = ["jpg", "jpeg", "png", "webp"];
const SOURCES_FILENAME: &str = "SOURCES.md";
const LICENSES_FILENAME: &str = "LICENSES.md";

/// Computes lowercase hex SHA-256 digest for `path`.
pub fn sha256_file(path: &Path) -> io::Result<String> {
    let bytes = std::fs::read(path)?;
    Ok(sha256_bytes(&bytes))
}

/// Computes lowercase hex SHA-256 digest for an in-memory buffer.
pub fn sha256_bytes(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    let mut hex = String::with_capacity(digest.len() * 2);
    for byte in digest {
        use std::fmt::Write as _;
        let _ = write!(&mut hex, "{byte:02x}");
    }
    hex
}

fn is_supported_image_file(path: &Path) -> bool {
    path.is_file()
        && path
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| SUPPORTED_IMAGE_EXTS.contains(&e.to_ascii_lowercase().as_str()))
}

/// One labeled image discovered under `<root>/<class>/`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct CalibrationDatasetEntry {
    pub class_dir: String,
    pub file: String,
    /// Relative path from the dataset root (`<class_dir>/<file>`).
    pub relative_path: String,
    pub path: PathBuf,
    pub kind: ImageKind,
    /// Content SHA-256 hex digest (used for deterministic hashing / splits).
    pub sha256: String,
}

/// Result of scanning a `<root>/<class>/` calibration directory.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct ScannedDataset {
    pub entries: Vec<CalibrationDatasetEntry>,
    pub unknown_dirs: Vec<String>,
}

/// Scans `<root>/<class>/` subdirectories (`logo`, `flat`, `lineart`, `pixelart`,
/// `illustration`, `photo`, plus existing aliases via [`ImageKind::from_label`]) without any CSV.
pub fn scan_calibration_folder(root: &Path) -> io::Result<ScannedDataset> {
    if !root.is_dir() {
        return Err(io::Error::new(
            io::ErrorKind::NotFound,
            format!("calibration folder does not exist: {}", root.display()),
        ));
    }

    let mut subdirs: Vec<PathBuf> = std::fs::read_dir(root)?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.is_dir())
        .filter(|p| {
            p.file_name()
                .and_then(|n| n.to_str())
                .is_none_or(|n| !n.starts_with('.'))
        })
        .collect();
    subdirs.sort();

    let mut entries = Vec::new();
    let mut unknown_dirs = Vec::new();

    for dir in subdirs {
        let Some(dir_name) = dir.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        let Some(kind) = ImageKind::from_label(dir_name) else {
            unknown_dirs.push(dir_name.to_owned());
            continue;
        };

        let mut files: Vec<PathBuf> = std::fs::read_dir(&dir)?
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| is_supported_image_file(p))
            .collect();
        files.sort();

        for path in files {
            let Some(file) = path.file_name().and_then(|n| n.to_str()) else {
                continue;
            };
            if file.starts_with('.') {
                continue;
            }
            let sha256 = sha256_file(&path)?;
            entries.push(CalibrationDatasetEntry {
                class_dir: dir_name.to_owned(),
                file: file.to_owned(),
                relative_path: format!("{dir_name}/{file}"),
                path,
                kind,
                sha256,
            });
        }
    }

    entries.sort_by(|a, b| a.relative_path.cmp(&b.relative_path));
    Ok(ScannedDataset {
        entries,
        unknown_dirs,
    })
}

/// How an image's declared license behaves under the repository image policy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum LicensePolicy {
    /// Explicitly CC0 or public domain: safe to copy into `tests/fixtures/real/`.
    Publishable,
    /// Explicitly declared non-CC0/PD license: keep strictly local.
    LocalOnly,
    /// Missing or placeholder (`TODO`, `unknown`, empty...): rejected by source audit.
    Undeclared,
}

/// Normalizes ASCII / accented characters enough to inspect license identifiers reliably.
fn normalize_license_text(raw: &str) -> String {
    raw.trim()
        .to_ascii_lowercase()
        .replace(['á', 'à'], "a")
        .replace(['é', 'è'], "e")
        .replace(['í', 'ì'], "i")
        .replace(['ó', 'ò'], "o")
        .replace(['ú', 'ù'], "u")
        .replace(['_', '/'], " ")
}

fn is_meaningful_field(raw: &str) -> bool {
    let norm = normalize_license_text(raw)
        .replace('-', " ")
        .trim()
        .to_owned();
    !norm.is_empty()
        && !matches!(
            norm.as_str(),
            "?" | "-"
                | "--"
                | "none"
                | "n a"
                | "na"
                | "tbd"
                | "todo"
                | "unknown"
                | "undeclared"
                | "pending"
                | "pendiente"
                | "sin declarar"
                | "desconocida"
                | "desconocido"
        )
}

/// Classifies a license string as publishable (CC0 / public domain), local-only, or undeclared.
pub fn classify_license(raw: &str) -> LicensePolicy {
    if !is_meaningful_field(raw) {
        return LicensePolicy::Undeclared;
    }
    let norm = normalize_license_text(raw);
    let compact = norm
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() { c } else { ' ' })
        .collect::<String>();
    let tokens: Vec<&str> = compact.split_whitespace().collect();
    let joined = tokens.join(" ");

    // Anything requiring attribution or imposing restrictions stays local.
    let restrictive = joined.contains("cc by")
        || joined.contains("noncommercial")
        || joined.contains("all rights reserved")
        || joined.contains("todos los derechos")
        || joined.contains("fair use")
        || joined.contains("proprietary")
        || joined.contains("personal")
        || joined.contains("nc ")
        || joined.ends_with(" nc")
        || joined.contains(" sa ")
        || joined.ends_with(" sa");
    if restrictive {
        return LicensePolicy::LocalOnly;
    }

    let is_cc0 = tokens.contains(&"cc0")
        || joined.contains("cc0 1 0")
        || joined.contains("creative commons zero")
        || joined.contains("cc zero");
    let is_pd = tokens.contains(&"pd")
        || tokens.contains(&"pdm")
        || joined.contains("pdm 1 0")
        || joined.contains("public domain")
        || joined.contains("dominio publico");

    if is_cc0 || is_pd {
        LicensePolicy::Publishable
    } else {
        LicensePolicy::LocalOnly
    }
}

/// Parsed record from `SOURCES.md`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct SourceDeclaration {
    pub file: String,
    pub source: String,
    pub license: String,
    pub line: usize,
}

fn clean_md_cell(s: &str) -> String {
    let trimmed = s.trim();
    // Strip optional Markdown code ticks or `[text](url)` link wrapper around file/source cells.
    let unbackticked = trimmed
        .strip_prefix('`')
        .and_then(|r| r.strip_suffix('`'))
        .unwrap_or(trimmed)
        .trim();
    if let Some(rest) = unbackticked.strip_prefix('[')
        && let Some((label, _after)) = rest.split_once("](")
    {
        return label.trim().to_owned();
    }
    unbackticked.to_owned()
}

fn is_table_separator(line: &str) -> bool {
    let inner = line.trim().trim_matches('|').trim();
    !inner.is_empty()
        && inner
            .chars()
            .all(|c| matches!(c, '-' | ':' | '|' | ' ' | '\t'))
}

fn split_pipe_row(line: &str) -> Vec<String> {
    let trimmed = line.trim();
    let body = trimmed
        .strip_prefix('|')
        .unwrap_or(trimmed)
        .strip_suffix('|')
        .unwrap_or(trimmed);
    body.split('|').map(clean_md_cell).collect()
}

fn header_role(cell: &str) -> Option<&'static str> {
    match normalize_license_text(cell).as_str() {
        "file" | "archivo" | "filename" | "path" | "image" | "imagen" => Some("file"),
        "source" | "origen" | "url" | "origin" => Some("source"),
        "license" | "licencia" | "rights" => Some("license"),
        _ => None,
    }
}

/// Parses `SOURCES.md` content supporting Markdown tables (`| file | source | license |`) and
/// structured bullet lists (`- file: foo.jpg | source: ... | license: CC0`).
pub fn parse_sources_markdown(text: &str) -> (Vec<SourceDeclaration>, Vec<String>) {
    let mut out = Vec::new();
    let mut duplicates = Vec::new();
    let mut seen: std::collections::BTreeSet<String> = std::collections::BTreeSet::new();
    let mut table_cols: Option<(usize, Option<usize>, usize)> = None;

    for (idx, raw_line) in text.trim_start_matches('\u{feff}').lines().enumerate() {
        let line_no = idx + 1;
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with('#') || line.starts_with("<!--") {
            table_cols = None;
            continue;
        }

        if line.contains('|') && (line.starts_with('|') || table_cols.is_some()) {
            if is_table_separator(line) {
                continue;
            }
            let cells = split_pipe_row(line);
            if let (Some(f_idx), l_idx) = (
                cells.iter().position(|c| header_role(c) == Some("file")),
                cells.iter().position(|c| header_role(c) == Some("license")),
            ) && l_idx.is_some()
            {
                let s_idx = cells.iter().position(|c| header_role(c) == Some("source"));
                table_cols = Some((f_idx, s_idx, l_idx.unwrap()));
                continue;
            }
            if let Some((f_idx, s_idx, l_idx)) = table_cols {
                let file = cells.get(f_idx).cloned().unwrap_or_default();
                if file.is_empty() {
                    continue;
                }
                let source = s_idx
                    .and_then(|i| cells.get(i))
                    .cloned()
                    .unwrap_or_default();
                let license = cells.get(l_idx).cloned().unwrap_or_default();
                let key = file.replace('\\', "/");
                if !seen.insert(key.clone()) {
                    duplicates.push(key);
                    continue;
                }
                out.push(SourceDeclaration {
                    file,
                    source,
                    license,
                    line: line_no,
                });
                continue;
            }
        } else {
            table_cols = None;
        }

        // Key-value bullet syntax: `- foo.png | source: ... | license: ...`
        // or `- file: foo.png; source: ...; license: ...`
        if let Some(rest) = line
            .strip_prefix("- ")
            .or_else(|| line.strip_prefix("* "))
            .map(str::trim)
        {
            let parts: Vec<&str> = if rest.contains('|') {
                rest.split('|').collect()
            } else {
                rest.split(';').collect()
            };
            let (mut file, mut source, mut license) = (String::new(), String::new(), String::new());
            for (p_idx, part) in parts.iter().enumerate() {
                let p = part.trim();
                if let Some((k, v)) = p.split_once(':') {
                    match header_role(k) {
                        Some("file") => file = clean_md_cell(v),
                        Some("source") => source = clean_md_cell(v),
                        Some("license") => license = clean_md_cell(v),
                        None if p_idx == 0 => file = clean_md_cell(p),
                        _ => {
                            // E.g. `https://...` in source without explicit key after `source:`
                            if p_idx == 0 && !p.starts_with("http") {
                                file = clean_md_cell(k);
                            }
                        }
                    }
                } else if p_idx == 0 {
                    file = clean_md_cell(p);
                }
            }
            if !file.is_empty() {
                let key = file.replace('\\', "/");
                if !seen.insert(key.clone()) {
                    duplicates.push(key);
                    continue;
                }
                out.push(SourceDeclaration {
                    file,
                    source,
                    license,
                    line: line_no,
                });
            }
        }
    }

    (out, duplicates)
}

/// An image with verified license metadata.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct AuditedSourceFile {
    pub class_dir: String,
    pub file: String,
    pub relative_path: String,
    pub path: PathBuf,
    pub sha256: String,
    pub source: String,
    pub license: String,
}

/// Why an image was rejected during `SOURCES.md` auditing.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum RejectionReason {
    MissingFromSources,
    UndeclaredLicense,
    MissingSource,
    DuplicateEntry,
}

/// An image rejected by the license audit.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct RejectedSourceFile {
    pub relative_path: String,
    pub reason: RejectionReason,
}

/// Summary of auditing a calibration folder against `SOURCES.md` files.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct SourcesAuditReport {
    pub total_images: usize,
    pub publishable: Vec<AuditedSourceFile>,
    pub local_only: Vec<AuditedSourceFile>,
    pub rejected: Vec<RejectedSourceFile>,
    pub unknown_dirs: Vec<String>,
}

/// Audits every image in `<root>/<class>/` against `<root>/<class>/SOURCES.md` and `<root>/SOURCES.md`.
pub fn audit_calibration_sources(root: &Path) -> io::Result<SourcesAuditReport> {
    let scanned = scan_calibration_folder(root)?;

    let mut global_decls: BTreeMap<String, SourceDeclaration> = BTreeMap::new();
    let mut duplicate_keys: std::collections::BTreeSet<String> = std::collections::BTreeSet::new();

    let root_sources = root.join(SOURCES_FILENAME);
    if root_sources.is_file() {
        let text = std::fs::read_to_string(&root_sources)?;
        let (decls, dups) = parse_sources_markdown(&text);
        for d in dups {
            duplicate_keys.insert(d);
        }
        for d in decls {
            global_decls.insert(d.file.replace('\\', "/"), d);
        }
    }

    let mut class_decls: BTreeMap<String, BTreeMap<String, SourceDeclaration>> = BTreeMap::new();
    for entry in &scanned.entries {
        if class_decls.contains_key(&entry.class_dir) {
            continue;
        }
        let class_sources = root.join(&entry.class_dir).join(SOURCES_FILENAME);
        let mut map = BTreeMap::new();
        if class_sources.is_file() {
            let text = std::fs::read_to_string(&class_sources)?;
            let (decls, dups) = parse_sources_markdown(&text);
            for d in dups {
                duplicate_keys.insert(format!("{}/{}", entry.class_dir, d));
            }
            for d in decls {
                map.insert(d.file.replace('\\', "/"), d);
            }
        }
        class_decls.insert(entry.class_dir.clone(), map);
    }

    let mut publishable = Vec::new();
    let mut local_only = Vec::new();
    let mut rejected = Vec::new();

    for entry in &scanned.entries {
        if duplicate_keys.contains(&entry.relative_path) || duplicate_keys.contains(&entry.file) {
            rejected.push(RejectedSourceFile {
                relative_path: entry.relative_path.clone(),
                reason: RejectionReason::DuplicateEntry,
            });
            continue;
        }
        let decl = class_decls
            .get(&entry.class_dir)
            .and_then(|m| m.get(&entry.file).or_else(|| m.get(&entry.relative_path)))
            .or_else(|| {
                global_decls
                    .get(&entry.relative_path)
                    .or_else(|| global_decls.get(&entry.file))
            });

        let Some(decl) = decl else {
            rejected.push(RejectedSourceFile {
                relative_path: entry.relative_path.clone(),
                reason: RejectionReason::MissingFromSources,
            });
            continue;
        };

        match classify_license(&decl.license) {
            LicensePolicy::Undeclared => rejected.push(RejectedSourceFile {
                relative_path: entry.relative_path.clone(),
                reason: RejectionReason::UndeclaredLicense,
            }),
            LicensePolicy::LocalOnly => local_only.push(AuditedSourceFile {
                class_dir: entry.class_dir.clone(),
                file: entry.file.clone(),
                relative_path: entry.relative_path.clone(),
                path: entry.path.clone(),
                sha256: entry.sha256.clone(),
                source: decl.source.clone(),
                license: decl.license.clone(),
            }),
            LicensePolicy::Publishable => {
                if !is_meaningful_field(&decl.source) {
                    rejected.push(RejectedSourceFile {
                        relative_path: entry.relative_path.clone(),
                        reason: RejectionReason::MissingSource,
                    });
                } else {
                    publishable.push(AuditedSourceFile {
                        class_dir: entry.class_dir.clone(),
                        file: entry.file.clone(),
                        relative_path: entry.relative_path.clone(),
                        path: entry.path.clone(),
                        sha256: entry.sha256.clone(),
                        source: decl.source.clone(),
                        license: decl.license.clone(),
                    });
                }
            }
        }
    }

    Ok(SourcesAuditReport {
        total_images: scanned.entries.len(),
        publishable,
        local_only,
        rejected,
        unknown_dirs: scanned.unknown_dirs,
    })
}

/// Summary of copying verified CC0 / public-domain fixtures into `dest`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct PublishFixturesReport {
    pub copied: usize,
    pub licenses_file: PathBuf,
    pub files: Vec<String>,
}

/// Copies ONLY files verified as CC0 / public domain into `<dest>/<class>/<file>` and generates
/// `<dest>/LICENSES.md`. Fails cleanly if any image in `root` lacks a declared license or source.
pub fn publish_cc0_fixtures(root: &Path, dest: &Path) -> io::Result<PublishFixturesReport> {
    let audit = audit_calibration_sources(root)?;
    if !audit.rejected.is_empty() {
        let names: Vec<String> = audit
            .rejected
            .iter()
            .map(|r| format!("{} ({:?})", r.relative_path, r.reason))
            .collect();
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "refusing to publish fixtures while files lack declared license metadata: {}",
                names.join(", ")
            ),
        ));
    }

    std::fs::create_dir_all(dest)?;
    let mut copied_files = Vec::new();
    let mut doc = String::from(
        "# Real Fixture Licenses (CC0 / Public Domain Only)\n\n\
         All third-party test images copied here were verified as CC0 or Public Domain.\n\n\
         | File | Source | License | SHA-256 |\n\
         | --- | --- | --- | --- |\n",
    );

    for item in &audit.publishable {
        let class_dest = dest.join(&item.class_dir);
        std::fs::create_dir_all(&class_dest)?;
        let out_path = class_dest.join(&item.file);
        std::fs::copy(&item.path, &out_path)?;
        copied_files.push(item.relative_path.clone());
        use std::fmt::Write as _;
        let _ = writeln!(
            &mut doc,
            "| `{}` | {} | {} | `{}` |",
            item.relative_path, item.source, item.license, item.sha256
        );
    }

    let licenses_file = dest.join(LICENSES_FILENAME);
    std::fs::write(&licenses_file, doc)?;
    Ok(PublishFixturesReport {
        copied: copied_files.len(),
        licenses_file,
        files: copied_files,
    })
}

// ---------------------------------------------------------------------------------------
// Deterministic 70/30 split, coordinate search calibration, metrics & test robustness
// ---------------------------------------------------------------------------------------

/// Minimum labeled images required in a class before calibrating its thresholds.
pub const MIN_CLASS_FOR_CALIBRATION: usize = 5;
/// Below this count per class, the 70/30 split is flagged as unreliable.
pub const MIN_CLASS_FOR_RELIABLE_SPLIT: usize = 8;

/// Cost function parameters documented in `docs/ANALYZE.md`:
/// `cost = error_rate + HINGE_W * mean(max(0, MARGIN_TARGET - margin)) - MARGIN_W * mean(margin) + DRIFT_W * drift`
pub const CALIBRATION_MARGIN_TARGET: f64 = 0.25;
pub const CALIBRATION_HINGE_WEIGHT: f64 = 0.25;
pub const CALIBRATION_MARGIN_WEIGHT: f64 = 0.05;
pub const CALIBRATION_DRIFT_WEIGHT: f64 = 0.001;

/// Per-class counts in the deterministic 70% train / 30% test split.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct ClassSplitSummary {
    pub kind: ImageKind,
    pub total: usize,
    pub train: usize,
    pub test: usize,
    /// `true` when `total < MIN_CLASS_FOR_CALIBRATION` (`< 5`): thresholds for this class stay frozen.
    pub skipped_calibration: bool,
    /// `true` when `0 < total < MIN_CLASS_FOR_RELIABLE_SPLIT` (`< 8`): 70/30 split is too small.
    pub unreliable_split: bool,
    /// `true` when this class participated in optimization (`total >= 5` and overall >= 2 classes).
    pub calibrated: bool,
}

/// Stratified per-class split keyed deterministically by content SHA-256.
#[derive(Debug, Clone)]
pub struct StratifiedSplit<T> {
    pub train: Vec<T>,
    pub test: Vec<T>,
    pub summary: Vec<ClassSplitSummary>,
    pub calibrated_classes: Vec<ImageKind>,
}

/// Splits items deterministically 70% train / 30% test per class after sorting by
/// `(sha256, relative_path)`.
///
/// For `n == 0`: `0 / 0`. For `n == 1`: `1 train / 0 test`. For `n >= 2`:
/// `test = round(n * 0.30).clamp(1, n - 1)`, `train = n - test`.
pub fn split_dataset_deterministic<T: Clone>(
    items: &[T],
    kind_of: impl Fn(&T) -> ImageKind,
    sha256_of: impl Fn(&T) -> &str,
    path_of: impl Fn(&T) -> &str,
) -> StratifiedSplit<T> {
    let mut by_class: BTreeMap<ImageKind, Vec<&T>> = BTreeMap::new();
    for item in items {
        by_class.entry(kind_of(item)).or_default().push(item);
    }

    let eligible_count = ImageKind::LABELS
        .iter()
        .filter(|k| {
            by_class
                .get(k)
                .is_some_and(|v| v.len() >= MIN_CLASS_FOR_CALIBRATION)
        })
        .count();
    let can_optimize = eligible_count >= 2;

    let mut train = Vec::new();
    let mut test = Vec::new();
    let mut summary = Vec::new();
    let mut calibrated_classes = Vec::new();

    for kind in ImageKind::LABELS {
        let mut group = by_class.remove(&kind).unwrap_or_default();
        group.sort_by(|a, b| {
            sha256_of(a)
                .cmp(sha256_of(b))
                .then_with(|| path_of(a).cmp(path_of(b)))
        });
        let total = group.len();
        let test_n = match total {
            0 | 1 => 0,
            n => ((n as f64) * 0.30).round().clamp(1.0, (n - 1) as f64) as usize,
        };
        let train_n = total - test_n;
        for (idx, item) in group.into_iter().enumerate() {
            if idx < train_n {
                train.push((*item).clone());
            } else {
                test.push((*item).clone());
            }
        }
        let skipped = total < MIN_CLASS_FOR_CALIBRATION;
        let unreliable = total > 0 && total < MIN_CLASS_FOR_RELIABLE_SPLIT;
        let calibrated = can_optimize && !skipped;
        if calibrated {
            calibrated_classes.push(kind);
        }
        summary.push(ClassSplitSummary {
            kind,
            total,
            train: train_n,
            test: test_n,
            skipped_calibration: skipped,
            unreliable_split: unreliable,
            calibrated,
        });
    }

    StratifiedSplit {
        train,
        test,
        summary,
        calibrated_classes,
    }
}

/// Precision and recall for one class derived from a [`CalibrationReport`].
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct ClassPrecisionRecall {
    pub kind: ImageKind,
    pub support: usize,
    pub predicted: usize,
    pub true_positives: usize,
    pub precision: Option<f64>,
    pub recall: Option<f64>,
}

/// Computes precision and recall per class from `report.matrix`.
pub fn per_class_metrics(report: &CalibrationReport) -> Vec<ClassPrecisionRecall> {
    let n = ImageKind::LABELS.len();
    ImageKind::LABELS
        .iter()
        .enumerate()
        .map(|(idx, &kind)| {
            let tp = report.matrix[idx][idx];
            let support: usize = report.matrix[idx].iter().sum();
            let predicted: usize = (0..n).map(|r| report.matrix[r][idx]).sum();
            ClassPrecisionRecall {
                kind,
                support,
                predicted,
                true_positives: tp,
                precision: (predicted > 0).then(|| tp as f64 / predicted as f64),
                recall: (support > 0).then(|| tp as f64 / support as f64),
            }
        })
        .collect()
}

/// Precomputed stats for one labeled image in train or test.
#[derive(Debug, Clone)]
pub struct PreparedImage {
    pub relative_path: String,
    pub sha256: String,
    pub expected: ImageKind,
    pub image: RgbaImage,
    pub stats: ImageStats,
}

fn competing_best_score(candidates: &[Candidate], expected: ImageKind) -> f64 {
    candidates
        .iter()
        .filter(|c| c.kind != expected)
        .map(|c| c.score)
        .fold(f64::NEG_INFINITY, f64::max)
}

/// Evaluates [`AnalyzeThresholds`] on cached `ImageStats` using the documented cost function:
///
/// `cost = error_rate + HINGE_W * mean(max(0, MARGIN_TARGET - margin)) - MARGIN_W * mean(margin) + DRIFT_W * drift`
pub fn calibration_cost(
    samples: &[&PreparedImage],
    th: &AnalyzeThresholds,
    baseline: &AnalyzeThresholds,
) -> f64 {
    if samples.is_empty() {
        return 0.0;
    }
    let (mut errors, mut hinge_sum, mut margin_sum) = (0.0, 0.0, 0.0);
    for sample in samples {
        let analysis = classify_with(sample.stats.clone(), th);
        if analysis.kind != sample.expected {
            errors += 1.0;
        }
        let expected_score = score_of(&analysis.candidates, sample.expected);
        let competing = competing_best_score(&analysis.candidates, sample.expected);
        let signed_margin = if expected_score.is_finite() && competing.is_finite() {
            (expected_score - competing).clamp(-1.0, 1.0)
        } else if analysis.kind == sample.expected {
            1.0
        } else {
            -1.0
        };
        hinge_sum += (CALIBRATION_MARGIN_TARGET - signed_margin).max(0.0);
        margin_sum += signed_margin;
    }
    let n = samples.len() as f64;
    let err_rate = errors / n;
    let drift = normalized_threshold_drift(baseline, th);
    err_rate + CALIBRATION_HINGE_WEIGHT * (hinge_sum / n)
        - CALIBRATION_MARGIN_WEIGHT * (margin_sum / n)
        + CALIBRATION_DRIFT_WEIGHT * drift
}

/// L1 parameter drift normalized across tunable fields so ties keep baseline thresholds.
fn normalized_threshold_drift(a: &AnalyzeThresholds, b: &AnalyzeThresholds) -> f64 {
    let pairs = [
        (a.photo_max_flat_blocks, b.photo_max_flat_blocks, 0.25),
        (a.photo_min_noise, b.photo_min_noise, 4.0),
        (a.photo_min_soft_gradient, b.photo_min_soft_gradient, 1.0),
        (a.photo_min_edge_density, b.photo_min_edge_density, 1.0),
        (a.jpeg_blockiness_min, b.jpeg_blockiness_min, 1.0),
        (a.evidence_weight_flat, b.evidence_weight_flat, 4.0),
        (a.evidence_weight_noise, b.evidence_weight_noise, 4.0),
        (a.evidence_weight_soft, b.evidence_weight_soft, 4.0),
        (a.photo_min_smooth_blocks, b.photo_min_smooth_blocks, 0.5),
        (a.photo_min_entropy, b.photo_min_entropy, 10.0),
        (a.noisy_sigma, b.noisy_sigma, 5.0),
        (
            f64::from(a.logo_max_palette),
            f64::from(b.logo_max_palette),
            32.0,
        ),
        (a.logo_min_flat_blocks, b.logo_min_flat_blocks, 1.0),
        (a.logo_min_dominant, b.logo_min_dominant, 1.0),
        (a.logo_min_transparent, b.logo_min_transparent, 1.0),
        (
            f64::from(a.flat_max_palette),
            f64::from(b.flat_max_palette),
            128.0,
        ),
        (a.flat_min_flat_blocks, b.flat_min_flat_blocks, 1.0),
        (a.line_min_two_tone, b.line_min_two_tone, 1.0),
        (a.line_max_ink, b.line_max_ink, 1.0),
        (a.line_min_ink, b.line_min_ink, 0.1),
        (a.line_min_stroke_px, b.line_min_stroke_px, 10.0),
        (a.line_max_stroke_rel, b.line_max_stroke_rel, 0.05),
        (a.pixel_min_block_change, b.pixel_min_block_change, 0.5),
        (
            f64::from(a.pixel_max_exact_colors),
            f64::from(b.pixel_max_exact_colors),
            1024.0,
        ),
        (
            f64::from(a.native_pixel_max_side),
            f64::from(b.native_pixel_max_side),
            256.0,
        ),
        (
            f64::from(a.native_pixel_max_colors),
            f64::from(b.native_pixel_max_colors),
            128.0,
        ),
        (a.native_pixel_min_change, b.native_pixel_min_change, 0.5),
        (
            a.native_pixel_min_sharpness,
            b.native_pixel_min_sharpness,
            1.0,
        ),
        (a.clean_ambiguous_max_flat, b.clean_ambiguous_max_flat, 0.5),
        (a.clean_ambiguous_min_soft, b.clean_ambiguous_min_soft, 0.5),
        (a.uncertain_below, b.uncertain_below, 0.5),
    ];
    pairs
        .iter()
        .map(|(x, y, scale)| ((x - y) / scale).abs())
        .sum()
}

struct FloatParam {
    get: fn(&AnalyzeThresholds) -> f64,
    set: fn(&mut AnalyzeThresholds, f64),
    grid: &'static [f64],
}

fn search_float_param(
    best: &mut AnalyzeThresholds,
    best_cost: &mut f64,
    param: &FloatParam,
    train_samples: &[&PreparedImage],
    baseline: &AnalyzeThresholds,
) {
    let cur = (param.get)(best);
    let min_v = param.grid.iter().copied().fold(f64::INFINITY, f64::min);
    let max_v = param.grid.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let mut candidates: Vec<f64> = param.grid.to_vec();
    candidates.push(cur);
    for factor in [0.85, 0.92, 1.08, 1.15] {
        candidates.push((cur * factor).clamp(min_v, max_v));
    }
    let mut chosen = cur;
    for v in candidates {
        let rounded = (v * 10_000.0).round() / 10_000.0;
        let mut probe = best.clone();
        (param.set)(&mut probe, rounded);
        let cost = calibration_cost(train_samples, &probe, baseline);
        if cost + 1e-7 < *best_cost {
            *best_cost = cost;
            chosen = rounded;
        }
    }
    (param.set)(best, chosen);
}

fn search_u32_param(
    best: &mut AnalyzeThresholds,
    best_cost: &mut f64,
    get: fn(&AnalyzeThresholds) -> u32,
    set: fn(&mut AnalyzeThresholds, u32),
    grid: &[u32],
    train_samples: &[&PreparedImage],
    baseline: &AnalyzeThresholds,
) {
    let cur = get(best);
    let mut chosen = cur;
    for &v in grid.iter().chain(std::iter::once(&cur)) {
        let mut probe = best.clone();
        set(&mut probe, v);
        let cost = calibration_cost(train_samples, &probe, baseline);
        if cost + 1e-7 < *best_cost {
            *best_cost = cost;
            chosen = v;
        }
    }
    set(best, chosen);
}

/// Runs coordinate-descent optimization of [`AnalyzeThresholds`] strictly over `train` samples
/// belonging to `calibrated_classes`. Classes with fewer than 5 images keep their initial thresholds.
pub fn optimize_thresholds_on_train(
    train: &[PreparedImage],
    calibrated_classes: &[ImageKind],
    initial: &AnalyzeThresholds,
) -> AnalyzeThresholds {
    if calibrated_classes.len() < 2 {
        return initial.clone();
    }
    let samples: Vec<&PreparedImage> = train
        .iter()
        .filter(|s| calibrated_classes.contains(&s.expected))
        .collect();
    if samples.is_empty() {
        return initial.clone();
    }

    let has = |k: ImageKind| calibrated_classes.contains(&k);
    let mut float_params: Vec<FloatParam> = Vec::new();
    if has(ImageKind::PixelArt) {
        float_params.extend([
            FloatParam {
                get: |t| t.pixel_min_block_change,
                set: |t, v| t.pixel_min_block_change = v,
                grid: &[0.04, 0.06, 0.08, 0.10, 0.12, 0.15],
            },
            FloatParam {
                get: |t| t.native_pixel_min_change,
                set: |t, v| t.native_pixel_min_change = v,
                grid: &[0.08, 0.12, 0.15, 0.20, 0.25],
            },
            FloatParam {
                get: |t| t.native_pixel_min_sharpness,
                set: |t, v| t.native_pixel_min_sharpness = v,
                grid: &[0.75, 0.85, 0.90, 0.95],
            },
        ]);
    }
    if has(ImageKind::LineArt) {
        float_params.extend([
            FloatParam {
                get: |t| t.line_min_ink,
                set: |t, v| t.line_min_ink = v,
                grid: &[0.002, 0.005, 0.01, 0.02],
            },
            FloatParam {
                get: |t| t.line_max_ink,
                set: |t, v| t.line_max_ink = v,
                grid: &[0.20, 0.28, 0.35, 0.45, 0.55],
            },
            FloatParam {
                get: |t| t.line_min_two_tone,
                set: |t, v| t.line_min_two_tone = v,
                grid: &[0.80, 0.85, 0.90, 0.92, 0.95],
            },
            FloatParam {
                get: |t| t.line_min_stroke_px,
                set: |t, v| t.line_min_stroke_px = v,
                grid: &[2.5, 3.0, 4.0, 5.0, 6.0],
            },
            FloatParam {
                get: |t| t.line_max_stroke_rel,
                set: |t, v| t.line_max_stroke_rel = v,
                grid: &[0.004, 0.006, 0.010, 0.015],
            },
        ]);
    }
    if has(ImageKind::Logo) {
        float_params.extend([
            FloatParam {
                get: |t| t.logo_min_flat_blocks,
                set: |t, v| t.logo_min_flat_blocks = v,
                grid: &[0.35, 0.45, 0.50, 0.60, 0.70],
            },
            FloatParam {
                get: |t| t.logo_min_dominant,
                set: |t, v| t.logo_min_dominant = v,
                grid: &[0.25, 0.30, 0.35, 0.45, 0.55],
            },
            FloatParam {
                get: |t| t.logo_min_transparent,
                set: |t, v| t.logo_min_transparent = v,
                grid: &[0.10, 0.15, 0.20, 0.30],
            },
        ]);
    }
    if has(ImageKind::FlatIllustration) {
        float_params.push(FloatParam {
            get: |t| t.flat_min_flat_blocks,
            set: |t, v| t.flat_min_flat_blocks = v,
            grid: &[0.25, 0.35, 0.40, 0.50, 0.60],
        });
    }
    if has(ImageKind::Logo) || has(ImageKind::FlatIllustration) {
        float_params.extend([
            FloatParam {
                get: |t| t.photo_min_smooth_blocks,
                set: |t, v| t.photo_min_smooth_blocks = v,
                grid: &[0.12, 0.16, 0.20, 0.28, 0.35],
            },
            FloatParam {
                get: |t| t.photo_min_entropy,
                set: |t, v| t.photo_min_entropy = v,
                grid: &[5.5, 6.0, 6.5, 7.2, 8.0],
            },
            FloatParam {
                get: |t| t.noisy_sigma,
                set: |t, v| t.noisy_sigma = v,
                grid: &[1.5, 2.0, 2.5, 3.0, 3.5],
            },
        ]);
    }
    if has(ImageKind::Illustration) || has(ImageKind::Photo) {
        float_params.extend([
            FloatParam {
                get: |t| t.photo_max_flat_blocks,
                set: |t, v| t.photo_max_flat_blocks = v,
                grid: &[0.04, 0.07, 0.10, 0.14, 0.18, 0.22],
            },
            FloatParam {
                get: |t| t.photo_min_noise,
                set: |t, v| t.photo_min_noise = v,
                grid: &[1.0, 1.4, 1.8, 2.0, 2.5, 3.0, 3.5],
            },
            FloatParam {
                get: |t| t.photo_min_soft_gradient,
                set: |t, v| t.photo_min_soft_gradient = v,
                grid: &[0.35, 0.45, 0.52, 0.60, 0.68, 0.75],
            },
            FloatParam {
                get: |t| t.photo_min_edge_density,
                set: |t, v| t.photo_min_edge_density = v,
                grid: &[0.20, 0.28, 0.35, 0.45, 0.55],
            },
            FloatParam {
                get: |t| t.jpeg_blockiness_min,
                set: |t, v| t.jpeg_blockiness_min = v,
                grid: &[1.12, 1.20, 1.25, 1.35, 1.50],
            },
            FloatParam {
                get: |t| t.evidence_weight_flat,
                set: |t, v| t.evidence_weight_flat = v,
                grid: &[1.0, 1.5, 2.0, 3.0],
            },
            FloatParam {
                get: |t| t.evidence_weight_noise,
                set: |t, v| t.evidence_weight_noise = v,
                grid: &[0.5, 1.0, 1.5, 2.0],
            },
            FloatParam {
                get: |t| t.evidence_weight_soft,
                set: |t, v| t.evidence_weight_soft = v,
                grid: &[0.5, 1.0, 1.5, 2.0],
            },
            FloatParam {
                get: |t| t.clean_ambiguous_max_flat,
                set: |t, v| t.clean_ambiguous_max_flat = v,
                grid: &[0.12, 0.18, 0.25, 0.35],
            },
            FloatParam {
                get: |t| t.clean_ambiguous_min_soft,
                set: |t, v| t.clean_ambiguous_min_soft = v,
                grid: &[0.25, 0.35, 0.40, 0.50],
            },
        ]);
    }
    float_params.push(FloatParam {
        get: |t| t.uncertain_below,
        set: |t, v| t.uncertain_below = v,
        grid: &[0.54, 0.57, 0.60, 0.64, 0.68, 0.72],
    });

    let mut best = initial.clone();
    let mut best_cost = calibration_cost(&samples, &best, initial);

    for _pass in 0..3 {
        let pass_start = best_cost;
        if has(ImageKind::PixelArt) {
            search_u32_param(
                &mut best,
                &mut best_cost,
                |t| t.pixel_max_exact_colors,
                |t, v| t.pixel_max_exact_colors = v,
                &[64, 128, 256, 512],
                &samples,
                initial,
            );
            search_u32_param(
                &mut best,
                &mut best_cost,
                |t| t.native_pixel_max_side,
                |t, v| t.native_pixel_max_side = v,
                &[64, 96, 128, 192, 256],
                &samples,
                initial,
            );
            search_u32_param(
                &mut best,
                &mut best_cost,
                |t| t.native_pixel_max_colors,
                |t, v| t.native_pixel_max_colors = v,
                &[16, 24, 32, 48, 64],
                &samples,
                initial,
            );
        }
        if has(ImageKind::Logo) {
            search_u32_param(
                &mut best,
                &mut best_cost,
                |t| t.logo_max_palette,
                |t, v| t.logo_max_palette = v,
                &[4, 6, 8, 12, 16],
                &samples,
                initial,
            );
        }
        if has(ImageKind::FlatIllustration) {
            search_u32_param(
                &mut best,
                &mut best_cost,
                |t| t.flat_max_palette,
                |t, v| t.flat_max_palette = v,
                &[24, 32, 48, 64, 96],
                &samples,
                initial,
            );
        }
        for param in &float_params {
            search_float_param(&mut best, &mut best_cost, param, &samples, initial);
        }
        if (pass_start - best_cost).abs() < 1e-7 {
            break;
        }
    }

    best
}

/// Difference of one `AnalyzeThresholds` field before and after calibration.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct ThresholdChange {
    pub field: String,
    pub before: f64,
    pub after: f64,
}

/// Lists every scalar parameter that changed between `before` and `after`.
pub fn diff_thresholds(
    before: &AnalyzeThresholds,
    after: &AnalyzeThresholds,
) -> Vec<ThresholdChange> {
    let checks: [(&str, f64, f64); 31] = [
        (
            "photo_max_flat_blocks",
            before.photo_max_flat_blocks,
            after.photo_max_flat_blocks,
        ),
        (
            "photo_min_noise",
            before.photo_min_noise,
            after.photo_min_noise,
        ),
        (
            "photo_min_soft_gradient",
            before.photo_min_soft_gradient,
            after.photo_min_soft_gradient,
        ),
        (
            "photo_min_edge_density",
            before.photo_min_edge_density,
            after.photo_min_edge_density,
        ),
        (
            "jpeg_blockiness_min",
            before.jpeg_blockiness_min,
            after.jpeg_blockiness_min,
        ),
        (
            "evidence_weight_flat",
            before.evidence_weight_flat,
            after.evidence_weight_flat,
        ),
        (
            "evidence_weight_noise",
            before.evidence_weight_noise,
            after.evidence_weight_noise,
        ),
        (
            "evidence_weight_soft",
            before.evidence_weight_soft,
            after.evidence_weight_soft,
        ),
        (
            "photo_min_smooth_blocks",
            before.photo_min_smooth_blocks,
            after.photo_min_smooth_blocks,
        ),
        (
            "photo_min_entropy",
            before.photo_min_entropy,
            after.photo_min_entropy,
        ),
        ("noisy_sigma", before.noisy_sigma, after.noisy_sigma),
        (
            "logo_max_palette",
            f64::from(before.logo_max_palette),
            f64::from(after.logo_max_palette),
        ),
        (
            "logo_min_flat_blocks",
            before.logo_min_flat_blocks,
            after.logo_min_flat_blocks,
        ),
        (
            "logo_min_dominant",
            before.logo_min_dominant,
            after.logo_min_dominant,
        ),
        (
            "logo_min_transparent",
            before.logo_min_transparent,
            after.logo_min_transparent,
        ),
        (
            "flat_max_palette",
            f64::from(before.flat_max_palette),
            f64::from(after.flat_max_palette),
        ),
        (
            "flat_min_flat_blocks",
            before.flat_min_flat_blocks,
            after.flat_min_flat_blocks,
        ),
        (
            "line_min_two_tone",
            before.line_min_two_tone,
            after.line_min_two_tone,
        ),
        ("line_max_ink", before.line_max_ink, after.line_max_ink),
        ("line_min_ink", before.line_min_ink, after.line_min_ink),
        (
            "line_min_stroke_px",
            before.line_min_stroke_px,
            after.line_min_stroke_px,
        ),
        (
            "line_max_stroke_rel",
            before.line_max_stroke_rel,
            after.line_max_stroke_rel,
        ),
        (
            "pixel_min_block_change",
            before.pixel_min_block_change,
            after.pixel_min_block_change,
        ),
        (
            "pixel_max_exact_colors",
            f64::from(before.pixel_max_exact_colors),
            f64::from(after.pixel_max_exact_colors),
        ),
        (
            "native_pixel_max_side",
            f64::from(before.native_pixel_max_side),
            f64::from(after.native_pixel_max_side),
        ),
        (
            "native_pixel_max_colors",
            f64::from(before.native_pixel_max_colors),
            f64::from(after.native_pixel_max_colors),
        ),
        (
            "native_pixel_min_change",
            before.native_pixel_min_change,
            after.native_pixel_min_change,
        ),
        (
            "native_pixel_min_sharpness",
            before.native_pixel_min_sharpness,
            after.native_pixel_min_sharpness,
        ),
        (
            "clean_ambiguous_max_flat",
            before.clean_ambiguous_max_flat,
            after.clean_ambiguous_max_flat,
        ),
        (
            "clean_ambiguous_min_soft",
            before.clean_ambiguous_min_soft,
            after.clean_ambiguous_min_soft,
        ),
        (
            "uncertain_below",
            before.uncertain_below,
            after.uncertain_below,
        ),
    ];
    checks
        .into_iter()
        .filter(|(_, a, b)| (a - b).abs() > 1e-7)
        .map(|(field, a, b)| ThresholdChange {
            field: field.to_owned(),
            before: a,
            after: b,
        })
        .collect()
}

/// Accuracy drop result for one robustness transform on the held-out test set.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct RobustnessVariantResult {
    pub variant: String,
    pub correct: usize,
    pub total: usize,
    pub accuracy: f64,
    /// Accuracy drop relative to the unmodified held-out test set (in percentage points: positive
    /// means accuracy decreased).
    pub drop_pp: f64,
}

fn transform_jpeg(img: &RgbaImage, quality: u8) -> RgbaImage {
    let rgb = DynamicImage::ImageRgba8(img.clone()).to_rgb8();
    let mut bytes = Vec::new();
    if image::codecs::jpeg::JpegEncoder::new_with_quality(&mut bytes, quality)
        .encode_image(&rgb)
        .is_ok()
        && let Ok(decoded) = image::load_from_memory_with_format(&bytes, image::ImageFormat::Jpeg)
    {
        return decoded.to_rgba8();
    }
    img.clone()
}

fn transform_half(img: &RgbaImage) -> RgbaImage {
    image::imageops::resize(
        img,
        (img.width() / 2).max(1),
        (img.height() / 2).max(1),
        image::imageops::FilterType::Triangle,
    )
}

fn transform_crop_70(img: &RgbaImage) -> RgbaImage {
    let w = (img.width() * 7 / 10).max(1);
    let h = (img.height() * 7 / 10).max(1);
    let x = (img.width().saturating_sub(w)) / 2;
    let y = (img.height().saturating_sub(h)) / 2;
    image::imageops::crop_imm(img, x, y, w, h).to_image()
}

type ImageTransform = (&'static str, fn(&RgbaImage) -> RgbaImage);

/// Evaluates held-out test robustness across JPEG compression (q95, q80, q60), 50% downscale,
/// and 70% center crop, reporting accuracy and drop against `baseline_test_accuracy`.
pub fn evaluate_test_robustness(
    test: &[PreparedImage],
    thresholds: &AnalyzeThresholds,
    baseline_test_accuracy: f64,
) -> Vec<RobustnessVariantResult> {
    let transforms: [ImageTransform; 5] = [
        ("jpeg_q95", |img| transform_jpeg(img, 95)),
        ("jpeg_q80", |img| transform_jpeg(img, 80)),
        ("jpeg_q60", |img| transform_jpeg(img, 60)),
        ("scale_50", transform_half),
        ("crop_70", transform_crop_70),
    ];

    transforms
        .into_iter()
        .map(|(name, tf)| {
            let mut correct = 0usize;
            for item in test {
                let variant_img = tf(&item.image);
                let verdict =
                    classify_with(compute_stats_with(&variant_img, thresholds), thresholds);
                if verdict.kind == item.expected {
                    correct += 1;
                }
            }
            let total = test.len();
            let accuracy = if total == 0 {
                0.0
            } else {
                correct as f64 / total as f64
            };
            RobustnessVariantResult {
                variant: name.to_owned(),
                correct,
                total,
                accuracy,
                drop_pp: if total == 0 {
                    0.0
                } else {
                    (baseline_test_accuracy - accuracy) * 100.0
                },
            }
        })
        .collect()
}

/// Candidate robustness measures evaluated for separating clean/compressed photos from
/// illustrations without overfitting.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct CandidateFeatures {
    /// Fine-scale (1 px) vs 2x2-downsampled (2 px) Laplacian energy ratio over non-busy pixels.
    pub hf_energy_ratio: f64,
    /// Mean local Shannon entropy (bits, 0..4) of quantized luminance residuals inside non-busy 8x8 blocks.
    pub local_texture_entropy: f64,
    /// Mean second-order luminance curvature across soft-gradient pixels.
    pub gradient_curvature: f64,
    /// Fraction of 5-bit RGB bins carrying >= 0.05 % of visible pixels (0..1).
    pub tone_diversity: f64,
    /// Mean structure-tensor gradient-direction coherence across edges (0..1).
    pub edge_regularity: f64,
}

/// Computes the 5 candidate measures requested for photo-vs-illustration evaluation.
pub fn measure_candidate_features(img: &RgbaImage, th: &AnalyzeThresholds) -> CandidateFeatures {
    let (w, h) = (img.width() as usize, img.height() as usize);
    if w < 3 || h < 3 {
        return CandidateFeatures {
            hf_energy_ratio: 0.0,
            local_texture_entropy: 0.0,
            gradient_curvature: 0.0,
            tone_diversity: 0.0,
            edge_regularity: 0.0,
        };
    }

    let n_px = w * h;
    let mut luma = vec![0.0f64; n_px];
    let mut vis = vec![false; n_px];
    let mut hist5 = vec![0u32; 32_768];
    let mut visible = 0u64;

    for (idx, p) in img.pixels().enumerate() {
        if p[3] >= VISIBLE_ALPHA {
            vis[idx] = true;
            visible += 1;
            let y = 0.2126 * f64::from(p[0]) + 0.7152 * f64::from(p[1]) + 0.0722 * f64::from(p[2]);
            luma[idx] = y;
            let bin = (usize::from(p[0]) >> 3) << 10
                | (usize::from(p[1]) >> 3) << 5
                | (usize::from(p[2]) >> 3);
            hist5[bin] += 1;
        }
    }

    if visible == 0 {
        return CandidateFeatures {
            hf_energy_ratio: 0.0,
            local_texture_entropy: 0.0,
            gradient_curvature: 0.0,
            tone_diversity: 0.0,
            edge_regularity: 0.0,
        };
    }

    // Tone diversity: share of populated 5-bit color bins (>= 0.05% visible pixels) normalized to
    // 512 active tones.
    let min_tone_count = (0.0005 * visible as f64).ceil().max(1.0) as u32;
    let active_bins = hist5.iter().filter(|&&c| c >= min_tone_count).count() as f64;
    let tone_diversity = (active_bins / 512.0).clamp(0.0, 1.0);

    let at = |x: usize, y: usize| -> usize { y * w + x };
    let edge_thr = f64::from(th.edge_step);
    let grad_floor = f64::from(th.gradient_floor);

    // 1. Fine HF Laplacian energy & gradient curvature on soft interior pixels.
    let (mut e_fine_sum, mut e_fine_n) = (0.0, 0u64);
    let (mut curv_sum, mut curv_n) = (0.0, 0u64);

    // Also precompute per-pixel gradient components for edge regularity.
    let mut gx_buf = vec![0.0f64; n_px];
    let mut gy_buf = vec![0.0f64; n_px];
    let mut edge_mask = vec![false; n_px];

    for y in 1..(h - 1) {
        for x in 1..(w - 1) {
            let c = at(x, y);
            let l = at(x - 1, y);
            let r = at(x + 1, y);
            let u = at(x, y - 1);
            let d = at(x, y + 1);
            if !(vis[c] && vis[l] && vis[r] && vis[u] && vis[d]) {
                continue;
            }
            let lc = luma[c];
            let step = (lc - luma[r])
                .abs()
                .max((lc - luma[d]).abs())
                .max((lc - luma[l]).abs())
                .max((lc - luma[u]).abs());

            let gx = luma[r] - luma[l];
            let gy = luma[d] - luma[u];
            gx_buf[c] = gx;
            gy_buf[c] = gy;
            if step >= edge_thr {
                edge_mask[c] = true;
            } else {
                let lap = 4.0 * lc - luma[l] - luma[r] - luma[u] - luma[d];
                e_fine_sum += lap * lap;
                e_fine_n += 1;
                if step >= grad_floor {
                    let curvx = (luma[l] - 2.0 * lc + luma[r]).abs();
                    let curvy = (luma[u] - 2.0 * lc + luma[d]).abs();
                    curv_sum += 0.5 * (curvx + curvy);
                    curv_n += 1;
                }
            }
        }
    }

    // 2. Coarse 2x2-downsampled Laplacian energy over non-edge regions.
    let (w2, h2) = (w / 2, h / 2);
    let (mut e_coarse_sum, mut e_coarse_n) = (0.0, 0u64);
    if w2 >= 3 && h2 >= 3 {
        let mut luma2 = vec![0.0f64; w2 * h2];
        let mut vis2 = vec![false; w2 * h2];
        for y2 in 0..h2 {
            for x2 in 0..w2 {
                let coords = [
                    at(2 * x2, 2 * y2),
                    at(2 * x2 + 1, 2 * y2),
                    at(2 * x2, 2 * y2 + 1),
                    at(2 * x2 + 1, 2 * y2 + 1),
                ];
                if coords.iter().all(|&i| vis[i]) {
                    vis2[y2 * w2 + x2] = true;
                    luma2[y2 * w2 + x2] = 0.25
                        * (luma[coords[0]] + luma[coords[1]] + luma[coords[2]] + luma[coords[3]]);
                }
            }
        }
        for y in 1..(h2 - 1) {
            for x in 1..(w2 - 1) {
                let c = y * w2 + x;
                let (l, r, u, d) = (c - 1, c + 1, c - w2, c + w2);
                if !(vis2[c] && vis2[l] && vis2[r] && vis2[u] && vis2[d]) {
                    continue;
                }
                let lc = luma2[c];
                let step = (lc - luma2[r]).abs().max((lc - luma2[d]).abs());
                if step < edge_thr {
                    let lap = 4.0 * lc - luma2[l] - luma2[r] - luma2[u] - luma2[d];
                    e_coarse_sum += lap * lap;
                    e_coarse_n += 1;
                }
            }
        }
    }
    let e_fine = if e_fine_n == 0 {
        0.0
    } else {
        e_fine_sum / e_fine_n as f64
    };
    let e_coarse = if e_coarse_n == 0 {
        0.0
    } else {
        e_coarse_sum / e_coarse_n as f64
    };
    let hf_energy_ratio = (e_fine / (e_coarse + 1.0)).clamp(0.0, 20.0);

    // 3. Local texture entropy inside non-busy 8x8 blocks (quantized 3x3 residual).
    let block = (BLOCK as usize).min(w).min(h).max(1);
    let (nx, ny) = (w / block, h / block);
    let (mut ent_sum, mut ent_n) = (0.0, 0u64);
    for by in 0..ny {
        for bx in 0..nx {
            let (x0, y0) = (bx * block, by * block);
            let (x1, y1) = ((x0 + block).min(w - 1), (y0 + block).min(h - 1));
            let mut has_edge = false;
            let mut bins = [0u32; 16];
            let mut count = 0u32;
            for y in y0.max(1)..y1 {
                for x in x0.max(1)..x1 {
                    let idx = at(x, y);
                    if !vis[idx] || edge_mask[idx] {
                        if edge_mask[idx] {
                            has_edge = true;
                        }
                        continue;
                    }
                    let mut mean = 0.0;
                    let mut all_vis = true;
                    for dy in [-1isize, 0, 1] {
                        for dx in [-1isize, 0, 1] {
                            let ni = at((x as isize + dx) as usize, (y as isize + dy) as usize);
                            if !vis[ni] {
                                all_vis = false;
                            }
                            mean += luma[ni];
                        }
                    }
                    if !all_vis {
                        continue;
                    }
                    mean /= 9.0;
                    let res = luma[idx] - mean;
                    let q = ((res + 16.0) / 2.0).floor().clamp(0.0, 15.0) as usize;
                    bins[q] += 1;
                    count += 1;
                }
            }
            if has_edge || count < 4 {
                continue;
            }
            let h_ent: f64 = bins
                .iter()
                .filter(|&&c| c > 0)
                .map(|&c| {
                    let p = f64::from(c) / f64::from(count);
                    -p * p.log2()
                })
                .sum();
            ent_sum += h_ent;
            ent_n += 1;
        }
    }
    let local_texture_entropy = if ent_n == 0 {
        0.0
    } else {
        ent_sum / ent_n as f64
    };

    // 4. Edge regularity via structure-tensor coherence on strong edges.
    let (mut reg_sum, mut reg_n) = (0.0, 0u64);
    for y in 1..(h - 1) {
        for x in 1..(w - 1) {
            let c = at(x, y);
            if !edge_mask[c] {
                continue;
            }
            let (mut jxx, mut jyy, mut jxy) = (0.0, 0.0, 0.0);
            for dy in [-1isize, 0, 1] {
                for dx in [-1isize, 0, 1] {
                    let ni = at((x as isize + dx) as usize, (y as isize + dy) as usize);
                    let gx = gx_buf[ni];
                    let gy = gy_buf[ni];
                    jxx += gx * gx;
                    jyy += gy * gy;
                    jxy += gx * gy;
                }
            }
            let trace = jxx + jyy;
            if trace > 1e-6 {
                let diff = jxx - jyy;
                let coh = (diff * diff + 4.0 * jxy * jxy).sqrt() / trace;
                reg_sum += coh;
                reg_n += 1;
            }
        }
    }

    CandidateFeatures {
        hf_energy_ratio,
        local_texture_entropy,
        gradient_curvature: if curv_n == 0 {
            0.0
        } else {
            curv_sum / curv_n as f64
        },
        tone_diversity,
        edge_regularity: if reg_n == 0 {
            0.0
        } else {
            reg_sum / reg_n as f64
        },
    }
}

/// Separation stats for one measure calculated over the full dataset.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct FeatureSeparationRow {
    pub measure: String,
    pub best_pair: String,
    pub class_low_mean: f64,
    pub class_high_mean: f64,
    /// Midpoint threshold between the two best-separated classes (`None` if < 2 classes).
    pub threshold: Option<f64>,
    /// Standardized separation margin (Fisher / Cohen-d magnitude; positive gap, negative if overlapping).
    pub margin: f64,
    /// `true` when the raw ranges or distributions cleanly separate without heavy overlap (`margin >= 0.8`).
    pub separates: bool,
}

/// Reason a candidate measure was discarded during held-out test validation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum CandidateDiscardReason {
    InsufficientTestSamples,
    NoTestImprovement,
    DegradedTestAccuracy,
}

/// Evaluation of one experimental photo-vs-illustration measure on train vs held-out test.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct CandidateEvaluation {
    pub measure: String,
    pub kept: bool,
    pub discard_reason: Option<CandidateDiscardReason>,
    pub train_accuracy_delta_pp: f64,
    pub test_accuracy_delta_pp: f64,
    pub threshold_on_train: Option<f64>,
}

fn feature_value(item: &PreparedImage, feat: &CandidateFeatures, name: &str) -> f64 {
    match name {
        "noise_level" => item.stats.noise_level,
        "flat_block_ratio" => item.stats.flat_block_ratio,
        "soft_gradient_ratio" => item.stats.soft_gradient_ratio,
        "jpeg_blockiness" => item.stats.jpeg_blockiness,
        "edge_density" => item.stats.edge_density,
        "color_entropy" => item.stats.color_entropy,
        "hf_energy_ratio" => feat.hf_energy_ratio,
        "local_texture_entropy" => feat.local_texture_entropy,
        "gradient_curvature" => feat.gradient_curvature,
        "tone_diversity" => feat.tone_diversity,
        "edge_regularity" => feat.edge_regularity,
        _ => 0.0,
    }
}

fn best_pair_separation(
    by_class: &BTreeMap<ImageKind, Vec<f64>>,
    measure: &str,
) -> FeatureSeparationRow {
    let present: Vec<(ImageKind, &[f64])> = by_class
        .iter()
        .filter(|(_, vals)| !vals.is_empty())
        .map(|(&k, v)| (k, v.as_slice()))
        .collect();

    if present.len() < 2 {
        let single_mean = present
            .first()
            .map_or(0.0, |(_, v)| v.iter().sum::<f64>() / v.len() as f64);
        return FeatureSeparationRow {
            measure: measure.to_owned(),
            best_pair: "n/a".to_owned(),
            class_low_mean: single_mean,
            class_high_mean: single_mean,
            threshold: None,
            margin: 0.0,
            separates: false,
        };
    }

    // Prefer reporting `illustration` vs `photo` when both are present so photo/drawing separation
    // is always explicit; otherwise pick the widest separated pair across all classes.
    let pairs: Vec<(usize, usize)> = if let (Some(i), Some(p)) = (
        present
            .iter()
            .position(|(k, _)| *k == ImageKind::Illustration),
        present.iter().position(|(k, _)| *k == ImageKind::Photo),
    ) {
        vec![(i, p)]
    } else {
        let mut all = Vec::new();
        for a in 0..present.len() {
            for b in (a + 1)..present.len() {
                all.push((a, b));
            }
        }
        all
    };

    let mut best: Option<FeatureSeparationRow> = None;
    for (a, b) in pairs {
        let (ka, va) = present[a];
        let (kb, vb) = present[b];
        let ma = va.iter().sum::<f64>() / va.len() as f64;
        let mb = vb.iter().sum::<f64>() / vb.len() as f64;
        let vara = va.iter().map(|x| (x - ma).powi(2)).sum::<f64>() / va.len() as f64;
        let varb = vb.iter().map(|x| (x - mb).powi(2)).sum::<f64>() / vb.len() as f64;
        let pooled_sd = (0.5 * (vara + varb)).sqrt().max(1e-6);

        let (low_k, low_v, low_m, high_k, high_v, high_m) = if ma <= mb {
            (ka, va, ma, kb, vb, mb)
        } else {
            (kb, vb, mb, ka, va, ma)
        };
        let low_max = low_v.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let high_min = high_v.iter().copied().fold(f64::INFINITY, f64::min);
        let raw_gap = high_min - low_max;
        let cohen_d = (high_m - low_m) / pooled_sd;
        let margin = if raw_gap > 0.0 {
            cohen_d.max(raw_gap / pooled_sd)
        } else {
            (raw_gap / pooled_sd).min(cohen_d * 0.25)
        };
        let row = FeatureSeparationRow {
            measure: measure.to_owned(),
            best_pair: format!("{} vs {}", low_k.as_str(), high_k.as_str()),
            class_low_mean: low_m,
            class_high_mean: high_m,
            threshold: Some(0.5 * (low_m + high_m)),
            margin,
            separates: raw_gap > 0.0 || cohen_d >= 1.2,
        };
        let replace = best.as_ref().is_none_or(|prev| row.margin > prev.margin);
        if replace {
            best = Some(row);
        }
    }

    best.expect("at least 2 classes exist")
}

/// Evaluates all current and candidate features across the full dataset, and runs strict
/// train-fit / held-out-test ablation on candidate photo-vs-illustration features.
pub fn analyze_features_and_ablation(
    all: &[PreparedImage],
    train: &[PreparedImage],
    test: &[PreparedImage],
    tuned: &AnalyzeThresholds,
) -> (Vec<FeatureSeparationRow>, Vec<CandidateEvaluation>) {
    let mut feats_by_path: BTreeMap<&str, CandidateFeatures> = BTreeMap::new();
    for item in all {
        feats_by_path.insert(
            item.relative_path.as_str(),
            measure_candidate_features(&item.image, tuned),
        );
    }

    let core_measures = [
        "noise_level",
        "flat_block_ratio",
        "soft_gradient_ratio",
        "jpeg_blockiness",
        "edge_density",
        "color_entropy",
    ];
    let candidate_measures = [
        "hf_energy_ratio",
        "local_texture_entropy",
        "gradient_curvature",
        "tone_diversity",
        "edge_regularity",
    ];

    let mut separation_table = Vec::new();
    for measure in core_measures.into_iter().chain(candidate_measures) {
        let mut by_class: BTreeMap<ImageKind, Vec<f64>> = BTreeMap::new();
        for item in all {
            let f = &feats_by_path[item.relative_path.as_str()];
            by_class
                .entry(item.expected)
                .or_default()
                .push(feature_value(item, f, measure));
        }
        separation_table.push(best_pair_separation(&by_class, measure));
    }

    let is_pi = |k: ImageKind| matches!(k, ImageKind::Photo | ImageKind::Illustration);
    let total_photo = all
        .iter()
        .filter(|x| x.expected == ImageKind::Photo)
        .count();
    let total_illus = all
        .iter()
        .filter(|x| x.expected == ImageKind::Illustration)
        .count();
    let train_pi: Vec<&PreparedImage> = train.iter().filter(|x| is_pi(x.expected)).collect();
    let test_pi: Vec<&PreparedImage> = test.iter().filter(|x| is_pi(x.expected)).collect();

    let enough_data = total_photo >= MIN_CLASS_FOR_CALIBRATION
        && total_illus >= MIN_CLASS_FOR_CALIBRATION
        && train_pi.iter().any(|x| x.expected == ImageKind::Photo)
        && train_pi
            .iter()
            .any(|x| x.expected == ImageKind::Illustration)
        && test_pi.iter().any(|x| x.expected == ImageKind::Photo)
        && test_pi
            .iter()
            .any(|x| x.expected == ImageKind::Illustration);

    let baseline_train_acc = if train_pi.is_empty() {
        0.0
    } else {
        train_pi
            .iter()
            .filter(|x| classify_with(x.stats.clone(), tuned).kind == x.expected)
            .count() as f64
            / train_pi.len() as f64
    };
    let baseline_test_acc = if test_pi.is_empty() {
        0.0
    } else {
        test_pi
            .iter()
            .filter(|x| classify_with(x.stats.clone(), tuned).kind == x.expected)
            .count() as f64
            / test_pi.len() as f64
    };

    let candidate_evaluations = candidate_measures
        .into_iter()
        .map(|measure| {
            if !enough_data {
                return CandidateEvaluation {
                    measure: measure.to_owned(),
                    kept: false,
                    discard_reason: Some(CandidateDiscardReason::InsufficientTestSamples),
                    train_accuracy_delta_pp: 0.0,
                    test_accuracy_delta_pp: 0.0,
                    threshold_on_train: None,
                };
            }

            // Pick midpoint threshold strictly from train mean of photo vs illustration and test
            // directional override on train first.
            let mut train_photo_vals = Vec::new();
            let mut train_illus_vals = Vec::new();
            for x in &train_pi {
                let v = feature_value(x, &feats_by_path[x.relative_path.as_str()], measure);
                if x.expected == ImageKind::Photo {
                    train_photo_vals.push(v);
                } else {
                    train_illus_vals.push(v);
                }
            }
            let mp = train_photo_vals.iter().sum::<f64>() / train_photo_vals.len() as f64;
            let mi = train_illus_vals.iter().sum::<f64>() / train_illus_vals.len() as f64;
            let thr = 0.5 * (mp + mi);
            let photo_is_high = mp >= mi;

            let eval_with_cue = |subset: &[&PreparedImage]| -> f64 {
                let hits = subset
                    .iter()
                    .filter(|x| {
                        let base = classify_with(x.stats.clone(), tuned);
                        let top2_pi = matches!(
                            base.candidates.first().map(|c| c.kind),
                            Some(ImageKind::Photo | ImageKind::Illustration)
                        );
                        let pred = if top2_pi
                            && (base.kind == ImageKind::Uncertain || is_pi(base.kind))
                        {
                            let v =
                                feature_value(x, &feats_by_path[x.relative_path.as_str()], measure);
                            let votes_photo = if photo_is_high { v >= thr } else { v <= thr };
                            if votes_photo {
                                ImageKind::Photo
                            } else {
                                ImageKind::Illustration
                            }
                        } else {
                            base.kind
                        };
                        pred == x.expected
                    })
                    .count();
                hits as f64 / subset.len() as f64
            };

            let train_with = eval_with_cue(&train_pi);
            let test_with = eval_with_cue(&test_pi);
            let train_delta_pp = (train_with - baseline_train_acc) * 100.0;
            let test_delta_pp = (test_with - baseline_test_acc) * 100.0;

            let (kept, discard_reason) = if test_delta_pp > 1e-6 {
                (true, None)
            } else if test_delta_pp < -1e-6 {
                (false, Some(CandidateDiscardReason::DegradedTestAccuracy))
            } else {
                (false, Some(CandidateDiscardReason::NoTestImprovement))
            };

            CandidateEvaluation {
                measure: measure.to_owned(),
                kept,
                discard_reason,
                train_accuracy_delta_pp: train_delta_pp,
                test_accuracy_delta_pp: test_delta_pp,
                threshold_on_train: Some(thr),
            }
        })
        .collect();

    (separation_table, candidate_evaluations)
}

/// End-to-end outcome of calibrating on a folder dataset.
#[derive(Debug, Clone, Serialize)]
pub struct FolderCalibrationResult {
    pub split_summary: Vec<ClassSplitSummary>,
    pub calibrated_classes: Vec<ImageKind>,
    pub optimization_skipped: bool,
    pub cost_formula: String,
    pub train_cost_before: f64,
    pub train_cost_after: f64,
    pub thresholds_before: AnalyzeThresholds,
    pub thresholds_after: AnalyzeThresholds,
    pub threshold_changes: Vec<ThresholdChange>,
    pub test_baseline_accuracy: f64,
    pub test_report: CalibrationReport,
    pub per_class_test: Vec<ClassPrecisionRecall>,
    pub robustness: Vec<RobustnessVariantResult>,
    pub separation_table: Vec<FeatureSeparationRow>,
    pub candidate_features: Vec<CandidateEvaluation>,
}

/// Runs deterministic 70/30 split, optimizes thresholds ONLY on train, and evaluates ONLY on test
/// (including per-class precision/recall, robustness drops, and feature separation/ablation).
pub fn calibrate_prepared_dataset(
    items: &[PreparedImage],
    initial: &AnalyzeThresholds,
) -> FolderCalibrationResult {
    let split = split_dataset_deterministic(
        items,
        |item| item.expected,
        |item| &item.sha256,
        |item| &item.relative_path,
    );

    let optimization_skipped = split.calibrated_classes.len() < 2;
    let train_refs: Vec<&PreparedImage> = split
        .train
        .iter()
        .filter(|item| split.calibrated_classes.contains(&item.expected))
        .collect();
    let train_cost_before = calibration_cost(&train_refs, initial, initial);
    let tuned = optimize_thresholds_on_train(&split.train, &split.calibrated_classes, initial);
    let train_cost_after = calibration_cost(&train_refs, &tuned, initial);

    let test_before_samples: Vec<Sample> = split
        .test
        .iter()
        .map(|item| Sample {
            file: item.relative_path.clone(),
            expected: item.expected,
            analysis: classify_with(item.stats.clone(), initial),
        })
        .collect();
    let test_before_report = evaluate(&test_before_samples);

    let test_after_samples: Vec<Sample> = split
        .test
        .iter()
        .map(|item| Sample {
            file: item.relative_path.clone(),
            expected: item.expected,
            analysis: classify_with(item.stats.clone(), &tuned),
        })
        .collect();
    let test_report = evaluate(&test_after_samples);
    let per_class_test = per_class_metrics(&test_report);
    let robustness = evaluate_test_robustness(&split.test, &tuned, test_report.accuracy);
    let threshold_changes = diff_thresholds(initial, &tuned);
    let (separation_table, candidate_features) =
        analyze_features_and_ablation(items, &split.train, &split.test, &tuned);

    FolderCalibrationResult {
        split_summary: split.summary,
        calibrated_classes: split.calibrated_classes,
        optimization_skipped,
        cost_formula: format!(
            "error_rate + {CALIBRATION_HINGE_WEIGHT} * mean(max(0, {CALIBRATION_MARGIN_TARGET} - margin)) - {CALIBRATION_MARGIN_WEIGHT} * mean(margin) + {CALIBRATION_DRIFT_WEIGHT} * drift"
        ),
        train_cost_before,
        train_cost_after,
        thresholds_before: initial.clone(),
        thresholds_after: tuned,
        threshold_changes,
        test_baseline_accuracy: test_before_report.accuracy,
        test_report,
        per_class_test,
        robustness,
        separation_table,
        candidate_features,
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

    fn write_tiny_png(path: &Path, rgb: [u8; 3]) {
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        image::RgbaImage::from_pixel(16, 16, image::Rgba([rgb[0], rgb[1], rgb[2], 255]))
            .save(path)
            .unwrap();
    }

    #[test]
    fn folder_scan_reads_all_six_class_dirs_deterministically() {
        let dir = tempfile::tempdir().unwrap();
        for (idx, (folder, _kind)) in CALIBRATION_CLASS_DIRS.iter().enumerate() {
            write_tiny_png(
                &dir.path().join(folder).join("sample.png"),
                [idx as u8, 20, 40],
            );
        }
        std::fs::create_dir_all(dir.path().join("notes")).unwrap();
        std::fs::write(dir.path().join("logo").join("SOURCES.md"), "").unwrap();

        let scanned = scan_calibration_folder(dir.path()).unwrap();
        assert_eq!(scanned.unknown_dirs, ["notes"]);
        assert_eq!(scanned.entries.len(), 6);
        let kinds: Vec<(&str, ImageKind)> = scanned
            .entries
            .iter()
            .map(|e| (e.class_dir.as_str(), e.kind))
            .collect();
        assert_eq!(
            kinds,
            [
                ("flat", ImageKind::FlatIllustration),
                ("illustration", ImageKind::Illustration),
                ("lineart", ImageKind::LineArt),
                ("logo", ImageKind::Logo),
                ("photo", ImageKind::Photo),
                ("pixelart", ImageKind::PixelArt),
            ]
        );
        for entry in &scanned.entries {
            assert_eq!(entry.sha256.len(), 64);
        }
    }

    #[test]
    fn sources_audit_accepts_only_cc0_and_pd_and_rejects_undeclared() {
        let dir = tempfile::tempdir().unwrap();
        let photo_dir = dir.path().join("photo");
        let illus_dir = dir.path().join("illustration");
        write_tiny_png(&photo_dir.join("cc0_tree.png"), [10, 100, 20]);
        write_tiny_png(&photo_dir.join("pd_sky.png"), [100, 150, 250]);
        write_tiny_png(&photo_dir.join("attrib.png"), [50, 50, 50]);
        write_tiny_png(&photo_dir.join("missing_entry.png"), [90, 90, 90]);
        write_tiny_png(&illus_dir.join("todo_lic.png"), [200, 10, 10]);

        std::fs::write(
            photo_dir.join("SOURCES.md"),
            "\
| file | source | license |
| --- | --- | --- |
| `cc0_tree.png` | https://example.org/tree | CC0-1.0 |
| pd_sky.png | Public Archives #42 | Public Domain |
| attrib.png | https://example.org/attrib | CC-BY-4.0 |
",
        )
        .unwrap();
        std::fs::write(
            dir.path().join("SOURCES.md"),
            "- file: illustration/todo_lic.png | source: local | license: TODO\n",
        )
        .unwrap();

        let audit = audit_calibration_sources(dir.path()).unwrap();
        assert_eq!(audit.total_images, 5);
        let pub_paths: Vec<&str> = audit
            .publishable
            .iter()
            .map(|p| p.relative_path.as_str())
            .collect();
        assert_eq!(pub_paths, ["photo/cc0_tree.png", "photo/pd_sky.png"]);
        let local_paths: Vec<&str> = audit
            .local_only
            .iter()
            .map(|p| p.relative_path.as_str())
            .collect();
        assert_eq!(local_paths, ["photo/attrib.png"]);
        assert_eq!(
            audit.rejected,
            [
                RejectedSourceFile {
                    relative_path: "illustration/todo_lic.png".into(),
                    reason: RejectionReason::UndeclaredLicense,
                },
                RejectedSourceFile {
                    relative_path: "photo/missing_entry.png".into(),
                    reason: RejectionReason::MissingFromSources,
                },
            ]
        );

        let dest = tempfile::tempdir().unwrap();
        assert!(publish_cc0_fixtures(dir.path(), dest.path()).is_err());

        // Fix the rejected entries and remove the missing file -> publishing succeeds and skips local_only.
        std::fs::remove_file(photo_dir.join("missing_entry.png")).unwrap();
        std::fs::write(
            dir.path().join("SOURCES.md"),
            "- illustration/todo_lic.png | source: Pixiv 123 | license: local test only\n",
        )
        .unwrap();

        let published = publish_cc0_fixtures(dir.path(), dest.path()).unwrap();
        assert_eq!(published.files, ["photo/cc0_tree.png", "photo/pd_sky.png"]);
        assert!(dest.path().join("photo/cc0_tree.png").is_file());
        assert!(dest.path().join("photo/pd_sky.png").is_file());
        assert!(!dest.path().join("photo/attrib.png").exists());
        assert!(!dest.path().join("illustration/todo_lic.png").exists());
        let licenses_md = std::fs::read_to_string(published.licenses_file).unwrap();
        assert!(licenses_md.contains("photo/cc0_tree.png"));
        assert!(licenses_md.contains("CC0-1.0"));
        assert!(!licenses_md.contains("attrib.png"));
    }

    fn make_prepared(
        rel: &str,
        expected: ImageKind,
        img: image::RgbaImage,
        th: &AnalyzeThresholds,
    ) -> PreparedImage {
        let mut buf = Vec::new();
        DynamicImage::ImageRgba8(img.clone())
            .write_to(&mut std::io::Cursor::new(&mut buf), image::ImageFormat::Png)
            .unwrap();
        let sha256 = sha256_bytes(&buf);
        let stats = compute_stats_with(&img, th);
        PreparedImage {
            relative_path: rel.to_owned(),
            sha256,
            expected,
            image: img,
            stats,
        }
    }

    fn make_synth_logo(seed: u32) -> RgbaImage {
        let mut img = RgbaImage::from_pixel(128, 128, image::Rgba([255, 255, 255, 255]));
        let cx1 = 42.0 + f64::from(seed % 15);
        let cy1 = 46.0 + f64::from(seed % 7);
        let cx2 = 82.0 - f64::from(seed % 10);
        let cy2 = 82.0 - f64::from(seed % 9);
        for y in 0..128 {
            for x in 0..128 {
                let d1 = (f64::from(x) - cx1).powi(2) + (f64::from(y) - cy1).powi(2);
                let d2 = (f64::from(x) - cx2).powi(2) + (f64::from(y) - cy2).powi(2);
                if d1 < 22.0 * 22.0 {
                    img.put_pixel(x, y, image::Rgba([220, 30, 30, 255]));
                } else if d2 < 20.0 * 20.0 {
                    img.put_pixel(x, y, image::Rgba([20, 90, 210, 255]));
                }
            }
        }
        img
    }

    fn make_synth_photo(seed: u64) -> RgbaImage {
        let mut s = seed + 17;
        let phase = (seed % 7) as f64 * 0.4;
        RgbaImage::from_fn(128, 128, |x, y| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            let n0 = ((s & 0xff) as i32 % 19) - 9;
            let n1 = (((s >> 8) & 0xff) as i32 % 19) - 9;
            let n2 = (((s >> 16) & 0xff) as i32 % 19) - 9;
            let fx = f64::from(x) / 128.0;
            let fy = f64::from(y) / 128.0;
            let w0 = ((fx * 7.0 + phase).sin() * 90.0) as i32;
            let w1 = ((fy * 9.0 + fx * 3.0 + phase).cos() * 90.0) as i32;
            let w2 = (((fx + fy) * 11.0 - phase).sin() * 90.0) as i32;
            let r = (128 + w0 + n0).clamp(0, 255) as u8;
            let g = (128 + w1 + n1).clamp(0, 255) as u8;
            let b = (128 + w2 + n2).clamp(0, 255) as u8;
            image::Rgba([r, g, b, 255])
        })
    }

    #[test]
    fn split_is_deterministic_by_content_hash_and_flags_small_classes() {
        let th = AnalyzeThresholds::default();
        let mut items = Vec::new();
        for i in 0u32..10 {
            items.push(make_prepared(
                &format!("logo/l{i}.png"),
                ImageKind::Logo,
                make_synth_logo(i),
                &th,
            ));
        }
        for i in 0u32..6 {
            items.push(make_prepared(
                &format!("photo/p{i}.png"),
                ImageKind::Photo,
                make_synth_photo(u64::from(i)),
                &th,
            ));
        }
        for i in 0u32..4 {
            items.push(make_prepared(
                &format!("flat/f{i}.png"),
                ImageKind::FlatIllustration,
                make_synth_logo(100 + i),
                &th,
            ));
        }

        let mut reversed = items.clone();
        reversed.reverse();

        let split_a = split_dataset_deterministic(
            &items,
            |x| x.expected,
            |x| &x.sha256,
            |x| &x.relative_path,
        );
        let split_b = split_dataset_deterministic(
            &reversed,
            |x| x.expected,
            |x| &x.sha256,
            |x| &x.relative_path,
        );

        let paths_a: Vec<&str> = split_a
            .test
            .iter()
            .map(|x| x.relative_path.as_str())
            .collect();
        let paths_b: Vec<&str> = split_b
            .test
            .iter()
            .map(|x| x.relative_path.as_str())
            .collect();
        assert_eq!(paths_a, paths_b);

        let logo_sum = split_a
            .summary
            .iter()
            .find(|s| s.kind == ImageKind::Logo)
            .unwrap();
        assert_eq!((logo_sum.total, logo_sum.train, logo_sum.test), (10, 7, 3));
        assert!(logo_sum.calibrated && !logo_sum.unreliable_split && !logo_sum.skipped_calibration);

        let photo_sum = split_a
            .summary
            .iter()
            .find(|s| s.kind == ImageKind::Photo)
            .unwrap();
        assert_eq!(
            (photo_sum.total, photo_sum.train, photo_sum.test),
            (6, 4, 2)
        );
        assert!(
            photo_sum.calibrated && photo_sum.unreliable_split && !photo_sum.skipped_calibration
        );

        let flat_sum = split_a
            .summary
            .iter()
            .find(|s| s.kind == ImageKind::FlatIllustration)
            .unwrap();
        assert_eq!((flat_sum.total, flat_sum.train, flat_sum.test), (4, 3, 1));
        assert!(!flat_sum.calibrated && flat_sum.skipped_calibration);
    }

    #[test]
    fn coordinate_search_tunes_on_train_and_evaluates_on_test_with_robustness() {
        // Deliberately miscalibrate logo and photo thresholds before running optimizer.
        let skewed = AnalyzeThresholds {
            logo_max_palette: 1,
            photo_min_noise: 12.0,
            ..AnalyzeThresholds::default()
        };

        let mut items = Vec::new();
        for i in 0u32..10 {
            items.push(make_prepared(
                &format!("logo/l{i}.png"),
                ImageKind::Logo,
                make_synth_logo(i),
                &skewed,
            ));
            items.push(make_prepared(
                &format!("photo/p{i}.png"),
                ImageKind::Photo,
                make_synth_photo(u64::from(i) + 1),
                &skewed,
            ));
        }

        let res = calibrate_prepared_dataset(&items, &skewed);
        assert!(!res.optimization_skipped);
        assert!(res.train_cost_after < res.train_cost_before);
        assert!(res.test_report.accuracy > res.test_baseline_accuracy);
        assert!(
            (res.test_report.accuracy - 1.0).abs() < 1e-9,
            "acc={}, misses={:#?}, changes={:#?}",
            res.test_report.accuracy,
            res.test_report.misclassified,
            res.threshold_changes
        );
        assert!(!res.threshold_changes.is_empty());
        assert_eq!(res.robustness.len(), 5);

        let logo_m = res
            .per_class_test
            .iter()
            .find(|m| m.kind == ImageKind::Logo)
            .unwrap();
        assert_eq!(logo_m.precision, Some(1.0));
        assert_eq!(logo_m.recall, Some(1.0));
    }

    #[test]
    fn candidate_features_and_ablation_discard_unverified_when_test_insufficient() {
        let th = AnalyzeThresholds::default();
        let photo_f = measure_candidate_features(&make_synth_photo(1), &th);
        let logo_f = measure_candidate_features(&make_synth_logo(1), &th);
        assert!(photo_f.tone_diversity > logo_f.tone_diversity);
        assert!(photo_f.local_texture_entropy > logo_f.local_texture_entropy);

        // With < 5 images per class in photo & illustration, every experimental cue must be
        // discarded (`InsufficientTestSamples`) instead of promoted without real test proof.
        let mut tiny_items = Vec::new();
        for i in 0u32..3 {
            tiny_items.push(make_prepared(
                &format!("photo/p{i}.png"),
                ImageKind::Photo,
                make_synth_photo(u64::from(i)),
                &th,
            ));
            tiny_items.push(make_prepared(
                &format!("illustration/a{i}.png"),
                ImageKind::Illustration,
                make_synth_logo(i),
                &th,
            ));
        }
        let tiny_res = calibrate_prepared_dataset(&tiny_items, &th);
        assert_eq!(tiny_res.separation_table.len(), 11);
        assert_eq!(tiny_res.candidate_features.len(), 5);
        assert!(tiny_res.candidate_features.iter().all(|c| {
            !c.kept && c.discard_reason == Some(CandidateDiscardReason::InsufficientTestSamples)
        }));
    }
}
