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

use serde::Serialize;
use sha2::{Digest, Sha256};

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
}
