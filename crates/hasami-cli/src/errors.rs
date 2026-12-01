//! Maps typed core errors ([`HasamiError`]) to localized messages.
//!
//! The core errors stay in English (they are for debugging). The CLI shows a localized sentence
//! and, only with `-v`, the English technical detail.

use std::sync::atomic::{AtomicBool, Ordering};

use hasami_core::HasamiError;

use crate::i18n::t;

static VERBOSE: AtomicBool = AtomicBool::new(false);

/// Records whether `-v` was given (technical details are shown only then).
pub fn set_verbose(verbose: bool) {
    VERBOSE.store(verbose, Ordering::Relaxed);
}

pub fn is_verbose() -> bool {
    VERBOSE.load(Ordering::Relaxed)
}

/// Localized description of a typed error.
pub fn describe(err: &HasamiError) -> String {
    match err {
        HasamiError::NotImplemented { feature, phase } => t!(
            "err.not_implemented",
            feature = feature,
            phase = phase_label(phase)
        ),
        HasamiError::Io { path, .. } => t!("err.io", path = path.display()),
        HasamiError::NoHomeDir => t!("err.no_home_dir"),
        HasamiError::InvalidDevice(value) => t!("err.invalid_device", value = value),
        HasamiError::InvalidCatalog(_) => t!("err.invalid_catalog"),
        HasamiError::UnknownModel(id) => t!("err.unknown_model", id = id),
        HasamiError::NoDefaultModel(task) => t!("err.no_default_model", task = task),
        HasamiError::UnverifiedModel { id, field, .. } => {
            t!("err.unverified_model", id = id, field = field)
        }
        HasamiError::ChecksumMismatch {
            id,
            expected,
            actual,
        } => t!(
            "err.checksum_mismatch",
            id = id,
            expected = expected,
            actual = actual
        ),
        HasamiError::DownloadIncomplete {
            id,
            received,
            expected,
        } => t!(
            "err.download_incomplete",
            id = id,
            received = received,
            expected = expected
        ),
        HasamiError::Download { id, .. } => t!("err.download", id = id),
        HasamiError::Runtime(_) => t!("err.runtime"),
        HasamiError::GpuUnavailable(_) => t!("err.gpu_unavailable", hint = gpu_hint()),
        HasamiError::OutputIsInput(path) => t!("err.output_is_input", path = path.display()),
        HasamiError::OutputExists(path) => t!("err.output_exists", path = path.display()),
        HasamiError::ModelOutput(_) => t!("err.model_output"),
        HasamiError::ModelSpecMismatch(_) => t!("err.model_spec_mismatch"),
        HasamiError::InvalidColor(value) => t!("err.invalid_color", value = value),
        HasamiError::ModelNotInstalled(path) => {
            t!("err.model_not_installed", path = path.display())
        }
        HasamiError::Image(_) => t!("err.image"),
        HasamiError::Encode(_) => t!("err.encode"),
        HasamiError::InvalidOptions(_) => t!("err.invalid_options"),
        HasamiError::Json(_) => t!("err.json"),
    }
}

/// `Phase 2` -> `Phase 2` / `Fase 2`; anything else is shown as is.
fn phase_label(phase: &str) -> String {
    match phase.strip_prefix("Phase ") {
        Some(n) => t!("common.phase", n = n),
        None => phase.to_owned(),
    }
}

/// Platform-specific advice for an unusable GPU.
fn gpu_hint() -> String {
    if cfg!(target_os = "windows") {
        t!("err.gpu_hint.windows")
    } else if cfg!(target_os = "macos") {
        t!("err.gpu_hint.macos")
    } else {
        t!("err.gpu_hint.linux")
    }
}

/// Localized text of an error chain, without technical details.
///
/// Walks the chain: CLI context messages are already localized; a typed [`HasamiError`] is mapped
/// with [`describe`] and ends the walk; any other root cause (an English message from a library)
/// is left out, as it is a technical detail.
#[cfg(test)]
pub fn localized(err: &anyhow::Error) -> String {
    render(err).0
}

/// [`localized`] plus whether the chain has an English technical detail to show with `-v`
/// (a typed core error or a foreign root cause; CLI-only messages have none).
fn render(err: &anyhow::Error) -> (String, bool) {
    let chain: Vec<&(dyn std::error::Error + 'static)> = err.chain().collect();
    let mut parts: Vec<String> = Vec::new();
    let mut has_detail = false;
    for (i, cause) in chain.iter().enumerate() {
        if let Some(typed) = cause.downcast_ref::<HasamiError>() {
            parts.push(describe(typed));
            has_detail = true;
            break;
        }
        if i + 1 == chain.len() && chain.len() > 1 {
            has_detail = true;
            break;
        }
        parts.push(cause.to_string());
    }
    (parts.join(" "), has_detail)
}

/// `true` if running with `-v` would show more than the localized message.
pub fn has_technical_detail(err: &anyhow::Error) -> bool {
    render(err).1
}

/// Message for the user: the localized text, plus the English technical detail with `-v`.
pub fn explain(err: &anyhow::Error) -> String {
    let (message, has_detail) = render(err);
    if is_verbose() && has_detail {
        format!(
            "{message}\n  {}",
            t!("error.detail", detail = format!("{err:#}"))
        )
    } else {
        message
    }
}

/// Same as [`explain`] for a bare typed error (no `anyhow` wrapper).
pub fn explain_typed(err: &HasamiError) -> String {
    let message = describe(err);
    if is_verbose() {
        format!("{message}\n  {}", t!("error.detail", detail = err))
    } else {
        message
    }
}

#[cfg(test)]
mod tests {
    use anyhow::Context;

    use super::*;

    #[test]
    fn typed_errors_are_localized_and_the_english_detail_is_left_out() {
        let err = anyhow::Error::new(HasamiError::UnknownModel("nope".into()));
        let text = localized(&err);
        assert_eq!(text, "Unknown model `nope`. See `hasami models list`.");
        assert!(!text.contains("unknown model `nope` (see"), "{text}");
    }

    #[test]
    fn cli_context_is_followed_by_the_localized_typed_cause() {
        let err = Err::<(), _>(HasamiError::InvalidDevice("tpu".into()))
            .context("outer message")
            .unwrap_err();
        assert_eq!(
            localized(&err),
            "outer message Invalid device `tpu` (expected: auto, gpu or cpu)."
        );
    }

    #[test]
    fn untyped_root_causes_are_technical_detail() {
        let io = std::io::Error::other("boom");
        let err = Err::<(), _>(io).context("Could not read it.").unwrap_err();
        assert_eq!(localized(&err), "Could not read it.");
        // A plain message (no cause) is shown as is.
        assert_eq!(localized(&anyhow::anyhow!("plain")), "plain");
    }

    #[test]
    fn every_error_variant_has_a_localized_message() {
        use std::path::PathBuf;
        let errors = [
            HasamiError::not_implemented("upscale", "Phase 2"),
            HasamiError::io("x", std::io::Error::other("e")),
            HasamiError::NoHomeDir,
            HasamiError::InvalidDevice("x".into()),
            HasamiError::InvalidCatalog("x".into()),
            HasamiError::UnknownModel("x".into()),
            HasamiError::NoDefaultModel("x".into()),
            HasamiError::UnverifiedModel {
                id: "m".into(),
                field: "sha256",
                value: "TODO".into(),
            },
            HasamiError::ChecksumMismatch {
                id: "m".into(),
                expected: "a".into(),
                actual: "b".into(),
            },
            HasamiError::DownloadIncomplete {
                id: "m".into(),
                received: 1,
                expected: 2,
            },
            HasamiError::Runtime("x".into()),
            HasamiError::GpuUnavailable("x".into()),
            HasamiError::OutputIsInput(PathBuf::from("x")),
            HasamiError::OutputExists(PathBuf::from("x")),
            HasamiError::ModelOutput("x".into()),
            HasamiError::ModelSpecMismatch("x".into()),
            HasamiError::InvalidColor("x".into()),
            HasamiError::ModelNotInstalled(PathBuf::from("x")),
            HasamiError::InvalidOptions("x".into()),
            HasamiError::Encode("x".into()),
        ];
        for e in &errors {
            let text = describe(e);
            // A missing key would be returned as the key itself (e.g. `err.io`).
            assert!(!text.starts_with("err."), "{e:?} -> {text}");
            assert!(!text.contains('{'), "{e:?} -> {text}");
        }
    }

    #[test]
    fn phase_numbers_are_localized_but_other_text_is_not() {
        assert_eq!(phase_label("Phase 2"), "Phase 2");
        assert_eq!(phase_label("soon"), "soon");
    }
}
