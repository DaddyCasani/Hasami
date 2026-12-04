//! `hasami analyze`: measures an image and says whether (and how) it is worth vectorizing.

use std::path::PathBuf;

use anyhow::{Result, bail};
use clap::Args;
use hasami_core::pipeline::analyze::{
    Analysis, AnalyzeThresholds, CutHint, ImageKind, Reason, analyze_with,
};
use hasami_core::pipeline::vectorize::VectorizePreset;

use crate::{calibrate_cmd, i18n::t, load_image};

#[derive(Debug, Args)]
pub struct AnalyzeArgs {
    /// Image to analyze, or a folder of images when `--labels` is given.
    pub input: PathBuf,

    /// CSV file (`file,kind`) with your own label for each image of the folder. Instead of one
    /// report, prints the accuracy, a confusion matrix and the images that were misclassified.
    #[arg(long, value_name = "CSV")]
    pub labels: Option<PathBuf>,

    /// JSON file with `AnalyzeThresholds` (any subset; the rest keep their defaults) to try other
    /// thresholds without recompiling.
    #[arg(long, value_name = "JSON")]
    pub thresholds: Option<PathBuf>,

    /// Print the result as JSON (keys are always in English) instead of text.
    #[arg(long)]
    pub json: bool,
}

pub fn run(args: AnalyzeArgs) -> Result<()> {
    let thresholds = match &args.thresholds {
        Some(path) => calibrate_cmd::load_thresholds(path)?,
        None => AnalyzeThresholds::default(),
    };
    if let Some(labels) = &args.labels {
        return calibrate_cmd::run(&args.input, labels, &thresholds, args.json);
    }
    if args.input.is_dir() {
        bail!(t!(
            "analyze.err_folder_needs_labels",
            path = args.input.display()
        ));
    }
    let img = load_image(&args.input)?.to_rgba8();
    let analysis = analyze_with(&img, &thresholds);
    if args.json {
        println!("{}", to_json(&args.input, &analysis)?);
    } else {
        print_report(&args.input, &analysis);
    }
    Ok(())
}

/// The analysis plus the input path, as pretty JSON.
pub fn to_json(path: &std::path::Path, analysis: &Analysis) -> Result<String> {
    let mut value = serde_json::to_value(analysis)?;
    if let Some(map) = value.as_object_mut() {
        map.insert(
            "path".to_owned(),
            serde_json::Value::String(path.display().to_string()),
        );
    }
    Ok(serde_json::to_string_pretty(&value)?)
}

pub fn kind_label(kind: ImageKind) -> String {
    match kind {
        ImageKind::Logo => t!("analyze.kind.logo"),
        ImageKind::FlatIllustration => t!("analyze.kind.flat_illustration"),
        ImageKind::LineArt => t!("analyze.kind.line_art"),
        ImageKind::PixelArt => t!("analyze.kind.pixel_art"),
        ImageKind::Illustration => t!("analyze.kind.illustration"),
        ImageKind::Photo => t!("analyze.kind.photo"),
        ImageKind::Uncertain => t!("analyze.kind.uncertain"),
    }
}

/// Number for display: integers without decimals, the rest with one.
fn num(v: f64) -> String {
    if (v - v.round()).abs() < 1e-9 {
        format!("{v:.0}")
    } else {
        format!("{v:.1}")
    }
}

/// The reason in the current language, from its stable code and values.
pub fn reason_text(reason: &Reason, analysis: &Analysis) -> String {
    let v = |name: &str| num(reason.values.get(name).copied().unwrap_or(0.0));
    let candidate = |i: usize| {
        analysis
            .candidates
            .get(i)
            .map_or_else(|| t!("analyze.na"), |c| kind_label(c.kind))
    };
    match reason.code.as_str() {
        "empty" => t!("analyze.reason.empty"),
        "single_color" => t!("analyze.reason.single_color"),
        "tiny" => t!(
            "analyze.reason.tiny",
            width = v("width"),
            height = v("height")
        ),
        "pixel_blocks" => t!(
            "analyze.reason.pixel_blocks",
            block_size = v("block_size"),
            exact_colors = v("exact_colors")
        ),
        "native_pixel_art" => t!(
            "analyze.reason.native_pixel_art",
            width = v("width"),
            height = v("height"),
            exact_colors = v("exact_colors")
        ),
        "noise" => t!("analyze.reason.noise", noise_level = v("noise_level")),
        "photo_not_vectorizable" => t!("analyze.reason.photo_not_vectorizable"),
        "thin_strokes" => t!(
            "analyze.reason.thin_strokes",
            ink_ratio = v("ink_ratio"),
            stroke_width = v("stroke_width")
        ),
        "few_flat_colors" => t!(
            "analyze.reason.few_flat_colors",
            palette_colors = v("palette_colors"),
            flat_block_ratio = v("flat_block_ratio")
        ),
        "plain_background" => t!(
            "analyze.reason.plain_background",
            dominant_color_ratio = v("dominant_color_ratio"),
            transparent_ratio = v("transparent_ratio")
        ),
        "flat_areas" => t!(
            "analyze.reason.flat_areas",
            palette_colors = v("palette_colors"),
            flat_block_ratio = v("flat_block_ratio")
        ),
        "no_flat_areas" => t!(
            "analyze.reason.no_flat_areas",
            flat_block_ratio = v("flat_block_ratio")
        ),
        "soft_gradients" => t!(
            "analyze.reason.soft_gradients",
            soft_gradient_ratio = v("soft_gradient_ratio")
        ),
        "illustration_regions" => t!(
            "analyze.reason.illustration_regions",
            flat_block_ratio = v("flat_block_ratio"),
            noise_level = v("noise_level"),
            soft_gradient_ratio = v("soft_gradient_ratio")
        ),
        "illustration_heavy_svg" => t!(
            "analyze.reason.illustration_heavy_svg",
            min_colors = v("min_colors"),
            max_colors = v("max_colors")
        ),
        "mixed_signals" => t!(
            "analyze.reason.mixed_signals",
            flat_block_ratio = v("flat_block_ratio"),
            noise_level = v("noise_level"),
            soft_gradient_ratio = v("soft_gradient_ratio")
        ),
        "mixed_content" => t!(
            "analyze.reason.mixed_content",
            grid = v("grid"),
            photo_tiles = v("photo_tiles"),
            drawing_tiles = v("drawing_tiles"),
            disagreement = v("disagreement")
        ),
        "close_call" => t!(
            "analyze.reason.close_call",
            first = candidate(0),
            second = candidate(1)
        ),
        // A code from a newer core: show its English sentence rather than nothing.
        _ => reason.message.clone(),
    }
}

/// The cut hint in the current language, from its stable code and values.
pub fn cut_hint_text(hint: &CutHint, analysis: &Analysis) -> String {
    let v = |name: &str| num(hint.values.get(name).copied().unwrap_or(0.0));
    match hint.code.as_str() {
        "use_key" => t!(
            "analyze.hint.use_key",
            color = analysis.solid_background.color,
            coverage = v("coverage")
        ),
        "use_shadow_lift" => t!(
            "analyze.hint.use_shadow_lift",
            dark_near_bg_ratio = v("dark_near_bg_ratio")
        ),
        "compare_anime_models" => t!("analyze.hint.compare_anime_models"),
        _ => hint.message.clone(),
    }
}

/// One line per reading of an uncertain image (the two best candidates): the flow to follow if
/// that reading is the right one.
pub fn flows(analysis: &Analysis) -> Vec<String> {
    analysis
        .candidates
        .iter()
        .take(2)
        .map(|c| match c.recommended_preset {
            None => t!("analyze.flow.raster", kind = kind_label(c.kind)),
            Some(preset @ VectorizePreset::Illustration) => t!(
                "analyze.flow.vector_heavy",
                kind = kind_label(c.kind),
                preset = preset.as_str()
            ),
            Some(preset) => t!(
                "analyze.flow.vector",
                kind = kind_label(c.kind),
                preset = preset.as_str()
            ),
        })
        .collect()
}

fn yes_no(b: bool) -> String {
    if b { t!("common.yes") } else { t!("common.no") }
}

fn pct(v: f64) -> String {
    format!("{:.1}", v * 100.0)
}

fn print_report(path: &std::path::Path, a: &Analysis) {
    let s = &a.stats;
    println!(
        "{}",
        t!(
            "analyze.header",
            path = path.display(),
            width = s.width,
            height = s.height
        )
    );
    println!(
        "{}",
        t!(
            "analyze.kind",
            kind = kind_label(a.kind),
            confidence = format!("{:.0}", a.confidence * 100.0)
        )
    );
    if a.kind == ImageKind::Uncertain {
        println!("{}", t!("analyze.vectorizable_uncertain"));
        println!("{}", t!("analyze.uncertain_title"));
        for flow in flows(a) {
            println!("  - {flow}");
        }
    } else {
        match a.recommended_preset {
            Some(preset) if a.vectorizable => println!(
                "{}",
                t!("analyze.vectorizable_yes", preset = preset.as_str())
            ),
            _ => {
                println!("{}", t!("analyze.vectorizable_no"));
                println!("{}", t!("analyze.alternative"));
            }
        }
    }

    println!();
    println!("{}", t!("analyze.reasons_title"));
    for reason in &a.reasons {
        println!("  - {}", reason_text(reason, a));
    }

    println!();
    println!("{}", t!("analyze.stats_title"));
    println!(
        "  {}",
        t!(
            "analyze.stat.alpha",
            alpha = yes_no(s.has_alpha),
            transparent = pct(s.transparent_ratio)
        )
    );
    let exact = if s.exact_colors_capped {
        format!("{}+", s.exact_colors)
    } else {
        s.exact_colors.to_string()
    };
    println!(
        "  {}",
        t!(
            "analyze.stat.colors",
            palette = s.palette_colors,
            exact = exact
        )
    );
    println!(
        "  {}",
        t!(
            "analyze.stat.entropy",
            value = format!("{:.1}", s.color_entropy)
        )
    );
    println!(
        "  {}",
        t!("analyze.stat.dominant", value = pct(s.dominant_color_ratio))
    );
    println!(
        "  {}",
        t!(
            "analyze.stat.edges",
            density = pct(s.edge_density),
            sharpness = pct(s.edge_sharpness)
        )
    );
    println!(
        "  {}",
        t!(
            "analyze.stat.areas",
            flat = pct(s.flat_block_ratio),
            smooth = pct(s.smooth_block_ratio),
            busy = pct(s.busy_block_ratio)
        )
    );
    println!(
        "  {}",
        t!(
            "analyze.stat.gradient",
            soft = pct(s.soft_gradient_ratio),
            blockiness = format!("{:.2}", s.jpeg_blockiness)
        )
    );
    println!(
        "  {}",
        t!(
            "analyze.stat.noise",
            value = format!("{:.1}", s.noise_level)
        )
    );
    let stroke = s
        .stroke_width
        .map_or_else(|| t!("analyze.na"), |w| format!("{w:.1}"));
    println!(
        "  {}",
        t!(
            "analyze.stat.ink",
            ink = pct(s.ink_ratio),
            two_tone = pct(s.two_tone_ratio),
            stroke = stroke
        )
    );
    println!(
        "  {}",
        t!(
            "analyze.stat.blocks",
            size = s.block_size,
            change = pct(s.block_change_ratio)
        )
    );
    let sb = &a.solid_background;
    println!(
        "  {}",
        t!(
            "analyze.stat.solid_bg",
            color = sb.color,
            coverage = pct(sb.border_coverage),
            dispersion = format!("{:.3}", sb.border_dispersion),
            uniform = yes_no(sb.uniform)
        )
    );
    let lc = &a.low_contrast_subject;
    println!(
        "  {}",
        t!(
            "analyze.stat.low_contrast",
            mean_luma = format!("{:.2}", lc.mean_luma),
            dark_ratio = pct(lc.dark_ratio),
            near_bg = pct(lc.dark_near_bg_ratio),
            detected = yes_no(lc.detected)
        )
    );

    if !a.cut_hints.is_empty() {
        println!();
        println!("{}", t!("analyze.cut_hints_title"));
        for hint in &a.cut_hints {
            println!("  - {}", cut_hint_text(hint, a));
        }
    }
}

#[cfg(test)]
mod tests {
    use hasami_core::pipeline::analyze::{CUT_HINT_CODES, REASON_CODES};
    use image::{Rgba, RgbaImage};

    use super::*;
    use crate::i18n::{Lang, tr};

    #[test]
    fn every_reason_code_has_a_localized_text() {
        // Candidates give `close_call` the kind names it prints.
        let analysis = hasami_core::pipeline::analyze::analyze(&RgbaImage::from_pixel(
            32,
            32,
            Rgba([10, 20, 30, 255]),
        ));
        let mut analysis = analysis;
        analysis.candidates = vec![
            hasami_core::pipeline::analyze::Candidate {
                kind: ImageKind::Photo,
                score: 0.0,
                vectorizable: false,
                recommended_preset: None,
            },
            hasami_core::pipeline::analyze::Candidate {
                kind: ImageKind::Illustration,
                score: 0.0,
                vectorizable: true,
                recommended_preset: Some(VectorizePreset::Illustration),
            },
        ];
        for code in REASON_CODES {
            let reason = Reason {
                code: code.to_owned(),
                message: "SENTINEL".to_owned(),
                values: std::collections::BTreeMap::new(),
            };
            let text = reason_text(&reason, &analysis);
            assert_ne!(
                text, "SENTINEL",
                "`{code}` falls through to the English message"
            );
            assert!(
                !text.contains('{'),
                "`{code}`: unfilled placeholder in {text:?}"
            );
        }
        for code in CUT_HINT_CODES {
            let hint = CutHint {
                code: code.to_owned(),
                message: "SENTINEL".to_owned(),
                values: std::collections::BTreeMap::new(),
            };
            let text = cut_hint_text(&hint, &analysis);
            assert_ne!(text, "SENTINEL", "`{code}` falls through");
            assert!(
                !text.contains('{'),
                "`{code}`: unfilled placeholder in {text:?}"
            );
        }
    }

    #[test]
    fn spanish_catalog_covers_the_kind_labels_and_reasons() {
        for key in [
            "analyze.kind.logo",
            "analyze.kind.flat_illustration",
            "analyze.kind.line_art",
            "analyze.kind.pixel_art",
            "analyze.kind.illustration",
            "analyze.kind.photo",
            "analyze.kind.uncertain",
        ] {
            assert_ne!(tr(Lang::Es, key, &[]), key);
        }
        assert_eq!(
            tr(
                Lang::Es,
                "analyze.kind",
                &[("kind", "x".into()), ("confidence", "9".into())]
            ),
            "Tipo: x (confianza 9 %)"
        );
        assert_eq!(
            tr(
                Lang::En,
                "analyze.kind",
                &[("kind", "x".into()), ("confidence", "9".into())]
            ),
            "Type: x (confidence 9 %)"
        );
    }

    #[test]
    fn json_keys_are_english_and_include_the_path() {
        let img = RgbaImage::from_pixel(32, 32, Rgba([255, 0, 0, 255]));
        let analysis = hasami_core::pipeline::analyze::analyze(&img);
        let json = to_json(std::path::Path::new("in.png"), &analysis).unwrap();
        let v: serde_json::Value = serde_json::from_str(&json).unwrap();
        for key in [
            "path",
            "kind",
            "vectorizable",
            "confidence",
            "recommended_preset",
            "reasons",
            "solid_background",
            "low_contrast_subject",
            "cut_hints",
            "stats",
        ] {
            assert!(v.get(key).is_some(), "missing key {key}");
        }
        for key in ["color", "border_coverage", "border_dispersion", "uniform"] {
            assert!(
                v["solid_background"].get(key).is_some(),
                "missing solid_background.{key}"
            );
        }
        for key in ["mean_luma", "dark_ratio", "dark_near_bg_ratio", "detected"] {
            assert!(
                v["low_contrast_subject"].get(key).is_some(),
                "missing low_contrast_subject.{key}"
            );
        }
        assert_eq!(v["path"], "in.png");
        assert_eq!(v["kind"], "logo");
        assert_eq!(v["recommended_preset"], "logo");
    }

    #[test]
    fn a_folder_needs_labels() {
        let dir = tempfile::tempdir().unwrap();
        let err = run(AnalyzeArgs {
            input: dir.path().to_path_buf(),
            labels: None,
            thresholds: None,
            json: false,
        })
        .unwrap_err();
        assert!(err.to_string().contains("--labels"));
    }

    #[test]
    fn an_uncertain_photo_or_illustration_recommends_both_flows() {
        use hasami_core::pipeline::analyze::Candidate;
        let mut analysis = hasami_core::pipeline::analyze::analyze(&RgbaImage::from_pixel(
            32,
            32,
            Rgba([10, 20, 30, 255]),
        ));
        analysis.kind = ImageKind::Uncertain;
        analysis.candidates = vec![
            Candidate {
                kind: ImageKind::Photo,
                score: 0.02,
                vectorizable: false,
                recommended_preset: None,
            },
            Candidate {
                kind: ImageKind::Illustration,
                score: 0.01,
                vectorizable: true,
                recommended_preset: Some(VectorizePreset::Illustration),
            },
        ];
        let flows = flows(&analysis);
        assert_eq!(flows.len(), 2);
        assert!(
            flows[0].contains("hasami cut") && flows[0].contains("WebP"),
            "{flows:?}"
        );
        assert!(
            flows[1].contains("--preset illustration") && flows[1].contains("large"),
            "{flows:?}"
        );
    }
}
