//! Internationalization of the CLI (English base, Spanish translation).
//!
//! Design: two flat JSON catalogs (`locales/en.json`, `locales/es.json`) embedded in the binary
//! with `include_str!`, looked up by key, with `{name}` placeholders. No user-facing string lives
//! in the Rust code: it calls `t!("some.key", name = value)`.
//!
//! What is translated: progress, summaries, warnings, errors, and the output of `hasami doctor`
//! and `hasami models`. What is not: tracing logs (`-v`), `--help` (clap), JSON keys, MCP tool
//! names and descriptions, and `models.json`.
//!
//! Language precedence: `HASAMI_LANG`, then the global `--lang` flag, then `LC_ALL`/`LANG`, then
//! English ([`detect`]).

use std::{
    collections::HashMap,
    sync::{
        OnceLock,
        atomic::{AtomicU8, Ordering},
    },
};

use clap::ValueEnum;

const EN: &str = include_str!("../locales/en.json");
const ES: &str = include_str!("../locales/es.json");

/// Supported interface languages.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum Lang {
    /// English (base language).
    #[value(name = "en")]
    En,
    /// Spanish.
    #[value(name = "es")]
    Es,
}

impl Lang {
    pub const ALL: [Lang; 2] = [Lang::En, Lang::Es];

    pub const fn code(self) -> &'static str {
        match self {
            Lang::En => "en",
            Lang::Es => "es",
        }
    }

    /// Parses `en`, `es` and locale names such as `es_ES.UTF-8`, `en-US` or `ES`.
    /// `C`, `POSIX`, empty strings and unknown languages give `None`.
    pub fn parse(value: &str) -> Option<Lang> {
        let lower = value.trim().to_ascii_lowercase();
        let language = lower.split(['_', '-', '.', '@']).next().unwrap_or_default();
        Lang::ALL.into_iter().find(|l| l.code() == language)
    }
}

/// Environment variables that influence the language.
#[derive(Debug, Default, Clone, Copy)]
pub struct LangEnv<'a> {
    pub hasami_lang: Option<&'a str>,
    pub lc_all: Option<&'a str>,
    pub lang: Option<&'a str>,
}

/// Chooses the language. Precedence: `HASAMI_LANG` > `--lang` > `LC_ALL`/`LANG` > English.
///
/// A value that does not name a supported language is skipped, so the next source is tried.
/// For the system locale, a non-empty `LC_ALL` overrides `LANG`, as in POSIX.
pub fn detect(env: &LangEnv<'_>, flag: Option<Lang>) -> Lang {
    if let Some(lang) = env.hasami_lang.and_then(Lang::parse) {
        return lang;
    }
    if let Some(lang) = flag {
        return lang;
    }
    [env.lc_all, env.lang]
        .into_iter()
        .flatten()
        .find(|v| !v.trim().is_empty())
        .and_then(Lang::parse)
        .unwrap_or(Lang::En)
}

/// [`detect`] reading the real process environment.
pub fn detect_from_process_env(flag: Option<Lang>) -> Lang {
    let var = |name: &str| std::env::var(name).ok();
    let (hasami_lang, lc_all, lang) = (var("HASAMI_LANG"), var("LC_ALL"), var("LANG"));
    detect(
        &LangEnv {
            hasami_lang: hasami_lang.as_deref(),
            lc_all: lc_all.as_deref(),
            lang: lang.as_deref(),
        },
        flag,
    )
}

/// Parsed catalog of `lang`.
pub fn catalog(lang: Lang) -> &'static HashMap<String, String> {
    static EN_MAP: OnceLock<HashMap<String, String>> = OnceLock::new();
    static ES_MAP: OnceLock<HashMap<String, String>> = OnceLock::new();
    let (cell, source) = match lang {
        Lang::En => (&EN_MAP, EN),
        Lang::Es => (&ES_MAP, ES),
    };
    cell.get_or_init(|| {
        serde_json::from_str(source)
            .unwrap_or_else(|e| panic!("invalid {} locale catalog: {e}", lang.code()))
    })
}

static CURRENT: AtomicU8 = AtomicU8::new(0);

/// Language used by `t!`. English until [`set_current`] is called.
pub fn current() -> Lang {
    match CURRENT.load(Ordering::Relaxed) {
        1 => Lang::Es,
        _ => Lang::En,
    }
}

pub fn set_current(lang: Lang) {
    CURRENT.store(u8::from(lang == Lang::Es), Ordering::Relaxed);
}

/// Looks up `key` in `lang` (falling back to English, then to the key itself) and replaces the
/// `{name}` placeholders with `args`.
pub fn tr(lang: Lang, key: &str, args: &[(&str, String)]) -> String {
    let template = catalog(lang)
        .get(key)
        .or_else(|| catalog(Lang::En).get(key))
        .map_or(key, String::as_str);
    let mut out = template.to_owned();
    for (name, value) in args {
        out = out.replace(&format!("{{{name}}}"), value);
    }
    out
}

/// `t!("key")` or `t!("key", name = value, ...)`: localized text for the current language.
macro_rules! t {
    ($key:literal) => {
        $crate::i18n::tr($crate::i18n::current(), $key, &[])
    };
    ($key:literal, $($name:ident = $value:expr),+ $(,)?) => {
        $crate::i18n::tr(
            $crate::i18n::current(),
            $key,
            &[$((stringify!($name), ($value).to_string())),+],
        )
    };
}
pub(crate) use t;

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use super::*;

    // --- Language detection --------------------------------------------------------------

    fn detect_with(
        hasami: Option<&str>,
        flag: Option<Lang>,
        lc_all: Option<&str>,
        lang: Option<&str>,
    ) -> Lang {
        detect(
            &LangEnv {
                hasami_lang: hasami,
                lc_all,
                lang,
            },
            flag,
        )
    }

    #[test]
    fn parses_language_codes_and_locale_names() {
        for (input, expected) in [
            ("en", Some(Lang::En)),
            ("es", Some(Lang::Es)),
            ("ES", Some(Lang::Es)),
            (" es ", Some(Lang::Es)),
            ("es_ES.UTF-8", Some(Lang::Es)),
            ("es_MX", Some(Lang::Es)),
            ("es-419", Some(Lang::Es)),
            ("en_US.UTF-8", Some(Lang::En)),
            ("en_GB@euro", Some(Lang::En)),
            ("C", None),
            ("POSIX", None),
            ("", None),
            ("fr_FR.UTF-8", None),
            ("english", None),
        ] {
            assert_eq!(Lang::parse(input), expected, "{input:?}");
        }
    }

    #[test]
    fn precedence_is_env_var_then_flag_then_system_locale() {
        use Lang::{En, Es};
        // HASAMI_LANG beats --lang and the system locale.
        assert_eq!(detect_with(Some("es"), Some(En), None, Some("en_US")), Es);
        assert_eq!(
            detect_with(Some("en"), Some(Es), Some("es_ES"), Some("es_ES")),
            En
        );
        // --lang beats LC_ALL/LANG.
        assert_eq!(
            detect_with(None, Some(Es), Some("en_US"), Some("en_US")),
            Es
        );
        assert_eq!(detect_with(None, Some(En), None, Some("es_ES.UTF-8")), En);
        // LC_ALL beats LANG.
        assert_eq!(detect_with(None, None, Some("es_ES"), Some("en_US")), Es);
        assert_eq!(detect_with(None, None, Some("en_US"), Some("es_ES")), En);
        // An empty LC_ALL is ignored, as in POSIX.
        assert_eq!(detect_with(None, None, Some(""), Some("es_ES")), Es);
        // LANG alone.
        assert_eq!(detect_with(None, None, None, Some("es_ES.UTF-8")), Es);
    }

    #[test]
    fn falls_back_to_english_when_nothing_matches() {
        assert_eq!(detect_with(None, None, None, None), Lang::En);
        assert_eq!(detect_with(None, None, Some("C"), Some("es_ES")), Lang::En);
        assert_eq!(detect_with(None, None, None, Some("fr_FR.UTF-8")), Lang::En);
        assert_eq!(detect_with(None, None, None, Some("POSIX")), Lang::En);
    }

    #[test]
    fn an_unsupported_value_is_skipped_to_the_next_source() {
        // HASAMI_LANG=fr does not match: the flag decides.
        assert_eq!(
            detect_with(Some("fr"), Some(Lang::Es), None, None),
            Lang::Es
        );
        // ...and without a flag, the system locale.
        assert_eq!(detect_with(Some("fr"), None, None, Some("es_ES")), Lang::Es);
        assert_eq!(detect_with(Some(""), None, None, None), Lang::En);
    }

    // --- Catalog consistency ---------------------------------------------------------------

    fn keys(lang: Lang) -> BTreeSet<&'static str> {
        catalog(lang).keys().map(String::as_str).collect()
    }

    /// `{placeholder}` names used by a template.
    fn placeholders(template: &str) -> BTreeSet<String> {
        let mut found = BTreeSet::new();
        let mut rest = template;
        while let Some(start) = rest.find('{') {
            let Some(len) = rest[start..].find('}') else {
                break;
            };
            found.insert(rest[start + 1..start + len].to_owned());
            rest = &rest[start + len + 1..];
        }
        found
    }

    #[test]
    fn both_languages_define_exactly_the_same_keys() {
        let (en, es) = (keys(Lang::En), keys(Lang::Es));
        let missing_in_es: Vec<_> = en.difference(&es).collect();
        let missing_in_en: Vec<_> = es.difference(&en).collect();
        assert!(
            missing_in_es.is_empty(),
            "missing in es.json: {missing_in_es:?}"
        );
        assert!(
            missing_in_en.is_empty(),
            "missing in en.json: {missing_in_en:?}"
        );
    }

    #[test]
    fn translations_use_the_same_placeholders_and_are_not_empty() {
        for (key, en) in catalog(Lang::En) {
            let es = &catalog(Lang::Es)[key];
            assert!(
                !en.trim().is_empty() && !es.trim().is_empty(),
                "{key}: empty text"
            );
            assert_eq!(
                placeholders(en),
                placeholders(es),
                "{key}: the placeholders differ between en and es"
            );
        }
    }

    /// Rust sources that call `t!`.
    const SOURCES: [(&str, &str); 7] = [
        ("main.rs", include_str!("main.rs")),
        ("errors.rs", include_str!("errors.rs")),
        ("upscale_cmd.rs", include_str!("upscale_cmd.rs")),
        ("process_cmd.rs", include_str!("process_cmd.rs")),
        ("analyze_cmd.rs", include_str!("analyze_cmd.rs")),
        ("calibrate_cmd.rs", include_str!("calibrate_cmd.rs")),
        ("vectorize_cmd.rs", include_str!("vectorize_cmd.rs")),
    ];

    /// Code of a source file without its `#[cfg(test)]` module.
    fn production_code(source: &str) -> &str {
        source
            .split("#[cfg(test)]\nmod tests")
            .next()
            .unwrap_or(source)
    }

    /// Keys passed to `t!("...")` in `source` (also when rustfmt put the key on the next line).
    fn used_keys(source: &str) -> Vec<String> {
        let mut found = Vec::new();
        let bytes = source.as_bytes();
        let mut from = 0;
        while let Some(at) = source[from..].find("t!(") {
            let start = from + at;
            let after = start + 3;
            from = after;
            let preceded_by_ident =
                start > 0 && (bytes[start - 1].is_ascii_alphanumeric() || bytes[start - 1] == b'_');
            let rest = source[after..].trim_start();
            if preceded_by_ident || !rest.starts_with('"') {
                continue;
            }
            if let Some(len) = rest[1..].find('"') {
                found.push(rest[1..1 + len].to_owned());
            }
        }
        found
    }

    #[test]
    fn every_key_used_in_code_exists_in_both_catalogs() {
        for (file, source) in SOURCES {
            for key in used_keys(production_code(source)) {
                for lang in Lang::ALL {
                    assert!(
                        catalog(lang).contains_key(&key),
                        "{file}: t!(\"{key}\") has no entry in {}.json",
                        lang.code()
                    );
                }
            }
        }
    }

    #[test]
    fn there_are_no_orphan_keys() {
        let used: BTreeSet<String> = SOURCES
            .iter()
            .flat_map(|(_, source)| used_keys(production_code(source)))
            .collect();
        for lang in Lang::ALL {
            let orphans: Vec<_> = keys(lang)
                .into_iter()
                .filter(|k| !used.contains(*k))
                .collect();
            assert!(
                orphans.is_empty(),
                "keys in {}.json that no code uses: {orphans:?}",
                lang.code()
            );
        }
    }

    #[test]
    fn user_facing_macros_never_contain_hardcoded_text() {
        const MACROS: [&str; 6] = [
            "println!(",
            "eprintln!(",
            "bail!(",
            "anyhow!(",
            "write!(",
            "writeln!(",
        ];
        for (file, source) in SOURCES {
            let code = production_code(source);
            for name in MACROS {
                for (at, _) in code.match_indices(name) {
                    let ident_before = at > 0 && {
                        let c = code.as_bytes()[at - 1];
                        c.is_ascii_alphanumeric() || c == b'_'
                    };
                    if ident_before {
                        continue; // e.g. `eprintln!(` while looking for `println!(`
                    }
                    let call = &code[at + name.len()..];
                    let Some(quote) = call.find('"') else {
                        continue;
                    };
                    let before_literal = &call[..quote];
                    if before_literal.contains(')') || before_literal.contains("t!(") {
                        continue; // no literal, or the literal is the key of a `t!` call
                    }
                    let literal_end = call[quote + 1..]
                        .find('"')
                        .map_or(call.len(), |e| quote + 1 + e);
                    let literal = &call[quote + 1..literal_end];
                    assert!(
                        !has_words(literal),
                        "{file}: hardcoded user-facing text in `{name}` {literal:?}; use t!(...)"
                    );
                }
            }
        }
    }

    /// `true` if the format string has letters outside `{...}` and escapes (`\r`, `\n`).
    fn has_words(literal: &str) -> bool {
        let mut in_braces = false;
        let mut chars = literal.chars();
        while let Some(c) = chars.next() {
            match c {
                '\\' => {
                    chars.next();
                }
                '{' => in_braces = true,
                '}' => in_braces = false,
                c if !in_braces && c.is_alphabetic() => return true,
                _ => {}
            }
        }
        false
    }

    #[test]
    fn has_words_detects_text_but_not_placeholders() {
        assert!(!has_words("{}"));
        assert!(!has_words("\\r{id}: {pct:>3}%"));
        assert!(!has_words("{}\\n"));
        assert!(has_words("Hello {name}"));
        assert!(has_words("{} done"));
    }

    // --- Lookup ----------------------------------------------------------------------------

    #[test]
    fn tr_substitutes_placeholders_and_falls_back() {
        let en = tr(
            Lang::En,
            "cut.progress_start",
            &[
                ("n", "2".into()),
                ("total", "5".into()),
                ("input", "a.png".into()),
            ],
        );
        assert!(
            en.contains("[2/5]") && en.contains("a.png") && !en.contains('{'),
            "{en}"
        );
        let es = tr(
            Lang::Es,
            "cut.progress_start",
            &[
                ("n", "2".into()),
                ("total", "5".into()),
                ("input", "a.png".into()),
            ],
        );
        assert_ne!(en, es);
        assert!(es.contains("[2/5]") && es.contains("a.png"));
        // An unknown key returns the key itself, so a gap is visible rather than empty.
        assert_eq!(tr(Lang::Es, "no.such.key", &[]), "no.such.key");
    }

    #[test]
    fn current_language_defaults_to_english() {
        // `current()` is process-global and other tests assert English text, so no test switches it.
        assert_eq!(current(), Lang::En);
    }
}
