//! On/off switches, and variables that take one of a few words, read from
//! the environment.
//!
//! The switch words: `1`, `on`, `true` and `yes` turn a switch on; `0`,
//! `off`, `false`, `no` and an empty value turn it off. Any other value turns
//! the switch on, with a warning -- except a value that is not text at all,
//! which reads as off with a warning rather than being lossily decoded into
//! an unknown word (a lossy decode can only substitute U+FFFD, so it could
//! never decode into an on word; it only flipped non-text off values on).
//! A switch whose unset value is its reader's default ([`asked`]) keeps that
//! default for an empty value, and for any other value or one that is not
//! text (those two with a warning). A word variable ([`word`]) takes one of
//! the words its reader lists, and a numeric variable ([`number`]) parses as
//! `T` or warns and keeps its caller's default. All ignore case, and
//! surrounding whitespace, which cmd keeps: `set LARP_X=0 && ...` stores
//! `"0 "`. Switches and numbers also ignore one pair of surrounding double
//! quotes (`set LARP_X="0"` stores `"0"`), as the config paths in
//! [`crate::config`] do.

use std::ffi::OsStr;

/// Read the switch `name` from the environment: off when unset or an off
/// word, on for an on word, and on with a warning for any other value. Each
/// call reads the variable again and warns again, so a caller that needs a
/// fixed answer caches it.
pub fn on(name: &str) -> bool {
    value_on(name, std::env::var_os(name).as_deref())
}

/// Read a switch from a value already read, as [`on`] does; `name` is only
/// for the warning. For a reader that keeps its own value parser (for
/// example a `controls.ini` switch), so such a value takes the same
/// on/off/unknown policy as an environment variable instead of a second
/// local one.
pub fn value_on(name: &str, value: Option<&OsStr>) -> bool {
    match said(value) {
        Said::Unset | Said::Off => false,
        Said::On => true,
        Said::Unknown(value) => {
            tracing::warn!("{name}: {value:?} is not a switch word, read as on; use 1 or 0");
            true
        }
        Said::NonUtf8(value) => {
            tracing::warn!("{name}: {value:?} is not Unicode text, read as off; use 1 or 0");
            false
        }
    }
}

/// Read a switch whose unset value has a default of the caller's (a
/// three-state switch): `Some(true)` for an on word, `Some(false)` for an
/// off word, `None` when unset or empty (a value blanked to clear it), and
/// `None` with a warning for any other value or one that is not text.
pub fn asked(name: &str) -> Option<bool> {
    asked_in(name, std::env::var_os(name).as_deref())
}

/// [`asked`] of a value already read; `name` is only for the warning.
pub fn asked_in(name: &str, value: Option<&OsStr>) -> Option<bool> {
    if value
        .and_then(OsStr::to_str)
        .is_some_and(|v| unquoted_once(v).is_empty())
    {
        return None;
    }
    match said(value) {
        Said::Unset => None,
        Said::Off => Some(false),
        Said::On => Some(true),
        Said::Unknown(value) => {
            tracing::warn!(
                "{name}: {value:?} is not a switch word, its default is kept; use 1 or 0"
            );
            None
        }
        Said::NonUtf8(value) => {
            tracing::warn!(
                "{name}: {value:?} is not Unicode text, its default is kept; use 1 or 0"
            );
            None
        }
    }
}

/// Read the word variable `name` from the environment: the one of `words`
/// it is set to, `None` when unset or empty, and `None` with a warning for
/// any other value (the caller decides what `None` means). Each call reads the variable again and warns again, so
/// a caller that needs a fixed answer caches it.
pub fn word<'a>(name: &str, words: &[&'a str]) -> Option<&'a str> {
    word_in(name, std::env::var_os(name).as_deref(), words)
}

/// Match a trimmed, case-insensitive word without warning. Use this when other
/// values are meaningful to the caller (for example, a path with a `0` sentinel).
pub fn match_word<'a>(value: &str, words: &[&'a str]) -> Option<&'a str> {
    let said = value.trim();
    if said.is_empty() {
        return None;
    }
    words
        .iter()
        .copied()
        .find(|word| word.eq_ignore_ascii_case(said))
}

/// Read a word variable from a value already read, as [`word`] does; `name`
/// is only for the warning. For a reader that keeps its own value parser.
pub fn word_in<'a>(name: &str, value: Option<&OsStr>, words: &[&'a str]) -> Option<&'a str> {
    let raw = value?;
    let lossy = raw.to_string_lossy();
    let said = lossy.trim();
    if said.is_empty() {
        return None;
    }
    let found = match_word(said, words);
    if found.is_none() {
        let list = words.join(", ");
        tracing::warn!("{name}: {raw:?} is none of {list}; ignored");
    }
    found
}

/// Read an opt-in switch that is enabled only by `word`. The usual off words
/// disable it; case and surrounding whitespace are ignored, and unknown
/// values are ignored with a warning.
pub fn exact_on(name: &str, word: &str) -> bool {
    exact_on_in(name, std::env::var_os(name).as_deref(), word)
}

fn exact_on_in(name: &str, value: Option<&OsStr>, word: &str) -> bool {
    let [a, b, c, d] = OFF_WORDS;
    let accepted = [word, a, b, c, d];
    word_in(name, value, &accepted).is_some_and(|found| found.eq_ignore_ascii_case(word))
}

/// Read the numeric variable `name` from the environment: `Some(n)` when it
/// parses as `T`, `None` when unset or empty, and `None` with a warning for
/// any other value or one that is not text (the caller supplies its default
/// and any range clamp). Surrounding whitespace and one pair of surrounding
/// double quotes are ignored, as in [`asked`]. Each call reads the variable
/// again and warns again, so a caller that needs a fixed answer caches it.
pub fn number<T: std::str::FromStr>(name: &str) -> Option<T> {
    number_in(name, std::env::var_os(name).as_deref())
}

/// [`number`] of a value already read; `name` is only for the warning.
pub fn number_in<T: std::str::FromStr>(name: &str, value: Option<&OsStr>) -> Option<T> {
    let raw = value?;
    let Some(text) = raw.to_str() else {
        tracing::warn!("{name}: {raw:?} is not Unicode text, its default is kept");
        return None;
    };
    let trimmed = unquoted_once(text);
    if trimmed.is_empty() {
        return None;
    }
    match trimmed.parse::<T>() {
        Ok(n) => Some(n),
        Err(_) => {
            tracing::warn!("{name}: {raw:?} is not a valid number, its default is kept");
            None
        }
    }
}

/// What a switch's raw value says.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Said<'a> {
    Unset,
    Off,
    On,
    Unknown(&'a OsStr),
    /// The value is not text (`to_str` failed: invalid UTF-8, or on
    /// Windows unpaired surrogates). Kept apart from [`Said::Unknown`] so
    /// [`value_on`] can read it as off: a lossy decode of e.g. `0\xFF`
    /// (`"0\u{FFFD}"`) is no switch word either, and reading that as on
    /// flipped an off value on.
    NonUtf8(&'a OsStr),
}

/// One pair of surrounding double quotes gone, and the spaces inside them:
/// `set LARP_X="0"` stores `"0"` (as the config paths do, in
/// [`crate::config`]). An unpaired quote is left alone.
fn unquoted_once(value: &str) -> &str {
    let value = value.trim();
    value
        .strip_prefix('"')
        .and_then(|rest| rest.strip_suffix('"'))
        .map_or(value, str::trim)
}

/// Classify a switch's raw value (see the module docs).
fn said(value: Option<&OsStr>) -> Said<'_> {
    let Some(value) = value else {
        return Said::Unset;
    };
    let Some(text) = value.to_str() else {
        return Said::NonUtf8(value);
    };
    let text = unquoted_once(text);
    match on_off(text) {
        Some(true) => Said::On,
        Some(false) => Said::Off,
        None if text.is_empty() => Said::Off,
        None => Said::Unknown(value),
    }
}

/// A switch value with surrounding whitespace and one pair of surrounding
/// double quotes gone, as the runtime switch reads it: `set LARP_X="0"` stores `"0"`,
/// and the runtime switch reads that as `0`. For a per-frame reader that
/// must classify the same value the way [`value_on`] does, without warning
/// on every frame.
pub fn unquoted(text: &str) -> &str {
    unquoted_once(text)
}

/// What `text` says as a switch word, with no warning: `Some(true)` for an
/// on word, `Some(false)` for an off word, `None` for anything else (an
/// empty value included). For a reader whose variable takes other values
/// beside the switch words, as a list.
pub fn on_off(text: &str) -> Option<bool> {
    let word = text.trim().to_ascii_lowercase();
    if ON_WORDS.contains(&word.as_str()) {
        Some(true)
    } else if OFF_WORDS.contains(&word.as_str()) {
        Some(false)
    } else {
        None
    }
}

/// The words that turn a switch on, and off (besides an empty value), in
/// lower case. The module docs above and the rows in
/// `docs/environment-variables.md` spell the words out too.
const ON_WORDS: [&str; 4] = ["1", "on", "true", "yes"];
/// See [`ON_WORDS`].
const OFF_WORDS: [&str; 4] = ["0", "off", "false", "no"];

#[cfg(test)]
mod tests {
    use super::{
        Said, asked_in, exact_on_in, match_word, number_in, on_off, said, unquoted, value_on,
        word_in,
    };
    use std::ffi::OsStr;

    struct WarnLines(std::sync::Arc<std::sync::Mutex<Vec<String>>>);

    impl tracing::Subscriber for WarnLines {
        fn register_callsite(
            &self,
            metadata: &'static tracing::Metadata<'static>,
        ) -> tracing::subscriber::Interest {
            if *metadata.level() <= tracing::Level::WARN {
                tracing::subscriber::Interest::sometimes()
            } else {
                tracing::subscriber::Interest::never()
            }
        }

        fn enabled(&self, metadata: &tracing::Metadata<'_>) -> bool {
            *metadata.level() <= tracing::Level::WARN
        }

        fn new_span(&self, _: &tracing::span::Attributes<'_>) -> tracing::span::Id {
            tracing::span::Id::from_u64(1)
        }

        fn record(&self, _: &tracing::span::Id, _: &tracing::span::Record<'_>) {}

        fn record_follows_from(&self, _: &tracing::span::Id, _: &tracing::span::Id) {}

        fn event(&self, event: &tracing::Event<'_>) {
            if *event.metadata().level() != tracing::Level::WARN {
                return;
            }
            struct Text(String);
            impl tracing::field::Visit for Text {
                fn record_debug(
                    &mut self,
                    field: &tracing::field::Field,
                    value: &dyn std::fmt::Debug,
                ) {
                    if !self.0.is_empty() {
                        self.0.push(' ');
                    }
                    self.0.push_str(&format!("{}={value:?}", field.name()));
                }
            }
            let mut text = Text(String::new());
            event.record(&mut text);
            self.0
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .push(text.0);
        }

        fn enter(&self, _: &tracing::span::Id) {}

        fn exit(&self, _: &tracing::span::Id) {}
    }

    fn capture_warns<T>(f: impl FnOnce() -> T) -> (T, Vec<String>) {
        let lines = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let got = tracing::subscriber::with_default(WarnLines(lines.clone()), f);
        let lines = lines.lock().unwrap_or_else(|e| e.into_inner()).clone();
        (got, lines)
    }

    fn said_str(value: &str) -> Said<'_> {
        said(Some(OsStr::new(value)))
    }

    /// A three-state switch: the words, unset for the caller's default, and
    /// an unknown value left to that default too.
    #[test]
    fn asked_reads_three_states() {
        let asked = |v: Option<&str>| asked_in("A_SWITCH", v.map(OsStr::new));
        assert_eq!(asked(None), None);
        assert_eq!(asked(Some(" ON ")), Some(true));
        assert_eq!(asked(Some("yes")), Some(true));
        assert_eq!(asked(Some("0 ")), Some(false));
        assert_eq!(asked(Some("")), None);
        assert_eq!(asked(Some("  ")), None);
        assert_eq!(asked(Some("maybe")), None);
        for on in super::ON_WORDS {
            assert_eq!(asked(Some(on)), Some(true), "{on:?}");
        }
        for off in super::OFF_WORDS {
            assert_eq!(asked(Some(off)), Some(false), "{off:?}");
        }
        // One pair of surrounding quotes goes, as for any switch; quotes
        // around nothing are an empty value.
        assert_eq!(asked(Some("\"0\"")), Some(false));
        assert_eq!(asked(Some(" \"on\" ")), Some(true));
        assert_eq!(asked(Some("\"\"")), None);
        assert_eq!(asked(Some("\" \"")), None);
    }

    /// One pair of surrounding quotes goes, spaces inside them included;
    /// an unpaired quote is left alone, and a second pair is kept.
    #[test]
    fn unquoted_strips_one_quote_pair() {
        assert_eq!(unquoted("\"0\""), "0");
        assert_eq!(unquoted(" \"on\" "), "on");
        assert_eq!(unquoted("\"\""), "");
        assert_eq!(unquoted("\" \""), "");
        assert_eq!(unquoted("\"0"), "\"0");
        assert_eq!(unquoted("0\""), "0\"");
        assert_eq!(unquoted("\"\"0\"\""), "\"0\"");
        assert_eq!(unquoted(" 0 "), "0");
    }

    /// A value that is not text keeps the caller's default, as an unknown
    /// word does.
    #[cfg(unix)]
    #[test]
    fn asked_keeps_the_default_for_a_value_that_is_not_utf8() {
        use std::os::unix::ffi::OsStrExt;
        for bytes in [&b"0\xFF"[..], b"\xFF", b"1\xFF"] {
            assert_eq!(
                asked_in("A_SWITCH", Some(OsStr::from_bytes(bytes))),
                None,
                "{bytes:?}"
            );
        }
    }

    /// As above, for a value with a lone surrogate.
    #[cfg(windows)]
    #[test]
    fn asked_keeps_the_default_for_a_value_that_is_not_utf16_text() {
        use std::os::windows::ffi::OsStringExt;
        for wide in [&[0x30, 0xD800][..], &[0xD800][..], &[0x31, 0xD800][..]] {
            let value = std::ffi::OsString::from_wide(wide);
            assert_eq!(asked_in("A_SWITCH", Some(&value)), None, "{wide:?}");
        }
    }

    /// The words alone, for a reader with values of its own: no empty value,
    /// nothing else.
    #[test]
    fn on_off_reads_only_the_words() {
        for on in super::ON_WORDS {
            assert_eq!(
                on_off(&format!(" {} ", on.to_ascii_uppercase())),
                Some(true),
                "{on:?}"
            );
        }
        for off in super::OFF_WORDS {
            assert_eq!(on_off(off), Some(false), "{off:?}");
        }
        for other in ["", " ", "all", "none", "c10e7d95d8266d2a", "maybe"] {
            assert_eq!(on_off(other), None, "{other:?}");
        }
    }

    #[test]
    fn unset_is_unset() {
        assert_eq!(said(None), Said::Unset);
    }

    #[test]
    fn off_words() {
        for value in [
            "0", "", "off", "OFF", "false", "No", " 0", "0 ", "0\r", " off ",
        ] {
            assert_eq!(
                said_str(value),
                Said::Off,
                "{value:?} should be an off word"
            );
        }
    }

    #[test]
    fn on_words() {
        for value in ["1", "on", "yes", "TRUE", " 1 "] {
            assert_eq!(said_str(value), Said::On, "{value:?} should be an on word");
        }
    }

    #[test]
    fn other_values_are_unknown() {
        // Near the words, but none of them: a word added to a list fails here.
        let near = ["y", "n", "t", "f", "enable", "enabled"];
        let others = ["2", "00", "offline", "disabled", "\"0", "0\"", "\""];
        for value in others.into_iter().chain(near) {
            assert_eq!(
                said_str(value),
                Said::Unknown(OsStr::new(value)),
                "{value:?} should not be a switch word"
            );
        }
    }

    #[test]
    fn one_pair_of_surrounding_double_quotes_is_ignored() {
        // `set LARP_X="0"` stores `"0"`; the quotes are not part of the word.
        for value in ["\"0\"", "\"off\"", " \"0\" ", "\" 0 \"", "\"\"", "\"NO\""] {
            assert_eq!(
                said_str(value),
                Said::Off,
                "{value:?} should be an off word once its quotes are gone"
            );
        }
        for value in ["\"1\"", "\"yes\"", " \"1\" "] {
            assert_eq!(
                said_str(value),
                Said::On,
                "{value:?} should be an on word once its quotes are gone"
            );
        }
        // Only one pair goes: a second pair is part of the value.
        assert_eq!(said_str("\"\"0\"\""), Said::Unknown(OsStr::new("\"\"0\"\"")));
        assert_eq!(said_str("\"garbage\""), Said::Unknown(OsStr::new("\"garbage\"")));
        assert!(
            !value_on("LARP_TEST", Some(OsStr::new("\"0\""))),
            "\"0\" (quoted) reads as off, not as an unknown word read as on"
        );
    }

    #[cfg(unix)]
    #[test]
    fn on_reads_a_value_that_is_not_utf8_as_off() {
        use std::os::unix::ffi::OsStrExt;
        for bytes in [&b"0\xFF"[..], b"\xFF", b"0\xFF1"] {
            let value = OsStr::from_bytes(bytes);
            assert_eq!(
                said(Some(value)),
                Said::NonUtf8(value),
                "{bytes:?} is not text, so it is no switch word"
            );
            assert!(
                !value_on("LARP_TEST", Some(value)),
                "{bytes:?} reads as off, not as an unknown word read as on"
            );
        }
    }

    #[cfg(windows)]
    #[test]
    fn on_reads_a_value_that_is_not_utf16_text_as_off() {
        use std::os::windows::ffi::OsStringExt;
        // `0` with a lone surrogate in it, a lone surrogate alone, and
        // `0`, a lone surrogate, `1`.
        for wide in [&[0x30, 0xD800][..], &[0xD800][..], &[0x30, 0xD800, 0x31][..]] {
            let value = std::ffi::OsString::from_wide(wide);
            assert_eq!(
                said(Some(&value)),
                Said::NonUtf8(&value),
                "{wide:?} is not text, so it is no switch word"
            );
            assert!(
                !value_on("LARP_TEST", Some(&value)),
                "{wide:?} reads as off, not as an unknown word read as on"
            );
        }
    }

    #[test]
    fn on_reads_unset_and_off_words_as_off_and_anything_else_as_on() {
        let on = |value: Option<&str>| value_on("LARP_TEST", value.map(OsStr::new));
        assert!(!on(None), "unset");
        assert!(!on(Some("0")), "\"0\", the documented off");
        assert!(!on(Some("")), "empty");
        assert!(on(Some("1")), "\"1\"");
        assert!(on(Some("garbage")), "an unknown word reads as on");
    }

    #[test]
    fn exact_on_only_accepts_its_word_and_trims_cmd_padding() {
        let on = |value: Option<&str>| exact_on_in("LARP_TEST", value.map(OsStr::new), "1");
        assert!(on(Some("1")));
        assert!(on(Some(" 1 ")));
        for value in [
            None,
            Some(""),
            Some("0 "),
            Some("off"),
            Some("false"),
            Some("no"),
            Some("true"),
            Some("yes"),
            Some("2"),
        ] {
            assert!(!on(value), "{value:?} must not enable an exact-word switch");
        }
    }

    #[cfg(unix)]
    #[test]
    fn exact_on_reads_a_value_that_is_not_utf8_as_off() {
        use std::os::unix::ffi::OsStrExt;
        let value = OsStr::from_bytes(b"1\xff");
        assert!(!exact_on_in("LARP_TEST", Some(value), "1"));
    }

    #[cfg(windows)]
    #[test]
    fn exact_on_reads_a_value_that_is_not_utf16_text_as_off() {
        use std::os::windows::ffi::OsStringExt;
        // `1` with a lone surrogate in it.
        let value = std::ffi::OsString::from_wide(&[0x31, 0xD800]);
        assert!(!exact_on_in("LARP_TEST", Some(&value), "1"));
    }

    const WORDS: &[&str] = &["fast", "title", "free"];

    fn word_str(value: &str) -> Option<&'static str> {
        word_in("LARP_TEST", Some(OsStr::new(value)), WORDS)
    }

    #[test]
    fn match_word_trims_and_ignores_ascii_case_without_warning() {
        assert_eq!(match_word(" OFF ", &["0", "off"]), Some("off"));
        assert_eq!(match_word("FALSE", &["false", "no"]), Some("false"));
        assert_eq!(match_word(" 0 ", &["0"]), Some("0"));
        assert_eq!(match_word("C:\\logs", &["0"]), None);
        assert_eq!(match_word(" ", &["0"]), None);
    }

    #[test]
    fn word_unset_and_empty_are_none() {
        assert_eq!(word_in("LARP_TEST", None, WORDS), None, "unset");
        for value in ["", " ", "\r\n"] {
            assert_eq!(word_str(value), None, "{value:?} reads as unset");
        }
    }

    #[test]
    fn word_finds_each_listed_word_whatever_its_case_and_padding() {
        for (value, word) in [
            ("fast", "fast"),
            ("title", "title"),
            ("free", "free"),
            ("FREE", "free"),
            ("FAST", "fast"),
            ("Title", "title"),
            (" free ", "free"),
            ("free\r", "free"),
        ] {
            assert_eq!(word_str(value), Some(word), "{value:?} should be {word:?}");
        }
    }

    #[test]
    fn word_reads_other_values_as_unset() {
        // `fre` and `freely` are near the word `free`; `1` is a switch word,
        // not one of these.
        for value in ["fre", "freely", "fast title", "\"free\"", "1", "0"] {
            assert_eq!(word_str(value), None, "{value:?} should not be a word");
        }
    }

    #[cfg(unix)]
    #[test]
    fn word_reads_a_value_that_is_not_utf8_as_unset() {
        use std::os::unix::ffi::OsStrExt;
        let value = OsStr::from_bytes(b"fre\xffe");
        assert_eq!(word_in("LARP_TEST", Some(value), WORDS), None);
    }

    #[cfg(windows)]
    #[test]
    fn word_reads_a_value_that_is_not_utf16_text_as_unset() {
        use std::os::windows::ffi::OsStringExt;
        // `free` with a lone surrogate in it.
        let value = std::ffi::OsString::from_wide(&[0x66, 0x72, 0xD800, 0x65, 0x65]);
        assert_eq!(word_in("LARP_TEST", Some(&value), WORDS), None);
    }

    #[test]
    fn word_with_no_words_reads_everything_as_unset() {
        assert_eq!(word_in("LARP_TEST", Some(OsStr::new("fast")), &[]), None);
    }

    #[test]
    fn word_warns_on_unknown_values_and_ignores_them() {
        let (found, warns) = capture_warns(|| word_in("LARP_TEST", Some(OsStr::new("fast")), WORDS));
        assert_eq!(found, Some("fast"));
        assert!(warns.is_empty(), "valid word warned: {warns:?}");

        let (empty, warns) = capture_warns(|| word_in("LARP_TEST", Some(OsStr::new("")), WORDS));
        assert_eq!(empty, None);
        assert!(warns.is_empty(), "empty value warned: {warns:?}");

        let (bad, warns) = capture_warns(|| word_in("LARP_TEST", Some(OsStr::new("invalid")), WORDS));
        assert_eq!(bad, None);
        assert_eq!(warns.len(), 1, "expected 1 warning: {warns:?}");
        assert!(warns[0].contains("LARP_TEST"), "{warns:?}");
        assert!(warns[0].contains("invalid"), "{warns:?}");
        assert!(warns[0].contains("fast, title, free"), "{warns:?}");
    }

    #[test]
    fn number_reads_valid_values_unset_and_empty_without_warning() {
        let (unset, warns) = capture_warns(|| number_in::<i32>("LARP_TEST", None));
        assert_eq!(unset, None);
        assert!(warns.is_empty(), "{warns:?}");

        for blank in ["", "  ", "\"\"", "\" \""] {
            let (got, warns) =
                capture_warns(|| number_in::<i32>("LARP_TEST", Some(OsStr::new(blank))));
            assert_eq!(got, None, "{blank:?}");
            assert!(warns.is_empty(), "{blank:?} warned: {warns:?}");
        }

        for (raw, expected) in [
            ("0", 0),
            ("-1", -1),
            (" 2 ", 2),
            ("\"-5\"", -5),
            (" \"42\" ", 42),
            ("-1\r", -1),
        ] {
            let (got, warns) =
                capture_warns(|| number_in::<i32>("LARP_TEST", Some(OsStr::new(raw))));
            assert_eq!(got, Some(expected), "{raw:?}");
            assert!(warns.is_empty(), "{raw:?} warned: {warns:?}");
        }

        let (unsigned, warns) =
            capture_warns(|| number_in::<u32>("LARP_TEST", Some(OsStr::new("42"))));
        assert_eq!(unsigned, Some(42));
        assert!(warns.is_empty(), "{warns:?}");
    }

    #[test]
    fn number_warns_on_invalid_values_and_returns_none() {
        let (ok, warns) = capture_warns(|| number_in::<i32>("LARP_TEST", Some(OsStr::new("2"))));
        assert_eq!(ok, Some(2));
        assert!(warns.is_empty(), "{warns:?}");

        for bad in ["invalid", "1.5", "off", "\"\"1\"\"", "\"1", "99999999999999999999"] {
            let (got, warns) =
                capture_warns(|| number_in::<i32>("LARP_TEST", Some(OsStr::new(bad))));
            assert_eq!(got, None, "{bad:?}");
            assert_eq!(warns.len(), 1, "{bad:?} warns: {warns:?}");
            assert!(warns[0].contains("LARP_TEST"), "{bad:?}: {warns:?}");
            assert!(warns[0].contains("not a valid number"), "{bad:?}: {warns:?}");
        }
    }

    #[cfg(unix)]
    #[test]
    fn number_warns_on_non_utf8_and_returns_none() {
        use std::os::unix::ffi::OsStrExt;
        let value = OsStr::from_bytes(b"1\xFF");
        let (got, warns) = capture_warns(|| number_in::<i32>("LARP_TEST", Some(value)));
        assert_eq!(got, None);
        assert_eq!(warns.len(), 1, "{warns:?}");
        assert!(warns[0].contains("LARP_TEST"), "{warns:?}");
        assert!(warns[0].contains("not Unicode text"), "{warns:?}");
    }

    #[cfg(windows)]
    #[test]
    fn number_warns_on_non_utf16_text_and_returns_none() {
        use std::os::windows::ffi::OsStringExt;
        let value = std::ffi::OsString::from_wide(&[0x31, 0xD800]);
        let (got, warns) = capture_warns(|| number_in::<i32>("LARP_TEST", Some(&value)));
        assert_eq!(got, None);
        assert_eq!(warns.len(), 1, "{warns:?}");
        assert!(warns[0].contains("LARP_TEST"), "{warns:?}");
        assert!(warns[0].contains("not Unicode text"), "{warns:?}");
    }
}
