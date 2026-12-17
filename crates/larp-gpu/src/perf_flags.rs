//! Environment-variable feature flags for GPU CPU-overhead optimizations.
//! Most flags default ON (`<FLAG>=0` or `<FLAG>=off` disables them for A/B
//! testing without rebuilding); `LARP_OPT_DRAW_BIND` and
//! `LARP_OPT_RECORD_PRIORITY` are opt-in and default OFF.

use std::sync::OnceLock;

#[inline]
pub(crate) fn env_bool(cell: &OnceLock<bool>, var: &str, label: &str) -> bool {
    *cell.get_or_init(|| {
        let on = flag_on(std::env::var_os(var).as_deref());
        tracing::info!(on, "perf: {label} ({var})");
        on
    })
}

/// Whether a flag's value leaves its optimization on: unset, or anything but
/// `0` / `off`. The value is trimmed first: `set LARP_OPT_COPY_BATCH=0 ` in a
/// `.cmd` keeps the space, and the switch must still turn the path off.
fn flag_on(value: Option<&std::ffi::OsStr>) -> bool {
    value
        .and_then(|v| v.to_str())
        .map(str::trim)
        .is_none_or(|v| v != "0" && !v.eq_ignore_ascii_case("off"))
}

#[inline]
pub(crate) fn fast_heap_tables() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool(&ON, "LARP_FAST_HEAP_TABLES", "fast heap table cache")
}

#[inline]
pub(crate) fn opt_copy_batch() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool(&ON, "LARP_OPT_COPY_BATCH", "copy-upload batching & coalescing")
}

#[inline]
pub(crate) fn opt_view_mirror() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool(&ON, "LARP_OPT_VIEW_MIRROR", "descriptor view mirror fast path")
}

#[inline]
pub(crate) fn opt_list_reuse() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool(&ON, "LARP_OPT_LIST_REUSE", "command-list reset/recycle fast path")
}

#[inline]
pub(crate) fn opt_release_held() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool(
        &ON,
        "LARP_OPT_RELEASE_HELD",
        "non-blocking release_held + bounded COM reaper",
    )
}

/// Whether to install the title's native fence wait detour on supported builds.
pub fn opt_fence_wait() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool(&ON, "LARP_OPT_FENCE_WAIT", "title fence wait")
}

#[inline]
pub(crate) fn opt_skip_untouched_lists() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool(
        &ON,
        "LARP_OPT_SKIP_UNTOUCHED_LISTS",
        "skip submitting untouched title command lists",
    )
}

/// Enables draw/descriptor bind fast paths (`LARP_OPT_DRAW_BIND`, default off).
/// Adapted from `Androtim--MiniVI` (`c021cd18`, GPL-3.0-or-later).
#[inline]
pub(crate) fn opt_draw_bind() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = opt_draw_bind_value(std::env::var_os("LARP_OPT_DRAW_BIND").as_deref());
        tracing::info!(on, "perf: draw/descriptor bind fast paths (LARP_OPT_DRAW_BIND)");
        on
    })
}

/// Parses `LARP_OPT_DRAW_BIND` through the shared switch parser:
/// `1`/`on`/`true`/`yes` enables; `0`/`off`/`false`/`no`, unset, empty,
/// or an unrecognized value (with a warning) keeps it off.
fn opt_draw_bind_value(value: Option<&std::ffi::OsStr>) -> bool {
    larp_core::switch::asked_in("LARP_OPT_DRAW_BIND", value).unwrap_or(false)
}

/// `LARP_OPT_RECORD_PRIORITY` (opt-in, unlike the flags above): 1 (`1` or
/// `on`) raises the title's recording threads to `THREAD_PRIORITY_HIGHEST`
/// (`crate::list`'s `recording_priority`); 2 (`ab`) switches that at every
/// frame-rate line, for a measurement in one run; 0 (unset or anything
/// else) leaves them as the title made them.
///
/// Windows only, as the docs say: off Windows the setting is not read here
/// at all and every reader reports 0, so raising the threads and the `ab`
/// line are silent no-ops.
pub(crate) fn opt_record_priority() -> u8 {
    #[cfg(windows)]
    {
        *RECORD_PRIORITY.get_or_init(|| {
            let mode = record_priority_mode(std::env::var_os("LARP_OPT_RECORD_PRIORITY").as_deref());
            if let Some(what) = record_priority_text(mode) {
                tracing::info!(mode, "perf: {what} (LARP_OPT_RECORD_PRIORITY)");
            }
            mode
        })
    }
    #[cfg(not(windows))]
    {
        0
    }
}

/// [`opt_record_priority`]'s mode, read once.
#[cfg(windows)]
static RECORD_PRIORITY: OnceLock<u8> = OnceLock::new();

/// [`opt_record_priority`]'s mode if it has been read (at the first reset of
/// a title list), else 0, without reading it: a report line asks this and
/// says nothing of the setting before the title has recorded anything.
/// Off Windows this is 0 without reading, like [`opt_record_priority`].
pub(crate) fn record_priority_if_read() -> u8 {
    #[cfg(windows)]
    {
        RECORD_PRIORITY.get().copied().unwrap_or(0)
    }
    #[cfg(not(windows))]
    {
        0
    }
}

/// The mode a value of `LARP_OPT_RECORD_PRIORITY` asks for, through the
/// shared switch parser (`larp_core::switch::word_in`): the listed words
/// (`0`, `off`, `1`, `on`, `ab`, case-insensitive, padding ignored) map to
/// 0/0/1/1/2; unset or empty is 0, and any other spelling warns and is 0.
/// See [`opt_record_priority`]. Compiled where it is used: Windows builds
/// read it; tests anywhere exercise the parser (off Windows no reader calls
/// it, so a non-Windows build without tests would leave it dead).
#[cfg(any(windows, test))]
fn record_priority_mode(value: Option<&std::ffi::OsStr>) -> u8 {
    match larp_core::switch::word_in(
        "LARP_OPT_RECORD_PRIORITY",
        value,
        &["0", "off", "1", "on", "ab"],
    ) {
        Some("1" | "on") => 1,
        Some("ab") => 2,
        _ => 0,
    }
}

/// What a [`record_priority_mode`] does, for its line at the first read:
/// none for 0, which leaves the threads as the title made them, so a run
/// without the setting says nothing of a priority it never set.
#[cfg(any(windows, test))]
fn record_priority_text(mode: u8) -> Option<&'static str> {
    match mode {
        1 => Some("title recording threads at HIGHEST priority"),
        2 => Some("title recording threads priority switched at every frame-rate line (ab)"),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::flag_on;
    use std::ffi::OsStr;

    #[test]
    fn unset_or_other_values_leave_the_optimization_on() {
        assert!(flag_on(None));
        assert!(flag_on(Some(OsStr::new("1"))));
        assert!(flag_on(Some(OsStr::new("on"))));
        assert!(flag_on(Some(OsStr::new(""))));
    }

    #[test]
    fn zero_or_off_turn_it_off_even_with_spaces() {
        for v in ["0", "off", "OFF", "Off", "0 ", " 0", "off ", "\t0\r\n"] {
            assert!(
                !flag_on(Some(OsStr::new(v))),
                "{v:?} should turn the flag off"
            );
        }
    }

    #[test]
    fn record_priority_is_opt_in() {
        use super::record_priority_mode;
        for (v, mode) in [
            (None, 0),
            (Some(""), 0),
            (Some("0"), 0),
            (Some("off"), 0),
            (Some("yes"), 0),
            (Some("1"), 1),
            (Some(" on "), 1),
            (Some("ON"), 1),
            (Some("ab"), 2),
            (Some("AB\r\n"), 2),
        ] {
            assert_eq!(record_priority_mode(v.map(std::ffi::OsStr::new)), mode, "{v:?}");
        }
    }

    #[test]
    fn record_priority_says_what_each_mode_does() {
        use super::{record_priority_mode, record_priority_text};
        let text = |v: &str| record_priority_text(record_priority_mode(Some(OsStr::new(v))));
        // Off: the threads keep the title's priority, so no line claims one.
        for v in ["0", "off", ""] {
            assert_eq!(text(v), None, "{v:?} sets no priority and says none");
        }
        assert_eq!(record_priority_text(0), None);
        let on = text("on").expect("mode 1 says what it sets");
        assert!(on.contains("HIGHEST"), "mode 1 names the priority: {on:?}");
        let ab = text("ab").expect("mode 2 says what it does");
        assert!(ab.contains("every frame-rate line"), "mode 2 says it switches: {ab:?}");
        assert_ne!(on, ab, "the two modes say different things");
    }

    #[test]
    fn opt_draw_bind_flag_defaults_off_and_parses_opt_in() {
        use super::opt_draw_bind_value;

        assert!(!opt_draw_bind_value(None));
        for off in ["", " ", "\"\"", "0", " 0 ", "off", "OFF", "false", "no", "\"0\"", "\t0\r\n"] {
            assert!(!opt_draw_bind_value(Some(OsStr::new(off))), "{off:?} should stay off");
        }
        for unknown in ["2", "garbage", "ab"] {
            assert!(
                !opt_draw_bind_value(Some(OsStr::new(unknown))),
                "{unknown:?} should keep default off"
            );
        }
        for on in ["1", " 1 ", "on", "ON", "true", "TRUE", "yes", "YES", "\"1\"", "1\r\n"] {
            assert!(opt_draw_bind_value(Some(OsStr::new(on))), "{on:?} should opt in");
        }
        assert!(flag_on(None));
    }
}
