//! `larp tdr`: Windows' GPU timeout (`TdrDelay`, `TdrDdiDelay`) for slow frames.
//!
//! Windows resets a GPU that does not answer within `TdrDelay` seconds
//! (2 by default). A heavy world frame or a long first-time pipeline build can
//! pass that, and the run ends in `0x887A0005`. `larp-gpu` (`tdr.rs`) names
//! the values in the log, and after a removal with a short `TdrDelay` it
//! names this command; this sets them, so players do not have to edit the
//! registry by hand. Nothing here runs unless the user types the command.
//!
//! - `larp tdr` says the values (no rights needed).
//! - `larp tdr --delay N` raises `TdrDelay` to N and `TdrDdiDelay` to at
//!   least N (never below Windows' 5 s). It only raises: a value already at
//!   or above its target is kept. `TdrLevel` is left alone, so a hung GPU is
//!   still reset, only later. Needs Administrator.
//! - `larp tdr --reset` deletes both values, back to Windows' defaults.
//!
//! Windows reads them at boot: a change takes effect after a restart.
//! Under Wine, Windows' WDDM `GraphicsDrivers` TDR registry settings do not
//! govern GPU timeouts, so the command refuses without reading or modifying
//! the registry.

use larp_gpu::tdr::{self, DEFAULT_DDI_DELAY};

const WINE_UNSUPPORTED: &str = "Windows WDDM GraphicsDrivers TDR registry settings \
    (TdrLevel, TdrDelay, TdrDdiDelay) do not apply under Wine; GPU timeouts are \
    governed by the host kernel's DRM driver instead";

/// Refuses `larp tdr` under Wine, where Windows' WDDM `GraphicsDrivers` TDR
/// registry values do not apply.
pub fn check_host(wine: bool) -> anyhow::Result<()> {
    if wine {
        anyhow::bail!("{WINE_UNSUPPORTED}");
    }
    Ok(())
}

/// The values `--delay` accepts, seconds. Below 5 would leave driver calls
/// less room than Windows' own `TdrDdiDelay` default.
pub const DELAYS: std::ops::RangeInclusive<u32> = DEFAULT_DDI_DELAY..=60;

pub fn check_delay(delay: u32) -> anyhow::Result<u32> {
    if DELAYS.contains(&delay) {
        Ok(delay)
    } else {
        anyhow::bail!(
            "--delay {delay}: use {} to {} seconds",
            DELAYS.start(),
            DELAYS.end()
        )
    }
}

/// What `--delay` writes, given the values the registry has now: the new
/// `TdrDelay` and `TdrDdiDelay`, `None` where the current value is kept
/// because it is already at or above the target. Never lowers a value.
pub fn raises(delay: u32, now_delay: Option<u32>, now_ddi: Option<u32>) -> [Option<u32>; 2] {
    // Unset values are Windows' defaults: 2 s and 5 s.
    let delay_target = delay;
    let ddi_target = delay.max(DEFAULT_DDI_DELAY);
    [
        (now_delay.unwrap_or(2) < delay_target).then_some(delay_target),
        (now_ddi.unwrap_or(DEFAULT_DDI_DELAY) < ddi_target).then_some(ddi_target),
    ]
}

fn shown(value: Option<u32>, default: &str) -> String {
    value.map_or_else(|| format!("not set (Windows' default, {default})"), |v| v.to_string())
}

fn refused(name: &str, status: u32) -> anyhow::Error {
    if status == 5 {
        anyhow::anyhow!("{name}: changing Windows' GPU timeout needs Administrator (run this from an Administrator terminal)")
    } else {
        anyhow::anyhow!("{name}: the registry refused the change (error {status})")
    }
}

/// `error`, saying which values were already `what` before it, so a failure
/// on the second value does not hide that the first one changed.
fn partly(error: anyhow::Error, done: &[&str], what: &str) -> anyhow::Error {
    if done.is_empty() {
        error
    } else {
        error.context(format!(
            "{} was already {what}; check with `larp tdr`, undo with `larp tdr --reset`",
            done.join(" and ")
        ))
    }
}

fn command_with(
    wine: bool,
    delay: Option<u32>,
    reset: bool,
    mut read_values: impl FnMut() -> [Option<u32>; 3],
    mut set_value: impl FnMut(&str, u32) -> Result<(), u32>,
    mut delete_value: impl FnMut(&str) -> Result<(), u32>,
) -> anyhow::Result<Vec<String>> {
    check_host(wine)?;
    let [level, now_delay, now_ddi] = read_values();
    if reset {
        let mut done: Vec<&str> = Vec::new();
        for name in ["TdrDelay", "TdrDdiDelay"] {
            delete_value(name).map_err(|s| partly(refused(name, s), &done, "removed"))?;
            done.push(name);
        }
        return Ok(vec![
            "TdrDelay and TdrDdiDelay removed (Windows' defaults: 2 s and 5 s).".to_owned(),
            "Restart Windows for it to take effect.".to_owned(),
        ]);
    }
    let Some(delay) = delay else {
        return Ok(vec![
            format!("TdrLevel     {}", shown(level, "3, recover")),
            format!("TdrDelay     {}", shown(now_delay, "2 s")),
            format!("TdrDdiDelay  {}", shown(now_ddi, "5 s")),
            "Raise them with `larp tdr --delay 10` (Administrator); undo with `larp tdr --reset`."
                .to_owned(),
        ]);
    };
    let delay = check_delay(delay)?;
    let [new_delay, new_ddi] = raises(delay, now_delay, now_ddi);
    if new_delay.is_none() && new_ddi.is_none() {
        return Ok(vec![format!(
            "Nothing to change: TdrDelay {} and TdrDdiDelay {} already give at least {delay} s.",
            shown(now_delay, "2 s"),
            shown(now_ddi, "5 s")
        )]);
    }
    let mut done: Vec<&str> = Vec::new();
    for (name, value) in [("TdrDelay", new_delay), ("TdrDdiDelay", new_ddi)] {
        if let Some(value) = value {
            set_value(name, value).map_err(|s| partly(refused(name, s), &done, "set"))?;
            done.push(name);
        }
    }
    let [_, after_delay, after_ddi] = read_values();
    Ok(vec![
        format!(
            "TdrDelay {} -> {}, TdrDdiDelay {} -> {} (seconds; a value already high enough was kept).",
            shown(now_delay, "2 s"),
            shown(after_delay, "2 s"),
            shown(now_ddi, "5 s"),
            shown(after_ddi, "5 s")
        ),
        "Restart Windows for it to take effect. Undo with `larp tdr --reset`.".to_owned(),
    ])
}

/// The `larp tdr` command.
pub fn command(delay: Option<u32>, reset: bool) -> anyhow::Result<()> {
    for line in command_with(
        larp_gpu::on_wine(),
        delay,
        reset,
        tdr::read_values,
        tdr::set_value,
        tdr::delete_value,
    )? {
        println!("{line}");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn delays_below_windows_ddi_default_or_above_60_are_refused() {
        assert_eq!(check_delay(5).unwrap(), 5);
        assert_eq!(check_delay(10).unwrap(), 10);
        assert_eq!(check_delay(60).unwrap(), 60);
        for bad in [0, 2, 3, 4, 61] {
            assert!(check_delay(bad).is_err(), "--delay {bad}");
        }
    }

    #[test]
    fn unset_values_are_raised_from_windows_defaults() {
        assert_eq!(raises(10, None, None), [Some(10), Some(10)]);
    }

    #[test]
    fn a_higher_value_is_never_lowered() {
        // #4990 review: TdrDdiDelay=60 with TdrDelay unset keeps its 60.
        assert_eq!(raises(10, None, Some(60)), [Some(10), None]);
        assert_eq!(raises(10, Some(30), None), [None, Some(10)]);
        assert_eq!(raises(10, Some(10), Some(10)), [None, None]);
    }

    #[test]
    fn tdr_ddi_delay_never_goes_below_windows_default() {
        // --delay 5 raises TdrDelay but leaves an unset TdrDdiDelay at 5 s.
        assert_eq!(raises(5, None, None), [Some(5), None]);
        assert_eq!(raises(5, None, Some(3)), [Some(5), Some(5)]);
    }

    #[test]
    fn a_failure_after_a_change_names_what_already_changed() {
        let first = partly(anyhow::anyhow!("TdrDelay: refused"), &[], "set");
        assert_eq!(format!("{first:#}"), "TdrDelay: refused");
        let second = partly(anyhow::anyhow!("TdrDdiDelay: refused"), &["TdrDelay"], "set");
        let said = format!("{second:#}");
        assert!(said.contains("TdrDelay was already set"), "{said}");
        assert!(said.contains("TdrDdiDelay: refused"), "{said}");
    }

    #[test]
    fn wine_refuses_query_delay_and_reset_without_touching_registry() {
        assert!(check_host(false).is_ok());
        let host_err = format!("{:#}", check_host(true).unwrap_err());
        assert!(host_err.contains("Wine"), "{host_err}");
        assert!(host_err.contains("GraphicsDrivers"), "{host_err}");
        assert!(host_err.contains("do not apply"), "{host_err}");

        for (delay, reset) in [(None, false), (Some(10), false), (Some(2), false), (None, true)] {
            let mut reads = 0usize;
            let mut writes = Vec::new();
            let mut deletes = Vec::new();
            let err = command_with(
                true,
                delay,
                reset,
                || {
                    reads += 1;
                    [Some(3), Some(10), Some(15)]
                },
                |name, value| {
                    writes.push((name.to_owned(), value));
                    Ok(())
                },
                |name| {
                    deletes.push(name.to_owned());
                    Ok(())
                },
            )
            .unwrap_err();
            let msg = format!("{err:#}");
            assert!(msg.contains("Wine"), "delay={delay:?} reset={reset}: {msg}");
            assert!(msg.contains("do not apply"), "delay={delay:?} reset={reset}: {msg}");
            assert!(!msg.contains("Restart Windows"), "{msg}");
            assert!(!msg.contains("2 s -> 2 s"), "{msg}");
            assert_eq!(reads, 0, "Wine must not read registry");
            assert!(writes.is_empty(), "Wine must not write registry: {writes:?}");
            assert!(deletes.is_empty(), "Wine must not delete registry: {deletes:?}");
        }
    }

    #[test]
    fn native_query_delay_and_reset_use_registry_and_report_updated_values() {
        let mut reads = 0usize;
        let query = command_with(
            false,
            None,
            false,
            || {
                reads += 1;
                [Some(3), Some(8), None]
            },
            |_, _| unreachable!("query must not write"),
            |_| unreachable!("query must not delete"),
        )
        .unwrap();
        assert_eq!(reads, 1);
        assert_eq!(query[0], "TdrLevel     3");
        assert_eq!(query[1], "TdrDelay     8");
        assert_eq!(query[2], "TdrDdiDelay  not set (Windows' default, 5 s)");

        let state = std::cell::Cell::new([Some(3), None, None]);
        let delay_reads = std::cell::Cell::new(0usize);
        let mut writes = Vec::new();
        let raised = command_with(
            false,
            Some(10),
            false,
            || {
                delay_reads.set(delay_reads.get() + 1);
                state.get()
            },
            |name, value| {
                writes.push((name.to_owned(), value));
                let mut next = state.get();
                match name {
                    "TdrDelay" => next[1] = Some(value),
                    "TdrDdiDelay" => next[2] = Some(value),
                    other => panic!("unexpected key {other}"),
                }
                state.set(next);
                Ok(())
            },
            |_| unreachable!("--delay must not delete"),
        )
        .unwrap();
        assert_eq!(delay_reads.get(), 2);
        assert_eq!(writes, [("TdrDelay".to_owned(), 10), ("TdrDdiDelay".to_owned(), 10)]);
        assert_eq!(
            raised[0],
            "TdrDelay not set (Windows' default, 2 s) -> 10, \
             TdrDdiDelay not set (Windows' default, 5 s) -> 10 \
             (seconds; a value already high enough was kept)."
        );
        assert!(raised[1].contains("Restart Windows"), "{}", raised[1]);

        let mut noop_reads = 0usize;
        let noop = command_with(
            false,
            Some(10),
            false,
            || {
                noop_reads += 1;
                [Some(3), Some(15), Some(20)]
            },
            |_, _| unreachable!("already high enough must not write"),
            |_| unreachable!("--delay must not delete"),
        )
        .unwrap();
        assert_eq!(noop_reads, 1);
        assert!(noop[0].contains("Nothing to change"), "{}", noop[0]);

        let mut deletes = Vec::new();
        let reset = command_with(
            false,
            None,
            true,
            || [Some(3), Some(10), Some(10)],
            |_, _| unreachable!("--reset must not write"),
            |name| {
                deletes.push(name.to_owned());
                Ok(())
            },
        )
        .unwrap();
        assert_eq!(deletes, ["TdrDelay", "TdrDdiDelay"]);
        assert!(reset[0].contains("removed"), "{}", reset[0]);
        assert!(reset[1].contains("Restart Windows"), "{}", reset[1]);
    }
}
