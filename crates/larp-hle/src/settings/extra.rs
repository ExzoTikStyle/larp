//! The new look's rows for what the layer reads at its start from
//! elsewhere than the settings file: the start options kept in the menu's
//! own file (read by `larp run` before the title starts, the environment
//! and the command line going first), the mouse and camera lines of
//! `controls.ini` (read by `crate::modules::gameinput`), and NVIDIA's
//! shader heap (read at the start, set by `larp nv-profile` as
//! Administrator).

use std::sync::Mutex;

use crate::modules::gameinput::mouse;

use super::State;
use super::menu;

/// Where a row gets and sets its value.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Store {
    /// The menu's own file, by its key.
    Menu,
    /// Live controls, shared with key rebinds and mouse hotkeys.
    Sensitivity,
    InvertY,
    WheelInvert,
    VehicleAutoCenter,
}

/// A row backed by the menu file or the live controls store.
pub(super) struct Start {
    pub(super) key: &'static str,
    pub(super) store: Store,
    /// Its values as kept and the message key of each one's name (or the
    /// name itself when it has no key); the first is the default.
    pub(super) values: &'static [(&'static str, &'static str)],
    /// The variable or option of the command line that goes first.
    pub(super) first: Option<&'static str>,
}

const OFF_ON: &[(&str, &str)] = &[("0", "menu.choice.off"), ("1", "menu.choice.on")];
const ON_OFF: &[(&str, &str)] = &[("1", "menu.choice.on"), ("0", "menu.choice.off")];

/// Every start option, by its key in `LAYOUT` (`+key`).
pub(super) const STARTS: &[Start] = &[
    Start {
        key: "vehicle_auto_center",
        store: Store::VehicleAutoCenter,
        values: &[("1", "menu.choice.on"), ("auto", "menu.choice.auto"), ("0", "menu.choice.off")],
        first: None,
    },
    Start {
        key: "sensitivity",
        store: Store::Sensitivity,
        values: &[("1", "1"), ("0.25", "0.25"), ("0.5", "0.5"), ("0.75", "0.75"), ("1.25", "1.25"), ("1.5", "1.5"), ("2", "2"), ("3", "3")],
        first: None,
    },
    Start { key: "invert_y", store: Store::InvertY, values: OFF_ON, first: None },
    Start { key: "wheel_invert", store: Store::WheelInvert, values: OFF_ON, first: None },
    Start {
        key: "controls",
        store: Store::Menu,
        values: &[("auto", "menu.choice.auto"), ("direct", "look.controls.direct"), ("mnk", "look.controls.mnk"), ("pad", "look.controls.pad")],
        first: Some("LARP_CONTROLS"),
    },
    Start {
        key: "prompts",
        store: Store::Menu,
        values: &[("auto", "menu.choice.auto"), ("xbox", "Xbox"), ("playstation", "PlayStation"), ("nintendo", "Nintendo"), ("keys", "look.prompts.keys")],
        first: Some("LARP_PROMPTS"),
    },
    Start {
        key: "ds_triggers",
        store: Store::Menu,
        values: &[("auto", "menu.choice.auto"), ("1", "menu.choice.on"), ("0", "menu.choice.off")],
        first: Some("LARP_DS_TRIGGERS"),
    },
    Start {
        key: "ds_trigger_strength",
        store: Store::Menu,
        values: &[
            ("strong", "look.intensity.strong"),
            ("medium", "look.intensity.medium"),
            ("weak", "look.intensity.weak"),
            ("off", "menu.choice.off"),
        ],
        first: Some("LARP_DS_TRIGGER_STRENGTH"),
    },
    Start {
        key: "ds_lightbar",
        store: Store::Menu,
        values: &[
            ("dynamic", "look.lightbar.dynamic"),
            ("off", "menu.choice.off"),
            ("blue", "look.lightbar.blue"),
            ("red", "look.lightbar.red"),
            ("amber", "look.lightbar.amber"),
            ("magenta", "look.lightbar.magenta"),
            ("white", "look.lightbar.white"),
        ],
        first: Some("LARP_DS_LIGHTBAR"),
    },
    Start {
        key: "ds_haptics",
        store: Store::Menu,
        values: &[("auto", "menu.choice.auto"), ("1", "menu.choice.on"), ("0", "menu.choice.off")],
        first: Some("LARP_DS_HAPTICS"),
    },
    Start {
        key: "haptics_gain",
        store: Store::Menu,
        values: &[
            ("8", "+8 dB"),
            ("0", "0 dB"),
            ("4", "+4 dB"),
            ("6", "+6 dB"),
            ("10", "+10 dB"),
            ("12", "+12 dB"),
            ("14", "+14 dB"),
        ],
        first: Some("LARP_HAPTICS_GAIN_DB"),
    },
    Start { key: "mfg_unlocker", store: Store::Menu, values: OFF_ON, first: Some("LARP_MFG_UNLOCKER") },
    Start {
        key: "fg_backend",
        store: Store::Menu,
        values: &[("ngx", "look.fg_backend.larp"), ("streamline", "Streamline")],
        first: Some("LARP_FG_BACKEND"),
    },
    Start {
        key: "perf_overlay",
        store: Store::Menu,
        values: &[("0", "menu.choice.off"), ("mini", "look.perf.small"), ("1", "look.perf.medium")],
        first: Some("LARP_PERF_OVERLAY"),
    },
    Start { key: "advisor", store: Store::Menu, values: ON_OFF, first: Some("LARP_NO_ADVISOR") },
    Start {
        key: "panel_shown",
        store: Store::Menu,
        values: &[("0", "menu.choice.off"), ("mini", "look.perf.small"), ("1", "look.perf.medium")],
        first: None,
    },
    Start {
        key: "panel_scale",
        store: Store::Menu,
        values: &[("50", "50%"), ("60", "60%"), ("70", "70%"), ("80", "80%"), ("90", "90%"), ("100", "100%"), ("110", "110%"), ("120", "120%"), ("130", "130%"), ("140", "140%"), ("150", "150%")],
        first: Some("LARP_PANEL_SCALE"),
    },
    Start {
        key: "panel_corner",
        store: Store::Menu,
        values: &[
            ("top-left", "look.corner.top_left"),
            ("top-right", "look.corner.top_right"),
            ("bottom-left", "look.corner.bottom_left"),
            ("bottom-right", "look.corner.bottom_right"),
            ("below-status-bars", "look.corner.below_status_bars"),
        ],
        first: Some("LARP_PANEL_CORNER"),
    },
    Start {
        key: "panel_opacity",
        store: Store::Menu,
        values: &[("50", "50%"), ("0", "0%"), ("25", "25%"), ("75", "75%"), ("100", "100%")],
        first: Some("LARP_PANEL_OPACITY"),
    },
    Start {
        key: "panel_color",
        store: Store::Menu,
        values: &[("black", "look.color.black"), ("plum", "look.color.plum"), ("graphite", "look.color.graphite"), ("navy", "look.color.navy"), ("petrol", "look.color.petrol"), ("forest", "look.color.forest"), ("wine", "look.color.wine"), ("violet", "look.color.violet"), ("brown", "look.color.brown"), ("midnight", "look.color.midnight")],
        first: Some("LARP_PANEL_COLOR"),
    },
    Start { key: "panel_small_detail", store: Store::Menu, values: ON_OFF, first: Some("LARP_PANEL_SMALL_DETAIL") },
    Start {
        key: "display_mode",
        store: Store::Menu,
        values: &[("windowed", "look.display.windowed"), ("borderless", "look.display.borderless")],
        first: Some("LARP_DISPLAY_MODE"),
    },
    Start { key: "stretch", store: Store::Menu, values: OFF_ON, first: Some("LARP_STRETCH") },
    Start {
        key: "stream_budget",
        store: Store::Menu,
        values: &[("", "menu.value.default"), ("2000", "2000 MB"), ("3000", "3000 MB"), ("4000", "4000 MB"), ("5000", "5000 MB"), ("6000", "6000 MB")],
        first: Some("--stream-budget"),
    },
    Start {
        key: "card_budget",
        store: Store::Menu,
        values: &[("", "menu.value.default"), ("4096", "4096 MB"), ("6144", "6144 MB"), ("8192", "8192 MB"), ("10240", "10240 MB"), ("12288", "12288 MB")],
        first: Some("--card-budget"),
    },
    Start {
        key: "graphics_preset",
        store: Store::Menu,
        values: &[
            ("performance", "menu.choice.performance"),
            ("restore", "look.preset.performance.restore"),
        ],
        first: None,
    },
];

pub(super) fn start(key: &str) -> Option<usize> {
    STARTS.iter().position(|s| s.key == key)
}

/// A value's name as shown.
pub(super) fn name(text: &'static str) -> &'static str {
    larp_core::i18n::lookup(text).unwrap_or(text)
}

/// The restart hint for a vehicle edit depends on whether its hook was installed.
pub(super) fn live_now(o: &Start) -> bool {
    match o.store {
        Store::VehicleAutoCenter => crate::vehicle::auto_center_hook_active(),
        Store::Sensitivity | Store::InvertY | Store::WheelInvert => true,
        Store::Menu => matches!(
            o.key,
            "display_mode" | "graphics_preset" | "ds_trigger_strength" | "ds_lightbar" | "haptics_gain"
        ) || o.key.starts_with("panel_")
            || (o.key == "ds_haptics" && crate::modules::gameinput::dualsense_haptics_live()),
    }
}

pub(super) struct Selection {
    /// Where to open the chooser, even when the live value falls between presets.
    pub(super) index: usize,
    pub(super) custom: Option<f32>,
}

impl Selection {
    pub(super) fn selected(&self, index: usize) -> bool {
        self.custom.is_none() && self.index == index
    }
}

/// Whether a `LARP_NO_ADVISOR` value already read silences the advisor, the
/// runtime switch policy ([`larp_core::switch::value_on`]) without its
/// warning, which this per-frame path must not repeat: one pair of
/// surrounding quotes goes (`set LARP_X="0"` stores `"0"`), blank and off
/// words and non-text read as not silenced, on words and unknown words as
/// silenced.
fn advisor_silenced(raw: &std::ffi::OsStr) -> bool {
    raw.to_str().is_some_and(|text| {
        let word = larp_core::switch::unquoted(text);
        !word.is_empty() && larp_core::switch::on_off(word).unwrap_or(true)
    })
}

/// The F10 advisor row is the inverse of `LARP_NO_ADVISOR`: the switch on
/// selects the row's `0` (advisor off), while off or empty selects `1`.
/// Keep the value-to-index mapping pure so it can be tested without mutating
/// the process environment from a parallel test.
fn advisor_selection_index(o: &Start, raw: &std::ffi::OsStr) -> Option<usize> {
    if o.key != "advisor" {
        return None;
    }
    let want = if advisor_silenced(raw) { "0" } else { "1" };
    o.values.iter().position(|(value, _)| *value == want)
}

/// Read the active value once for both the label and the chooser.
pub(super) fn selection(s: &State, i: usize) -> Selection {
    let o = &STARTS[i];
    // The advisor row follows the runtime switch exactly, blank values
    // included: a blank `LARP_NO_ADVISOR` reads as unset (the advisor
    // runs) even when the menu files says off, and an unknown word reads
    // as on. `fixed` treats blank as choosing nothing, which would show
    // the menu value instead. Values the menu itself set this run
    // (`SET_BY_MENU`) keep the normal path.
    if o.key == "advisor"
        && let Some(raw) = o.first.and_then(|var| std::env::var_os(var))
        && !SET_BY_MENU.lock().unwrap_or_else(|e| e.into_inner()).contains(&"LARP_NO_ADVISOR")
    {
        if let Some(index) = advisor_selection_index(o, &raw) {
            return Selection { index, custom: None };
        }
    }
    if fixed(i)
        && let Some(raw) = o.first.and_then(first_raw)
        && let Some(index) = match_first_value(o, &raw)
    {
        return Selection { index, custom: None };
    }
    let index = match o.store {
        Store::Sensitivity => {
            let sens = mouse::look_sensitivity();
            let (index, distance) = o.values.iter().enumerate()
                .map(|(i, (value, _))| (i, (value.parse::<f32>().expect("numeric sensitivity choice") - sens).abs()))
                .min_by(|a, b| a.1.total_cmp(&b.1))
                .expect("sensitivity presets");
            return Selection { index, custom: (distance != 0.0).then_some(sens) };
        }
        Store::InvertY => usize::from(mouse::look_invert_y()),
        Store::WheelInvert => usize::from(mouse::wheel_invert()),
        Store::VehicleAutoCenter => {
            let value = mouse::vehicle_auto_center_mode().ini_value();
            o.values.iter().position(|&(v, _)| v == value).unwrap_or(0)
        }
        Store::Menu if o.key == "graphics_preset" => usize::from(performance_backup_available(s)),
        Store::Menu if o.key == "panel_shown" => larp_gpu::overlay::perf::size() as usize,
        Store::Menu => menu::value(s, o.key)
            .and_then(|k| o.values.iter().position(|(v, _)| *v == k))
            .unwrap_or_else(|| default_of(o)),
    };
    Selection { index, custom: None }
}

/// The preset index used by menu navigation and settings import/export.
pub(super) fn current(s: &State, i: usize) -> usize {
    selection(s, i).index
}

/// The raw value supplied by the command line or environment for `first`, if any.
fn first_raw(first: &str) -> Option<String> {
    if first.starts_with("--") {
        cli_arg_value(std::env::args(), first)
    } else {
        std::env::var(first).ok().filter(|v| !v.trim().is_empty())
    }
}

/// Extracts the value of `--flag=VALUE` or `--flag VALUE` from an argument list.
fn cli_arg_value<I: IntoIterator<Item = String>>(args: I, flag: &str) -> Option<String> {
    let prefix = format!("{flag}=");
    let mut it = args.into_iter();
    while let Some(arg) = it.next() {
        if let Some(rest) = arg.strip_prefix(&prefix) {
            return Some(rest.to_owned());
        }
        if arg == flag {
            return it.next();
        }
    }
    None
}

/// Maps a raw environment-variable or command-line value for `o` onto its index
/// in `o.values`, handling the aliases accepted by the option's runtime reader.
fn match_first_value(o: &Start, raw: &str) -> Option<usize> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    let lower = trimmed.to_ascii_lowercase();
    let find = |needle: &str| o.values.iter().position(|(v, _)| v.eq_ignore_ascii_case(needle));

    // `LARP_NO_ADVISOR` is inverted relative to the `advisor` on/off row.
    // The runtime reads it through the shared switch policy (unknown words
    // read as on, with a warning); `on_off` is that policy without the
    // warning, which this per-frame path must not repeat.
    if o.key == "advisor" {
        let word = larp_core::switch::unquoted(trimmed);
        return match larp_core::switch::on_off(word) {
            Some(true) => find("0"),
            Some(false) => find("1"),
            None if word.is_empty() => None,
            None => find("0"),
        };
    }

    if let Some(idx) = find(&lower) {
        return Some(idx);
    }

    match o.key {
        "fg_backend" => match lower.as_str() {
            "sl" => find("streamline"),
            "larp" => find("ngx"),
            _ => None,
        },
        "perf_overlay" => match lower.as_str() {
            "medium" | "on" | "true" | "yes" => find("1"),
            "small" => find("mini"),
            "off" | "false" | "no" => find("0"),
            _ => None,
        },
        "controls" => match lower.as_str() {
            "kbm" | "mouse" | "keyboard" => find("mnk"),
            "gamepad" | "controller" => find("pad"),
            _ => None,
        },
        "prompts" => match lower.as_str() {
            "switch" | "switch-pro" => find("nintendo"),
            "ps" | "ps5" | "dualsense" => find("playstation"),
            "mnk" | "kbm" | "keyboard" => find("keys"),
            _ => None,
        },
        "panel_scale" | "panel_opacity" => find(lower.trim_end_matches('%').trim()),
        "panel_corner" => find(&lower.replace('_', "-")),
        "sensitivity" => {
            let parsed = lower.parse::<f32>().ok()?;
            o.values
                .iter()
                .position(|(v, _)| v.parse::<f32>().ok().is_some_and(|cand| (cand - parsed).abs() < 1e-4))
        }
        _ => match lower.as_str() {
            "true" | "on" | "yes" => find("1"),
            "false" | "off" | "no" => find("0"),
            _ => None,
        },
    }
}

/// The value an option has when the file has none: the first, but for the panels' size, whose
/// default (100 %) is in the middle so that smaller sizes come before it.
fn default_of(o: &Start) -> usize {
    if o.key == "panel_scale" { o.values.iter().position(|(v, _)| *v == "100").unwrap_or(0) } else { 0 }
}

/// Whether what goes first (the environment, the command line) fixes the option.
pub(super) fn fixed(i: usize) -> bool {
    match STARTS[i].first {
        Some(first) if first.starts_with("--") => std::env::args().any(|a| a == first || a.starts_with(&format!("{first}="))),
        Some(var) => env_chooses(std::env::var_os(var).as_deref()) && !SET_BY_MENU.lock().unwrap_or_else(|e| e.into_inner()).contains(&var),
        None => false,
    }
}

/// Whether a start option's variable, of the value `value`, chooses for it:
/// set and not blank. Every reader of these variables takes a blank value
/// (cmd keeps the space of `set LARP_CONTROLS= && ...`) as unset, so it
/// neither fixes the option here nor keeps `larp run` from taking the
/// menu's choice. A value that is not text (`to_str` fails: invalid UTF-8,
/// or on Windows unpaired surrogates) chooses nothing either, as the
/// `env::var` readers take it as unset -- lossily decoding it would fix the
/// row from junk (e.g. `LARP_FG_BACKEND=\xFF`) the runtime never reads.
pub fn env_chooses(value: Option<&std::ffi::OsStr>) -> bool {
    value.and_then(|v| v.to_str()).is_some_and(|v| !v.trim().is_empty())
}

/// The variables `larp run` set from the menu's file (not fixed by the user).
static SET_BY_MENU: Mutex<Vec<&'static str>> = Mutex::new(Vec::new());

/// Notes that `var` was set from the menu's file at the start.
pub fn set_by_menu(var: &'static str) {
    SET_BY_MENU.lock().unwrap_or_else(|e| e.into_inner()).push(var);
}

/// A start option set to its value `to` and kept.
pub(super) fn set(s: &mut State, i: usize, to: usize) {
    let o = &STARTS[i];
    let value = o.values[to].0;
    if o.key == "panel_shown" {
        // At once and not kept: the panel at the start is `perf_overlay`'s.
        larp_gpu::overlay::perf::set_size(larp_gpu::overlay::perf::Size::of(to as u32));
        println!("settings       menu: panel_shown -> {}", name(o.values[to].1));
        return;
    }
    let saved = match o.store {
        Store::Sensitivity => Some(mouse::set_sensitivity(value.parse().expect("numeric sensitivity choice"))),
        Store::InvertY => Some(mouse::set_invert_y(value == "1")),
        Store::WheelInvert => Some(mouse::set_wheel_invert(value == "1")),
        Store::VehicleAutoCenter => Some(mouse::set_vehicle_auto_center_mode(
            mouse::AutoCenterMode::parse(value).expect("vehicle auto-center choice"),
        )),
        Store::Menu => None,
    };
    if let Some(result) = saved {
        match result {
            Ok(_) => println!(
                "settings       menu: {} -> {}{}", o.key, name(o.values[to].1),
                if live_now(o) { "" } else { " at the next start" }
            ),
            Err(e) => {
                let note = format!("Could not save controls.ini ({e}).");
                println!("settings       menu: {note}");
                s.menu.note = Some(note);
            }
        }
        return;
    }
    menu::set_value(s, o.key, (to != default_of(o) && !value.is_empty()).then_some(value));
    if o.key.starts_with("panel_") {
        // At once: the panels read it at their next painting.
        larp_gpu::overlay::panels::set(o.key, value);
        println!("settings       menu: {} -> {}", o.key, name(o.values[to].1));
        return;
    }
    if o.key == "display_mode" {
        // Also at once, as Alt+Enter does.
        let now = larp_gpu::set_borderless(value == "borderless");
        println!("settings       menu: display_mode -> {}{}", name(o.values[to].1), if now { "" } else { " at the next start" });
        return;
    }
    if o.key == "ds_trigger_strength" {
        crate::modules::gameinput::set_dualsense_trigger_intensity(value);
        println!("settings       menu: ds_trigger_strength -> {}", name(o.values[to].1));
        return;
    }
    if o.key == "ds_lightbar" {
        crate::modules::gameinput::set_dualsense_lightbar((value != "dynamic").then_some(value));
        println!("settings       menu: ds_lightbar -> {}", name(o.values[to].1));
        return;
    }
    if o.key == "ds_haptics" {
        let now = crate::modules::gameinput::set_dualsense_haptics(value);
        println!(
            "settings       menu: ds_haptics -> {}{}",
            name(o.values[to].1),
            if now { "" } else { " at the next start" }
        );
        return;
    }
    if o.key == "haptics_gain" {
        if let Ok(db) = value.parse::<f32>() {
            crate::modules::gameinput::set_dualsense_haptics_gain_db(db);
        }
        println!("settings       menu: haptics_gain -> {}", name(o.values[to].1));
        return;
    }
    println!("settings       menu: {} at the next start -> {}", o.key, name(o.values[to].1));
}

/// Alt+Enter switched the window (`larp_gpu::on_alt_enter`): the display
/// mode is kept as the menu's row keeps it, so the row shows what is on the
/// screen and the next start opens in it. Nothing is kept while the
/// environment or the command line fixes the option, as it goes first at the
/// next start anyway.
pub(super) fn alt_enter_switched(s: &mut State, borderless: bool) {
    let Some(i) = STARTS.iter().position(|o| o.key == "display_mode") else {
        return;
    };
    if fixed(i) {
        return;
    }
    let o = &STARTS[i];
    let wanted = if borderless { "borderless" } else { "windowed" };
    let to = o.values.iter().position(|(v, _)| *v == wanted).unwrap_or(0);
    if current(s, i) == to {
        return;
    }
    menu::set_value(s, o.key, (to != 0).then_some(o.values[to].0));
    println!("settings       Alt+Enter: display_mode -> {} (kept for the next start)", name(o.values[to].1));
}

const PERFORMANCE_SETTINGS: &[(&str, &str)] = &[
    ("upscaler_mode", "ultra performance"),
    ("texture_detail", "2 levels down"),
];
const PERFORMANCE_BACKUP_MARKER: &str = "performance_preset_backup";

fn performance_backup_key(key: &str) -> String {
    format!("{PERFORMANCE_BACKUP_MARKER}_{key}")
}

pub(super) fn performance_backup_available(s: &State) -> bool {
    menu::value(s, PERFORMANCE_BACKUP_MARKER).as_deref() == Some("1")
}

/// Apply only the two graphics options with a documented, direct performance
/// trade-off. Save their previous values in menu_style.ini for later restore.
pub(super) fn apply_performance_preset(s: &mut State) {
    let had_backup = performance_backup_available(s);
    let targets: Vec<(usize, &str, super::Pick)> = PERFORMANCE_SETTINGS
        .iter()
        .filter_map(|&(key, value)| {
            let index = s.opts.iter().position(|o| o.def.key == key)?;
            let opt = &s.opts[index];
            if opt.env.is_some() {
                return None;
            }
            Some((index, key, super::parse(opt.def, value)?))
        })
        .collect();

    if targets.is_empty() {
        s.menu.note = Some(larp_core::i18n::text("look.preset.performance.fixed").to_owned());
        return;
    }

    if !had_backup {
        for &(index, key, _) in &targets {
            let opt = &s.opts[index];
            let previous = opt.wanted.map_or_else(
                || "default".to_owned(),
                |i| opt.def.choices[i].text.to_owned(),
            );
            menu::set_value(s, &performance_backup_key(key), Some(&previous));
        }
        menu::set_value(s, PERFORMANCE_BACKUP_MARKER, Some("1"));
    }

    for (index, _, value) in targets {
        menu::change(s, index, value);
    }
    s.menu.note = Some(larp_core::i18n::text("look.preset.performance.applied").to_owned());
}

/// Restore the exact values captured before the first preset application.
pub(super) fn restore_performance_preset(s: &mut State) {
    if !performance_backup_available(s) {
        s.menu.note = Some(larp_core::i18n::text("look.preset.performance.no_backup").to_owned());
        return;
    }

    let previous: Vec<(usize, super::Pick)> = PERFORMANCE_SETTINGS
        .iter()
        .filter_map(|&(key, _)| {
            let value = menu::value(s, &performance_backup_key(key))?;
            let index = s.opts.iter().position(|o| o.def.key == key)?;
            Some((index, super::parse(s.opts[index].def, &value)?))
        })
        .collect();

    for (index, value) in previous {
        menu::change(s, index, value);
    }
    for &(key, _) in PERFORMANCE_SETTINGS {
        menu::set_value(s, &performance_backup_key(key), None);
    }
    menu::set_value(s, PERFORMANCE_BACKUP_MARKER, None);
    s.menu.note = Some(larp_core::i18n::text("look.preset.performance.restored").to_owned());
}

pub(super) fn toggle_performance_preset(s: &mut State) {
    if performance_backup_available(s) {
        restore_performance_preset(s);
    } else {
        apply_performance_preset(s);
    }
}

// ---------------------------------------------------------------- restart

/// Starts larp again with the same command line and ends this run. The
/// variables `larp run` set from the menu's file are left out, so the new
/// run reads that file again. False if the new run could not be started.
pub(super) fn restart() -> bool {
    let Ok(exe) = std::env::current_exe() else { return false };
    let mut cmd = std::process::Command::new(exe);
    cmd.args(std::env::args_os().skip(1));
    for var in SET_BY_MENU.lock().unwrap_or_else(|e| e.into_inner()).iter() {
        cmd.env_remove(var);
    }
    match cmd.spawn() {
        Ok(_) => {
            println!("settings       menu: restarting");
            crate::playtime::checkpoint();
            crate::modules::gameinput::shutdown();
            std::process::exit(0);
        }
        Err(e) => {
            println!("settings       menu: restart not started ({e})");
            false
        }
    }
}

// ------------------------------------------------------------ shader heap

/// Whether `larp nv-profile --mb`, which writes by executable name, can
/// change the NVIDIA profile the driver applies to larp's executable.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum HeapTarget {
    /// larp's own profile applies, or none yet: the command can.
    Ours,
    /// The profile of another program, by its name. The command changes it
    /// only with `--allow-existing-profile`, and then for every program in
    /// it, which `larp nv-profile --remove` does not undo.
    Existing(String),
    /// The driver matches larp's executable by its full path to another
    /// profile than its name finds: the command's write does not reach it.
    ByPath,
}

/// NVIDIA's shader heap for larp's executable, as read at the start.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HeapRead {
    /// The profile's size in MiB; none when it sets none (the driver's 512 MiB).
    pub mb: Option<u32>,
    /// Whether `larp nv-profile --mb` can change it.
    pub target: HeapTarget,
}

/// The heap as read at the start: none if it could not be read (no NVIDIA
/// driver).
static HEAP: Mutex<Option<HeapRead>> = Mutex::new(None);

/// The shader heap as `larp run` read it at the start; said in the log, as
/// device-removed reports need it (the driver's 512 MiB default is a known
/// cause of 0x887A0005, #2925).
///
/// `own_exe` is larp's executable as it was started (before any host-name
/// alias), which the device-removal report names in its command.
pub fn shader_heap_is(read: Option<HeapRead>, own_exe: Option<&std::path::Path>) {
    if let Some(line) = heap_line(read.as_ref().map(|r| r.mb)) {
        println!("nvidia         {line}");
    }
    // The device-removal report names a heap left at the driver's default.
    if let Some(read) = &read {
        larp_gpu::nvheap::shader_heap_is(read.mb, removal_target(&read.target, own_exe));
    }
    *HEAP.lock().unwrap_or_else(|e| e.into_inner()) = read;
}

/// The target as the device-removal report keeps it, which offers the plain
/// `nv-profile --mb` only where it raises the heap, and through `own_exe`:
/// the command writes for the name of the executable that runs it, so a
/// renamed copy has to be the one named (as [`nv_heap_command`] has it).
fn removal_target(target: &HeapTarget, own_exe: Option<&std::path::Path>) -> larp_gpu::nvheap::Target {
    match target {
        HeapTarget::Ours => larp_gpu::nvheap::Target::Ours(
            own_exe.map(|path| powershell_invocation(&path.display().to_string())),
        ),
        HeapTarget::Existing(name) => larp_gpu::nvheap::Target::Existing(name.clone()),
        HeapTarget::ByPath => larp_gpu::nvheap::Target::ByPath,
    }
}

/// The log's line for the heap read at the start (`None`: no NVIDIA driver,
/// nothing to say).
fn heap_line(read: Option<Option<u32>>) -> Option<String> {
    Some(match read? {
        None => "shader heap: 512 MiB, the driver's default".to_owned(),
        Some(mb) => format!("shader heap: {mb} MiB, from the driver profile"),
    })
}

pub(super) fn heap() -> Option<Option<u32>> {
    HEAP.lock().unwrap_or_else(|e| e.into_inner()).as_ref().map(|r| r.mb)
}

pub(super) fn heap_target() -> Option<HeapTarget> {
    HEAP.lock().unwrap_or_else(|e| e.into_inner()).as_ref().map(|r| r.target.clone())
}

/// The sizes `larp nv-profile` sets.
pub(super) const HEAPS: [u32; 2] = [1024, 2048];

/// The exit code of `larp nv-profile` when it refused to change an NVIDIA
/// profile that is not larp's own, because `--allow-existing-profile` was
/// not given. Other failures end with 1, and a command-line error with 2.
pub const NV_PROFILE_EXISTING_PROFILE_EXIT: u32 = 3;

/// How long the menu waits for `larp nv-profile` to end before it stops
/// waiting and says the result is unknown. The command loads and saves the
/// driver's profiles, which takes a few seconds at most.
const NV_PROFILE_WAIT_MS: u32 = 120_000;

/// What became of a heap size the menu asked of `larp nv-profile`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum HeapAsk {
    /// Started as Administrator and not ended yet.
    Running(u32),
    /// Ended having set it, or with a result that cannot be known: the size
    /// takes effect at the next start.
    Asked(u32),
    /// Ended without changing the heap.
    Failed(HeapFailure),
}

/// Why `larp nv-profile` ended without changing the heap.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum HeapFailure {
    /// An executable (larp's or the title's) is in an NVIDIA profile of
    /// another program, which the command changes only when asked with
    /// `--allow-existing-profile`; the menu never asks that for the player.
    ExistingProfile,
    /// Any other failure, by its exit code.
    Exit(u32),
}

/// The menu's last request to `larp nv-profile` in this run, numbered so an
/// earlier request that ends late does not overwrite a later one.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct HeapRequest {
    id: u64,
    ask: HeapAsk,
}

static ASKED: Mutex<Option<HeapRequest>> = Mutex::new(None);

fn request() -> Option<HeapAsk> {
    let request = *ASKED.lock().unwrap_or_else(|e| e.into_inner());
    request.map(|r| r.ask)
}

/// The heap's size asked of `larp nv-profile` in this run and not known to
/// have failed, if any.
pub(super) fn asked() -> Option<u32> {
    match request()? {
        HeapAsk::Running(mb) | HeapAsk::Asked(mb) => Some(mb),
        HeapAsk::Failed(_) => None,
    }
}

/// The size `larp nv-profile` ended having set (or may have), for the
/// menu's "restart to use it" note.
pub(super) fn heap_set() -> Option<u32> {
    match request()? {
        HeapAsk::Asked(mb) => Some(mb),
        HeapAsk::Running(_) | HeapAsk::Failed(_) => None,
    }
}

/// Why the menu's last heap change failed, if it did.
pub(super) fn heap_failure() -> Option<HeapFailure> {
    match request()? {
        HeapAsk::Failed(why) => Some(why),
        HeapAsk::Running(_) | HeapAsk::Asked(_) => None,
    }
}

/// What an exit code of `larp nv-profile` means for the heap.
fn heap_outcome(code: u32) -> Result<(), HeapFailure> {
    match code {
        0 => Ok(()),
        NV_PROFILE_EXISTING_PROFILE_EXIT => Err(HeapFailure::ExistingProfile),
        code => Err(HeapFailure::Exit(code)),
    }
}

/// Records that request `id` for `mb` ended, with `code` when it is known.
/// A request the player has since replaced keeps the newer one's state.
fn settle(slot: &mut Option<HeapRequest>, id: u64, mb: u32, code: Option<u32>) {
    if let Some(current) = slot.as_mut()
        && current.id == id
    {
        current.ask = match code.map(heap_outcome) {
            Some(Err(why)) => HeapAsk::Failed(why),
            Some(Ok(())) | None => HeapAsk::Asked(mb),
        };
    }
}

/// `nv-profile --mb <mb>` for `exe`, with `--allow-existing-profile` when
/// `allow_existing_profile`. An administrator PowerShell starts in
/// `System32`, where a bare `larp.exe` is not found, so every user-facing
/// command names the executable in full through this helper.
pub fn nv_heap_command(exe: &str, mb: u32, allow_existing_profile: bool) -> String {
    let opt_in = if allow_existing_profile { " --allow-existing-profile" } else { "" };
    format!("{} nv-profile --mb {mb}{opt_in}", powershell_invocation(exe))
}

/// How PowerShell runs `exe`: the bare path when it needs no quoting, which
/// runs in cmd.exe and PowerShell alike; otherwise a PowerShell call with the
/// path as a literal single-quoted string (quotes doubled), so `$` and
/// backticks in a folder name are not expanded.
fn powershell_invocation(exe: &str) -> String {
    let bare = exe
        .chars()
        .all(|c| c.is_alphanumeric() || matches!(c, '\\' | ':' | '.' | '_' | '-'));
    if bare {
        return exe.to_owned();
    }
    let mut quoted = String::with_capacity(exe.len() + 2);
    for c in exe.chars() {
        // PowerShell also reads the typographic single quotes as quotes.
        if matches!(c, '\'' | '\u{2018}' | '\u{2019}' | '\u{201A}' | '\u{201B}') {
            quoted.push(c);
        }
        quoted.push(c);
    }
    format!("& '{quoted}'")
}

/// The log's words for a request that ended with `outcome`.
fn heap_ended_line(exe: &str, mb: u32, outcome: Result<(), HeapFailure>) -> String {
    match outcome {
        Ok(()) => format!("settings       menu: shader heap {mb} MiB set by larp nv-profile; it takes effect at the next start"),
        Err(HeapFailure::ExistingProfile) => format!(
            "settings       menu: shader heap {mb} MiB NOT changed: larp.exe or the title's executable belongs to an existing NVIDIA profile shared with other programs, which larp nv-profile changes only with --allow-existing-profile; the [advisor] lines at the start give the choices"
        ),
        Err(HeapFailure::Exit(code)) => {
            let cmd = nv_heap_command(exe, mb, false);
            format!(
                "settings       menu: shader heap {mb} MiB NOT changed: larp nv-profile ended with exit code {code}; run `{cmd}` from an Administrator PowerShell to see why"
            )
        }
    }
}

/// Why the menu does not start `larp nv-profile` for `target`: the log's
/// words. None when it can start it. The row's help panel already displays
/// the matching `Existing` or `ByPath` note, so no duplicate footer note is
/// returned.
fn heap_preflight(mb: u32, target: Option<&HeapTarget>) -> Option<String> {
    match target? {
        HeapTarget::Ours => None,
        HeapTarget::Existing(name) => Some(format!(
            "settings       menu: shader heap {mb} MiB not changed: larp's executable is in the NVIDIA profile \"{name}\" of other programs, which the menu does not change; the [advisor] lines at the start give the choices"
        )),
        HeapTarget::ByPath => Some(format!(
            "settings       menu: shader heap {mb} MiB not changed: the driver matches larp's executable by its full path to a profile larp nv-profile does not write; change that profile's shader heap in NVIDIA Profile Inspector"
        )),
    }
}

/// A process handle from `ShellExecuteExW`, closed when dropped.
struct Child(windows_sys::Win32::Foundation::HANDLE);

// SAFETY: a process handle is a kernel handle, valid on any thread of the
// process; after `set_heap` hands it over only the waiting thread uses it.
unsafe impl Send for Child {}

impl Drop for Child {
    fn drop(&mut self) {
        // SAFETY: the handle came from `ShellExecuteExW` with
        // `SEE_MASK_NOCLOSEPROCESS`, is non-null, and is closed only here.
        unsafe { windows_sys::Win32::Foundation::CloseHandle(self.0) };
    }
}

/// Waits, bounded, for request `id`'s `larp nv-profile` to end, then says
/// in the log and in the menu whether the heap was changed.
fn wait_for_heap(child: Child, id: u64, mb: u32, exe: String) {
    use windows_sys::Win32::Foundation::{WAIT_OBJECT_0, WAIT_TIMEOUT};
    use windows_sys::Win32::System::Threading::{GetExitCodeProcess, WaitForSingleObject};

    let settle_as = |code: Option<u32>| {
        settle(&mut ASKED.lock().unwrap_or_else(|e| e.into_inner()), id, mb, code);
    };
    // SAFETY: `child.0` is a live process handle owned by `child`.
    let waited = unsafe { WaitForSingleObject(child.0, NV_PROFILE_WAIT_MS) };
    if waited != WAIT_OBJECT_0 {
        let why = if waited == WAIT_TIMEOUT {
            format!("has not ended after {} s", NV_PROFILE_WAIT_MS / 1000)
        } else {
            format!("could not be waited for ({})", std::io::Error::last_os_error())
        };
        println!("settings       menu: larp nv-profile for shader heap {mb} MiB {why}; its result is unknown");
        settle_as(None);
        return;
    }
    let mut code = 0u32;
    // SAFETY: as above; `code` is a valid place for the exit code.
    if unsafe { GetExitCodeProcess(child.0, &mut code) } == 0 {
        println!(
            "settings       menu: larp nv-profile for shader heap {mb} MiB ended, its exit code could not be read ({}); its result is unknown",
            std::io::Error::last_os_error()
        );
        settle_as(None);
        return;
    }
    settle_as(Some(code));
    println!("{}", heap_ended_line(&exe, mb, heap_outcome(code)));
}

/// Runs `larp nv-profile --mb <mb>` as Administrator (Windows asks first)
/// for larp.exe and the title's executable, and follows it on a thread of
/// its own, so a refusal reaches the log and the menu. Never passes
/// `--allow-existing-profile`: changing another program's NVIDIA profile is
/// the player's own decision, and the advisor says how. On `Err(Some(note))`,
/// the menu's footer note for why nothing was started; `Err(None)` when the
/// row's own help panel already states why.
pub(super) fn set_heap(mb: u32) -> Result<(), Option<String>> {
    use windows_sys::Win32::Foundation::ERROR_CANCELLED;
    use windows_sys::Win32::UI::Shell::{
        SEE_MASK_FLAG_NO_UI, SEE_MASK_NOCLOSEPROCESS, SHELLEXECUTEINFOW, ShellExecuteExW,
    };
    use windows_sys::Win32::UI::WindowsAndMessaging::SW_HIDE;

    static REQUESTS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let text = |key: &str| larp_core::i18n::text(key).to_owned();

    if let Some(line) = heap_preflight(mb, heap_target().as_ref()) {
        println!("{line}");
        return Err(None);
    }
    let Ok(exe) = std::env::current_exe() else {
        println!("settings       menu: shader heap {mb} MiB not changed: larp's own path could not be read");
        return Err(Some(text("look.heap.not_started")));
    };
    let mut params = format!("nv-profile --mb {mb}");
    // `larp run <title exe> ...`: the title's executable by its name.
    if let Some(title) = std::env::args().nth(2).as_deref().and_then(|a| std::path::Path::new(a).file_name().map(|n| n.to_string_lossy().into_owned()))
        && title.to_ascii_lowercase().ends_with(".exe")
    {
        params.push_str(&format!(" --exe \"{title}\""));
    }
    let exe_str = exe.to_string_lossy().into_owned();
    let wide = |t: &str| t.encode_utf16().chain([0]).collect::<Vec<u16>>();
    let (verb, file, params) = (wide("runas"), wide(&exe_str), wide(&params));
    let mut info = SHELLEXECUTEINFOW {
        cbSize: size_of::<SHELLEXECUTEINFOW>() as u32,
        fMask: SEE_MASK_NOCLOSEPROCESS | SEE_MASK_FLAG_NO_UI,
        lpVerb: verb.as_ptr(),
        lpFile: file.as_ptr(),
        lpParameters: params.as_ptr(),
        nShow: SW_HIDE,
        ..Default::default()
    };
    // SAFETY: `info` is sized and zero-filled apart from the fields set
    // above; its strings are zero-ended and outlive the call. Windows shows
    // its Administrator prompt before this returns, as `ShellExecuteW` did.
    if unsafe { ShellExecuteExW(&mut info) } == 0 {
        let error = std::io::Error::last_os_error();
        if error.raw_os_error() == Some(ERROR_CANCELLED as i32) {
            println!("settings       menu: shader heap {mb} MiB not changed: the Administrator prompt was declined");
            return Err(Some(text("look.heap.refused")));
        }
        println!("settings       menu: shader heap {mb} MiB not changed: larp nv-profile could not be started as Administrator ({error})");
        return Err(Some(text("look.heap.not_started")));
    }
    // Relaxed: the number only tells requests apart; ASKED's lock orders
    // what is stored with it.
    let id = REQUESTS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    println!("settings       menu: shader heap {mb} MiB asked as Administrator");
    if info.hProcess.is_null() {
        // Started without a process to follow (the shell handed it on).
        *ASKED.lock().unwrap_or_else(|e| e.into_inner()) = Some(HeapRequest { id, ask: HeapAsk::Asked(mb) });
        println!("settings       menu: larp nv-profile for shader heap {mb} MiB gave no process to follow; its result is unknown");
        return Ok(());
    }
    *ASKED.lock().unwrap_or_else(|e| e.into_inner()) = Some(HeapRequest { id, ask: HeapAsk::Running(mb) });
    let child = Child(info.hProcess);
    let spawned = std::thread::Builder::new()
        .name("larp nv-profile wait".to_owned())
        .spawn(move || wait_for_heap(child, id, mb, exe_str));
    if let Err(error) = spawned {
        // The closure, and the handle with it, is dropped on failure.
        settle(&mut ASKED.lock().unwrap_or_else(|e| e.into_inner()), id, mb, None);
        println!("settings       menu: larp nv-profile for shader heap {mb} MiB cannot be followed ({error}); its result is unknown");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// An empty or blank variable chooses nothing, as its readers take it:
    /// the menu's choice is used at the start and the row is not shown as
    /// fixed by the environment.
    #[test]
    fn a_blank_variable_leaves_the_choice_to_the_menu() {
        use std::ffi::OsStr;
        for value in [None, Some(""), Some(" "), Some("\t"), Some(" \r")] {
            assert!(!env_chooses(value.map(OsStr::new)), "{value:?}");
        }
        for value in ["pad", " mnk ", "0"] {
            assert!(env_chooses(Some(OsStr::new(value))), "{value:?}");
        }
    }

    /// Non-text garbage chooses nothing, as the `env::var` readers take it
    /// as unset (and `switch::on` reads it as off): lossily decoding
    /// `b"\xFF"` would otherwise fix the row from junk no reader sees.
    #[cfg(unix)]
    #[test]
    fn a_variable_that_is_not_utf8_leaves_the_choice_to_the_menu() {
        use std::os::unix::ffi::OsStrExt;
        for bytes in [&b"\xFF"[..], b"0\xFF", b"pad\xFF", b" \xFF"] {
            let value = OsStr::from_bytes(bytes);
            assert!(value.to_str().is_none(), "{bytes:?} is not text");
            assert!(!env_chooses(Some(value)), "{bytes:?}");
        }
    }

    #[cfg(windows)]
    #[test]
    fn a_variable_that_is_not_utf16_text_leaves_the_choice_to_the_menu() {
        use std::os::windows::ffi::OsStringExt;
        // `0` with a lone surrogate in it, a lone surrogate alone, and
        // `pad` with a lone surrogate.
        for wide in [&[0x30, 0xD800][..], &[0xD800][..], &[0x70, 0x61, 0x64, 0xD800][..]] {
            let value = std::ffi::OsString::from_wide(wide);
            assert!(value.to_str().is_none(), "{wide:?} is not text");
            assert!(!env_chooses(Some(&value)), "{wide:?}");
        }
    }

    /// `larp nv-profile`'s exit codes, as `main.rs` ends it: 0 set, the
    /// existing-profile refusal its own code, anything else by its number.
    #[test]
    fn nv_profile_exit_codes_say_what_became_of_the_heap() {
        assert_eq!(heap_outcome(0), Ok(()));
        assert_eq!(heap_outcome(NV_PROFILE_EXISTING_PROFILE_EXIT), Err(HeapFailure::ExistingProfile));
        assert_eq!(heap_outcome(1), Err(HeapFailure::Exit(1)));
        assert_ne!(NV_PROFILE_EXISTING_PROFILE_EXIT, 1, "1 is every other failure of `larp`");
        assert_ne!(NV_PROFILE_EXISTING_PROFILE_EXIT, 2, "2 is a command-line error");
    }

    /// A failure takes the size off the menu (it no longer says it is
    /// pending), success and an unknown end keep it, and an earlier request
    /// that ends late leaves the later one alone.
    #[test]
    fn a_request_that_ends_settles_only_itself() {
        let running = |id, mb| Some(HeapRequest { id, ask: HeapAsk::Running(mb) });

        let mut slot = running(7, 2048);
        settle(&mut slot, 6, 1024, Some(1));
        assert_eq!(slot, running(7, 2048), "a replaced request must not touch the newer one");
        settle(&mut slot, 7, 2048, Some(NV_PROFILE_EXISTING_PROFILE_EXIT));
        assert_eq!(slot.map(|r| r.ask), Some(HeapAsk::Failed(HeapFailure::ExistingProfile)));

        let mut slot = running(1, 1024);
        settle(&mut slot, 1, 1024, Some(5));
        assert_eq!(slot.map(|r| r.ask), Some(HeapAsk::Failed(HeapFailure::Exit(5))));

        for code in [Some(0), None] {
            let mut slot = running(1, 1024);
            settle(&mut slot, 1, 1024, code);
            assert_eq!(slot.map(|r| r.ask), Some(HeapAsk::Asked(1024)), "{code:?}");
        }

        let mut empty = None;
        settle(&mut empty, 1, 1024, Some(1));
        assert_eq!(empty, None);
    }

    /// The device-removal report keeps whose profile the heap is in, so it
    /// offers the plain command only for larp's own.
    #[test]
    fn the_removal_report_keeps_the_heap_target() {
        use larp_gpu::nvheap::Target;
        let larp = std::path::Path::new(r"D:\Games\Larp\bin\larp.exe");
        assert_eq!(
            removal_target(&HeapTarget::Ours, Some(larp)),
            Target::Ours(Some(r"D:\Games\Larp\bin\larp.exe".to_owned()))
        );
        assert_eq!(removal_target(&HeapTarget::Ours, None), Target::Ours(None));
        assert_eq!(
            removal_target(&HeapTarget::Existing("Some Other Game".to_owned()), Some(larp)),
            Target::Existing("Some Other Game".to_owned())
        );
        assert_eq!(removal_target(&HeapTarget::ByPath, Some(larp)), Target::ByPath);
    }

    /// A renamed copy is named by its own path, in the words the advisor's
    /// command starts with, so the two cannot name different executables:
    /// `larp.exe` asking would write `larp.exe`'s profile and leave the
    /// copy's name out.
    #[test]
    fn the_removal_report_names_the_started_executable_as_the_advisor_does() {
        use larp_gpu::nvheap::Target;
        for exe in [r"D:\Games\Larp\bin\unlisted.exe", r"C:\My Games\O'Neil\unlisted.exe"] {
            let Target::Ours(Some(run)) = removal_target(&HeapTarget::Ours, Some(std::path::Path::new(exe))) else {
                panic!("{exe}: no command");
            };
            assert!(run.contains("unlisted.exe") && !run.contains("larp.exe"), "{run}");
            assert_eq!(format!("{run} nv-profile --mb 1024"), nv_heap_command(exe, 1024, false));
        }
    }

    /// The menu starts `larp nv-profile` only when its write reaches the
    /// profile that applies, and never opts in to another program's.
    #[test]
    fn the_menu_does_not_start_nv_profile_for_a_profile_it_may_not_change() {
        assert_eq!(heap_preflight(2048, None), None, "no read: nothing to stop it");
        assert_eq!(heap_preflight(2048, Some(&HeapTarget::Ours)), None, "larp's own profile");

        let existing = HeapTarget::Existing("Some Other Game".to_owned());
        let line = heap_preflight(2048, Some(&existing)).expect("another program's profile");
        assert!(line.contains("\"Some Other Game\""), "{line}");
        assert!(line.contains("2048 MiB not changed"), "{line}");
        assert!(!line.contains("--allow-existing-profile"), "{line}");

        let note = larp_core::i18n::format("look.heap.existing_profile", &[&"Some Other Game"]);
        assert!(note.contains("Some Other Game"), "{note}");
        assert!(!note.contains("--allow-existing-profile"), "{note}");

        let line = heap_preflight(1024, Some(&HeapTarget::ByPath)).expect("a full-path match");
        assert!(line.contains("1024 MiB not changed"), "{line}");
        assert!(line.contains("NVIDIA Profile Inspector"), "{line}");
    }

    #[test]
    fn the_log_says_whether_nv_profile_changed_the_heap() {
        let exe = r"C:\My Games\Larp\bin\larp.exe";
        assert!(heap_ended_line(exe, 2048, Ok(())).contains("2048 MiB set by larp nv-profile"));
        let refused = heap_ended_line(exe, 2048, Err(HeapFailure::ExistingProfile));
        assert!(refused.contains("2048 MiB NOT changed"), "{refused}");
        assert!(refused.contains("existing NVIDIA profile"), "{refused}");
        let failed = heap_ended_line(exe, 1024, Err(HeapFailure::Exit(5)));
        assert!(failed.contains("1024 MiB NOT changed"), "{failed}");
        assert!(failed.contains("exit code 5"), "{failed}");
        assert!(
            failed.contains(r"& 'C:\My Games\Larp\bin\larp.exe' nv-profile --mb 1024"),
            "failure log must name the full quoted executable path: {failed}"
        );
    }

    /// The heap's size reaches the log at the start (#2925), and nothing is
    /// said without an NVIDIA driver.
    #[test]
    fn heap_line_says_the_size_and_nothing_without_an_nvidia_driver() {
        assert_eq!(heap_line(None), None);
        assert_eq!(
            heap_line(Some(None)).as_deref(),
            Some("shader heap: 512 MiB, the driver's default")
        );
        assert_eq!(heap_line(Some(Some(2048))).as_deref(), Some("shader heap: 2048 MiB, from the driver profile"));
    }

    #[test]
    fn performance_preset_only_uses_known_picture_settings() {
        for &(key, value) in PERFORMANCE_SETTINGS {
            let setting = larp_game::settings::SETTINGS
                .iter()
                .find(|setting| setting.key == key)
                .unwrap();
            assert_eq!(
                setting.page,
                larp_game::settings::Page::Picture,
                "{key} must remain a tested picture setting"
            );
            assert!(super::super::parse(setting, value).is_some(), "{key} must offer {value}");
        }
    }

    /// Alt+Enter keeps the mode it switched to in the menu's file, the way
    /// the menu's row does: borderless written, windowed (the default) taken
    /// out, and a switch to what is already kept writes nothing.
    #[test]
    fn alt_enter_keeps_the_display_mode_for_the_next_start() {
        if fixed(STARTS.iter().position(|o| o.key == "display_mode").expect("display_mode")) {
            return; // LARP_DISPLAY_MODE set where the tests run: the option is fixed
        }
        let dir = std::env::temp_dir().join(format!("larp-extra-alt-enter-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("a scratch folder");
        let mut s = State {
            path: dir.join("settings.ini"),
            file: super::super::file::File::parse(""),
            opts: Vec::new(),
            menu: super::super::menu::Menu::default(),
            manager: None,
            live: false,
            applied: false,
        };
        let kept = |s: &State| menu::value(s, "display_mode");
        alt_enter_switched(&mut s, true);
        let after_on = kept(&s);
        let file_on = std::fs::read_to_string(dir.join("menu_style.ini")).unwrap_or_default();
        alt_enter_switched(&mut s, true);
        let after_again = kept(&s);
        alt_enter_switched(&mut s, false);
        let after_off = kept(&s);
        let file_off = std::fs::read_to_string(dir.join("menu_style.ini")).unwrap_or_default();
        let _ = std::fs::remove_dir_all(&dir);
        assert_eq!(after_on.as_deref(), Some("borderless"));
        assert!(file_on.contains("display_mode = borderless"), "{file_on:?}");
        assert_eq!(after_again.as_deref(), Some("borderless"));
        assert_eq!(after_off, None);
        assert!(!file_off.contains("display_mode"), "{file_off:?}");
    }

    #[test]
    fn every_start_option_has_a_default_first_and_distinct_values() {
        for o in STARTS {
            let mut seen: Vec<&str> = Vec::new();
            for (v, _) in o.values {
                assert!(!seen.contains(v), "{}: {v} twice", o.key);
                seen.push(v);
            }
        }
    }

    /// `larp run` sets each start option's variable from the menu's file, so
    /// a variable in the warm manifest's identity throws the manifest away at
    /// the next start whenever the option changes in the menu. Every option's
    /// variable keeps the manifest, except the ones named here, which a
    /// pipeline may depend on: an option added later is classified here.
    #[test]
    fn every_start_variable_is_classified_for_the_warm_manifest() {
        const IN_THE_IDENTITY: [&str; 2] = ["LARP_MFG_UNLOCKER", "LARP_FG_BACKEND"];
        let vars: Vec<&str> = STARTS.iter().filter_map(|o| o.first).filter(|f| f.starts_with("LARP_")).collect();
        for named in ["LARP_PANEL_COLOR", "LARP_DISPLAY_MODE"].iter().chain(&IN_THE_IDENTITY) {
            assert!(vars.contains(named), "{named} is no start option's variable: {vars:?}");
        }
        for var in vars {
            assert_eq!(
                larp_gpu::pipeline::keeps_warm_manifest(var),
                !IN_THE_IDENTITY.contains(&var),
                "{var}: a start option's variable the warm manifest's identity treats otherwise than listed here"
            );
        }
    }

    /// The advisor row's fast path reads the runtime switch exactly,
    /// quoted values included: cmd stores `set LARP_NO_ADVISOR="0"` with
    /// the quotes, and the runtime strips them, so `"0"` must not silence.
    #[test]
    fn advisor_silenced_matches_the_runtime_switch() {
        use std::ffi::OsStr;
        for value in ["1", "on", "ON", "yes", "\"yes\"", "maybe", "\"maybe\""] {
            assert!(advisor_silenced(OsStr::new(value)), "{value:?} should silence");
        }
        for value in ["0", "off", "no", "", " ", "\"0\"", "\"off\"", "\"\"", "\" \""] {
            assert!(!advisor_silenced(OsStr::new(value)), "{value:?} should not silence");
        }
    }

    /// The F10 row index follows the inverted runtime switch, including
    /// one pair of cmd quotes, blank values, and unknown words.
    #[test]
    fn advisor_selection_index_maps_switch_words_to_the_f10_row() {
        let advisor = &STARTS[start("advisor").expect("advisor row")];
        for (raw, expected) in [
            (r#""0""#, 0),
            (r#""off""#, 0),
            (r#""yes""#, 1),
            (r#""""#, 0),
            (r#""maybe""#, 1),
        ] {
            assert_eq!(
                advisor_selection_index(advisor, std::ffi::OsStr::new(raw)),
                Some(expected),
                "{raw:?} must select F10 advisor row index {expected}"
            );
        }
    }

    /// Non-text reads as not silenced, as the runtime switch reads it off.
    #[cfg(unix)]
    #[test]
    fn advisor_silenced_reads_non_text_as_not_silenced() {
        use std::os::unix::ffi::OsStrExt;
        assert!(!advisor_silenced(std::ffi::OsStr::from_bytes(&[0xFF])));
    }

    #[cfg(windows)]
    #[test]
    fn advisor_silenced_reads_a_lone_surrogate_as_not_silenced() {
        use std::os::windows::ffi::OsStringExt;
        let value = std::ffi::OsString::from_wide(&[0xD800]);
        assert!(!advisor_silenced(value.as_os_str()));
    }

    #[test]
    fn env_and_cli_values_map_to_start_option_choices() {
        let by_key = |k: &str| &STARTS[start(k).unwrap_or_else(|| panic!("missing start {k}"))];
        let val = |k: &str, raw: &str| {
            let o = by_key(k);
            match_first_value(o, raw).map(|idx| o.values[idx].0)
        };

        assert_eq!(val("fg_backend", "streamline"), Some("streamline"));
        assert_eq!(val("fg_backend", " STREAMLINE "), Some("streamline"));
        assert_eq!(val("fg_backend", "sl"), Some("streamline"));
        assert_eq!(val("fg_backend", "ngx"), Some("ngx"));
        assert_eq!(val("fg_backend", "larp"), Some("ngx"));
        assert_eq!(val("fg_backend", "unknown"), None);

        for raw in ["nintendo", "switch", "switch-pro", " SWITCH-PRO "] {
            assert_eq!(val("prompts", raw), Some("nintendo"), "{raw}");
        }
        assert_eq!(val("prompts", "auto"), Some("auto"));
        assert_eq!(val("prompts", "xbox"), Some("xbox"));
        assert_eq!(val("prompts", "ps5"), Some("playstation"));
        assert_eq!(val("prompts", "keyboard"), Some("keys"));

        assert_eq!(val("advisor", "1"), Some("0"));
        assert_eq!(val("advisor", "true"), Some("0"));
        assert_eq!(val("advisor", "yes"), Some("0"));
        assert_eq!(val("advisor", "maybe"), Some("0"));
        assert_eq!(val("advisor", "0"), Some("1"));
        assert_eq!(val("advisor", "off"), Some("1"));
        // One pair of surrounding quotes goes, as the runtime switch reads
        // it; a quoted blank chooses nothing here, as a blank does.
        assert_eq!(val("advisor", "\"0\""), Some("1"));
        assert_eq!(val("advisor", "\"off\""), Some("1"));
        assert_eq!(val("advisor", "\"yes\""), Some("0"));
        assert_eq!(val("advisor", "\"maybe\""), Some("0"));
        assert_eq!(val("advisor", "\"\""), None);

        assert_eq!(val("mfg_unlocker", "1"), Some("1"));
        assert_eq!(val("mfg_unlocker", "true"), Some("1"));
        assert_eq!(val("perf_overlay", "medium"), Some("1"));
        assert_eq!(val("perf_overlay", "small"), Some("mini"));
        assert_eq!(val("panel_scale", "120%"), Some("120"));
        assert_eq!(val("panel_corner", "top_right"), Some("top-right"));
        assert_eq!(val("sensitivity", "1.0"), Some("1"));
        assert_eq!(val("stream_budget", "4000"), Some("4000"));

        let args = |s: &[&str]| s.iter().map(|v| (*v).to_owned()).collect::<Vec<_>>();
        assert_eq!(
            cli_arg_value(args(&["larp", "run", "--stream-budget=4000"]), "--stream-budget").as_deref(),
            Some("4000")
        );
        assert_eq!(
            cli_arg_value(args(&["larp", "run", "--card-budget", "8192"]), "--card-budget").as_deref(),
            Some("8192")
        );
    }

    #[test]
    fn current_shows_env_override_when_fixed_by_environment() {
        let fg_idx = start("fg_backend").expect("fg_backend");
        let dir = std::env::temp_dir().join(format!("larp-extra-env-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("a scratch folder");
        let s = State {
            path: dir.join("settings.ini"),
            file: super::super::file::File::parse(""),
            opts: Vec::new(),
            menu: super::super::menu::Menu::default(),
            manager: None,
            live: false,
            applied: false,
        };

        let prev = std::env::var_os("LARP_FG_BACKEND");
        // SAFETY: isolated single-var test, restored before returning.
        unsafe { std::env::set_var("LARP_FG_BACKEND", "streamline") };
        let shown = STARTS[fg_idx].values[current(&s, fg_idx)].0;
        let is_fixed = fixed(fg_idx);
        match prev {
            Some(v) => unsafe { std::env::set_var("LARP_FG_BACKEND", v) },
            None => unsafe { std::env::remove_var("LARP_FG_BACKEND") },
        }
        let _ = std::fs::remove_dir_all(&dir);

        assert!(is_fixed);
        assert_eq!(shown, "streamline");
    }
}
