//! The layer's settings for the title (`larp_game::settings`): the
//! settings file beside the saves, the values it gives put into the
//! title's settings blocks at the title's own points, and the menu over
//! the game that changes them (F10, [`input`]).
//!
//! How a value reaches the title: at the entry of every
//! `frame_settings_mgr_apply` ([`applying`]), the block the title is about
//! to make current gets every value of ours, so the boot apply has them
//! before anything reads them. What this run puts in is fixed at the start
//! for an option that takes effect at the next start. An option that takes
//! effect while the title runs is changed the way the title's menu pages
//! change a setting: at the entry of the condition of the settings
//! manager's update ([`asking`]), which the title asks every frame, a copy
//! of the current block with the new value goes to the manager's set. The set keeps it as
//! pending, which the update then commits through the apply, or, for a
//! field of the title's restart list, as restart-pending with a frame
//! reset asked for, which the render thread commits at its next frame
//! boundary before it makes the renderer's resources again
//! (`larp_game::settings::When::Reset`).

mod extra;
mod bindings;
mod file;
mod look;
mod menu;
pub mod pause;
pub mod recommend;
mod share;

use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, AtomicUsize, Ordering};

use larp_game::hooks::SettingsManager;
use larp_game::settings::{BLOCK_SIZE, Kind, SETTINGS, Setting, Target, When, size, size_of};

pub use menu::{
    BACK, CONFIRM, DOWN, FIRST_PERSON, LEFT, NEXT_PAGE, PREV_PAGE, RESET, RESET_ALL, RIGHT, TOGGLE, UP, from_pad,
    input_with_state, is_open,
};
#[cfg(test)]
pub(crate) use menu::{SWALLOW_MAX, Swallow};

/// An option's value: one of its choices, or `None`, the title's own (the
/// layer's, for one of the layer's options).
type Pick = Option<usize>;

struct Opt {
    def: &'static Setting,
    /// The file's value.
    wanted: Pick,
    /// What this run puts into the title: the file's value at the start for
    /// an option that takes effect at the next start, the last one given to
    /// the title for one that takes effect at once.
    running: Pick,
    /// A change of an option that takes effect at once, waiting for the
    /// manager's next update.
    queued: Option<Pick>,
    /// The title's own value as its blocks carry it where ours is not in
    /// them (read at its first apply for every option).
    title: Option<f64>,
    /// The environment's value, when a variable fixes the option: its text
    /// and the number.
    env: Option<(String, f64)>,
}

impl Opt {
    /// The number this run writes, if any.
    fn written(&self) -> Option<f64> {
        self.env
            .as_ref()
            .map(|e| e.1)
            .or_else(|| self.running.map(|i| self.def.choices[i].value))
    }

    /// When a change takes effect in this run. One of the layer's own
    /// options does not go through the title's settings manager.
    fn when(&self, live: bool) -> When {
        match self.def.when {
            _ if matches!(self.def.target, Target::HudPlacement | Target::HudScale)
                && larp_gpu::hud_layout::virtual_hud() =>
            {
                if larp_gpu::hud_layout::live() {
                    When::Reset
                } else {
                    When::Start("the experimental HUD frame reset is unavailable")
                }
            }
            When::Now | When::Reset if !live && self.def.target.in_block() => {
                When::Start("no hook of the condition of the settings manager's update")
            }
            When::Reset if matches!(self.def.target, Target::Upscaler | Target::UpscalerScale) && !larp_gpu::dlss::live() => {
                When::Start("neither DLSS nor FSR is there, or no hook of the title's frame reset")
            }
            w => w,
        }
    }

    /// The title's value as it takes effect: its own, but for the render
    /// scale, whose own upscaler renders at two thirds whatever it holds
    /// (`larp_gpu::dlss` `own_sizes`) while it is left to the title.
    pub(crate) fn title_in_effect(&self) -> Option<f64> {
        if self.def.key == "scaling_mode" {
            return self.def.choices.iter().find(|c| c.text == "2/3").map(|c| c.value);
        }
        self.title
    }

    fn text(&self, pick: Pick) -> String {
        match pick {
            Some(i) => self.def.choices[i].text.to_owned(),
            None if let Some(ours) = self.def.target.layer_default() => format!("default ({ours})"),
            None if self.def.key == "scaling_mode" => "title (console default)".to_owned(),
            None => match self.title_in_effect() {
                Some(v) => format!("title ({})", self.number(v)),
                None => "title".to_owned(),
            },
        }
    }

    /// Display text for the F10 overlay menu (localised, unlike [`Self::text`]).
    fn display_text(&self, pick: Pick) -> String {
        match pick {
            Some(i) => display_choice(self.def.target, self.def.choices[i].text),
            None if let Some(ours) = self.def.target.layer_default() => {
                let default_word = larp_core::i18n::text("menu.value.default");
                let ours_label = match self.def.target {
                    Target::Upscaler | Target::FrameGenerator => {
                        larp_core::i18n::text("menu.default.dlss_or_fsr").to_owned()
                    }
                    _ => display_choice(self.def.target, ours),
                };
                format!("{default_word} ({ours_label})")
            }
            None if self.def.key == "scaling_mode" => {
                let title_word = larp_core::i18n::text("menu.value.title");
                format!("{title_word} ({})", larp_core::i18n::text("menu.value.console_default"))
            }
            None => {
                let title_word = larp_core::i18n::text("menu.value.title");
                match self.title_in_effect() {
                    Some(v) => {
                        let shown = display_choice(self.def.target, &self.number(v));
                        format!("{title_word} ({shown})")
                    }
                    None => title_word.to_owned(),
                }
            }
        }
    }

    /// A number as its choice's text if one has it.
    fn number(&self, v: f64) -> String {
        if let Some(c) = self.def.choices.iter().find(|c| (c.value - v).abs() < 1e-4) {
            return c.text.to_owned();
        }
        if let Some(text) = self.def.title_only_choice(v) {
            return text.to_owned();
        }
        if let Target::OutputSize { .. } = self.def.target {
            let (w, h) = size_of(v);
            return format!("{w}x{h}");
        }
        let t = format!("{v:.3}");
        t.trim_end_matches('0').trim_end_matches('.').to_owned()
    }
}

struct State {
    path: PathBuf,
    file: file::File,
    opts: Vec<Opt>,
    menu: menu::Menu,
    /// The title's settings manager as the hooks found it, and whether its
    /// update is hooked (changes at once).
    manager: Option<&'static SettingsManager>,
    live: bool,
    /// The title's first apply was seen.
    applied: bool,
}

static STATE: Mutex<Option<State>> = Mutex::new(None);
/// A change waits for the manager's update: the one thing the update's
/// hook reads while none does.
static QUEUED: AtomicBool = AtomicBool::new(false);
/// The title's settings manager update's condition was hooked: a change
/// made while the title runs takes effect at once, and [`asking`] runs
/// every frame (the LOD scale's hold rides on it).
static LIVE: AtomicBool = AtomicBool::new(false);
/// The key of the option whose value the world LOD scale is held at
/// ([`lod_scale_once`]): `object_detail_distance`, `lod_scale` before #2309
/// renamed it (the file's old key is read as this one,
/// `larp_game::settings`).
const LOD_KEY: &str = "object_detail_distance";
/// The world LOD scale the [`LOD_KEY`] option asked for, as f32 bits (`0` =
/// nothing asked): the title's LOD start-up stores 1.0 over it and a
/// subsystem init 0.0, and its per-frame consumer divides by it, so
/// [`lod_scale_once`] puts the asked value back. Set at each of the title's
/// applies ([`applying`]) and when a live change is handed over
/// ([`asking`]), which the title's set may take as no change (no apply
/// follows then).
static LOD_WANT: AtomicU32 = AtomicU32::new(0);
/// Where the title keeps that scale in the image (the table's global; `0`
/// until `apps/larp` `hooks.rs` `lod_scale` installed it).
static LOD_SCALE_AT: AtomicUsize = AtomicUsize::new(0);
/// Corrections said so far, to the log's sixteen lines a run.
static LOD_SAID: AtomicU8 = AtomicU8::new(0);
/// Whether the F10 settings menu overlay is currently open (lock-free read).
static MENU_OPEN: AtomicBool = AtomicBool::new(false);
/// [`load`] found no settings file and wrote one: the first start of a new
/// install ([`recommend::offer`] asks then).
static FRESH: AtomicBool = AtomicBool::new(false);

pub(super) fn menu_open() -> bool {
    MENU_OPEN.load(Ordering::Relaxed)
}

pub(super) fn set_menu_open(open: bool) {
    MENU_OPEN.store(open, Ordering::Relaxed);
}

#[cfg(test)]
pub(crate) fn set_menu_open_for_test(open: bool) {
    set_menu_open(open);
}

/// The settings of this run, locked.
///
/// For test authors: a test that installs or changes [`STATE`] (through this,
/// or through [`applying`], [`asking`] or the menu's input), or reads or writes
/// [`LOD_WANT`], [`LOD_SCALE_AT`] or [`QUEUED`], must hold `test_globals()`
/// for its whole run. The harness runs tests on parallel threads, and this
/// lock alone does not keep another test's state from replacing its own.
fn state() -> std::sync::MutexGuard<'static, Option<State>> {
    STATE.lock().unwrap_or_else(|e| e.into_inner())
}

/// Held by every test that installs [`STATE`] or reads or writes the LOD
/// hold's globals ([`LOD_WANT`], [`LOD_SCALE_AT`], [`QUEUED`]): the test
/// harness runs tests on parallel threads, and these are the process's.
#[cfg(test)]
pub(crate) fn test_globals() -> std::sync::MutexGuard<'static, ()> {
    static HELD: Mutex<()> = Mutex::new(());
    HELD.lock().unwrap_or_else(|e| e.into_inner())
}

fn output_size_alias(text: &str) -> &str {
    let t = text.trim();
    if t.eq_ignore_ascii_case("4k") || t.eq_ignore_ascii_case("2160p") {
        "3840x2160"
    } else if t.eq_ignore_ascii_case("1440p") {
        "2560x1440"
    } else if t.eq_ignore_ascii_case("1080p") {
        "1920x1080"
    } else if t.eq_ignore_ascii_case("936p") {
        "1664x936"
    } else if t.eq_ignore_ascii_case("720p") {
        "1280x720"
    } else {
        t
    }
}

/// One of the title's sizes as a number, from its text (`2560x1440`) or
/// shorthand (`1440p`); `None` if it is neither.
fn output_size_value(s: &Setting, text: &str) -> Option<f64> {
    let key = output_size_alias(text);
    s.choices
        .iter()
        .find(|c| c.text.eq_ignore_ascii_case(key))
        .map(|c| c.value)
}

/// The choice of `s` whose text is `value` (any case) or whose number it
/// is; `Some(None)` for `default`, `None` if it is neither.
fn parse(s: &Setting, value: &str) -> Option<Pick> {
    if value.eq_ignore_ascii_case("default") {
        return Some(None);
    }
    let lookup = if matches!(s.target, Target::OutputSize { .. }) {
        output_size_alias(value)
    } else {
        value
    };
    if let Some(i) = s
        .choices
        .iter()
        .position(|c| c.text.eq_ignore_ascii_case(lookup))
    {
        return Some(Some(i));
    }
    let n = value.parse::<f64>().ok()?;
    s.choices
        .iter()
        .position(|c| (c.value - n).abs() < 1e-4)
        .map(Some)
}

/// The environment's value for `s`, if a variable fixes it.
fn env(s: &Setting, rejected: &mut Vec<String>) -> Option<(String, f64)> {
    let var = s.env?;
    env_with(s, var, &|name| std::env::var(name).ok(), rejected)
}

/// [`env`] with the variable's text taken by `lookup` (a closure, so a test
/// can inject it and no process-global variable is set).
fn env_with(
    s: &Setting,
    var: &str,
    lookup: &dyn Fn(&str) -> Option<String>,
    rejected: &mut Vec<String>,
) -> Option<(String, f64)> {
    let text = if matches!(s.target, Target::OutputSize { .. }) {
        // The first variable that is set and whose trimmed text is a value
        // this option takes; empty/blank values are treated as unset, and
        // an invalid value is reported under its own variable name before
        // falling through so a valid `LARP_RESOLUTION` still counts.
        for name in ["LARP_NATIVE_OUTPUT", "LARP_NATIVE_SIZE", var] {
            let Some(raw) = lookup(name) else {
                continue;
            };
            let trimmed = raw.trim();
            if trimmed.is_empty() {
                continue;
            }
            if let Some(value) = output_size_value(s, trimmed) {
                return Some((trimmed.to_owned(), value));
            }
            rejected.push(format!(
                "{name}={trimmed:?} (accepted: {})",
                env_values(s)
            ));
        }
        return None;
    } else {
        lookup(var)?
    };
    let value = match s.target {
        // One of the option's own values, by its text (as `settings.ini`
        // takes it), or a part of the output's size.
        Target::UpscalerScale => {
            let t = text.trim();
            s.choices
                .iter()
                .find(|c| c.text.eq_ignore_ascii_case(t))
                .map(|c| c.value)
                .or_else(|| t.parse::<f64>().ok().filter(|v| (0.33..=1.0).contains(v)))
        }
        Target::Field { .. } => text
            .trim()
            .parse::<u32>()
            .ok()
            .filter(|r| (1..=1000).contains(r))
            .map(f64::from),
        // One of the option's own values, by its text, or its number; off
        // (`off` or `0`) also leaves the title's upscaler unhooked
        // (`larp_gpu::dlss::wanted`).
        Target::Upscaler | Target::FrameGenerator => match text.trim() {
            "0" if s.target == Target::Upscaler => Some(0.0),
            "1" => Some(1.0),
            "2" => Some(2.0),
            "3" => Some(3.0),
            "4" if s.target == Target::FrameGenerator => Some(4.0),
            t => s.choices.iter().find(|c| c.text.eq_ignore_ascii_case(t)).map(|c| c.value),
        },
        // A strength from 0 to 1, or off.
        Target::Sharpening => match text.trim() {
            t if t.eq_ignore_ascii_case("off") => Some(0.0),
            t => t.parse::<f64>().ok().filter(|v| (0.0..=1.0).contains(v)),
        },
        Target::Exposure => match text.trim() {
            t if t.eq_ignore_ascii_case("off") => Some(0.0),
            t => t.parse::<f64>().ok().filter(|v| (-2.0..=2.0).contains(v)),
        },
        // One of the option's own values, by its text.
        Target::HudPlacement | Target::HudScale | Target::Reflex | Target::Fov(_) | Target::DrawScale => s.choices.iter().find(|c| c.text.eq_ignore_ascii_case(text.trim())).map(|c| c.value),
        // The same, or the variable's numbers: 0 none, 1 or 2 one picture
        // to each frame, 3 two, 4 three, 5 four, 6 five.
        Target::FrameGeneration => match text.trim() {
            "0" => Some(0.0),
            "1" | "2" => Some(1.0),
            "3" => Some(2.0),
            "4" => Some(3.0),
            "5" => Some(4.0),
            "6" => Some(5.0),
            t => s.choices.iter().find(|c| c.text.eq_ignore_ascii_case(t)).map(|c| c.value),
        },
        // One of the title's sizes, by its text (`2560x1440`) or shorthand (`1440p`).
        Target::OutputSize { .. } => output_size_value(s, text.trim()),
        // The levels down, 0 to 2 (0 or 1 for a switch), or one of the
        // option's own values.
        Target::TextureDetail
        | Target::FirstPersonOnFoot
        | Target::FirstPersonVehicle => match text.trim() {
            "0" => Some(0.0),
            "1" => Some(1.0),
            "2" if s.target == Target::TextureDetail => Some(2.0),
            t => s.choices.iter().find(|c| c.text.eq_ignore_ascii_case(t)).map(|c| c.value),
        },
        Target::NvapiCvv
        | Target::HdrOutput
        | Target::Vignette
        | Target::FilmGrain
        | Target::LensFlares
        | Target::WeatherFix
        | Target::RayReconstruction
        | Target::AntiLag2 => switch_value(&text),
        // Nits, any number of the variable's range (`larp_gpu::hdr`).
        Target::HdrPaperWhite => nits_value(&text, 80.0, 500.0),
        Target::HdrPeakNits => nits_value(&text, 200.0, 10_000.0),
        Target::Language => {
            let trimmed = text.trim();
            if trimmed.eq_ignore_ascii_case("auto") || trimmed.eq_ignore_ascii_case("system") {
                Some(-1.0)
            } else {
                larp_core::i18n::language_tag(trimmed)
                    .and_then(|tag| s.choices.iter().find(|c| c.text.eq_ignore_ascii_case(tag)))
                    .map(|c| c.value)
            }
        }
    };
    match value {
        Some(v) => Some((text.trim().to_owned(), v)),
        // Blank (cmd keeps the space of `set LARP_UPSCALER= && ...`): unset,
        // as the start options' variables take it (`extra::env_chooses`).
        None if text.trim().is_empty() => None,
        None => {
            rejected.push(format!(
                "{var}={:?} (accepted: {})",
                text.trim(),
                env_values(s)
            ));
            None
        }
    }
}

/// A switch's value as a variable gives it: `0`, `off`, `false`, `no` or
/// `1`, `on`, `true`, `yes`, any case, the spaces around it left out.
fn switch_value(text: &str) -> Option<f64> {
    match text.trim().to_ascii_lowercase().as_str() {
        "0" | "off" | "false" | "no" => Some(0.0),
        "1" | "on" | "true" | "yes" => Some(1.0),
        _ => None,
    }
}

/// A variable's number of nits, brought within `least` to `most` (as
/// `larp_gpu::hdr` always took these variables); none if it is no number.
fn nits_value(text: &str, least: f64, most: f64) -> Option<f64> {
    text.trim().parse::<f64>().ok().filter(|v| v.is_finite()).map(|v| v.clamp(least, most))
}

/// What [`env`] takes for `s`, for its warning: `settings.ini`'s warning
/// lists the file's values, and a variable takes some the file does not
/// (numbers, ranges, shorthands).
fn env_values(s: &Setting) -> String {
    let names = || {
        s.choices
            .iter()
            .map(|c| c.text)
            .collect::<Vec<_>>()
            .join(", ")
    };
    match s.target {
        Target::UpscalerScale => format!("{}, or a number from 0.33 to 1", names()),
        Target::Field { .. } => "a whole number from 1 to 1000".to_owned(),
        Target::Upscaler => format!("{}, or 0 to 3", names()),
        Target::FrameGenerator => format!("{}, or 1 to 4", names()),
        Target::Sharpening => "off, or a number from 0 to 1".to_owned(),
        Target::Exposure => "off, or a number from -2 to 2".to_owned(),
        Target::HudPlacement | Target::HudScale | Target::Reflex | Target::Fov(_) | Target::DrawScale => names(),
        Target::FrameGeneration => format!("{}, or 0 to 6", names()),
        Target::OutputSize { .. } => {
            format!("{}, 4k, 2160p, 1440p, 1080p, 936p, 720p", names())
        }
        Target::TextureDetail => format!("{}, or 0 to 2", names()),
        Target::FirstPersonOnFoot | Target::FirstPersonVehicle => format!("{}, or 0 or 1", names()),
        Target::NvapiCvv
        | Target::HdrOutput
        | Target::Vignette
        | Target::FilmGrain
        | Target::LensFlares
        | Target::WeatherFix
        | Target::RayReconstruction
        | Target::AntiLag2 => "on, off, 1, 0, true, false, yes, no".to_owned(),
        Target::HdrPaperWhite => format!("{}, or a number of nits from 80 to 500", names()),
        Target::HdrPeakNits => format!("{}, or a number of nits from 200 to 10000", names()),
        Target::Language => format!("auto, system, {}", names()),
    }
}

/// The single warning emitted for rejected environment overrides; none if there are no rejections.
fn invalid_environment_warning(rejected: &[String]) -> Option<String> {
    if rejected.is_empty() {
        return None;
    }
    Some(format!(
        "settings: ignored {} invalid environment overrides: {}. See the startup settings summary for the values used.",
        rejected.len(),
        rejected.join("; ")
    ))
}

fn first_person_allowed(value: Option<f64>) -> bool {
    value.unwrap_or(1.0) >= 0.5
}

/// Gives the layer the value of one of its own options that takes effect
/// while the title runs (None means its default); nothing for the others.
fn ours(target: Target, value: Option<f64>) {
    use larp_gpu::reflex::{self, Mode};
    match target {
        Target::Reflex => reflex::set(match value {
            Some(0.0) => Mode::Off,
            Some(2.0) => Mode::Boost,
            _ => Mode::On,
        }),
        Target::AntiLag2 => larp_gpu::antilag::set(value == Some(1.0)),
        Target::FrameGeneration => {
            larp_gpu::dlssfg::ask(value.unwrap_or(0.0) as u32);
        }
        Target::Upscaler => larp_gpu::dlss::ask_upscaler(value.map(|v| v as u32)),
        Target::UpscalerScale => larp_gpu::dlss::ask_scale(value.unwrap_or(0.5)),
        Target::Sharpening => larp_gpu::sharpen::ask(value.unwrap_or(larp_gpu::sharpen::DEFAULT)),
        Target::RayReconstruction => larp_gpu::rr::ask(value.map(|v| v >= 0.5)),
        Target::Exposure => larp_gpu::planes::ask_exposure(value.unwrap_or(0.0)),
        Target::HdrOutput => larp_gpu::hdr::ask_hdr(value.map(|v| v >= 0.5)),
        Target::HdrPaperWhite => larp_gpu::hdr::ask_paper_white(value.map(|v| v as f32)),
        Target::HdrPeakNits => larp_gpu::hdr::ask_max_nits(value.map(|v| v as f32)),
        Target::HudPlacement => larp_gpu::hud_layout::ask_placement(value.unwrap_or(0.0)),
        Target::HudScale => larp_gpu::hud_layout::ask_scale(value.unwrap_or(1.0)),
        Target::FrameGenerator => larp_gpu::dlssfg::ask_generator(value.map(|v| v as u32)),
        Target::TextureDetail => larp_gpu::cardmem::ask_texture_drop(value.unwrap_or(0.0) as u32),
        Target::NvapiCvv => larp_gpu::nvapi::ask(value.is_some_and(|v| v >= 0.5)),
        Target::FirstPersonOnFoot => crate::firstperson::set_on_foot(first_person_allowed(value)),
        Target::FirstPersonVehicle => crate::firstperson::set_vehicle(first_person_allowed(value)),
        Target::Vignette => crate::screenfx::set(crate::screenfx::Effect::Vignette, value == Some(0.0)),
        Target::FilmGrain => crate::screenfx::set(crate::screenfx::Effect::FilmGrain, value == Some(0.0)),
        Target::LensFlares => crate::screenfx::set(crate::screenfx::Effect::LensFlares, value == Some(0.0)),
        Target::Fov(view) => crate::fov::set(view, value.map(|v| v as f32)),
        Target::WeatherFix => crate::weather::set(value.map(|v| v >= 0.5)),
        Target::Language => {
            const LANG_TAGS: [&str; 11] =
                ["en", "de", "fr", "pl", "tr", "zh-CN", "zh-TW", "es", "pt-BR", "ru", "it"];
            let tag = match value {
                Some(v) if v >= 0.0 => LANG_TAGS.get(v as usize).copied(),
                _ => None,
            };
            larp_core::i18n::set_language(tag);
        }
        Target::Field { .. } | Target::OutputSize { .. } | Target::DrawScale => {}
    }
}

fn display_choice(target: Target, text: &str) -> String {
    if target == Target::Language {
        return larp_core::i18n::language_name(text).unwrap_or(text).to_owned();
    }
    let key = match text {
        "off" => Some("menu.choice.off"),
        "on" => Some("menu.choice.on"),
        "low" => Some("menu.choice.low"),
        "medium" => Some("menu.choice.medium"),
        "high" => Some("menu.choice.high"),
        "ultra" => Some("menu.choice.ultra"),
        "custom" => Some("menu.choice.custom"),
        "special" => Some("menu.choice.special"),
        "native" => Some("menu.choice.native"),
        "ultra quality" => Some("menu.choice.ultra_quality"),
        "quality" => Some("menu.choice.quality"),
        "balanced" => Some("menu.choice.balanced"),
        "performance" => Some("menu.choice.performance"),
        "ultra performance" => Some("menu.choice.ultra_performance"),
        "boost" => Some("menu.choice.boost"),
        "full" => Some("menu.choice.full"),
        "1 level down" => Some("menu.choice.1_level_down"),
        "2 levels down" => Some("menu.choice.2_levels_down"),
        "auto" => Some("menu.choice.auto"),
        "centered" => Some("menu.choice.centered"),
        "screen edges" => Some("menu.choice.screen_edges"),
        _ => None,
    };
    key.map_or_else(|| text.to_owned(), |k| larp_core::i18n::text(k).to_owned())
}

/// How one of the layer's own options stands, where it can say: a line
/// for the menu, empty with nothing to say.
fn ours_status(target: Target) -> String {
    match target {
        Target::Reflex => larp_gpu::reflex::status(),
        Target::AntiLag2 => larp_gpu::antilag::status(),
        Target::FrameGeneration => larp_gpu::dlssfg::status(),
        Target::Upscaler | Target::UpscalerScale => larp_gpu::dlss::status(),
        Target::Sharpening => larp_gpu::sharpen::status(),
        Target::RayReconstruction => larp_gpu::rr::status(),
        Target::Exposure => larp_gpu::planes::exposure_status(),
        Target::HudPlacement | Target::HudScale => String::new(),
        Target::FrameGenerator => larp_gpu::dlssfg::status(),
        Target::TextureDetail => larp_gpu::cardmem::texture_drop_status(),
        Target::NvapiCvv => larp_gpu::nvapi::status(),
        Target::WeatherFix => crate::weather::status(),
        Target::Language
        | Target::FirstPersonOnFoot | Target::FirstPersonVehicle
        | Target::Vignette
        | Target::FilmGrain
        | Target::LensFlares
        | Target::HdrOutput
        | Target::HdrPaperWhite
        | Target::HdrPeakNits
        | Target::Fov(_)
        | Target::Field { .. }
        | Target::OutputSize { .. }
        | Target::DrawScale => String::new(),
    }
}

pub use extra::{
    HeapRead, HeapTarget, NV_PROFILE_EXISTING_PROFILE_EXIT, env_chooses, nv_heap_command,
    set_by_menu, shader_heap_is,
};

/// The menu's own file beside the settings file (`menu::menu_file`).
fn menu_path(settings: &Path) -> PathBuf {
    settings.with_file_name("menu_style.ini")
}

/// A settings file's text, decoded as `controls.ini` is
/// (`mouse::decode_controls`): UTF-16 by its byte order mark, else UTF-8
/// with any byte that is not (a code page's accented letter in a comment)
/// replaced, and without a leading byte order mark. Read as strict UTF-8,
/// such a file was refused whole: none of its values was used, and the
/// menu's next change wrote it anew from what it had, nothing.
fn read_text(path: &Path) -> std::io::Result<String> {
    let text = crate::modules::gameinput::mouse::decode_controls(&std::fs::read(path)?);
    Ok(match text.strip_prefix('\u{FEFF}') {
        Some(rest) => rest.to_owned(),
        None => text,
    })
}

/// The menu's own file as key and value.
fn menu_values(settings: &Path) -> std::collections::BTreeMap<String, String> {
    let text = read_text(&menu_path(settings)).unwrap_or_default();
    text.lines()
        .filter_map(|l| {
            let (k, v) = l.split_once('=')?;
            Some((k.trim().to_owned(), v.trim().to_owned()))
        })
        .filter(|(k, v)| !k.is_empty() && !v.is_empty())
        .collect()
}

/// A value of the menu's own file beside `settings`.
pub fn menu_value(settings: &Path, key: &str) -> Option<String> {
    menu_values(settings).remove(key)
}

/// Read the menu file once on the first lookup in a startup pass. When
/// the environment and command line supply every choice, skip the file.
pub fn menu_reader(settings: &Path) -> impl Fn(&str) -> Option<String> {
    let values = std::cell::LazyCell::new(move || menu_values(settings));
    move |key| values.get(key).cloned()
}

/// The settings file's keys that are the layer's own and no option of the
/// menu: `larp run` reads them before the title starts ([`layer_value`]).
pub const LAYER_KEYS: &[&str] = &["pipeline_cache_dir", "keep_graphics_pipelines", "preload_threads"];

/// The value of one of the layer's own keys ([`LAYER_KEYS`]) in the
/// settings file at `settings`, as written (its last line); none without
/// the file or the key.
pub fn layer_value(settings: &Path, key: &str) -> Option<String> {
    let text = read_text(settings).ok()?;
    // A value with a replaced byte (a folder named in a code page) names
    // no folder that is there: as if the key were not written.
    let value = layer_value_in(&text, key)?;
    if value.contains('\u{FFFD}') {
        tracing::warn!(
            "settings: {} `{key}` has a byte that is not text in UTF-8 or UTF-16, so it is not used",
            settings.display()
        );
        return None;
    }
    Some(value)
}

fn layer_value_in(text: &str, key: &str) -> Option<String> {
    let file = file::File::parse(text);
    let mut value = None;
    for e in file.entries() {
        if e.key == key {
            value = Some(e.value.to_owned());
        }
    }
    value
}

#[cfg(test)]
mod layer_tests {
    use super::{LAYER_KEYS, SETTINGS, file, layer_value, layer_value_in, menu_value};

    #[test]
    fn a_layer_key_is_read_as_written_whatever_its_section() {
        let text = "[picture]\nresolution = default\n\n[layer]\npipeline_cache_dir = D:\\larp cache\\pipelines ; mine\n";
        assert_eq!(layer_value_in(text, "pipeline_cache_dir").as_deref(), Some(r"D:\larp cache\pipelines"));
    }

    #[test]
    fn the_last_line_of_a_layer_key_counts_and_a_missing_key_is_none() {
        let text = "pipeline_cache_dir = D:\\a\npipeline_cache_dir = default\n";
        assert_eq!(layer_value_in(text, "pipeline_cache_dir").as_deref(), Some("default"));
        assert_eq!(layer_value_in("[picture]\n", "pipeline_cache_dir"), None);
    }

    /// A settings file saved as UTF-16 (PowerShell 5's `>` and `Out-File`,
    /// Notepad's "Unicode") or with one code-page byte (an accented comment
    /// saved as ANSI) is read, as `controls.ini` is; a value with a byte
    /// that is not UTF-8 is taken as not written.
    #[test]
    fn a_settings_file_that_is_not_utf8_is_read() {
        let dir = std::env::temp_dir().join(format!("larp-settings-text-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("a scratch folder");
        let settings = dir.join("settings.ini");
        let utf16 = |text: &str| {
            let mut bytes = vec![0xFF, 0xFE];
            bytes.extend(text.encode_utf16().flat_map(u16::to_le_bytes));
            bytes
        };

        let text = "keep_graphics_pipelines = 0\r\npipeline_cache_dir = D:\\cache\r\n";
        std::fs::write(&settings, utf16(text)).unwrap();
        let from_utf16 = (
            layer_value(&settings, "keep_graphics_pipelines"),
            layer_value(&settings, "pipeline_cache_dir"),
        );

        std::fs::write(&settings, b"; r\xE9glages\npipeline_cache_dir = D:\\cache\n").unwrap();
        let beside_a_code_page_comment = layer_value(&settings, "pipeline_cache_dir");

        std::fs::write(&settings, b"pipeline_cache_dir = D:\\cach\xE9\n").unwrap();
        let a_code_page_path = layer_value(&settings, "pipeline_cache_dir");

        std::fs::write(dir.join("menu_style.ini"), utf16("console = series-s\n")).unwrap();
        let menu = menu_value(&settings, "console");

        let _ = std::fs::remove_dir_all(&dir);
        assert_eq!(from_utf16, (Some("0".to_owned()), Some(r"D:\cache".to_owned())));
        assert_eq!(beside_a_code_page_comment.as_deref(), Some(r"D:\cache"));
        assert_eq!(a_code_page_path, None);
        assert_eq!(menu.as_deref(), Some("series-s"));
    }

    #[test]
    fn startup_reads_the_menu_on_first_use_and_keeps_one_snapshot() {
        let dir = std::env::temp_dir().join(format!("larp-menu-reader-{}", std::process::id()));
        std::fs::create_dir(&dir).unwrap();
        let settings = dir.join("settings.ini");
        let menu = dir.join("menu_style.ini");
        std::fs::write(&menu, "controls = pad\n").unwrap();
        let value = super::menu_reader(&settings);
        std::fs::write(&menu, "controls = mnk\nstream_budget = 512\n").unwrap();
        let controls = value("controls");
        std::fs::write(&menu, "stream_budget = 1024\n").unwrap();
        let budget = value("stream_budget");
        let next = super::menu_reader(&settings)("stream_budget");
        std::fs::remove_file(&menu).unwrap();
        std::fs::remove_dir(&dir).unwrap();
        assert_eq!(controls.as_deref(), Some("mnk"));
        assert_eq!(budget.as_deref(), Some("512"));
        assert_eq!(next.as_deref(), Some("1024"));
    }

    #[test]
    fn layer_keys_are_no_menu_options_and_the_default_file_has_each() {
        let text = file::default_text();
        for key in LAYER_KEYS {
            assert!(SETTINGS.iter().all(|s| s.key != *key), "{key} is also an option");
            assert_eq!(layer_value_in(&text, key).as_deref(), Some("default"), "{key}");
        }
    }
}

/// The console chosen in the settings menu for the next start: true for
/// Series S, false for Series X, none if not chosen.
pub fn chosen_console(settings: &Path) -> Option<bool> {
    match menu_value(settings, "console")?.as_str() {
        "series-s" => Some(true),
        "series-x" => Some(false),
        _ => None,
    }
}

static CONSOLE_FROM_COMMAND_LINE: AtomicBool = AtomicBool::new(false);

/// Whether the command line chose the console (the menu's choice is then
/// not used).
pub fn console_from_command_line(given: bool) {
    CONSOLE_FROM_COMMAND_LINE.store(given, Ordering::Relaxed);
}

/// Writes the file's text, through a new file put in its place.
fn save(path: &Path, text: &str) -> std::io::Result<()> {
    save_ini_with(path, text, |temp, destination| std::fs::rename(temp, destination))
}

/// Publishes a complete INI file using the caller's replacement or first-save policy.
pub(crate) fn save_ini_with(
    path: &Path,
    text: &str,
    mut publish: impl FnMut(&Path, &Path) -> std::io::Result<()>,
) -> std::io::Result<()> {
    use std::io::{ErrorKind, Write};

    let mut attempt = 0u64;
    let (temp, mut file) = loop {
        let mut name = path.as_os_str().to_owned();
        name.push(format!(".{}.{attempt}.new", std::process::id()));
        let temp = PathBuf::from(name);
        match std::fs::File::create_new(&temp) {
            Ok(file) => break (temp, file),
            Err(error) if error.kind() == ErrorKind::AlreadyExists => attempt += 1,
            Err(error) => return Err(error),
        }
    };
    let written = file.write_all(text.as_bytes());
    drop(file);
    let result = written.and_then(|()| {
        // Bound time spent retrying on the input path. Windows scanners can
        // briefly deny access, sharing or locking during a rename.
        const RETRY_MS: [u64; 3] = [1, 2, 4];
        let mut delays = RETRY_MS.into_iter();
        loop {
            let Err(error) = publish(&temp, path) else { return Ok(()) };
            if !cfg!(windows) || !matches!(error.raw_os_error(), Some(5 | 32 | 33)) {
                return Err(error);
            }
            let Some(delay) = delays.next() else { return Err(error) };
            std::thread::sleep(std::time::Duration::from_millis(delay));
        }
    });
    if result.is_err() || !cfg!(windows) {
        let _ = std::fs::remove_file(temp);
    }
    result
}

/// Reads the settings file at `path`, writing it with its defaults first
/// if there is none, and says in the log what it changes. Call before the
/// title runs.
/// Returns the explicitly requested output resolution `(width, height)` from
/// `LARP_RESOLUTION` or `settings.ini`, or `None` when left at default.
pub fn requested_resolution() -> Option<(u32, u32)> {
    let guard = state();
    let s = guard.as_ref()?;
    for o in &s.opts {
        if matches!(o.def.target, Target::OutputSize { .. }) {
            let val = o
                .env
                .as_ref()
                .map(|(_, v)| *v)
                .or_else(|| o.running.map(|i| o.def.choices[i].value));
            if let Some(v) = val {
                return Some(size_of(v));
            }
        }
    }
    None
}

fn legacy_first_person_value(file: &file::File) -> Option<String> {
    file.entries()
        .filter(|e| e.key == "first_person")
        .last()
        .map(|e| e.value.to_owned())
}

fn parse_legacy_first_person(value: &str) -> Option<bool> {
    SETTINGS
        .iter()
        .find(|def| def.target == Target::FirstPersonOnFoot)
        .and_then(|def| parse(def, value))
        .map(|pick| pick == Some(1))
}

fn apply_legacy_first_person(value: &str, source: &str) {
    match parse_legacy_first_person(value) {
        Some(on) => crate::firstperson::set_initial_active(on),
        None => tracing::warn!(
            "settings: {source} has an invalid legacy first_person value, ignored"
        ),
    }
}

pub fn load(path: PathBuf) {
    let text = match read_text(&path) {
        Ok(text) => text,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            let text = file::default_text();
            FRESH.store(true, Ordering::Relaxed);
            match save(&path, &text) {
                Ok(()) => println!(
                    "settings       {} written with its defaults",
                    path.display()
                ),
                Err(e) => tracing::warn!(
                    "settings: {} not written ({e}), the defaults are used",
                    path.display()
                ),
            }
            text
        }
        Err(e) => {
            tracing::warn!(
                "settings: {} not read ({e}), the defaults are used",
                path.display()
            );
            String::new()
        }
    };
    // Read lossily: a menu change saves the file as UTF-8, and such a byte
    // stays U+FFFD from then on, so say where it is while it can be fixed.
    for (i, line) in text.lines().enumerate() {
        if line.contains('\u{FFFD}') {
            tracing::warn!(
                "settings: {} line {}: a byte that is not text in UTF-8 or UTF-16, read as U+FFFD (a change in the menu saves it that way)",
                path.display(),
                i + 1
            );
        }
    }
    let file = file::File::parse(&text);
    let mut rejected = Vec::new();
    let mut opts: Vec<Opt> = SETTINGS
        .iter()
        .map(|def| Opt {
            def,
            wanted: None,
            running: None,
            queued: None,
            title: None,
            env: env(def, &mut rejected),
        })
        .collect();
    if let Some(value) = legacy_first_person_value(&file) {
        apply_legacy_first_person(&value, &path.display().to_string());
    }
    if let Ok(value) = std::env::var("LARP_FIRST_PERSON") {
        apply_legacy_first_person(&value, "LARP_FIRST_PERSON");
    }
    if let Some(warning) = invalid_environment_warning(&rejected) {
        tracing::warn!("{}", warning);
    }
    for line in file.strays() {
        tracing::warn!(
            "settings: {} line {line}: not a `key = value` line, ignored",
            path.display()
        );
    }
    for e in file.entries() {
        if e.key == "first_person" {
            // Read by `larp run` before the title starts.
            continue;
        }
        if LAYER_KEYS.contains(&e.key) {
            continue;
        }
        let Some(o) = opts.iter_mut().find(|o| o.def.key == e.key) else {
            tracing::warn!(
                "settings: {} line {}: unknown key `{}`, ignored",
                path.display(),
                e.line,
                e.key
            );
            continue;
        };
        match parse(o.def, e.value) {
            Some(pick) => o.wanted = pick,
            None => tracing::warn!(
                "settings: {} line {}: `{}` is not a value of {} ({}), ignored",
                path.display(),
                e.line,
                e.value,
                e.key,
                file::values(o.def)
            ),
        }
    }
    for o in &mut opts {
        o.running = o.wanted;
        if o.def.target != Target::Language || o.written().is_some() {
            ours(o.def.target, o.written());
        }
    }
    let set: Vec<String> = opts
        .iter()
        .filter(|o| o.wanted.is_some())
        .map(|o| format!("{}={}", o.def.key, o.text(o.wanted)))
        .collect();
    let fixed: Vec<String> = opts
        .iter()
        .filter_map(|o| {
            o.env
                .as_ref()
                .map(|(t, _)| format!("{}={t} ({})", o.def.key, o.def.env.unwrap_or_default()))
        })
        .collect();
    println!(
        "settings       {}: {}{}",
        path.display(),
        if set.is_empty() {
            "every option at default (the title's own values)".to_owned()
        } else {
            format!(
                "{} of {} options set: {}",
                set.len(),
                opts.len(),
                set.join(", ")
            )
        },
        if fixed.is_empty() {
            String::new()
        } else {
            format!("; fixed by the environment: {}", fixed.join(", "))
        }
    );
    for o in opts.iter().filter(|o| matches!(o.def.target, Target::OutputSize { .. })) {
        // What a message may tell a player to pick (`larp_gpu`'s frame
        // generation size warning).
        let offered: Vec<(u32, u32)> = o.def.choices.iter().map(|c| size_of(c.value)).collect();
        larp_gpu::set_output_sizes(&offered);
        if let Some(value) = o.written() {
            let (width, height) = size_of(value);
            larp_gpu::set_present_size(width, height);
        }
        let given = match (&o.env, o.running) {
            (Some((_, v)), _) => format!("{} from {}", o.number(*v), o.def.env.unwrap_or_default()),
            (None, Some(i)) => format!("{} from {}", o.def.choices[i].text, path.display()),
            (None, None) => "the title's own, its saved setting".to_owned(),
        };
        println!("resolution     the title's output size this run: {given}");
    }
    *state() = Some(State {
        path,
        file,
        opts,
        menu: menu::Menu::default(),
        manager: None,
        live: false,
        applied: false,
    });
    larp_gpu::on_alt_enter(alt_enter_switched);
    #[cfg(windows)]
    {
        larp_gpu::on_presenter_message(Some(
            crate::modules::gameinput::mouse::handle_window_message,
        ));
    }
}

/// Alt+Enter switched the window, on the window's thread (`larp_gpu::on_alt_enter`).
fn alt_enter_switched(borderless: bool) {
    if let Some(s) = state().as_mut() {
        extra::alt_enter_switched(s, borderless);
    }
}

/// The title's settings manager is hooked: its apply always, its update's
/// condition if `live` (else every change waits for the next start).
pub fn hooked(manager: &'static SettingsManager, live: bool) {
    LIVE.store(live, Ordering::Relaxed);
    if let Some(s) = state().as_mut() {
        s.manager = Some(manager);
        s.live = live;
    }
    #[cfg(feature = "diagnostics")]
    if live {
        let _ = count::TABLE.set(manager);
        larp_gpu::on_report(count::report);
    }
}

/// Whether the title's update's condition is hooked: a change made while
/// the title runs takes effect at once, and [`asking`] (with the LOD
/// scale's hold in it) runs every frame.
pub fn live() -> bool {
    LIVE.load(Ordering::Relaxed)
}

/// Where the title keeps its world LOD scale, in the image
/// (`larp_game::hooks::LodScale`).
pub fn lod_scale_at(at: usize) {
    LOD_SCALE_AT.store(at, Ordering::Relaxed);
}

/// The value the [`LOD_KEY`] option asks this run for, `None` for the
/// title's own: as much of it as the hold needs (`0` = nothing asked).
fn lod_want(want: Option<f64>) {
    LOD_WANT.store(want.map_or(0, |v| (v as f32).to_bits()), Ordering::Relaxed);
}

fn is_draw_scale_controlled(key: &str) -> bool {
    key == LOD_KEY || key == "grass_lod" || key == "small_cull_threshold"
}

fn draw_scale_value(opts: &[Opt]) -> Option<f64> {
    opts.iter().find(|o| o.def.target == Target::DrawScale).and_then(Opt::written)
}

/// Applies the title's draw-distance relationship without changing its 100% baseline.
fn scaled_draw_value(key: &str, base: f64, scale: f64) -> f64 {
    if !base.is_finite() || !scale.is_finite() || scale <= 0.0 || scale == 1.0 {
        return base;
    }

    match key {
        LOD_KEY if base > 0.0 => (base * scale).clamp(0.15, 4.0),
        "grass_lod" if base > 0.0 => (base * scale).clamp(0.10, 4.0),
        "small_cull_threshold" if scale < 1.0 => {
            if base > 0.0 {
                (base / scale).min(4.0)
            } else {
                ((1.0 - scale) * 2.5).clamp(0.0, 4.0)
            }
        }
        _ => base,
    }
}

/// The world LOD value to hold: a raw override wins, otherwise draw scale is
/// applied to the title's captured object-detail distance.
fn lod_want_value(opts: &[Opt]) -> Option<f64> {
    let lod = opts.iter().find(|o| o.def.key == LOD_KEY)?;
    if let Some(value) = lod.written() {
        return Some(value);
    }
    let scale = draw_scale_value(opts)?;
    lod.title.map(|base| scaled_draw_value(LOD_KEY, base, scale))
}

/// Applies draw scale to the title's captured values, leaving explicit raw
/// settings overrides untouched.
///
/// # Safety
/// block must be a writable settings block of BLOCK_SIZE bytes.
unsafe fn apply_draw_scale(block: *mut u8, opts: &[Opt], scale: Option<f64>) {
    for o in opts {
        if !is_draw_scale_controlled(o.def.key) || o.written().is_some() {
            continue;
        }
        let Some(base) = o.title else { continue };
        let value = scale.map_or(base, |s| scaled_draw_value(o.def.key, base, s));
        // SAFETY: every controlled key is a field in the settings table, within BLOCK_SIZE.
        unsafe { put(block, o.def.target, value) };
    }
}

/// One look at the title's world LOD scale and its correction: the value
/// found before the write, when it wrote. Nothing is touched while nothing
/// is asked for, and an equal value is not written again.
fn lod_hold(want: u32, at: usize) -> Option<u32> {
    if want == 0 || at == 0 {
        return None;
    }
    // SAFETY: the global the table names, in the image at `at` (the caller
    // stored the table's RVA plus the base, before the title ran): a f32,
    // read and written here as the u32 the title's own store makes it.
    let was = unsafe { (at as *const u32).read_volatile() };
    if was == want {
        return None;
    }
    // SAFETY: as above; the same width and alignment the title stores it
    // with.
    unsafe { (at as *mut u32).write_volatile(want) };
    Some(was)
}

/// Whether a correction may be said: sixteen lines a run, then silence.
fn lod_say(said: &AtomicU8) -> bool {
    let n = said.load(Ordering::Relaxed);
    if n >= 16 {
        return false;
    }
    said.store(n + 1, Ordering::Relaxed);
    true
}

/// One hold of the title's world LOD scale: what the [`LOD_KEY`] option
/// asked for is put back whenever the title has replaced it (its LOD
/// start-up stores 1.0 at +0x1df504d, a subsystem init 0.0 at +0x5c7c855,
/// and the per-frame consumer divides by it, so 0.0 is worse than 1.0).
///
/// Called at the entry of the settings manager update's condition, which
/// the title asks every frame in the world, so the correction lands before
/// the next frame; from a thread's loop when that condition is not watched
/// (no hook of it in this build).
pub fn lod_scale_once() {
    let want = LOD_WANT.load(Ordering::Relaxed);
    let Some(was) = lod_hold(want, LOD_SCALE_AT.load(Ordering::Relaxed)) else {
        return;
    };
    if lod_say(&LOD_SAID) {
        tracing::info!(
            "settings: object detail distance put back to {} (the title's LOD start-up stored {})",
            f32::from_bits(want),
            f32::from_bits(was)
        );
    }
}

/// Diagnostics: what the hooks of the manager's update and of its condition
/// saw since the last report, so a run's log says whether a change made in
/// the menu was given, held by a flag of the manager ([`asking`] gives
/// nothing while either is set), and committed by an update.
#[cfg(feature = "diagnostics")]
mod count {
    use std::sync::OnceLock;
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

    use larp_game::hooks::SettingsManager;

    /// The manager's offsets, read at every entry without the state's lock.
    pub(super) static TABLE: OnceLock<&'static SettingsManager> = OnceLock::new();
    /// Updates entered, and times the update's condition was asked.
    static CALLS: AtomicU64 = AtomicU64::new(0);
    static ASKED: AtomicU64 = AtomicU64::new(0);
    /// Of them, with the pending flag set and with the restart flag set at
    /// entry, whether or not a change of ours waited.
    static PENDING: AtomicU64 = AtomicU64::new(0);
    static RESTART: AtomicU64 = AtomicU64::new(0);
    /// Of them, with a change of ours waiting, and of those held by a flag.
    static WAITING: AtomicU64 = AtomicU64::new(0);
    static HELD: AtomicU64 = AtomicU64::new(0);
    /// Sets of ours given, and of those the title took as no change.
    static GIVEN: AtomicU64 = AtomicU64::new(0);
    static UNCHANGED: AtomicU64 = AtomicU64::new(0);

    /// At the update's entry.
    ///
    /// # Safety
    /// As [`super::updating`].
    pub(super) unsafe fn entered(manager: usize) {
        CALLS.fetch_add(1, Relaxed);
        let Some(m) = TABLE.get() else { return };
        // SAFETY: the manager's flag bytes (the caller; offsets of the table).
        let (pending, restart) = unsafe {
            (
                ((manager + m.pending_flag_at) as *const u8).read() != 0,
                ((manager + m.restart_flag_at) as *const u8).read() != 0,
            )
        };
        PENDING.fetch_add(u64::from(pending), Relaxed);
        RESTART.fetch_add(u64::from(restart), Relaxed);
    }

    pub(super) fn asked() {
        ASKED.fetch_add(1, Relaxed);
    }

    pub(super) fn waiting() {
        WAITING.fetch_add(1, Relaxed);
    }

    pub(super) fn held() {
        HELD.fetch_add(1, Relaxed);
    }

    pub(super) fn given(changed: bool) {
        GIVEN.fetch_add(1, Relaxed);
        UNCHANGED.fetch_add(u64::from(!changed), Relaxed);
    }

    /// The report's line: when the update ran or a change of ours waits.
    pub(super) fn report() {
        let take = |c: &AtomicU64| c.swap(0, Relaxed);
        let (calls, asked) = (take(&CALLS), take(&ASKED));
        let (pending, restart) = (take(&PENDING), take(&RESTART));
        let (waiting, held) = (take(&WAITING), take(&HELD));
        let (given, unchanged) = (take(&GIVEN), take(&UNCHANGED));
        let queued = super::QUEUED.load(Relaxed);
        if calls == 0 && given == 0 && !queued {
            return;
        }
        tracing::debug!(
            "settings manager's update since the last report: {calls} calls, at entry the pending flag set in \
             {pending} and the restart flag in {restart}; its condition asked {asked} times, {waiting} with a \
             change of ours waiting, {held} of them held by a flag; {given} sets given ({unchanged} taken as no \
             change); a change of ours waiting now: {}",
            if queued { "yes" } else { "no" }
        );
    }
}

/// Reads a field of a settings block.
///
/// # Safety
/// `block` must be a settings block of [`BLOCK_SIZE`] bytes.
unsafe fn read(block: *const u8, at: usize, kind: Kind) -> f64 {
    // SAFETY: inside the block, by the caller and the table.
    unsafe {
        let p = block.add(at);
        match kind {
            Kind::Bool => f64::from(p.read()),
            Kind::U32 => f64::from(p.cast::<u32>().read_unaligned()),
            Kind::I32 => f64::from(p.cast::<i32>().read_unaligned()),
            Kind::F32 => f64::from(p.cast::<f32>().read_unaligned()),
        }
    }
}

/// Writes a field of a settings block.
///
/// # Safety
/// As [`read`], and the block writable.
unsafe fn write(block: *mut u8, at: usize, kind: Kind, v: f64) {
    // SAFETY: inside the block, by the caller and the table.
    unsafe {
        let p = block.add(at);
        match kind {
            Kind::Bool => p.write(u8::from(v != 0.0)),
            Kind::U32 => p.cast::<u32>().write_unaligned(v as u32),
            Kind::I32 => p.cast::<i32>().write_unaligned(v as i32),
            Kind::F32 => p.cast::<f32>().write_unaligned(v as f32),
        }
    }
}

/// The value an option has in a settings block; `None` for one of the
/// layer's own options.
///
/// # Safety
/// As [`read`].
unsafe fn get(block: *const u8, target: Target) -> Option<f64> {
    // SAFETY: the caller's block; the offsets lie inside it (the table).
    unsafe {
        match target {
            Target::Field { at, kind } => Some(read(block, at, kind)),
            Target::OutputSize { width_at, height_at } => Some(size(
                read(block, width_at, Kind::U32) as u32,
                read(block, height_at, Kind::U32) as u32,
            )),
            Target::UpscalerScale
            | Target::Reflex
            | Target::AntiLag2
            | Target::Upscaler
            | Target::Sharpening
            | Target::RayReconstruction
            | Target::HudPlacement
            | Target::HudScale
            | Target::Exposure
            | Target::FrameGeneration
            | Target::FrameGenerator
            | Target::TextureDetail
            | Target::WeatherFix
            | Target::NvapiCvv
            | Target::FirstPersonOnFoot | Target::FirstPersonVehicle
            | Target::Vignette
            | Target::FilmGrain
            | Target::LensFlares
            | Target::HdrOutput
            | Target::HdrPaperWhite
            | Target::HdrPeakNits
            | Target::Fov(_)
            | Target::Language | Target::DrawScale => None,
        }
    }
}

/// Puts an option's value into a settings block; nothing for one of the
/// layer's own options.
///
/// # Safety
/// As [`write`].
unsafe fn put(block: *mut u8, target: Target, v: f64) {
    // SAFETY: the caller's block; the offsets lie inside it (the table).
    unsafe {
        match target {
            Target::Field { at, kind } => write(block, at, kind, v),
            Target::OutputSize { width_at, height_at } => {
                let (w, h) = size_of(v);
                write(block, width_at, Kind::U32, f64::from(w));
                write(block, height_at, Kind::U32, f64::from(h));
                // When rendering below 4K (e.g. 2560x1440 or 1920x1080 on Series X), enable
                // the title's legacy 4K UI layout flag (+0x638) and size (+0x63C/+0x640) so
                // HUD/menus scale properly and match the patched UI memory pool (Issues #7, #14).
                if (w, h) != (3840, 2160) {
                    write(block, 0x638, Kind::Bool, 1.0);
                    let active = if larp_gpu::hud_layout::virtual_hud() {
                        larp_gpu::hud_layout::active_virtual_size()
                    } else {
                        None
                    };
                    let legacy = legacy_ui_size(active);
                    write(block, 0x63C, Kind::U32, f64::from(legacy.0));
                    write(block, 0x640, Kind::U32, f64::from(legacy.1));
                }
            }
            Target::UpscalerScale
            | Target::Reflex
            | Target::AntiLag2
            | Target::Upscaler
            | Target::Sharpening
            | Target::RayReconstruction
            | Target::HudPlacement
            | Target::HudScale
            | Target::Exposure
            | Target::FrameGeneration
            | Target::FrameGenerator
            | Target::TextureDetail
            | Target::WeatherFix
            | Target::NvapiCvv
            | Target::FirstPersonOnFoot | Target::FirstPersonVehicle
            | Target::Vignette
            | Target::FilmGrain
            | Target::LensFlares
            | Target::HdrOutput
            | Target::HdrPaperWhite
            | Target::HdrPeakNits
            | Target::Fov(_)
            | Target::Language | Target::DrawScale => {}
        }
    }
}

/// The render scale's choice of value `value` as a fraction (its text,
/// `2/3`), if one is set.
fn render_scale(def: &Setting, value: Option<f64>) -> Option<(u32, u32)> {
    let v = value?;
    let text = def.choices.iter().find(|c| (c.value - v).abs() < 1e-4)?.text;
    let (n, d) = text.split_once('/')?;
    Some((n.trim().parse().ok()?, d.trim().parse().ok()?))
}

/// At the entry of `frame_settings_mgr_apply(manager, block, flag)`: our
/// values into `block`, which the title is about to make current; the
/// title's own values read from it first where ours are not in it.
///
/// # Safety
/// `block` must be the title's settings block, [`BLOCK_SIZE`] bytes,
/// writable, and not read by another thread meanwhile.
pub unsafe fn applying(block: *mut u8) {
    let mut guard = state();
    let Some(s) = guard.as_mut() else { return };
    let first = !s.applied;
    let draw_scale = draw_scale_value(&s.opts);
    s.applied = true;
    let mut ours = Vec::new();
    let mut own = Vec::new();
    for o in &mut s.opts {
        if o.def.key == "scaling_mode" {
            // The title's own upscaler renders at two thirds whatever its
            // render scale says; one set here is made to count there.
            larp_gpu::dlss::ask_own_scale(render_scale(o.def, o.written()));
        }
        // SAFETY: the caller's block.
        let Some(was) = (unsafe { get(block, o.def.target) }) else {
            continue;
        };
        if first {
            own.push((o.def.key, o.number(was)));
        }
        match o.written() {
            None => {
                if first || o.title.is_none() || !(draw_scale.is_some() && is_draw_scale_controlled(o.def.key)) {
                    o.title = Some(was);
                }
            }
            Some(v) => {
                if first {
                    o.title = Some(was);
                }
                // SAFETY: as above, and writable (the caller).
                unsafe { put(block, o.def.target, v) };
                if first {
                    ours.push(format!(
                        "{} {} (the title's {})",
                        o.def.key,
                        o.number(v),
                        o.number(was)
                    ));
                }
                if o.def.env == Some("LARP_FRAME_RATE") && o.env.is_some() && was != v {
                    println!(
                        "frame rate     the title's settings held a cap of {was} frames a second: made {v} (LARP_FRAME_RATE)"
                    );
                }
            }
        }
    }
    if let Some(scale) = draw_scale {
        // SAFETY: the caller's block is writable and BLOCK_SIZE bytes.
        unsafe { apply_draw_scale(block, &s.opts, Some(scale)) };
        if first {
            ours.push(format!("draw_scale {}%", (scale * 100.0).round() as u32));
        }
    }
    lod_want(lod_want_value(&s.opts));
    // The cap now in the block, ours or the title's: the frame clock's.
    for o in s.opts.iter().filter(|o| o.def.key == "frame_rate") {
        // SAFETY: the caller's block.
        if let Some(cap) = unsafe { get(block, o.def.target) } {
            larp_gpu::frame::set_cap(cap as u32);
        }
    }
    if first {
        println!(
            "settings       the title's first settings apply: {}",
            if ours.is_empty() {
                "nothing of ours in it".to_owned()
            } else {
                format!("ours put in: {}", ours.join(", "))
            }
        );
        println!("{}", title_values_line(&own));
    }
}

/// The line of the title's own value of every option at its first apply,
/// `key=value` in the options' order, for a launcher to show as "the
/// game's value". The separator is `", "`; a choice word may hold spaces
/// ("ultra performance") but none holds the separator, so a reader splits
/// on it.
fn title_values_line(pairs: &[(&str, String)]) -> String {
    let list: Vec<String> = pairs.iter().map(|(k, v)| format!("{k}={v}")).collect();
    format!("settings       the title's own values: {}", list.join(", "))
}

/// At the entry of `frame_settings_mgr_update(manager)`, in a diagnostics
/// build: counted.
///
/// # Safety
/// `manager` must be the title's settings manager.
#[cfg(feature = "diagnostics")]
pub unsafe fn updating(manager: usize) {
    // SAFETY: the caller's.
    unsafe { count::entered(manager) };
}

/// At the entry of `frame_settings_mgr_needs_update(manager)`: a change
/// waiting to take effect in this run goes to the manager's set in a copy
/// of its current block, unless the manager holds a pending or a
/// restart-pending block of its own (then at a later frame).
///
/// The place is the title's: the manager's update is a node of a job
/// graph the title begins every frame, and this function is the node's
/// condition. With the settings file idle and nothing pending it answers
/// no and the update is not entered, which is every frame of the world;
/// the update itself is no place to hand a change over. The condition is
/// asked every frame, after the frame before's run of the graph was waited
/// for and before this one's update can be queued, so the set races with
/// no update, and its answer then has the pending flag the set raised:
/// the update commits the change in the same frame. A change of the
/// restart list needs no update (`larp_game::settings::When::Reset`).
///
/// The frame's ask is also where the world LOD scale is held
/// ([`lod_scale_once`]): every frame, whichever way the hand-over ends, so
/// a frame that hands nothing over still corrects the scale the title's
/// LOD start-up or its subsystem init has replaced; and after it, so the
/// frame that hands over a change of [`LOD_KEY`] holds the new value, not
/// the one it replaces.
///
/// # Safety
/// `manager` must be the title's settings manager, at the entry of its
/// update's condition.
pub unsafe fn asking(manager: usize) {
    // SAFETY: the caller's.
    unsafe { hand_over(manager) };
    lod_scale_once();
}

/// [`asking`]'s hand-over of a waiting change to the manager's set.
///
/// # Safety
/// As [`asking`].
unsafe fn hand_over(manager: usize) {
    #[cfg(feature = "diagnostics")]
    count::asked();
    if !QUEUED.load(Ordering::Acquire) {
        return;
    }
    #[cfg(feature = "diagnostics")]
    count::waiting();
    let mut guard = state();
    let Some(s) = guard.as_mut() else { return };
    let Some(m) = s.manager else { return };
    // SAFETY: the manager's flag bytes (the caller; offsets of the table).
    let busy = unsafe {
        ((manager + m.pending_flag_at) as *const u8).read() != 0
            || ((manager + m.restart_flag_at) as *const u8).read() != 0
    };
    if busy {
        #[cfg(feature = "diagnostics")]
        count::held();
        return;
    }
    // Aligned as the title's own blocks; a copy the title only reads.
    let mut copy = vec![0u128; BLOCK_SIZE.div_ceil(16)];
    let block = copy.as_mut_ptr().cast::<u8>();
    // SAFETY: the manager's current block, BLOCK_SIZE bytes; written only
    // on this thread (by the apply).
    unsafe {
        std::ptr::copy_nonoverlapping((manager + m.current_at) as *const u8, block, BLOCK_SIZE)
    };
    // A live setting can be handed over before the title's first apply hook
    // has captured its baseline. Preserve the current block's title values
    // before changing the copy, so draw scale and a raw override reset both
    // have the right values to restore even when the manager reports no
    // further apply for this hand-over.
    if !s.applied {
        for o in &mut s.opts {
            if is_draw_scale_controlled(o.def.key) && o.title.is_none() {
                // SAFETY: block is the writable copy of the manager's current block.
                o.title = unsafe { get(block, o.def.target) };
            }
        }
    }
    let mut given = Vec::new();
    let mut recalc_draw_scale = false;
    for o in &mut s.opts {
        let Some(pick) = o.queued.take() else {
            continue;
        };
        o.running = pick;
        if o.def.key == "scaling_mode" {
            // Also where the title takes no change (1/1 and the console
            // default leave its block alike) and so runs no apply
            // ([`applying`]): the scale is asked for here, and the frame
            // reset follows (`larp_gpu::dlss` `render_frame_begins`).
            larp_gpu::dlss::ask_own_scale(render_scale(o.def, o.written()));
        }
        // The hold follows the change now: the set may take it as no change
        // (the title's block already held that value), and then no apply
        // ([`applying`]) follows to update it, e.g. `1` to `default` with the
        // title's own `1`.
        if o.def.target == Target::DrawScale {
            recalc_draw_scale = true;
            given.push(format!(
                "draw_scale={}",
                pick.map_or("default", |i| o.def.choices[i].text)
            ));
        } else if o.def.target.in_block()
            && let Some(v) = pick.map(|i| o.def.choices[i].value).or(o.title)
        {
            // SAFETY: our copy, BLOCK_SIZE bytes.
            unsafe { put(block, o.def.target, v) };
            given.push(format!("{}={}", o.def.key, o.number(v)));
            if is_draw_scale_controlled(o.def.key) && pick.is_none() {
                recalc_draw_scale = true;
            }
        }
    }
    if recalc_draw_scale {
        let scale = draw_scale_value(&s.opts);
        // SAFETY: our copy, BLOCK_SIZE bytes.
        unsafe { apply_draw_scale(block, &s.opts, scale) };
    }
    lod_want(lod_want_value(&s.opts));
    QUEUED.store(false, Ordering::Release);
    drop(guard);
    if given.is_empty() {
        return;
    }
    // SAFETY: the manager's vtable and its set slot (the table); the set
    // reads the copy (frame_settings_copy into its pending block) and does
    // not keep it.
    let changed = unsafe {
        let vtable = *(manager as *const usize);
        let set: extern "system" fn(usize, usize) -> u8 =
            std::mem::transmute(*((vtable + m.set_slot) as *const usize));
        set(manager, block as usize)
    };
    #[cfg(feature = "diagnostics")]
    count::given(changed & 1 != 0);
    println!(
        "settings       given at once to the title's settings manager ({}): {}{}",
        thread(),
        given.join(", "),
        if changed & 1 != 0 {
            ""
        } else {
            "; it took no change"
        }
    );
    drop(copy);
}

/// Resolves the legacy UI surface size (`+0x63C/+0x640`) for sub-4K outputs.
/// Only uses a virtual HUD layout when `ultrawide_output` actually installed one;
/// standard sub-4K Series X/S outputs (`2560x1440`, `1920x1080`, `1664x936`, `1280x720`)
/// use `(3840, 2160)` to match the patched UI memory pool.
fn legacy_ui_size(active_virtual: Option<(u32, u32)>) -> (u32, u32) {
    active_virtual.unwrap_or((3840, 2160))
}

/// The calling thread, for the log.
fn thread() -> String {
    // SAFETY: a plain query.
    let id = unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() };
    format!("thread {id}")
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;
    use std::sync::atomic::Ordering;

    use larp_game::settings::{BLOCK_SIZE, SETTINGS, Setting, Target, size_of};

    use super::{
        LOD_KEY, LOD_SCALE_AT, LOD_WANT, Opt, Pick, QUEUED, State, applying, asking, env,
        env_values, env_with, file, get, hand_over, legacy_ui_size, lod_hold, lod_say, menu, parse, put,
        apply_draw_scale, lod_want_value, render_scale, scaled_draw_value, state, test_globals,
    };

    // The strength the layer uses where none is set is one the menu offers,
    // and the one it names as the default.
    #[test]
    fn the_sharpening_left_unset_is_the_choice_the_menu_names() {
        let s = SETTINGS.iter().find(|s| s.key == "upscaler_sharpening").expect("sharpening setting exists");
        let named = s.target.layer_default().expect("a layer option names its default");
        let choice = s.choices.iter().find(|c| c.text == named).expect("the default is one of the choices");
        assert_eq!(choice.value, larp_gpu::sharpen::DEFAULT);
        assert!(s.choices.iter().any(|c| c.text == "off" && c.value == 0.0), "off stays a choice");
    }

    #[test]
    #[cfg(windows)]
    fn ini_publication_retries_only_transient_locks_and_reuses_the_staged_file() {
        let path = std::env::temp_dir().join(format!("larp-ini-retry-{}.ini", std::process::id()));
        for (code, failures, expected) in [(5, 1, 2), (32, 2, 3), (33, 8, 4), (183, 1, 1)] {
            let mut attempts = 0;
            let mut staged = None;
            let result = super::save_ini_with(&path, "ready", |temp, destination| {
                assert_eq!(staged.get_or_insert_with(|| temp.to_owned()), temp);
                assert_eq!(std::fs::read_to_string(temp).unwrap(), "ready");
                attempts += 1;
                if attempts <= failures {
                    return Err(std::io::Error::from_raw_os_error(code));
                }
                std::fs::rename(temp, destination)
            });
            assert_eq!(attempts, expected);
            assert!(!staged.unwrap().exists());
            if failures < expected {
                result.unwrap();
                std::fs::remove_file(&path).unwrap();
            } else {
                assert_eq!(result.unwrap_err().raw_os_error(), Some(code));
                assert!(!path.exists());
            }
        }
    }

    #[test]
    fn saving_settings_preserves_other_staged_writes_and_cleans_up_failures() {
        let root = std::env::temp_dir().join(format!("larp-settings-staging-{}", std::process::id()));
        std::fs::create_dir_all(&root).unwrap();
        let path = root.join("settings.ini");
        let staged = root.join("settings.ini.new");
        std::fs::write(&staged, "another writer").unwrap();
        super::save(&path, "first").unwrap();
        super::save(&path, "second").unwrap();
        let other = std::fs::read_to_string(&staged).ok();
        let contents = std::fs::read_to_string(&path).unwrap();
        let blocked = root.join("blocked.ini");
        std::fs::create_dir(&blocked).unwrap();
        let error = super::save(&blocked, "ignored");
        let entries = std::fs::read_dir(&root).unwrap().count();
        std::fs::remove_dir_all(&root).unwrap();
        assert_eq!(other.as_deref(), Some("another writer"));
        assert_eq!(contents, "second");
        assert!(error.is_err());
        assert_eq!(entries, 3);
    }

    #[test]
    fn the_render_scale_left_to_the_title_reads_as_the_console_default() {
        let scale = SETTINGS.iter().find(|s| s.key == "scaling_mode").expect("render scale setting exists");
        // The title's block holds 1/1, but its own upscaler renders at 2/3,
        // and on Series X resolves at 2/3 too: not the same as picking 2/3.
        let opt = Opt { def: scale, wanted: None, running: None, queued: None, title: Some(0.0), env: None };
        assert_eq!(opt.text(None), "title (console default)");
        assert_eq!(opt.title_in_effect(), scale.choices.iter().find(|c| c.text == "2/3").map(|c| c.value));
        let other = SETTINGS.iter().find(|s| s.key == "taa").expect("taa setting exists");
        let opt = Opt { def: other, wanted: None, running: None, queued: None, title: Some(2.0), env: None };
        assert_eq!(opt.text(None), "title (2)");
    }

    #[test]
    fn every_render_scale_choice_is_its_fraction() {
        let scale = SETTINGS.iter().find(|s| s.key == "scaling_mode").expect("render scale setting exists");
        assert_eq!(render_scale(scale, None), None);
        assert_eq!(render_scale(scale, Some(0.0)), Some((1, 1)));
        assert_eq!(render_scale(scale, Some(1.0)), Some((1, 2)));
        assert_eq!(render_scale(scale, Some(2.0)), Some((2, 3)));
        for c in scale.choices {
            let (n, d) = render_scale(scale, Some(c.value)).unwrap_or_else(|| panic!("{} is a fraction", c.text));
            assert!(n > 0 && n <= d, "{}", c.text);
        }
    }

    #[test]
    fn output_size_parses_exact_and_shorthand_presets() {
        let res = SETTINGS
            .iter()
            .find(|s| matches!(s.target, Target::OutputSize { .. }))
            .expect("resolution setting exists");
        let parsed_dims = |raw: &str| {
            parse(res, raw)
                .flatten()
                .map(|idx| size_of(res.choices[idx].value))
        };
        assert_eq!(parsed_dims("2560x1440"), Some((2560, 1440)));
        assert_eq!(parsed_dims("1440p"), Some((2560, 1440)));
        assert_eq!(parsed_dims("1080P"), Some((1920, 1080)));
        assert_eq!(parsed_dims("936p"), Some((1664, 936)));
        assert_eq!(parsed_dims("720p"), Some((1280, 720)));
        assert_eq!(parsed_dims("4k"), Some((3840, 2160)));
        assert_eq!(parsed_dims("2160p"), Some((3840, 2160)));
        assert_eq!(parse(res, "default"), Some(None));
        assert_eq!(parse(res, "800x600"), None);
    }

    #[test]
    fn legacy_ui_size_only_uses_active_virtual_hud() {
        assert_eq!(legacy_ui_size(None), (3840, 2160));
        assert_eq!(legacy_ui_size(Some((5160, 2160))), (5160, 2160));
    }

    /// The hold writes only when the title's value differs from what was
    /// asked for: a correction says its line once, an equal value and a run
    /// with nothing asked for are silent, and the log stops at sixteen.
    #[test]
    fn the_lod_hold_corrects_only_a_differing_value_and_says_it_sixteen_times() {
        let mut cell = 1.0f32.to_bits();
        let at = std::ptr::addr_of_mut!(cell) as usize;
        let read = || unsafe { (at as *const u32).read_volatile() };
        // The title's LOD start-up stored 1.0: the asked 2.0 goes back, once.
        assert_eq!(lod_hold(2.0f32.to_bits(), at), Some(1.0f32.to_bits()));
        assert_eq!(f32::from_bits(read()), 2.0);
        // Already the asked value: nothing written, nothing said.
        assert_eq!(lod_hold(2.0f32.to_bits(), at), None);
        // Nothing asked for: the title's own value stays as it is.
        assert_eq!(lod_hold(0, at), None);
        assert_eq!(f32::from_bits(read()), 2.0);
        // No global installed yet: nothing.
        assert_eq!(lod_hold(2.0f32.to_bits(), 0), None);
        let said = std::sync::atomic::AtomicU8::new(0);
        for i in 0..16 {
            assert!(lod_say(&said), "line {i}");
        }
        assert_eq!(said.load(Ordering::Relaxed), 16);
        assert!(!lod_say(&said), "sixteen lines a run");
        assert_eq!(said.load(Ordering::Relaxed), 16);
    }

    /// The line of the title's own values: `key=value`, in order, split on
    /// `", "`.
    #[test]
    fn title_values_line_lists_every_pair_in_order() {
        let pairs = [
            ("taa", "high".to_owned()),
            ("resolution", "2560x1440".to_owned()),
            ("upscaler", "ultra performance".to_owned()),
        ];
        assert_eq!(
            super::title_values_line(&pairs),
            "settings       the title's own values: taa=high, resolution=2560x1440, upscaler=ultra performance"
        );
        assert!(super::title_values_line(&[]).ends_with("values: "));
    }

    /// The option the LOD hold follows, and the index of its choice `text`.
    fn lod_setting() -> &'static Setting {
        SETTINGS.iter().find(|s| s.key == LOD_KEY).expect("the LOD hold's option exists")
    }

    fn lod_choice(text: &str) -> usize {
        lod_setting().choices.iter().position(|c| c.text == text).expect("a choice of it")
    }

    fn lod_opt(pick: Pick) -> Opt {
        Opt {
            def: lod_setting(),
            wanted: pick,
            running: pick,
            queued: None,
            title: None,
            env: None,
        }
    }

    fn setting_by_key(key: &str) -> &'static Setting {
        SETTINGS.iter().find(|s| s.key == key).expect("the setting exists")
    }

    fn field_opt(key: &str, pick: Pick, title: Option<f64>) -> Opt {
        Opt {
            def: setting_by_key(key),
            wanted: pick,
            running: pick,
            queued: None,
            title,
            env: None,
        }
    }

    fn draw_scale_setting() -> &'static Setting {
        setting_by_key("draw_scale")
    }

    fn draw_scale_choice(text: &str) -> usize {
        draw_scale_setting().choices.iter().position(|c| c.text == text).expect("a draw scale choice")
    }

    fn draw_scale_opt(pick: Pick) -> Opt {
        Opt {
            def: draw_scale_setting(),
            wanted: pick,
            running: pick,
            queued: None,
            title: None,
            env: None,
        }
    }

    #[test]
    fn draw_scale_is_neutral_by_default_and_live() {
        let def = draw_scale_setting();
        assert_eq!(def.target.layer_default(), Some("100%"));
        assert!(def.target.in_block());
        assert_eq!(def.env, None);
        assert!(def.choices.iter().any(|c| c.text == "100%" && c.value == 1.0));
        assert_eq!(scaled_draw_value(LOD_KEY, 0.05, 1.0), 0.05);
    }

    #[test]
    fn draw_scale_relationship_preserves_baseline_and_scales_each_target() {
        assert_eq!(scaled_draw_value(LOD_KEY, 2.0, 0.5), 1.0);
        assert_eq!(scaled_draw_value("grass_lod", 2.0, 0.5), 1.0);
        assert_eq!(scaled_draw_value("small_cull_threshold", 2.0, 0.5), 4.0);
        assert_eq!(scaled_draw_value("small_cull_threshold", 0.0, 0.5), 1.25);
        assert_eq!(scaled_draw_value("small_cull_threshold", 2.0, 1.5), 2.0);
        assert_eq!(scaled_draw_value(LOD_KEY, 0.01, 0.5), 0.15);
        assert_eq!(scaled_draw_value("grass_lod", 0.01, 0.5), 0.10);
        assert_eq!(scaled_draw_value(LOD_KEY, 3.0, 1.5), 4.0);
        assert!(scaled_draw_value(LOD_KEY, f64::NAN, 0.5).is_nan());
    }

    #[test]
    fn draw_scale_updates_the_world_lod_hold_but_raw_lod_wins() {
        let mut title_lod = lod_opt(None);
        title_lod.title = Some(2.0);
        let half = draw_scale_opt(Some(draw_scale_choice("50%")));
        assert_eq!(lod_want_value(&[title_lod, half]), Some(1.0));

        let half = draw_scale_opt(Some(draw_scale_choice("50%")));
        let mut raw_lod = lod_opt(Some(lod_choice("0.75")));
        raw_lod.title = Some(2.0);
        assert_eq!(lod_want_value(&[raw_lod, half]), Some(0.75));
        assert_eq!(lod_want_value(&[lod_opt(None), draw_scale_opt(None)]), None);
    }

    #[test]
    fn draw_scale_applies_to_the_block_and_respects_raw_overrides() {
        let lod = field_opt(LOD_KEY, None, Some(2.0));
        let grass_pick = 0;
        let grass = field_opt("grass_lod", Some(grass_pick), Some(2.0));
        let cull = field_opt("small_cull_threshold", None, Some(0.0));
        let opts = [lod, grass, cull, draw_scale_opt(Some(draw_scale_choice("50%")))];
        let mut block = vec![0u128; BLOCK_SIZE.div_ceil(16)];
        let block = block.as_mut_ptr().cast::<u8>();
        // SAFETY: this test owns a BLOCK_SIZE-aligned, writable block.
        unsafe {
            put(block, opts[0].def.target, 2.0);
            put(block, opts[1].def.target, opts[1].def.choices[grass_pick].value);
            put(block, opts[2].def.target, 0.0);
            apply_draw_scale(block, &opts, Some(0.5));
            assert_eq!(get(block, opts[0].def.target), Some(1.0));
            assert_eq!(get(block, opts[1].def.target), Some(opts[1].def.choices[grass_pick].value));
            assert_eq!(get(block, opts[2].def.target), Some(1.25));
        }
    }

    fn install(opts: Vec<Opt>, manager: Option<&'static larp_game::hooks::SettingsManager>) {
        *state() = Some(State {
            path: PathBuf::new(),
            file: file::File::parse(""),
            opts,
            menu: menu::Menu::default(),
            manager,
            live: manager.is_some(),
            applied: false,
        });
    }

    /// The LOD hold's globals as a test found them, put back however it
    /// ends (a panic included), so no other test sees its values.
    struct LodGlobals(u32, usize, bool);

    impl LodGlobals {
        fn save() -> Self {
            Self(
                LOD_WANT.load(Ordering::Relaxed),
                LOD_SCALE_AT.load(Ordering::Relaxed),
                QUEUED.load(Ordering::Relaxed),
            )
        }
    }

    impl Drop for LodGlobals {
        fn drop(&mut self) {
            LOD_WANT.store(self.0, Ordering::Relaxed);
            LOD_SCALE_AT.store(self.1, Ordering::Relaxed);
            QUEUED.store(self.2, Ordering::Relaxed);
            state().take();
        }
    }

    /// #2309 renamed `lod_scale` to `object_detail_distance`: the hold
    /// follows the option by that key, so the key must name an option of
    /// the title's block that carries a scale.
    #[test]
    fn the_lod_hold_follows_an_option_that_exists() {
        let s = lod_setting();
        assert_eq!(s.key, "object_detail_distance");
        assert!(s.target.in_block());
        for text in ["0.5", "0.75", "1"] {
            let _ = lod_choice(text);
        }
        assert!(SETTINGS.iter().all(|s| s.key != "lod_scale"), "the old key is back as an option");
    }

    /// The title's apply sets what the hold wants: the option's value when
    /// one is configured, nothing (`0`) at default.
    #[test]
    fn applying_sets_the_lod_want_from_object_detail_distance() {
        let _globals = test_globals();
        let _saved = LodGlobals::save();
        let want_after_apply = |pick: Pick| {
            install(vec![lod_opt(pick)], None);
            let mut copy = vec![0u128; BLOCK_SIZE.div_ceil(16)];
            // SAFETY: our copy, BLOCK_SIZE bytes, on this thread only.
            unsafe { applying(copy.as_mut_ptr().cast::<u8>()) };
            state().take();
            LOD_WANT.load(Ordering::Relaxed)
        };
        LOD_WANT.store(0, Ordering::Relaxed);
        assert_eq!(want_after_apply(Some(lod_choice("0.75"))), 0.75f32.to_bits());
        assert_eq!(want_after_apply(None), 0, "default asks for nothing");
        assert_eq!(want_after_apply(Some(lod_choice("1"))), 1.0f32.to_bits());
    }

    /// Sets made by the fake manager's set ([`fake_set`]).
    static SETS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

    /// The title's set as it answers when the block equals its current one:
    /// no change, so no apply follows.
    extern "system" fn fake_set(manager: usize, block: usize) -> u8 {
        SETS.fetch_add(1, Ordering::Relaxed);
        // Keep the fake manager's current block in step with the handed-over copy.
        // SAFETY: test managers place their current block at +16.
        unsafe {
            std::ptr::copy_nonoverlapping(
                block as *const u8,
                (manager + 16) as *mut u8,
                BLOCK_SIZE,
            );
        }
        0
    }

    /// A live change of the option in the F10 menu, handed over at the
    /// manager's condition ([`asking`]), moves the hold at once and in the
    /// same frame, even when the title's set takes it as no change (no
    /// apply follows): 0.75 to 0.5, then 1 to default with the title's own
    /// value 1, which left the hold stuck at 1 before. A frame whose
    /// hand-over waits (the manager busy) still holds the value it had.
    #[test]
    fn a_live_change_moves_the_lod_hold_in_its_own_frame() {
        use larp_game::hooks::{Function, SettingsManager};
        let _globals = test_globals();
        let _saved = LodGlobals::save();
        const NONE: Function = Function {
            rva: 0,
            entry: &[],
            rip_relative: &[],
        };
        let m: &'static SettingsManager = Box::leak(Box::new(SettingsManager {
            apply: NONE,
            update: NONE,
            needs_update: NONE,
            current_at: 16,
            pending_flag_at: 8,
            restart_flag_at: 9,
            set_slot: 0,
        }));
        // The manager: its vtable at +0, its flags at +8 and +9, its current
        // block from +16. Leaked, as the title's is never freed.
        type Set = extern "system" fn(usize, usize) -> u8;
        let vtable: &'static [usize; 1] = Box::leak(Box::new([fake_set as Set as usize]));
        let at = Box::leak(vec![0u128; 1 + BLOCK_SIZE.div_ceil(16)].into_boxed_slice()).as_mut_ptr()
            as usize;
        // SAFETY: the first word of our manager, aligned (u128s).
        unsafe { (at as *mut usize).write(vtable.as_ptr() as usize) };
        // SAFETY: the pending flag's byte of our manager.
        let busy = |on: bool| unsafe { ((at + 8) as *mut u8).write(u8::from(on)) };
        // The title's global, leaked: the hold may write it from any frame.
        let scale: &'static std::sync::atomic::AtomicU32 =
            Box::leak(Box::new(std::sync::atomic::AtomicU32::new(1.0f32.to_bits())));
        LOD_SCALE_AT.store(scale.as_ptr() as usize, Ordering::Relaxed);
        let held = || f32::from_bits(scale.load(Ordering::Relaxed));
        let want = || LOD_WANT.load(Ordering::Relaxed);
        let queue = |pick: Pick| {
            state().as_mut().unwrap().opts[0].queued = Some(pick);
            QUEUED.store(true, Ordering::Release);
        };
        let running = || state().as_ref().unwrap().opts[0].running;
        // SAFETY: our manager, laid out as `m` says.
        let frame = || unsafe { asking(at) };

        let mut opt = lod_opt(Some(lod_choice("0.75")));
        opt.title = Some(1.0);
        install(vec![opt], Some(m));
        QUEUED.store(false, Ordering::Release);
        super::lod_want(Some(0.75));
        // A frame with nothing to hand over still holds the scale.
        frame();
        assert_eq!(held(), 0.75);

        // 0.75 to 0.5 while the manager is busy: nothing handed over, the
        // old value held.
        queue(Some(lod_choice("0.5")));
        busy(true);
        scale.store(1.0f32.to_bits(), Ordering::Relaxed);
        frame();
        assert_eq!(held(), 0.75, "the hold runs on the frame that waits");
        assert_eq!(want(), 0.75f32.to_bits());
        assert!(QUEUED.load(Ordering::Acquire));
        // Then handed over: the new value held in that frame.
        busy(false);
        let sets = SETS.load(Ordering::Relaxed);
        frame();
        assert_eq!(SETS.load(Ordering::Relaxed), sets + 1, "handed to the set");
        assert!(!QUEUED.load(Ordering::Acquire));
        assert_eq!(running(), Some(lod_choice("0.5")));
        assert_eq!(want(), 0.5f32.to_bits());
        assert_eq!(held(), 0.5, "the transition frame holds the new value");

        // 0.5 to 1, then 1 to default, the title's own value 1: the set sees
        // no change, no apply follows, and the hold lets go.
        queue(Some(lod_choice("1")));
        frame();
        assert_eq!(want(), 1.0f32.to_bits());
        assert_eq!(held(), 1.0);
        queue(None);
        frame();
        assert_eq!(running(), None);
        assert_eq!(want(), 0, "default asks for nothing");
        // The title's own LOD start-up or init now has its way.
        scale.store(0.25f32.to_bits(), Ordering::Relaxed);
        frame();
        assert_eq!(held(), 0.25);
    }

    /// A live draw-scale change can arrive before the first apply hook.
    /// Capture the title's baseline from the manager's current block before
    /// scaling the copy, or the manager may accept no change and never call
    /// applying to supply that baseline later.
    #[test]
    fn draw_scale_handed_over_before_first_apply_uses_title_baseline() {
        use larp_game::hooks::{Function, SettingsManager};
        let _globals = test_globals();
        let _saved = LodGlobals::save();
        const NONE: Function = Function {
            rva: 0,
            entry: &[],
            rip_relative: &[],
        };
        let m: &'static SettingsManager = Box::leak(Box::new(SettingsManager {
            apply: NONE,
            update: NONE,
            needs_update: NONE,
            current_at: 16,
            pending_flag_at: 8,
            restart_flag_at: 9,
            set_slot: 0,
        }));
        type Set = extern "system" fn(usize, usize) -> u8;
        let vtable: &'static [usize; 1] = Box::leak(Box::new([fake_set as Set as usize]));
        let at = Box::leak(vec![0u128; 1 + BLOCK_SIZE.div_ceil(16)].into_boxed_slice())
            .as_mut_ptr() as usize;
        // SAFETY: the first word of our manager, aligned (u128s).
        unsafe { (at as *mut usize).write(vtable.as_ptr() as usize) };

        let opts = vec![
            field_opt(LOD_KEY, None, None),
            field_opt("grass_lod", None, None),
            field_opt("small_cull_threshold", None, None),
            draw_scale_opt(None),
        ];
        let mut initial = vec![0u128; BLOCK_SIZE.div_ceil(16)];
        let initial = initial.as_mut_ptr().cast::<u8>();
        // SAFETY: this test owns a writable settings block and the fake
        // manager's current block at the documented offset.
        unsafe {
            put(initial, opts[0].def.target, 2.0);
            put(initial, opts[1].def.target, 2.0);
            put(initial, opts[2].def.target, 0.0);
            std::ptr::copy_nonoverlapping(initial, (at + 16) as *mut u8, BLOCK_SIZE);
        }

        install(opts, Some(m));
        {
            let mut guard = state();
            let scale = &mut guard.as_mut().unwrap().opts[3];
            scale.queued = Some(Some(draw_scale_choice("50%")));
        }
        QUEUED.store(true, Ordering::Release);
        // SAFETY: fake manager has the layout above and is not busy.
        unsafe { hand_over(at) };

        let current = (at + 16) as *mut u8;
        // SAFETY: the fake manager's current settings block is readable.
        unsafe {
            let guard = state();
            let opts = &guard.as_ref().unwrap().opts;
            assert_eq!(get(current, opts[0].def.target), Some(1.0));
            assert_eq!(get(current, opts[1].def.target), Some(1.0));
            assert_eq!(get(current, opts[2].def.target), Some(1.25));
            assert_eq!(opts[0].title, Some(2.0));
            assert_eq!(opts[1].title, Some(2.0));
            assert_eq!(opts[2].title, Some(0.0));
            assert!(!guard.as_ref().unwrap().applied);
        }
    }

    /// The title's first [`applying`] of a block holding its own `taa`:
    /// with `taa` at default the block keeps the title's value (nothing of
    /// ours goes in); an explicit 0, 1 or 2 is written over it. Either way
    /// the title's value is read first.
    #[test]
    fn taa_at_default_leaves_the_titles_value_untouched() {
        let _held = test_globals();
        let taa = SETTINGS
            .iter()
            .find(|s| s.key == "taa")
            .expect("setting exists");
        let values: Vec<f64> = taa.choices.iter().map(|c| c.value).collect();
        assert_eq!(values, [0.0, 1.0, 2.0]);
        // Non-zero title value (`1` or `2` depending on profile).
        const TITLE: f64 = 2.0;
        // With `taa` at `pick`: the block's `taa` after the apply, and the
        // title's value as read.
        let apply = |pick: Pick| {
            *state() = Some(State {
                path: PathBuf::new(),
                file: file::File::parse(""),
                opts: vec![Opt {
                    def: taa,
                    wanted: pick,
                    running: pick,
                    queued: None,
                    title: None,
                    env: None,
                }],
                menu: menu::Menu::default(),
                manager: None,
                live: false,
                applied: false,
            });
            let mut copy = vec![0u128; BLOCK_SIZE.div_ceil(16)];
            let block = copy.as_mut_ptr().cast::<u8>();
            // SAFETY: our copy, BLOCK_SIZE bytes, on this thread only.
            let after = unsafe {
                put(block, taa.target, TITLE);
                applying(block);
                get(block, taa.target)
            };
            let title = state().take().and_then(|s| s.opts[0].title);
            (after, title)
        };
        assert_eq!(apply(None), (Some(TITLE), Some(TITLE)));
        for (i, c) in taa.choices.iter().enumerate() {
            assert_eq!(apply(Some(i)), (Some(c.value), Some(TITLE)), "taa {}", c.text);
        }
    }

    #[test]
    fn antilag2_takes_its_two_values_by_text_or_number() {
        let s = SETTINGS.iter().find(|s| s.key == "antilag2").expect("the anti-lag option");
        assert_eq!(parse(s, "off"), Some(Some(0)));
        assert_eq!(parse(s, "on"), Some(Some(1)));
        assert_eq!(parse(s, "0"), Some(Some(0)));
        assert_eq!(parse(s, "1"), Some(Some(1)));
        assert_eq!(parse(s, "boost"), None);
    }

    /// `upscaler_mode` read from a variable of its own, so no other test
    /// or the user's environment can race it.
    fn scale_from_env(value: &str) -> Option<(String, f64)> {
        const VAR: &str = "LARP_TEST_663_UPSCALER_SCALE";
        let def = SETTINGS
            .iter()
            .find(|s| s.target == Target::UpscalerScale)
            .unwrap();
        let s = Setting {
            env: Some(VAR),
            ..*def
        };
        // SAFETY: only this test reads or writes this variable.
        unsafe { std::env::set_var(VAR, value) };
        let got = env(&s, &mut Vec::new());
        // SAFETY: as above.
        unsafe { std::env::remove_var(VAR) };
        got
    }

    /// The option `key` read from a variable of this test's own.
    fn from_env(key: &str, var: &'static str, value: &str) -> Option<f64> {
        let def = SETTINGS.iter().find(|s| s.key == key).unwrap();
        assert!(def.env.is_some(), "{key} has no variable");
        let s = Setting { env: Some(var), ..*def };
        // SAFETY: only the one test that names this variable reads or writes it.
        unsafe { std::env::set_var(var, value) };
        let got = env(&s, &mut Vec::new()).map(|(_, v)| v);
        // SAFETY: as above.
        unsafe { std::env::remove_var(var) };
        got
    }

    #[test]
    fn the_effect_rows_and_motion_blur_have_no_variable() {
        for key in ["vignette", "film_grain", "lens_flares", "motion_blur"] {
            let def = SETTINGS.iter().find(|s| s.key == key).unwrap();
            assert_eq!(def.env, None, "{key}");
            assert!(env(def, &mut Vec::new()).is_none(), "{key}");
        }
    }

    #[test]
    fn the_hdr_switch_takes_off_and_on_from_its_variable() {
        {
            let key = "hdr";
            const VAR: &str = "LARP_TEST_CAMERA_SWITCH";
            for off in ["0", "off", " OFF ", "false", "no"] {
                assert_eq!(from_env(key, VAR, off), Some(0.0), "{key}={off:?}");
            }
            for on in ["1", "on", "True", " yes\t"] {
                assert_eq!(from_env(key, VAR, on), Some(1.0), "{key}={on:?}");
            }
            for junk in ["", "2", "maybe", "0.5"] {
                assert_eq!(from_env(key, VAR, junk), None, "{key}={junk:?}");
            }
        }
    }

    #[test]
    fn the_antilag2_switch_takes_the_shared_words() {
        let key = "antilag2";
        const VAR: &str = "LARP_TEST_ANTILAG2_SWITCH";
        for off in ["0", "off", " OFF ", "false", "no"] {
            assert_eq!(from_env(key, VAR, off), Some(0.0), "{key}={off:?}");
        }
        for on in ["1", "on", "True", " yes\t"] {
            assert_eq!(from_env(key, VAR, on), Some(1.0), "{key}={on:?}");
        }
        for junk in ["", "2", "maybe", "0.5"] {
            assert_eq!(from_env(key, VAR, junk), None, "{key}={junk:?}");
        }
    }

    #[test]
    fn the_antilag2_rejected_value_hint_lists_every_accepted_word() {
        // The hint is built from `env_values`, which shares the sibling
        // switch arm's list; it must name all eight words the parser takes.
        let s = SETTINGS.iter().find(|s| s.key == "antilag2").expect("setting exists");
        let hint = super::env_values(s);
        for word in ["on", "off", "1", "0", "true", "false", "yes", "no"] {
            assert!(hint.contains(word), "hint {:?} is missing {word:?}", hint);
        }
    }

    #[test]
    fn ray_reconstruction_setting_parses_the_shared_switch_words() {
        let s = SETTINGS.iter().find(|s| s.key == "ray_reconstruction").expect("the ray reconstruction option");
        // `settings.ini` and the menu: the switch's own words or their numbers.
        assert_eq!(parse(s, "off"), Some(Some(0)));
        assert_eq!(parse(s, "on"), Some(Some(1)));
        assert_eq!(parse(s, "0"), Some(Some(0)));
        assert_eq!(parse(s, "1"), Some(Some(1)));
        assert_eq!(parse(s, "boost"), None);
        // No variable sets it, so the text is handed to `env_with` directly
        // (no process-wide variable): its arm is the shared switch words.
        assert_eq!(s.env, None);
        let read = |text: &str, rejected: &mut Vec<String>| {
            let text = text.to_owned();
            env_with(s, "ray_reconstruction", &|_| Some(text.clone()), rejected).map(|(_, v)| v)
        };
        for off in ["0", "off", " OFF ", "false", "no"] {
            assert_eq!(read(off, &mut Vec::new()), Some(0.0), "{off:?}");
        }
        for on in ["1", "on", "True", " yes\t"] {
            assert_eq!(read(on, &mut Vec::new()), Some(1.0), "{on:?}");
        }
        let mut rejected = Vec::new();
        for junk in ["2", "maybe", "0.5"] {
            assert_eq!(read(junk, &mut rejected), None, "{junk:?}");
        }
        // A rejected value is named with the hint, which lists every word taken.
        assert_eq!(rejected.len(), 3);
        let hint = env_values(s);
        for word in ["on", "off", "1", "0", "true", "false", "yes", "no"] {
            assert!(hint.contains(word), "hint {hint:?} is missing {word:?}");
        }
        assert!(rejected.iter().all(|r| r.contains(&hint)), "{rejected:?}");
    }

    #[test]
    fn ray_reconstruction_applied_is_what_the_menus_status_tells() {
        // The layer's ask and the menu's language are the process's.
        let _held = test_globals();
        let s = SETTINGS.iter().find(|s| s.key == "ray_reconstruction").expect("the ray reconstruction option");
        struct LeftAtDefault;
        impl Drop for LeftAtDefault {
            fn drop(&mut self) {
                super::ours(Target::RayReconstruction, None);
            }
        }
        let _guard = LeftAtDefault;
        let status_of = |text: &str| {
            let pick = parse(s, text).expect("a value of the option");
            super::ours(s.target, pick.map(|i| s.choices[i].value));
            super::ours_status(s.target)
        };
        let off = larp_core::i18n::text("status.rr_off");
        assert_eq!(status_of("default"), off);
        // On tells what it lacks, waits for or does, by the host; never off.
        let on = status_of("on");
        assert!(!on.is_empty() && on != off, "{on:?}");
        assert_eq!(status_of("off"), off);
        // One of the layer's own options: the title's block has no value of it.
        let mut block = [0u8; BLOCK_SIZE];
        // SAFETY: a whole settings block of this test's own.
        unsafe {
            put(block.as_mut_ptr(), s.target, 1.0);
            assert_eq!(get(block.as_ptr(), s.target), None);
        }
        assert!(block.iter().all(|b| *b == 0), "the title's block was written");
    }

    #[test]
    fn a_number_field_keeps_its_variables_range() {
        // `LARP_FRAME_RATE` is a field too, and no switch.
        const VAR: &str = "LARP_TEST_CAMERA_FRAME_RATE";
        assert_eq!(from_env("frame_rate", VAR, "144"), Some(144.0));
        assert_eq!(from_env("frame_rate", VAR, "off"), None);
        assert_eq!(from_env("frame_rate", VAR, "0"), None);
    }

    #[test]
    fn the_hdr_nits_variables_take_any_number_within_their_range() {
        const VAR: &str = "LARP_TEST_CAMERA_NITS";
        assert_eq!(from_env("hdr_paper_white", VAR, " 203 "), Some(203.0));
        assert_eq!(from_env("hdr_paper_white", VAR, "175.5"), Some(175.5));
        assert_eq!(from_env("hdr_paper_white", VAR, "20"), Some(80.0));
        assert_eq!(from_env("hdr_paper_white", VAR, "5000"), Some(500.0));
        assert_eq!(from_env("hdr_paper_white", VAR, "bright"), None);
        assert_eq!(from_env("hdr_paper_white", VAR, "NaN"), None);
        assert_eq!(from_env("hdr_peak_nits", VAR, "1450"), Some(1450.0));
        assert_eq!(from_env("hdr_peak_nits", VAR, "50"), Some(200.0));
        assert_eq!(from_env("hdr_peak_nits", VAR, "99999"), Some(10_000.0));
    }

    #[test]
    fn the_effect_and_hdr_rows_are_at_default_in_a_new_settings_file() {
        // Nothing is asked of the title or the layer until a player says so.
        let file = file::File::parse(&file::default_text());
        for key in ["vignette", "film_grain", "lens_flares", "motion_blur", "hdr", "hdr_paper_white", "hdr_peak_nits"] {
            let def = SETTINGS.iter().find(|s| s.key == key).unwrap();
            let entry = file.entries().find(|e| e.key == key).unwrap_or_else(|| panic!("{key} is not in the file"));
            assert_eq!(parse(def, entry.value), Some(None), "{key} = {}", entry.value);
        }
    }

    #[test]
    fn upscaler_scale_env_takes_the_choice_names() {
        assert_eq!(
            scale_from_env("quality"),
            Some(("quality".to_owned(), 2.0 / 3.0))
        );
        assert_eq!(
            scale_from_env(" Ultra Performance "),
            Some(("Ultra Performance".to_owned(), 1.0 / 3.0))
        );
        assert_eq!(scale_from_env("NATIVE"), Some(("NATIVE".to_owned(), 1.0)));
        // A number still works, in range only.
        assert_eq!(scale_from_env("0.75"), Some(("0.75".to_owned(), 0.75)));
        assert_eq!(scale_from_env("0.2"), None);
        assert_eq!(scale_from_env("junk"), None);
    }

    /// `s` read from a variable of its own (`LARP_TEST_ENV_<key>`), so no
    /// other test or the user's environment can race it.
    fn own_env(def: &Setting, value: &str) -> Option<(String, f64)> {
        let var: &'static str =
            Box::leak(format!("LARP_TEST_ENV_{}", def.key.to_ascii_uppercase()).into_boxed_str());
        let s = Setting {
            env: Some(var),
            ..*def
        };
        // SAFETY: only this test reads or writes this variable.
        unsafe { std::env::set_var(var, value) };
        let got = env(&s, &mut Vec::new());
        // SAFETY: as above.
        unsafe { std::env::remove_var(var) };
        got
    }

    /// Every value a variable's warning lists by name is one the variable
    /// takes, and a blank variable counts as unset.
    #[test]
    fn env_warning_lists_values_the_variable_takes() {
        // `resolution` also reads LARP_NATIVE_OUTPUT/LARP_NATIVE_SIZE first.
        for def in SETTINGS
            .iter()
            .filter(|s| s.env.is_some() && !matches!(s.target, Target::OutputSize { .. }))
        {
            let listed = env_values(def);
            for c in def.choices {
                assert!(
                    own_env(def, c.text).is_some(),
                    "{}: {} not taken",
                    def.key,
                    c.text
                );
                let named = !matches!(
                    def.target,
                    Target::Field { .. } | Target::Sharpening | Target::Exposure
                );
                if named {
                    assert!(
                        listed.split(", ").any(|v| v == c.text),
                        "{}: {} not listed in `{listed}`",
                        def.key,
                        c.text
                    );
                }
            }
            assert_eq!(own_env(def, " "), None, "{}", def.key);
        }
        let by_key = |k: &str| SETTINGS.iter().find(|s| s.key == k).unwrap();
        assert_eq!(
            env_values(by_key("upscaler_mode")),
            "native, ultra quality, quality, balanced, performance, ultra performance, or a number from 0.33 to 1"
        );
        assert_eq!(
            env_values(by_key("upscaler")),
            "off, dlss, fsr, dittosr, or 0 to 3"
        );
        assert_eq!(own_env(by_key("upscaler_mode"), "perf"), None);
        assert_eq!(own_env(by_key("upscaler"), "dlss3"), None);
        // The numbers the lists name are taken too.
        assert_eq!(
            own_env(by_key("upscaler"), "3"),
            Some(("3".to_owned(), 3.0))
        );
        assert_eq!(
            own_env(by_key("frame_generator"), "4"),
            Some(("4".to_owned(), 4.0))
        );
        assert_eq!(
            own_env(by_key("frame_generation"), "6"),
            Some(("6".to_owned(), 5.0))
        );
        assert_eq!(
            own_env(by_key("texture_detail"), "2"),
            Some(("2".to_owned(), 2.0))
        );
        assert_eq!(
            own_env(by_key("language"), "auto"),
            Some(("auto".to_owned(), -1.0))
        );
    }

    fn opt_with_title(key: &str, title: f64) -> Opt {
        let def = SETTINGS.iter().find(|s| s.key == key).expect("setting exists");
        Opt { def, wanted: None, running: None, queued: None, title: Some(title), env: None }
    }

    #[test]
    fn quality_title_values_name_custom_and_special_without_offering_them() {
        let vol_custom = opt_with_title("volumetrics_quality", 4.0);
        let vol_special = opt_with_title("volumetrics_quality", 5.0);
        let ssro = opt_with_title("ssro_sample_count", 4.0);

        assert_eq!(vol_custom.number(4.0), "custom");
        assert_eq!(vol_custom.text(None), "title (custom)");
        assert_eq!(vol_special.number(5.0), "special");
        assert_eq!(vol_special.text(None), "title (special)");
        assert_eq!(ssro.number(4.0), "4");
        assert_eq!(ssro.text(None), "title (4)");

        // Custom (4) and Special (5) stay title-only, never accepted as user choices.
        assert_eq!(parse(vol_custom.def, "custom"), None);
        assert_eq!(parse(vol_custom.def, "4"), None);
        assert_eq!(parse(vol_custom.def, "special"), None);
        assert_eq!(parse(vol_custom.def, "5"), None);
    }

    /// The only test of this module that switches `larp_core::i18n`.
    #[test]
    fn display_text_localizes_title_defaults() {
        // Held against the tests that compare text of the menu's language.
        let _held = test_globals();
        struct RestoreEnglish;
        impl Drop for RestoreEnglish {
            fn drop(&mut self) {
                larp_core::i18n::set_language(Some("en"));
            }
        }
        let _guard = RestoreEnglish;

        let vol_custom = opt_with_title("volumetrics_quality", 4.0);
        let vol_special = opt_with_title("volumetrics_quality", 5.0);
        let shadow_med = opt_with_title("directional_shadow_quality", 1.0);
        let blur_on = opt_with_title("motion_blur", 1.0);
        let ssro_four = opt_with_title("ssro_sample_count", 4.0);
        let hud = opt_with_title("hud_placement", 0.0);

        larp_core::i18n::set_language(Some("en"));
        assert_eq!(vol_custom.display_text(None), "title (custom)");
        assert_eq!(vol_special.display_text(None), "title (special)");
        assert_eq!(shadow_med.display_text(None), "title (medium)");
        assert_eq!(blur_on.display_text(None), "title (on)");
        assert_eq!(ssro_four.display_text(None), "title (4)");
        // hud_placement: the layer default ("centered") and both offered choices.
        assert_eq!(hud.display_text(None), "default (centered)");
        assert_eq!(hud.display_text(Some(0)), "centered");
        assert_eq!(hud.display_text(Some(1)), "screen edges");

        larp_core::i18n::set_language(Some("zh-CN"));
        assert_eq!(vol_custom.display_text(None), "游戏原值 (自定义)");
        assert_eq!(vol_special.display_text(None), "游戏原值 (特殊)");
        assert_eq!(shadow_med.display_text(None), "游戏原值 (中)");
        assert_eq!(blur_on.display_text(None), "游戏原值 (开)");
        assert_eq!(ssro_four.display_text(None), "游戏原值 (4)");
        assert_eq!(hud.display_text(None), "默认 (居中)");
        assert_eq!(hud.display_text(Some(0)), "居中");
        assert_eq!(hud.display_text(Some(1)), "屏幕边缘");
    }

    /// The output size read from the three variables in their precedence
    /// order, with the environment injected (no process-global variable is
    /// set, so no other test can race it).
    fn resolution_from_env(lookup: &[(&str, Option<&str>)]) -> Option<(String, f64)> {
        let def = SETTINGS
            .iter()
            .find(|s| matches!(s.target, Target::OutputSize { .. }))
            .expect("resolution setting exists");
        let s = Setting {
            env: Some("LARP_RESOLUTION"),
            ..*def
        };
        env_with(
            &s,
            "LARP_RESOLUTION",
            &|name| lookup.iter().find(|(n, _)| *n == name).and_then(|(_, v)| v.map(str::to_owned)),
            &mut Vec::new(),
        )
    }

    #[test]
    fn invalid_environment_overrides_are_reported_with_rejected_and_accepted_values() {
        let lookup = |name: &str| {
            Some(match name {
                "LARP_NATIVE_OUTPUT" => "960x540",
                "LARP_RESOLUTION" => "720p",
                "LARP_UPSCALER_SCALE" => "ultra-performance",
                "LARP_FRAME_GENERATOR" => "off",
                "LARP_TEXTURE_DETAIL" => "3",
                _ => return None,
            }.to_owned())
        };
        let mut rejected = Vec::new();
        for (var, accepted) in [
            ("LARP_RESOLUTION", Some("720p")),
            ("LARP_UPSCALER_SCALE", None),
            ("LARP_FRAME_GENERATOR", None),
            ("LARP_TEXTURE_DETAIL", None),
        ] {
            let s = SETTINGS.iter().find(|s| s.env == Some(var)).expect("setting exists");
            let result = env_with(s, var, &lookup, &mut rejected);
            assert_eq!(result.as_ref().map(|(text, _)| text.as_str()), accepted, "{var}");
        }
        assert_eq!(rejected.len(), 4);
        // Check the exact warning payload for both rejected and accepted values.
        assert!(super::invalid_environment_warning(&[]).is_none());
        let warning = super::invalid_environment_warning(&rejected).expect("rejections produce a warning");
        for (entry, (var, rejected_value, accepted_value)) in rejected.iter().zip([
            ("LARP_NATIVE_OUTPUT", "960x540", "1280x720"),
            ("LARP_UPSCALER_SCALE", "ultra-performance", "ultra performance"),
            ("LARP_FRAME_GENERATOR", "off", "fsr"),
            ("LARP_TEXTURE_DETAIL", "3", "2 levels down"),
        ]) {
            assert!(entry.starts_with(var), "{entry}");
            assert!(entry.contains(rejected_value), "{entry}");
            assert!(entry.contains(accepted_value), "{entry}");
            assert!(warning.contains(entry), "{warning}");
        }
    }

    /// A variable that is set and valid still wins in the documented order:
    /// `LARP_NATIVE_OUTPUT`, then `LARP_NATIVE_SIZE`, then `LARP_RESOLUTION`.
    #[test]
    fn output_size_env_keeps_its_precedence_for_valid_values() {
        let at = |text: &str| {
            resolution_from_env(&[("LARP_NATIVE_OUTPUT", Some(text))])
                .expect("LARP_NATIVE_OUTPUT is used")
                .1
        };
        assert_eq!(
            resolution_from_env(&[
                ("LARP_NATIVE_OUTPUT", Some("1280x720")),
                ("LARP_NATIVE_SIZE", Some("2560x1440")),
                ("LARP_RESOLUTION", Some("1080p")),
            ]),
            Some(("1280x720".to_owned(), at("1280x720")))
        );
        assert_eq!(
            resolution_from_env(&[
                ("LARP_NATIVE_SIZE", Some("2560x1440")),
                ("LARP_RESOLUTION", Some("1080p")),
            ]),
            Some(("2560x1440".to_owned(), at("2560x1440")))
        );
        assert_eq!(
            resolution_from_env(&[("LARP_RESOLUTION", Some("1080p"))]),
            Some(("1080p".to_owned(), at("1080p")))
        );
    }

    /// Empty, whitespace-only, or invalid values in a higher-priority variable
    /// no longer hide a valid lower-priority variable, and surrounding
    /// whitespace around a valid value is trimmed before lookup.
    #[test]
    fn output_size_env_falls_past_an_invalid_value() {
        // Empty or blank higher-priority variable is treated as unset.
        for blank in ["", "   "] {
            let got = resolution_from_env(&[
                ("LARP_NATIVE_OUTPUT", Some(blank)),
                ("LARP_RESOLUTION", Some("1080p")),
            ]);
            assert_eq!(got.as_ref().map(|(t, _)| t.as_str()), Some("1080p"));
            assert_eq!(got.map(|(_, v)| size_of(v)), Some((1920, 1080)));
        }

        // Non-empty invalid higher-priority variable falls through to a valid one.
        let got = resolution_from_env(&[
            ("LARP_NATIVE_OUTPUT", Some("216p")),
            ("LARP_RESOLUTION", Some("1080p")),
        ]);
        assert_eq!(got.as_ref().map(|(t, _)| t.as_str()), Some("1080p"));
        assert_eq!(got.map(|(_, v)| size_of(v)), Some((1920, 1080)));

        // Valid value with leading/trailing whitespace is trimmed and wins.
        let got = resolution_from_env(&[
            ("LARP_NATIVE_OUTPUT", Some(" 2560x1440 ")),
            ("LARP_RESOLUTION", Some("1080p")),
        ]);
        assert_eq!(got.as_ref().map(|(t, _)| t.as_str()), Some("2560x1440"));
        assert_eq!(got.map(|(_, v)| size_of(v)), Some((2560, 1440)));

        // An invalid value in every set variable still gives nothing.
        assert_eq!(
            resolution_from_env(&[("LARP_NATIVE_OUTPUT", Some("junk"))]),
            None
        );
    }
}

#[cfg(test)]
mod first_person_legacy_tests {
    use super::*;

    #[test]
    fn legacy_first_person_remains_an_initial_view_setting() {
        let file = file::File::parse(
            "first_person = on\nfirst_person_on_foot = off\nfirst_person_vehicle = off\n",
        );
        assert_eq!(legacy_first_person_value(&file).as_deref(), Some("on"));
        assert_eq!(parse_legacy_first_person("on"), Some(true));
        assert_eq!(parse_legacy_first_person("off"), Some(false));
        assert_eq!(parse_legacy_first_person("1"), Some(true));
        assert_eq!(parse_legacy_first_person("0"), Some(false));
        assert_eq!(parse_legacy_first_person("invalid"), None);
        assert!(first_person_allowed(None));
        assert!(first_person_allowed(Some(1.0)));
        assert!(!first_person_allowed(Some(0.0)));
    }

    #[test]
    fn split_first_person_settings_parse_independently() {
        let foot = SETTINGS
            .iter()
            .find(|setting| setting.target == Target::FirstPersonOnFoot)
            .unwrap();
        let vehicle = SETTINGS
            .iter()
            .find(|setting| setting.target == Target::FirstPersonVehicle)
            .unwrap();

        assert_eq!(foot.key, "first_person_on_foot");
        assert_eq!(vehicle.key, "first_person_vehicle");
        assert_eq!(parse(foot, "off"), Some(Some(0)));
        assert_eq!(parse(vehicle, "on"), Some(Some(1)));
    }
    #[test]
    fn first_person_contexts_default_to_available() {
        assert_eq!(Target::FirstPersonOnFoot.layer_default(), Some("on"));
        assert_eq!(Target::FirstPersonVehicle.layer_default(), Some("on"));
        assert_eq!(
            SETTINGS
                .iter()
                .find(|setting| setting.target == Target::FirstPersonOnFoot)
                .and_then(|setting| setting.env),
            None
        );
        assert_eq!(
            SETTINGS
                .iter()
                .find(|setting| setting.target == Target::FirstPersonVehicle)
                .and_then(|setting| setting.env),
            None
        );
    }
}
