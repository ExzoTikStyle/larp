//! The settings menu's new look, as Darner's F1 menu draws it: the whole
//! picture in a plum gradient, the tabs along the top, the rows of the tab
//! on the left and what the row picked does on the right. The rows, their
//! values and what changing them does are the menu's (`super::menu`); this
//! file says which tab and section a row is in and how it all looks.
//!
//! Painted on the processor with GDI (Bahnschrift and Verdana) into a
//! picture the size of the output only when something changes, and blended
//! over the game by each pixel's alpha (`larp_gpu::overlay`): the
//! background 20% see-through, the text and the controls solid. The layout
//! is that of a 1920 x 1080 reference, scaled and kept in a 16:9 area in
//! the middle. M switches to the classic panel; if the picture cannot be
//! painted the classic panel is shown instead.

use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::Arc;

use larp_game::settings::{Page, When};

use crate::modules::gameinput::mouse;

use super::State;
use super::menu::{self, BACK, CONFIRM, DOWN, LEFT, NEXT_PAGE, PREV_PAGE, RESET, RESET_ALL, RIGHT, UP};

/// Where the cursor is in the new look.
#[derive(Default)]
pub(super) struct Place {
    tab: usize,
    /// Per tab: the row picked (an index into the tab's rows).
    row: Vec<usize>,
    /// Per tab, the list's vertical offset in the 1920 × 1080 reference layout.
    scroll: Vec<f32>,
    /// Asking whether to reset the tab's options to their defaults.
    ask_reset: bool,
    /// Choosing a value of the row from its list (Enter opened it): the
    /// value the cursor is on.
    pub(super) choosing: Option<usize>,
    /// The last input came from a pad: its buttons are shown at the foot.
    pub(super) pad: bool,
    binding_button: usize,
}

/// A row of a tab: an option (an index into the state's) or the menu's style.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Item {
    Opt(usize),
    Style,
    Console,
    See,
    /// The size of the new look's text.
    Text,
    /// NVIDIA's shader heap.
    Heap,
    /// One of `super::extra::STARTS`.
    Start(usize),
    /// Writes every F10 setting to a shareable `.ini` (`super::share`).
    Export,
    /// Reads such a file, chosen in a dialog, and applies it.
    Import,
    /// The recommended settings for this PC, reviewed before anything changes
    /// (`super::recommend`).
    Recommend,
    /// Starts the game again (two presses).
    Restart,
    /// Keyboard driving.
    KeyboardDriving,
    Binding(usize),
}

struct Section {
    title: &'static str,
    items: Vec<Item>,
}

struct Tab {
    name: &'static str,
    sections: Vec<Section>,
}

/// The tested options' places: tab, then its sections and their keys. A
/// key that is not an option is passed over; `*style` is the menu's style.
const LAYOUT: &[(&str, &[(&str, &[&str])])] = &[
    (
        "look.tab.display",
        &[
            ("look.section.output", &["*console", "+display_mode", "resolution", "frame_rate", "sync_interval"]),
            ("look.section.image", &["gamma", "exposure"]),
            ("look.section.hdr", &["hdr", "hdr_paper_white", "hdr_peak_nits"]),
            ("look.section.effects", &["vignette", "film_grain", "lens_flares"]),
            ("look.section.fov", &["fov_third_on_foot", "fov_third_vehicle", "fov_first_on_foot", "fov_first_vehicle"]),
            ("look.section.language", &["language"]),
            ("look.section.weather", &["weather_fix"]),
            ("look.section.output", &["+stretch"]),
            ("look.section.menu", &["*style", "*see", "*text", "*export", "*import", "*recommend", "*restart"]),
        ],
    ),
    (
        "look.tab.controls",
        &[
            ("look.section.mouse", &["+sensitivity", "+invert_y", "+wheel_invert"]),
            ("look.section.camera",
                &["first_person_on_foot", "first_person_vehicle", "+vehicle_auto_center"],
            ),
            ("look.section.vehicle", &["*keyboard_driving"]),
            ("look.section.pad", &["+controls", "+prompts", "+ds_triggers", "+ds_trigger_strength", "+ds_lightbar", "+ds_haptics", "+haptics_gain"]),
        ],
    ),
    (
        "look.tab.hud",
        &[
            ("look.section.indicators", &["+advisor"]),
            (
                "look.section.panels",
                &["+panel_shown", "+perf_overlay", "+panel_corner", "+panel_scale", "+panel_opacity", "+panel_color"],
            ),
            ("look.section.panel_small", &["+panel_small_detail"]),
        ],
    ),
    (
        "look.tab.memory",
        &[("look.section.memory", &["+stream_budget", "+card_budget", "*heap", "nvapi_cvv"])],
    ),
    (
        "look.tab.upscaling",
        &[
            ("look.section.upscaler", &["upscaler", "scaling_mode", "upscaler_mode", "upscaler_sharpening", "ray_reconstruction"]),
            ("look.section.detail", &["taa", "texture_detail", "+graphics_preset"]),
        ],
    ),
    (
        "look.tab.frames",
        &[
            ("look.section.generation", &["frame_generation", "frame_generator", "+fg_backend"]),
            ("look.section.compat", &["+mfg_unlocker"]),
            ("look.section.latency", &["reflex", "antilag2"]),
            ("look.section.blur", &["motion_blur", "motion_blur_limit", "motion_blur_scale"]),
        ],
    ),
];

/// The untested options' tabs, by their keys.
const UNTESTED_TABS: [&str; 4] = ["look.tab.quality", "look.tab.shadows", "look.tab.textures", "look.tab.water"];

fn untested_tab(key: &str) -> usize {
    if key.contains("shadow") || key.starts_with("rt_") {
        1
    } else if key.starts_with("water") || key.starts_with("volumetrics") {
        3
    } else if key.starts_with("tex_")
        || key.contains("lod")
        || key.contains("texture")
        || key.contains("mip")
        || key.contains("cull")
        || key.contains("decoration")
        || key == "object_detail_distance"
    {
        2
    } else {
        0
    }
}

/// The tabs with the options there are, every option in one of them.
fn tabs(s: &State) -> Vec<Tab> {
    let find = |key: &str| s.opts.iter().position(|o| o.def.key == key);
    let mut placed = vec![false; s.opts.len()];
    let mut tabs: Vec<Tab> = LAYOUT
        .iter()
        .map(|(name, sections)| Tab {
            name,
            sections: sections
                .iter()
                .map(|(title, keys)| Section {
                    title,
                    items: keys
                        .iter()
                        .filter_map(|&k| {
                            if k == "*style" {
                                return Some(Item::Style);
                            }
                            if k == "*see" {
                                return Some(Item::See);
                            }
                            if k == "*text" {
                                return Some(Item::Text);
                            }
                            if k == "*heap" {
                                return Some(Item::Heap);
                            }
                            if k == "*recommend" {
                                return Some(Item::Recommend);
                            }
                            if k == "*restart" {
                                return Some(Item::Restart);
                            }
                            if k == "*export" {
                                return Some(Item::Export);
                            }
                            if k == "*import" {
                                return Some(Item::Import);
                            }
                            if k == "*keyboard_driving" {
                                return Some(Item::KeyboardDriving);
                            }
                            if let Some(key) = k.strip_prefix('+') {
                                return super::extra::start(key).map(Item::Start);
                            }
                            if k == "*console" {
                                return Some(Item::Console);
                            }
                            let o = find(k).filter(|&o| s.opts[o].def.page == Page::Picture)?;
                            placed[o] = true;
                            Some(Item::Opt(o))
                        })
                        .collect(),
                })
                .collect(),
        })
        .collect();
    let mut sections: Vec<Section> = Vec::new();
    for (i, row) in super::bindings::ROWS.iter().enumerate() {
        if i == 0 || row.scene != super::bindings::ROWS[i - 1].scene {
            sections.push(Section { title: row.scene, items: Vec::new() });
        }
        if i == 0 || row.scene != super::bindings::ROWS[i - 1].scene || row.category != super::bindings::ROWS[i - 1].category {
            sections.push(Section { title: row.category, items: Vec::new() });
        }
        sections.last_mut().expect("binding category").items.push(Item::Binding(i));
    }
    tabs.insert(2, Tab { name: "bindings.tab", sections });
    // Tested options this layout does not name: under "Other" in the first tab.
    let other: Vec<Item> = (0..s.opts.len())
        .filter(|&o| !placed[o] && s.opts[o].def.page == Page::Picture)
        .map(Item::Opt)
        .collect();
    tabs[0].sections.push(Section { title: "look.section.other", items: other });
    let mut untested: Vec<Vec<Item>> = vec![Vec::new(); UNTESTED_TABS.len()];
    for (o, opt) in s.opts.iter().enumerate() {
        if opt.def.page == Page::Untested {
            untested[untested_tab(opt.def.key)].push(Item::Opt(o));
        }
    }
    for (name, items) in UNTESTED_TABS.iter().zip(untested) {
        tabs.push(Tab { name, sections: vec![Section { title: "look.section.untested", items }] });
    }
    for t in &mut tabs {
        t.sections.retain(|s| !s.items.is_empty() || s.title.starts_with("bindings.scene."));
    }
    tabs.retain(|t| !t.sections.is_empty());
    tabs
}

fn rows(tab: &Tab) -> Vec<Item> {
    tab.sections.iter().flat_map(|s| s.items.iter().copied()).collect()
}

fn t(key: &str) -> &str {
    larp_core::i18n::text(key)
}

pub(super) fn text(key: &str) -> &str { t(key) }

fn binding_button(current: usize, changed: bool, act: u32) -> usize {
    if act & LEFT != 0 { 0 } else if act & RIGHT != 0 { usize::from(changed) } else { current.min(usize::from(changed)) }
}

/// The new look's share of a press: `act`, the actions pressed or repeating.
/// How many values a row has and the index of the one it has, in the order
/// the help lists them; none for a row whose value is not chosen here.
fn values_of(s: &State, item: &Item) -> Option<(usize, usize)> {
    match *item {
        Item::Opt(o) if s.opts[o].env.is_none() => Some((s.opts[o].def.choices.len() + 1, menu::index(s.opts[o].wanted))),
        Item::Style => Some((2, usize::from(menu::classic(s)))),
        Item::Text => Some((TEXTS.len(), TEXTS.iter().position(|t| t.0 == text_size(s).0).unwrap_or(0))),
        Item::Heap => {
            let now = super::extra::asked().or(super::extra::heap().flatten());
            Some((super::extra::HEAPS.len(), super::extra::HEAPS.iter().position(|&mb| Some(mb) == now).unwrap_or(0)))
        }
        Item::Start(i) if !super::extra::fixed(i) => Some((super::extra::STARTS[i].values.len(), super::extra::current(s, i))),
        Item::See => Some((menu::SEES.len(), menu::SEES.iter().position(|&v| v == menu::see(s)).unwrap_or(0))),
        Item::Console if !menu::console_fixed() => Some((2, usize::from(menu::series_s(s)))),
        Item::KeyboardDriving => Some((2, usize::from(mouse::keyboard_driving_wanted()))),
        _ => None,
    }
}

/// The row given its value `to`, an index as [`values_of`] counts.
fn set_to(s: &mut State, item: Item, to: usize) {
    match item {
        Item::Opt(o) => {
            if menu::index(s.opts[o].wanted) != to {
                menu::change(s, o, menu::pick(to));
            }
        }
        Item::Style => {
            if (to == 1) != menu::classic(s) {
                menu::switch_style(s);
            }
        }
        Item::Text => menu::set_value(s, "text", (to != 0).then_some(TEXTS[to].0)),
        Item::Heap => {
            let mb = super::extra::HEAPS[to];
            let now = super::extra::asked().or(super::extra::heap().flatten());
            if Some(mb) != now
                && let Err(Some(note)) = super::extra::set_heap(mb)
            {
                s.menu.note = Some(note);
            }
        }
        Item::Start(i) => {
            if !super::extra::selection(s, i).selected(to) {
                super::extra::set(s, i, to);
            }
        }
        Item::See => menu::set_see(s, menu::SEES[to]),
        Item::Console => {
            if (to == 1) != menu::series_s(s) {
                menu::switch_console(s);
            }
        }
        Item::KeyboardDriving => menu::set_keyboard_driving(s, to != 0),
        Item::Restart | Item::Export | Item::Import | Item::Recommend | Item::Binding(_) => {}
    }
}

/// The new look's share of a press: `act`, the actions pressed or repeating.
pub(super) fn act_on(s: &mut State, act: u32) {
    let tabs = tabs(s);
    let n = tabs.len();
    s.menu.look.row.resize(n, 0);
    s.menu.look.tab = s.menu.look.tab.min(n - 1);
    let tab = s.menu.look.tab;
    let list = rows(&tabs[tab]);
    let at = s.menu.look.row[tab].min(list.len().saturating_sub(1));
    let armed = s.menu.note.as_deref() == Some(t("look.restart.again"));
    s.menu.note = None;
    if let Some(&Item::Binding(i)) = list.get(at) {
        let changed = super::bindings::ROWS[i].changed();
        s.menu.look.binding_button = binding_button(s.menu.look.binding_button, changed, act);
        if act & (LEFT | RIGHT | CONFIRM | RESET | RESET_ALL) != 0 {
            if act & CONFIRM != 0 && act & (LEFT | RIGHT) == 0 {
                if s.menu.look.binding_button == 0 {
                    menu::begin_binding(s, i);
                } else {
                    s.menu.note = Some(match super::bindings::ROWS[i].apply(None) {
                        Ok(_) => t("bindings.restored").to_owned(),
                        Err(error) => error,
                    });
                    s.menu.look.binding_button = 0;
                }
            }
            return;
        }
    }
    // Reset the tab? Yes or no, nothing else.
    if s.menu.look.ask_reset {
        if act & CONFIRM != 0 {
            for item in &list {
                if let Item::Opt(o) = *item
                    && s.opts[o].env.is_none()
                {
                    menu::change(s, o, None);
                }
            }
            s.menu.look.ask_reset = false;
        } else if act & BACK != 0 {
            s.menu.look.ask_reset = false;
        }
        return;
    }
    // Choosing from the row's list: up and down move, Enter takes, back leaves.
    if let Some(k) = s.menu.look.choosing {
        let Some((n, _)) = list.get(at).and_then(|i| values_of(s, i)) else {
            s.menu.look.choosing = None;
            return;
        };
        if act & UP != 0 {
            s.menu.look.choosing = Some((k + n - 1) % n);
        } else if act & DOWN != 0 {
            s.menu.look.choosing = Some((k + 1) % n);
        } else if act & CONFIRM != 0 {
            s.menu.look.choosing = None;
            set_to(s, list[at], k);
        } else if act & BACK != 0 {
            s.menu.look.choosing = None;
        }
        return;
    }
    if act & UP != 0 {
        s.menu.look.binding_button = 0;
        s.menu.look.row[tab] = (at + list.len() - 1) % list.len();
    } else if act & DOWN != 0 {
        s.menu.look.binding_button = 0;
        s.menu.look.row[tab] = (at + 1) % list.len();
    } else if act & PREV_PAGE != 0 {
        s.menu.look.binding_button = 0;
        s.menu.look.tab = (tab + n - 1) % n;
    } else if act & NEXT_PAGE != 0 {
        s.menu.look.binding_button = 0;
        s.menu.look.tab = (tab + 1) % n;
    } else if act & RESET_ALL != 0 {
        s.menu.look.ask_reset = true;
    } else if act & CONFIRM != 0
        && let Some((n, now)) = list.get(at).and_then(|i| values_of(s, i))
        && n > 2
    {
        s.menu.look.choosing = Some(now);
    } else if act & (LEFT | RIGHT | CONFIRM | RESET) != 0 {
        let back = act & LEFT != 0;
        match list.get(at) {
            Some(Item::Export) => {
                if act & CONFIRM != 0 {
                    s.menu.note = Some(super::share::export(s));
                }
            }
            Some(Item::Import) => {
                if act & CONFIRM != 0 {
                    s.menu.note = Some(super::share::start_import(s));
                }
            }
            Some(Item::Recommend) => {
                if act & CONFIRM != 0 {
                    super::recommend::open(s, false);
                }
            }
            Some(Item::Restart) => {
                if act & CONFIRM != 0 {
                    if !armed {
                        s.menu.note = Some(t("look.restart.again").to_owned());
                    } else if !super::extra::restart() {
                        s.menu.note = Some(t("look.restart.failed").to_owned());
                    }
                }
            }
            Some(Item::Style) => {
                if act & RESET == 0 || menu::classic(s) {
                    menu::switch_style(s);
                }
            }
            Some(Item::Text) => {
                let now = TEXTS.iter().position(|t| t.0 == text_size(s).0).unwrap_or(0);
                let n = TEXTS.len();
                let to = if act & RESET != 0 { 0 } else if back { (now + n - 1) % n } else { (now + 1) % n };
                menu::set_value(s, "text", (to != 0).then_some(TEXTS[to].0));
            }
            Some(Item::Heap) => {
                if act & RESET == 0 {
                    let now = super::extra::asked().or(super::extra::heap().flatten());
                    let to = match now {
                        Some(1024) if !back => 2048,
                        Some(2048) if back => 1024,
                        Some(mb @ (1024 | 2048)) => mb,
                        _ => if back { 2048 } else { 1024 },
                    };
                    if Some(to) != now
                        && let Err(Some(note)) = super::extra::set_heap(to)
                    {
                        s.menu.note = Some(note);
                    }
                }
            }
            Some(&Item::Start(i)) if super::extra::STARTS[i].key == "graphics_preset" => {
                if act & CONFIRM != 0 {
                    super::extra::toggle_performance_preset(s);
                } else if act & RIGHT != 0 {
                    super::extra::apply_performance_preset(s);
                } else if act & (RESET | LEFT) != 0 {
                    super::extra::restore_performance_preset(s);
                }
            }
            Some(&Item::Start(i)) if super::extra::fixed(i) => {
                s.menu.note = Some(t("look.start.fixed").to_owned());
            }
            Some(&Item::Start(i)) => {
                let n = super::extra::STARTS[i].values.len();
                let now = super::extra::current(s, i);
                let to = if act & RESET != 0 { 0 } else if back { (now + n - 1) % n } else { (now + 1) % n };
                super::extra::set(s, i, to);
            }
            Some(Item::See) => {
                let now = menu::SEES.iter().position(|&v| v == menu::see(s)).unwrap_or(2);
                let count = menu::SEES.len();
                let to = if act & RESET != 0 {
                    menu::SEE_DEFAULT
                } else {
                    menu::SEES[if back { (now + count - 1) % count } else { (now + 1) % count }]
                };
                menu::set_see(s, to);
            }
            Some(Item::Console) if menu::console_fixed() => {
                s.menu.note = Some(t("look.console.cli").to_owned());
            }
            Some(Item::Console) => {
                if act & RESET == 0 || menu::series_s(s) {
                    menu::switch_console(s);
                }
            }
            Some(Item::KeyboardDriving) => {
                let now = usize::from(mouse::keyboard_driving_wanted());
                let to = if act & RESET != 0 { 0 } else { 1 - now };
                if to != now {
                    menu::set_keyboard_driving(s, to != 0);
                }
            }
            Some(&Item::Opt(o)) => match s.opts[o].def.env.filter(|_| s.opts[o].env.is_some()) {
                Some(var) => s.menu.note = Some(larp_core::i18n::format("menu.note.fixed_by_env", &[&var])),
                None if act & RESET != 0 => menu::change(s, o, None),
                None => {
                    let count = s.opts[o].def.choices.len() + 1;
                    let now = menu::index(s.opts[o].wanted);
                    let next = if back { (now + count - 1) % count } else { (now + 1) % count };
                    menu::change(s, o, menu::pick(next));
                }
            },
            Some(Item::Binding(_)) | None => {}
        }
    } else if act & BACK != 0 {
        menu::close(s);
    }
}

/// A row's control at the right of the list.
#[derive(Clone, Copy, PartialEq, Debug)]
enum Control {
    /// Off or on, as a switch.
    Switch(bool),
    /// One of a list: the value, its place ("2 / 5") and both arrows.
    Choice,
}

/// A line of the list as it is laid out.
#[derive(Clone)]
enum Line {
    Heading(String),
    Scene(String),
    Binding { label: String, value: String, changed: bool, button: usize, capturing: bool },
    Row { label: String, value: String, values: Vec<String>, control: Control, dim: bool, pending: bool },
}

const LIST_TOP: f32 = 171.0;
const LIST_BOTTOM: f32 = 850.0;

#[derive(Clone)]
struct ListLayout {
    bounds: Vec<(f32, f32)>,
    scroll: f32,
}

impl ListLayout {
    fn new(lines: &[Line], picked: usize, previous: f32) -> Self {
        let mut y = LIST_TOP;
        let mut bounds = Vec::with_capacity(lines.len());
        for (i, line) in lines.iter().enumerate() {
            if i > 0 && matches!(line, Line::Heading(_) | Line::Scene(_)) {
                y += 30.0;
            }
            bounds.push((y, y + 68.0));
            y += 68.0;
        }
        let mut scroll = previous.clamp(0.0, (y - LIST_BOTTOM).max(0.0));
        if let Some(&(start, end)) = bounds.get(picked) {
            // Keep a section heading with its first row when scrolling back up.
            let mut first = picked;
            while first > 0 && matches!(lines[first - 1], Line::Heading(_) | Line::Scene(_)) { first -= 1; }
            let start = if first == picked { start } else { bounds[first].0 };
            scroll = scroll.clamp(end - LIST_BOTTOM, start - LIST_TOP);
        }
        Self { bounds, scroll }
    }
}

/// What the picture shows, read from the state under its lock, so that the
/// painting (at the present) needs nothing of it.
#[derive(Clone)]
struct View {
    bindings: bool,
    typography: Typography,
    title: String,
    playtime: Option<String>,
    tabs: Vec<String>,
    tab: usize,
    lines: Vec<Line>,
    layout: ListLayout,
    picked: usize,
    help_title: String,
    help_text: String,
    options: Vec<(String, bool)>,
    /// The option the cursor is on while a value is chosen from the list.
    pub(super) choosing: Option<usize>,
    notes: Vec<String>,
    foot_note: Option<String>,
    pad: bool,
    ask_reset: bool,
    see: u8,
    /// The text's own scale (letters and button prompts, not the layout).
    text: f32,
    words: Words,
}

/// The look's own words in the language shown.
#[derive(Clone)]
struct Words {
    options: String,
    buttons: [(String, char); 5],
    reset_title: String,
    reset_text: String,
    yes: String,
    no: String,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Typography {
    Default,
    Russian,
    Chinese,
}

impl Typography {
    fn for_language(language: &str) -> Self {
        match language {
            "ru" => Self::Russian,
            tag if tag.starts_with("zh") => Self::Chinese,
            _ => Self::Default,
        }
    }

    fn heading(self, text: &str) -> String {
        match self {
            Self::Default => text.to_uppercase(),
            Self::Russian | Self::Chinese => text.to_owned(),
        }
    }

    fn font(self, (face, px, weight): Font) -> Font {
        match self {
            Self::Default => (face, px, weight),
            Self::Russian => (RUSSIAN_FACE, px, if face == BODY_FACE { weight } else { 600 }),
            Self::Chinese => (CHINESE_FACE, px, weight),
        }
    }
}

/// The sizes of the new look's text: kept value, message key, scale (as Darner's).
const TEXTS: [(&str, &str, f32); 4] =
    [("small", "look.text.small", 1.0), ("medium", "look.text.medium", 1.12), ("large", "look.text.large", 1.25), ("xlarge", "look.text.xlarge", 1.4)];

fn text_size(s: &State) -> (&'static str, &'static str, f32) {
    let kept = menu::value(s, "text");
    TEXTS.iter().copied().find(|t| Some(t.0) == kept.as_deref()).unwrap_or(TEXTS[0])
}

/// The text size kept in the menu's file, by its name (`small` when none).
pub(super) fn text_name(s: &State) -> &'static str {
    text_size(s).0
}

/// The names of the text sizes, the default first.
pub(super) fn text_names() -> Vec<&'static str> {
    TEXTS.iter().map(|t| t.0).collect()
}

fn heap_name(mb: Option<u32>) -> String {
    match mb {
        Some(mb) => format!("{mb} MiB"),
        None => format!("512 MiB ({})", t("look.heap.driver_default")),
    }
}

fn console_name(series_s: bool) -> &'static str {
    if series_s { "Xbox Series S" } else { "Xbox Series X" }
}

fn view(s: &mut State) -> View {
    let typography = Typography::for_language(larp_core::i18n::language());
    let tabs = tabs(s);
    let tab = s.menu.look.tab.min(tabs.len() - 1);
    let list = rows(&tabs[tab]);
    let at = s.menu.look.row.get(tab).copied().unwrap_or(0).min(list.len().saturating_sub(1));
    let style_words = [t("look.menu_style.new").to_owned(), t("look.menu_style.classic").to_owned()];
    let console_words = [console_name(false).to_owned(), console_name(true).to_owned()];
    let mut lines = Vec::new();
    let mut picked = 0;
    let mut n = 0;
    let mut pending_any = false;
    for section in &tabs[tab].sections {
        lines.push(if section.title.starts_with("bindings.scene.") {
            Line::Scene(typography.heading(t(section.title)))
        } else { Line::Heading(typography.heading(t(section.title))) });
        for item in &section.items {
            if n == at {
                picked = lines.len();
            }
            n += 1;
            lines.push(match *item {
                Item::Binding(i) => {
                    let row = &super::bindings::ROWS[i];
                    let changed = row.changed();
                    let capturing = menu::capturing_binding(s, i);
                    Line::Binding {
                        label: t(row.label).into(),
                        value: if capturing { String::new() } else { row.display() },
                        changed,
                        button: s.menu.look.binding_button.min(usize::from(changed)),
                        capturing,
                    }
                }
                Item::Style => Line::Row {
                    label: t("look.menu_style.label").to_owned(),
                    value: style_words[usize::from(menu::classic(s))].clone(),
                    values: style_words.to_vec(),
                    control: Control::Choice,
                    dim: false,
                    pending: false,
                },
                Item::Export => Line::Row {
                    label: t("look.share.export.label").to_owned(),
                    value: t("look.share.export.value").to_owned(),
                    values: vec![t("look.share.export.value").to_owned()],
                    control: Control::Choice,
                    dim: false,
                    pending: false,
                },
                Item::Import => Line::Row {
                    label: t("look.share.import.label").to_owned(),
                    value: t("look.share.import.value").to_owned(),
                    values: vec![t("look.share.import.value").to_owned()],
                    control: Control::Choice,
                    dim: false,
                    pending: false,
                },
                Item::Recommend => Line::Row {
                    label: t("recommend.row.label").to_owned(),
                    value: t("recommend.row.value").to_owned(),
                    values: vec![t("recommend.row.value").to_owned()],
                    control: Control::Choice,
                    dim: false,
                    pending: false,
                },
                Item::Restart => Line::Row {
                    label: t("look.restart.label").to_owned(),
                    value: t("look.restart.value").to_owned(),
                    values: vec![t("look.restart.value").to_owned()],
                    control: Control::Choice,
                    dim: false,
                    pending: false,
                },
                Item::KeyboardDriving => {
                    let on = mouse::keyboard_driving_wanted();
                    // (Never pending a restart: it applies at once, or this build does not have it.)
                    Line::Row {
                        label: t("controls.keyboard_driving.label").to_owned(),
                        value: t(if on { "menu.choice.on" } else { "menu.choice.off" }).to_owned(),
                        values: vec![t("menu.choice.off").to_owned(), t("menu.choice.on").to_owned()],
                        control: Control::Switch(on),
                        dim: false,
                        pending: false,
                    }
                }
                Item::Text => Line::Row {
                    label: t("look.text.label").to_owned(),
                    value: t(text_size(s).1).to_owned(),
                    values: TEXTS.iter().map(|x| t(x.1).to_owned()).collect(),
                    control: Control::Choice,
                    dim: false,
                    pending: false,
                },
                Item::Heap => {
                    let read = super::extra::heap();
                    let pending = super::extra::asked().is_some_and(|a| Some(Some(a)) != read);
                    pending_any |= pending;
                    let shown = super::extra::asked().map(Some).or(read);
                    Line::Row {
                        label: t("look.heap.label").to_owned(),
                        value: shown.map_or_else(|| t("look.heap.unknown").to_owned(), heap_name),
                        values: super::extra::HEAPS.iter().map(|&mb| heap_name(Some(mb))).collect(),
                        control: Control::Choice,
                        dim: read.is_none(),
                        pending,
                    }
                }
                Item::Start(i) => {
                    let o = &super::extra::STARTS[i];
                    let at = super::extra::selection(s, i);
                    let fixed = super::extra::fixed(i);
                    let values: Vec<String> = o.values.iter().map(|v| super::extra::name(v.1).to_owned()).collect();
                    let off_on = o.values.len() == 2 && o.values.iter().all(|v| v.1.starts_with("menu.choice.o"));
                    Line::Row {
                        label: t(&format!("look.start.{}.label", o.key)).to_owned(),
                        value: at.custom.map_or_else(|| values[at.index].clone(), |sens| sens.to_string()),
                        control: if off_on { Control::Switch(o.values[at.index].0 == "1") } else { Control::Choice },
                        values,
                        dim: fixed,
                        pending: false,
                    }
                }
                Item::See => Line::Row {
                    label: t("look.see.label").to_owned(),
                    value: format!("{} %", menu::see(s)),
                    values: menu::SEES.iter().map(|v| format!("{v} %")).collect(),
                    control: Control::Choice,
                    dim: false,
                    pending: false,
                },
                Item::Console => {
                    let chosen = menu::series_s(s);
                    let running = crate::console::current() == crate::console::Console::SeriesS;
                    let pending = !menu::console_fixed() && chosen != running;
                    pending_any |= pending;
                    Line::Row {
                        label: t("look.console.label").to_owned(),
                        value: console_words[usize::from(chosen)].clone(),
                        values: console_words.to_vec(),
                        control: Control::Choice,
                        dim: menu::console_fixed(),
                        pending,
                    }
                }
                Item::Opt(o) => {
                    let opt = &s.opts[o];
                    let label = menu::setting_label(opt.def).to_owned();
                    match &opt.env {
                        Some((text, _)) => Line::Row {
                            label,
                            value: text.clone(),
                            values: vec![text.clone()],
                            control: Control::Choice,
                            dim: true,
                            pending: false,
                        },
                        None => {
                            let values: Vec<String> = std::iter::once(opt.display_text(None))
                                .chain((0..opt.def.choices.len()).map(|i| opt.display_text(Some(i))))
                                .collect();
                            let texts: Vec<&str> = opt.def.choices.iter().map(|c| c.text).collect();
                            let control = match opt.wanted {
                                Some(i) if texts == ["off", "on"] => Control::Switch(i == 1),
                                _ => Control::Choice,
                            };
                            let pending = opt.wanted != opt.running && matches!(opt.when(s.live), When::Start(_));
                            pending_any |= pending;
                            let values: Vec<String> = values.into_iter().enumerate().map(|(j, v)| with_size(s, opt, j.checked_sub(1), v)).collect();
                            let value = with_size(s, opt, opt.wanted, opt.display_text(opt.wanted));
                            Line::Row { label, value, values, control, dim: unused(s, opt), pending }
                        }
                    }
                }
            });
        }
    }
    let (help_title, help_text, options, mut notes) = match list.get(at) {
        Some(&Item::Binding(i)) => {
            let row = &super::bindings::ROWS[i];
            let mut notes = vec![
                format!("\t{}", t("bindings.help.navigate")),
                format!("\t{}", t("bindings.help.change")),
                format!("\t{}", t("bindings.help.restore")),
                format!("\t{}", t("bindings.help.cancel")),
            ];
            if row.double_tap { notes.push(format!("\t{}", t("bindings.help.sprint"))); }
            if menu::capturing_binding(s, i) { notes.insert(0, t("bindings.listening").into()); }
            (t(row.label).into(), format!("{} / {}", t(row.scene), t(row.category)), Vec::new(), notes)
        }
        Some(Item::Style) => (
            t("look.menu_style.label").to_owned(),
            t("look.menu_style.about").to_owned(),
            vec![(style_words[0].clone(), !menu::classic(s)), (style_words[1].clone(), menu::classic(s))],
            Vec::new(),
        ),
        Some(Item::Export) => (
            t("look.share.export.label").to_owned(),
            larp_core::i18n::format("look.share.export.about", &[&super::share::FILE_NAME]),
            Vec::new(),
            vec![t("look.share.effect").to_owned()],
        ),
        Some(Item::Import) => (
            t("look.share.import.label").to_owned(),
            t("look.share.import.about").to_owned(),
            Vec::new(),
            vec![t("look.share.effect").to_owned()],
        ),
        Some(Item::Recommend) => (
            t("recommend.row.label").to_owned(),
            t("recommend.row.about").to_owned(),
            Vec::new(),
            Vec::new(),
        ),
        Some(Item::Restart) => (
            t("look.restart.label").to_owned(),
            t("look.restart.about").to_owned(),
            Vec::new(),
            Vec::new(),
        ),
        Some(Item::KeyboardDriving) => (
            t("controls.keyboard_driving.label").to_owned(),
            t("controls.about.keyboard_driving").to_owned(),
            vec![
                (t("menu.choice.off").to_owned(), !mouse::keyboard_driving_wanted()),
                (t("menu.choice.on").to_owned(), mouse::keyboard_driving_wanted()),
            ],
            Vec::new(),
        ),
        Some(Item::Text) => (
            t("look.text.label").to_owned(),
            t("look.text.about").to_owned(),
            TEXTS.iter().map(|x| (t(x.1).to_owned(), x.0 == text_size(s).0)).collect(),
            Vec::new(),
        ),
        Some(Item::Heap) => {
            let read = super::extra::heap();
            let mut notes = vec![t("look.heap.admin").to_owned()];
            if read.is_none() {
                notes.push(t("look.heap.unknown").to_owned());
            }
            match super::extra::heap_target() {
                Some(super::extra::HeapTarget::Existing(name)) => {
                    notes.push(larp_core::i18n::format("look.heap.existing_profile", &[&name]));
                }
                Some(super::extra::HeapTarget::ByPath) => notes.push(t("look.heap.by_path").to_owned()),
                Some(super::extra::HeapTarget::Ours) | None => {}
            }
            if let Some(a) = super::extra::heap_set() {
                notes.push(format!("\t{}", larp_core::i18n::format("look.heap.asked", &[&heap_name(Some(a))])));
            }
            match super::extra::heap_failure() {
                Some(super::extra::HeapFailure::ExistingProfile) => notes.push(t("look.heap.failed_existing").to_owned()),
                Some(super::extra::HeapFailure::Exit(code)) => {
                    notes.push(larp_core::i18n::format("look.heap.failed", &[&code]));
                }
                None => {}
            }
            (
                t("look.heap.label").to_owned(),
                t("look.heap.about").to_owned(),
                super::extra::HEAPS.iter().map(|&mb| (heap_name(Some(mb)), read == Some(Some(mb)))).collect(),
                notes,
            )
        }
        Some(&Item::Start(i)) => {
            let o = &super::extra::STARTS[i];
            let at = super::extra::selection(s, i);
            let mut notes = if super::extra::live_now(o) {
                Vec::new()
            } else {
                vec![t("look.console.next").to_owned()]
            };
            if super::extra::fixed(i) {
                notes.push(larp_core::i18n::format("look.start.fixed_by", &[&o.first.unwrap_or("")]));
            }
            (
                t(&format!("look.start.{}.label", o.key)).to_owned(),
                t(&format!("look.start.{}.about", o.key)).to_owned(),
                o.values.iter().enumerate().map(|(j, v)| (super::extra::name(v.1).to_owned(), at.selected(j))).collect(),
                notes,
            )
        }
        Some(Item::See) => (
            t("look.see.label").to_owned(),
            t("look.see.about").to_owned(),
            menu::SEES.iter().map(|&v| (format!("{v} %"), v == menu::see(s))).collect(),
            Vec::new(),
        ),
        Some(Item::Console) => {
            let chosen = menu::series_s(s);
            let running = crate::console::current() == crate::console::Console::SeriesS;
            let mut notes = vec![t("look.console.next").to_owned()];
            if menu::console_fixed() {
                notes.push(t("look.console.cli").to_owned());
            }
            notes.push(format!("\t{}", larp_core::i18n::format("menu.status.this_run", &[&console_name(running)])));
            (
                t("look.console.label").to_owned(),
                t("look.console.about").to_owned(),
                vec![(console_words[0].clone(), !chosen), (console_words[1].clone(), chosen)],
                notes,
            )
        }
        Some(&Item::Opt(o)) => {
            let opt = &s.opts[o];
            // The default named for whose it is: the game's or the layer's.
            let layer = opt.def.target.layer_default().is_some();
            let short = larp_core::i18n::text(if layer { "menu.value.default" } else { "menu.value.title" });
            let shown = opt.display_text(None);
            let whose = t(if layer { "look.default.layer_name" } else { "look.default.title_name" });
            // "Default (Larp): DLSS ...", the value known after a colon.
            let detail = shown.strip_prefix(short).map(str::trim).and_then(|d| d.strip_prefix('(')).and_then(|d| d.strip_suffix(')'));
            let default_text = match detail {
                Some(d) if !d.is_empty() => format!("{whose}: {d}"),
                _ => whose.to_owned(),
            };
            let mut options = vec![(with_size(s, opt, None, default_text), opt.wanted.is_none())];
            options.extend((0..opt.def.choices.len()).map(|i| (with_size(s, opt, Some(i), opt.display_text(Some(i))), opt.wanted == Some(i))));
            let mut notes = Vec::new();
            if matches!(opt.def.key, "scaling_mode" | "upscaler_mode") {
                let (w, h) = output_size(s);
                notes.push(larp_core::i18n::format("look.res.output", &[&format!("{w} × {h}")]));
                if unused(s, opt) {
                    notes.push(t(if opt.def.key == "scaling_mode" { "look.res.unused_upscaler" } else { "look.res.needs_upscaler" }).to_owned());
                }
            }
            match (&opt.env, opt.def.env) {
                (Some((text, _)), Some(var)) => notes.push(larp_core::i18n::format("menu.effect.env", &[&var, text])),
                _ => {
                    let when = opt.when(s.live);
                    let soon = matches!(when, When::Now | When::Reset);
                    let running = if opt.wanted != opt.running && !soon {
                        larp_core::i18n::format("menu.status.this_run", &[&opt.display_text(opt.running)])
                    } else {
                        super::ours_status(opt.def.target)
                    };
                    // A line after a tab: plain help under the pink note, in white.
                    notes.push(format!("{}\t{running}", super::file::when_localized(when)));
                }
            }
            if opt.env.is_none() {
                // What the first value, the default, is.
                let key = if opt.def.target.layer_default().is_some() { "look.default.layer" } else { "look.default.title" };
                notes.push(format!("	{}", t(key)));
            }
            if s.manager.is_none() && opt.def.target.in_block() {
                notes.push(t("menu.status.no_hooks").to_owned());
            }
            (menu::setting_label(opt.def).to_owned(), menu::setting_about(opt.def).to_owned(), options, notes)
        }
        None => (String::new(), String::new(), Vec::new(), Vec::new()),
    };
    if tabs[tab].sections.iter().any(|s| s.title == "look.section.untested") {
        notes.push(format!("\t{}", t("menu.page_about.untested")));
    }
    let foot_note = match &s.menu.note {
        Some(note) => Some(note.clone()),
        None if pending_any => Some(t("look.pending_restart").to_owned()),
        None => None,
    };
    s.menu.look.scroll.resize(tabs.len(), 0.0);
    let layout = ListLayout::new(&lines, picked, s.menu.look.scroll[tab]);
    s.menu.look.scroll[tab] = layout.scroll;
    View {
        bindings: tabs[tab].name == "bindings.tab",
        typography,
        title: t("look.title").to_owned(),
        playtime: menu::playtime_line(s),
        tabs: tabs.iter().map(|t_| typography.heading(t(t_.name))).collect(),
        tab,
        lines,
        layout,
        picked,
        help_title: typography.heading(&help_title),
        help_text,
        options,
        choosing: s.menu.look.choosing,
        notes,
        foot_note,
        pad: s.menu.look.pad,
        ask_reset: s.menu.look.ask_reset,
        see: menu::see(s),
        text: text_size(s).2,
        words: Words {
            options: t("look.options").to_owned(),
            buttons: [
                (typography.heading(t(if tabs[tab].name == "bindings.tab" { "bindings.foot.rows" } else { "look.foot.reset_all" })), if tabs[tab].name == "bindings.tab" { 'U' } else { 'Y' }),
                (typography.heading(t(if tabs[tab].name == "bindings.tab" { "bindings.foot.buttons" } else { "look.foot.reset_default" })), if tabs[tab].name == "bindings.tab" { 'L' } else { 'X' }),
                (typography.heading(t("look.foot.switch_tab")), 'T'),
                (typography.heading(t("look.foot.select")), 'A'),
                (typography.heading(t("look.foot.back")), 'B'),
            ],
            reset_title: typography.heading(t("look.reset.title")),
            reset_text: t("look.reset.text").to_owned(),
            yes: typography.heading(t("look.reset.yes")),
            no: typography.heading(t("look.reset.no")),
        },
    }
}

fn opt_of<'a>(s: &'a State, key: &str) -> Option<&'a super::Opt> {
    s.opts.iter().find(|o| o.def.key == key)
}

/// The value an option has in the file (the environment's first), if any.
fn value_of(opt: &super::Opt) -> Option<f64> {
    match &opt.env {
        Some((_, v)) => Some(*v),
        None => opt.wanted.map(|i| opt.def.choices[i].value),
    }
}

/// The output size chosen (at the next start), else the console's default.
fn output_size(s: &State) -> (u32, u32) {
    match opt_of(s, "resolution").and_then(value_of) {
        Some(v) => larp_game::settings::size_of(v),
        None if crate::console::current() == crate::console::Console::SeriesS => (1920, 1080),
        None => (3840, 2160),
    }
}

/// Whether DLSS or FSR upscales (the default is the layer's DLSS or FSR).
fn upscaler_on(s: &State) -> bool {
    opt_of(s, "upscaler").and_then(value_of).is_none_or(|v| v != 0.0)
}

/// Whether the option does nothing as the others stand.
fn unused(s: &State, opt: &super::Opt) -> bool {
    match opt.def.key {
        "scaling_mode" => upscaler_on(s),
        "upscaler_mode" => !upscaler_on(s),
        _ => false,
    }
}

/// The render size of a value of the render scale or of the upscaler's mode,
/// after its name: "2/3 · 1280 × 720".
fn with_size(s: &State, opt: &super::Opt, pick: Option<usize>, text: String) -> String {
    let (w, h) = output_size(s);
    let size = match opt.def.key {
        "scaling_mode" => {
            let i = match pick {
                Some(i) => Some(i),
                None => opt.title_in_effect().map(|v| v as usize),
            };
            i.and_then(|i| opt.def.choices.get(i)).and_then(|c| {
                let (a, b) = c.text.split_once('/')?;
                let (a, b): (f64, f64) = (a.parse().ok()?, b.parse().ok()?);
                Some(((w as f64 * a / b).round() as u32, (h as f64 * a / b).round() as u32))
            })
        }
        "upscaler_mode" => {
            let r = match &opt.env {
                Some((_, v)) => *v,
                None => pick.map_or(0.5, |i| opt.def.choices[i].value),
            };
            Some(upscaler_size((w, h), r))
        }
        _ => None,
    };
    match size {
        Some((a, b)) => format!("{text} · {a} × {b}"),
        None => text,
    }
}

/// The render size the upscaler is given for an output of `output` at `r`, as
/// the menu shows it: [`larp_core::upscale::render_size`], the output size at
/// native, else on the title's grid and never past the output. The nearest
/// grid line can be past it, and the menu must not show more than the
/// upscaler gets.
fn upscaler_size(output: (u32, u32), r: f64) -> (u32, u32) {
    let (w, h) = larp_core::upscale::render_size(output.0 as i32, output.1 as i32, r);
    (w as u32, h as u32)
}

/// Shows the menu as it stands in the new look, from the next present on.
/// False if it cannot be (the caller shows the classic panel).
pub(super) fn show(s: &mut State) -> bool {
    if s.opts.is_empty() {
        return false;
    }
    let v = view(s);
    // A first painting here, small, tells whether GDI paints at all.
    if paint(&v, 320, 180).is_none() {
        return false;
    }
    larp_gpu::overlay::show_painted(Arc::new(move |w, h| paint(&v, w, h)));
    true
}

// ---------------------------------------------------------------- painting

type Rgb = (u8, u8, u8);

const PLUM_TL: Rgb = (0x5A, 0x2E, 0x63);
const PLUM_BL: Rgb = (0x45, 0x24, 0x56);
const PLUM_TR: Rgb = (0x92, 0x4D, 0x8A);
const PLUM_BR: Rgb = (0x5B, 0x25, 0x65);
const WHITE: Rgb = (0xFF, 0xFF, 0xFF);
const IVORY: Rgb = (0xFB, 0xF3, 0xED);
const LILAC: Rgb = (0xD5, 0xA2, 0xD4);
const INK: Rgb = (0x24, 0x00, 0x38);
const PINK: Rgb = (0xFD, 0x74, 0xAF);
const DIM: Rgb = (0xB8, 0x9C, 0xC0);

const TITLE_FACE: &str = "Bahnschrift SemiBold Condensed";
const HEAD_FACE: &str = "Bahnschrift SemiBold Condensed";
const BODY_FACE: &str = "Verdana";
const RUSSIAN_FACE: &str = "Segoe UI";
const CHINESE_FACE: &str = "Microsoft YaHei UI";

#[repr(C)]
struct BitmapInfoHeader {
    size: u32,
    width: i32,
    height: i32,
    planes: u16,
    bit_count: u16,
    compression: u32,
    size_image: u32,
    x_pels_per_meter: i32,
    y_pels_per_meter: i32,
    clr_used: u32,
    clr_important: u32,
}

#[repr(C)]
struct BitmapInfo {
    header: BitmapInfoHeader,
    colors: [u32; 1],
}

#[repr(C)]
struct GdiSize {
    cx: i32,
    cy: i32,
}

#[link(name = "gdi32")]
unsafe extern "system" {
    fn CreateCompatibleDC(hdc: *mut c_void) -> *mut c_void;
    fn DeleteDC(hdc: *mut c_void) -> i32;
    fn CreateDIBSection(
        hdc: *mut c_void,
        info: *const BitmapInfo,
        usage: u32,
        bits: *mut *mut c_void,
        section: *mut c_void,
        offset: u32,
    ) -> *mut c_void;
    fn SelectObject(hdc: *mut c_void, object: *mut c_void) -> *mut c_void;
    fn DeleteObject(object: *mut c_void) -> i32;
    #[allow(clippy::too_many_arguments)]
    fn CreateFontW(
        height: i32,
        width: i32,
        escapement: i32,
        orientation: i32,
        weight: i32,
        italic: u32,
        underline: u32,
        strikeout: u32,
        charset: u32,
        out_precision: u32,
        clip_precision: u32,
        quality: u32,
        pitch_and_family: u32,
        face: *const u16,
    ) -> *mut c_void;
    fn SetBkMode(hdc: *mut c_void, mode: i32) -> i32;
    fn SetTextColor(hdc: *mut c_void, color: u32) -> u32;
    fn TextOutW(hdc: *mut c_void, x: i32, y: i32, text: *const u16, count: i32) -> i32;
    fn GetTextExtentPoint32W(hdc: *mut c_void, text: *const u16, count: i32, size: *mut GdiSize) -> i32;
    fn GdiFlush() -> i32;
}

const TRANSPARENT: i32 = 1;
const ANTIALIASED_QUALITY: u32 = 4;
const DEFAULT_CHARSET: u32 = 1;

type Font = (&'static str, u32, i32);

/// A DIB section to paint on: shapes into its pixels, text with GDI as it
/// comes (GDI leaves the alpha byte of the pixels it touched at 0, which
/// [`Canvas::finish`] makes solid).
struct Canvas {
    dc: *mut c_void,
    bitmap: *mut c_void,
    old: *mut c_void,
    bits: *mut u8,
    w: i32,
    h: i32,
    fonts: HashMap<Font, *mut c_void>,
    typography: Typography,
}

impl Canvas {
    fn new(w: u32, h: u32, typography: Typography) -> Option<Canvas> {
        let info = BitmapInfo {
            header: BitmapInfoHeader {
                size: size_of::<BitmapInfoHeader>() as u32,
                width: w as i32,
                height: -(h as i32),
                planes: 1,
                bit_count: 32,
                compression: 0,
                size_image: 0,
                x_pels_per_meter: 0,
                y_pels_per_meter: 0,
                clr_used: 0,
                clr_important: 0,
            },
            colors: [0],
        };
        // SAFETY: a DC and a DIB section of our own, released in `drop`.
        unsafe {
            let dc = CreateCompatibleDC(std::ptr::null_mut());
            if dc.is_null() {
                return None;
            }
            let mut bits: *mut c_void = std::ptr::null_mut();
            let bitmap = CreateDIBSection(dc, &info, 0, &mut bits, std::ptr::null_mut(), 0);
            if bitmap.is_null() || bits.is_null() {
                DeleteDC(dc);
                return None;
            }
            let old = SelectObject(dc, bitmap);
            SetBkMode(dc, TRANSPARENT);
            Some(Canvas { dc, bitmap, old, bits: bits.cast(), w: w as i32, h: h as i32, fonts: HashMap::new(), typography })
        }
    }

    fn px(&mut self) -> &mut [u8] {
        // SAFETY: the DIB section's pixels, 4 bytes each, ours while the canvas lives; GDI's
        // drawing so far is finished first.
        unsafe {
            GdiFlush();
            std::slice::from_raw_parts_mut(self.bits, (self.w * self.h * 4) as usize)
        }
    }

    fn font(&mut self, font: Font) -> *mut c_void {
        let (face, px, weight) = self.typography.font(font);
        *self.fonts.entry((face, px, weight)).or_insert_with(|| {
            let name: Vec<u16> = face.encode_utf16().chain([0]).collect();
            // SAFETY: a font of our own, deleted in `drop`.
            unsafe { CreateFontW(-(px as i32), 0, 0, 0, weight, 0, 0, 0, DEFAULT_CHARSET, 0, 0, ANTIALIASED_QUALITY, 0, name.as_ptr()) }
        })
    }

    fn width(&mut self, text: &str, font: Font) -> f32 {
        let f = self.font(font);
        let wide: Vec<u16> = text.encode_utf16().collect();
        let mut size = GdiSize { cx: 0, cy: 0 };
        // SAFETY: our DC and font; the text and size are ours.
        unsafe {
            SelectObject(self.dc, f);
            GetTextExtentPoint32W(self.dc, wide.as_ptr(), wide.len() as i32, &mut size);
        }
        size.cx as f32
    }

    /// Text at `x` with its middle at `mid`.
    fn text(&mut self, x: f32, mid: f32, text: &str, font: Font, (r, g, b): Rgb) {
        let f = self.font(font);
        let wide: Vec<u16> = text.encode_utf16().collect();
        let top = mid - font.1 as f32 * if font.0 == BODY_FACE { 0.70 } else { 0.62 };
        // SAFETY: our DC and font; the text is ours.
        unsafe {
            SelectObject(self.dc, f);
            SetTextColor(self.dc, u32::from(r) | u32::from(g) << 8 | u32::from(b) << 16);
            TextOutW(self.dc, x.round() as i32, top.round() as i32, wide.as_ptr(), wide.len() as i32);
        }
    }

    fn text_right(&mut self, right: f32, mid: f32, text: &str, font: Font, rgb: Rgb) {
        let w = self.width(text, font);
        self.text(right - w, mid, text, font, rgb);
    }

    /// `text` cut with "…" to fit `room`.
    fn fitted(&mut self, text: &str, font: Font, room: f32) -> String {
        if self.width(text, font) <= room {
            return text.to_owned();
        }
        let chars: Vec<char> = text.chars().collect();
        for n in (0..chars.len()).rev() {
            let cut = chars[..n].iter().collect::<String>().trim_end().to_owned() + "…";
            if self.width(&cut, font) <= room {
                return cut;
            }
        }
        String::new()
    }

    /// `text` broken into lines no wider than `room`.
    fn wrap(&mut self, text: &str, font: Font, room: f32) -> Vec<String> {
        let mut lines = Vec::new();
        let mut line = String::new();
        let cjk = text.chars().any(|c| larp_core::i18n::char_width(c) > 1);
        let pieces: Vec<String> =
            if cjk { text.chars().map(String::from).collect() } else { text.split_whitespace().map(|w| format!("{w} ")).collect() };
        for p in pieces {
            let next = format!("{line}{p}");
            if !line.is_empty() && self.width(next.trim_end(), font) > room {
                lines.push(line.trim_end().to_owned());
                line = p;
            } else {
                line = next;
            }
        }
        if !line.trim().is_empty() {
            lines.push(line.trim_end().to_owned());
        }
        lines
    }

    /// `rgb` over pixel `(x, y)` by `a`; `solid`: the pixel becomes as solid as that much of it.
    fn put(px: &mut [u8], w: i32, h: i32, x: i32, y: i32, (r, g, b): Rgb, a: f32, solid: bool) {
        if x < 0 || y < 0 || x >= w || y >= h || a <= 0.0 {
            return;
        }
        let a = a.min(1.0);
        let i = (y * w + x) as usize * 4;
        let p = &mut px[i..i + 4];
        if a == 1.0 {
            // What the mixing below gives at 1, without it.
            Self::fill(p, (r, g, b), solid);
            return;
        }
        p[0] = mix(p[0], b, a);
        p[1] = mix(p[1], g, a);
        p[2] = mix(p[2], r, a);
        if solid {
            let old = if p[3] == 0 { 255.0 } else { f32::from(p[3]) };
            p[3] = (old + (255.0 - old) * a).round().clamp(1.0, 255.0) as u8;
        }
    }

    /// The pixels of `px` (4 bytes each) become `rgb`, and solid with `solid`: what
    /// [`Canvas::put`] makes of a pixel covered wholly by an opaque colour.
    fn fill(px: &mut [u8], (r, g, b): Rgb, solid: bool) {
        for p in px.chunks_exact_mut(4) {
            p[..3].copy_from_slice(&[b, g, r]);
            if solid {
                p[3] = 255;
            }
        }
    }

    fn rect(&mut self, x0: f32, y0: f32, x1: f32, y1: f32, rgb: Rgb, a: f32, solid: bool) {
        let (w, h) = (self.w, self.h);
        let px = self.px();
        let (left, right) = ((x0.floor() as i32).max(0), (x1.ceil() as i32).min(w));
        // The columns each row covers wholly (`cx` 1 below).
        let (inner_left, inner_right) = ((x0.ceil() as i32).max(left), (x1.floor() as i32).min(right));
        for y in (y0.floor() as i32).max(0)..(y1.ceil() as i32).min(h) {
            let cy = (y1.min(y as f32 + 1.0) - y0.max(y as f32)).clamp(0.0, 1.0);
            let mut x = left;
            while x < right {
                if x == inner_left && inner_left < inner_right && a * cy >= 1.0 {
                    // Wholly covered by an opaque colour: filled at once (#5116; the
                    // reset question covers the screen so).
                    let at = (y * w) as usize * 4;
                    Self::fill(&mut px[at + inner_left as usize * 4..at + inner_right as usize * 4], rgb, solid);
                    x = inner_right;
                    continue;
                }
                let cx = (x1.min(x as f32 + 1.0) - x0.max(x as f32)).clamp(0.0, 1.0);
                Self::put(px, w, h, x, y, rgb, a * cx * cy, solid);
                x += 1;
            }
        }
    }

    fn gradient(&mut self, x0: f32, y0: f32, x1: f32, y1: f32, left: Rgb, right: Rgb) {
        let (w, h) = (self.w, self.h);
        let px = self.px();
        let span = (x1 - x0).max(1.0);
        for x in (x0.floor() as i32).max(0)..(x1.ceil() as i32).min(w) {
            let t = ((x as f32 + 0.5 - x0) / span).clamp(0.0, 1.0);
            let cx = (x1.min(x as f32 + 1.0) - x0.max(x as f32)).clamp(0.0, 1.0);
            let c = mix_rgb(left, right, t);
            for y in (y0.floor() as i32).max(0)..(y1.ceil() as i32).min(h) {
                let cy = (y1.min(y as f32 + 1.0) - y0.max(y as f32)).clamp(0.0, 1.0);
                Self::put(px, w, h, x, y, c, cx * cy, true);
            }
        }
    }

    fn outline(&mut self, x0: f32, y0: f32, x1: f32, y1: f32, t: f32, rgb: Rgb, a: f32) {
        self.rect(x0, y0, x1, y0 + t, rgb, a, true);
        self.rect(x0, y1 - t, x1, y1, rgb, a, true);
        self.rect(x0, y0 + t, x0 + t, y1 - t, rgb, a, true);
        self.rect(x1 - t, y0 + t, x1, y1 - t, rgb, a, true);
    }

    /// A shape by its signed distance (negative inside) over its box, smoothed at the edge.
    fn shape(&mut self, (x0, y0, x1, y1): (f32, f32, f32, f32), rgb: Rgb, a: f32, solid: bool, d: impl Fn(f32, f32) -> f32) {
        let (w, h) = (self.w, self.h);
        let px = self.px();
        for y in (y0.floor() as i32 - 1).max(0)..(y1.ceil() as i32 + 1).min(h) {
            for x in (x0.floor() as i32 - 1).max(0)..(x1.ceil() as i32 + 1).min(w) {
                let cover = (0.5 - d(x as f32 + 0.5, y as f32 + 0.5)).clamp(0.0, 1.0);
                if cover > 0.0 {
                    Self::put(px, w, h, x, y, rgb, a * cover, solid);
                }
            }
        }
    }

    fn capsule(&mut self, x: f32, y: f32, w: f32, h: f32, rgb: Rgb) {
        let r = h / 2.0;
        let (ax, bx, cy) = (x + r, x + w - r, y + r);
        self.shape((x, y, x + w, y + h), rgb, 1.0, true, |px, py| {
            let qx = px.clamp(ax, bx);
            ((px - qx).powi(2) + (py - cy).powi(2)).sqrt() - r
        });
    }

    fn disc(&mut self, cx: f32, cy: f32, r: f32, rgb: Rgb) {
        self.shape((cx - r, cy - r, cx + r, cy + r), rgb, 1.0, true, |px, py| ((px - cx).powi(2) + (py - cy).powi(2)).sqrt() - r);
    }

    fn ring(&mut self, cx: f32, cy: f32, r: f32, t: f32, rgb: Rgb) {
        self.shape((cx - r - t, cy - r - t, cx + r + t, cy + r + t), rgb, 1.0, true, |px, py| {
            (((px - cx).powi(2) + (py - cy).powi(2)).sqrt() - r).abs() - t / 2.0
        });
    }

    fn wrench(&mut self, cx: f32, cy: f32, size: f32) {
        static POINTS: std::sync::LazyLock<Vec<(f32, f32)>> = std::sync::LazyLock::new(|| {
            include_str!("wrench.svg").split_once("points=\"").expect("wrench points").1.split('"').next().expect("wrench polygon")
                .split_whitespace().map(|point| {
                    let (x, y) = point.split_once(',').expect("wrench coordinate");
                    (x.parse().expect("wrench x"), y.parse().expect("wrench y"))
                }).collect()
        });
        let scale = size / 24.0;
        self.shape((cx - size / 2.0, cy - size / 2.0, cx + size / 2.0, cy + size / 2.0), WHITE, 1.0, true, |x, y| {
            let (x, y) = ((x - cx) / scale + 12.0, (y - cy) / scale + 12.0);
            let mut inside = false;
            let mut distance = f32::MAX;
            for i in 0..POINTS.len() {
                let (ax, ay) = POINTS[i];
                let (bx, by) = POINTS[(i + 1) % POINTS.len()];
                if (ay > y) != (by > y) && x < (bx - ax) * (y - ay) / (by - ay) + ax { inside = !inside; }
                let (dx, dy) = (bx - ax, by - ay);
                let t = (((x - ax) * dx + (y - ay) * dy) / (dx * dx + dy * dy)).clamp(0.0, 1.0);
                distance = distance.min(((x - ax - t * dx).powi(2) + (y - ay - t * dy).powi(2)).sqrt());
            }
            distance * scale * if inside { -1.0 } else { 1.0 }
        });
    }

    fn line(&mut self, (ax, ay): (f32, f32), (bx, by): (f32, f32), t: f32, rgb: Rgb) {
        let (dx, dy) = (bx - ax, by - ay);
        let len2 = (dx * dx + dy * dy).max(1e-6);
        let r = t / 2.0;
        let b = (ax.min(bx) - r, ay.min(by) - r, ax.max(bx) + r, ay.max(by) + r);
        self.shape(b, rgb, 1.0, true, |px, py| {
            let s = (((px - ax) * dx + (py - ay) * dy) / len2).clamp(0.0, 1.0);
            ((px - ax - s * dx).powi(2) + (py - ay - s * dy).powi(2)).sqrt() - r
        });
    }

    /// A chevron pointing left or right, its middle at `(x, y)`, `h` high.
    fn chevron(&mut self, x: f32, y: f32, h: f32, right: bool, rgb: Rgb) {
        let w = h * 0.45 * if right { 1.0 } else { -1.0 };
        let t = (h * 0.13).max(1.4);
        self.line((x - w / 2.0, y - h / 2.0), (x + w / 2.0, y), t, rgb);
        self.line((x + w / 2.0, y), (x - w / 2.0, y + h / 2.0), t, rgb);
    }

    /// The picture as RGBA: GDI's letters (alpha left at 0) made solid.
    fn finish(mut self) -> Vec<[u8; 4]> {
        to_rgba(self.px())
    }
}

/// BGRA pixels to RGBA, an alpha GDI left at 0 made 255 ([`Canvas::finish`]): a word at a
/// time, with no branch, so the compiler does several at once (#5116: at 4K this was a fifth
/// of the painting). Pixels that do not start on a word (never a DIB section's, which start on
/// a page) take the same conversion from their bytes.
fn to_rgba(px: &[u8]) -> Vec<[u8; 4]> {
    fn rgba(bgra: u32) -> [u8; 4] {
        let rgba = (bgra & 0xFF00_FF00) | (bgra >> 16 & 0xFF) | (bgra & 0xFF) << 16;
        (rgba | (u32::from(rgba >> 24 == 0) * 0xFF00_0000)).to_le_bytes()
    }
    // SAFETY: `align_to` is an unsafe fn; any 4 initialised bytes are a valid `u32`.
    let (head, words, tail) = unsafe { px.align_to::<u32>() };
    if head.is_empty() && tail.is_empty() {
        words.iter().map(|&w| rgba(u32::from_le(w))).collect()
    } else {
        px.chunks_exact(4).map(|p| rgba(u32::from_le_bytes([p[0], p[1], p[2], p[3]]))).collect()
    }
}

impl Drop for Canvas {
    fn drop(&mut self) {
        // SAFETY: objects created by `new` and `font`, deselected before deletion.
        unsafe {
            SelectObject(self.dc, self.old);
            for &f in self.fonts.values() {
                DeleteObject(f);
            }
            DeleteObject(self.bitmap);
            DeleteDC(self.dc);
        }
    }
}

fn mix(a: u8, b: u8, t: f32) -> u8 {
    (f32::from(a) + (f32::from(b) - f32::from(a)) * t).round().clamp(0.0, 255.0) as u8
}

fn mix_rgb(a: Rgb, b: Rgb, t: f32) -> Rgb {
    (mix(a.0, b.0, t), mix(a.1, b.1, t), mix(a.2, b.2, t))
}

/// The reference's measures scaled into the picture: `k` reference pixels to one, and the
/// 16:9 area's corner.
#[derive(Clone, Copy)]
struct Geo {
    k: f32,
    ox: f32,
    oy: f32,
    /// The text's own scale ([`TEXTS`]).
    text: f32,
}

impl Geo {
    fn x(&self, v: f32) -> f32 {
        self.ox + v * self.k
    }
    fn y(&self, v: f32) -> f32 {
        self.oy + v * self.k
    }
    fn s(&self, v: f32) -> f32 {
        v * self.k
    }
    fn px(&self, v: f32) -> u32 {
        (v * self.k * self.text).round().max(8.0) as u32
    }
}

/// A row's control at the right of the list, its middle at `mid`.
#[allow(clippy::too_many_arguments)]
fn draw_control(
    c: &mut Canvas,
    geo: Geo,
    control: Control,
    value: &str,
    values: &[String],
    mid: f32,
    arrow_right: f32,
    picked: bool,
    dim: bool,
    font: Font,
    label_end: f32,
    yes_no: (&str, &str),
) {
    let ink = if picked { INK } else if dim { DIM } else { WHITE };
    let chevron_h = geo.s(17.0);
    match control {
        Control::Switch(on) => {
            // The word, then the switch at the right.
            let (x, wd, ht) = (geo.x(875.0), geo.s(61.0), geo.s(28.0));
            let track = if on { PINK } else if picked { (0xB9, 0xA6, 0xBE) } else { (0x8F, 0x7B, 0x96) };
            c.capsule(x, mid - ht / 2.0, wd, ht, track);
            let r = ht / 2.0 - geo.s(3.0);
            let cx = if on { x + wd - ht / 2.0 } else { x + ht / 2.0 };
            c.disc(cx, mid, r, IVORY);
            c.text_right(geo.x(855.0), mid, if on { yes_no.0 } else { yes_no.1 }, font, ink);
        }
        Control::Choice => {
            // As Darner's: the value, its place in the list ("1 / 4"), then both arrows at the right.
            let left = geo.x(arrow_right - 36.0);
            let right = geo.x(arrow_right);
            let at = values.iter().position(|v| v == value);
            let mut end = geo.x(855.0);
            if let (Some(i), true) = (at, values.len() > 1) {
                let count = format!("{}  /  {}", i + 1, values.len());
                c.text_right(end, mid, &count, font, ink);
                end -= c.width(&count, font) + geo.s(26.0);
            }
            let room = (end - label_end - geo.s(40.0)).max(geo.s(200.0));
            let shown = c.fitted(value, font, room);
            c.text_right(end, mid, &shown, font, ink);
            if values.len() > 1 {
                c.chevron(left, mid, chevron_h, false, ink);
                c.chevron(right, mid, chevron_h, true, ink);
            }
        }
    }
}

/// A button's word and its key at the foot, ending at `right`. Where it begins.
#[allow(clippy::too_many_arguments)]
fn foot_button(c: &mut Canvas, geo: Geo, right: f32, mid: f32, word: &str, key: char, pad: bool, px: u32) -> f32 {
    let r = geo.s(17.0) * geo.text;
    let gap = geo.s(14.0) * geo.text;
    let key_font = (HEAD_FACE, geo.px(19.0), 400);
    let boxed = |c: &mut Canvas, k: &str| {
        let kw = c.width(k, key_font);
        let key_w = kw + geo.s(22.0);
        c.outline(right - key_w, mid - r, right, mid + r, geo.s(2.0).max(1.0), WHITE, 1.0);
        c.text(right - key_w + geo.s(11.0), mid, k, key_font, WHITE);
        key_w
    };
    let key_w = if key == 'U' {
        boxed(c, if pad { "D-PAD" } else { "UP / DOWN" })
    } else if key == 'L' {
        boxed(c, if pad { "D-PAD" } else { "LEFT / RIGHT" })
    } else if key == 'T' {
        boxed(c, if pad { "LB / RB" } else { "Q / E" })
    } else if pad {
        let cx = right - r;
        c.ring(cx, mid, r - geo.s(1.0), geo.s(2.2), WHITE);
        let k = key.to_string();
        let kf = (HEAD_FACE, geo.px(22.0), 400);
        let kw = c.width(&k, kf);
        c.text(cx - kw / 2.0, mid, &k, kf, WHITE);
        2.0 * r
    } else {
        boxed(
            c,
            match key {
                'A' => "ENTER",
                'X' => "SPACE",
                'Y' => "F",
                _ => "ESC",
            },
        )
    };
    let font = (HEAD_FACE, px, 400);
    let ww = c.width(word, font);
    let x = right - key_w - gap - ww;
    c.text(x, mid, word, font, WHITE);
    x
}

/// The picture of `v` for an output `w` x `h`.
/// The menu's background into `px` (BGRA, `w` by `h`): the plum gradient, darkest bottom
/// left, lightest top right, `alpha` solid.
fn background(px: &mut [u8], w: u32, h: u32, alpha: u8) {
    let (fw, fh) = ((w.max(2) - 1) as f32, (h.max(2) - 1) as f32);
    let row = w as usize * 4;
    // A row is made of its two ends' colours alone, and those change every few rows at most:
    // a row with the same ends as the one above is a copy of it (#5116).
    let mut above = None;
    for y in 0..h as usize {
        let t = y as f32 / fh;
        let ends = (mix_rgb(PLUM_TL, PLUM_BL, t), mix_rgb(PLUM_TR, PLUM_BR, t));
        if above == Some(ends) {
            px.copy_within((y - 1) * row..y * row, y * row);
            continue;
        }
        above = Some(ends);
        let (l, r) = ends;
        for x in 0..w as usize {
            let col = mix_rgb(l, r, x as f32 / fw);
            let i = y * row + x * 4;
            px[i..i + 4].copy_from_slice(&[col.2, col.1, col.0, alpha]);
        }
    }
}

/// The question whether to reset the tab, over all of the menu: opaque, so nothing of the
/// menu under it shows.
fn paint_reset(c: &mut Canvas, v: &View, geo: Geo, w: u32, h: u32) {
    let help_font = (BODY_FACE, geo.px(25.0), 400);
    let (foot_mid, foot_px) = (geo.y(1036.0), geo.px(30.0));
    c.rect(0.0, 0.0, w as f32, h as f32, (0x72, 0x3A, 0x60), 1.0, true);
    let big = (HEAD_FACE, geo.px(80.0), 400);
    let mut yy = 448.0;
    for l in c.wrap(&v.words.reset_title, big, geo.s(900.0)) {
        c.text(geo.x(480.0), geo.y(yy), &l, big, WHITE);
        yy += 86.0;
    }
    let ly = yy - 86.0 + 53.0;
    c.gradient(geo.x(480.0), geo.y(ly), geo.x(1130.0), geo.y(ly) + geo.s(2.0).max(1.0), PINK, mix_rgb(PINK, (0x72, 0x3A, 0x60), 0.8));
    let mut ty = ly + 45.0;
    for l in c.wrap(&v.words.reset_text, help_font, geo.s(620.0)) {
        c.text(geo.x(480.0), geo.y(ty), &l, help_font, WHITE);
        ty += 39.0;
    }
    let mut right = geo.x(1884.0);
    right = foot_button(c, geo, right, foot_mid, &v.words.no, 'B', v.pad, foot_px);
    right -= geo.s(36.0);
    foot_button(c, geo, right, foot_mid, &v.words.yes, 'A', v.pad, foot_px);
}

fn paint(v: &View, w: u32, h: u32) -> Option<(u32, u32, Vec<[u8; 4]>)> {
    if w < 64 || h < 36 {
        return None;
    }
    let mut c = Canvas::new(w, h, v.typography)?;
    let k = (w as f32 / 1920.0).min(h as f32 / 1080.0);
    let geo = Geo { k, ox: (w as f32 - 1920.0 * k) / 2.0, oy: (h as f32 - 1080.0 * k) / 2.0, text: v.text };
    if v.ask_reset {
        // It covers the menu wholly: the menu is not painted under it (#5116).
        paint_reset(&mut c, v, geo, w, h);
        return Some((w, h, c.finish()));
    }
    // The background: the plum gradient (darkest bottom left, lightest top right), see-through.
    background(c.px(), w, h, (255.0 * (1.0 - f32::from(v.see) / 100.0)).round() as u8);
    let line_t = geo.s(1.5).max(1.0);
    let tab_font = (TITLE_FACE, geo.px(27.0), 400);
    let heading_font = (HEAD_FACE, geo.px(35.0), 400);
    let label_font = (BODY_FACE, geo.px(24.0), 400);
    let help_font = (BODY_FACE, geo.px(if v.bindings { 22.0 } else { 25.0 }), 400);
    let help_strong = (BODY_FACE, geo.px(25.0), 600);

    // The title and the tabs.
    c.text(geo.x(33.0), geo.y(45.0), &v.title, (TITLE_FACE, geo.px(37.0), 400), WHITE);
    if let Some(line) = &v.playtime {
        let font = (BODY_FACE, geo.px(24.0), 400);
        let x = geo.x(1884.0) - c.width(line, font);
        c.text(x, geo.y(45.0), line, font, WHITE);
    }
    // As Darner's tab bar: a narrow strip over the list's width, each tab a light see-through
    // block as wide as its name, slanted at both sides, the tab shown white with dark letters.
    // What does not fit is hidden, faded out where it begins; the strip slides so the tab shown
    // is in sight. The keys that turn the tabs at both ends.
    let (ty0, ty1) = (geo.y(77.0), geo.y(112.0));
    let tmid = (ty0 + ty1) / 2.0;
    let (key_l, key_r) = if v.pad { ("LB", "RB") } else { ("Q", "E") };
    let (room0, room1) = (geo.x(76.0), geo.x(985.0));
    let (pad_x, gap, slant, fade) = (geo.s(15.0), geo.s(6.0), geo.s(6.0), geo.s(56.0));
    let widths: Vec<f32> = v.tabs.iter().map(|n| c.width(n, tab_font) + 2.0 * pad_x).collect();
    let mut starts = Vec::with_capacity(widths.len());
    let mut x = 0.0;
    for wd in &widths {
        starts.push(x);
        x += wd + gap;
    }
    let row_len = x - gap;
    let room = room1 - room0;
    let shown_end = starts[v.tab] + widths[v.tab] + if v.tab + 1 < widths.len() { fade } else { 0.0 };
    let shift = (shown_end - room).max(0.0).min((row_len - room).max(0.0));
    // The strip's ground before the tabs: what hidden parts and the fade go back to.
    let (sx0, sx1) = (0u32, ((room1 + slant * 2.0 + geo.s(400.0)) as u32).min(w));
    let (sy0, sy1) = ((ty0.floor() as u32).saturating_sub(1), (ty1.ceil() as u32 + 1).min(h));
    let ground: Vec<[u8; 4]> = {
        let bits = c.px();
        (sy0..sy1)
            .flat_map(|y| (sx0..sx1).map(move |x| (x, y)))
            .map(|(x, y)| {
                let i = ((y * w + x) * 4) as usize;
                [bits[i], bits[i + 1], bits[i + 2], bits[i + 3]]
            })
            .collect()
    };
    for (i, name) in v.tabs.iter().enumerate() {
        let x0 = room0 + starts[i] - shift;
        let x1 = x0 + widths[i];
        if x1 <= room0 - slant || x0 >= room1 + slant {
            continue;
        }
        let active = i == v.tab;
        let (hh, s) = (ty1 - ty0, slant);
        // Both sides lean as "/": the bottom further left than the top.
        c.shape((x0 - s, ty0, x1 + s, ty1), WHITE, if active { 1.0 } else { 0.16 }, true, |px, py| {
            let off = s * ((py - ty0) / hh - 0.5);
            (x0 - off - px).max(px - (x1 - off)).max(ty0 - py).max(py - ty1)
        });
        let tw = c.width(name, tab_font);
        c.text(x0 + (widths[i] - tw) / 2.0, tmid, name, tab_font, if active { INK } else { WHITE });
    }
    // Past the ends: the ground again; just inside an end with more hidden past it, a fade to it.
    let (hidden_l, hidden_r) = (shift > 0.5, row_len - shift > room + 0.5);
    {
        let out = c.px();
        for y in sy0..sy1 {
            for x in sx0..sx1 {
                let fx = x as f32 + 0.5;
                let back = if fx < room0 || fx > room1 {
                    1.0
                } else if hidden_r && fx > room1 - fade {
                    (fx - (room1 - fade)) / fade
                } else if hidden_l && fx < room0 + fade {
                    ((room0 + fade) - fx) / fade
                } else {
                    0.0
                };
                if back > 0.0 {
                    let g = ground[((y - sy0) * (sx1 - sx0) + (x - sx0)) as usize];
                    let (i, k) = (((y * w + x) * 4) as usize, back.min(1.0));
                    for b in 0..3 {
                        out[i + b] = (f32::from(out[i + b]) * (1.0 - k) + f32::from(g[b]) * k).round() as u8;
                    }
                    // GDI's letters leave the alpha at 0: the ground's is kept.
                    out[i + 3] = g[3].max(out[i + 3]);
                }
            }
        }
    }
    let right_key = (room0 + row_len.min(room) + geo.s(35.0)).min(room1 + geo.s(35.0));
    for (kname, kx) in [(key_l, geo.x(48.0)), (key_r, right_key)] {
        let kf = (HEAD_FACE, geo.px(19.0), 700);
        let kw = c.width(kname, kf);
        let (bw, bh) = ((kw + geo.s(12.0)).max(geo.s(30.0)), geo.s(22.0));
        c.rect(kx - bw / 2.0, tmid - bh / 2.0, kx + bw / 2.0, tmid + bh / 2.0, WHITE, 1.0, true);
        c.text(kx - kw / 2.0, tmid, kname, kf, INK);
    }

    let (top, bottom) = (LIST_TOP, LIST_BOTTOM);
    let ys = &v.layout.bounds;
    let scroll = v.layout.scroll;
    let content_end = ys.last().map_or(top, |&(_, end)| end);
    let (lx0, lx1): (f32, f32) = (33.0, 970.0);
    let arrow_right = 925.0;
    let yes_no = (t("menu.choice.on"), t("menu.choice.off"));
    let mut counter = (0, 0);
    for (i, (l, &(y0, y1))) in v.lines.iter().zip(ys).enumerate() {
        if matches!(l, Line::Row { .. } | Line::Binding { .. }) {
            counter.1 += 1;
            if i == v.picked {
                counter.0 = counter.1;
            }
        }
        let (y0, y1) = (y0 - scroll, y1 - scroll);
        if y0 < top - 0.5 || y1 > bottom + 0.5 {
            continue;
        }
        // A heading is not left at the foot without its first row.
        if matches!(l, Line::Heading(_) | Line::Scene(_))
            && v.lines.iter().enumerate().skip(i + 1).find(|(_, line)| matches!(line, Line::Row { .. } | Line::Binding { .. }))
                .is_some_and(|(next, _)| ys[next].1 - scroll > bottom + 0.5) {
            continue;
        }
        let mid = geo.y((y0 + y1) / 2.0);
        match l {
            Line::Scene(title) => {
                c.text(geo.x(lx0), geo.y(y0 + 35.0), title, heading_font, WHITE);
                c.rect(geo.x(lx0), geo.y(y1 - 4.0), geo.x(lx1), geo.y(y1 - 2.0), PINK, 0.7, true);
            }
            Line::Binding { label, value, changed, button, capturing } => {
                let picked = i == v.picked;
                let ink = if picked { INK } else { WHITE };
                if picked {
                    c.gradient(geo.x(lx0), geo.y(y0 + 2.0), geo.x(lx1), geo.y(y1 - 2.0), IVORY, LILAC);
                } else {
                    c.rect(geo.x(lx0), geo.y(y1) - line_t, geo.x(950.0), geo.y(y1), WHITE, 0.18, false);
                }
                if *changed {
                    if picked { c.rect(geo.x(44.0), mid - geo.s(19.0), geo.x(82.0), mid + geo.s(19.0), PLUM_BL, 1.0, true); }
                    c.wrench(geo.x(63.0), mid, geo.s(27.0));
                }
                let label = c.fitted(label, label_font, geo.s(285.0));
                c.text(geo.x(94.0), mid, &label, label_font, ink);
                let value_font = (BODY_FACE, geo.px(22.0), 400);
                let value = c.fitted(value, value_font, geo.s(335.0));
                c.text_right(geo.x(722.0), mid, &value, value_font, ink);
                for (j, (x0, x1, key)) in [(744.0, 846.0, "bindings.change"), (856.0, 958.0, "bindings.restore")].into_iter().enumerate() {
                    if j == 1 && !changed { continue; }
                    let selected = picked && *button == j;
                    if selected { c.rect(geo.x(x0), mid - geo.s(22.0), geo.x(x1), mid + geo.s(22.0), INK, 1.0, true); }
                    c.outline(geo.x(x0), mid - geo.s(22.0), geo.x(x1), mid + geo.s(22.0), line_t, ink, if selected { 1.0 } else { 0.55 });
                    let word = t(key);
                    let mut font = (BODY_FACE, geo.px(20.0), 400);
                    let room = geo.s(x1 - x0 - 12.0);
                    font.1 = ((font.1 as f32 * (room / c.width(word, font).max(1.0)).min(1.0)).floor() as u32).max(8);
                    let word = c.fitted(word, font, room);
                    let width = c.width(&word, font);
                    c.text(geo.x((x0 + x1) / 2.0) - width / 2.0, mid, &word, font, if selected { WHITE } else { ink });
                }
                if *capturing { c.outline(geo.x(386.0), mid - geo.s(22.0), geo.x(728.0), mid + geo.s(22.0), line_t, ink, 0.7); }
            }
            Line::Heading(title) => {
                let font = if v.bindings { help_strong } else { heading_font };
                let title = c.fitted(title, font, geo.s(950.0 - lx0));
                c.text(geo.x(lx0), geo.y(y0 + 35.0), &title, font, WHITE);
            }
            Line::Row { label, value, values, control, dim, pending } => {
                let picked = i == v.picked;
                let ink = if picked { INK } else if *dim { DIM } else { WHITE };
                if picked {
                    c.gradient(geo.x(lx0), geo.y(y0 + 2.0), geo.x(lx1), geo.y(y1 - 2.0), IVORY, LILAC);
                } else {
                    c.rect(geo.x(lx0), geo.y(y1) - line_t, geo.x(950.0), geo.y(y1), WHITE, 0.18, false);
                }
                if *pending {
                    c.disc(geo.x(lx0 + 7.0), mid, geo.s(3.5), PINK);
                }
                let label = c.fitted(label, label_font, geo.s(520.0));
                c.text(geo.x(lx0 + 16.0), mid, &label, label_font, ink);
                let label_end = geo.x(lx0 + 16.0) + c.width(&label, label_font);
                draw_control(&mut c, geo, *control, value, values, mid, arrow_right, picked, *dim, label_font, label_end, yes_no);
            }
        }
    }
    // Where the row picked is in the list, under it at the left: "17 / 24".
    if counter.0 > 0 {
        let (cf, cy) = ((BODY_FACE, geo.px(23.0), 400), geo.y(879.0));
        let here = counter.0.to_string();
        let rest = format!("  /  {}", counter.1);
        c.text(geo.x(lx0), cy, &here, cf, WHITE);
        let hw = c.width(&here, cf);
        c.text(geo.x(lx0) + hw, cy, &rest, cf, DIM);
    }
    // More above or below: a thin light bar at the list's right, as long as the part shown.
    let total = content_end - top;
    if total > bottom - top + 0.5 {
        let (bx0, bx1) = (geo.x(978.0), geo.x(985.0));
        let shown = (bottom - top) / total;
        let t0 = top + (bottom - top) * (scroll / total);
        let t1 = (t0 + (bottom - top) * shown).min(bottom);
        c.rect(bx0, geo.y(t0), bx1, geo.y(t1), WHITE, 0.3, true);
    }

    // The help on the right: the title level with the first heading, a pink line under it,
    // then the text 39 a line.
    let (hx0, hx1): (f32, f32) = (1182.0, 1869.0);
    let mut hy = top;
    let help_title = c.fitted(&v.help_title, heading_font, geo.s(hx1 - hx0));
    c.text(geo.x(hx0), geo.y(hy + 35.0), &help_title, heading_font, WHITE);
    c.rect(geo.x(hx0), geo.y(hy + 63.0), geo.x(hx1), geo.y(hy + 63.0) + line_t, PINK, 0.9, true);
    hy += 109.0;
    let step = 39.0;
    for l in c.wrap(&v.help_text, help_font, geo.s(hx1 - hx0)) {
        c.text(geo.x(hx0), geo.y(hy), &l, help_font, WHITE);
        hy += step;
    }
    if v.options.len() > 1 {
        hy += 18.0;
        c.text(geo.x(hx0), geo.y(hy), &v.words.options, help_strong, WHITE);
        hy += 40.0;
        for (n, (o, current)) in v.options.iter().enumerate() {
            if hy > 960.0 {
                break;
            }
            if v.choosing == Some(n) {
                c.rect(geo.x(hx0), geo.y(hy - 19.0), geo.x(hx1), geo.y(hy + 19.0), WHITE, 0.25, true);
                c.rect(geo.x(hx0), geo.y(hy - 19.0), geo.x(hx0 + 6.0), geo.y(hy + 19.0), PINK, 0.9, true);
            }
            c.text(geo.x(hx0 + 26.0), geo.y(hy), o, if *current { help_strong } else { help_font }, if *current { IVORY } else { WHITE });
            hy += 38.0;
        }
    }
    if !v.notes.is_empty() {
        if v.bindings {
            hy += 22.0;
            c.wrench(geo.x(hx0 + 14.0), geo.y(hy), geo.s(27.0));
            c.text(geo.x(hx0 + 40.0), geo.y(hy), t("bindings.help.modified"), help_font, WHITE);
            hy += 35.0;
        }
        hy += 18.0;
        for note in &v.notes {
            // A line after a tab: plain help under the pink warning, in white.
            let (warn, plain) = note.split_once('\t').unwrap_or((note.as_str(), ""));
            for (part, ink, f) in [(warn, PINK, (BODY_FACE, geo.px(23.0), 400)), (plain, WHITE, help_font)] {
                for l in c.wrap(part, f, geo.s(hx1 - hx0)) {
                    if hy > 990.0 {
                        break;
                    }
                    c.text(geo.x(hx0), geo.y(hy), &l, f, ink);
                    hy += step;
                }
            }
        }
    }

    // The foot: what the menu says, and the buttons.
    let foot_mid = geo.y(1036.0);
    let foot_px = geo.px(30.0);
    let mut right = geo.x(1884.0);
    for (word, key) in v.words.buttons.iter().rev() {
        right = foot_button(&mut c, geo, right, foot_mid, word, *key, v.pad, foot_px);
        right -= geo.s(36.0);
    }
    if let Some(note) = &v.foot_note {
        let f = (BODY_FACE, geo.px(24.0), 400);
        let beside = right - geo.x(33.0);
        let (mid, room) = if c.width(note, f) <= beside { (foot_mid, beside) } else { (geo.y(990.0), geo.s(1851.0)) };
        let note = c.fitted(note, f, room);
        c.text(geo.x(33.0), mid, &note, f, PINK);
    }

    Some((w, h, c.finish()))
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;

    #[test]
    fn binding_buttons_select_only_visible_actions() {
        assert_eq!(binding_button(0, false, RIGHT), 0);
        assert_eq!(binding_button(0, true, RIGHT), 1);
        assert_eq!(binding_button(1, true, LEFT), 0);
        assert_eq!(binding_button(1, false, CONFIRM), 0);
    }

    #[test]
    fn grouped_binding_tab_is_separate_from_device_settings() {
        let state = State {
            path: std::path::PathBuf::new(), file: super::super::file::File::parse(""),
            opts: Vec::new(), menu: menu::Menu::default(), manager: None, live: false, applied: false,
        };
        let tabs = tabs(&state);
        assert_eq!(tabs[2].name, "bindings.tab");
        assert_eq!(rows(&tabs[2]).len(), super::super::bindings::ROWS.len());
        assert!(tabs[2].sections.iter().any(|s| s.title == "bindings.scene.general"));
        assert!(tabs[1].sections.iter().all(|s| s.items.iter().all(|i| !matches!(i, Item::Binding(_)))));
    }

    #[test]
    fn untested_tabs() {
        assert_eq!(untested_tab("shadow_soft_shadows"), 1);
        assert_eq!(untested_tab("rt_local_shadows"), 1);
        assert_eq!(untested_tab("water_quality"), 3);
        assert_eq!(untested_tab("texture_distance_hd_models"), 2);
        assert_eq!(untested_tab("object_detail_distance"), 2);
        assert_eq!(untested_tab("lighting_quality"), 0);
    }

    #[test]
    fn the_upscaler_mode_size_is_the_one_the_upscaler_gets() {
        // A 1920x1080 output at native: every line of the output, not the
        // 16-line multiple past it (1088) or below it (1072).
        assert_eq!(upscaler_size((1920, 1080), 1.0), (1920, 1080));
        assert_eq!(upscaler_size((1920, 1080), 0.5), (960, 544));
        assert_eq!(upscaler_size((1920, 1080), 2.0 / 3.0), (1280, 720));
        // Past the lighting's 4096 pixels a side the scale is held, as the
        // render size holds it.
        assert_eq!(upscaler_size((5120, 1440), 1.0), (4096, 1152));
        assert_eq!(upscaler_size((3840, 2160), 1.0), (3840, 2160));
    }

    // The input store initializes once per process. Run the named test again
    // with its own controls file and known environment defaults.
    pub(in crate::settings) fn with_controls(ini: &[u8], check: impl FnOnce(&mut State, &std::path::Path)) {
        const CHILD: &str = "LARP_TEST_F10_CONTROLS_CHILD";
        let thread = std::thread::current();
        let test = thread.name().expect("named test");
        let name = test.rsplit("::").next().unwrap();
        let scratch = |pid| std::env::temp_dir().join(format!("larp-{name}-{pid}"));
        if std::env::var_os(CHILD).is_none() {
            let dir = scratch(std::process::id());
            std::fs::create_dir_all(&dir).unwrap();
            let path = dir.join("controls.ini");
            std::fs::write(&path, ini).unwrap();
            let result = std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact", test, "--nocapture"])
                .env(CHILD, std::process::id().to_string())
                .env("LARP_CONTROLS_INI", &path)
                .env("LARP_MOUSE_SENS", "0.75")
                .env("LARP_MOUSE_INVERT_Y", "1")
                .env("LARP_WHEEL_SCROLL_INVERT", "1")
                .env("LARP_VEHICLE_AUTO_CENTER", "0")
                .output().unwrap();
            let _ = std::fs::remove_dir_all(dir);
            assert!(result.status.success(), "{}", String::from_utf8_lossy(&result.stderr));
            assert!(String::from_utf8_lossy(&result.stdout).contains("1 passed"));
            return;
        }
        let parent: u32 = std::env::var(CHILD).unwrap().parse().unwrap();
        let path = scratch(parent).join("controls.ini");
        assert_eq!(mouse::controls_path(), path);
        let mut s = State {
            path: path.with_extension("settings.ini"),
            file: super::super::file::File::parse(""),
            opts: Vec::new(), menu: menu::Menu::default(), manager: None, live: false, applied: false,
        };
        check(&mut s, &path);
    }

    #[test]
    fn f10_controls_survive_a_key_rebind() {
        use super::super::extra::{STARTS, selection, start};
        let untouched = "; Caméra\r\nfocus = F\r\n";
        let ini = format!("{untouched}profile = custom\r\njump = E\r\nsensitivity = 1.48\r\ninvert_y = off\r\nwheel_invert = off\r\nvehicle_auto_center = on\r\n");
        let mut bytes = vec![0xff, 0xfe];
        bytes.extend(ini.encode_utf16().flat_map(u16::to_le_bytes));
        with_controls(&bytes, |s, path| {
            let sens = start("sensitivity").unwrap();
            let before = selection(s, sens);
            assert_eq!(before.custom, Some(1.48));
            assert_eq!(STARTS[sens].values[before.index].0, "1.5");
            assert!(!before.selected(before.index));
            set_to(s, Item::Start(sens), before.index);
            assert_eq!(mouse::look_sensitivity(), 1.5);
            assert!(selection(s, sens).selected(before.index));
            let one = STARTS[sens].values.iter().position(|&(v, _)| v == "1").unwrap();
            set_to(s, Item::Start(sens), one);
            assert_eq!(mouse::look_sensitivity(), 1.0);
            assert!(selection(s, sens).selected(one));
            // The first F10 save converts the UTF-16 fixture to UTF-8.
            assert!(std::fs::read_to_string(path).unwrap().starts_with(untouched));
            for key in ["invert_y", "wheel_invert", "vehicle_auto_center"] {
                assert!(selection(s, start(key).unwrap()).selected(0), "{key} from controls.ini");
            }
            for (key, value) in [("sensitivity", "2"), ("invert_y", "1"), ("wheel_invert", "1"), ("vehicle_auto_center", "auto")] {
                let i = start(key).unwrap();
                let choice = STARTS[i].values.iter().position(|&(v, _)| v == value).unwrap();
                set_to(s, Item::Start(i), choice);
                assert!(selection(s, i).selected(choice), "{key}");
            }
            mouse::rebind_control("jump", b'Q').unwrap();
            let after = std::fs::read_to_string(path).unwrap();
            assert!(after.starts_with(untouched));
            for line in ["jump = Q", "sensitivity = 2.00", "invert_y = 1", "wheel_invert = 1", "vehicle_auto_center = auto"] {
                assert!(after.lines().any(|l| l == line), "{line} missing from {after}");
            }
        });
    }

    #[test]
    fn f10_reads_effective_values_and_updates_the_first_key_after_a_bom() {
        use super::super::extra::{STARTS, selection, start};
        let ini = "\u{FEFF}sensitivity = 2\r\nprofile = custom\r\ninvert_y = 1\r\nINVERT_Y = 0\r\nwheel_invert = 0\r\nwheel_invert =\r\n";
        with_controls(ini.as_bytes(), |s, path| {
            for (key, value) in [("sensitivity", "2"), ("invert_y", "0"), ("wheel_invert", "0"), ("vehicle_auto_center", "0")] {
                let i = start(key).unwrap();
                let choice = STARTS[i].values.iter().position(|&(v, _)| v == value).unwrap();
                assert!(selection(s, i).selected(choice), "{key}");
            }
            let i = start("sensitivity").unwrap();
            let choice = STARTS[i].values.iter().position(|&(v, _)| v == "3").unwrap();
            set_to(s, Item::Start(i), choice);
            let saved = std::fs::read_to_string(path).unwrap();
            assert_eq!(saved.lines().next(), Some("\u{FEFF}sensitivity = 3.00"));
            assert_eq!(saved.matches("sensitivity =").count(), 1);
        });
    }

    #[test]
    fn f10_can_override_all_four_environment_defaults() {
        use super::super::extra::{STARTS, selection, start};
        with_controls(b"profile = custom\r\njump = E\r\n", |s, path| {
            for (key, initial, edit, saved) in [
                ("sensitivity", "0.75", "2", "2.00"),
                ("invert_y", "1", "0", "0"),
                ("wheel_invert", "1", "0", "0"),
                ("vehicle_auto_center", "0", "auto", "auto"),
            ] {
                let i = start(key).unwrap();
                let values = STARTS[i].values;
                let index = |value: &str| values.iter().position(|&(v, _)| v == value).unwrap();
                assert_eq!(values_of(s, &Item::Start(i)), Some((values.len(), index(initial))), "{key}");
                set_to(s, Item::Start(i), index(edit));
                assert!(selection(s, i).selected(index(edit)), "{key}");
                let text = std::fs::read_to_string(path).unwrap();
                let line = format!("{key} = {saved}");
                assert!(text.lines().any(|l| l == line), "{line} missing from {text}");
            }
        });
    }

    #[test]
    fn the_display_tab_has_the_hdr_and_screen_effect_rows_and_each_is_an_option() {
        let display = LAYOUT.iter().find(|(tab, _)| *tab == "look.tab.display").expect("display tab");
        let section = |title: &str| display.1.iter().find(|(t, _)| *t == title).map(|(_, keys)| *keys);
        assert_eq!(section("look.section.hdr"), Some(&["hdr", "hdr_paper_white", "hdr_peak_nits"][..]));
        assert_eq!(section("look.section.effects"), Some(&["vignette", "film_grain", "lens_flares"][..]));
        for key in ["hdr", "hdr_paper_white", "hdr_peak_nits", "vignette", "film_grain", "lens_flares", "motion_blur"] {
            assert!(larp_game::settings::SETTINGS.iter().any(|s| s.key == key), "{key} is no option");
            assert!(
                LAYOUT.iter().flat_map(|(_, sections)| sections.iter()).any(|(_, keys)| keys.contains(&key)),
                "{key} has no row"
            );
        }
    }

    #[test]
    fn the_upscaler_group_has_the_ray_reconstruction_row_after_the_sharpening() {
        let tab = LAYOUT.iter().find(|(tab, _)| *tab == "look.tab.upscaling").expect("upscaling tab");
        let rows = tab.1.iter().find(|(title, _)| *title == "look.section.upscaler").map(|(_, keys)| *keys).expect("upscaler group");
        assert!(rows.ends_with(&["upscaler_sharpening", "ray_reconstruction"]), "{rows:?}");
        assert!(larp_game::settings::SETTINGS.iter().any(|s| s.key == "ray_reconstruction"), "ray_reconstruction is no option");
        // Its strings are in the catalog (every locale has every English key: `larp_core::i18n`).
        for key in [
            "setting.ray_reconstruction.label",
            "setting.ray_reconstruction.about",
            "status.rr_off",
            "status.rr_no_rtx",
            "status.rr_no_dlss",
            "status.rr_no_runtime",
            "status.rr_stopped",
            "status.rr_on",
            "status.rr_waiting",
        ] {
            assert_ne!(larp_core::i18n::text(key), key, "{key} has no text");
        }
    }

    #[test]
    fn the_display_tab_has_the_weather_fix_row_and_it_is_an_option() {
        let display = LAYOUT.iter().find(|(tab, _)| *tab == "look.tab.display").expect("display tab");
        let section = display.1.iter().find(|(title, _)| *title == "look.section.weather").map(|(_, keys)| *keys);
        assert_eq!(section, Some(&["weather_fix"][..]));
        assert!(larp_game::settings::SETTINGS.iter().any(|s| s.key == "weather_fix"), "weather_fix is no option");
        // Its strings are in the catalog (every locale has every English key: `larp_core::i18n`).
        for key in ["look.section.weather", "setting.weather_fix.label", "setting.weather_fix.about"] {
            assert_ne!(larp_core::i18n::text(key), key, "{key} has no text");
        }
    }

    #[test]
    fn controls_tab_includes_keyboard_driving_toggle() {
        let controls = LAYOUT
            .iter()
            .find(|(tab, _)| *tab == "look.tab.controls")
            .expect("controls tab");
        assert!(
            controls
                .1
                .iter()
                .any(|(_, items)| items.contains(&"*keyboard_driving"))
        );
    }

    fn row(label: &str, control: Control) -> Line {
        Line::Row {
            label: label.into(),
            value: "b".into(),
            values: vec!["a".into(), "b".into()],
            control,
            dim: false,
            pending: true,
        }
    }

    fn sample(ask_reset: bool) -> View {
        let lines = vec![Line::Heading("H".into()), row("one", Control::Choice), row("two", Control::Switch(true))];
        View {
            bindings: false,
            layout: ListLayout::new(&lines, 1, 0.0),
            typography: Typography::Default,
            title: "LARP SETTINGS".into(),
            playtime: Some("Session 0:15   Total 2:30".into()),
            tabs: (0..7).map(|i| format!("TAB NUMBER {i}")).collect(),
            tab: 5,
            lines,
            picked: 1,
            help_title: "T".into(),
            help_text: "some help text that wraps".into(),
            options: vec![("a".into(), true), ("b".into(), false)],
            choosing: None,
            notes: vec!["note\tplain".into()],
            foot_note: Some("pending".into()),
            pad: false,
            ask_reset,
            see: 20,
            text: 1.0,
            words: Words {
                options: "Options".into(),
                buttons: [('Y', "RESET ALL"), ('X', "RESET"), ('T', "TAB"), ('A', "SELECT"), ('B', "BACK")].map(|(k, w)| (w.to_owned(), k)),
                reset_title: "RESET?".into(),
                reset_text: "text".into(),
                yes: "YES".into(),
                no: "NO".into(),
            },
        }
    }

    fn russian_sample() -> View {
        let typography = Typography::for_language("ru");
        let lines = vec![
            Line::Heading(typography.heading("Лимиты памяти")),
            Line::Row {
                label: "Лимит памяти для подгрузки".into(),
                value: "Авто".into(),
                values: vec!["Авто".into(), "4 ГБ".into(), "6 ГБ".into()],
                control: Control::Choice,
                dim: false,
                pending: false,
            },
        ];
        View {
            bindings: false,
            layout: ListLayout::new(&lines, 1, 0.0),
            typography,
            title: "НАСТРОЙКИ LARPCITY".into(),
            playtime: Some("Сеанс 0:15   Всего 2:30".into()),
            tabs: ["Экран", "Качество", "Кадры", "Масштабирование", "Текстуры", "Память", "Интерфейс"]
                .map(String::from)
                .to_vec(),
            tab: 5,
            lines,
            picked: 1,
            help_title: "Лимит памяти для подгрузки".into(),
            help_text: "Лимит памяти под подгрузку текстур и геометрии. Меньший лимит экономит видеопамять. Слишком низкий может задержать подгрузку или скрыть часть деталей.".into(),
            options: vec![("Авто".into(), true), ("4 ГБ".into(), false), ("6 ГБ".into(), false)],
            choosing: None,
            notes: Vec::new(),
            foot_note: None,
            pad: false,
            ask_reset: false,
            see: 20,
            text: 1.0,
            words: Words {
                options: "Варианты".into(),
                buttons: [
                    ("Сбросить всё", 'Y'),
                    ("Сбросить", 'X'),
                    ("Сменить вкладку", 'T'),
                    ("Выбрать", 'A'),
                    ("Назад", 'B'),
                ]
                .map(|(w, k)| (w.to_owned(), k)),
                reset_title: "Сбросить настройки по умолчанию?".into(),
                reset_text: "Все настройки на этой вкладке будут сброшены к значениям по умолчанию.".into(),
                yes: "Да".into(),
                no: "Нет".into(),
            },
        }
    }

    #[test]
    fn russian_typography_paints_cyrillic() {
        let heading = (HEAD_FACE, 24, 400);
        let title = (TITLE_FACE, 37, 400);
        let body = (BODY_FACE, 20, 400);
        let ru = Typography::for_language("ru");
        assert_eq!(ru, Typography::Russian);
        assert_eq!(ru.heading("Ёмкость"), "Ёмкость");
        assert_eq!(ru.font(title), (RUSSIAN_FACE, 37, 600));
        assert_eq!(ru.font(heading), (RUSSIAN_FACE, 24, 600));
        assert_eq!(ru.font(body), (RUSSIAN_FACE, 20, 400));
        assert_eq!(Typography::for_language("en").heading("Settings"), "SETTINGS");
        assert_eq!(Typography::for_language("en").font(heading), heading);
        assert_eq!(Typography::for_language("zh-Hans").heading("显示"), "显示");
        assert_eq!(Typography::for_language("zh-Hans").font(heading), (CHINESE_FACE, 24, 400));

        let mut canvas = Canvas::new(240, 40, ru).unwrap();
        canvas.px().fill(0);
        let text = "Подгрузка ресурсов";
        assert!(canvas.width(text, body) > 0.0);
        canvas.text(0.0, 20.0, text, body, WHITE);
        assert!(canvas.px().chunks_exact(4).any(|p| p[0] != 0));

        let long_title = "Очень длинный заголовок настройки объёмного тумана и облаков в большом меню".repeat(2);
        let fitted = canvas.fitted(&long_title, (HEAD_FACE, 35, 600), 220.0);
        assert!(fitted.ends_with('…'));
        assert!(canvas.width(&fitted, (HEAD_FACE, 35, 600)) <= 220.0);

        let mut view = russian_sample();
        view.help_title = long_title;
        for scale in [1.0, 1.4] {
            view.text = scale;
            let (w, h, px) = paint(&view, 1280, 720).unwrap();
            assert_eq!(px.len(), (w * h) as usize);
            assert!(px.contains(&[255, 255, 255, 255]));
        }
    }

    #[test]
    fn russian_classic_labels_fit_value_column() {
        fn unescape_json_str(s: &str, mut idx: usize) -> (String, usize) {
            let mut out = String::new();
            while idx < s.len() {
                let ch = s[idx..].chars().next().unwrap();
                idx += ch.len_utf8();
                match ch {
                    '"' => return (out, idx),
                    '\\' => {
                        let esc = s[idx..].chars().next().unwrap();
                        idx += esc.len_utf8();
                        match esc {
                            '"' | '\\' | '/' => out.push(esc),
                            'n' => out.push('\n'),
                            'r' => out.push('\r'),
                            't' => out.push('\t'),
                            'u' => {
                                if let Some(hex) = s.get(idx..idx + 4) {
                                    idx += 4;
                                    if let Ok(code) = u32::from_str_radix(hex, 16)
                                        && let Some(u) = char::from_u32(code)
                                    {
                                        out.push(u);
                                    }
                                }
                            }
                            other => out.push(other),
                        }
                    }
                    other => out.push(other),
                }
            }
            (out, idx)
        }

        const CLASSIC_LABEL_LIMIT: usize = 32; // VALUE_AT (34) - LABEL_AT (2) in menu.rs
        let ru_json = include_str!("../../../../locales/ru.json");
        let messages_at = ru_json.find("\"messages\"").expect("messages object");
        let mut idx = messages_at + ru_json[messages_at..].find('{').expect("{") + 1;
        let mut labels = HashMap::new();
        while idx < ru_json.len() {
            let rest = &ru_json[idx..];
            let trimmed = rest.trim_start();
            idx += rest.len() - trimmed.len();
            if ru_json.as_bytes().get(idx) == Some(&b'}') {
                break;
            }
            if ru_json.as_bytes().get(idx) == Some(&b'"') {
                let (key, next) = unescape_json_str(ru_json, idx + 1);
                idx = next;
                let after_colon = ru_json[idx..].find(':').expect(":");
                idx += after_colon + 1;
                let after_ws = &ru_json[idx..];
                let ws_len = after_ws.len() - after_ws.trim_start().len();
                idx += ws_len + 1;
                let (val, next) = unescape_json_str(ru_json, idx);
                idx = next;
                if (key.starts_with("setting.") && key.ends_with(".label"))
                    || matches!(
                        key.as_str(),
                        "look.menu_style.label" | "look.share.export.label" | "recommend.row.label" | "look.share.import.label"
                    )
                {
                    labels.insert(key, val);
                }
            } else {
                idx += ru_json[idx..].chars().next().map_or(1, char::len_utf8);
            }
        }

        for def in crate::settings::SETTINGS {
            let key = format!("setting.{}.label", def.key);
            let label = labels.get(&key).unwrap_or_else(|| panic!("missing {key}"));
            let width = larp_core::i18n::display_width(label);
            assert!(width < CLASSIC_LABEL_LIMIT, "{key} ({label:?}) is {width} columns >= {CLASSIC_LABEL_LIMIT}");
        }
        for (key, label) in &labels {
            let width = larp_core::i18n::display_width(label);
            assert!(width < CLASSIC_LABEL_LIMIT, "{key} ({label:?}) is {width} columns >= {CLASSIC_LABEL_LIMIT}");
        }
        assert!(larp_core::i18n::display_width("Транспорт с высокой детализацией") >= CLASSIC_LABEL_LIMIT);
        assert!(larp_core::i18n::display_width("Полное разрешение тумана и облаков") >= CLASSIC_LABEL_LIMIT);
    }

    /// #5116: the faster painting paints what the pixel at a time did.
    #[test]
    fn background_rows_are_the_gradient_at_every_pixel() {
        for (w, h) in [(64, 36), (300, 701), (1280, 720)] {
            let mut px = vec![0u8; (w * h * 4) as usize];
            background(&mut px, w, h, 204);
            let (fw, fh) = ((w - 1) as f32, (h - 1) as f32);
            for y in 0..h {
                let t = y as f32 / fh;
                let (l, r) = (mix_rgb(PLUM_TL, PLUM_BL, t), mix_rgb(PLUM_TR, PLUM_BR, t));
                for x in 0..w {
                    let col = mix_rgb(l, r, x as f32 / fw);
                    let i = ((y * w + x) * 4) as usize;
                    assert_eq!(px[i..i + 4], [col.2, col.1, col.0, 204], "{w}x{h} at {x},{y}");
                }
            }
        }
    }

    #[test]
    fn rect_fills_as_each_pixel_put() {
        let (w, h) = (40, 24);
        // Whole and part pixels at the edges, opaque and see-through, solid or not, and off
        // the canvas.
        let rects = [
            (0.0, 0.0, 40.0, 24.0, 1.0),
            (2.3, 1.6, 30.7, 20.2, 1.0),
            (-5.5, 3.0, 12.25, 9.75, 1.0),
            (4.0, 4.0, 4.6, 30.0, 1.0),
            (1.5, 2.5, 38.5, 21.5, 0.6),
            (10.0, 10.0, 20.0, 12.0, 1.7),
        ];
        for solid in [false, true] {
            for (x0, y0, x1, y1, a) in rects {
                let start: Vec<u8> = (0..w * h * 4).map(|i| (i * 37 % 251) as u8).collect();
                let mut c = Canvas::new(w as u32, h as u32, Typography::Default).unwrap();
                c.px().copy_from_slice(&start);
                c.rect(x0, y0, x1, y1, PINK, a, solid);
                let mut want = start.clone();
                for y in (y0.floor() as i32).max(0)..(y1.ceil() as i32).min(h) {
                    let cy = (y1.min(y as f32 + 1.0) - y0.max(y as f32)).clamp(0.0, 1.0);
                    for x in (x0.floor() as i32).max(0)..(x1.ceil() as i32).min(w) {
                        let cx = (x1.min(x as f32 + 1.0) - x0.max(x as f32)).clamp(0.0, 1.0);
                        let (a, i) = ((a * cx * cy).min(1.0), ((y * w + x) * 4) as usize);
                        if a <= 0.0 {
                            continue;
                        }
                        let p = &mut want[i..i + 4];
                        (p[0], p[1], p[2]) = (mix(p[0], PINK.2, a), mix(p[1], PINK.1, a), mix(p[2], PINK.0, a));
                        if solid {
                            let old = if p[3] == 0 { 255.0 } else { f32::from(p[3]) };
                            p[3] = (old + (255.0 - old) * a).round().clamp(1.0, 255.0) as u8;
                        }
                    }
                }
                assert!(c.px() == want.as_slice(), "rect {x0},{y0} to {x1},{y1} at {a}, solid {solid}");
            }
        }
    }

    #[test]
    fn finish_gives_rgba_with_gdi_letters_solid() {
        let mut c = Canvas::new(3, 1, Typography::Default).unwrap();
        c.px().copy_from_slice(&[1, 2, 3, 0, 10, 20, 30, 204, 7, 8, 9, 255]);
        assert_eq!(c.finish(), [[3, 2, 1, 255], [30, 20, 10, 204], [9, 8, 7, 255]]);
        // The same pixels one byte off a word: the byte path gives the same.
        let mut bytes = vec![0u8; 13];
        bytes[1..].copy_from_slice(&[1, 2, 3, 0, 10, 20, 30, 204, 7, 8, 9, 255]);
        let off = &bytes[1..];
        assert_ne!(off.as_ptr() as usize % 4, 0, "the slice is meant to be off a word");
        assert_eq!(to_rgba(off), [[3, 2, 1, 255], [30, 20, 10, 204], [9, 8, 7, 255]]);
    }

    #[test]
    fn the_reset_question_paints_over_all_of_the_menu() {
        // What it covers is not painted under it: it is opaque everywhere.
        let (_, _, px) = paint(&sample(true), 640, 360).unwrap();
        assert!(px.iter().all(|p| p[3] == 255));
    }

    #[test]
    fn moving_up_from_the_bottom_moves_the_highlight_inside_the_list() {
        use crate::settings::{Opt, SETTINGS, file};
        let mut state = State {
            path: Default::default(),
            file: file::File::parse(""),
            opts: SETTINGS.iter().map(|def| Opt {
                def, wanted: None, running: None, queued: None, title: None, env: None,
            }).collect(),
            menu: Default::default(),
            manager: None,
            live: false,
            applied: false,
        };
        // Up on the first Display option wraps to the last one.
        act_on(&mut state, UP);
        let last = view(&mut state);
        assert_eq!(last.layout.bounds[last.picked].1 - last.layout.scroll, LIST_BOTTOM);
        act_on(&mut state, UP);
        let up = view(&mut state);
        assert!(up.picked < last.picked);
        assert_eq!(up.layout.scroll, last.layout.scroll);
        assert!(up.layout.bounds[up.picked].1 - up.layout.scroll < LIST_BOTTOM);

        act_on(&mut state, NEXT_PAGE);
        assert_eq!(view(&mut state).layout.scroll, 0.0);
        act_on(&mut state, PREV_PAGE);
        let back = view(&mut state);
        assert_eq!((back.picked, back.layout.scroll), (up.picked, up.layout.scroll));
    }

    #[test]
    fn scrolling_up_keeps_the_heading_with_its_first_row() {
        let mut lines = vec![row("option", Control::Choice); 24];
        lines[9] = Line::Heading("section".into());
        let bottom = ListLayout::new(&lines, 23, 0.0);
        let up = ListLayout::new(&lines, 10, bottom.scroll);
        assert_eq!(up.bounds[9].0 - up.scroll, LIST_TOP);
        let short = ListLayout::new(&lines[..3], 2, up.scroll);
        assert_eq!(short.scroll, 0.0);
    }

    #[test]
    fn paints() {
        for ask in [false, true] {
            let (w, h, px) = paint(&sample(ask), 1280, 720).expect("painted");
            assert_eq!(px.len(), (w * h) as usize);
            assert!(px.iter().any(|p| p[3] == 255));
        }
        // The background is see-through.
        let (_, _, px) = paint(&sample(false), 1280, 720).unwrap();
        assert!(px.iter().any(|p| p[3] == 204));
    }

    fn binding_sample(capturing: bool) -> View {
        let mut v = sample(false);
        v.bindings = true;
        v.typography = Typography::for_language(larp_core::i18n::language());
        v.title = t("look.title").into();
        v.tabs = ["look.tab.display", "look.tab.controls", "bindings.tab", "look.tab.hud"].map(|key| t(key).into()).to_vec();
        v.tab = 2;
        v.lines = vec![Line::Scene(t("bindings.scene.onfoot").into()), Line::Heading(t("bindings.category.movement").into())];
        for r in super::super::bindings::ROWS.iter().filter(|r| r.scene == "bindings.scene.onfoot") {
            v.lines.push(Line::Binding {
                label: t(r.label).into(), value: if capturing && r.double_tap { String::new() } else { r.display_with(|i| if r.double_tap { "K".into() } else { crate::modules::gameinput::actions::binding_default(i).into() }) },
                changed: r.double_tap, button: 0, capturing: capturing && r.double_tap,
            });
        }
        v.picked = 6;
        v.layout = ListLayout::new(&v.lines, v.picked, 0.0);
        v.help_title = t("bindings.action.sprint").into();
        v.help_text = format!("{} / {}", t("bindings.scene.onfoot"), t("bindings.category.movement"));
        v.options.clear();
        v.notes = ["bindings.help.navigate", "bindings.help.change", "bindings.help.restore", "bindings.help.cancel", "bindings.help.sprint"]
            .map(|key| format!("\t{}", t(key))).to_vec();
        v.foot_note = capturing.then(|| t("bindings.listening").into());
        v.words.buttons[0] = (t("bindings.foot.rows").into(), 'U');
        v.words.buttons[1] = (t("bindings.foot.buttons").into(), 'L');
        v
    }

    #[test]
    fn paints_binding_rows_with_modified_and_capture_states() {
        for capture in [false, true] {
            for text in [1.0, 1.4] {
                let mut v = binding_sample(capture);
                v.text = text;
                for (w, h) in [(1280, 720), (1920, 1080)] {
                    let (_, _, pixels) = paint(&v, w, h).expect("binding page");
                    assert_eq!(pixels.len(), (w * h) as usize);
                }
            }
        }
    }

    #[test]
    #[ignore = "writes binding UI previews outside the repository"]
    fn binding_pictures() {
        let dir = std::env::temp_dir().join("larp-binding-shots");
        std::fs::create_dir_all(&dir).unwrap();
        larp_core::i18n::initialize(None);
        for capture in [false, true] {
            for scale in [1.0, 1.4] {
                let mut v = binding_sample(capture);
                v.text = scale;
                let (_, _, px) = paint(&v, 1920, 1080).unwrap();
                let mut ppm = b"P6\n1920 1080\n255\n".to_vec();
                for p in px { ppm.extend_from_slice(&p[..3]); }
                let name = format!("bindings-{}-{}-{scale}.ppm", larp_core::i18n::language(), if capture { "capture" } else { "changed" });
                std::fs::write(std::path::Path::new(&dir).join(name), ppm).unwrap();
            }
        }
    }

    #[test]
    fn the_tab_shown_is_solid_on_a_see_through_background() {
        let mut v = sample(false);
        (v.tab, v.see) = (0, 80);
        let (w, _, px) = paint(&v, 1920, 1080).expect("painted");
        // Inside the first tab, left of its name.
        assert_eq!(px[(80 * w + 84) as usize], [255; 4]);
    }

    /// How long a painting takes at the window sizes players use (#5116: at 4K it was the
    /// most of a present), and a checksum of each picture, so a faster painting can be
    /// shown to paint the same pixels. `cargo test --release -p larp-hle paint_times -- --ignored --nocapture`.
    #[test]
    #[ignore = "a measurement; run in release with --nocapture"]
    fn paint_times() {
        use std::hash::{Hash, Hasher};
        for (w, h) in [(1920, 1080), (2560, 1440), (3840, 2160), (3440, 1440)] {
            for ask in [false, true] {
                let v = sample(ask);
                let mut times: Vec<f64> = (0..15)
                    .map(|_| {
                        let at = std::time::Instant::now();
                        std::hint::black_box(paint(&v, w, h));
                        at.elapsed().as_secs_f64() * 1000.0
                    })
                    .collect();
                times.sort_by(f64::total_cmp);
                let (_, _, px) = paint(&v, w, h).unwrap();
                let mut sum = std::collections::hash_map::DefaultHasher::new();
                px.hash(&mut sum);
                println!("{w}x{h} ask_reset={ask}: median {:.2} ms, best {:.2} ms, checksum {:016x}", times[7], times[0], sum.finish());
            }
        }
    }

    /// A picture of the look in `LARP_MENU_SHOT` (a .ppm file), to compare with Darner's.
    #[test]
    #[ignore = "writes a picture; run with LARP_MENU_SHOT"]
    fn look_picture() {
        let Some(path) = std::env::var_os("LARP_MENU_SHOT") else { return };
        save_picture(&sample(false), path);
    }

    #[test]
    #[ignore = "writes a picture; run with LARP_MENU_SHOT"]
    fn look_picture_russian() {
        let Some(path) = std::env::var_os("LARP_MENU_SHOT") else { return };
        save_picture(&russian_sample(), path);
    }

    fn save_picture(view: &View, path: std::ffi::OsString) {
        let (w, h, px) = paint(view, 1920, 1080).unwrap();
        let mut ppm = format!("P6\n{w} {h}\n255\n").into_bytes();
        for p in px {
            ppm.extend_from_slice(&p[..3]);
        }
        std::fs::write(path, ppm).unwrap();
    }
}
