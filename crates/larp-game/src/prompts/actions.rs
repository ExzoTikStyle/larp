use std::collections::{HashMap, HashSet};
use std::sync::{Arc, OnceLock, RwLock};
use std::sync::atomic::{AtomicBool, Ordering};

use larp_formats::gfx;

use super::{BLACK, Glyph, Refusal, WHITE, cap, icon_number, label, parameter_label, read_icons};

pub(super) const FIRST_ICON: u32 = 1024;
pub(super) const MOUSE_LEFT: u32 = 0x1000;
const GYM_SPACE_ICON: u32 = 10003;
const UNBOUND_ICON: u32 = 8192;
pub(super) const MOVE_CLUSTER: u32 = 0x2000;
const LOOK_CLUSTER: u32 = 0x2001;
const UP_DOWN_ICON: u32 = 0x2002;
const SCROLL_ICON: u32 = 0x2003;
pub(super) const MAX_ICONS: usize = 6;

struct Bindings {
    sources: RwLock<Arc<HashMap<u32, Vec<u32>>>>,
    active: fn() -> bool,
}

impl Bindings {
    fn replace(&self, bindings: Vec<(u32, Vec<u32>)>) {
        *self.sources.write().unwrap_or_else(|e| e.into_inner()) = Arc::new(bindings.into_iter().collect());
    }

    fn snapshot(&self) -> Arc<HashMap<u32, Vec<u32>>> {
        self.sources.read().unwrap_or_else(|e| e.into_inner()).clone()
    }
}

static BINDINGS: OnceLock<Bindings> = OnceLock::new();
static DRAWN: OnceLock<HashSet<u32>> = OnceLock::new();
static READY: AtomicBool = AtomicBool::new(false);
static MINIGAME_TRIGGER: AtomicBool = AtomicBool::new(false);
static GYM_SPACE: AtomicBool = AtomicBool::new(false);
static MEDITATION: AtomicBool = AtomicBool::new(false);
static GRAPPLE_COUNTER: AtomicBool = AtomicBool::new(false);
static POOL_PLACEMENT: AtomicBool = AtomicBool::new(false);
static RADAR_LOCATION: AtomicBool = AtomicBool::new(false);
static WHEEL_HEAL_PROMPT: AtomicBool = AtomicBool::new(false);
static AIRCRAFT_PROMPTS: AtomicBool = AtomicBool::new(false);
static VEHICLE_REGISTRATION: AtomicBool = AtomicBool::new(false);
static PHONE_BUTTONS: RwLock<Option<[u32; 4]>> = RwLock::new(None);
static PHOTO_BUTTONS: RwLock<Option<[u32; 8]>> = RwLock::new(None);
static FISHING_ACTIONS: RwLock<Option<[u32; 3]>> = RwLock::new(None);
static VEHICLE_AUDIO_ACTIONS: RwLock<Option<[u32; 6]>> = RwLock::new(None);

pub fn use_action_keys(bindings: Vec<(u32, Vec<u32>)>, active: fn() -> bool) -> bool {
    BINDINGS.set(Bindings { sources: RwLock::new(Arc::new(bindings.into_iter().collect())), active }).is_ok()
}

pub fn update_action_keys(bindings: Vec<(u32, Vec<u32>)>) -> bool {
    let Some(current) = BINDINGS.get() else { return false };
    current.replace(bindings);
    true
}

pub fn phone_button_actions(actions: Option<[u32; 4]>) {
    *PHONE_BUTTONS.write().unwrap_or_else(|e| e.into_inner()) = actions;
}

pub fn fishing_actions(actions: Option<[u32; 3]>) {
    *FISHING_ACTIONS.write().unwrap_or_else(|e| e.into_inner()) = actions;
}

pub fn photo_button_actions(actions: Option<[u32; 8]>) {
    *PHOTO_BUTTONS.write().unwrap_or_else(|e| e.into_inner()) = actions;
}

pub fn vehicle_audio_actions(actions: Option<[u32; 6]>) {
    *VEHICLE_AUDIO_ACTIONS.write().unwrap_or_else(|e| e.into_inner()) = actions;
}

pub fn vehicle_registration_prompt(active: bool) { VEHICLE_REGISTRATION.store(active, Ordering::Release); }

pub fn aircraft_prompts(active: bool) { AIRCRAFT_PROMPTS.store(active, Ordering::Release); }

pub fn wheel_heal_prompt(active: bool) { WHEEL_HEAL_PROMPT.store(active, Ordering::Release); }

pub fn radar_location_prompt(active: bool) { RADAR_LOCATION.store(active, Ordering::Release); }

pub fn minigame_trigger_prompt(active: bool) {
    MINIGAME_TRIGGER.store(active, Ordering::Release);
}

pub fn gym_space_prompt(active: bool) { GYM_SPACE.store(active, Ordering::Release); }
pub fn meditation_prompt(active: bool) { MEDITATION.store(active, Ordering::Release); }

pub(super) fn meditation_active() -> bool {
    MEDITATION.load(Ordering::Acquire) && READY.load(Ordering::Acquire)
        && BINDINGS.get().is_some_and(|bindings| (bindings.active)())
}
pub fn grapple_counter_prompt(active: bool) { GRAPPLE_COUNTER.store(active, Ordering::Release); }
pub fn pool_placement_prompt(active: bool) { POOL_PLACEMENT.store(active, Ordering::Release); }

pub(super) fn gym_space_active() -> bool {
    GYM_SPACE.load(Ordering::Acquire)
        && READY.load(Ordering::Acquire)
        && BINDINGS.get().is_some_and(|bindings| (bindings.active)())
}

pub(super) fn minigame_trigger_active() -> bool {
    MINIGAME_TRIGGER.load(Ordering::Acquire)
        && READY.load(Ordering::Acquire)
        && BINDINGS.get().is_some_and(|bindings| (bindings.active)())
}

pub(super) fn configured() -> bool { BINDINGS.get().is_some() }

pub(super) fn set_ready(ready: bool) { READY.store(ready, Ordering::Release); }

fn parameters() -> impl Iterator<Item = u32> {
    (0..=0xff).chain([0x1000, 0x1001, 0x1002, 0x1003, 0x1004, 0x1008, 0x1009, 0x100a, 0x100b])
}

fn polygon(points: &[(i32, i32)]) -> gfx::Contour {
    let point = |(x, y)| gfx::Point { x, y };
    gfx::Contour { start: point(points[0]), edges: points[1..].iter().copied().chain([points[0]]).map(|p| gfx::Edge::Line(point(p))).collect() }
}

fn mouse_shapes(parameter: u32) -> Option<Vec<gfx::ShapeBody>> {
    let vk = match parameter {
        0x1000 => Some(0x01), 0x1001 => Some(0x02), 0x1002 => Some(0x04),
        0x1003 => Some(0x05), 0x1004 => Some(0x06), _ => None,
    };
    if let Some(vk) = vk {
        let button = super::mouse_icons::MouseButton::from_virtual_key(vk)?;
        return super::mouse_icons::render_mouse_icon(button, &[0, 0, 0]);
    }
    let directions: &[bool] = match parameter { 0x1008 => &[true], 0x1009 => &[false], SCROLL_ICON => &[true, false], _ => return None };
    let mouse = super::mouse_icons::layers(super::mouse_icons::MouseButton::Middle);
    let scale = |contour: &gfx::Contour| contour.map(|point| gfx::Point {
        x: 640 + (point.x - 640) * 7 / 10,
        y: 640 + (point.y - 640) * 7 / 10,
    });
    let mut casing: Vec<_> = mouse.casing.iter().map(scale).collect();
    let panels: Vec<_> = mouse.inactive.iter().map(scale).collect();
    let mut active: Vec<_> = mouse.active.iter().map(scale).collect();
    for &up in directions {
        let (outer, inner) = if up {
            (polygon(&[(640, 32), (430, 190), (850, 190)]), polygon(&[(640, 68), (512, 166), (768, 166)]))
        } else {
            (polygon(&[(430, 1090), (640, 1248), (850, 1090)]), polygon(&[(512, 1114), (640, 1212), (768, 1114)]))
        };
        casing.push(outer);
        active.push(inner);
    }
    Some(vec![
        gfx::shape(0, super::mouse_icons::CASING_BLACK, &casing)?,
        gfx::shape(0, super::mouse_icons::INACTIVE_WHITE, &panels)?,
        gfx::shape(0, super::mouse_icons::ACCENT_PINK, &active)?,
    ])
}

fn key_cluster(letters: [char; 4], glyphs: &HashMap<char, Glyph>) -> Option<Vec<gfx::ShapeBody>> {
    let positions = [(460, 260), (70, 640), (460, 640), (850, 640)];
    let mut caps = Vec::new();
    let mut ink = Vec::new();
    for (letter, (x, y)) in letters.into_iter().zip(positions) {
        caps.push(cap().map(|point| gfx::Point {
            x: x + (point.x - super::CAP_MARGIN_TWIPS) * 360 / (super::CELL_TWIPS - 2 * super::CAP_MARGIN_TWIPS),
            y: y + (point.y - super::CAP_MARGIN_TWIPS) * 360 / (super::CELL_TWIPS - 2 * super::CAP_MARGIN_TWIPS),
        }));
        let text = letter.to_string();
        for contour in label(&[&text], glyphs)? {
            ink.push(contour.map(|point| gfx::Point { x: x + point.x * 360 / 1280, y: y + (point.y - 640) * 500 / 1280 + 180 }));
        }
    }
    Some(vec![gfx::shape(0, WHITE, &caps)?, gfx::shape(0, BLACK, &ink)?])
}

fn draw(movie: &[u8], glyph: &dyn Fn(char) -> Option<Glyph>) -> Result<(Vec<u8>, HashSet<u32>), Refusal> {
    let icons = read_icons(movie)?;
    let classes = icons.movie.classes().ok_or(Refusal::Unreadable)?;
    let prefix = classes.iter().find_map(|(_, name)| {
        (icon_number(name) == Some(33)).then(|| {
            let end = name.iter().rposition(|&b| b == b'_')? + 1;
            std::str::from_utf8(name.get(..end)?).ok()
        }).flatten()
    }).ok_or(Refusal::Unreadable)?;
    let mut glyphs = HashMap::new();
    let mut asked = HashSet::new();
    let labels: Vec<_> = parameters().filter_map(|parameter| Some((parameter, parameter_label(parameter)?))).collect();
    for character in labels.iter().flat_map(|(_, text)| text.chars()).chain("--".chars()) {
        if asked.insert(character) && let Some(shape) = glyph(character) {
            glyphs.insert(character, shape);
        }
    }
    let mut symbols = Vec::new();
    let mut drawn = HashSet::new();
    for (parameter, text) in labels {
        if parameter == 0x20 {
            let shapes = vec![
                gfx::shape(0, WHITE, &[cap()]).ok_or(Refusal::Unreadable)?,
                gfx::shape(0, BLACK, &[super::space_symbol()]).ok_or(Refusal::Unreadable)?,
            ];
            symbols.push((format!("{prefix}{}", FIRST_ICON + parameter), shapes));
            drawn.insert(parameter);
            continue;
        }
        if let Some(shapes) = mouse_shapes(parameter) {
            symbols.push((format!("{prefix}{}", FIRST_ICON + parameter), shapes));
            drawn.insert(parameter);
            continue;
        }
        let text = text.replace(' ', "\n");
        let Some(contours) = label(&[&text], &glyphs) else { continue };
        let shapes = vec![
            gfx::shape(0, WHITE, &[cap()]).ok_or(Refusal::Unreadable)?,
            gfx::shape(0, BLACK, &contours).ok_or(Refusal::Unreadable)?,
        ];
        symbols.push((format!("{prefix}{}", FIRST_ICON + parameter), shapes));
        drawn.insert(parameter);
    }
    if let Some(shapes) = mouse_shapes(SCROLL_ICON) {
        symbols.push((format!("{prefix}{}", FIRST_ICON + SCROLL_ICON), shapes));
        drawn.insert(SCROLL_ICON);
    }
    for (parameter, letters) in [(MOVE_CLUSTER, ['W', 'A', 'S', 'D']), (LOOK_CLUSTER, ['I', 'J', 'K', 'L'])] {
        if let Some(shapes) = key_cluster(letters, &glyphs) {
            symbols.push((format!("{prefix}{}", FIRST_ICON + parameter), shapes));
            drawn.insert(parameter);
        }
    }
    let up_down = polygon(&[(640, 200), (410, 450), (525, 450), (525, 830), (410, 830), (640, 1080), (870, 830), (755, 830), (755, 450), (870, 450)]);
    symbols.push((format!("{prefix}{}", FIRST_ICON + UP_DOWN_ICON), vec![
        gfx::shape(0, WHITE, &[cap()]).ok_or(Refusal::Unreadable)?,
        gfx::shape(0, BLACK, &[up_down]).ok_or(Refusal::Unreadable)?,
    ]));
    drawn.insert(UP_DOWN_ICON);
    let contours = label(&["--"], &glyphs).ok_or(Refusal::NothingDrawn)?;
    symbols.push((format!("{prefix}{UNBOUND_ICON}"), vec![
        gfx::shape(0, WHITE, &[cap()]).ok_or(Refusal::Unreadable)?,
        gfx::shape(0, BLACK, &contours).ok_or(Refusal::Unreadable)?,
    ]));
    let movie = icons.movie.append_symbols(&symbols).ok_or(Refusal::Unreadable)?;
    Ok((movie, drawn))
}

pub(super) fn key_caps(movie: &[u8], glyph: &dyn Fn(char) -> Option<Glyph>) -> Result<Vec<u8>, Refusal> {
    let (movie, drawn) = draw(movie, glyph)?;
    tracing::info!(labels = drawn.len(), "prompts: keyboard keycap symbols added; original controller symbols retained");
    let _ = DRAWN.set(drawn);
    Ok(movie)
}

fn action_hash(token: &[u8]) -> Option<u32> {
    let digits = token.strip_prefix(b"INPUTHC_0x")?;
    if digits.len() != 8 || !digits.iter().all(u8::is_ascii_hexdigit) { return None; }
    u32::from_str_radix(std::str::from_utf8(digits).ok()?, 16).ok()
}

fn select(
    token: &[u8], bindings: &HashMap<u32, Vec<u32>>, drawn: &HashSet<u32>,
    mut group: impl FnMut(&[u8]) -> Option<Vec<u32>>,
) -> Option<Vec<u32>> {
    let mut icons = Vec::new();
    let mut any_action = false;
    for part in token.split(|&b| b == b',') {
        if part.strip_prefix(b"INPUT_").is_some_and(|s| !s.is_empty() && s.iter().all(u8::is_ascii_digit)) { return None; }
        let hashes = if part.starts_with(b"INPUTHC_") {
            vec![action_hash(part)?]
        } else if part.starts_with(b"ACTION") || part.starts_with(b"INPUT") {
            group(part)?
        } else { return None };
        for hash in hashes {
            let sources = bindings.get(&hash)?;
            any_action = true;
            for parameter in sources {
                if !drawn.contains(parameter) { return None; }
                let icon = FIRST_ICON + parameter;
                if !icons.contains(&icon) && icons.len() < MAX_ICONS { icons.push(icon); }
            }
        }
    }
    if !any_action { return None; }
    if icons.is_empty() { icons.push(UNBOUND_ICON); }
    Some(icons)
}

pub(super) fn input_icons(token: &[u8], mut group: impl FnMut(&[u8]) -> Option<Vec<u32>>) -> Option<Vec<u32>> {
    let bindings = BINDINGS.get()?;
    if !READY.load(Ordering::Acquire) || !(bindings.active)() { return None; }
    let sources = bindings.snapshot();
    if meditation_active() {
        let icon = match token { b"INPUT_35" => Some(10009), b"INPUT_37" => Some(10010), b"INPUT_16" => Some(10011), b"INPUT_25" => Some(10012), b"INPUT_17" => Some(10013), b"INPUT_26" => Some(10014), _ => None };
        if let Some(icon) = icon { return Some(vec![icon]); }
    }
    if token == b"INPUT_32" && GRAPPLE_COUNTER.load(Ordering::Acquire) && DRAWN.get()?.contains(&MOUSE_LEFT) { return Some(vec![10008]); }
    if POOL_PLACEMENT.load(Ordering::Acquire) && DRAWN.get()?.contains(&MOVE_CLUSTER) {
        let number = match token { b"INPUT_16" => Some(10004), b"INPUT_17" => Some(10005), b"INPUT_20" => Some(10006), b"INPUT_58" => Some(10007), _ => None };
        if let Some(number) = number { return Some(vec![number]); }
    }
    if let Some(icons) = aircraft_selection(token, AIRCRAFT_PROMPTS.load(Ordering::Acquire), &sources, DRAWN.get()?) { return Some(icons); }
    if let Some(icons) = wheel_heal_selection(token, WHEEL_HEAL_PROMPT.load(Ordering::Acquire), &sources, DRAWN.get()?) { return Some(icons); }
    if token == b"INPUT_37" && minigame_trigger_active() && DRAWN.get()?.contains(&MOUSE_LEFT) {
        return Some(vec![FIRST_ICON + MOUSE_LEFT]);
    }
    if token == b"INPUT_30" && gym_space_active() && DRAWN.get()?.contains(&0x20) {
        return Some(vec![GYM_SPACE_ICON]);
    }
    let phone = *PHONE_BUTTONS.read().unwrap_or_else(|e| e.into_inner());
    if let Some(icons) = phone_literal(token, phone, &sources, DRAWN.get()?) { return Some(icons); }
    let fishing = *FISHING_ACTIONS.read().unwrap_or_else(|e| e.into_inner());
    if let Some(icons) = fishing_group(token, fishing, DRAWN.get()?, &mut group) { return Some(icons); }
    let photo = *PHOTO_BUTTONS.read().unwrap_or_else(|e| e.into_inner());
    if let Some(icons) = photo_literal(token, photo, &sources, DRAWN.get()?) { return Some(icons); }
    if let Some(icons) = photo_group(token, photo, &sources, DRAWN.get()?, &mut group) { return Some(icons); }
    let vehicle = *VEHICLE_AUDIO_ACTIONS.read().unwrap_or_else(|e| e.into_inner());
    if let Some(icons) = vehicle_audio_token(token, vehicle, &sources, DRAWN.get()?, &mut group) { return Some(icons); }
    select(token, &sources, DRAWN.get()?, group)
}

fn wheel_heal_selection(token: &[u8], active: bool, bindings: &HashMap<u32, Vec<u32>>, drawn: &HashSet<u32>) -> Option<Vec<u32>> {
    if !active || !matches!(token, b"INPUT_GAME_MENU_OPTION" | b"INPUTHC_0xfbd7b3e6") { return None; }
    select(b"INPUTHC_0x4fa794df", bindings, drawn, |_| None)
}

fn vehicle_audio_token(token: &[u8], actions: Option<[u32; 6]>, bindings: &HashMap<u32, Vec<u32>>, drawn: &HashSet<u32>, group: &mut impl FnMut(&[u8]) -> Option<Vec<u32>>) -> Option<Vec<u32>> {
    let actions = actions?;
    for part in token.split(|&byte| byte == b',') {
        if matches!(part, b"INPUT_21" | b"INPUT_22" | b"INPUT_27") { continue; }
        let hashes = if part.starts_with(b"INPUTHC_") { vec![action_hash(part)?] }
            else if part.starts_with(b"ACTION") || part.starts_with(b"INPUT") { group(part)? }
            else { return None };
        if hashes.is_empty() || hashes.iter().any(|hash| !actions.contains(hash)) { return None; }
    }
    vehicle_audio_keys(actions, bindings, drawn)
}

fn vehicle_audio_keys(actions: [u32; 6], bindings: &HashMap<u32, Vec<u32>>, drawn: &HashSet<u32>) -> Option<Vec<u32>> {
    let up = bindings.get(&actions[1])?;
    let down = bindings.get(&actions[2])?;
    if up.as_slice() == [0x26] && down.as_slice() == [0x28] && drawn.contains(&UP_DOWN_ICON) {
        return Some(vec![FIRST_ICON + UP_DOWN_ICON]);
    }
    let mut icons = Vec::new();
    for source in up.iter().chain(down) {
        if !drawn.contains(source) { return None; }
        let icon = FIRST_ICON + source;
        if !icons.contains(&icon) && icons.len() < MAX_ICONS { icons.push(icon); }
    }
    if icons.is_empty() { icons.push(UNBOUND_ICON); }
    Some(icons)
}

fn aircraft_selection(token: &[u8], active: bool, bindings: &HashMap<u32, Vec<u32>>, drawn: &HashSet<u32>) -> Option<Vec<u32>> {
    if !active { return None; }
    let mut icons = Vec::new();
    for part in token.split(|&b| b == b',') {
        let source = if part.eq_ignore_ascii_case(b"INPUT_VEH_PLANE_THROTTLE_UP") || part.eq_ignore_ascii_case(b"INPUTHC_0x0a51c67e") {
            b"INPUTHC_0x7232bab3".as_slice()
        } else if part.eq_ignore_ascii_case(b"INPUT_VEH_PLANE_PITCH_UP_ONLY") || part.eq_ignore_ascii_case(b"INPUTHC_0x6a924faf") {
            b"INPUTHC_0x6280ba1a".as_slice()
        } else if part.eq_ignore_ascii_case(b"INPUT_VEH_PLANE_YAW_LEFT") || part.eq_ignore_ascii_case(b"INPUTHC_0xa8d423c5") {
            b"INPUTHC_0x31589ad1".as_slice()
        } else if part.eq_ignore_ascii_case(b"INPUT_VEH_PLANE_YAW_RIGHT") || part.eq_ignore_ascii_case(b"INPUTHC_0x74906321") {
            b"INPUTHC_0xbd143fc6".as_slice()
        } else { return None };
        for icon in select(source, bindings, drawn, |_| None)? {
            if !icons.contains(&icon) && icons.len() < MAX_ICONS { icons.push(icon); }
        }
    }
    Some(icons)
}

pub(super) fn vehicle_registration_icons(original: &[u32]) -> Option<Vec<u32>> {
    let bindings = BINDINGS.get()?;
    if !READY.load(Ordering::Acquire) || !VEHICLE_REGISTRATION.load(Ordering::Acquire) || !(bindings.active)() { return None; }
    vehicle_registration_selection(original)
}

fn vehicle_registration_selection(original: &[u32]) -> Option<Vec<u32>> {
    let mut changed = false;
    let result = original.iter().map(|&id| match id {
        31 => { changed = true; 10000 },
        34 => { changed = true; 10001 },
        36 => { changed = true; 10002 },
        _ => id,
    }).collect();
    changed.then_some(result)
}

pub(super) fn radar_location_original_icons(original: &[u32]) -> Option<Vec<u32>> {
    let bindings = BINDINGS.get()?;
    if !READY.load(Ordering::Acquire) || !(bindings.active)() || !RADAR_LOCATION.load(Ordering::Acquire) { return None; }
    let drawn = DRAWN.get()?;
    radar_location_selection(original, drawn)
}

fn radar_location_selection(original: &[u32], drawn: &HashSet<u32>) -> Option<Vec<u32>> {
    if !original.iter().any(|id| matches!(id, 25 | 39)) { return None; }
    let mut result = Vec::new();
    for &id in original {
        let parameter = match id { 25 => MOUSE_LEFT, 39 => u32::from(b'M'), _ => { result.push(id); continue; } };
        if !drawn.contains(&parameter) { return None; }
        result.push(FIRST_ICON + parameter);
    }
    Some(result)
}

pub(super) fn minigame_trigger_original_icons(original: &[u32]) -> Option<Vec<u32>> {
    minigame_trigger_original_selection(original, minigame_trigger_active(), DRAWN.get()?)
}

pub(super) fn meditation_original_icons(original: &[u32]) -> Option<Vec<u32>> {
    meditation_original_selection(original, meditation_active())
}

fn meditation_original_selection(original: &[u32], active: bool) -> Option<Vec<u32>> {
    if !active { return None; }
    let mut changed = false;
    let result = original.iter().map(|&icon| match icon {
        35 => { changed = true; 10009 }, 37 => { changed = true; 10010 },
        16 => { changed = true; 10011 }, 25 => { changed = true; 10012 },
        17 => { changed = true; 10013 }, 26 => { changed = true; 10014 },
        _ => icon,
    }).collect();
    changed.then_some(result)
}

pub(super) fn grapple_counter_original_icons(original: &[u32]) -> Option<Vec<u32>> {
    let bindings = BINDINGS.get()?;
    grapple_counter_selection(original, READY.load(Ordering::Acquire) && (bindings.active)() && GRAPPLE_COUNTER.load(Ordering::Acquire), DRAWN.get()?)
}

fn grapple_counter_selection(original: &[u32], active: bool, drawn: &HashSet<u32>) -> Option<Vec<u32>> {
    if !active || !drawn.contains(&MOUSE_LEFT) || !original.contains(&32) { return None; }
    Some(original.iter().map(|&icon| if icon == 32 { 10008 } else { icon }).collect())
}

pub(super) fn pool_placement_original_icons(original: &[u32]) -> Option<Vec<u32>> {
    let bindings = BINDINGS.get()?;
    if !READY.load(Ordering::Acquire) || !(bindings.active)() || !POOL_PLACEMENT.load(Ordering::Acquire) || !DRAWN.get()?.contains(&MOVE_CLUSTER) { return None; }
    let mut changed = false;
    let result = original.iter().map(|&icon| match icon {
        16 => { changed = true; 10004 },
        17 => { changed = true; 10005 },
        20 => { changed = true; 10006 },
        58 => { changed = true; 10007 },
        _ => icon,
    }).collect();
    changed.then_some(result)
}

pub(super) fn gym_space_original_icons(original: &[u32]) -> Option<Vec<u32>> {
    gym_space_original_selection(original, gym_space_active(), DRAWN.get()?)
}

fn gym_space_original_selection(original: &[u32], active: bool, drawn: &HashSet<u32>) -> Option<Vec<u32>> {
    if !active || !drawn.contains(&0x20) || !original.contains(&30) { return None; }
    Some(original.iter().map(|&icon| if icon == 30 { GYM_SPACE_ICON } else { icon }).collect())
}

fn minigame_trigger_original_selection(original: &[u32], active: bool, drawn: &HashSet<u32>) -> Option<Vec<u32>> {
    if !active || !drawn.contains(&MOUSE_LEFT) || !original.contains(&37) { return None; }
    Some(original.iter().map(|&icon| if icon == 37 { FIRST_ICON + MOUSE_LEFT } else { icon }).collect())
}

pub(super) fn vehicle_audio_original_icons(original: &[u32]) -> Option<Vec<u32>> {
    let bindings = BINDINGS.get()?;
    if !READY.load(Ordering::Acquire) || !(bindings.active)() { return None; }
    let vehicle = *VEHICLE_AUDIO_ACTIONS.read().unwrap_or_else(|e| e.into_inner());
    vehicle_audio_original_selection(original, vehicle, &bindings.snapshot(), DRAWN.get()?)
}

fn vehicle_audio_original_selection(original: &[u32], actions: Option<[u32; 6]>, bindings: &HashMap<u32, Vec<u32>>, drawn: &HashSet<u32>) -> Option<Vec<u32>> {
    if !original.iter().any(|icon| matches!(icon, 21 | 22 | 27)) { return None; }
    let replacement = vehicle_audio_keys(actions?, bindings, drawn)?;
    let mut result = Vec::new();
    for &icon in original {
        let ids = if matches!(icon, 21 | 22 | 27) { replacement.as_slice() } else { std::slice::from_ref(&icon) };
        for &id in ids {
            if !result.contains(&id) && result.len() < MAX_ICONS { result.push(id); }
        }
    }
    Some(result)
}

pub(super) fn photo_original_icons(original: &[u32]) -> Option<Vec<u32>> {
    let bindings = BINDINGS.get()?;
    if !READY.load(Ordering::Acquire) || !(bindings.active)() { return None; }
    let photo = *PHOTO_BUTTONS.read().unwrap_or_else(|e| e.into_inner());
    photo_original_selection(original, photo, &bindings.snapshot(), DRAWN.get()?)
}

pub(super) fn phone_original_icons(original: &[u32]) -> Option<Vec<u32>> {
    let bindings = BINDINGS.get()?;
    if !READY.load(Ordering::Acquire) || !(bindings.active)() { return None; }
    let phone = *PHONE_BUTTONS.read().unwrap_or_else(|e| e.into_inner());
    phone_original_selection(original, phone, &bindings.snapshot(), DRAWN.get()?)
}

fn phone_original_selection(original: &[u32], phone: Option<[u32; 4]>, bindings: &HashMap<u32, Vec<u32>>, drawn: &HashSet<u32>) -> Option<Vec<u32>> {
    phone?;
    let mut changed = false;
    let mut result = Vec::new();
    for &icon in original {
        let token = match icon { 21 => Some(b"INPUT_21".as_slice()), 22 => Some(b"INPUT_22".as_slice()), 27 => Some(b"INPUT_27".as_slice()), 34 => Some(b"INPUT_34".as_slice()), 36 => Some(b"INPUT_36".as_slice()), _ => None };
        if let Some(replacement) = token.and_then(|token| phone_literal(token, phone, bindings, drawn)) {
            changed = true;
            for id in replacement {
                if !result.contains(&id) && result.len() < MAX_ICONS { result.push(id); }
            }
        } else if result.len() < MAX_ICONS {
            result.push(icon);
        }
    }
    changed.then_some(result)
}

fn photo_original_selection(original: &[u32], photo: Option<[u32; 8]>, bindings: &HashMap<u32, Vec<u32>>, drawn: &HashSet<u32>) -> Option<Vec<u32>> {
    photo?;
    let mut changed = false;
    let mut result = Vec::new();
    for &icon in original {
        let token = match icon {
            16 | 17 | 20 | 58 => Some(b"INPUT_17".as_slice()),
            25 | 26 | 29 | 59 => Some(b"INPUT_26".as_slice()),
            35 => Some(b"INPUT_35".as_slice()),
            37 => Some(b"INPUT_37".as_slice()),
            _ => None,
        };
        if let Some(replacement) = token.and_then(|token| photo_literal(token, photo, bindings, drawn)) {
            changed = true;
            for id in replacement {
                if !result.contains(&id) && result.len() < MAX_ICONS { result.push(id); }
            }
        } else if result.len() < MAX_ICONS {
            result.push(icon);
        }
    }
    changed.then_some(result)
}

fn photo_literal(token: &[u8], actions: Option<[u32; 8]>, bindings: &HashMap<u32, Vec<u32>>, drawn: &HashSet<u32>) -> Option<Vec<u32>> {
    let actions = actions?;
    let axis_matches = |indices: [usize; 2], expected: [[u32; 2]; 2]| {
        indices.into_iter().zip(expected).all(|(index, want)| bindings.get(&actions[index]).is_some_and(|actual| actual.as_slice() == want))
    };
    let mut icons = Vec::new();
    for part in token.split(|&byte| byte == b',') {
        let cluster = match part {
            b"INPUT_16" | b"INPUT_17" | b"INPUT_18" | b"INPUT_19" | b"INPUT_20" => Some((MOVE_CLUSTER, [0, 1], [[b'D' as u32, b'A' as u32], [b'S' as u32, b'W' as u32]])),
            b"INPUT_25" | b"INPUT_26" | b"INPUT_27" | b"INPUT_28" | b"INPUT_29" => Some((LOOK_CLUSTER, [2, 3], [[b'L' as u32, b'J' as u32], [b'K' as u32, b'I' as u32]])),
            _ => None,
        };
        if let Some((parameter, indices, expected)) = cluster {
            if !drawn.contains(&parameter) || !axis_matches(indices, expected) { return None; }
            let icon = FIRST_ICON + parameter;
            if !icons.contains(&icon) && icons.len() < MAX_ICONS { icons.push(icon); }
            continue;
        }
        let index = match part { b"INPUT_35" => 4, b"INPUT_37" => 5, _ => return None };
        for source in bindings.get(&actions[index])? {
            if !drawn.contains(source) { return None; }
            let icon = FIRST_ICON + source;
            if !icons.contains(&icon) && icons.len() < MAX_ICONS { icons.push(icon); }
        }
    }
    if icons.is_empty() { icons.push(UNBOUND_ICON); }
    Some(icons)
}

fn fishing_group(token: &[u8], actions: Option<[u32; 3]>, drawn: &HashSet<u32>, group: &mut impl FnMut(&[u8]) -> Option<Vec<u32>>) -> Option<Vec<u32>> {
    let [x, y, down] = actions?;
    if !drawn.contains(&SCROLL_ICON) { return None; }
    let mut found = [false; 2];
    for part in token.split(|&b| b == b',') {
        let hashes = if part.starts_with(b"INPUTHC_") { vec![action_hash(part)?] }
            else if part.starts_with(b"ACTION") || part.starts_with(b"INPUT") { group(part)? }
            else { return None };
        if hashes.is_empty() || hashes.iter().any(|hash| *hash != x && *hash != y && *hash != down) { return None; }
        for hash in hashes { if hash == x { found[0] = true; } if hash == y || hash == down { found[1] = true; } }
    }
    found.into_iter().all(|v| v).then_some(vec![FIRST_ICON + SCROLL_ICON])
}

fn photo_group(token: &[u8], actions: Option<[u32; 8]>, bindings: &HashMap<u32, Vec<u32>>, drawn: &HashSet<u32>, group: &mut impl FnMut(&[u8]) -> Option<Vec<u32>>) -> Option<Vec<u32>> {
    let actions = actions?;
    if !token.starts_with(b"ACTION") || token.contains(&b',') { return None; }
    let hashes = group(token)?;
    let has_pair = |a: usize, b: usize| hashes.contains(&actions[a]) && hashes.contains(&actions[b]);
    let literal = if has_pair(0, 1) || has_pair(6, 7) { b"INPUT_17".as_slice() }
        else if has_pair(2, 3) { b"INPUT_26".as_slice() } else { return None };
    photo_literal(literal, Some(actions), bindings, drawn)
}

fn phone_literal(token: &[u8], actions: Option<[u32; 4]>, bindings: &HashMap<u32, Vec<u32>>, drawn: &HashSet<u32>) -> Option<Vec<u32>> {
    let actions = actions?;
    let mut icons = Vec::new();
    for part in token.split(|&byte| byte == b',') {
        let indices: &[usize] = match part { b"INPUT_34" => &[0], b"INPUT_36" => &[1], b"INPUT_21" => &[2], b"INPUT_22" => &[3], b"INPUT_27" => &[2, 3], _ => return None };
        for &index in indices {
            let sources = bindings.get(&actions[index])?;
            if sources.iter().any(|source| !drawn.contains(source)) { return None; }
            for source in sources {
                let icon = FIRST_ICON + source;
                if !icons.contains(&icon) && icons.len() < MAX_ICONS { icons.push(icon); }
            }
        }
    }
    if icons.is_empty() { icons.push(UNBOUND_ICON); }
    Some(icons)
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::{fixtures::{icon_movie, known_icons}, Glyph};
    use larp_formats::gfx::{Contour, Edge};

    #[test]
    fn meditation_icons_only_change_in_active_keyboard_mode() {
        let original = [35, 37, 16, 25, 17, 26, 30];
        assert_eq!(meditation_original_selection(&original, false), None);
        assert_eq!(meditation_original_selection(&original, true), Some(vec![10009, 10010, 10011, 10012, 10013, 10014, 30]));
        assert_eq!(meditation_original_selection(&[30], true), None);
    }

    #[test]
    fn space_icon_is_drawn_without_font_glyphs() {
        let original = icon_movie(&known_icons());
        let (movie, drawn) = draw(&original, &|c| if c == '-' { square(c) } else { None }).unwrap();
        assert!(drawn.contains(&0x20));
        let movie = gfx::Movie::parse(&movie).unwrap();
        let (id, _) = movie.classes().unwrap().into_iter().find(|(_, name)| icon_number(name) == Some(FIRST_ICON + 0x20)).unwrap();
        let sprite = movie.sprites().unwrap().into_iter().find(|sprite| sprite.id == id).unwrap();
        assert_eq!(sprite.placements.len(), 2);
    }

    #[test]
    fn mouse_buttons_and_wheels_use_vector_shapes() {
        use super::super::mouse_icons::{MouseButton, render_mouse_icon};
        for (parameter, button) in [(0x1000, MouseButton::Left), (0x1001, MouseButton::Right),
            (0x1002, MouseButton::Middle), (0x1003, MouseButton::Back), (0x1004, MouseButton::Forward)] {
            assert_eq!(mouse_shapes(parameter), render_mouse_icon(button, &[0, 0, 0]));
        }
        for parameter in [0x1008, 0x1009] { assert_eq!(mouse_shapes(parameter).unwrap().len(), 3); }
        assert_ne!(mouse_shapes(0x1008), mouse_shapes(0x1009));
        assert!(mouse_shapes(0x1005).is_none());
    }

    #[test]
    fn vehicle_registration_icons_keep_controller_mappings() {
        assert_eq!(vehicle_registration_selection(&[31, 34, 36, 30]), Some(vec![10000, 10001, 10002, 30]));
        assert_eq!(vehicle_registration_selection(&[30]), None);
    }

    #[test]
    fn aircraft_prompts_follow_throttle_and_pitch_up_bindings() {
        let mut bindings = HashMap::from([(0x7232_bab3, vec![u32::from(b'W')]), (0x6280_ba1a, vec![u32::from(b'K')]),
            (0x3158_9ad1, vec![u32::from(b'A')]), (0xbd14_3fc6, vec![u32::from(b'D')])]);
        let drawn = HashSet::from([u32::from(b'W'), u32::from(b'K'), u32::from(b'Z'), u32::from(b'A'), u32::from(b'D')]);
        for token in [b"INPUT_VEH_PLANE_THROTTLE_UP".as_slice(), b"INPUTHC_0x0a51c67e".as_slice()] {
            assert_eq!(aircraft_selection(token, true, &bindings, &drawn), Some(vec![FIRST_ICON + u32::from(b'W')]));
            assert_eq!(aircraft_selection(token, false, &bindings, &drawn), None);
        }
        assert_eq!(aircraft_selection(b"INPUT_VEH_PLANE_PITCH_UP_ONLY", true, &bindings, &drawn), Some(vec![FIRST_ICON + u32::from(b'K')]));
        assert_eq!(aircraft_selection(b"INPUTHC_0x6a924faf", true, &bindings, &drawn), Some(vec![FIRST_ICON + u32::from(b'K')]));
        bindings.insert(0x6280_ba1a, vec![u32::from(b'Z')]);
        assert_eq!(aircraft_selection(b"INPUT_VEH_PLANE_PITCH_UP_ONLY", true, &bindings, &drawn), Some(vec![FIRST_ICON + u32::from(b'Z')]));
        assert_eq!(aircraft_selection(b"INPUT_VEH_PLANE_YAW_LEFT,INPUT_VEH_PLANE_YAW_RIGHT", true, &bindings, &drawn), Some(vec![FIRST_ICON + u32::from(b'A'), FIRST_ICON + u32::from(b'D')]));
        assert_eq!(aircraft_selection(b"INPUTHC_0xa8d423c5", true, &bindings, &drawn), Some(vec![FIRST_ICON + u32::from(b'A')]));
        assert_eq!(aircraft_selection(b"INPUTHC_0x74906321", true, &bindings, &drawn), Some(vec![FIRST_ICON + u32::from(b'D')]));
        assert_eq!(aircraft_selection(b"INPUT_ATTACK", true, &bindings, &drawn), None);
    }

    #[test]
    fn wheel_healing_prompt_follows_the_actual_shortcut_binding() {
        let mut bindings = HashMap::from([(0x4fa7_94df, vec![u32::from(b'R')]), (0xfbd7_b3e6, vec![0x20])]);
        let drawn = HashSet::from([u32::from(b'R'), u32::from(b'Z'), 0x20]);
        for token in [b"INPUT_GAME_MENU_OPTION".as_slice(), b"INPUTHC_0xfbd7b3e6".as_slice()] {
            assert_eq!(wheel_heal_selection(token, true, &bindings, &drawn), Some(vec![FIRST_ICON + u32::from(b'R')]));
            assert_eq!(wheel_heal_selection(token, false, &bindings, &drawn), None);
        }
        bindings.insert(0x4fa7_94df, vec![u32::from(b'Z')]);
        assert_eq!(wheel_heal_selection(b"INPUT_GAME_MENU_OPTION", true, &bindings, &drawn), Some(vec![FIRST_ICON + u32::from(b'Z')]));
        assert_eq!(wheel_heal_selection(b"INPUT_GAME_MENU_ACCEPT", true, &bindings, &drawn), None);
    }

    #[test]
    fn radar_location_icons_follow_view_and_stick_click() {
        let drawn = HashSet::from([MOUSE_LEFT, u32::from(b'M')]);
        assert_eq!(radar_location_selection(&[39, 25], &drawn), Some(vec![FIRST_ICON + u32::from(b'M'), FIRST_ICON + MOUSE_LEFT]));
        assert_eq!(radar_location_selection(&[30], &drawn), None);
    }

    #[test]
    fn minigame_trigger_replaces_only_the_right_trigger_icon() {
        let drawn = HashSet::from([MOUSE_LEFT]);
        assert_eq!(minigame_trigger_original_selection(&[16, 37, 30], true, &drawn), Some(vec![16, FIRST_ICON + MOUSE_LEFT, 30]));
        assert_eq!(minigame_trigger_original_selection(&[16, 37], false, &drawn), None);
        assert_eq!(minigame_trigger_original_selection(&[16, 37], true, &HashSet::new()), None);
        assert_eq!(minigame_trigger_original_selection(&[16], true, &drawn), None);
    }

    #[test]
    fn grapple_counter_replaces_only_the_x_icon() {
        let drawn = HashSet::from([MOUSE_LEFT]);
        assert_eq!(grapple_counter_selection(&[32, 30], true, &drawn), Some(vec![10008, 30]));
        assert_eq!(grapple_counter_selection(&[32], false, &drawn), None);
        assert_eq!(grapple_counter_selection(&[32], true, &HashSet::new()), None);
        assert_eq!(grapple_counter_selection(&[30], true, &drawn), None);
    }

    #[test]
    fn photo_literals_use_single_cluster_icons_and_configured_zoom_keys() {
        let ids = [1, 2, 3, 4, 5, 6, 7, 8];
        let bindings = HashMap::from([
            (1, vec![b'D' as u32, b'A' as u32]), (2, vec![b'S' as u32, b'W' as u32]),
            (3, vec![b'L' as u32, b'J' as u32]), (4, vec![b'K' as u32, b'I' as u32]),
            (5, vec![b'Q' as u32]), (6, vec![b'E' as u32]),
        ]);
        let drawn = HashSet::from([MOVE_CLUSTER, LOOK_CLUSTER, b'Q' as u32, b'E' as u32]);
        assert_eq!(photo_literal(b"INPUT_17", Some(ids), &bindings, &drawn), Some(vec![FIRST_ICON + MOVE_CLUSTER]));
        assert_eq!(photo_literal(b"INPUT_26", Some(ids), &bindings, &drawn), Some(vec![FIRST_ICON + LOOK_CLUSTER]));
        assert_eq!(photo_literal(b"INPUT_35,INPUT_37", Some(ids), &bindings, &drawn), Some(vec![FIRST_ICON + b'Q' as u32, FIRST_ICON + b'E' as u32]));
        assert_eq!(photo_literal(b"INPUT_17", None, &bindings, &drawn), None);
        assert_eq!(photo_group(b"ACTION_MOVEMENT", Some(ids), &bindings, &drawn, &mut |_| Some(vec![7, 8])), Some(vec![FIRST_ICON + MOVE_CLUSTER]));
        assert_eq!(photo_group(b"ACTION_LOOK", Some(ids), &bindings, &drawn, &mut |_| Some(vec![3, 4])), Some(vec![FIRST_ICON + LOOK_CLUSTER]));
        assert_eq!(photo_original_selection(&[35, 37], Some(ids), &bindings, &drawn), Some(vec![FIRST_ICON + b'Q' as u32, FIRST_ICON + b'E' as u32]));
        assert_eq!(photo_original_selection(&[17], Some(ids), &bindings, &drawn), Some(vec![FIRST_ICON + MOVE_CLUSTER]));
        assert_eq!(photo_original_selection(&[16], Some(ids), &bindings, &drawn), Some(vec![FIRST_ICON + MOVE_CLUSTER]));
        assert_eq!(photo_original_selection(&[26], Some(ids), &bindings, &drawn), Some(vec![FIRST_ICON + LOOK_CLUSTER]));
        assert_eq!(photo_original_selection(&[25], Some(ids), &bindings, &drawn), Some(vec![FIRST_ICON + LOOK_CLUSTER]));
        assert_eq!(photo_original_selection(&[30], Some(ids), &bindings, &drawn), None);
        assert_eq!(photo_original_selection(&[35], None, &bindings, &drawn), None);
        let mut changed = bindings.clone();
        changed.insert(1, vec![b'X' as u32]);
        assert_eq!(photo_literal(b"INPUT_17", Some(ids), &changed, &drawn), None);
    }

    #[test]
    fn photo_cluster_symbols_are_one_icon_each() {
        let original = icon_movie(&known_icons());
        let (redrawn, supported) = draw(&original, &square).unwrap();
        let movie = gfx::Movie::parse(&redrawn).unwrap();
        for parameter in [MOVE_CLUSTER, LOOK_CLUSTER, UP_DOWN_ICON] {
            assert!(supported.contains(&parameter));
            assert!(movie.classes().unwrap().iter().any(|(_, n)| icon_number(n) == Some(FIRST_ICON + parameter)));
        }
    }

    #[test]
    fn phone_literal_shoulders_use_the_current_tab_bindings_only_in_phone_mode() {
        let actions = [11, 12, 13, 14];
        let bindings = HashMap::from([(11, vec![u32::from(b'Q')]), (12, vec![u32::from(b'E')]), (13, vec![0x26]), (14, vec![0x28])]);
        let drawn = HashSet::from([u32::from(b'Q'), u32::from(b'E'), 0x26, 0x28]);
        assert_eq!(phone_literal(b"INPUT_34", Some(actions), &bindings, &drawn), Some(vec![FIRST_ICON + u32::from(b'Q')]));
        assert_eq!(phone_literal(b"INPUT_36", Some(actions), &bindings, &drawn), Some(vec![FIRST_ICON + u32::from(b'E')]));
        assert_eq!(phone_literal(b"INPUT_34,INPUT_36", Some(actions), &bindings, &drawn), Some(vec![FIRST_ICON + u32::from(b'Q'), FIRST_ICON + u32::from(b'E')]));
        assert_eq!(phone_original_selection(&[34, 36], Some(actions), &bindings, &drawn), Some(vec![FIRST_ICON + u32::from(b'Q'), FIRST_ICON + u32::from(b'E')]));
        assert_eq!(phone_original_selection(&[34, 30], Some(actions), &bindings, &drawn), Some(vec![FIRST_ICON + u32::from(b'Q'), 30]));
        assert_eq!(phone_literal(b"INPUT_27", Some(actions), &bindings, &drawn), Some(vec![FIRST_ICON + 0x26, FIRST_ICON + 0x28]));
        assert_eq!(phone_original_selection(&[21, 22], Some(actions), &bindings, &drawn), Some(vec![FIRST_ICON + 0x26, FIRST_ICON + 0x28]));
        assert_eq!(phone_original_selection(&[27], Some(actions), &bindings, &drawn), Some(vec![FIRST_ICON + 0x26, FIRST_ICON + 0x28]));
        assert_eq!(phone_original_selection(&[34, 36], None, &bindings, &drawn), None);
        assert_eq!(phone_original_selection(&[30], Some(actions), &bindings, &drawn), None);
        assert_eq!(phone_literal(b"INPUT_34", None, &bindings, &drawn), None);
        assert_eq!(phone_literal(b"INPUT_35", Some(actions), &bindings, &drawn), None);
    }

    #[test]
    fn vehicle_audio_vertical_prompt_uses_one_icon_and_respects_rebinding() {
        let actions = [1, 2, 3, 4, 5, 6];
        let mut bindings = HashMap::from([(2, vec![0x26]), (3, vec![0x28])]);
        let drawn = HashSet::from([UP_DOWN_ICON, 0x26, 0x28, u32::from(b'W'), u32::from(b'S')]);
        let combined = Some(vec![FIRST_ICON + UP_DOWN_ICON]);
        assert_eq!(vehicle_audio_token(b"INPUT_27", Some(actions), &bindings, &drawn, &mut |_| None), combined);
        assert_eq!(vehicle_audio_token(b"INPUTHC_0x00000001", Some(actions), &bindings, &drawn, &mut |_| None), combined);
        assert_eq!(vehicle_audio_token(b"ACTION_SCROLL", Some(actions), &bindings, &drawn, &mut |_| Some(vec![2, 3])), combined);
        assert_eq!(vehicle_audio_token(b"ACTION_OTHER", Some(actions), &bindings, &drawn, &mut |_| Some(vec![2, 7])), None);
        assert_eq!(vehicle_audio_token(b"INPUT_27", None, &bindings, &drawn, &mut |_| None), None);
        assert_eq!(vehicle_audio_original_selection(&[21, 22, 30], Some(actions), &bindings, &drawn), Some(vec![FIRST_ICON + UP_DOWN_ICON, 30]));
        assert_eq!(vehicle_audio_original_selection(&[27], None, &bindings, &drawn), None);
        assert_eq!(vehicle_audio_original_selection(&[30], Some(actions), &bindings, &drawn), None);
        bindings.insert(2, vec![u32::from(b'W')]);
        bindings.insert(3, vec![u32::from(b'S')]);
        assert_eq!(vehicle_audio_token(b"INPUT_27", Some(actions), &bindings, &drawn, &mut |_| None), Some(vec![FIRST_ICON + u32::from(b'W'), FIRST_ICON + u32::from(b'S')]));
    }

    fn square(_: char) -> Option<Glyph> {
        Some(Glyph {
            contours: vec![Contour { start: [0.0, 0.0], edges: [[0.0, 0.5], [0.5, 0.5], [0.5, 0.0], [0.0, 0.0]].map(Edge::Line).to_vec() }],
            advance_ems: 0.6,
        })
    }

    #[test]
    fn keyboard_symbols_are_added_without_changing_original_controller_shapes() {
        let original = icon_movie(&known_icons());
        let (redrawn, supported) = draw(&original, &square).unwrap();
        let old = gfx::Movie::parse(&original).unwrap();
        let new = gfx::Movie::parse(&redrawn).unwrap();
        for (id, name) in old.classes().unwrap() { assert!(new.classes().unwrap().contains(&(id, name))); }
        for id in old.shape_counts().keys() { assert_eq!(old.shape_look(*id), new.shape_look(*id)); }
        assert!(new.classes().unwrap().iter().any(|(_, n)| icon_number(n) == Some(FIRST_ICON + u32::from(b'F'))));
        assert!(supported.contains(&0x1001));
        assert!(supported.contains(&0x1008));
    }

    #[test]
    fn action_symbols_survive_combining_controller_and_keyboard_looks() {
        let original = icon_movie(&known_icons());
        let (keys, _) = draw(&original, &square).unwrap();
        let (combined, _) = super::super::with_alternates(&keys, &[(None, &original), (Some(super::super::Style::KeyCaps), &keys)], false).unwrap();
        let movie = gfx::Movie::parse(&combined).unwrap();
        for parameter in [u32::from(b'F'), 0x1000, MOVE_CLUSTER, LOOK_CLUSTER, UP_DOWN_ICON] {
            assert!(movie.classes().unwrap().iter().any(|(_, name)| icon_number(name) == Some(FIRST_ICON + parameter)));
        }
        for name in [super::super::TRIGGER_LOOK_PROBE, b"platform_xbsx.input_icons.Main_Button_5120", b"Main_Button_10000", b"Main_Button_10001", b"Main_Button_10002"] {
            assert!(combined.windows(name.len()).any(|window| window == name));
        }
    }

    #[test]
    fn added_symbol_names_match_the_native_platform_icon_selector() {
        let mut original = super::super::fixtures::parts(&known_icons());
        for (_, name) in &mut original.classes {
            let number = icon_number(name.as_bytes()).unwrap();
            *name = format!("platform_xbsx.input_icons.Main_Button_{number}");
        }
        let (redrawn, _) = draw(&original.movie(), &square).unwrap();
        let parsed = gfx::Movie::parse(&redrawn).unwrap();
        for number in [FIRST_ICON + u32::from(b'F'), FIRST_ICON + 0x1000, FIRST_ICON + 0x1001, UNBOUND_ICON] {
            let name = format!("platform_xbsx.input_icons.Main_Button_{number}");
            assert!(parsed.classes().unwrap().iter().any(|(_, n)| *n == name.as_bytes()));
        }
    }

    #[test]
    fn same_controller_button_can_show_different_action_keys() {
        let bindings = HashMap::from([(1, vec![u32::from(b'F')]), (2, vec![u32::from(b'E')]), (3, vec![])]);
        let drawn = HashSet::from([u32::from(b'F'), u32::from(b'E')]);
        assert_eq!(select(b"INPUTHC_0x00000001", &bindings, &drawn, |_| None), Some(vec![FIRST_ICON + u32::from(b'F')]));
        assert_eq!(select(b"INPUTHC_0x00000002", &bindings, &drawn, |_| None), Some(vec![FIRST_ICON + u32::from(b'E')]));
        assert_eq!(select(b"INPUTHC_0x00000003", &bindings, &drawn, |_| None), Some(vec![UNBOUND_ICON]));
        assert_eq!(select(b"INPUTHC_0x00000004", &bindings, &drawn, |_| None), None);
        assert_eq!(select(b"INPUT_33", &bindings, &drawn, |_| None), None);
        assert_eq!(select(b"INPUT_33", &bindings, &drawn, |_| Some(vec![1])), None);
        assert_eq!(select(b"INPUT_ENTER", &bindings, &drawn, |_| Some(vec![1])), Some(vec![FIRST_ICON + u32::from(b'F')]));
        assert_eq!(select(b"INPUTHC_0x000000010", &bindings, &drawn, |_| None), None);
    }

    #[test]
    fn rebinding_replaces_the_snapshot_without_holding_a_lock_during_selection() {
        let bindings = Bindings {
            sources: RwLock::new(Arc::new(HashMap::from([(1, vec![u32::from(b'F')])]))),
            active: || true,
        };
        let before = bindings.snapshot();
        bindings.replace(vec![(1, vec![u32::from(b'E')])]);
        let current = bindings.snapshot();
        let drawn = HashSet::from([u32::from(b'F'), u32::from(b'E')]);
        assert_eq!(select(b"INPUTHC_0x00000001", &before, &drawn, |_| None), Some(vec![FIRST_ICON + u32::from(b'F')]));
        assert_eq!(select(b"INPUTHC_0x00000001", &current, &drawn, |_| None), Some(vec![FIRST_ICON + u32::from(b'E')]));
        assert_eq!(select(b"ACTION_EXAMPLE", &current, &drawn, |_| {
            assert!(bindings.sources.try_write().is_ok());
            Some(vec![1])
        }), Some(vec![FIRST_ICON + u32::from(b'E')]));
    }

    #[test]
    fn a_group_shows_only_its_bound_marker_key() {
        let bindings = HashMap::from([(854, vec![u32::from(b'Q')]), (855, vec![])]);
        let drawn = HashSet::from([u32::from(b'Q')]);
        assert_eq!(select(b"ACTION_MARKER", &bindings, &drawn, |_| Some(vec![854, 855])), Some(vec![FIRST_ICON + u32::from(b'Q')]));
    }

    #[test]
    fn groups_and_multiple_bindings_preserve_action_order_and_native_limit() {
        let bindings = HashMap::from([(1, vec![1, 2, 3, 4, 5]), (2, vec![5, 6, 7, 8])]);
        let drawn = (1..=8).collect();
        let icons = select(b"ACTION_EXAMPLE,INPUTHC_0x00000002", &bindings, &drawn, |token| {
            assert_eq!(token, b"ACTION_EXAMPLE"); Some(vec![1])
        }).unwrap();
        assert_eq!(icons, (1..=6).map(|p| FIRST_ICON + p).collect::<Vec<_>>());
    }
}
