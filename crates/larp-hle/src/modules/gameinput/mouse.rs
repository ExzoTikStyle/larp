//! Full Mouse & Keyboard support for `larp` (`LARP_CONTROLS=auto|mnk|pad`).
//!
//! - Raw Input (`WM_INPUT`) mouse look mapped smoothly to the right analog stick
//! - Mouse buttons: LMB = Right Trigger (Shoot/Gas), RMB = Left Trigger (Aim/Brake),
//!   MMB = Right Stick Click, XButton1 = LB, XButton2 = RB
//! - Scroll wheel (`WM_MOUSEWHEEL`) for weapon/radio cycling (`LARP_WHEEL_SENS`, `LARP_WHEEL_SCROLL_INVERT`)
//! - Natural PC action-game keybinds + customizable `controls.ini` beside `larp`
//! - Auto cursor capture on window click (when in `mnk` mode or no controller used),
//!   auto release on focus loss, `F10` menu open, or `Alt+Tab`
//! - In gamepad-only mode, hide the OS cursor only over the client area while
//!   the game window is foreground; keep title-bar and resize cursors visible
//! - While captured, the OS cursor is centre-locked (`ClipCursor` 1×1) so relative
//!   Raw Input look does not stall at the window edges (#1063)
//! - On the world map the mouse is let go and drives the map (`crate::mapmouse`:
//!   click = waypoint, drag = pan, wheel = zoom); it is taken back when the map closes.
//!   With `LARP_MAP_MOUSE=wheel` it stays captured there (no cursor): the wheel
//!   zooms and the buttons press what they press in play
//! - `F11`: analog trigger keys for minigames that want a trigger held part of the
//!   way (the safe drill): the move right / left keys raise and lower the left
//!   trigger, the D-pad up / down keys the right one, and each stays where it is left

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};
use std::sync::atomic::{
    AtomicBool, AtomicI32, AtomicU8, AtomicU32, AtomicU64, AtomicUsize, Ordering,
};
use std::time::Instant;

use super::{
    A, B, DOWN, LEFT, LEFT_SHOULDER, LEFT_STICK, MENU, PadState, RIGHT, RIGHT_SHOULDER, RIGHT_STICK,
    UP, VIEW, X, Y, KeyState,
};
use crate::vehicle::Seat;

#[cfg(windows)]
mod pad_cursor;

#[cfg(windows)]
pub(crate) use pad_cursor::{on_controller_gesture, on_settings_opened};

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum ControlsMode {
    Auto,
    Mnk,
    Direct,
    Pad,
}

pub fn controls_mode() -> ControlsMode {
    static MODE: OnceLock<ControlsMode> = OnceLock::new();
    *MODE.get_or_init(|| {
        let v = std::env::var("LARP_CONTROLS")
            .or_else(|_| std::env::var("DARNER_CONTROLS"))
            .unwrap_or_default()
            .trim()
            .to_ascii_lowercase();
        match v.as_str() {
            "mnk" | "kbm" | "kb" | "mouse" | "keyboard" => ControlsMode::Mnk,
            "direct" => ControlsMode::Direct,
            "pad" | "controller" | "gamepad" => ControlsMode::Pad,
            _ => ControlsMode::Auto,
        }
    })
}

pub fn direct_actions_active() -> bool {
    direct_actions_for(controls_mode())
}

fn direct_actions_for(mode: ControlsMode) -> bool {
    mode == ControlsMode::Direct
}

#[test]
fn direct_actions_require_explicit_mode() {
    assert!(direct_actions_for(ControlsMode::Direct));
    assert!(!direct_actions_for(ControlsMode::Auto));
    assert!(!direct_actions_for(ControlsMode::Mnk));
    assert!(!direct_actions_for(ControlsMode::Pad));
}

pub fn mnk_enabled() -> bool {
    if controls_mode() == ControlsMode::Pad {
        return false;
    }
    if !STORE_INIT.load(Ordering::Acquire) {
        let _ = store();
    }
    MNK_LIVE_ENABLED.load(Ordering::Relaxed)
}

/// The fewest counts one raw mouse packet moves for the mouse to count as
/// used (`super::last_input`): a nudged desk does not switch the prompts.
#[cfg(any(windows, test))]
const DELIBERATE_MOTION_COUNTS: i32 = 4;

/// Whether one raw packet of `dx`, `dy` counts as the player using the mouse.
#[cfg(any(windows, test))]
fn deliberate_motion(dx: i32, dy: i32) -> bool {
    dx.saturating_abs().saturating_add(dy.saturating_abs()) >= DELIBERATE_MOTION_COUNTS
}

static POOL_DX: AtomicI32 = AtomicI32::new(0);
static POOL_DY: AtomicI32 = AtomicI32::new(0);
static PUZZLE_DX: AtomicI32 = AtomicI32::new(0);
static PUZZLE_DY: AtomicI32 = AtomicI32::new(0);
/// Raw mouse motion pending one poll: dx in the low half, dy in the high
/// half, one word so a packet's axes are added and taken together -- a
/// poll between the two updates cannot split one diagonal packet across
/// two samples (#5954). Same one-word pattern as `MOUSE_BUTTONS` below.
static RAW_MOTION: AtomicU64 = AtomicU64::new(0);

/// Packs one packet's axes: dx low, dy high (two's complement each).
fn pack_motion(dx: i32, dy: i32) -> u64 {
    (u64::from(dy as u32) << 32) | u64::from(dx as u32)
}

fn unpack_motion(v: u64) -> (i32, i32) {
    (v as u32 as i32, (v >> 32) as u32 as i32)
}

/// Adds one raw packet's axes to the pending motion. The CAS loop
/// recomputes both lanes per retry, so a carry out of the low half can
/// never leak into dy, as a plain packed `fetch_add` could.
fn add_raw_motion(dx: i32, dy: i32) {
    loop {
        let cur = RAW_MOTION.load(Ordering::Relaxed);
        let (x, y) = unpack_motion(cur);
        let next = pack_motion(x.wrapping_add(dx), y.wrapping_add(dy));
        if RAW_MOTION
            .compare_exchange_weak(cur, next, Ordering::Relaxed, Ordering::Relaxed)
            .is_ok()
        {
            break;
        }
    }
}

/// Takes the pending motion, both axes in one swap.
fn take_raw_motion() -> (i32, i32) {
    unpack_motion(RAW_MOTION.swap(0, Ordering::Relaxed))
}

/// The pending motion, without taking it.
#[cfg(test)]
fn pending_motion() -> (i32, i32) {
    unpack_motion(RAW_MOTION.load(Ordering::Relaxed))
}
static WHEEL_ACCUM: AtomicI32 = AtomicI32::new(0);
/// The poll after a wheel notch's press shows none ([`wheel_press`]).
static WHEEL_GAP: AtomicBool = AtomicBool::new(false);
/// The mouse buttons from the window's messages. The bits under
/// [`PRESSED_SHIFT`] are the buttons held now; the same bits above it are the
/// buttons that went down since the last poll, so a click whose up message
/// came before the poll (the window's messages handled in a burst after a
/// stall) still shows down to it once. One word, so a down message and a
/// poll can't interleave ([`mouse_down`], [`polled_mouse_buttons`]).
static MOUSE_BUTTONS: AtomicU32 = AtomicU32::new(0);
static ACTION_PRESSED: AtomicU32 = AtomicU32::new(0);
static TRIGGER_PRESSED: AtomicU32 = AtomicU32::new(0);
static WHEEL_PAD_DX: AtomicI32 = AtomicI32::new(0);
static WHEEL_PAD_DY: AtomicI32 = AtomicI32::new(0);
static WHEEL_PAD_SCROLL: AtomicI32 = AtomicI32::new(0);
const PRESSED_SHIFT: u32 = 16;
/// The held half of [`MOUSE_BUTTONS`].
const HELD: u32 = (1 << PRESSED_SHIFT) - 1;
static CAPTURED: AtomicBool = AtomicBool::new(false);
static RAW_INPUT_HWND: Mutex<usize> = Mutex::new(0);
static CAPTURE_HWND: AtomicUsize = AtomicUsize::new(0);
#[cfg(windows)]
static CAPTURE_STATE_LOCK: Mutex<()> = Mutex::new(());
static STORE_INIT: AtomicBool = AtomicBool::new(false);
static MNK_LIVE_ENABLED: AtomicBool = AtomicBool::new(true);
static REBIND_CAPTURING: AtomicBool = AtomicBool::new(false);
static REBIND_ACTION_CAPTURE: AtomicBool = AtomicBool::new(false);
static REBIND_MOUSE_VK: AtomicU8 = AtomicU8::new(0);
static CONFIG_REV: AtomicU64 = AtomicU64::new(0);
static SENS_BITS: AtomicU32 = AtomicU32::new(0);
static INVERT_Y: AtomicBool = AtomicBool::new(false);
static WHEEL_INVERT: AtomicBool = AtomicBool::new(false);
/// `lmb_melee` / `LARP_LMB_MELEE` (off by default): on foot and unarmed, the
/// left mouse button also presses X (melee). Needs the weapon read
/// (`crate::vehicle::is_unarmed`, build 1.0.2.1).
static LMB_MELEE: AtomicBool = AtomicBool::new(false);
/// `ads_sensitivity` / `LARP_ADS_SENS` (1.0 by default: no change): the look
/// sensitivity multiplier while aiming a weapon on foot (stick and direct camera).
static ADS_SENS_BITS: AtomicU32 = AtomicU32::new(0);
/// Aiming a weapon on foot now (set by `mnk_pad`).
static ARMED_AIMING: AtomicBool = AtomicBool::new(false);
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
enum RadioLatchState {
    Idle = 0,
    TabFirst = 1,
    Radio = 2,
}

impl RadioLatchState {
    fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::TabFirst,
            2 => Self::Radio,
            _ => Self::Idle,
        }
    }
}

/// Tracks how the current hold of the vehicle radio key (`Q`) began so `Q`-first
/// keeps D-pad Left latched across `Tab` (`LB`), while a `Tab`-first chord cannot
/// be hijacked if `Tab` is momentarily lifted while `Q` stays held.
static RADIO_WHEEL_LATCH: AtomicU8 = AtomicU8::new(RadioLatchState::Idle as u8);
/// `walk_scale` / `LARP_WALK_SCALE`: the left stick's length while the walk key is held.
static WALK_SCALE_BITS: AtomicU32 = AtomicU32::new(0);
const DEFAULT_WALK_SCALE: f32 = 0.4;
/// `wheel_radial_panels` / `LARP_WHEEL_RADIAL_PANELS`: when enabled, scrolling
/// the mouse wheel while the radial wheel is open steps panels (LB / RB)
/// instead of sending D-pad Left / Right (#5304).
static WHEEL_RADIAL_PANELS: AtomicBool = AtomicBool::new(false);
/// `soft_trigger_scale` in `controls.ini`: trigger strength while the
/// `soft_trigger` modifier key is held (e.g. for partial-trigger minigames like #5553).
static SOFT_TRIGGER_SCALE_BITS: AtomicU32 = AtomicU32::new(0);
const DEFAULT_SOFT_TRIGGER_SCALE: f32 = 0.45;
/// Vehicle camera auto-center mode (`vehicle_auto_center` / `LARP_VEHICLE_AUTO_CENTER`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(u8)]
pub enum AutoCenterMode {
    /// Stock title behavior: auto-center vehicle camera normally.
    #[default]
    On = 0,
    /// Hold camera free for 1.5 s after mouse motion, then auto-center smoothly.
    Auto = 1,
    /// Never auto-center vehicle camera while in a vehicle.
    Off = 2,
}

impl AutoCenterMode {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::On => "on",
            Self::Auto => "auto",
            Self::Off => "off",
        }
    }

    pub fn ini_value(self) -> &'static str {
        match self {
            Self::On => "1",
            Self::Auto => "auto",
            Self::Off => "0",
        }
    }

    pub fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::Auto,
            2 => Self::Off,
            _ => Self::On,
        }
    }

    pub fn parse(v: &str) -> Option<Self> {
        match v.trim().to_ascii_lowercase().as_str() {
            "auto" | "delay" | "pc" => Some(Self::Auto),
            "0" | "off" | "false" | "no" => Some(Self::Off),
            "1" | "on" | "true" | "yes" => Some(Self::On),
            _ => None,
        }
    }
}

static VEHICLE_AUTO_CENTER_MODE: AtomicU8 = AtomicU8::new(AutoCenterMode::On as u8);
/// `keyboard_driving` / `LARP_KEYBOARD_DRIVING` (on by default in Classic PC; `crate::vehicle`).
static KEYBOARD_DRIVING: AtomicBool = AtomicBool::new(false);
/// `smooth_steering` / `LARP_SMOOTH_STEERING` (off by default): progressive
/// exponential steering ramp on `left_x` while driving (`Seat::Driver`),
/// lifted past the title's stick dead zone (`DRAG_DEAD_ZONE`).
/// Stores `0` when disabled, or `f32::to_bits(ramp_ms)` when enabled.
static SMOOTH_STEERING_MS_BITS: AtomicU32 = AtomicU32::new(0);
const DEFAULT_STEERING_RAMP_MS: f32 = 120.0;
const MIN_STEERING_RAMP_MS: f32 = 30.0;
const MAX_STEERING_RAMP_MS: f32 = 500.0;
/// Faster release factor relative to attack tau so releasing A/D centers crisply.
const STEER_RELEASE_SCALE: f32 = 0.55;
const STEER_REST: f32 = 0.01;
const STEER_GAP_RESET_US: u64 = 250_000;
const STEER_FIRST_TICK_S: f32 = 1.0 / 60.0;
/// The capture was let go because the world map opened; taken back when it closes.
static MAP_RELEASED: AtomicBool = AtomicBool::new(false);
/// The capture was let go because the window lost focus; taken back once it is
/// in front again (instead of waiting for a click, which a pad player never makes).
static FOCUS_RELEASED: AtomicBool = AtomicBool::new(false);
/// Remembers the last active device so a resting gamepad keeps map ownership.
static PAD_LAST_ACTIVE: AtomicBool = AtomicBool::new(false);
/// Last uncaptured client position used to ignore stationary `WM_MOUSEMOVE` messages.
static UNCAPTURED_MOUSE_XY: AtomicU32 = AtomicU32::new(0);
static UNCAPTURED_MOUSE_XY_VALID: AtomicBool = AtomicBool::new(false);

fn uncaptured_mouse_moved(lparam: isize) -> bool {
    let x = (lparam as u16) as i16;
    let y = ((lparam >> 16) as u16) as i16;
    let packed = u32::from(x as u16) | (u32::from(y as u16) << 16);
    if !UNCAPTURED_MOUSE_XY_VALID.swap(true, Ordering::Relaxed) {
        UNCAPTURED_MOUSE_XY.store(packed, Ordering::Relaxed);
        return false;
    }
    let previous = UNCAPTURED_MOUSE_XY.load(Ordering::Relaxed);
    let previous_x = (previous as u16) as i16;
    let previous_y = ((previous >> 16) as u16) as i16;
    let dx = i32::from(x) - i32::from(previous_x);
    let dy = i32::from(y) - i32::from(previous_y);
    if dx.unsigned_abs().saturating_add(dy.unsigned_abs()) >= 4 {
        UNCAPTURED_MOUSE_XY.store(packed, Ordering::Relaxed);
        true
    } else {
        false
    }
}

pub(super) fn pad_last_active() -> bool {
    controls_mode() != ControlsMode::Mnk && PAD_LAST_ACTIVE.load(Ordering::Relaxed)
}

pub(super) fn note_kbm_activity() {
    PAD_LAST_ACTIVE.store(false, Ordering::Relaxed);
}

pub(super) fn note_pad_activity() {
    if controls_mode() != ControlsMode::Mnk {
        PAD_LAST_ACTIVE.store(true, Ordering::Relaxed);
        crate::mapmouse::on_pad_activity();
    }
}
/// Capture handoff across the F10 settings menu open/close lifecycle (matching
/// `MAP_RELEASED`): 0 = idle, 1 = F10 released capture before the 8 ms poll
/// thread opened the menu, 2 = menu observed open (re-capture once it closes).
const MENU_CAP_IDLE: u8 = 0;
const MENU_CAP_F10_PENDING: u8 = 1;
const MENU_CAP_OPEN: u8 = 2;
static MENU_CAPTURE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(MENU_CAP_IDLE);
/// True while the player holds `right_stick_mouse` (default Alt) under
/// `LARP_MOUSE_CAMERA=direct` to steer the 360-degree Right Stick with the mouse.
static RIGHT_STICK_MOUSE_ACTIVE: AtomicBool = AtomicBool::new(false);
/// Cached map-open flag updated every 8 ms poll so high-rate `WM_INPUT` packets
/// avoid calling `mapmouse::is_map_active()` during live captured gameplay (with
/// a 50 ms staleness guard for hybrid `HOST_PAD_USED` sessions).
static MAP_OPEN_HINT: AtomicBool = AtomicBool::new(false);
static LAST_MAP_POLL_US: AtomicU64 = AtomicU64::new(0);
const MAP_HINT_MAX_AGE_US: u64 = 50_000;

pub(super) fn pool_motion() -> (i32, i32) {
    (POOL_DX.swap(0, Ordering::Relaxed), POOL_DY.swap(0, Ordering::Relaxed))
}

pub fn right_stick_mouse_active() -> bool {
    RIGHT_STICK_MOUSE_ACTIVE.load(Ordering::Relaxed)
        || (mouse_captured() && (super::actions::pool_aiming() || super::actions::puzzle_mode() != PuzzleMode::None || (direct_actions_active() && super::actions::radar_active())))
}

/// Analog trigger keys, `F11` (off at each start), for minigames that want
/// a trigger held part of the way, such as the safe drill, which wants both
/// triggers held at different pressures. While on, each trigger is a level
/// that stays where it is left: the move right / move left keys (every key or
/// mouse button bound to them) raise and lower the left trigger, the D-pad
/// up / down keys the right one. Those keys then move no stick and press no
/// D-pad, and the mouse buttons press no trigger. `F11` again: off, both
/// levels back to zero.
static ANALOG_TRIGGERS: AtomicBool = AtomicBool::new(false);
/// How long a held key takes to move a trigger all the way, from released to
/// fully pressed or back.
const ANALOG_TRIGGER_SWING_MS: f32 = 800.0;

/// The two levels of the analog trigger keys, and when they were last moved.
struct TriggerLevels {
    left: f32,
    right: f32,
    last: Option<Instant>,
}

const TRIGGERS_RELEASED: TriggerLevels = TriggerLevels { left: 0.0, right: 0.0, last: None };
static TRIGGER_LEVELS: Mutex<TriggerLevels> = Mutex::new(TRIGGERS_RELEASED);

/// `level` moved for `dt` seconds towards fully pressed (`dir` 1) or released
/// (-1), a whole way taking `swing_ms`; `dir` 0 leaves it where it is.
fn move_trigger_level(level: f32, dir: i32, dt: f32, swing_ms: f32) -> f32 {
    (level + dir.signum() as f32 * dt * 1000.0 / swing_ms).clamp(0.0, 1.0)
}

/// Which way the held keys move the (left, right) trigger levels: 1 up,
/// -1 down, 0 neither (no key, or both of a pair).
fn analog_trigger_dirs(cfg: &Bindings, keys: &[KeyState], mb: u32) -> (i32, i32) {
    let dpad = |bit: u32| {
        cfg.buttons.iter().any(|&(vk, b)| b == bit && bound_vk_held(keys, mb, vk))
    };
    let pair = |up: bool, down: bool| i32::from(up) - i32::from(down);
    let left = pair(
        any_bound_vk_held(keys, mb, &cfg.move_right),
        any_bound_vk_held(keys, mb, &cfg.move_left),
    );
    (left, pair(dpad(UP), dpad(DOWN)))
}

/// The (left, right) levels after a poll at `now` whose keys move them
/// `dirs` ([`analog_trigger_dirs`]).
fn step_trigger_levels(s: &mut TriggerLevels, dirs: (i32, i32), now: Instant, swing_ms: f32) -> (f32, f32) {
    // After a long gap (focus lost, a stall) a level moves at most 0.1 s worth.
    let dt = s.last.map_or(0.0, |t| now.saturating_duration_since(t).as_secs_f32()).min(0.1);
    s.last = Some(now);
    s.left = move_trigger_level(s.left, dirs.0, dt, swing_ms);
    s.right = move_trigger_level(s.right, dirs.1, dt, swing_ms);
    (s.left, s.right)
}

/// Clear both levels and the poll clock without changing whether F11 is on.
fn reset_trigger_levels(s: &mut TriggerLevels) {
    s.left = 0.0;
    s.right = 0.0;
    s.last = None;
}

/// Reset levels after focus loss, deactivation or window destruction.
fn reset_analog_trigger_levels() {
    let mut s = TRIGGER_LEVELS.lock().unwrap_or_else(|e| e.into_inner());
    reset_trigger_levels(&mut s);
}

/// Toggle F11 and reset both levels. Production callers hold `TRIGGER_LEVELS`
/// so the mode change and a poll's output override are serialized together.
fn toggle_analog_trigger_state(s: &mut TriggerLevels, enabled: &AtomicBool) -> bool {
    let on = !enabled.load(Ordering::Relaxed);
    enabled.store(on, Ordering::Relaxed);
    reset_trigger_levels(s);
    on
}

/// Apply one analog-trigger poll after rechecking whether F11 is enabled.
///
/// Production callers hold `TRIGGER_LEVELS` across the check and this call,
/// so a poll that waited behind a disable cannot override normal input.
fn apply_analog_trigger_override(
    s: &mut TriggerLevels,
    enabled: bool,
    dirs: (i32, i32),
    now: Instant,
    buttons: &mut u32,
    left_x: &mut f32,
    left_trigger: &mut f32,
    right_trigger: &mut f32,
) {
    if !enabled {
        return;
    }
    let (left, right) = step_trigger_levels(s, dirs, now, ANALOG_TRIGGER_SWING_MS);
    *buttons &= !(UP | DOWN);
    *left_x = 0.0;
    *left_trigger = left;
    *right_trigger = right;
}

/// `F11`: the analog trigger keys on or off; both levels start again from zero.
fn toggle_analog_triggers() -> bool {
    use windows_sys::Win32::System::Diagnostics::Debug::MessageBeep;
    use windows_sys::Win32::UI::WindowsAndMessaging::{MB_ICONASTERISK, MB_OK};
    let on = {
        let mut s = TRIGGER_LEVELS.lock().unwrap_or_else(|e| e.into_inner());
        toggle_analog_trigger_state(&mut s, &ANALOG_TRIGGERS)
    };
    // A sound tells on from off: nothing on screen does.
    // SAFETY: plays a system sound asynchronously; no pointers.
    unsafe {
        MessageBeep(if on { MB_ICONASTERISK } else { MB_OK });
    }
    tracing::info!(on, "mouse: analog trigger keys toggled (F11)");
    on
}

pub(crate) const MIN_SENS: f32 = 0.05;
pub(crate) const MAX_SENS: f32 = 10.0;

#[derive(Clone, Copy, Debug)]
pub(crate) struct ControlMeta {
    pub(crate) key: &'static str,
    pub(crate) aliases: &'static [&'static str],
    pub(crate) label: &'static str,
    pub(crate) about: &'static str,
    pub(crate) default_text: &'static str,
}

impl ControlMeta {
    /// Names in the order shared by input configuration and F10.
    fn binding_names(&self) -> impl Iterator<Item = &'static str> {
        let canonical_first =
            matches!(self.key, "menu" | "view") || self.key.starts_with("flight_");
        let first = canonical_first.then_some(self.key);
        let last = (!canonical_first).then_some(self.key);
        first
            .into_iter()
            .chain(self.aliases.iter().copied())
            .chain(last)
    }
}

/// Ordered list of controls editable live in `F10 -> Controls`.
pub(crate) const CONTROLS: &[ControlMeta] = &[
    ControlMeta {
        key: "move_up",
        aliases: &["moveup"],
        label: "Move forward / Gas",
        about: "Move forward on foot. Gas in a vehicle only with Keyboard driving on (Vehicle section); otherwise LMB.",
        default_text: "W",
    },
    ControlMeta {
        key: "move_down",
        aliases: &["movedown"],
        label: "Move backward / Brake",
        about: "Move backward on foot. Brake/reverse in a vehicle only with Keyboard driving on (Vehicle section); otherwise RMB.",
        default_text: "S",
    },
    ControlMeta {
        key: "move_left",
        aliases: &["moveleft"],
        label: "Move left / Steer left",
        about: "Strafe left on foot, or steer left in a vehicle.",
        default_text: "A",
    },
    ControlMeta {
        key: "move_right",
        aliases: &["moveright"],
        label: "Move right / Steer right",
        about: "Strafe right on foot, or steer right in a vehicle.",
        default_text: "D",
    },
    ControlMeta {
        key: "sprint",
        aliases: &["a"],
        label: "Jump / Confirm (A)",
        about: "Default game layout: jump on foot, confirm in menus, handbrake in vehicles.",
        default_text: "Shift",
    },
    ControlMeta {
        key: "jump",
        aliases: &["x"],
        label: "Melee (X)",
        about: "Default game layout: melee on foot and contextual actions.",
        default_text: "Space",
    },
    ControlMeta {
        key: "reload",
        aliases: &["b"],
        label: "Reload / Crouch / Back (B)",
        about: "Default game layout: reload, crouch on foot, and go back in menus (Classic PC binds this to Ctrl; R is puzzle drag).",
        default_text: "R",
    },
    ControlMeta {
        key: "enter_vehicle",
        aliases: &["y"],
        label: "Enter / Hijack (Y)",
        about: "Xbox Y: enter, hijack, or exit vehicles.",
        default_text: "F",
    },
    ControlMeta {
        key: "interact",
        aliases: &[],
        label: "Interact (D-pad Right)",
        about: "Context interact action (also drives D-pad Right).",
        default_text: "E",
    },
    ControlMeta {
        key: "weapon_wheel",
        aliases: &["lb"],
        label: "Weapon wheel (LB)",
        about: "Left bumper: hold to open the weapon/item wheel.",
        default_text: "Tab",
    },
    ControlMeta {
        key: "cover",
        aliases: &["rb"],
        label: "Cover / Next inventory (RB)",
        about: "Take cover on foot, switch inventory panels while holding the wheel key, fire from vehicles.",
        default_text: "Q",
    },
    ControlMeta {
        key: "crouch",
        aliases: &["ls"],
        label: "Sprint / Horn (LS)",
        about: "Default game layout: sprint on foot, horn in vehicles.",
        default_text: "Ctrl",
    },
    ControlMeta {
        key: "look_behind",
        aliases: &["rs"],
        label: "Look behind (RS)",
        about: "Right stick click: look behind you. An unassigned middle click also sends this input.",
        default_text: "C",
    },
    ControlMeta {
        key: "focus",
        aliases: &[],
        label: "Focus / Special (LS+RS)",
        about: "Presses LS + RS together in one button (CapsLock, Mouse4, Mouse5, or any key).",
        default_text: "CapsLock",
    },
    ControlMeta {
        key: "menu",
        aliases: &["start"],
        label: "Pause / Menu (Start)",
        about: "Open the pause menu.",
        default_text: "Esc",
    },
    ControlMeta {
        key: "view",
        aliases: &["back", "select"],
        label: "Camera / View (Back)",
        about: "Cycle camera distance or view mode.",
        default_text: "V",
    },
    ControlMeta {
        key: "dpad_up",
        aliases: &["dpadup"],
        label: "D-pad Up (Phone)",
        about: "D-pad Up: phone / menu up.",
        default_text: "Up",
    },
    ControlMeta {
        key: "dpad_down",
        aliases: &["dpaddown"],
        label: "D-pad Down",
        about: "D-pad Down: character switch / menu down.",
        default_text: "Down",
    },
    ControlMeta {
        key: "dpad_left",
        aliases: &["dpadleft"],
        label: "D-pad Left",
        about: "D-pad Left: context action / menu left.",
        default_text: "Left",
    },
    ControlMeta {
        key: "dpad_right",
        aliases: &["dpadright"],
        label: "D-pad Right",
        about: "D-pad Right: interact / menu right.",
        default_text: "Right",
    },
    ControlMeta {
        key: "shoot_key",
        aliases: &["rt"],
        label: "Shoot fallback (RT)",
        about: "Keyboard fallback for Right Trigger (LMB always fires/accelerates).",
        default_text: "X",
    },
    ControlMeta {
        key: "aim_key",
        aliases: &["lt"],
        label: "Aim fallback (LT)",
        about: "Keyboard fallback for Left Trigger (RMB always aims/brakes).",
        default_text: "Z",
    },
    ControlMeta {
        key: "handbrake",
        aliases: &[],
        label: "Driving handbrake (A)",
        about: "Land-vehicle handbrake when keyboard_driving=1 (boats keep Space=X to jump; Cinematic Camera yields to X for Auto Drive).",
        default_text: "Space",
    },
    ControlMeta {
        key: "right_stick_mouse",
        aliases: &["rightstickmouse"],
        label: "Mouse -> Right stick",
        about: "Hold under LARP_MOUSE_CAMERA=direct to steer the 360-degree Right Stick with mouse (minigames).",
        default_text: "Alt",
    },
    ControlMeta {
        key: "right_stick_up",
        aliases: &["rightstickup"],
        label: "Right Stick Up",
        about: "Right stick up while the mouse is idle (camera, minigames). Mouse & keyboard mode only.",
        default_text: "I",
    },
    ControlMeta {
        key: "right_stick_down",
        aliases: &["rightstickdown"],
        label: "Right Stick Down",
        about: "Right stick down while the mouse is idle (camera, minigames). Mouse & keyboard mode only.",
        default_text: "K",
    },
    ControlMeta {
        key: "right_stick_left",
        aliases: &["rightstickleft"],
        label: "Right Stick Left",
        about: "Right stick left while the mouse is idle (camera, minigames). Mouse & keyboard mode only.",
        default_text: "J",
    },
    ControlMeta {
        key: "right_stick_right",
        aliases: &["rightstickright"],
        label: "Right Stick Right",
        about: "Right stick right while the mouse is idle (camera, minigames). Mouse & keyboard mode only.",
        default_text: "L",
    },
    ControlMeta {
        key: "walk",
        aliases: &[],
        label: "Walk (hold)",
        about: "Hold to walk slowly: the left stick is shortened to walk_scale (LARP_WALK_SCALE, 0.4). Unbound unless set here or by LARP_WALK_KEY.",
        default_text: "none",
    },
    ControlMeta {
        key: "soft_trigger",
        aliases: &["softtrigger"],
        label: "Soft Trigger (hold)",
        about: "Hold to scale LT/RT to soft_trigger_scale (0.45 by default) for partial-trigger minigames. Unbound unless set here or in controls.ini.",
        default_text: "none",
    },
    ControlMeta {
        key: "horn",
        aliases: &[],
        label: "Horn (in vehicle)",
        about: "Hold to sound the horn while driving (presses LS; needs keyboard_driving). Replaces that key's on-foot action in a vehicle. Unbound by default.",
        default_text: "none",
    },
    ControlMeta {
        key: "radio_wheel",
        aliases: &[],
        label: "Radio / vehicle menu (in vehicle)",
        about: "While driving (keyboard_driving): D-pad Left, which is radio on foot and the indicator / vehicle menu at the wheel. Replaces that key's on-foot action in a vehicle, except while the weapon wheel key is held (Tab + Q switches its panel). Unbound by default.",
        default_text: "none",
    },
    ControlMeta {
        key: "headlights",
        aliases: &[],
        label: "Headlights (in vehicle)",
        about: "While driving (keyboard_driving): toggles headlights (presses B on Classic PC / Default game layout, or X on Modern PC / Classic game layout; hold to duck). Replaces that key's on-foot action in a vehicle. Unbound by default.",
        default_text: "none",
    },
    ControlMeta {
        key: "left_stick_drag",
        aliases: &[],
        label: "Puzzle drag: left stick (hold)",
        about: "For left-stick puzzles, hold the binding and move the mouse. Releasing it centers the stick. Classic PC uses Mouse4.",
        default_text: "none",
    },
    ControlMeta {
        key: "right_stick_drag",
        aliases: &[],
        label: "Puzzle drag: right stick (R icon)",
        about: "When a puzzle shows the R stick icon, hold R or Mouse5 and move the mouse. Releasing it centers the stick. The binding can be changed here.",
        default_text: "none",
    },
    ControlMeta {
        key: "flight_throttle_up",
        aliases: &["flightthrottleup"],
        label: "Aircraft: throttle up / climb",
        about: "Pilot seat only: plane throttle, helicopter climb (Right Trigger). Replaces the key's normal action while flying. Unbound by default (Classic PC profile: W, Num+).",
        default_text: "none",
    },
    ControlMeta {
        key: "flight_throttle_down",
        aliases: &["flightthrottledown"],
        label: "Aircraft: throttle down / descend",
        about: "Pilot seat only: plane brake / reverse, helicopter descend (Left Trigger). Unbound by default (Classic PC profile: S, Num-).",
        default_text: "none",
    },
    ControlMeta {
        key: "flight_yaw_left",
        aliases: &["flightyawleft"],
        label: "Aircraft: yaw left (X)",
        about: "Pilot seat only: yaw / rudder left (sends X, the game's aircraft scheme). Unbound by default (Classic PC profile: A, Num7).",
        default_text: "none",
    },
    ControlMeta {
        key: "flight_yaw_right",
        aliases: &["flightyawright"],
        label: "Aircraft: yaw right (B)",
        about: "Pilot seat only: yaw / rudder right (sends B, the game's aircraft scheme). Unbound by default (Classic PC profile: D, Num9).",
        default_text: "none",
    },
    ControlMeta {
        key: "flight_pitch_down",
        aliases: &["flightpitchdown"],
        label: "Aircraft: pitch forward (nose down)",
        about: "Pilot seat only: left stick forward. Unbound by default (Classic PC profile: Num8, I).",
        default_text: "none",
    },
    ControlMeta {
        key: "flight_pitch_up",
        aliases: &["flightpitchup"],
        label: "Aircraft: pitch back (nose up)",
        about: "Pilot seat only: left stick back (lift off / climb). Unbound by default (Classic PC profile: Num5, K).",
        default_text: "none",
    },
    ControlMeta {
        key: "flight_roll_left",
        aliases: &["flightrollleft"],
        label: "Aircraft: roll left",
        about: "Pilot seat only: left stick left. Unbound by default (Classic PC profile: Num4, J).",
        default_text: "none",
    },
    ControlMeta {
        key: "flight_roll_right",
        aliases: &["flightrollright"],
        label: "Aircraft: roll right",
        about: "Pilot seat only: left stick right. Unbound by default (Classic PC profile: Num6, L).",
        default_text: "none",
    },
    ControlMeta {
        key: "flight_fire",
        aliases: &["flightfire"],
        label: "Aircraft: fire (RB)",
        about: "Pilot seat only: fire the aircraft's weapons (sends RB, the game's aircraft scheme). Unbound by default (Classic PC profile: Space, Num0).",
        default_text: "none",
    },
    ControlMeta {
        key: "flight_gear",
        aliases: &["flightgear"],
        label: "Aircraft: landing gear (L3)",
        about: "Pilot seat only: landing gear (sends Left Stick click). Unbound by default (Classic PC profile: G).",
        default_text: "none",
    },
];

/// The keys that fly an aircraft from the pilot's seat (`flight_*`,
/// `flight_gear` in `controls.ini`). All unbound by default (the Modern PC
/// profile): mouse & keyboard then flies as before, through the on-foot keys.
#[derive(Clone, Debug, Default, PartialEq)]
struct FlightBinds {
    throttle_up: Vec<u8>,
    throttle_down: Vec<u8>,
    yaw_left: Vec<u8>,
    yaw_right: Vec<u8>,
    pitch_down: Vec<u8>,
    pitch_up: Vec<u8>,
    roll_left: Vec<u8>,
    roll_right: Vec<u8>,
    fire: Vec<u8>,
    gear: Vec<u8>,
}

impl FlightBinds {
    fn all(&self) -> impl Iterator<Item = u8> + '_ {
        [
            &self.throttle_up,
            &self.throttle_down,
            &self.yaw_left,
            &self.yaw_right,
            &self.pitch_down,
            &self.pitch_up,
            &self.roll_left,
            &self.roll_right,
            &self.fire,
            &self.gear,
        ]
        .into_iter()
        .flatten()
        .copied()
    }

    /// Any flight key is bound: only then is the pilot's seat read and flown.
    fn any(&self) -> bool {
        self.all().next().is_some()
    }

    fn claims(&self, vk: u8) -> bool {
        self.all().any(|k| k == vk)
    }
}

pub(super) const MB_LEFT: u32 = 1 << 0;
pub(super) const MB_RIGHT: u32 = 1 << 1;
const MB_MIDDLE: u32 = 1 << 2;
const MB_X1: u32 = 1 << 3;
const MB_X2: u32 = 1 << 4;

#[derive(Clone, Debug, PartialEq)]
struct Bindings {
    // Map of virtual key code -> button bit
    buttons: Vec<(u8, u32)>,
    /// Keys or side mouse buttons that press LS + RS simultaneously (Focus / Special).
    focus_vks: Vec<u8>,
    left_trigger_vk: u8,
    right_trigger_vk: u8,
    move_up: Vec<u8>,
    move_down: Vec<u8>,
    move_left: Vec<u8>,
    move_right: Vec<u8>,
    /// Land-vehicle handbrake key when `keyboard_driving = 1` (default Space -> Xbox A,
    /// yielding back to Xbox X on boats for boat-to-boat jump and in Cinematic Camera
    /// so holding Space enables Auto Drive).
    handbrake_vk: u8,
    /// Modifier held under `LARP_MOUSE_CAMERA=direct` to steer the analog Right Stick
    /// with the mouse (carjacking, lockpicking, fishing; default Alt).
    right_stick_mouse_vk: u8,
    /// Keyboard fallback for the right stick (default I/K/J/L).
    right_stick_up: Vec<u8>,
    right_stick_down: Vec<u8>,
    right_stick_left: Vec<u8>,
    right_stick_right: Vec<u8>,
    /// Held: walk (the left stick shortened to `walk_scale`). None unless
    /// `walk` in controls.ini or `LARP_WALK_KEY` names keys.
    walk_vks: Vec<u8>,
    /// Held: scales active LT/RT to `soft_trigger_scale` for partial-trigger
    /// minigames (#5553). None unless `soft_trigger` in `controls.ini` names keys.
    soft_trigger_vks: Vec<u8>,
    /// Held while driving (`keyboard_driving`): sounds the horn (presses LS). None by default.
    horn_vks: Vec<u8>,
    /// Held while driving: radio / vehicle menu (presses D-pad Left). None by default.
    radio_vks: Vec<u8>,
    /// Held while driving: headlights / duck (`pad_layout.headlights_button()`:
    /// `B` on Classic PC / Default game layout, `X` on Modern PC / Classic game layout).
    /// None by default.
    headlights_vks: Vec<u8>,
    /// Title controller layout targeted by the active bindings (`Default` -> `B`,
    /// `Classic` -> `X` for `headlights_vks` while driving).
    pad_layout: PadLayout,
    /// Held: the mouse places the left / right stick (puzzle drag). None by default.
    left_drag_vks: Vec<u8>,
    right_drag_vks: Vec<u8>,
    /// Pilot-seat keys. None by default.
    flight: FlightBinds,
}

pub(crate) fn parse_vk(name: &str) -> Option<u8> {
    let s = name.trim().to_ascii_uppercase();
    if s.len() == 1 {
        let b = s.as_bytes()[0];
        if b.is_ascii_alphanumeric() {
            return Some(b);
        }
    }
    if let Some(hex) = s.strip_prefix("0X") {
        if let Ok(v) = u8::from_str_radix(hex, 16) {
            return Some(v);
        }
    }
    match s.as_str() {
        "MOUSE1" | "LMB" | "LEFTMOUSE" => Some(0x01),
        "MOUSE2" | "RMB" | "RIGHTMOUSE" => Some(0x02),
        "MOUSE3" | "MMB" => Some(0x04),
        "MOUSE4" | "XBUTTON1" => Some(0x05),
        "MOUSE5" | "XBUTTON2" => Some(0x06),
        "SPACE" | "SPACEBAR" => Some(0x20),
        "SHIFT" => Some(0x10),
        "LSHIFT" | "LEFT_SHIFT" | "LEFTSHIFT" => Some(0xA0),
        "RSHIFT" | "RIGHT_SHIFT" | "RIGHTSHIFT" => Some(0xA1),
        "CTRL" | "CNTRL" | "CONTROL" => Some(0x11),
        "LCTRL" | "LCONTROL" | "LEFT_CTRL" | "LEFTCTRL" => Some(0xA2),
        "RCTRL" | "RCONTROL" | "RIGHT_CTRL" | "RIGHTCTRL" => Some(0xA3),
        "ALT" | "MENU" => Some(0x12),
        "LALT" | "LMENU" | "LEFT_ALT" | "LEFTALT" => Some(0xA4),
        "RALT" | "RMENU" | "RIGHT_ALT" | "RIGHTALT" => Some(0xA5),
        "TAB" => Some(0x09),
        "ENTER" | "RETURN" => Some(0x0D),
        "ESC" | "ESCAPE" => Some(0x1B),
        "BACKSPACE" | "BACK" => Some(0x08),
        "UP" | "ARROW_UP" => Some(0x26),
        "DOWN" | "ARROW_DOWN" => Some(0x28),
        "LEFT" | "ARROW_LEFT" => Some(0x25),
        "RIGHT" | "ARROW_RIGHT" => Some(0x27),
        "CAPSLOCK" | "CAPS" => Some(0x14),
        "INSERT" | "INS" => Some(0x2D),
        "DELETE" | "DEL" => Some(0x2E),
        "HOME" => Some(0x24),
        "END" => Some(0x23),
        "PAGEUP" | "PGUP" => Some(0x21),
        "PAGEDOWN" | "PGDN" => Some(0x22),
        "F1" => Some(0x70),
        "F2" => Some(0x71),
        "F3" => Some(0x72),
        "F4" => Some(0x73),
        "F5" => Some(0x74),
        "F6" => Some(0x75),
        "F7" => Some(0x76),
        "F8" => Some(0x77),
        "F9" => Some(0x78),
        "F10" => Some(0x79),
        "F11" => Some(0x7A),
        "F12" => Some(0x7B),
        "NUM0" | "NUMPAD0" => Some(0x60),
        "NUM1" | "NUMPAD1" => Some(0x61),
        "NUM2" | "NUMPAD2" => Some(0x62),
        "NUM3" | "NUMPAD3" => Some(0x63),
        "NUM4" | "NUMPAD4" => Some(0x64),
        "NUM5" | "NUMPAD5" => Some(0x65),
        "NUM6" | "NUMPAD6" => Some(0x66),
        "NUM7" | "NUMPAD7" => Some(0x67),
        "NUM8" | "NUMPAD8" => Some(0x68),
        "NUM9" | "NUMPAD9" => Some(0x69),
        "NUMMULTIPLY" | "NUMPADMULTIPLY" | "NUM*" => Some(0x6A),
        "NUMADD" | "NUMPADADD" | "NUMPLUS" | "NUM+" => Some(0x6B),
        "NUMSUBTRACT" | "NUMPADSUBTRACT" | "NUMMINUS" | "NUM-" => Some(0x6D),
        "NUMDECIMAL" | "NUMPADDECIMAL" | "NUM." => Some(0x6E),
        "NUMDIVIDE" | "NUMPADDIVIDE" | "NUM/" => Some(0x6F),
        "MINUS" | "-" => Some(0xBD),
        "EQUALS" | "PLUS" | "=" => Some(0xBB),
        "COMMA" | "," => Some(0xBC),
        "PERIOD" | "DOT" | "." => Some(0xBE),
        "SLASH" | "/" => Some(0xBF),
        "SEMICOLON" | ";" => Some(0xBA),
        "LBRACKET" | "[" => Some(0xDB),
        "RBRACKET" | "]" => Some(0xDD),
        "BACKSLASH" | "\\" => Some(0xDC),
        "GRAVE" | "TILDE" | "`" => Some(0xC0),
        "QUOTE" | "'" => Some(0xDE),
        _ => None,
    }
}

pub(crate) fn vk_name(vk: u8) -> String {
    if vk.is_ascii_uppercase() || vk.is_ascii_digit() {
        return (vk as char).to_string();
    }
    match vk {
        0x01 => "Mouse1".to_owned(),
        0x02 => "Mouse2".to_owned(),
        0x04 => "Mouse3".to_owned(),
        0x05 => "Mouse4".to_owned(),
        0x06 => "Mouse5".to_owned(),
        0x07 => "WheelUp".to_owned(),
        0x0A => "WheelDown".to_owned(),
        0x20 => "Space".to_owned(),
        0x10 => "Shift".to_owned(),
        0xA0 => "LShift".to_owned(),
        0xA1 => "RShift".to_owned(),
        0x11 => "Ctrl".to_owned(),
        0xA2 => "LCtrl".to_owned(),
        0xA3 => "RCtrl".to_owned(),
        0x12 => "Alt".to_owned(),
        0xA4 => "LAlt".to_owned(),
        0xA5 => "RAlt".to_owned(),
        0x09 => "Tab".to_owned(),
        0x0D => "Enter".to_owned(),
        0x1B => "Esc".to_owned(),
        0x08 => "Backspace".to_owned(),
        0x26 => "Up".to_owned(),
        0x28 => "Down".to_owned(),
        0x25 => "Left".to_owned(),
        0x27 => "Right".to_owned(),
        0x14 => "CapsLock".to_owned(),
        0x2D => "Insert".to_owned(),
        0x2E => "Delete".to_owned(),
        0x24 => "Home".to_owned(),
        0x23 => "End".to_owned(),
        0x21 => "PageUp".to_owned(),
        0x22 => "PageDown".to_owned(),
        0x70..=0x7B => format!("F{}", vk - 0x70 + 1),
        0x60..=0x69 => format!("Num{}", vk - 0x60),
        0x6A => "NumMultiply".to_owned(),
        0x6B => "NumAdd".to_owned(),
        0x6D => "NumSubtract".to_owned(),
        0x6E => "NumDecimal".to_owned(),
        0x6F => "NumDivide".to_owned(),
        0xBD => "Minus".to_owned(),
        0xBB => "Equals".to_owned(),
        0xBC => "Comma".to_owned(),
        0xBE => "Period".to_owned(),
        0xBF => "Slash".to_owned(),
        0xBA => "Semicolon".to_owned(),
        0xDB => "LBracket".to_owned(),
        0xDD => "RBracket".to_owned(),
        0xDC => "Backslash".to_owned(),
        0xC0 => "Grave".to_owned(),
        0xDE => "Quote".to_owned(),
        other => format!("0x{other:02X}"),
    }
}

/// The character a US layout prints on each punctuation key [`vk_name`]
/// names: its names describe these characters.
const US_KEY_CHARS: &[(u8, char)] = &[
    (0xBA, ';'),
    (0xBB, '='),
    (0xBC, ','),
    (0xBD, '-'),
    (0xBE, '.'),
    (0xBF, '/'),
    (0xC0, '`'),
    (0xDB, '['),
    (0xDC, '\\'),
    (0xDD, ']'),
    (0xDE, '\''),
];

/// The extra key beside left Shift on ISO keyboards (`<` on a German one).
const VK_OEM_102: u8 = 0xE2;

/// A key's name as the F10 menu shows it: [`vk_name`], except for a
/// punctuation key whose character on the active layout (`layout_char`) is
/// not the one the name describes (`ö` for `Grave` on a German layout).
/// The files keep [`vk_name`]'s name, whatever the layout.
fn key_label(vk: u8, layout_char: Option<char>) -> String {
    let us_char = US_KEY_CHARS
        .iter()
        .find(|&&(k, _)| k == vk)
        .map(|&(_, c)| c);
    match layout_char {
        Some(c)
            if (us_char.is_some() || vk == VK_OEM_102)
                && Some(c) != us_char
                && !c.is_whitespace()
                && !c.is_control() =>
        {
            // As key caps print letters (`Ö`); `ß` has no one-letter capital.
            let mut upper = c.to_uppercase();
            match (upper.next(), upper.next()) {
                (Some(u), None) => u.to_string(),
                _ => c.to_string(),
            }
        }
        _ => vk_name(vk),
    }
}

/// The character the foreground window's keyboard layout puts on a
/// punctuation key, if it has one. Layouts are per thread, and the one the
/// player switches is the game window's, not this thread's.
#[cfg(windows)]
fn layout_char(vk: u8) -> Option<char> {
    use windows_sys::Win32::UI::Input::KeyboardAndMouse::{
        GetKeyboardLayout, MAPVK_VK_TO_CHAR, MapVirtualKeyExW,
    };
    use windows_sys::Win32::UI::WindowsAndMessaging::{
        GetForegroundWindow, GetWindowThreadProcessId,
    };
    if vk != VK_OEM_102 && !US_KEY_CHARS.iter().any(|&(k, _)| k == vk) {
        return None;
    }
    // SAFETY: plain queries. No foreground window gives thread 0, which
    // GetKeyboardLayout reads as this thread. The top bit of the result
    // marks a dead key (`´`, `^`); the character is in the low word.
    let mapped = unsafe {
        let thread = GetWindowThreadProcessId(GetForegroundWindow(), std::ptr::null_mut());
        MapVirtualKeyExW(u32::from(vk), MAPVK_VK_TO_CHAR, GetKeyboardLayout(thread))
    };
    char::from_u32(mapped & 0xFFFF).filter(|&c| c != '\0')
}

#[cfg(not(windows))]
fn layout_char(_vk: u8) -> Option<char> {
    None
}

/// [`key_label`] on this machine's layout.
fn shown_name(vk: u8) -> String {
    #[cfg(test)]
    if let Some(layout) = TEST_LAYOUT.with(std::cell::Cell::get) {
        return key_label(vk, layout(vk));
    }
    key_label(vk, layout_char(vk))
}

#[cfg(test)]
thread_local! {
    /// A keyboard layout for tests, in place of this machine's.
    static TEST_LAYOUT: std::cell::Cell<Option<fn(u8) -> Option<char>>> =
        const { std::cell::Cell::new(None) };
}

/// A key name from `controls.ini` (`Grave`) as the F10 menu shows it on
/// this machine's layout (`Ö`).
pub(crate) fn shown_key(name: &str) -> String {
    parse_vk(name).map_or_else(|| name.to_owned(), shown_name)
}

fn normalize_rebind_vk(vk: u8) -> u8 {
    match vk {
        0xA0 | 0xA1 => 0x10, // LShift / RShift -> Shift
        0xA2 | 0xA3 => 0x11, // LCtrl / RCtrl -> Ctrl
        0xA4 | 0xA5 => 0x12, // LAlt / RAlt -> Alt
        other => other,
    }
}

pub(crate) fn parse_ini_text(text: &str) -> HashMap<String, String> {
    let mut custom = HashMap::new();
    for line in text.trim_start_matches('\u{FEFF}').lines() {
        let t = line.split([';', '#']).next().unwrap_or("").trim();
        if t.is_empty() || t.starts_with('[') {
            continue;
        }
        if let Some((k, v)) = t.split_once('=') {
            let key = k.trim().trim_start_matches('\u{FEFF}').to_ascii_lowercase();
            let val = v.trim().to_owned();
            if !key.is_empty() && !val.is_empty() {
                custom.insert(key, val);
            }
        }
    }
    custom
}

/// The text of the `controls.ini` at `path`, or none when it cannot be read:
/// UTF-16 by its byte order mark (LE or BE), else UTF-8 with any byte that
/// is not (a code page's accented letter in a comment) replaced. The keys
/// and values are ASCII, so no binding is lost to the encoding.
fn read_controls(path: &Path) -> Option<String> {
    std::fs::read(path)
        .ok()
        .map(|bytes| decode_controls(&bytes))
}

/// A `controls.ini`'s bytes as text, as [`read_controls`] decodes them.
pub(crate) fn decode_controls(bytes: &[u8]) -> String {
    let utf16 = |rest: &[u8], word: fn([u8; 2]) -> u16| {
        let words = rest.chunks_exact(2).map(|c| word([c[0], c[1]]));
        char::decode_utf16(words)
            .map(|c| c.unwrap_or('\u{FFFD}'))
            .collect()
    };
    match bytes {
        [0xFF, 0xFE, rest @ ..] => utf16(rest, u16::from_le_bytes),
        [0xFE, 0xFF, rest @ ..] => utf16(rest, u16::from_be_bytes),
        _ => String::from_utf8_lossy(bytes).into_owned(),
    }
}

fn key_held(keys: &[KeyState], vk: u8) -> bool {
    // `gameinput::host::keys()` intentionally omits generic VK_SHIFT/CONTROL/MENU
    // (0x10..=0x12) and reports left/right virtual keys (0xA0..=0xA5) instead.
    match vk {
        0x10 => keys.iter().any(|k| matches!(k.virtual_key, 0x10 | 0xA0 | 0xA1)),
        0x11 => keys.iter().any(|k| matches!(k.virtual_key, 0x11 | 0xA2 | 0xA3)),
        0x12 => keys.iter().any(|k| matches!(k.virtual_key, 0x12 | 0xA4 | 0xA5)),
        _ => keys.iter().any(|k| k.virtual_key == vk),
    }
}

struct LiveStore {
    path: PathBuf,
    loaded_from_disk: bool,
    raw_text: String,
    entries: HashMap<String, String>,
    bindings: Arc<Bindings>,
    sens: f32,
    invert_y: bool,
    wheel_invert: bool,
    vehicle_auto_center: AutoCenterMode,
    keyboard_driving: bool,
    enabled: bool,
    profile: Profile,
}

/// The places a `controls.ini` is looked for, in order: `searched` (the
/// environment's, the Larp folder's, the folder of `larp.exe`, the working
/// folder), then the folder of the title's `settings.ini` (its data folder,
/// by `LARP_DATA_DIR` or in the user's folder), each place once (the folder
/// of `larp.exe` is often the working folder).
/// The first of `candidates` that can be read, with its text (an empty
/// file counts: it is the user's, and says "no custom keys"); and the
/// places tried, in order, up to and with it.
fn first_controls(candidates: &[PathBuf]) -> (Option<(PathBuf, String)>, Vec<String>) {
    let mut tried = Vec::new();
    for path in candidates {
        tried.push(path.display().to_string());
        if let Some(text) = read_controls(path) {
            return (Some((path.clone(), text)), tried);
        }
    }
    (None, tried)
}

fn controls_candidates(mut searched: Vec<PathBuf>, settings: &std::path::Path) -> Vec<PathBuf> {
    if let Some(dir) = settings.parent().filter(|d| !d.as_os_str().is_empty()) {
        searched.push(dir.join("controls.ini"));
    }
    let mut seen = std::collections::HashSet::new();
    searched.retain(|p| seen.insert(place_key(p)));
    searched
}

/// What makes two candidate paths one place on Windows: its paths ignore
/// case and take either slash, so `C:\Games\Larp` and `c:/games/larp` name
/// the same folder.
fn place_key(path: &std::path::Path) -> String {
    path.to_string_lossy().replace('/', "\\").to_lowercase()
}

fn default_controls_save_path() -> PathBuf {
    // Spaces and cmd's quotes trimmed, as for the folder variables.
    if let Some(explicit) = larp_core::config::env_path("LARP_CONTROLS_INI") {
        return explicit;
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(bin) = exe.parent() {
            if bin
                .file_name()
                .is_some_and(|n| n.eq_ignore_ascii_case("bin"))
                && let Some(root) = bin.parent()
            {
                return root.join("controls.ini");
            }
            return bin.join("controls.ini");
        }
    }
    PathBuf::from("controls.ini")
}

/// The walk keys: `walk` in controls.ini, else `LARP_WALK_KEY`, else none.
fn walk_keys(custom: &HashMap<String, String>) -> Vec<u8> {
    let raw = custom
        .get("walk")
        .cloned()
        .or_else(|| std::env::var("LARP_WALK_KEY").ok())
        .unwrap_or_default();
    let trimmed = raw.trim();
    if trimmed.is_empty()
        || trimmed.eq_ignore_ascii_case("none")
        || trimmed.eq_ignore_ascii_case("unbound")
    {
        return Vec::new();
    }
    let mut out = Vec::new();
    for part in trimmed.split(',') {
        if let Some(vk) = parse_vk(part.trim())
            && !out.contains(&vk)
        {
            out.push(vk);
        }
    }
    out
}

/// `Some([])` is explicitly unbound; `None` uses the built-in binding.
fn configured_keys<'a>(
    custom: &HashMap<String, String>,
    names: impl IntoIterator<Item = &'a str>,
) -> Option<Vec<u8>> {
    for name in names {
        if let Some(raw) = custom.get(name) {
            let trimmed = raw.trim();
            if trimmed.eq_ignore_ascii_case("none") || trimmed.eq_ignore_ascii_case("unbound") {
                return Some(Vec::new());
            }
            // A key named twice counts once.
            let mut parsed = Vec::new();
            for vk in trimmed.split(',').filter_map(|part| parse_vk(part.trim())) {
                if !parsed.contains(&vk) {
                    parsed.push(vk);
                }
            }
            if !parsed.is_empty() {
                return Some(parsed);
            }
        }
    }
    None
}

fn build_bindings(custom: &HashMap<String, String>) -> Bindings {
    let configured = |key: &str| match CONTROLS.iter().find(|meta| meta.key == key) {
        Some(meta) => configured_keys(custom, meta.binding_names()),
        None => configured_keys(custom, [key]),
    };
    let key_for = |key: &str, default: u8| configured(key).unwrap_or_else(|| vec![default]);

    // Supports both larp controls.ini names (sprint, jump, enter_vehicle, ...)
    // and Darner bindings.ini names (A, X, Y, B, LB, RB, LS, RS, Menu, View, DpadUp, MoveUp, ...),
    // including comma-separated multi-key binds (e.g. `A = Shift, Enter`).
    let mut buttons: Vec<(u8, u32)> = Vec::new();
    let mut push_bind = |key: &str, default: u8, bit: u32| {
        for vk in key_for(key, default) {
            buttons.push((vk, bit));
        }
    };
    push_bind("menu", 0x1B, MENU);
    push_bind("pause", b'P', MENU);
    push_bind("view", b'V', VIEW);
    // Keep Modern's built-in M -> Menu default. Only an explicitly bound
    // `map` key is routed to View; `none` / `unbound` emit no key.
    let map_has_explicit_keys = custom
        .get("map")
        .is_some_and(|raw| raw.split(',').any(|part| parse_vk(part.trim()).is_some()));
    let map_bit = if map_has_explicit_keys { VIEW } else { MENU };
    push_bind("map", b'M', map_bit);
    push_bind("sprint", 0x10, A);
    push_bind("confirm", 0x0D, A);
    push_bind("jump", 0x20, X);
    push_bind("reload", b'R', B);
    push_bind("cancel", 0x08, B);
    push_bind("enter_vehicle", b'F', Y);
    push_bind("interact", b'E', RIGHT);
    push_bind("weapon_wheel", 0x09, LEFT_SHOULDER);
    push_bind("cover", b'Q', RIGHT_SHOULDER);
    push_bind("crouch", 0x11, LEFT_STICK);
    push_bind("look_behind", b'C', RIGHT_STICK);
    push_bind("dpad_up", 0x26, UP);
    push_bind("dpad_down", 0x28, DOWN);
    push_bind("dpad_left", 0x25, LEFT);
    push_bind("dpad_right", 0x27, RIGHT);
    // `melee`: more keys for X beside jump's, none by default.
    for vk in key_for("melee", 0) {
        if vk != 0 {
            buttons.push((vk, X));
        }
    }
    buttons.push((b'1', UP));
    buttons.push((b'2', DOWN));
    buttons.push((b'3', LEFT));
    buttons.push((b'4', RIGHT));

    let single_key = |key: &str, default: u8| {
        configured(key).map_or(default, |keys| keys.first().copied().unwrap_or(0))
    };

    // Keys that are unbound unless the file names them.
    let optional_keys = |key: &str| -> Vec<u8> {
        configured(key)
            .unwrap_or_default()
            .into_iter()
            .filter(|&vk| vk != 0)
            .collect()
    };

    let pad_layout = resolve_pad_layout(custom, &buttons);

    Bindings {
        buttons,
        focus_vks: key_for("focus", 0x14),
        left_trigger_vk: single_key("aim_key", b'Z'),
        right_trigger_vk: single_key("shoot_key", b'X'),
        move_up: key_for("move_up", b'W'),
        move_down: key_for("move_down", b'S'),
        move_left: key_for("move_left", b'A'),
        move_right: key_for("move_right", b'D'),
        handbrake_vk: single_key("handbrake", 0x20),
        right_stick_mouse_vk: single_key("right_stick_mouse", 0x12),
        right_stick_up: key_for("right_stick_up", b'I'),
        right_stick_down: key_for("right_stick_down", b'K'),
        right_stick_left: key_for("right_stick_left", b'J'),
        right_stick_right: key_for("right_stick_right", b'L'),
        walk_vks: walk_keys(custom),
        soft_trigger_vks: optional_keys("soft_trigger"),
        horn_vks: optional_keys("horn"),
        radio_vks: optional_keys("radio_wheel"),
        headlights_vks: optional_keys("headlights"),
        pad_layout,
        left_drag_vks: optional_keys("left_stick_drag"),
        right_drag_vks: optional_keys("right_stick_drag"),
        flight: FlightBinds {
            throttle_up: optional_keys("flight_throttle_up"),
            throttle_down: optional_keys("flight_throttle_down"),
            yaw_left: optional_keys("flight_yaw_left"),
            yaw_right: optional_keys("flight_yaw_right"),
            pitch_down: optional_keys("flight_pitch_down"),
            pitch_up: optional_keys("flight_pitch_up"),
            roll_left: optional_keys("flight_roll_left"),
            roll_right: optional_keys("flight_roll_right"),
            fire: optional_keys("flight_fire"),
            gear: optional_keys("flight_gear"),
        },
    }
}

/// Resolves which title controller layout (`Default` vs `Classic`) the active
/// bindings target, so vehicle `headlights` emits the matching pad button
/// (`B` on Default, `X` on Classic):
/// 1. Explicit `pad_layout` key (`default` / `classic`).
/// 2. Explicit preset `profile` (`classic` -> Default, `modern` -> Classic),
///    preserving layout identity even if all sentinel keys are rebound.
/// 3. Key-binding heuristics for bare or `profile = custom` configs without
///    `pad_layout`: `Space`, `Shift` (generic / `VK_LSHIFT` / `VK_RSHIFT`),
///    `Ctrl`, and `R` / `E` / `B`, defaulting to `PadLayout::Classic` (Modern PC).
fn resolve_pad_layout(custom: &HashMap<String, String>, buttons: &[(u8, u32)]) -> PadLayout {
    if let Some(layout) = custom.get("pad_layout").and_then(|v| PadLayout::parse(v)) {
        return layout;
    }
    if let Some(layout) = custom
        .get("profile")
        .and_then(|v| Profile::parse(v))
        .and_then(Profile::pad_layout)
    {
        return layout;
    }
    let has = |vk: u8, bit: u32| buttons.iter().any(|&(k, b)| k == vk && b == bit);
    let any_shift = |bit: u32| has(0x10, bit) || has(0xA0, bit) || has(0xA1, bit);
    let any_ctrl = |bit: u32| has(0x11, bit) || has(0xA2, bit) || has(0xA3, bit);

    let space_a = has(0x20, A);
    let space_x = has(0x20, X);
    if space_a != space_x {
        return if space_a { PadLayout::Default } else { PadLayout::Classic };
    }

    let shift_ls = any_shift(LEFT_STICK);
    let shift_a = any_shift(A);
    if shift_ls != shift_a {
        return if shift_ls { PadLayout::Default } else { PadLayout::Classic };
    }

    let ctrl_b = any_ctrl(B);
    let ctrl_ls = any_ctrl(LEFT_STICK);
    if ctrl_b != ctrl_ls {
        return if ctrl_b { PadLayout::Default } else { PadLayout::Classic };
    }

    if has(b'R', B) || has(b'E', RIGHT) {
        PadLayout::Classic
    } else if has(b'B', X) || has(b'E', Y) {
        PadLayout::Default
    } else {
        PadLayout::Classic
    }
}

/// Updates `key = value` inside an INI text in place while preserving comments,
/// sections, and unrelated lines. Removes duplicate `aliases` so old alias keys
/// cannot shadow a newly edited value.
fn upsert_ini_key(text: &str, key: &str, aliases: &[&str], value: &str) -> String {
    let matches_target = |k: &str| -> bool {
        k.eq_ignore_ascii_case(key) || aliases.iter().any(|a| k.eq_ignore_ascii_case(a))
    };
    let eol = if text.contains("\r\n") { "\r\n" } else { "\n" };
    let mut out_lines: Vec<String> = Vec::new();
    let mut replaced = false;
    for raw_line in text.trim_start_matches('\u{FEFF}').lines() {
        let trimmed = raw_line.trim();
        let code = trimmed.split([';', '#']).next().unwrap_or("").trim();
        if !code.is_empty()
            && !code.starts_with('[')
            && let Some((lhs, _)) = code.split_once('=')
            && matches_target(lhs.trim())
        {
            if !replaced {
                out_lines.push(format!("{key} = {value}"));
                replaced = true;
            }
            continue;
        }
        out_lines.push(raw_line.to_owned());
    }
    if !replaced {
        if out_lines.is_empty() {
            out_lines.push("# Mouse & Keyboard controls for larp (editable live via F10 -> Controls)".to_owned());
        }
        out_lines.push(format!("{key} = {value}"));
    }
    let mut joined = out_lines.join(eol);
    joined.push_str(eol);
    if text.starts_with('\u{FEFF}') {
        joined.insert(0, '\u{FEFF}');
    }
    joined
}

/// Publish a complete first save without replacing a file the store never read.
#[cfg(windows)]
fn publish_new(tmp: &Path, path: &Path) -> std::io::Result<()> {
    use std::os::windows::ffi::OsStrExt;
    use windows_sys::Win32::Storage::FileSystem::MoveFileW;

    // canonicalize supplies the extended-length prefix for long Windows paths.
    let from = tmp.canonicalize()?;
    let to = from.with_file_name(path.file_name().ok_or(std::io::ErrorKind::InvalidInput)?);
    let wide = |p: &Path| p.as_os_str().encode_wide().chain(std::iter::once(0)).collect::<Vec<_>>();
    let (from, to) = (wide(&from), wide(&to));
    // SAFETY: both buffers are NUL-terminated and live for the duration of the call.
    if unsafe { MoveFileW(from.as_ptr(), to.as_ptr()) } == 0 {
        return Err(std::io::Error::last_os_error());
    }
    Ok(())
}

#[cfg(not(windows))]
fn publish_new(tmp: &Path, path: &Path) -> std::io::Result<()> {
    std::fs::hard_link(tmp, path)
}

fn save_atomic(path: &Path, text: &str, can_replace: bool) -> std::io::Result<()> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }
    crate::settings::save_ini_with(path, text, |temp, destination| {
        if can_replace { std::fs::rename(temp, destination) } else { publish_new(temp, destination) }
    })
}

fn parse_soft_trigger_scale(entries: &HashMap<String, String>) -> f32 {
    entries
        .get("soft_trigger_scale")
        .and_then(|v| v.parse::<f32>().ok())
        .filter(|v| v.is_finite())
        .unwrap_or(DEFAULT_SOFT_TRIGGER_SCALE)
        .clamp(0.05, 0.95)
}

fn sync_atomics(s: &LiveStore) {
    SENS_BITS.store(s.sens.to_bits(), Ordering::Relaxed);
    INVERT_Y.store(s.invert_y, Ordering::Relaxed);
    WHEEL_INVERT.store(s.wheel_invert, Ordering::Relaxed);
    VEHICLE_AUTO_CENTER_MODE.store(s.vehicle_auto_center as u8, Ordering::Relaxed);
    crate::vehicle::set_auto_center_mode(s.vehicle_auto_center);
    KEYBOARD_DRIVING.store(s.keyboard_driving, Ordering::Relaxed);
    crate::vehicle::set_keyboard_driving(s.keyboard_driving);
    MNK_LIVE_ENABLED.store(s.enabled, Ordering::Relaxed);
    SOFT_TRIGGER_SCALE_BITS.store(parse_soft_trigger_scale(&s.entries).to_bits(), Ordering::Relaxed);
    CONFIG_REV.fetch_add(1, Ordering::Release);
    STORE_INIT.store(true, Ordering::Release);
}

/// Whether an already-read switch value (`controls.ini`) is on, under the
/// shared [`larp_core::switch`] policy: `1`/`on`/`true`/`yes` are on,
/// `0`/`off`/`false`/`no`/empty are off, and any other value is on with a
/// warning (never silently off), so a typo fails visibly like every other
/// `LARP_*` switch. `name` identifies the controls.ini key in the
/// warning.
fn switch_on(name: &str, v: &str) -> bool {
    larp_core::switch::value_on(name, Some(std::ffi::OsStr::new(v)))
}

/// Whether a switch is on from the environment, trying `darner` only when
/// `larp` is not set at all (an explicitly set `LARP_*`, even off or
/// non-text, wins). Each variable is read once and the value already read
/// decides, through the shared [`larp_core::switch::value_on`], so unknown
/// words warn and read as on.
fn env_switch_on(larp: &str, darner: &str) -> bool {
    let larp_value = std::env::var_os(larp);
    let darner_value = std::env::var_os(darner);
    env_switch_on_values(larp, larp_value.as_deref(), darner, darner_value.as_deref())
}

/// [`env_switch_on`] of values already read: a set `larp` value decides on
/// its own, and `darner` is consulted only when `larp` is unset.
fn env_switch_on_values(
    larp: &str,
    larp_value: Option<&std::ffi::OsStr>,
    darner: &str,
    darner_value: Option<&std::ffi::OsStr>,
) -> bool {
    if let Some(value) = larp_value {
        larp_core::switch::value_on(larp, Some(value))
    } else if let Some(value) = darner_value {
        larp_core::switch::value_on(darner, Some(value))
    } else {
        false
    }
}

fn store() -> &'static Mutex<LiveStore> {
    static STORE: OnceLock<Mutex<LiveStore>> = OnceLock::new();
    STORE.get_or_init(|| {
        let mut sens = std::env::var("LARP_MOUSE_SENS")
            .or_else(|_| std::env::var("DARNER_MOUSE_SENS"))
            .ok()
            .and_then(|s| s.trim().parse::<f32>().ok())
            .filter(|v| v.is_finite() && *v > 0.05)
            .unwrap_or(1.0);
        let mut invert_y = env_switch_on("LARP_MOUSE_INVERT_Y", "DARNER_MOUSE_INVERT_Y");
        let mut wheel_inv = env_switch_on("LARP_WHEEL_SCROLL_INVERT", "DARNER_WHEEL_SCROLL_INVERT");
        let mut auto_center = default_vehicle_auto_center();
        let mut enabled = controls_mode() != ControlsMode::Pad;

        let mut custom: HashMap<String, String> = HashMap::new();
        let mut raw_text = String::new();
        let mut loaded_path: Option<PathBuf> = None;
        let mut candidates: Vec<PathBuf> = Vec::new();
        if let Some(explicit) = larp_core::config::env_path("LARP_CONTROLS_INI") {
            candidates.push(explicit);
        }
        if let Ok(exe) = std::env::current_exe() {
            if let Some(root) = exe.parent().and_then(|p| p.parent()) {
                candidates.push(root.join("controls.ini"));
                candidates.push(root.join("data").join("7952987A").join("controls.ini"));
            }
            if let Some(bin) = exe.parent() {
                candidates.push(bin.join("controls.ini"));
            }
        }
        if let Ok(cwd) = std::env::current_dir() {
            candidates.push(cwd.join("controls.ini"));
        }
        let candidates = controls_candidates(candidates, &crate::runtime::title().settings_file());
        let (found, tried) = first_controls(&candidates);
        if let Some((path, text)) = found {
            custom = parse_ini_text(&text);
            raw_text = text;
            tracing::info!(
                path = %path.display(),
                entries = custom.len(),
                "loaded custom controls.ini"
            );
            loaded_path = Some(path);
        }
        if loaded_path.is_none() {
            tracing::warn!(
                searched = %tried.join("; "),
                "no controls.ini found (default keybinds in use). To customise keys, copy controls.example.ini to controls.ini in your Larp folder (next to options.ini), or set LARP_CONTROLS_INI to its full path"
            );
        }

        if let Some(v) = custom
            .get("sensitivity")
            .or_else(|| custom.get("mouse_sensitivity"))
            .and_then(|s| s.parse::<f32>().ok())
        {
            if v.is_finite() && v >= 0.01 {
                sens = v;
            }
        }
        if let Some(v) = custom.get("invert_y") {
            invert_y = switch_on("controls.ini (invert_y)", v);
        }
        if let Some(v) = custom.get("wheel_invert") {
            wheel_inv = switch_on("controls.ini (wheel_invert)", v);
        }
        if let Some(v) = custom.get("vehicle_auto_center")
            && let Some(mode) = AutoCenterMode::parse(v)
        {
            auto_center = mode;
        }
        if controls_mode() == ControlsMode::Auto
            && let Some(v) = custom.get("enabled")
        {
            enabled = !(v == "0" || v.eq_ignore_ascii_case("false") || v.eq_ignore_ascii_case("off"));
        }
        let profile = load_profile(&mut raw_text, &mut custom);
        let keyboard_driving = if let Some(v) = custom.get("keyboard_driving") {
            switch_on("controls.ini (keyboard_driving)", v)
        } else if let Some(value) = std::env::var_os("LARP_KEYBOARD_DRIVING") {
            larp_core::switch::value_on("LARP_KEYBOARD_DRIVING", Some(&value))
        } else {
            // Preserve the resolved option if the user later changes profile or rebinds a key.
            let on = profile == Profile::Classic;
            let value = if on { "1" } else { "0" };
            custom.insert("keyboard_driving".to_owned(), value.to_owned());
            raw_text = upsert_ini_key(&raw_text, "keyboard_driving", &[], value);
            on
        };
        let env_f32 = |name: &str| {
            std::env::var(name)
                .ok()
                .and_then(|v| v.trim().parse::<f32>().ok())
                .filter(|v| v.is_finite())
        };
        let lmb_melee = custom
            .get("lmb_melee")
            .map(|v| switch_on("controls.ini (lmb_melee)", v))
            .unwrap_or_else(|| larp_core::switch::on("LARP_LMB_MELEE"));
        let ads_sens = custom
            .get("ads_sensitivity")
            .and_then(|v| v.parse::<f32>().ok())
            .filter(|v| v.is_finite())
            .or_else(|| env_f32("LARP_ADS_SENS"))
            .unwrap_or(1.0)
            .clamp(0.1, 2.0);
        let walk_scale = custom
            .get("walk_scale")
            .and_then(|v| v.parse::<f32>().ok())
            .filter(|v| v.is_finite())
            .or_else(|| env_f32("LARP_WALK_SCALE"))
            .unwrap_or(DEFAULT_WALK_SCALE)
            .clamp(0.1, 0.95);
        let flight_mouse = custom
            .get("flight_mouse")
            .map(|v| switch_on("controls.ini (flight_mouse)", v))
            .unwrap_or_else(|| larp_core::switch::on("LARP_FLIGHT_MOUSE"));
        let wheel_radial_panels = custom
            .get("wheel_radial_panels")
            .map(|v| switch_on("controls.ini (wheel_radial_panels)", v))
            .unwrap_or_else(|| larp_core::switch::on("LARP_WHEEL_RADIAL_PANELS"));
        let drag_range = custom
            .get("stick_drag_range")
            .and_then(|v| v.parse::<f32>().ok())
            .filter(|v| v.is_finite())
            .or_else(|| env_f32("LARP_STICK_DRAG_RANGE"))
            .unwrap_or(DEFAULT_DRAG_RANGE)
            .clamp(50.0, 5000.0);
        // #4559: on by default; `wheel_phone_back = 0` keeps Ctrl a lean key at the wheel.
        // Ini words here are `1`/`true`/`on` only, no trimming; the shared
        // switch reader above is for env vars.
        let on_off = |v: &str| v == "1" || v.eq_ignore_ascii_case("true") || v.eq_ignore_ascii_case("on");
        let wheel_phone_back = custom.get("wheel_phone_back").is_none_or(|v| on_off(v));
        let smooth_steering_ms = custom
            .get("smooth_steering")
            .and_then(|v| parse_smooth_steering_ms(v))
            .or_else(|| {
                if custom.contains_key("smooth_steering") {
                    None
                } else {
                    std::env::var("LARP_SMOOTH_STEERING")
                        .ok()
                        .and_then(|v| parse_smooth_steering_ms(&v))
                }
            });
        FLIGHT_MOUSE.store(flight_mouse, Ordering::Relaxed);
        WHEEL_RADIAL_PANELS.store(wheel_radial_panels, Ordering::Relaxed);
        WHEEL_PHONE_BACK.store(wheel_phone_back, Ordering::Relaxed);
        DRAG_RANGE_BITS.store(drag_range.to_bits(), Ordering::Relaxed);
        LMB_MELEE.store(lmb_melee, Ordering::Relaxed);
        ADS_SENS_BITS.store(ads_sens.to_bits(), Ordering::Relaxed);
        WALK_SCALE_BITS.store(walk_scale.to_bits(), Ordering::Relaxed);
        set_smooth_steering_ms(smooth_steering_ms);

        let bindings = Arc::new(build_bindings(&custom));
        if lmb_melee || ads_sens != 1.0 || !bindings.walk_vks.is_empty() || smooth_steering_ms.is_some() {
            tracing::info!(
                lmb_melee,
                ads_sensitivity = ads_sens,
                walk_keys = ?bindings.walk_vks.iter().map(|&vk| vk_name(vk)).collect::<Vec<_>>(),
                walk_scale,
                smooth_steering_ms,
                "mouse & keyboard extras on"
            );
        }
        if bindings.flight.any() || !bindings.left_drag_vks.is_empty() || !bindings.right_drag_vks.is_empty() {
            let names = |vks: &[u8]| vks.iter().map(|&vk| vk_name(vk)).collect::<Vec<_>>();
            tracing::info!(
                left_stick_drag = ?names(&bindings.left_drag_vks),
                right_stick_drag = ?names(&bindings.right_drag_vks),
                stick_drag_range = drag_range,
                flight_keys = bindings.flight.any(),
                flight_mouse,
                "mouse & keyboard: puzzle drag / pilot-seat flight keys"
            );
        }
        tracing::info!(
            sensitivity = sens,
            invert_y,
            wheel_invert = wheel_inv,
            binds = bindings.buttons.len(),
            profile = profile.as_str(),
            "mouse & keyboard config ready"
        );

        let live = LiveStore {
            loaded_from_disk: loaded_path.is_some(),
            path: loaded_path.unwrap_or_else(default_controls_save_path),
            raw_text,
            entries: custom,
            bindings,
            sens,
            invert_y,
            wheel_invert: wheel_inv,
            vehicle_auto_center: auto_center,
            keyboard_driving,
            enabled,
            profile,
        };
        sync_atomics(&live);
        Mutex::new(live)
    })
}

/// Returns the active bindings snapshot (cached per thread via `CONFIG_REV` so
/// the 8 ms poll never contends on `store()` unless settings were edited).
fn load_config() -> Arc<Bindings> {
    if !STORE_INIT.load(Ordering::Acquire) {
        let _ = store();
    }
    thread_local! {
        static CACHE: std::cell::RefCell<Option<(u64, Arc<Bindings>)>> = const { std::cell::RefCell::new(None) };
    }
    let rev = CONFIG_REV.load(Ordering::Acquire);
    CACHE.with(|cell| {
        if let Some((cached_rev, ref b)) = *cell.borrow()
            && cached_rev == rev
        {
            return Arc::clone(b);
        }
        let guard = store().lock().unwrap_or_else(|e| e.into_inner());
        let b = Arc::clone(&guard.bindings);
        let cur_rev = CONFIG_REV.load(Ordering::Acquire);
        drop(guard);
        *cell.borrow_mut() = Some((cur_rev, Arc::clone(&b)));
        b
    })
}

fn build_action_bindings(custom: &HashMap<String, String>) -> Result<Vec<super::actions::Binding>, String> {
    let mut entries = HashMap::new();
    for &(name, _, default, _, aliases) in super::actions::CATALOG {
        let value = custom.get(name).or_else(|| aliases.iter().find_map(|alias| custom.get(*alias)));
        entries.insert(name.to_owned(), value.map_or(default, String::as_str).to_owned());
    }
    for &(name, default) in super::actions::EXTRA_CATALOG {
        entries.insert(name.to_owned(), custom.get(name).map_or(default, String::as_str).to_owned());
    }
    for (name, value) in custom {
        if (name.starts_with("input_") || name.starts_with("action_hash_")) && !entries.contains_key(name) {
            entries.insert(name.clone(), value.clone());
        }
    }
    super::actions::build(&entries)
}

#[test]
fn direct_action_alias_overrides_the_default_without_changing_gamepad_bindings() {
    let custom = HashMap::from([("action_51".to_owned(), "Z".to_owned()), ("rt".to_owned(), "Mouse4".to_owned())]);
    let direct = build_action_bindings(&custom).unwrap();
    let attack = direct.iter().find(|binding| binding.name == "input_attack").unwrap();
    assert_eq!(attack.sources, vec![(1.0, super::actions::Source::Key(b'Z'))]);
    let pad = build_bindings(&custom);
    assert_eq!(pad.right_trigger_vk, 0x05);
}

#[test]
fn additional_actions_accept_user_overrides_and_numeric_aliases() {
    let custom = HashMap::from([
        ("action_535".to_owned(), "E".to_owned()),
        ("action_hash_c294bf44".to_owned(), "G".to_owned()),
    ]);
    let bindings = build_action_bindings(&custom).unwrap();
    for (name, vk) in [("input_interact_lockon_pos_alternate", b'E'), ("action_hash_c294bf44", b'G')] {
        let binding = bindings.iter().find(|binding| binding.name == name).unwrap();
        assert_eq!(binding.sources, vec![(1.0, super::actions::Source::Key(vk))]);
    }
}

#[test]
fn action_snapshots_are_shared_across_threads_and_replaced_on_revision_change() {
    let cache = Mutex::new(None);
    let entries = HashMap::from([("action_51".to_owned(), "Z".to_owned())]);
    let barrier = std::sync::Barrier::new(8);
    let snapshots = std::thread::scope(|scope| {
        let threads: Vec<_> = (0..8).map(|_| {
            let (cache, entries, barrier) = (&cache, &entries, &barrier);
            scope.spawn(move || { barrier.wait(); shared_action_bindings(cache, 1, entries) })
        }).collect();
        threads.into_iter().map(|thread| thread.join().unwrap()).collect::<Vec<_>>()
    });
    assert!(snapshots.iter().all(|snapshot| Arc::ptr_eq(&snapshots[0], snapshot)));
    let updated = HashMap::from([("action_51".to_owned(), "Mouse1".to_owned())]);
    let next = shared_action_bindings(&cache, 2, &updated);
    assert!(!Arc::ptr_eq(&snapshots[0], &next));
    assert!(Arc::ptr_eq(&next, &shared_action_bindings(&cache, 2, &updated)));
    let attack = |bindings: &[super::actions::Binding]| bindings.iter()
        .find(|binding| binding.name == "input_attack").unwrap().sources.clone();
    assert_eq!(attack(&snapshots[0]), vec![(1.0, super::actions::Source::Key(b'Z'))]);
    assert_eq!(attack(&next), vec![(1.0, super::actions::Source::Key(0x01))]);
}

pub(super) fn validate_actions() -> Result<(), String> {
    let guard = store().lock().unwrap_or_else(|e| e.into_inner());
    build_action_bindings(&guard.entries)?;
    for (name, value) in &guard.entries {
        if name.starts_with("photo_input_") || name.starts_with("photo_action_")
            || name.starts_with("photo_dialog_input_") || name.starts_with("photo_dialog_action_")
            || name.starts_with("frontend_dialog_input_") || name.starts_with("frontend_dialog_action_")
            || name.starts_with("document_input_") || name.starts_with("document_action_")
            || name.starts_with("phone_input_") || name.starts_with("phone_action_")
            || name.starts_with("vehicle_audio_input_") || name.starts_with("vehicle_audio_action_")
            || name.starts_with("radar_input_") || name.starts_with("radar_action_")
            || name.starts_with("vehicle_registration_input_") || name.starts_with("vehicle_registration_action_")
            || name.starts_with("ladder_repair_input_") || name.starts_with("ladder_repair_action_")
            || name.starts_with("onfoot_shop_input_") || name.starts_with("onfoot_shop_action_")
            || name.starts_with("gym_menu_input_") || name.starts_with("gym_menu_action_")
            || name.starts_with("gym_workout_input_") || name.starts_with("gym_workout_action_")
            || name.starts_with("order_menu_input_") || name.starts_with("order_menu_action_")
            || name.starts_with("fishing_input_") || name.starts_with("fishing_action_")
            || name.starts_with("paper_inspect_input_") || name.starts_with("paper_inspect_action_")
            || name.starts_with("grapple_counter_input_") || name.starts_with("grapple_counter_action_")
            || name.starts_with("meditation_input_") || name.starts_with("meditation_action_") {
            super::actions::parse_sources(value).map_err(|e| format!("{name}: {e}"))?;
        }
    }
    Ok(())
}

pub(super) fn scene_config() -> HashMap<String, String> {
    store().lock().unwrap_or_else(|e| e.into_inner()).entries.clone()
}

type ActionSnapshot = (u64, Arc<Vec<super::actions::Binding>>);
static ACTION_SNAPSHOT: Mutex<Option<ActionSnapshot>> = Mutex::new(None);

fn shared_action_bindings(cache: &Mutex<Option<ActionSnapshot>>, revision: u64, entries: &HashMap<String, String>) -> Arc<Vec<super::actions::Binding>> {
    let mut cache = cache.lock().unwrap_or_else(|e| e.into_inner());
    if let Some((cached, bindings)) = &*cache && *cached == revision { return Arc::clone(bindings); }
    let bindings = Arc::new(build_action_bindings(entries).unwrap_or_else(|error| {
        tracing::error!(%error, "invalid direct action bindings");
        Vec::new()
    }));
    *cache = Some((revision, Arc::clone(&bindings)));
    bindings
}

pub(super) fn action_bindings() -> Arc<Vec<super::actions::Binding>> {
    if !STORE_INIT.load(Ordering::Acquire) { let _ = store(); }
    thread_local! {
        static CACHE: std::cell::RefCell<Option<(u64, Arc<Vec<super::actions::Binding>>)>> = const { std::cell::RefCell::new(None) };
    }
    let rev = CONFIG_REV.load(Ordering::Acquire);
    CACHE.with(|cell| {
        if let Some((cached, bindings)) = &*cell.borrow() && *cached == rev { return Arc::clone(bindings); }
        let guard = store().lock().unwrap_or_else(|e| e.into_inner());
        let current = CONFIG_REV.load(Ordering::Acquire);
        let bindings = shared_action_bindings(&ACTION_SNAPSHOT, current, &guard.entries);
        *cell.borrow_mut() = Some((current, Arc::clone(&bindings)));
        bindings
    })
}

pub(super) fn action_buttons() -> u32 {
    let pressed = TRIGGER_PRESSED.swap(0, Ordering::Relaxed);
    if mouse_captured() && !crate::mapmouse::is_map_active() { (MOUSE_BUTTONS.load(Ordering::Relaxed) & HELD) | pressed } else { 0 }
}

pub(super) fn action_motion() -> (u32, f32, f32, i32) {
    let (dx, dy) = take_raw_motion();
    let (dx, dy) = (dx as f32, dy as f32);
    let wheel = WHEEL_ACCUM.swap(0, Ordering::Relaxed);
    let pressed = ACTION_PRESSED.swap(0, Ordering::Relaxed);
    if !mouse_captured() { return (0, 0.0, 0.0, 0); }
    let scale = look_sensitivity() * 0.01;
    ((MOUSE_BUTTONS.load(Ordering::Relaxed) & HELD) | pressed, dx * scale, dy * scale * if look_invert_y() { -1.0 } else { 1.0 }, wheel)
}

pub(super) fn wheel_pad_motion(active: bool) -> (f32, f32, i32) {
    let dx = WHEEL_PAD_DX.swap(0, Ordering::Relaxed) as f32;
    let dy = WHEEL_PAD_DY.swap(0, Ordering::Relaxed) as f32;
    let scroll = WHEEL_PAD_SCROLL.swap(0, Ordering::Relaxed);
    if !active || !mouse_captured() { return (0.0, 0.0, 0); }
    let (x, y) = smooth_mouse_stick(dx, dy, camera_look_sensitivity(), look_invert_y());
    (x, y, scroll)
}

fn note_direct_press(button: u32) {
    if direct_actions_active() {
        ACTION_PRESSED.fetch_or(button, Ordering::Relaxed);
        TRIGGER_PRESSED.fetch_or(button, Ordering::Relaxed);
    }
}

fn mutate_and_save(f: impl FnOnce(&mut LiveStore)) -> Result<PathBuf, String> {
    // Serialize writers through the rename, without making input polling wait for disk I/O.
    static SAVED: Mutex<bool> = Mutex::new(false);
    let mut saved = SAVED.lock().unwrap_or_else(|e| e.into_inner());
    let (path, text, loaded) = {
        let mut guard = store().lock().unwrap_or_else(|e| e.into_inner());
        f(&mut guard);
        guard.bindings = Arc::new(build_bindings(&guard.entries));
        sync_atomics(&guard);
        (guard.path.clone(), guard.raw_text.clone(), guard.loaded_from_disk)
    };
    save_atomic(&path, &text, loaded || *saved).map_err(|e| e.to_string())?;
    *saved = true;
    Ok(path)
}

pub(crate) fn controls_path() -> PathBuf {
    store().lock().unwrap_or_else(|e| e.into_inner()).path.clone()
}

pub(crate) fn set_capturing_rebind(capturing: bool) {
    REBIND_ACTION_CAPTURE.store(false, Ordering::Relaxed);
    REBIND_CAPTURING.store(capturing, Ordering::Relaxed);
    REBIND_MOUSE_VK.store(0, Ordering::Relaxed);
}

pub(crate) fn set_capturing_action_rebind() {
    set_capturing_rebind(true);
    REBIND_ACTION_CAPTURE.store(true, Ordering::Relaxed);
}

pub(crate) fn take_rebind_mouse_vk() -> Option<u8> {
    match REBIND_MOUSE_VK.swap(0, Ordering::Relaxed) {
        0 => None,
        vk => Some(vk),
    }
}

pub(crate) fn live_enabled() -> bool {
    mnk_enabled()
}

pub(crate) fn set_live_enabled(on: bool) -> Result<PathBuf, String> {
    if controls_mode() == ControlsMode::Pad {
        return Err("fixed by LARP_CONTROLS=pad".to_owned());
    }
    mutate_and_save(|s| {
        s.enabled = on;
        let val = if on { "1" } else { "0" };
        s.entries.insert("enabled".to_owned(), val.to_owned());
        s.raw_text = upsert_ini_key(&s.raw_text, "enabled", &[], val);
    })
}

pub(crate) fn set_sensitivity(sens: f32) -> Result<PathBuf, String> {
    let clamped = sens.clamp(MIN_SENS, MAX_SENS);
    mutate_and_save(|s| {
        s.sens = clamped;
        let val = format!("{clamped:.2}");
        s.entries.insert("sensitivity".to_owned(), val.clone());
        s.entries.remove("mouse_sensitivity");
        s.raw_text = upsert_ini_key(&s.raw_text, "sensitivity", &["mouse_sensitivity"], &val);
    })
}

pub(crate) fn adjust_sensitivity(factor: f32) -> f32 {
    let cur = look_sensitivity();
    let next = (cur * factor).clamp(MIN_SENS, MAX_SENS);
    let _ = set_sensitivity(next);
    next
}

pub(crate) fn set_invert_y(on: bool) -> Result<PathBuf, String> {
    mutate_and_save(|s| {
        s.invert_y = on;
        let val = if on { "1" } else { "0" };
        s.entries.insert("invert_y".to_owned(), val.to_owned());
        s.raw_text = upsert_ini_key(&s.raw_text, "invert_y", &[], val);
    })
}

pub(crate) fn wheel_invert() -> bool {
    let _ = load_config();
    WHEEL_INVERT.load(Ordering::Relaxed)
}

pub(crate) fn set_wheel_invert(on: bool) -> Result<PathBuf, String> {
    mutate_and_save(|s| {
        s.wheel_invert = on;
        let val = if on { "1" } else { "0" };
        s.entries.insert("wheel_invert".to_owned(), val.to_owned());
        s.raw_text = upsert_ini_key(&s.raw_text, "wheel_invert", &[], val);
    })
}

pub(crate) fn set_vehicle_auto_center_mode(mode: AutoCenterMode) -> Result<PathBuf, String> {
    mutate_and_save(|s| {
        s.vehicle_auto_center = mode;
        let val = mode.ini_value();
        s.entries
            .insert("vehicle_auto_center".to_owned(), val.to_owned());
        s.raw_text = upsert_ini_key(&s.raw_text, "vehicle_auto_center", &[], val);
    })
}

/// Saves whether W/S should drive the vehicle throttle and brake. It takes effect at once.
pub(crate) fn set_keyboard_driving(on: bool) -> Result<PathBuf, String> {
    mutate_and_save(|s| {
        s.keyboard_driving = on;
        let val = if on { "1" } else { "0" };
        s.entries
            .insert("keyboard_driving".to_owned(), val.to_owned());
        s.raw_text = upsert_ini_key(&s.raw_text, "keyboard_driving", &[], val);
    })
}

/// A control's keys as the F10 Controls tab shows them, on this machine's
/// keyboard layout.
pub(crate) fn format_binding(control_key: &str) -> String {
    binding_names(control_key, shown_name)
}

/// A control's keys named by `name`, joined by `, `.
fn binding_names(control_key: &str, name: fn(u8) -> String) -> String {
    let guard = store().lock().unwrap_or_else(|e| e.into_inner());
    let Some(meta) = CONTROLS.iter().find(|m| m.key == control_key) else {
        return "(unknown)".to_owned();
    };
    match configured_keys(&guard.entries, meta.binding_names()) {
        Some(keys) if keys.is_empty() => "(unbound)".to_owned(),
        Some(keys) => keys.into_iter().map(name).collect::<Vec<_>>().join(", "),
        None if meta.key == "walk" => {
            let names: Vec<String> = guard.bindings.walk_vks.iter().map(|&vk| name(vk)).collect();
            if names.is_empty() { "(unbound)".to_owned() } else { names.join(", ") }
        }
        None if meta.default_text == "none" => "(unbound)".to_owned(),
        None => meta.default_text.to_owned(),
    }
}

pub(crate) fn rebind_control(control_key: &str, raw_vk: u8) -> Result<(String, PathBuf), String> {
    let meta = CONTROLS
        .iter()
        .find(|m| m.key == control_key)
        .ok_or_else(|| format!("unknown control: {control_key}"))?;
    let vk = normalize_rebind_vk(raw_vk);
    let name = vk_name(vk);
    let path = mutate_and_save(|s| {
        for &alias in meta.aliases {
            s.entries.remove(alias);
        }
        s.entries.insert(meta.key.to_owned(), name.clone());
        s.raw_text = upsert_ini_key(&s.raw_text, meta.key, meta.aliases, &name);
        mark_custom(s);
    })?;
    Ok((name, path))
}

pub(crate) fn clear_control(control_key: &str) -> Result<PathBuf, String> {
    let meta = CONTROLS
        .iter()
        .find(|m| m.key == control_key)
        .ok_or_else(|| format!("unknown control: {control_key}"))?;
    mutate_and_save(|s| {
        for &alias in meta.aliases {
            s.entries.remove(alias);
        }
        s.entries.insert(meta.key.to_owned(), "none".to_owned());
        s.raw_text = upsert_ini_key(&s.raw_text, meta.key, meta.aliases, "none");
        mark_custom(s);
    })
}

pub(crate) fn action_binding(index: usize) -> String {
    let (key, default, aliases) = if index == super::actions::VEHICLE_MENU_INDEX { ("input_veh_open_vehicle_menu", "Left", &[][..]) } else { let (key, _, default, _, aliases) = super::actions::CATALOG[index]; (key, default, aliases) };
    let guard = store().lock().unwrap_or_else(|e| e.into_inner());
    guard.entries.get(key).or_else(|| aliases.iter().find_map(|alias| guard.entries.get(*alias)))
        .cloned().unwrap_or_else(|| default.to_owned())
}

pub(crate) fn set_action_values(values: &[(usize, String)]) -> Result<PathBuf, String> {
    for (index, value) in values {
        if *index > super::actions::VEHICLE_MENU_INDEX { return Err(format!("unknown action: {index}")); }
        super::actions::parse_sources(value)?;
    }
    mutate_and_save(|s| edit_action_values(&mut s.entries, &mut s.raw_text, values))
}

fn edit_action_values(entries: &mut HashMap<String, String>, text: &mut String, values: &[(usize, String)]) {
    for (index, value) in values {
        let (key, aliases) = if *index == super::actions::VEHICLE_MENU_INDEX { ("input_veh_open_vehicle_menu", &[][..]) } else { let (key, _, _, _, aliases) = super::actions::CATALOG[*index]; (key, aliases) };
        for alias in aliases { entries.remove(*alias); }
        entries.insert(key.to_owned(), value.clone());
        *text = upsert_ini_key(text, key, aliases, value);
    }
}

/// Bindings that `controls.ini` supports without a row in F10.
pub(crate) const INI_ONLY_BINDINGS: &[&str] = &["melee", "confirm", "cancel", "pause", "map"];

/// The canonical name and aliases of a binding accepted by settings import.
pub(crate) fn binding_spec(key: &str) -> Option<(&'static str, &'static [&'static str])> {
    CONTROLS
        .iter()
        .find(|m| m.key == key)
        .map(|m| (m.key, m.aliases))
        .or_else(|| {
            INI_ONLY_BINDINGS
                .iter()
                .copied()
                .find(|&name| name == key)
                .map(|name| (name, &[][..]))
        })
}

/// The key text for settings export. For bindings without a menu row,
/// keep `default` distinct from an explicit binding or `none`.
pub(crate) fn binding_text(control_key: &str) -> Option<String> {
    if INI_ONLY_BINDINGS.contains(&control_key) {
        let guard = store().lock().unwrap_or_else(|e| e.into_inner());
        return Some(ini_only_binding_text(&guard.entries, control_key));
    }
    // The file's names, not the layout's: an export is read on other machines.
    let shown = binding_names(control_key, vk_name);
    match shown.as_str() {
        "(unknown)" => None,
        "(unbound)" => Some("none".to_owned()),
        _ => Some(shown),
    }
}

fn ini_only_binding_text(entries: &HashMap<String, String>, key: &str) -> String {
    match configured_keys(entries, [key]) {
        None => "default".to_owned(),
        Some(keys) if keys.is_empty() => "none".to_owned(),
        Some(keys) => keys.into_iter().map(vk_name).collect::<Vec<_>>().join(", "),
    }
}

#[cfg(test)]
#[test]
fn auxiliary_binding_export_keeps_defaults_distinct_from_unbound_keys() {
    let entries = parse_ini_text("map = none\nconfirm = F8\nmelee = Mouse3, B, Mouse3\n");
    assert_eq!(ini_only_binding_text(&entries, "map"), "none");
    assert_eq!(ini_only_binding_text(&entries, "confirm"), "F8");
    assert_eq!(ini_only_binding_text(&entries, "melee"), "Mouse3, B");
    assert_eq!(ini_only_binding_text(&entries, "cancel"), "default");
}

/// A key text from a settings file checked and written the way the file
/// keeps it: each key name known (`none` for unbound), none otherwise.
pub(crate) fn clean_binding(text: &str) -> Option<String> {
    let t = text.trim();
    if t.eq_ignore_ascii_case("none") || t.eq_ignore_ascii_case("unbound") {
        return Some("none".to_owned());
    }
    let names: Option<Vec<String>> = t.split(',').map(|p| parse_vk(p.trim()).map(vk_name)).collect();
    names.filter(|n| !n.is_empty()).map(|n| n.join(", "))
}

/// What a settings import changes in `controls.ini` (the F10 Controls tab's
/// own values, each checked by the caller); every part is optional.
#[derive(Default)]
pub(crate) struct ControlsImport {
    pub(crate) profile: Option<Profile>,
    pub(crate) pad_layout: Option<PadLayout>,
    pub(crate) enabled: Option<bool>,
    pub(crate) sensitivity: Option<f32>,
    pub(crate) invert_y: Option<bool>,
    pub(crate) wheel_invert: Option<bool>,
    pub(crate) vehicle_auto_center: Option<AutoCenterMode>,
    pub(crate) keyboard_driving: Option<bool>,
    /// Control key and its checked key text, or `None` to restore the default.
    pub(crate) binds: Vec<(&'static str, Option<String>)>,
}

impl ControlsImport {
    /// How many values it sets.
    pub(crate) fn count(&self) -> usize {
        [
            self.profile.is_some(),
            self.pad_layout.is_some(),
            self.enabled.is_some(),
            self.sensitivity.is_some(),
            self.invert_y.is_some(),
            self.wheel_invert.is_some(),
            self.vehicle_auto_center.is_some(),
            self.keyboard_driving.is_some(),
        ]
        .into_iter()
        .filter(|&b| b)
        .count()
            + self.binds.len()
    }
}

/// Applies the import live and saves `controls.ini` once. A profile other
/// than Custom replaces every binding first; the listed bindings come after
/// and make the profile Custom.
pub(crate) fn import_controls(c: &ControlsImport) -> Result<PathBuf, String> {
    mutate_and_save(|s| {
        if let Some(p) = c.profile {
            apply_profile_to(&mut s.raw_text, &mut s.entries, p);
            s.profile = p;
        }
        if let Some(layout) = c.pad_layout {
            let val = layout.as_str();
            s.entries.insert("pad_layout".to_owned(), val.to_owned());
            s.raw_text = upsert_ini_key(&s.raw_text, "pad_layout", &[], val);
            if s.profile.pad_layout().is_some_and(|preset| preset != layout) {
                set_profile_entry(s, Profile::Custom);
            }
        }
        if let Some(on) = c.enabled
            && controls_mode() != ControlsMode::Pad
        {
            s.enabled = on;
            let val = if on { "1" } else { "0" };
            s.entries.insert("enabled".to_owned(), val.to_owned());
            s.raw_text = upsert_ini_key(&s.raw_text, "enabled", &[], val);
        }
        if let Some(sens) = c.sensitivity {
            let clamped = sens.clamp(MIN_SENS, MAX_SENS);
            s.sens = clamped;
            let val = format!("{clamped:.2}");
            s.entries.insert("sensitivity".to_owned(), val.clone());
            s.entries.remove("mouse_sensitivity");
            s.raw_text = upsert_ini_key(&s.raw_text, "sensitivity", &["mouse_sensitivity"], &val);
        }
        if let Some(on) = c.invert_y {
            s.invert_y = on;
            let val = if on { "1" } else { "0" };
            s.entries.insert("invert_y".to_owned(), val.to_owned());
            s.raw_text = upsert_ini_key(&s.raw_text, "invert_y", &[], val);
        }
        if let Some(on) = c.wheel_invert {
            s.wheel_invert = on;
            let val = if on { "1" } else { "0" };
            s.entries.insert("wheel_invert".to_owned(), val.to_owned());
            s.raw_text = upsert_ini_key(&s.raw_text, "wheel_invert", &[], val);
        }
        if let Some(mode) = c.vehicle_auto_center {
            s.vehicle_auto_center = mode;
            let val = mode.ini_value();
            s.entries.insert("vehicle_auto_center".to_owned(), val.to_owned());
            s.raw_text = upsert_ini_key(&s.raw_text, "vehicle_auto_center", &[], val);
        }
        if let Some(on) = c.keyboard_driving {
            s.keyboard_driving = on;
            let val = if on { "1" } else { "0" };
            s.entries.insert("keyboard_driving".to_owned(), val.to_owned());
            s.raw_text = upsert_ini_key(&s.raw_text, "keyboard_driving", &[], val);
        }
        for (key, value) in &c.binds {
            let Some((key, aliases)) = binding_spec(key) else { continue };
            for &alias in aliases {
                s.entries.remove(alias);
            }
            if let Some(value) = value {
                s.entries.insert(key.to_owned(), value.clone());
                s.raw_text = upsert_ini_key(&s.raw_text, key, aliases, value);
            } else {
                s.entries.remove(key);
                let names: Vec<_> = std::iter::once(key).chain(aliases.iter().copied()).collect();
                s.raw_text = remove_ini_keys(&s.raw_text, &names);
            }
        }
        if !c.binds.is_empty() {
            mark_custom(s);
        }
    })
}

/// The title's in-game controller layout that a `controls.ini` profile targets.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PadLayout {
    /// Title's Default layout (`Classic PC` preset): `B` toggles headlights (`X` is door shove).
    Default,
    /// Title's Classic layout (`Modern PC` preset): `X` toggles headlights (`B` is door shove).
    Classic,
}

impl PadLayout {
    pub(crate) fn as_str(self) -> &'static str {
        match self {
            Self::Default => "default",
            Self::Classic => "classic",
        }
    }

    pub(crate) fn parse(text: &str) -> Option<Self> {
        match text.trim().to_ascii_lowercase().as_str() {
            "default" => Some(Self::Default),
            "classic" => Some(Self::Classic),
            _ => None,
        }
    }

    const fn headlights_button(self) -> u32 {
        match self {
            Self::Default => B,
            Self::Classic => X,
        }
    }
}

/// A set of key & mouse bindings the F10 Controls tab can switch between.
///
/// `Modern` is the built-in layout (a file without binding keys); `Classic` is the
/// classic PC action-game layout (`CLASSIC_PRESET`); `Custom` is whatever the file
/// says, and is what any single rebind, clear or hand-edit turns the profile into.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Profile {
    Modern,
    Classic,
    Custom,
}

impl Profile {
    pub(crate) const ALL: [Profile; 3] = [Profile::Classic, Profile::Modern, Profile::Custom];

    pub(crate) fn as_str(self) -> &'static str {
        match self {
            Profile::Modern => "modern",
            Profile::Classic => "classic",
            Profile::Custom => "custom",
        }
    }

    pub(crate) fn label(self) -> &'static str {
        match self {
            Profile::Modern => "Modern PC",
            Profile::Classic => "Classic PC (default)",
            Profile::Custom => "Custom",
        }
    }

    pub(crate) fn parse(text: &str) -> Option<Profile> {
        match text.trim().to_ascii_lowercase().as_str() {
            "modern" | "default" => Some(Profile::Modern),
            "classic" => Some(Profile::Classic),
            "custom" => Some(Profile::Custom),
            _ => None,
        }
    }

    /// The `controls.ini` entries the profile sets (every binding key it does
    /// not list is unbound from the file, i.e. at the built-in default).
    fn preset(self) -> &'static [(&'static str, &'static str)] {
        match self {
            Profile::Classic => CLASSIC_PRESET,
            Profile::Modern | Profile::Custom => &[],
        }
    }

    /// Target in-game controller layout for a preset profile, if fixed by it.
    fn pad_layout(self) -> Option<PadLayout> {
        match self {
            Profile::Classic => Some(PadLayout::Default),
            Profile::Modern => Some(PadLayout::Classic),
            Profile::Custom => None,
        }
    }
}

/// The key text a `Default:` hint names for `key` under `profile`: the
/// profile's own value where it sets one, else the built-in (Modern PC) one.
pub(crate) fn default_hint_text(profile: Profile, key: &str) -> Option<String> {
    let meta = CONTROLS.iter().find(|m| m.key == key)?;
    let preset = profile
        .preset()
        .iter()
        .find(|(k, _)| *k == key)
        .and_then(|&(_, v)| clean_binding(v));
    Some(preset.unwrap_or_else(|| meta.default_text.to_owned()))
}

/// The Classic PC layout, mapped onto the title's Default pad scheme.
///
/// `controls.ini` names follow the pad buttons (`sprint` is Xbox A, ...).
/// Under the title's Default pad scheme those buttons perform different actions
/// (A jumps, L3 sprints, B crouches, X is melee, Y interacts). This table binds
/// traditional PC keys to the ini names that emit the matching pad button.
const CLASSIC_PRESET: &[(&str, &str)] = &[
    ("move_up", "W"),
    ("move_down", "S"),
    ("move_left", "A"),
    ("move_right", "D"),
    ("walk", "G"),
    // Space -> A (jump / climb; handbrake in a vehicle): the ini's `sprint`.
    ("sprint", "SPACE"),
    // X is melee in the game's Default layout.
    ("jump", "B"),
    // Shift -> L3 (run). Not `sprint` (that is A).
    ("crouch", "SHIFT"),
    // Ctrl -> B (crouch / rest).
    ("reload", "CTRL"),
    // F / E -> Y (interact on foot, enter / exit vehicle).
    ("enter_vehicle", "F, E"),
    ("interact", "none"),
    ("weapon_wheel", "TAB"),
    // The middle button can press RB while the other hand holds Tab (LB).
    ("cover", "Q, MOUSE3"),
    ("look_behind", "C"),
    ("focus", "CAPSLOCK"),
    ("confirm", "ENTER"),
    ("cancel", "BACKSPACE"),
    ("view", "V, M"),
    ("menu", "ESC"),
    ("pause", "P"),
    ("map", "none"),
    ("dpad_up", "UP, T"),
    ("dpad_down", "DOWN"),
    ("dpad_left", "LEFT"),
    ("dpad_right", "RIGHT"),
    ("aim_key", "Z"),
    ("shoot_key", "X"),
    ("handbrake", "SPACE"),
    ("right_stick_mouse", "ALT"),
    ("horn", "G"),
    // Q in a vehicle -> D-pad Left (radio on foot; indicator / vehicle menu at the wheel).
    ("radio_wheel", "Q"),
    ("headlights", "H"),
    // Added after the profile shipped (see `PRESET_ADDITIONS`): vehicle radio/headlights, puzzle drag
    // on the mouse's side buttons, and classic PC flight keys (pilot seat only).
    ("left_stick_drag", "MOUSE4"),
    ("right_stick_drag", "R, MOUSE5"),
    // W/S work the throttle, A/D the rudder. IJKL mirror the numpad pitch and roll
    // so the throttle and stick can be held together on any keyboard.
    ("flight_throttle_up", "W, NUMADD"),
    ("flight_throttle_down", "S, NUMSUBTRACT"),
    ("flight_yaw_left", "A, NUM7"),
    ("flight_yaw_right", "D, NUM9"),
    ("flight_pitch_down", "NUM8, I"),
    ("flight_pitch_up", "NUM5, K"),
    ("flight_roll_left", "NUM4, J"),
    ("flight_roll_right", "NUM6, L"),
    ("flight_fire", "SPACE, NUM0"),
    ("flight_gear", "G"),
];

/// Preset keys added after `profile = classic` files were already written. A
/// file that names the profile but not these keys is still that profile:
/// the missing keys take the preset's value (filled in at load, so the
/// Classic PC profile picks up new bindings without turning Custom).
const PRESET_ADDITIONS: &[&str] = &[
    "radio_wheel",
    "headlights",
    "left_stick_drag",
    "right_stick_drag",
    "flight_throttle_up",
    "flight_throttle_down",
    "flight_yaw_left",
    "flight_yaw_right",
    "flight_pitch_down",
    "flight_pitch_up",
    "flight_roll_left",
    "flight_roll_right",
    "flight_fire",
    "flight_gear",
];

fn has_binding(entries: &HashMap<String, String>, key: &str) -> bool {
    entries.contains_key(key)
        || CONTROLS.iter().any(|meta| meta.key == key && meta.aliases.iter().any(|alias| entries.contains_key(*alias)))
}

/// `entries` with every [`PRESET_ADDITIONS`] key it lacks set to `p`'s value.
fn with_preset_additions(entries: &HashMap<String, String>, p: Profile) -> HashMap<String, String> {
    let mut filled = entries.clone();
    for &(k, v) in p.preset() {
        if PRESET_ADDITIONS.contains(&k) && !has_binding(entries, k) {
            filled.insert(k.to_owned(), v.to_owned());
        }
    }
    filled
}

/// Every `controls.ini` key (and alias) that binds a key or mouse button.
fn binding_key_names() -> Vec<&'static str> {
    let mut names: Vec<&'static str> = Vec::new();
    for m in CONTROLS {
        names.push(m.key);
        names.extend(m.aliases.iter().copied());
    }
    names.extend_from_slice(INI_ONLY_BINDINGS);
    names
}

/// `text` without the lines that set any of `names` (comments and the rest stay).
fn remove_ini_keys(text: &str, names: &[&str]) -> String {
    let eol = if text.contains("\r\n") { "\r\n" } else { "\n" };
    let kept: Vec<&str> = text
        .trim_start_matches('\u{FEFF}')
        .lines()
        .filter(|raw_line| {
            let code = raw_line.split([';', '#']).next().unwrap_or("").trim();
            if code.is_empty() || code.starts_with('[') {
                return true;
            }
            match code.split_once('=') {
                Some((lhs, _)) => !names.iter().any(|n| lhs.trim().eq_ignore_ascii_case(n)),
                None => true,
            }
        })
        .collect();
    let mut joined = kept.join(eol);
    if !joined.is_empty() {
        joined.push_str(eol);
    }
    if text.starts_with('\u{FEFF}') {
        joined.insert(0, '\u{FEFF}');
    }
    joined
}

fn preset_entries(p: Profile) -> HashMap<String, String> {
    p.preset().iter().map(|&(k, v)| (k.to_owned(), v.to_owned())).collect()
}

fn matches_preset(entries: &HashMap<String, String>, p: Profile) -> bool {
    build_bindings(&preset_entries(p)) == build_bindings(&with_preset_additions(entries, p))
}

const PREVIOUS_CLASSIC_FLIGHT: &[(&str, &str)] = &[
    ("flight_throttle_up", "NUMADD"),
    ("flight_throttle_down", "NUMSUBTRACT"),
    ("flight_yaw_left", "Q, NUM7"),
    ("flight_yaw_right", "E, NUM9"),
    ("flight_pitch_down", "W, NUM8"),
    ("flight_pitch_up", "S, NUM5"),
    ("flight_roll_left", "A, NUM4"),
    ("flight_roll_right", "D, NUM6"),
];

/// Recognize older stock layouts without treating edited layouts as presets.
fn matches_previous_classic(entries: &HashMap<String, String>) -> bool {
    let current = preset_entries(Profile::Classic);
    let filled = with_preset_additions(entries, Profile::Classic);
    let explicit_drag = entries.contains_key("right_stick_drag");
    if matches_classic_before_drag_update(filled.clone(), current.clone(), explicit_drag) {
        return true;
    }

    let mut previous = current;
    let mut actual = filled;
    for &(key, value) in PREVIOUS_CLASSIC_FLIGHT {
        previous.insert(key.into(), value.into());
        if !has_binding(entries, key) {
            actual.insert(key.into(), value.into());
        }
    }
    build_bindings(&actual) == build_bindings(&previous)
        || matches_classic_before_drag_update(actual, previous, explicit_drag)
}

fn matches_classic_before_drag_update(
    mut actual: HashMap<String, String>,
    mut previous: HashMap<String, String>,
    explicit_drag: bool,
) -> bool {
    previous.insert("right_stick_drag".into(), "MOUSE5".into());
    if !explicit_drag {
        actual.insert("right_stick_drag".into(), "MOUSE5".into());
    }
    let actual = build_bindings(&actual);
    if actual == build_bindings(&previous) {
        return true;
    }
    previous.insert("cover".into(), "Q".into());
    previous.insert("jump".into(), "MOUSE3, B".into());
    if actual == build_bindings(&previous) {
        return true;
    }
    // Some older files set the same keys in the separate melee entry.
    previous.insert("jump".into(), "none".into());
    previous.insert("melee".into(), "MOUSE3, B".into());
    actual == build_bindings(&previous)
}

/// Read presets by name or exact layout. Keep edited and explicitly custom
/// files as they are. A file with only non-binding options uses Classic PC.
fn infer_profile(entries: &HashMap<String, String>) -> Profile {
    let no_bindings = || !binding_key_names().iter().any(|key| entries.contains_key(*key));
    let classic = || {
        no_bindings()
            || matches_preset(entries, Profile::Classic)
            || matches_previous_classic(entries)
    };
    match entries.get("profile").and_then(|v| Profile::parse(v)) {
        Some(Profile::Classic) | None if classic() => Profile::Classic,
        Some(Profile::Modern) | None if matches_preset(entries, Profile::Modern) => Profile::Modern,
        _ => Profile::Custom,
    }
}

fn load_profile(raw_text: &mut String, entries: &mut HashMap<String, String>) -> Profile {
    let profile = infer_profile(entries);
    if profile == Profile::Classic {
        if matches_preset(entries, profile) {
            // Older Classic files may omit vehicle, puzzle and flight keys.
            for &(key, value) in profile.preset() {
                if PRESET_ADDITIONS.contains(&key) && !has_binding(entries, key) {
                    entries.insert(key.to_owned(), value.to_owned());
                    *raw_text = upsert_ini_key(raw_text, key, &[], value);
                }
            }
        } else {
            apply_profile_to(raw_text, entries, profile);
        }
    }
    profile
}

fn set_profile_entry(s: &mut LiveStore, p: Profile) {
    s.profile = p;
    s.entries.insert("profile".to_owned(), p.as_str().to_owned());
    s.raw_text = upsert_ini_key(&s.raw_text, "profile", &[], p.as_str());
}

fn preserve_pad_layout(raw_text: &mut String, entries: &mut HashMap<String, String>, layout: PadLayout) {
    if !entries.get("pad_layout").is_some_and(|v| PadLayout::parse(v).is_some()) {
        let val = layout.as_str();
        entries.insert("pad_layout".to_owned(), val.to_owned());
        *raw_text = upsert_ini_key(raw_text, "pad_layout", &[], val);
    }
}

/// Any edit of a single binding makes the profile Custom while keeping its
/// target in-game pad layout in `controls.ini`.
fn mark_custom(s: &mut LiveStore) {
    let layout = s.profile.pad_layout().unwrap_or(s.bindings.pad_layout);
    preserve_pad_layout(&mut s.raw_text, &mut s.entries, layout);
    set_profile_entry(s, Profile::Custom);
}

/// Makes `p` the active profile in the file's text and entries: a preset
/// replaces every binding (options such as sensitivity stay), Custom only
/// names the bindings as they are while preserving any preset pad layout.
fn apply_profile_to(raw_text: &mut String, entries: &mut HashMap<String, String>, p: Profile) {
    if p == Profile::Custom {
        if let Some(layout) = entries
            .get("profile")
            .and_then(|v| Profile::parse(v))
            .and_then(Profile::pad_layout)
        {
            preserve_pad_layout(raw_text, entries, layout);
        }
    } else {
        let names = binding_key_names();
        *raw_text = remove_ini_keys(raw_text, &names);
        entries.retain(|k, _| !names.contains(&k.as_str()));
        for &(k, v) in p.preset() {
            entries.insert(k.to_owned(), v.to_owned());
            *raw_text = upsert_ini_key(raw_text, k, &[], v);
        }
        entries.remove("pad_layout");
        *raw_text = remove_ini_keys(raw_text, &["pad_layout"]);
    }
    entries.insert("profile".to_owned(), p.as_str().to_owned());
    *raw_text = upsert_ini_key(raw_text, "profile", &[], p.as_str());
}

/// The active profile.
pub(crate) fn profile() -> Profile {
    store().lock().unwrap_or_else(|e| e.into_inner()).profile
}

/// The active target in-game controller layout.
pub(crate) fn pad_layout() -> PadLayout {
    store().lock().unwrap_or_else(|e| e.into_inner()).bindings.pad_layout
}

/// Switches to profile `p` and saves `controls.ini`.
pub(crate) fn set_profile(p: Profile) -> Result<PathBuf, String> {
    mutate_and_save(|s| {
        if p == Profile::Custom {
            let layout = s.profile.pad_layout().unwrap_or(s.bindings.pad_layout);
            preserve_pad_layout(&mut s.raw_text, &mut s.entries, layout);
        }
        apply_profile_to(&mut s.raw_text, &mut s.entries, p);
        s.profile = p;
    })
}

fn default_vehicle_auto_center() -> AutoCenterMode {
    std::env::var("LARP_VEHICLE_AUTO_CENTER")
        .or_else(|_| std::env::var("DARNER_VEHICLE_AUTO_CENTER"))
        .ok()
        .and_then(|v| AutoCenterMode::parse(&v))
        .unwrap_or(AutoCenterMode::On)
}

fn default_controls_ini_text(keyboard_driving: bool) -> String {
    let mut lines = vec![
        "# Mouse & Keyboard controls for larp (editable live via F10 -> Controls)".to_owned(),
        "enabled = 1".to_owned(),
        "sensitivity = 1.00".to_owned(),
        "invert_y = 0".to_owned(),
        "wheel_invert = 0".to_owned(),
        format!(
            "keyboard_driving = {}",
            if keyboard_driving { "1" } else { "0" }
        ),
    ];
    for m in CONTROLS.iter().filter(|m| m.default_text != "none") {
        lines.push(format!("{} = {}", m.key, m.default_text));
    }
    let mut text = lines.join("\n");
    text.push('\n');
    text
}

pub(crate) fn reset_defaults() -> Result<PathBuf, String> {
    mutate_and_save(|s| {
        s.raw_text = default_controls_ini_text(s.keyboard_driving);
        s.entries = parse_ini_text(&s.raw_text);
        s.sens = 1.0;
        s.invert_y = false;
        s.wheel_invert = false;
        s.vehicle_auto_center = default_vehicle_auto_center();
        s.enabled = controls_mode() != ControlsMode::Pad;
        apply_profile_to(&mut s.raw_text, &mut s.entries, Profile::Classic);
        s.profile = Profile::Classic;
    })
}

/// The keys mouse & keyboard binds to each gamepad control (`controls.ini`,
/// or the defaults), first choice first: what the key-cap prompts show
/// (`larp_game::prompts::use_bound_keys`). Right-stick directions include the
/// keyboard fallback as well as mouse look.
pub fn bound_keys() -> Vec<(larp_core::pad::PadControl, Vec<u8>)> {
    let cfg = load_config();
    bound_keys_of(&cfg)
}

fn bound_keys_of(cfg: &Bindings) -> Vec<(larp_core::pad::PadControl, Vec<u8>)> {
    use larp_core::pad::PadControl as C;
    // Virtual keys of the mouse buttons, as `prompts::key_label` names them.
    const VK_LBUTTON: u8 = 0x01;
    const VK_RBUTTON: u8 = 0x02;
    const VK_MBUTTON: u8 = 0x04;
    const VK_XBUTTON1: u8 = 0x05;
    const VK_XBUTTON2: u8 = 0x06;

    // In the order `load_config` binds them, which puts a control's named
    // action (sprint, enter_vehicle, interact, ...) before its extra keys.
    let keys = |bit: u32| -> Vec<u8> {
        let mut found: Vec<u8> = Vec::new();
        for &(vk, bound) in &cfg.buttons {
            if bound == bit && !found.contains(&vk) {
                found.push(vk);
            }
        }
        found
    };
    let then = |mut first: Vec<u8>, more: &[u8]| -> Vec<u8> {
        for &vk in more {
            if vk != 0 && !first.contains(&vk) {
                first.push(vk);
            }
        }
        first
    };
    let mouse_claimed = |vk: u8| {
        cfg.buttons.iter().any(|&(k, _)| k == vk)
            || cfg.focus_vks.contains(&vk)
            || cfg.walk_vks.contains(&vk)
            || cfg.soft_trigger_vks.contains(&vk)
            || cfg.left_drag_vks.contains(&vk)
            || cfg.right_drag_vks.contains(&vk)
            || cfg.left_trigger_vk == vk
            || cfg.right_trigger_vk == vk
            || [
                &cfg.right_stick_up,
                &cfg.right_stick_down,
                &cfg.right_stick_left,
                &cfg.right_stick_right,
            ]
            .iter()
            .any(|vks| vks.contains(&vk))
            || is_move_vk(cfg, vk)
    };
    let then_mouse = |first: Vec<u8>, vk: u8| -> Vec<u8> {
        if mouse_claimed(vk) {
            first
        } else {
            then(first, &[vk])
        }
    };
    vec![
        (C::Menu, keys(MENU)),
        (C::View, keys(VIEW)),
        (C::A, keys(A)),
        (C::B, keys(B)),
        (C::X, keys(X)),
        (C::Y, keys(Y)),
        (C::Up, keys(UP)),
        (C::Down, keys(DOWN)),
        (C::Left, keys(LEFT)),
        (C::Right, keys(RIGHT)),
        (C::LeftShoulder, then_mouse(keys(LEFT_SHOULDER), VK_XBUTTON1)),
        (C::RightShoulder, then_mouse(keys(RIGHT_SHOULDER), VK_XBUTTON2)),
        (C::LeftStick, keys(LEFT_STICK)),
        (C::RightStick, then_mouse(keys(RIGHT_STICK), VK_MBUTTON)),
        // The mouse buttons are the triggers first (`mnk_pad`): aim and shoot.
        (C::LeftTrigger, then(vec![VK_RBUTTON], &[cfg.left_trigger_vk])),
        (C::RightTrigger, then(vec![VK_LBUTTON], &[cfg.right_trigger_vk])),
        (C::LeftStickUp, cfg.move_up.clone()),
        (C::LeftStickDown, cfg.move_down.clone()),
        (C::LeftStickLeft, cfg.move_left.clone()),
        (C::LeftStickRight, cfg.move_right.clone()),
        (C::RightStickUp, cfg.right_stick_up.clone()),
        (C::RightStickDown, cfg.right_stick_down.clone()),
        (C::RightStickLeft, cfg.right_stick_left.clone()),
        (C::RightStickRight, cfg.right_stick_right.clone()),
    ]
}

pub fn mouse_captured() -> bool {
    CAPTURED.load(Ordering::Relaxed)
}

#[cfg(test)]
pub(super) fn set_test_capture(captured: bool) {
    CAPTURED.store(captured, Ordering::Relaxed);
}

fn reset_look_filter() {
    let mut f = LOOK_FILTER.lock().unwrap_or_else(|e| e.into_inner());
    f.vx = 0.0;
    f.vy = 0.0;
    f.last = None;
    f.last_motion = None;
}

pub(super) fn discard_motion() {
    RAW_MOTION.store(0, Ordering::Relaxed);
    reset_puzzle_motion();
    ACTION_PRESSED.store(0, Ordering::Relaxed);
    TRIGGER_PRESSED.store(0, Ordering::Relaxed);
    WHEEL_PAD_DX.store(0, Ordering::Relaxed);
    WHEEL_PAD_DY.store(0, Ordering::Relaxed);
    WHEEL_PAD_SCROLL.store(0, Ordering::Relaxed);
    WHEEL_ACCUM.store(0, Ordering::Relaxed);
    WHEEL_GAP.store(false, Ordering::Relaxed);
    MOUSE_BUTTONS.fetch_and(HELD, Ordering::Relaxed);
    // F10 / other blocked input stops calling `mnk_pad`, which is what
    // otherwise clears this. Leave it set and the F10 Controls row (and
    // `[` / `]` adjustment) would read the ADS-scaled sensitivity.
    ARMED_AIMING.store(false, Ordering::Relaxed);
    RADIO_WHEEL_LATCH.store(RadioLatchState::Idle as u8, Ordering::Relaxed);
    RIGHT_STICK_MOUSE_ACTIVE.store(false, Ordering::Relaxed);
    *DRAG.lock().unwrap_or_else(|e| e.into_inner()) = DragSticks::default();
    *STEER.lock().unwrap_or_else(|e| e.into_inner()) = SteerState::default();
    crate::mousehook::clear_motion();
    clear_radial_wheel();
    reset_look_filter();
}

/// The saved look sensitivity (`controls.ini` `sensitivity`, `LARP_MOUSE_SENS`;
/// 1.0 by default). Used by F10 Controls and the `[` / `]` adjustment; this is
/// never multiplied by `ads_sensitivity`.
pub fn look_sensitivity() -> f32 {
    let _ = load_config();
    f32::from_bits(SENS_BITS.load(Ordering::Relaxed)).max(0.01)
}

/// Runtime camera look: `look_sensitivity()` times `ads_sensitivity` while
/// aiming a weapon. Used by `mnk_pad` and the direct mouse camera.
pub fn camera_look_sensitivity() -> f32 {
    effective_look_sensitivity(
        look_sensitivity(),
        ads_multiplier(),
        ARMED_AIMING.load(Ordering::Relaxed),
    )
}

/// `base`, times `ads_mult` while aiming a weapon (`ads_sensitivity`).
fn effective_look_sensitivity(base: f32, ads_mult: f32, armed_aiming: bool) -> f32 {
    if armed_aiming { (base * ads_mult).max(0.01) } else { base.max(0.01) }
}

fn ads_multiplier() -> f32 {
    match ADS_SENS_BITS.load(Ordering::Relaxed) {
        0 => 1.0,
        bits => f32::from_bits(bits).clamp(0.1, 2.0),
    }
}

/// Whether the weapon-aware extras (`lmb_melee`, `ads_sensitivity`) want the
/// equipped weapon read (`crate::vehicle::install`).
pub fn weapon_read_wanted() -> bool {
    let _ = load_config();
    LMB_MELEE.load(Ordering::Relaxed) || ads_multiplier() != 1.0
}

/// On foot and unarmed, LMB also presses X (melee) when `lmb_melee` is on.
/// Unknown weapon state: nothing, so hip fire never reloads.
fn apply_lmb_melee(on_foot: bool, wheel_open: bool, mb: u32, enabled: bool, unarmed: Option<bool>, buttons: &mut u32) {
    if enabled && on_foot && !wheel_open && mb & MB_LEFT != 0 && unarmed == Some(true) {
        *buttons |= X;
    }
}

/// The left stick shortened to `scale` (its direction kept) while walking.
fn walk_stick(x: f32, y: f32, scale: f32) -> (f32, f32) {
    let len = x.hypot(y);
    if len <= 0.001 {
        return (x, y);
    }
    (x / len * scale, y / len * scale)
}

/// Vehicle camera auto-center mode (`vehicle_auto_center`, `LARP_VEHICLE_AUTO_CENTER`).
pub fn vehicle_auto_center_mode() -> AutoCenterMode {
    let _ = load_config();
    AutoCenterMode::from_u8(VEHICLE_AUTO_CENTER_MODE.load(Ordering::Relaxed))
}

/// Whether the title's vehicle camera auto-center is enabled (`on` or `auto`).
pub fn vehicle_auto_center() -> bool {
    vehicle_auto_center_mode() != AutoCenterMode::Off
}

/// Whether keyboard driving is asked for (`keyboard_driving`,
/// `LARP_KEYBOARD_DRIVING`; on by default in Classic PC). `crate::vehicle::keyboard_driving`
/// says whether it is on.
pub fn keyboard_driving_wanted() -> bool {
    let _ = load_config();
    KEYBOARD_DRIVING.load(Ordering::Relaxed)
}

/// Whether any pilot-seat flight key is bound (`flight_*` / `flight_gear`):
/// `crate::vehicle` then reads where the player sits.
pub fn flight_keys_wanted() -> bool {
    mnk_enabled() && load_config().flight.any()
}

/// Whether the mouse's vertical look is inverted (`invert_y`).
pub fn look_invert_y() -> bool {
    let _ = load_config();
    INVERT_Y.load(Ordering::Relaxed)
}

#[cfg(any(windows, test))]
fn needs_raw_input_registration(current_target: usize, hwnd: usize, force_retarget: bool) -> bool {
    if hwnd == 0 || current_target == hwnd {
        return false;
    }
    force_retarget || current_target == 0
}

#[cfg(any(windows, test))]
fn active_capture_matches(captured: bool, capture_hwnd: usize, hwnd: usize) -> bool {
    captured && hwnd != 0 && capture_hwnd == hwnd
}

#[cfg(any(windows, test))]
fn owns_window_focus(capture_hwnd: usize, raw_input_hwnd: usize, hwnd: usize) -> bool {
    if hwnd == 0 {
        return false;
    }
    if capture_hwnd != 0 {
        return capture_hwnd == hwnd;
    }
    raw_input_hwnd == 0 || raw_input_hwnd == hwnd
}

#[cfg(windows)]
thread_local! {
    static THREAD_HIDDEN_BY_HWND: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[cfg(windows)]
fn thread_hidden_by_hwnd() -> usize {
    THREAD_HIDDEN_BY_HWND.with(std::cell::Cell::get)
}

#[cfg(all(windows, test))]
fn set_thread_hidden_by_hwnd_for_test(hwnd: usize) {
    THREAD_HIDDEN_BY_HWND.with(|cell| cell.set(hwnd));
}

#[cfg(windows)]
fn is_captured() -> bool {
    CAPTURED.load(Ordering::Acquire)
}

#[cfg(windows)]
fn capture_hwnd() -> usize {
    CAPTURE_HWND.load(Ordering::Acquire)
}

#[cfg(windows)]
fn raw_input_hwnd() -> usize {
    *RAW_INPUT_HWND.lock().unwrap_or_else(|e| e.into_inner())
}

#[cfg(windows)]
fn owns_capture(hwnd: usize) -> bool {
    active_capture_matches(is_captured(), capture_hwnd(), hwnd)
}

#[cfg(windows)]
fn hide_cursor_on_this_thread(hwnd: usize) {
    if hwnd == 0 {
        return;
    }
    let prev = THREAD_HIDDEN_BY_HWND.with(|cell| {
        let prev = cell.get();
        cell.set(hwnd);
        prev
    });
    if prev == 0 {
        os_hide_cursor();
    }
}

#[cfg(windows)]
fn show_cursor_on_this_thread() {
    if THREAD_HIDDEN_BY_HWND.with(|cell| cell.replace(0)) != 0 {
        os_show_cursor();
    }
}

#[cfg(windows)]
fn reconcile_thread_cursor() {
    let hidden_for = thread_hidden_by_hwnd();
    if hidden_for != 0 && !owns_capture(hidden_for) {
        show_cursor_on_this_thread();
    }
}

#[cfg(all(windows, test))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum MockOsOp {
    RegisterRaw(usize),
    ClipCenter(usize),
    HideCursor,
    ShowCursor,
    Unclip,
    PostCursorSync(usize),
    RestoreSettingsCursor(usize),
}

#[cfg(all(windows, test))]
type RegisterHook = Arc<dyn Fn(usize) -> bool + Send + Sync>;

#[cfg(all(windows, test))]
struct MockOsState {
    register_result: bool,
    register_hook: Option<RegisterHook>,
    raw_mouse_delta: Option<(i32, i32)>,
    ops: Vec<MockOsOp>,
    thread_cursor_counts: HashMap<std::thread::ThreadId, (usize, usize)>,
    foreground: usize,
}

#[cfg(all(windows, test))]
static MOCK_OS: Mutex<Option<MockOsState>> = Mutex::new(None);

#[cfg(all(windows, test))]
fn with_mock_os<R>(f: impl FnOnce(&mut MockOsState) -> R) -> Option<R> {
    let mut guard = MOCK_OS.lock().unwrap_or_else(|e| e.into_inner());
    guard.as_mut().map(f)
}

#[cfg(windows)]
fn os_register_raw_mouse(hwnd: windows_sys::Win32::Foundation::HWND) -> bool {
    #[cfg(test)]
    if let Some((default_ok, hook)) = with_mock_os(|mock| {
        mock.ops.push(MockOsOp::RegisterRaw(hwnd as usize));
        (mock.register_result, mock.register_hook.clone())
    }) {
        return hook.map_or(default_ok, |f| f(hwnd as usize));
    }
    use windows_sys::Win32::UI::Input::{RAWINPUTDEVICE, RegisterRawInputDevices};
    let rid = RAWINPUTDEVICE {
        usUsagePage: 0x01, // HID_USAGE_PAGE_GENERIC
        usUsage: 0x02,     // HID_USAGE_GENERIC_MOUSE
        dwFlags: 0,
        hwndTarget: hwnd,
    };
    unsafe { RegisterRawInputDevices(&rid, 1, size_of::<RAWINPUTDEVICE>() as u32) != 0 }
}

#[cfg(windows)]
fn os_clip_center(hwnd: windows_sys::Win32::Foundation::HWND) {
    #[cfg(test)]
    if with_mock_os(|mock| mock.ops.push(MockOsOp::ClipCenter(hwnd as usize))).is_some() {
        return;
    }
    clip_cursor_to_client_center(hwnd);
}

#[cfg(windows)]
fn accumulate_mouse_motion(dx: i32, dy: i32) {
    add_raw_motion(dx, dy);
    if direct_actions_active() {
        if super::actions::pool_aiming() {
            POOL_DX.fetch_add(dx, Ordering::Relaxed);
            POOL_DY.fetch_add(dy, Ordering::Relaxed);
        }
        if super::actions::puzzle_mode() != PuzzleMode::None {
            PUZZLE_DX.fetch_add(dx, Ordering::Relaxed);
            PUZZLE_DY.fetch_add(dy, Ordering::Relaxed);
        }
        WHEEL_PAD_DX.fetch_add(dx, Ordering::Relaxed);
        WHEEL_PAD_DY.fetch_add(dy, Ordering::Relaxed);
    }
    if dx != 0 || dy != 0 { crate::vehicle::note_mouse_motion(); }
    if deliberate_motion(dx, dy) {
        note_kbm_activity();
        super::note_input(super::LastInput::KeyboardMouse);
    }
    if !right_stick_mouse_active() { crate::mousehook::add_motion(dx, dy); }
}

#[cfg(windows)]
fn os_hide_cursor() {
    #[cfg(test)]
    if with_mock_os(|mock| {
        mock.ops.push(MockOsOp::HideCursor);
        let counts = mock
            .thread_cursor_counts
            .entry(std::thread::current().id())
            .or_insert((0, 0));
        counts.0 += 1;
    })
    .is_some()
    {
        return;
    }
    use windows_sys::Win32::UI::WindowsAndMessaging::ShowCursor;
    unsafe {
        while ShowCursor(0) >= 0 {}
    }
}

#[cfg(windows)]
fn os_show_cursor() {
    #[cfg(test)]
    if with_mock_os(|mock| {
        mock.ops.push(MockOsOp::ShowCursor);
        let counts = mock
            .thread_cursor_counts
            .entry(std::thread::current().id())
            .or_insert((0, 0));
        counts.1 += 1;
    })
    .is_some()
    {
        return;
    }
    use windows_sys::Win32::UI::WindowsAndMessaging::ShowCursor;
    unsafe {
        while ShowCursor(1) < 0 {}
    }
}

#[cfg(windows)]
fn os_unclip() {
    #[cfg(test)]
    if with_mock_os(|mock| mock.ops.push(MockOsOp::Unclip)).is_some() {
        return;
    }
    use windows_sys::Win32::UI::WindowsAndMessaging::ClipCursor;
    unsafe {
        ClipCursor(std::ptr::null());
    }
}

#[cfg(windows)]
fn os_post_cursor_sync(hwnd: usize) {
    if hwnd == 0 {
        return;
    }
    #[cfg(test)]
    if with_mock_os(|mock| mock.ops.push(MockOsOp::PostCursorSync(hwnd))).is_some() {
        return;
    }
    use windows_sys::Win32::UI::WindowsAndMessaging::{PostMessageW, WM_NULL};
    unsafe {
        let _ = PostMessageW(hwnd as windows_sys::Win32::Foundation::HWND, WM_NULL, 0, 0);
    }
}

#[cfg(windows)]
fn os_raw_mouse_delta(lparam: isize) -> Option<(i32, i32)> {
    #[cfg(test)]
    if let Some(delta) = with_mock_os(|mock| mock.raw_mouse_delta) {
        return delta;
    }
    use windows_sys::Win32::UI::Input::{
        GetRawInputData, HRAWINPUT, RAWINPUT, RAWINPUTHEADER, RID_INPUT, RIM_TYPEMOUSE,
    };
    let mut raw = std::mem::MaybeUninit::<RAWINPUT>::zeroed();
    let mut size = size_of::<RAWINPUT>() as u32;
    let got = unsafe {
        GetRawInputData(
            lparam as HRAWINPUT,
            RID_INPUT,
            raw.as_mut_ptr().cast(),
            &mut size,
            size_of::<RAWINPUTHEADER>() as u32,
        )
    };
    if got == u32::MAX {
        return None;
    }
    let raw = unsafe { raw.assume_init() };
    if raw.header.dwType != RIM_TYPEMOUSE {
        return None;
    }
    let m = unsafe { raw.data.mouse };
    if (m.usFlags & 1) != 0 {
        return None;
    }
    Some((m.lLastX, m.lLastY))
}

#[cfg(windows)]
pub fn register_raw_mouse(hwnd: windows_sys::Win32::Foundation::HWND) {
    let _ = register_raw_mouse_if_unset(hwnd as usize);
}

#[cfg(windows)]
fn register_raw_mouse_if_unset(hwnd: usize) -> bool {
    register_raw_mouse_inner(hwnd, false)
}

#[cfg(windows)]
fn register_raw_mouse_for(hwnd: usize) -> bool {
    register_raw_mouse_inner(hwnd, true)
}

#[cfg(windows)]
fn register_raw_mouse_inner(hwnd: usize, force_retarget: bool) -> bool {
    if hwnd == 0 || !mnk_enabled() {
        return false;
    }
    let _ = load_config();
    let raw_hwnd = hwnd as windows_sys::Win32::Foundation::HWND;
    let outcome = {
        let mut guard = RAW_INPUT_HWND.lock().unwrap_or_else(|e| e.into_inner());
        let current = *guard;
        if current == hwnd {
            return true;
        }
        if !needs_raw_input_registration(current, hwnd, force_retarget) {
            return false;
        }
        if os_register_raw_mouse(raw_hwnd) {
            *guard = hwnd;
            Ok(current)
        } else {
            Err(())
        }
    };
    match outcome {
        Ok(0) => {
            tracing::info!(
                hwnd = format_args!("{raw_hwnd:p}"),
                "mouse: Raw Input registered for KB+M camera control"
            );
            true
        }
        Ok(prev) => {
            tracing::info!(
                from = format_args!("{prev:#x}"),
                to = format_args!("{raw_hwnd:p}"),
                "mouse: Raw Input retargeted to foreground window"
            );
            true
        }
        Err(()) => {
            tracing::warn!(
                hwnd = format_args!("{raw_hwnd:p}"),
                "mouse: RegisterRawInputDevices failed"
            );
            false
        }
    }
}

#[cfg(windows)]
fn clear_raw_input_hwnd(hwnd: usize) -> bool {
    if hwnd == 0 {
        return false;
    }
    let mut guard = RAW_INPUT_HWND.lock().unwrap_or_else(|e| e.into_inner());
    if *guard == hwnd {
        *guard = 0;
        true
    } else {
        false
    }
}

/// Pins the OS cursor to a 1×1 clip at the client centre while captured.
/// Full-client `ClipCursor` lets the pointer ride the edges and stalls relative
/// Raw Input deltas; centre-lock matches Darner/FPS relative-mouse behaviour (#1063).
#[cfg(windows)]
fn clip_cursor_to_client_center(hwnd: windows_sys::Win32::Foundation::HWND) {
    use windows_sys::Win32::UI::WindowsAndMessaging::{ClipCursor, SetCursorPos};
    let Some(clip) = centre_clip(hwnd) else {
        return;
    };
    // SAFETY: plain calls with a local rectangle.
    unsafe {
        let _ = SetCursorPos(clip.left, clip.top);
        ClipCursor(&clip);
    }
}

/// The centre of a client rectangle (client coordinates); `None` for an
/// empty one (a minimized window).
fn client_centre(left: i32, top: i32, right: i32, bottom: i32) -> Option<(i32, i32)> {
    (right > left && bottom > top).then_some(((left + right) / 2, (top + bottom) / 2))
}

/// The 1×1 clip at the window's client centre on screen, where a captured
/// cursor is kept ([`clip_cursor_to_client_center`]).
#[cfg(windows)]
fn centre_clip(hwnd: windows_sys::Win32::Foundation::HWND) -> Option<windows_sys::Win32::Foundation::RECT> {
    use windows_sys::Win32::Foundation::{POINT, RECT};
    use windows_sys::Win32::Graphics::Gdi::ClientToScreen;
    use windows_sys::Win32::UI::WindowsAndMessaging::GetClientRect;
    let mut rc = RECT::default();
    // SAFETY: plain calls on the title's window with local out values.
    unsafe {
        if GetClientRect(hwnd, &mut rc) == 0 {
            return None;
        }
        let (x, y) = client_centre(rc.left, rc.top, rc.right, rc.bottom)?;
        let mut c = POINT { x, y };
        ClientToScreen(hwnd, &mut c);
        Some(RECT { left: c.x, top: c.y, right: c.x + 1, bottom: c.y + 1 })
    }
}

/// When the captured cursor's clip was last checked (µs, `super::now`).
static CLIP_CHECKED_AT: AtomicU64 = AtomicU64::new(0);
/// How often [`keep_clipped`] checks the clip at most, unless forced.
const CLIP_CHECK_US: u64 = 50_000;

/// Whether a check of the clip is due at `now`, the last at `last` (µs).
fn clip_check_due(now: u64, last: u64, force: bool) -> bool {
    force || now.saturating_sub(last) >= CLIP_CHECK_US
}

/// Puts the captured cursor's clip back if it is not the window's any more,
/// at most every [`CLIP_CHECK_US`] unless `force`, and only while the
/// window is in front. `set_capture` clips the cursor once, and Windows
/// drops or replaces a clip whenever another window takes the front even
/// for a moment (a notification, an overlay, a launcher) or the window
/// moves, resizes or changes display. The hidden cursor then went where
/// the mouse took it, and clicks landed on the windows behind the game
/// (whose button-up messages the game then never saw).
#[cfg(windows)]
fn keep_clipped(hwnd: windows_sys::Win32::Foundation::HWND, force: bool) {
    use windows_sys::Win32::Foundation::RECT;
    use windows_sys::Win32::UI::WindowsAndMessaging::{GetClipCursor, GetForegroundWindow};
    if !CAPTURED.load(Ordering::Relaxed) {
        return;
    }
    let now = super::now();
    if !clip_check_due(now, CLIP_CHECKED_AT.load(Ordering::Relaxed), force) {
        return;
    }
    CLIP_CHECKED_AT.store(now, Ordering::Relaxed);
    // SAFETY: plain calls with local out values.
    unsafe {
        if GetForegroundWindow() != hwnd {
            return;
        }
        let Some(want) = centre_clip(hwnd) else {
            return;
        };
        let mut clip = RECT::default();
        let same = GetClipCursor(&mut clip) != 0
            && (clip.left, clip.top, clip.right, clip.bottom) == (want.left, want.top, want.right, want.bottom);
        if !same {
            clip_cursor_to_client_center(hwnd);
        }
    }
}

/// Acquires, transfers, or releases relative mouse capture for `hwnd`.
///
/// Returns `true` when `capture` is `true` and `hwnd` holds active mouse capture
/// (with Raw Input registered to `hwnd`), or `false` when releasing capture
/// (`capture == false`) or when capture acquisition fails (`hwnd` is null,
/// KB+M is disabled, or `RegisterRawInputDevices` fails — leaving any existing
/// capture owner undisturbed).
#[cfg(windows)]
pub fn set_capture(hwnd: windows_sys::Win32::Foundation::HWND, capture: bool) -> bool {
    let target = hwnd as usize;
    if capture {
        if target == 0 {
            return false;
        }
        let _state_guard = CAPTURE_STATE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        if !register_raw_mouse_for(target) {
            return false;
        }
        let hidden_here = thread_hidden_by_hwnd();
        let prev_hwnd = CAPTURE_HWND.swap(target, Ordering::AcqRel);
        let prev = CAPTURED.swap(true, Ordering::AcqRel);
        if !prev {
            os_clip_center(hwnd);
            hide_cursor_on_this_thread(target);
            if prev_hwnd != 0 && prev_hwnd != target && hidden_here != prev_hwnd {
                os_post_cursor_sync(prev_hwnd);
            }
            tracing::debug!(
                hwnd = format_args!("{hwnd:p}"),
                "mouse: captured for camera look (centre-locked)"
            );
        } else if prev_hwnd != target {
            os_clip_center(hwnd);
            // Win32 ShowCursor maintains a per-thread display count: hide once on
            // this thread (or hand off ownership on the same thread without a second
            // hide) and post WM_NULL to prev_hwnd when it ran on another thread.
            hide_cursor_on_this_thread(target);
            if prev_hwnd != 0 && hidden_here != prev_hwnd {
                os_post_cursor_sync(prev_hwnd);
            }
            tracing::debug!(
                from = format_args!("{prev_hwnd:#x}"),
                to = format_args!("{hwnd:p}"),
                "mouse: capture transferred to foreground window"
            );
        } else {
            hide_cursor_on_this_thread(target);
        }
        FOCUS_RELEASED.store(false, Ordering::Relaxed);
        true
    } else {
        let _state_guard = CAPTURE_STATE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let current_hwnd = CAPTURE_HWND.load(Ordering::Acquire);
        if target != 0 && current_hwnd != 0 && current_hwnd != target {
            drop(_state_guard);
            reconcile_thread_cursor();
            return false;
        }
        let hidden_here = thread_hidden_by_hwnd();
        let prev_hwnd = CAPTURE_HWND.swap(0, Ordering::AcqRel);
        let prev = CAPTURED.swap(false, Ordering::AcqRel);
        if prev {
            os_unclip();
            if hidden_here != 0 {
                show_cursor_on_this_thread();
            }
            if prev_hwnd != 0 && hidden_here != prev_hwnd {
                os_post_cursor_sync(prev_hwnd);
            }
            MOUSE_BUTTONS.store(0, Ordering::Relaxed);
            RIGHT_STICK_MOUSE_ACTIVE.store(false, Ordering::Relaxed);
            discard_motion();
            tracing::debug!("mouse: released");
        } else if hidden_here != 0 {
            show_cursor_on_this_thread();
        }
        false
    }
}

/// What the open world map does with a window message: whether the mouse is
/// let go for it (and taken back once the map closes), and whether the
/// message goes to the map (`crate::mapmouse`) instead of the play handling.
#[cfg(windows)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct MapRoute {
    let_go: bool,
    to_map: bool,
}

/// [`MapRoute`] of `message` while the map is open. With
/// `LARP_MAP_MOUSE=wheel` (`wheel_only`) the mouse is never let go and the
/// map gets the wheel alone: moves, raw input and the buttons stay on the
/// captured path, as in play.
#[cfg(windows)]
fn map_route(wheel_only: bool, message: u32) -> MapRoute {
    use windows_sys::Win32::UI::WindowsAndMessaging as wm;
    if wheel_only {
        return MapRoute {
            let_go: false,
            to_map: message == wm::WM_MOUSEWHEEL,
        };
    }
    let to_map = matches!(
        message,
        wm::WM_MOUSEMOVE
            | wm::WM_LBUTTONDOWN
            | wm::WM_LBUTTONUP
            | wm::WM_RBUTTONDOWN
            | wm::WM_RBUTTONUP
            | wm::WM_MBUTTONDOWN
            | wm::WM_MBUTTONUP
            | wm::WM_XBUTTONDOWN
            | wm::WM_MOUSEWHEEL
    );
    // Only physical mouse activity lets go of the capture: any other window
    // message leaves a pad-driven map alone, so opening the map with a
    // controller never pops the OS cursor. Touching the mouse still takes
    // over at once (raw input releases it; the next move or click drives).
    MapRoute {
        let_go: to_map || message == wm::WM_INPUT,
        to_map,
    }
}

/// A let-go for the map, the F10 menu or a focus loss was taken back only on a
/// mouse move (or click), which a pad player never makes: the pointer stayed on
/// screen. Called from each input poll; once the map / menu is shut or the
/// window is in front again it nudges the window (`WM_NULL`), whose handling
/// takes the mouse back.
#[cfg(windows)]
pub(super) fn retake_after_release() {
    let hwnd = raw_input_hwnd();
    if hwnd == 0 || !mnk_enabled() {
        return;
    }
    if crate::settings::is_open() {
        // Promote an F10 press observed before the poll thread opened the menu
        // even when no window message arrives while the menu is open.
        let _ = MENU_CAPTURE.compare_exchange(
            MENU_CAP_F10_PENDING,
            MENU_CAP_OPEN,
            Ordering::Relaxed,
            Ordering::Relaxed,
        );
        return;
    }
    let pending = MAP_RELEASED.load(Ordering::Relaxed)
        || MENU_CAPTURE.load(Ordering::Relaxed) == MENU_CAP_OPEN
        || FOCUS_RELEASED.load(Ordering::Relaxed);
    // Only while the window is in front: the handler's take-back needs it, so a
    // window behind another is not nudged once a poll until it comes back.
    if pending && os_is_foreground(hwnd) && !crate::mapmouse::is_map_active() {
        os_post_cursor_sync(hwnd);
    }
}

/// Before a focus loss lets the mouse go: whether it was held (or only let go
/// for the map / menu), so it is taken back once the window is in front again.
#[cfg(windows)]
fn note_focus_release(target: usize) {
    if owns_capture(target)
        || MAP_RELEASED.load(Ordering::Relaxed)
        || MENU_CAPTURE.load(Ordering::Relaxed) != MENU_CAP_IDLE
    {
        FOCUS_RELEASED.store(true, Ordering::Relaxed);
    }
}

#[cfg(windows)]
fn os_is_foreground(hwnd: usize) -> bool {
    #[cfg(test)]
    if let Some(fg) = with_mock_os(|mock| mock.foreground) {
        return fg == hwnd;
    }
    // SAFETY: `GetForegroundWindow` takes no arguments and the returned HWND is
    // compared solely as an address without dereferencing.
    unsafe { windows_sys::Win32::UI::WindowsAndMessaging::GetForegroundWindow() as usize == hwnd }
}

#[cfg(windows)]
fn should_hide_pad_cursor(message: u32, lparam: isize, foreground: bool) -> bool {
    use windows_sys::Win32::UI::WindowsAndMessaging as wm;
    message == wm::WM_SETCURSOR && foreground && (lparam as u16) == wm::HTCLIENT as u16
}

#[cfg(windows)]
pub fn handle_window_message(
    hwnd: windows_sys::Win32::Foundation::HWND,
    message: u32,
    wparam: usize,
    lparam: isize,
) -> bool {
    use windows_sys::Win32::UI::WindowsAndMessaging as wm;

    super::host::keyboard_message(message, wparam, lparam);
    reconcile_thread_cursor();

    let target = hwnd as usize;
    let cleared_raw_target = if matches!(message, wm::WM_DESTROY | wm::WM_NCDESTROY) {
        clear_raw_input_hwnd(target)
    } else {
        false
    };
    if pad_cursor::handle(hwnd, message, wparam, lparam) {
        return true;
    }

    // Clear analog levels for the owning window even when KB+M was disabled
    // before its focus or teardown message arrived.
    let loses_owning_focus = match message {
        wm::WM_KILLFOCUS => owns_window_focus(capture_hwnd(), raw_input_hwnd(), target),
        wm::WM_ACTIVATE if (wparam & 0xFFFF) == 0 => {
            owns_window_focus(capture_hwnd(), raw_input_hwnd(), target)
        }
        wm::WM_DESTROY | wm::WM_NCDESTROY => {
            let cap = capture_hwnd();
            target != 0
                && if cap != 0 {
                    cap == target
                } else {
                    cleared_raw_target || owns_window_focus(0, raw_input_hwnd(), target)
                }
        }
        _ => false,
    };
    if loses_owning_focus {
        reset_analog_trigger_levels();
    }

    if !mnk_enabled() {
        if owns_capture(target) {
            FOCUS_RELEASED.store(false, Ordering::Relaxed);
            MAP_RELEASED.store(false, Ordering::Relaxed);
            MENU_CAPTURE.store(MENU_CAP_IDLE, Ordering::Relaxed);
            set_capture(hwnd, false);
        }
        return message == pad_cursor::SETTINGS_OPENED
            || pad_cursor::hide_client_cursor(hwnd, message, lparam);
    }
    if target != 0
        && !matches!(message, wm::WM_INPUT | wm::WM_DESTROY | wm::WM_NCDESTROY)
        && raw_input_hwnd() == 0
    {
        let _ = register_raw_mouse_if_unset(target);
    }

    // Fast path for high-rate captured `WM_INPUT` packets: skip the map activity check
    // when the 8 ms poll recently confirmed the map is closed.
    let hint_fresh = {
        let last = LAST_MAP_POLL_US.load(Ordering::Acquire);
        last != 0 && super::now().saturating_sub(last) <= MAP_HINT_MAX_AGE_US
    };
    let map_generation = if message == wm::WM_INPUT
        && owns_capture(target)
        && !MAP_RELEASED.load(Ordering::Relaxed)
        && hint_fresh
        && !MAP_OPEN_HINT.load(Ordering::Relaxed)
    {
        None
    } else {
        crate::mapmouse::active_input_generation()
    };
    let menu_open = crate::settings::is_open();
    if menu_open {
        if owns_capture(target) {
            set_capture(hwnd, false);
            MENU_CAPTURE.store(MENU_CAP_OPEN, Ordering::Relaxed);
        } else if MENU_CAPTURE.load(Ordering::Relaxed) == MENU_CAP_F10_PENDING
            && owns_window_focus(capture_hwnd(), raw_input_hwnd(), target)
        {
            MENU_CAPTURE.store(MENU_CAP_OPEN, Ordering::Relaxed);
        }
    }

    if message == pad_cursor::SETTINGS_OPENED {
        if menu_open && controls_mode() == ControlsMode::Auto {
            pad_cursor::restore_for_settings(hwnd);
        }
        return true;
    }

    if let Some(generation) = map_generation {
        let pad_active = pad_last_active();
        let route = map_route(crate::mapmouse::wheel_only(), message);
        if route.let_go && owns_capture(target) && !pad_active {
            set_capture(hwnd, false);
            MAP_RELEASED.store(true, Ordering::Relaxed);
        }
        if pad_active && owns_capture(target) {
            if message == wm::WM_INPUT {
                if os_raw_mouse_delta(lparam).is_some_and(|(dx, dy)| {
                    dx.unsigned_abs().saturating_add(dy.unsigned_abs()) >= 4
                }) {
                    note_kbm_activity();
                    set_capture(hwnd, false);
                    MAP_RELEASED.store(true, Ordering::Relaxed);
                }
                return false;
            }
            if matches!(message, wm::WM_LBUTTONDOWN | wm::WM_RBUTTONDOWN | wm::WM_MBUTTONDOWN) {
                // Reveal the cursor before forwarding a click whose position was hidden.
                note_kbm_activity();
                set_capture(hwnd, false);
                MAP_RELEASED.store(true, Ordering::Relaxed);
                if direct_actions_active() && route.to_map {
                    return crate::mapmouse::on_message(generation, hwnd, message, wparam, lparam);
                }
                return false;
            }
            if matches!(message, wm::WM_XBUTTONDOWN | wm::WM_MOUSEWHEEL) {
                note_kbm_activity();
                set_capture(hwnd, false);
                MAP_RELEASED.store(true, Ordering::Relaxed);
                if route.to_map {
                    let handled = crate::mapmouse::on_message(generation, hwnd, message, wparam, lparam);
                    return direct_actions_active() && handled;
                }
                return false;
            }
        }
        if route.to_map && owns_window_focus(capture_hwnd(), raw_input_hwnd(), target) {
            if crate::mapmouse::on_message(generation, hwnd, message, wparam, lparam) {
                note_kbm_activity();
                if pad_active && owns_capture(target) {
                    set_capture(hwnd, false);
                    MAP_RELEASED.store(true, Ordering::Relaxed);
                }
            }
            return direct_actions_active();
        }
        // One pointer on the map: its ring, not the Windows arrow with it.
        if message == wm::WM_SETCURSOR
            && (lparam as u16) == wm::HTCLIENT as u16
            && !crate::mapmouse::wheel_only()
            && crate::mapmouse::pointer_on_map(hwnd)
        {
            // SAFETY: no cursor, on the window's own thread.
            unsafe { wm::SetCursor(std::ptr::null_mut()) };
            return true;
        }
    } else if (MAP_RELEASED.load(Ordering::Relaxed)
        || MENU_CAPTURE.load(Ordering::Relaxed) == MENU_CAP_OPEN
        || (FOCUS_RELEASED.load(Ordering::Relaxed) && os_is_foreground(target)))
        && matches!(message, wm::WM_MOUSEMOVE | wm::WM_INPUT | wm::WM_NULL)
        && !menu_open
        && (message == wm::WM_NULL
            || !pad_last_active()
            || (message == wm::WM_MOUSEMOVE && uncaptured_mouse_moved(lparam) && {
                note_kbm_activity();
                true
            }))
        && owns_window_focus(capture_hwnd(), raw_input_hwnd(), target)
        && set_capture(hwnd, true)
    {
        MAP_RELEASED.store(false, Ordering::Relaxed);
        MENU_CAPTURE.store(MENU_CAP_IDLE, Ordering::Relaxed);
        FOCUS_RELEASED.store(false, Ordering::Relaxed);
    }

    if !menu_open
        && matches!(
            message,
            wm::WM_LBUTTONDOWN
                | wm::WM_RBUTTONDOWN
                | wm::WM_MBUTTONDOWN
                | wm::WM_XBUTTONDOWN
                | wm::WM_MOUSEWHEEL
        )
    {
        super::note_input(super::LastInput::KeyboardMouse);
    }

    match message {
        wm::WM_SIZE | wm::WM_MOVE | wm::WM_WINDOWPOSCHANGED | wm::WM_DISPLAYCHANGE => {
            if owns_capture(target) {
                keep_clipped(hwnd, true);
            }
            false
        }
        wm::WM_SETFOCUS => {
            if direct_actions_active() { super::actions::reset_gestures(); }
            if target != 0 {
                let _ = register_raw_mouse_for(target);
            }
            if owns_capture(target) {
                os_clip_center(hwnd);
            }
            false
        }
        wm::WM_KILLFOCUS => {
            if owns_window_focus(capture_hwnd(), raw_input_hwnd(), target) {
                if direct_actions_active() { super::actions::reset_gestures(); }
                note_focus_release(target);
                MAP_RELEASED.store(false, Ordering::Relaxed);
                MENU_CAPTURE.store(MENU_CAP_IDLE, Ordering::Relaxed);
                crate::mapmouse::on_focus_lost();
                set_capture(hwnd, false);
            }
            false
        }
        wm::WM_ACTIVATE => {
            if (wparam & 0xFFFF) == 0 {
                if owns_window_focus(capture_hwnd(), raw_input_hwnd(), target) {
                    if direct_actions_active() { super::actions::reset_gestures(); }
                    note_focus_release(target);
                    MAP_RELEASED.store(false, Ordering::Relaxed);
                    MENU_CAPTURE.store(MENU_CAP_IDLE, Ordering::Relaxed);
                    crate::mapmouse::on_focus_lost();
                    set_capture(hwnd, false);
                }
            } else {
                if target != 0 {
                    let _ = register_raw_mouse_for(target);
                }
                if owns_capture(target) {
                    os_clip_center(hwnd);
                }
            }
            false
        }
        wm::WM_DESTROY | wm::WM_NCDESTROY => {
            let cap = capture_hwnd();
            let owns_focus = if cap != 0 {
                cap == target
            } else {
                cleared_raw_target || owns_window_focus(0, raw_input_hwnd(), target)
            };
            if target != 0 && owns_focus {
                if direct_actions_active() { super::actions::reset_gestures(); }
                FOCUS_RELEASED.store(false, Ordering::Relaxed);
                MAP_RELEASED.store(false, Ordering::Relaxed);
                MENU_CAPTURE.store(MENU_CAP_IDLE, Ordering::Relaxed);
                crate::mapmouse::on_focus_lost();
                set_capture(hwnd, false);
            }
            false
        }
        wm::WM_LBUTTONDOWN => {
            if REBIND_ACTION_CAPTURE.load(Ordering::Relaxed) {
                REBIND_MOUSE_VK.store(0x01, Ordering::Relaxed);
                return true;
            }
            if menu_open {
                return false;
            }
            if !owns_capture(target) {
                if super::maps_keys() && set_capture(hwnd, true) {
                    MENU_CAPTURE.store(MENU_CAP_IDLE, Ordering::Relaxed);
                    return true;
                }
                return false;
            }
            mouse_down(MB_LEFT);
            note_direct_press(MB_LEFT);
            false
        }
        wm::WM_LBUTTONUP => {
            if !is_captured() || owns_capture(target) {
                MOUSE_BUTTONS.fetch_and(!MB_LEFT, Ordering::Relaxed);
            }
            false
        }
        wm::WM_RBUTTONDOWN => {
            if REBIND_ACTION_CAPTURE.load(Ordering::Relaxed) {
                REBIND_MOUSE_VK.store(0x02, Ordering::Relaxed);
                return true;
            }
            if owns_capture(target) {
                mouse_down(MB_RIGHT);
                note_direct_press(MB_RIGHT);
            }
            false
        }
        wm::WM_RBUTTONUP => {
            if !is_captured() || owns_capture(target) {
                MOUSE_BUTTONS.fetch_and(!MB_RIGHT, Ordering::Relaxed);
            }
            false
        }
        wm::WM_MBUTTONDOWN => {
            if REBIND_CAPTURING.load(Ordering::Relaxed) {
                REBIND_MOUSE_VK.store(0x04, Ordering::Relaxed);
                return true;
            }
            if owns_capture(target) {
                mouse_down(MB_MIDDLE);
                note_direct_press(MB_MIDDLE);
            }
            false
        }
        wm::WM_MBUTTONUP => {
            if !is_captured() || owns_capture(target) {
                MOUSE_BUTTONS.fetch_and(!MB_MIDDLE, Ordering::Relaxed);
            }
            false
        }
        wm::WM_XBUTTONDOWN => {
            let hi = (wparam >> 16) as u16;
            if REBIND_CAPTURING.load(Ordering::Relaxed) {
                if hi == 1 {
                    REBIND_MOUSE_VK.store(0x05, Ordering::Relaxed);
                    return true;
                } else if hi == 2 {
                    REBIND_MOUSE_VK.store(0x06, Ordering::Relaxed);
                    return true;
                }
            }
            if owns_capture(target) {
                note_kbm_activity();
                if hi == 1 {
                    mouse_down(MB_X1);
                    note_direct_press(MB_X1);
                } else if hi == 2 {
                    mouse_down(MB_X2);
                    note_direct_press(MB_X2);
                }
            }
            false
        }
        wm::WM_XBUTTONUP => {
            let hi = (wparam >> 16) as u16;
            if !is_captured() || owns_capture(target) {
                if hi == 1 {
                    MOUSE_BUTTONS.fetch_and(!MB_X1, Ordering::Relaxed);
                } else if hi == 2 {
                    MOUSE_BUTTONS.fetch_and(!MB_X2, Ordering::Relaxed);
                }
            }
            false
        }
        wm::WM_MOUSEWHEEL => {
            if REBIND_ACTION_CAPTURE.load(Ordering::Relaxed) {
                let delta = ((wparam >> 16) as u16) as i16;
                if delta != 0 { REBIND_MOUSE_VK.store(if delta > 0 { 0x07 } else { 0x0A }, Ordering::Relaxed); }
                return true;
            }
            if owns_capture(target) {
                note_kbm_activity();
                let delta = ((wparam >> 16) as u16) as i16;
                let signed = if WHEEL_INVERT.load(Ordering::Relaxed) {
                    -i32::from(delta)
                } else {
                    i32::from(delta)
                };
                WHEEL_ACCUM.fetch_add(signed, Ordering::Relaxed);
                if direct_actions_active() { WHEEL_PAD_SCROLL.fetch_add(signed, Ordering::Relaxed); }
            }
            false
        }
        wm::WM_SYSKEYDOWN => {
            // On Windows, F10 delivers WM_SYSKEYDOWN rather than WM_KEYDOWN.
            // Release capture when opening the menu and mark it to re-capture on close.
            if wparam == 0x79 /* VK_F10 */ && owns_capture(target) && !menu_open {
                set_capture(hwnd, false);
                MENU_CAPTURE.store(MENU_CAP_F10_PENDING, Ordering::Relaxed);
            }
            false
        }
        wm::WM_KEYDOWN => {
            // F10 releases mouse capture cleanly (and re-captures on close); F5 toggles force on-foot mode,
            // F6 toggles cursor capture, F8 cycles vehicle camera auto-center when hooked,
            // F11 toggles the analog trigger keys, and '[' / ']' adjust look sensitivity live.
            let is_repeat = (lparam & (1 << 30)) != 0;
            if wparam == 0x79 /* VK_F10 */ {
                if owns_capture(target) && !menu_open {
                    set_capture(hwnd, false);
                    MENU_CAPTURE.store(MENU_CAP_F10_PENDING, Ordering::Relaxed);
                }
            } else if !is_repeat
                && !menu_open
                && !REBIND_CAPTURING.load(Ordering::Relaxed)
            {
                if wparam == 0x74 /* VK_F5 */ {
                    let next = !FORCE_ON_FOOT_MODE.fetch_xor(true, Ordering::SeqCst);
                    tracing::info!(active = next, "mouse: force on-foot mode toggled (F5)");
                    return true;
                } else if wparam == 0x75 /* VK_F6 */ {
                    if is_captured() {
                        if owns_capture(target) {
                            MENU_CAPTURE.store(MENU_CAP_IDLE, Ordering::Relaxed);
                            set_capture(hwnd, false);
                            return true;
                        }
                    } else if set_capture(hwnd, true) {
                        MENU_CAPTURE.store(MENU_CAP_IDLE, Ordering::Relaxed);
                        return true;
                    }
                } else if wparam == 0x7A /* VK_F11 */ {
                    toggle_analog_triggers();
                    return true;
                } else if wparam == 0x77 /* VK_F8 */
                    && crate::vehicle::auto_center_hook_active()
                {
                    let next = crate::vehicle::cycle_auto_center();
                    let _ = set_vehicle_auto_center_mode(next);
                    return true;
                } else if owns_capture(target) {
                    if wparam == 0xDB /* '[' */ {
                        let next = adjust_sensitivity(1.0 / 1.15);
                        tracing::info!(sensitivity = next, "mouse sensitivity decreased");
                        return true;
                    } else if wparam == 0xDD /* ']' */ {
                        let next = adjust_sensitivity(1.15);
                        tracing::info!(sensitivity = next, "mouse sensitivity increased");
                        return true;
                    }
                }
            }
            false
        }
        wm::WM_INPUT => {
            if !owns_capture(target) {
                return false;
            }
            keep_clipped(hwnd, false);
            if let Some((dx, dy)) = os_raw_mouse_delta(lparam) {
                accumulate_mouse_motion(dx, dy);
            }
            false
        }
        _ => false,
    }
}

struct LookFilter {
    vx: f32,
    vy: f32,
    last: Option<Instant>,
    last_motion: Option<Instant>,
}

static LOOK_FILTER: Mutex<LookFilter> = Mutex::new(LookFilter {
    vx: 0.0,
    vy: 0.0,
    last: None,
    last_motion: None,
});

/// Converts raw mouse counts into a responsive right-stick vector using Darner's
/// velocity-filtered radial deadzone-clear curve (`0.24 + 0.76 * len.min(1.0)`).
/// Clearing the game's ~0.24 right-stick deadzone radially preserves exact aim
/// direction while keeping slow and fast mouse sweeps responsive (Issues #11, #30).
fn smooth_mouse_stick(dx: f32, dy: f32, sens: f32, invert_y: bool) -> (f32, f32) {
    let now = Instant::now();
    let (vx, vy) = {
        let mut f = LOOK_FILTER.lock().unwrap_or_else(|e| e.into_inner());
        let dt = f
            .last
            .replace(now)
            .map(|t| now.duration_since(t).as_secs_f32())
            .unwrap_or(0.004)
            .clamp(0.001, 0.05);
        if dx != 0.0 || dy != 0.0 {
            f.last_motion = Some(now);
        }
        if f.last_motion
            .is_none_or(|t| now.duration_since(t).as_millis() >= 40)
        {
            f.vx = 0.0;
            f.vy = 0.0;
            return (0.0, 0.0);
        }
        // Exponential smoothing (~20 ms tau, matching Darner's mnk.rs)
        let weight = 1.0 - (-dt / 0.020).exp();
        // Scale so `sensitivity = 1.0` maps ~800 counts/sec to full stick deflection
        // (responsive PC-like feel; scales linearly with `sensitivity` in controls.ini).
        let scale = sens * 0.00125 / dt;
        let y_sign = if invert_y { 1.0 } else { -1.0 };
        let target_x = dx * scale;
        let target_y = dy * y_sign * scale;
        f.vx += weight * (target_x - f.vx);
        f.vy += weight * (target_y - f.vy);
        (f.vx, f.vy)
    };

    let length = vx.hypot(vy);
    if length <= 0.001 {
        return (0.0, 0.0);
    }
    // Darner radial deadzone clear (0.24 floor, linear to 1.0) preserving exact angle.
    let gain = (0.24 + 0.76 * length.min(1.0)) / length;
    ((vx * gain).clamp(-1.0, 1.0), (vy * gain).clamp(-1.0, 1.0))
}

/// Whether a Windows Alt system chord (`Alt+Enter`, `Alt+Tab`, `Alt+F4`) is
/// currently held, so those keys do not leak into gameplay bindings or stick drags.
fn is_alt_system_chord(keys: &[KeyState]) -> bool {
    key_held(keys, 0x12) && (key_held(keys, 0x0D) || key_held(keys, 0x09) || key_held(keys, 0x73))
}

pub(super) fn bound_vk_held(keys: &[KeyState], mb: u32, vk: u8) -> bool {
    if matches!(vk, 0x09 | 0x0D | 0x12 | 0x73 | 0xA4 | 0xA5) && is_alt_system_chord(keys) {
        return false;
    }
    match vk {
        0x01 => mb & MB_LEFT != 0,
        0x02 => mb & MB_RIGHT != 0,
        0x04 => mb & MB_MIDDLE != 0,
        0x05 => mb & MB_X1 != 0,
        0x06 => mb & MB_X2 != 0,
        _ => key_held(keys, vk),
    }
}

fn any_bound_vk_held(keys: &[KeyState], mb: u32, vks: &[u8]) -> bool {
    vks.iter().any(|&vk| bound_vk_held(keys, mb, vk))
}

fn held_f32(keys: &[KeyState], mb: u32, vks: &[u8]) -> f32 {
    if any_bound_vk_held(keys, mb, vks) { 1.0 } else { 0.0 }
}

/// Whether `vk` is one of the four movement keys, so a mouse button bound
/// there does only that and not its default pad button.
fn is_move_vk(cfg: &Bindings, vk: u8) -> bool {
    [&cfg.move_up, &cfg.move_down, &cfg.move_left, &cfg.move_right].iter().any(|v| v.contains(&vk))
}

/// Whether `vk` names a mouse button (Mouse1..Mouse5), not a keyboard key.
fn is_mouse_vk(vk: u8) -> bool {
    matches!(vk, 0x01 | 0x02 | 0x04 | 0x05 | 0x06)
}

/// `F5` temporarily overrides `keyboard_driving` back to on-foot bindings
/// (useful in scripted vehicle seats where the game expects normal prompts).
static FORCE_ON_FOOT_MODE: AtomicBool = AtomicBool::new(false);

fn mouse_stick_holds(
    cfg: &Bindings,
    keys: &[KeyState],
    mb: u32,
    direct_active: bool,
    captured: bool,
    map_open: bool,
) -> (bool, bool, bool) {
    let alt_chord = is_alt_system_chord(keys);
    let rs_mouse_held = direct_active
        && captured
        && !alt_chord
        && cfg.right_stick_mouse_vk != 0
        && bound_vk_held(keys, mb, cfg.right_stick_mouse_vk);
    let drag_ok = captured && !map_open && !alt_chord;
    let left_drag_held = drag_ok && any_bound_vk_held(keys, mb, &cfg.left_drag_vks);
    let right_drag_held = drag_ok && any_bound_vk_held(keys, mb, &cfg.right_drag_vks);
    (rs_mouse_held, left_drag_held, right_drag_held)
}

fn normalize_unit_circle(x: f32, y: f32) -> (f32, f32) {
    let len = x.hypot(y);
    if len > 1.0 { (x / len, y / len) } else { (x, y) }
}

/// Shift / Ctrl (either side): the lean keys at the wheel.
fn is_lean_key(vk: u8) -> bool {
    matches!(vk, 0x10 | 0x11 | 0xA0..=0xA3)
}

/// A key (or mouse button) bound to LB, the weapon / item wheel, is held.
fn lb_key_held(cfg: &Bindings, keys: &[KeyState], mb: u32) -> bool {
    cfg.buttons
        .iter()
        .any(|&(vk, bit)| bit == LEFT_SHOULDER && bound_vk_held(keys, mb, vk))
}

/// Whether keyboard driving overrides stay active (driver or boat-driver seat, outside pause/shop menus).
fn driving_active(
    keyboard_driving: bool,
    seat: crate::vehicle::Seat,
    hud_menu: crate::mousehook::HudMenuState,
) -> bool {
    keyboard_driving
        && !hud_menu.blocks_vehicle_overrides()
        && matches!(
            seat,
            crate::vehicle::Seat::Driver | crate::vehicle::Seat::BoatDriver
        )
}

/// Tracks how the current hold of the driving radio key (`Q` -> D-pad Left) began:
/// `Radio` when `Q` is pressed without `LB` held while driving (keeping D-pad Left
/// latched across subsequent `Tab` (`LB`) presses until `Q` is released), or
/// `TabFirst` when `LB` is already held (or driving overrides yield), preventing a
/// momentary `LB` release mid-hold from re-arming `Radio`.
fn advance_radio_latch(
    state: &mut RadioLatchState,
    driving: bool,
    radio_held: bool,
    lb_held: bool,
) -> bool {
    if !radio_held {
        *state = RadioLatchState::Idle;
        return false;
    }
    if !driving {
        *state = RadioLatchState::TabFirst;
        return false;
    }
    if *state == RadioLatchState::Idle {
        *state = if lb_held {
            RadioLatchState::TabFirst
        } else {
            RadioLatchState::Radio
        };
    }
    *state == RadioLatchState::Radio
}

fn eval_buttons(
    cfg: &Bindings,
    keys: &[KeyState],
    mb: u32,
    seat: Seat,
    lean_keys_yield: bool,
    direct_active: bool,
) -> u32 {
    let driving = matches!(seat, Seat::Driver | Seat::BoatDriver);
    eval_buttons_latched(
        cfg,
        keys,
        mb,
        seat,
        driving,
        lean_keys_yield,
        false,
        direct_active,
    )
}

#[allow(clippy::too_many_arguments)]
fn eval_buttons_latched(
    cfg: &Bindings,
    keys: &[KeyState],
    mb: u32,
    seat: Seat,
    driving: bool,
    lean_keys_yield: bool,
    radio_latched: bool,
    direct_active: bool,
) -> u32 {
    // Horn / radio / headlights keys act only at the wheel; their on-foot action stays on foot.
    // While the weapon / item wheel key (LB, Tab) is held they keep their on-foot action
    // there too: the wheel's "next panel" prompt is RB (Q), which the radio key would
    // otherwise turn into D-pad Left, so Tab + Q could not switch panels on a bike or in a car.
    // Exception: when the radio key was pressed before LB (`radio_latched`), keep D-pad Left
    // latched so `Q` -> `Tab` in the radio wheel keeps stepping stations.
    let in_vehicle = driving && !lb_key_held(cfg, keys, mb);
    let radio_active = in_vehicle || (driving && radio_latched);
    // At the wheel Shift / Ctrl lean, and the configurable handbrake key (default
    // Space) acts as Xbox A handbrake instead of its on-foot binding — yielding
    // back to its on-foot binding (Xbox X) in Cinematic Camera so holding Space
    // enables/disables Auto Drive as prompted on screen.
    // In Cinematic Camera and the title's other non-gameplay vehicle cameras
    // (body / mod shop menus) Shift / Ctrl keep their on-foot bindings too, so
    // Classic PC Ctrl is B (back / exit) there (#3227, #3449; from #3247 by guhttps).
    // An open weapon / item / radio wheel is the same (`lean_keys_yield`, from
    // `seat_buttons`): its prompts name the profile's keys, e.g. Modern PC's
    // Shift (A) to put on an item.
    let lean_key = is_lean_key;
    let lean_active = driving && !lean_keys_yield;
    // Boats keep Space bound to jump even while steering.
    let handbrake_active = seat == Seat::Driver && lean_active && cfg.handbrake_vk != 0;
    let mut buttons = cfg
        .buttons
        .iter()
        .filter(|&&(vk, _)| {
            !(lean_active && lean_key(vk))
                && !(handbrake_active && vk == cfg.handbrake_vk)
                // Horn / radio / headlights keys do that, not their on-foot action, at the wheel.
                && !(in_vehicle
                    && (cfg.horn_vks.contains(&vk) || cfg.headlights_vks.contains(&vk)))
                && !(radio_active && cfg.radio_vks.contains(&vk))
                && bound_vk_held(keys, mb, vk)
        })
        .fold(0u32, |all, &(_, bit)| all | bit);
    if in_vehicle {
        if any_bound_vk_held(keys, mb, &cfg.horn_vks) {
            buttons |= LEFT_STICK;
        }
        if any_bound_vk_held(keys, mb, &cfg.headlights_vks) {
            buttons |= cfg.pad_layout.headlights_button();
        }
    }
    // D-pad Left is radio on foot and the indicator / vehicle menu at the wheel.
    if radio_active && any_bound_vk_held(keys, mb, &cfg.radio_vks) {
        buttons |= LEFT;
    }
    if handbrake_active && bound_vk_held(keys, mb, cfg.handbrake_vk) {
        buttons |= A;
    }

    if any_bound_vk_held(keys, mb, &cfg.focus_vks) {
        buttons |= LEFT_STICK | RIGHT_STICK;
    }

    let mouse_claimed = |vk: u8| {
        cfg.buttons.iter().any(|&(k, _)| k == vk)
            || cfg.focus_vks.contains(&vk)
            || (handbrake_active && cfg.handbrake_vk == vk)
            || (direct_active && cfg.right_stick_mouse_vk == vk)
            || cfg.left_trigger_vk == vk
            || cfg.right_trigger_vk == vk
            || cfg.walk_vks.contains(&vk)
            || cfg.soft_trigger_vks.contains(&vk)
            || cfg.left_drag_vks.contains(&vk)
            || cfg.right_drag_vks.contains(&vk)
            || [
                &cfg.right_stick_up,
                &cfg.right_stick_down,
                &cfg.right_stick_left,
                &cfg.right_stick_right,
            ]
            .iter()
            .any(|vks| vks.contains(&vk))
            || is_move_vk(cfg, vk)
            || (in_vehicle && (cfg.horn_vks.contains(&vk) || cfg.headlights_vks.contains(&vk)))
            || (radio_active && cfg.radio_vks.contains(&vk))
    };
    if mb & MB_MIDDLE != 0 && !mouse_claimed(0x04) {
        buttons |= RIGHT_STICK;
    }
    if mb & MB_X1 != 0 && !mouse_claimed(0x05) {
        buttons |= LEFT_SHOULDER;
    }
    if mb & MB_X2 != 0 && !mouse_claimed(0x06) {
        buttons |= RIGHT_SHOULDER;
    }
    buttons
}

fn apply_driving_overrides(
    cfg: &Bindings,
    keys: &[KeyState],
    mb: u32,
    radial_wheel_active: bool,
    cinematic: bool,
    buttons: &mut u32,
    left_trigger: &mut f32,
    right_trigger: &mut f32,
    left_y: &mut f32,
) {
    let on = |vk: u8| -> f32 {
        if key_held(keys, vk) {
            1.0
        } else {
            0.0
        }
    };
    // Move up / down are gas / brake, Shift / Ctrl lean, and the handbrake key
    // sends A (in `eval_buttons`). In normal driving, LMB fires RB without RMB
    // strobing the LB wheel; in Cinematic Camera, RMB / LMB stay LT / RT so
    // `SPEED 1 / 2 / 3 [RMB] [LMB]` prompts work directly alongside W / S.
    // While the radial wheel is open, leave the on-foot LT / RT triggers
    // (RMB / LMB) intact for cycling items inside a slot without letting W / S
    // latch the triggers or LMB fire RB.
    if !radial_wheel_active {
        if cinematic {
            *left_trigger = (*left_trigger).max(held_f32(keys, mb, &cfg.move_down));
            *right_trigger = (*right_trigger).max(held_f32(keys, mb, &cfg.move_up));
        } else {
            *left_trigger = on(cfg.left_trigger_vk).max(held_f32(keys, mb, &cfg.move_down));
            *right_trigger = on(cfg.right_trigger_vk).max(held_f32(keys, mb, &cfg.move_up));
            if (mb & MB_LEFT) != 0 {
                *buttons |= RIGHT_SHOULDER;
            }
        }
    }
    // With the gameplay camera Shift / Ctrl lean, and W / S, being gas / brake,
    // leave the stick; with the wheel open neither moves it, as Shift / Ctrl press
    // their bindings there (`eval_buttons`). In a non-gameplay camera the move
    // keys keep the left stick (menu up / down).
    if !cinematic {
        *left_y = if radial_wheel_active {
            0.0
        } else {
            on(0x10) - on(0x11)
        };
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(u8)]
pub(super) enum PuzzleMode { #[default] None, Left, Right, Both, RightMotion }

#[derive(Default)]
pub(super) struct PuzzleStick { mode: PuzzleMode, position: (f32, f32), motion_until: u64, epoch: u64 }

impl PuzzleStick {
    fn update(&mut self, mode: PuzzleMode, dx: f32, dy: f32, range: f32, now: u64) -> PadState {
        if self.mode != mode { self.position = (0.0, 0.0); self.motion_until = 0; self.mode = mode; }
        if mode == PuzzleMode::None { return PadState::default(); }
        let range = range * 0.5;
        if mode == PuzzleMode::RightMotion {
            if dx != 0.0 || dy != 0.0 {
                self.position = normalize_unit_circle(dx / (range / 8.0), -dy / (range / 8.0));
                self.motion_until = now.saturating_add(50_000);
            } else if now >= self.motion_until { self.position = (0.0, 0.0); }
        } else {
            self.position = drag_step(self.position, dx, dy, range, false);
        }
        let (x, y) = drag_output(self.position);
        let mut pad = PadState::default();
        if matches!(mode, PuzzleMode::Left | PuzzleMode::Both) {
            pad.left_x = if mode == PuzzleMode::Both { -x } else { x };
            pad.left_y = y;
        }
        if matches!(mode, PuzzleMode::Right | PuzzleMode::Both | PuzzleMode::RightMotion) {
            pad.right_x = x;
            pad.right_y = y;
        }
        pad
    }
}

pub(super) fn reset_puzzle_motion() {
    PUZZLE_DX.store(0, Ordering::Relaxed);
    PUZZLE_DY.store(0, Ordering::Relaxed);
}

pub(super) fn puzzle_pad(stick: &mut PuzzleStick, mode: PuzzleMode) -> PadState {
    let dx = PUZZLE_DX.swap(0, Ordering::Relaxed) as f32;
    let dy = PUZZLE_DY.swap(0, Ordering::Relaxed) as f32;
    let epoch = super::actions::puzzle_epoch();
    if stick.epoch != epoch { *stick = PuzzleStick { epoch, ..PuzzleStick::default() }; }
    stick.update(mode, dx, dy, drag_range(), super::now())
}

#[cfg(test)]
#[test]
fn puzzle_mouse_controls_each_stick_and_resets_after_exit() {
    let mut stick = PuzzleStick::default();
    let left = stick.update(PuzzleMode::Left, 200.0, -100.0, 400.0, 0);
    assert!(left.left_x > 0.0 && left.left_y > 0.0);
    assert_eq!((left.right_x, left.right_y), (0.0, 0.0));
    assert_eq!(stick.update(PuzzleMode::Left, 0.0, 0.0, 400.0, 1), left);
    let right = stick.update(PuzzleMode::Right, 200.0, -100.0, 400.0, 2);
    assert_eq!((right.left_x, right.left_y), (0.0, 0.0));
    assert_eq!((right.right_x, right.right_y), (left.left_x, left.left_y));
    let both = stick.update(PuzzleMode::Both, 200.0, -100.0, 400.0, 3);
    assert_eq!(both.left_x, -both.right_x);
    assert_eq!(both.left_y, both.right_y);
    assert_eq!(stick.update(PuzzleMode::None, 0.0, 0.0, 400.0, 4), PadState::default());
    assert_eq!(stick.update(PuzzleMode::Both, 0.0, 0.0, 400.0, 5), PadState::default());
}

#[cfg(test)]
#[test]
fn puzzle_mouse_uses_twice_the_drag_sensitivity() {
    let mut position = PuzzleStick::default();
    let moved = position.update(PuzzleMode::Right, 100.0, 0.0, 400.0, 0);
    assert_eq!(moved.right_x, drag_output((0.5, 0.0)).0);
    let mut motion = PuzzleStick::default();
    let moved = motion.update(PuzzleMode::RightMotion, 5.0, 0.0, 400.0, 0);
    assert_eq!(moved.right_x, drag_output((0.2, 0.0)).0);
}

#[cfg(test)]
#[test]
fn puzzle_motion_survives_a_slow_read_but_returns_to_centre() {
    let mut stick = PuzzleStick::default();
    let moved = stick.update(PuzzleMode::RightMotion, 20.0, -10.0, 400.0, 1);
    assert!(moved.right_x > 0.0 && moved.right_y > 0.0);
    assert_eq!(stick.update(PuzzleMode::RightMotion, 0.0, 0.0, 400.0, 40_001), moved);
    assert_eq!(stick.update(PuzzleMode::RightMotion, 0.0, 0.0, 400.0, 50_001), PadState::default());
}

/// The game's stick dead zone, cleared radially for the puzzle drag (as the
/// mouse-look curve does) so a small drag already registers its direction.
const DRAG_DEAD_ZONE: f32 = 0.24;
/// Drags shorter than this (stick units) stay centered.
const DRAG_REST: f32 = 0.02;
const DEFAULT_DRAG_RANGE: f32 = 400.0;

/// `stick_drag_range` / `LARP_STICK_DRAG_RANGE`: mouse counts from the center
/// to a full stick (400 by default: about half an inch at 800 DPI).
static DRAG_RANGE_BITS: AtomicU32 = AtomicU32::new(0);
/// `flight_mouse` / `LARP_FLIGHT_MOUSE` (off by default): in the pilot's seat
/// (with flight keys bound) the mouse flies (pitch / roll on the left stick)
/// instead of turning the camera, like the classic PC "mouse control for flying".
static FLIGHT_MOUSE: AtomicBool = AtomicBool::new(false);

/// `wheel_phone_back` (on by default; no environment variable): at the wheel,
/// after the phone key (D-pad Up), a lean key that is also bound to B (Classic
/// PC: Ctrl) sends B, the phone's back / put-away prompt, instead of leaning (#4559).
static WHEEL_PHONE_BACK: AtomicBool = AtomicBool::new(true);

/// How long after the last phone input (D-pad, A or B) the phone counts as open
/// at the wheel. Past it a lean key leans again, as before.
const WHEEL_PHONE_IDLE: std::time::Duration = std::time::Duration::from_secs(8);

/// Keep the phone's B/back binding active briefly after a back press. This
/// lets a second press navigate out of a nested phone screen before Ctrl/Shift
/// returns to its normal lean action.
const WHEEL_PHONE_BACK_GRACE: std::time::Duration = std::time::Duration::from_secs(2);

/// Whether the phone is likely open at the wheel. Nothing in the title is
/// read: the phone key (D-pad Up) pressed at the wheel opens it, phone input
/// (D-pad, A, B) keeps it open, and [`WHEEL_PHONE_IDLE`] without any, or leaving
/// the wheel, closes it. A back press gets the shorter [`WHEEL_PHONE_BACK_GRACE`].
#[derive(Clone, Copy, Debug, Default)]
struct WheelPhone {
    up_was_held: bool,
    last_input: Option<Instant>,
    last_back: Option<Instant>,
}

impl WheelPhone {
    fn step(
        &mut self,
        now: Instant,
        at_wheel: bool,
        up_held: bool,
        phone_input: bool,
        back_held: bool,
    ) -> bool {
        if !at_wheel {
            *self = Self::default();
            return false;
        }
        let mut open = self
            .last_input
            .is_some_and(|t| now.duration_since(t) < WHEEL_PHONE_IDLE)
            || self
                .last_back
                .is_some_and(|t| now.duration_since(t) < WHEEL_PHONE_BACK_GRACE);
        if up_held && !self.up_was_held {
            self.last_input = Some(now);
            self.last_back = None;
            open = true;
        }
        self.up_was_held = up_held;
        if open {
            if back_held {
                // B may be held across several polls. Keep it latched as B
                // until release, then allow a short window for another back.
                self.last_input = None;
                self.last_back = Some(now);
            } else if phone_input {
                self.last_back = None;
                self.last_input = Some(now);
            }
        }
        let open = self
            .last_input
            .is_some_and(|t| now.duration_since(t) < WHEEL_PHONE_IDLE)
            || self
                .last_back
                .is_some_and(|t| now.duration_since(t) < WHEEL_PHONE_BACK_GRACE);
        if !open {
            self.last_input = None;
            self.last_back = None;
        }
        open
    }
}

static WHEEL_PHONE: Mutex<WheelPhone> = Mutex::new(WheelPhone {
    up_was_held: false,
    last_input: None,
    last_back: None,
});

/// At the wheel the lean keys (Shift / Ctrl) only lean (`eval_buttons`), so the
/// phone's B prompt, shown as Ctrl in Classic PC, did nothing (#4559). While
/// the phone is open (`phone_open`), a held lean key bound to B presses B and
/// no longer leans.
fn wheel_phone_back_held(cfg: &Bindings, keys: &[KeyState]) -> bool {
    let is_b = |side: u8| {
        cfg.buttons
            .iter()
            .any(|&(vk, bit)| bit == B && is_lean_key(vk) && lean_side(vk) == side)
    };
    (is_b(0x10) && key_held(keys, 0x10)) || (is_b(0x11) && key_held(keys, 0x11))
}

fn apply_wheel_phone_back(
    cfg: &Bindings,
    keys: &[KeyState],
    phone_open: bool,
    buttons: &mut u32,
    left_y: &mut f32,
) {
    if !phone_open {
        return;
    }
    let is_b = |side: u8| cfg.buttons.iter().any(|&(vk, bit)| bit == B && is_lean_key(vk) && lean_side(vk) == side);
    let (shift_b, ctrl_b) = (is_b(0x10), is_b(0x11));
    let (shift, ctrl) = (key_held(keys, 0x10), key_held(keys, 0x11));
    if (shift_b && shift) || (ctrl_b && ctrl) {
        *buttons |= B;
    }
    // Shift leans forward, Ctrl back (`apply_driving_overrides`), unless it is B now.
    let lean = |held: bool, is_b: bool| if held && !is_b { 1.0 } else { 0.0 };
    *left_y = lean(shift, shift_b) - lean(ctrl, ctrl_b);
}

/// The generic key (Shift 0x10 / Ctrl 0x11) of a lean key, either side.
fn lean_side(vk: u8) -> u8 {
    match vk {
        0x10 | 0xA0 | 0xA1 => 0x10,
        _ => 0x11,
    }
}

/// The phone inputs that keep [`WheelPhone`] open: keys bound to the D-pad,
/// A or B, not counting the handbrake (A) or radio (D-pad Left) keys.
fn phone_input_held(cfg: &Bindings, keys: &[KeyState], mb: u32) -> bool {
    cfg.buttons.iter().any(|&(vk, bit)| {
        bit & (UP | DOWN | LEFT | RIGHT | A | B) != 0
            && vk != cfg.handbrake_vk
            && !cfg.radio_vks.contains(&vk)
            && bound_vk_held(keys, mb, vk)
    })
}

/// Where the puzzle drag has put each stick (raw, before the dead-zone clear).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct DragSticks {
    left: Option<(f32, f32)>,
    right: Option<(f32, f32)>,
    right_newest: bool,
}

static DRAG: Mutex<DragSticks> = Mutex::new(DragSticks { left: None, right: None, right_newest: false });

#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct SteerState {
    raw: f32,
    last_us: u64,
}

static STEER: Mutex<SteerState> = Mutex::new(SteerState { raw: 0.0, last_us: 0 });

/// Parses `smooth_steering` / `LARP_SMOOTH_STEERING`:
/// blank values explicitly disable (`None`), switch words reuse `larp_core::switch::on_off`
/// (`0`/`off`/`false`/`no` -> `None`; `1`/`on`/`true`/`yes` -> default `120 ms`), and any
/// other finite number `> 0.0` clamps to `30..=500 ms`. Quoted values are not unquoted.
fn parse_smooth_steering_ms(raw: &str) -> Option<f32> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    match larp_core::switch::on_off(trimmed) {
        Some(false) => None,
        Some(true) => Some(DEFAULT_STEERING_RAMP_MS),
        None => trimmed
            .parse::<f32>()
            .ok()
            .filter(|v| v.is_finite() && *v > 0.0)
            .map(|v| v.clamp(MIN_STEERING_RAMP_MS, MAX_STEERING_RAMP_MS)),
    }
}

fn smooth_steering_ms() -> Option<f32> {
    match SMOOTH_STEERING_MS_BITS.load(Ordering::Acquire) {
        0 => None,
        bits => Some(f32::from_bits(bits)),
    }
}

fn set_smooth_steering_ms(ms: Option<f32>) {
    let mut s = STEER.lock().unwrap_or_else(|e| e.into_inner());
    SMOOTH_STEERING_MS_BITS.store(ms.map_or(0, f32::to_bits), Ordering::Release);
    if ms.is_none() {
        *s = SteerState::default();
    }
}

fn poll_smooth_steering_with_hook(
    left_x: f32,
    now_us: impl FnOnce() -> u64,
    driving: bool,
    wheel_open: bool,
    map_open: bool,
    left_drag_active: bool,
    after_outer_read: impl FnOnce(),
) -> f32 {
    if smooth_steering_ms().is_none() {
        return left_x;
    }
    after_outer_read();
    let mut s = STEER.lock().unwrap_or_else(|e| e.into_inner());
    // Re-check under STEER so a concurrent disable cannot be repopulated by an in-flight poll.
    let Some(ramp_ms) = smooth_steering_ms() else {
        *s = SteerState::default();
        return left_x;
    };
    apply_smooth_steering_gate(&mut s, left_x, now_us(), ramp_ms, driving, wheel_open, map_open, left_drag_active)
}

fn apply_smooth_steering_gate(
    state: &mut SteerState,
    left_x: f32,
    now_us: u64,
    ramp_ms: f32,
    driving: bool,
    wheel_open: bool,
    map_open: bool,
    left_drag_active: bool,
) -> f32 {
    if driving && !wheel_open && !map_open && !left_drag_active {
        step_smooth_steering(state, left_x, now_us, ramp_ms)
    } else {
        *state = SteerState::default();
        left_x
    }
}

/// First-order exponential steering filter for keyboard driving (`Seat::Driver`):
/// smooth attack ramp (tau = `ramp_ms`), faster self-centering on release,
/// natural fast zero-cross on counter-steer, and dead-zone lift (`DRAG_DEAD_ZONE`).
fn step_smooth_steering(state: &mut SteerState, target: f32, now_us: u64, ramp_ms: f32) -> f32 {
    let target = target.clamp(-1.0, 1.0);
    let dt_s = if state.last_us == 0 || now_us.saturating_sub(state.last_us) > STEER_GAP_RESET_US {
        state.raw = 0.0;
        if target == 0.0 { 0.0 } else { STEER_FIRST_TICK_S }
    } else {
        (now_us.saturating_sub(state.last_us) as f32) * 1e-6
    };
    state.last_us = now_us;

    if dt_s > 0.0 {
        let base_tau_s = (ramp_ms.clamp(MIN_STEERING_RAMP_MS, MAX_STEERING_RAMP_MS)) * 1e-3;
        let tau_s = if target == 0.0 {
            base_tau_s * STEER_RELEASE_SCALE
        } else {
            base_tau_s
        };
        let alpha = 1.0 - (-dt_s / tau_s).exp();
        state.raw = (state.raw + (target - state.raw) * alpha).clamp(-1.0, 1.0);
        if target == 0.0 && state.raw.abs() < STEER_REST {
            state.raw = 0.0;
        }
    }

    let mag = state.raw.abs();
    if mag < STEER_REST {
        0.0
    } else {
        state.raw.signum() * (DRAG_DEAD_ZONE + (1.0 - DRAG_DEAD_ZONE) * mag.min(1.0))
    }
}

/// The stick's place after `dx`, `dy` mouse counts: `range` counts make a
/// full stick, mouse up is stick up (unless `invert_y`), and it stays inside
/// the unit circle, so circling the mouse turns the stick round its rim.
fn drag_step(pos: (f32, f32), dx: f32, dy: f32, range: f32, invert_y: bool) -> (f32, f32) {
    let y_sign = if invert_y { 1.0 } else { -1.0 };
    normalize_unit_circle(pos.0 + dx / range, pos.1 + dy * y_sign / range)
}

/// The stick a drag place gives the game: centered while short, else its
/// direction kept and its length lifted past the dead zone.
fn drag_output(pos: (f32, f32)) -> (f32, f32) {
    let len = pos.0.hypot(pos.1);
    if len < DRAG_REST {
        return (0.0, 0.0);
    }
    let out = DRAG_DEAD_ZONE + (1.0 - DRAG_DEAD_ZONE) * len.min(1.0);
    (pos.0 / len * out, pos.1 / len * out)
}

/// Advances one stick's drag: held, it starts at the center and follows the
/// mouse; released, it is gone (the stick recenters).
fn advance_drag(slot: &mut Option<(f32, f32)>, held: bool, dx: f32, dy: f32, range: f32, invert_y: bool) -> Option<(f32, f32)> {
    if !held {
        *slot = None;
        return None;
    }
    let pos = drag_step(slot.unwrap_or((0.0, 0.0)), dx, dy, range, invert_y);
    *slot = Some(pos);
    Some(drag_output(pos))
}

/// Advances both drags. With both held, the mouse moves only the one pressed
/// last and the other stays where it was left, so a two-stick puzzle
/// (hotwiring: each stick held at its own spot) can be set one stick at a time.
fn advance_drags(d: &mut DragSticks, left_held: bool, right_held: bool, dx: f32, dy: f32, range: f32, invert_y: bool) -> (Option<(f32, f32)>, Option<(f32, f32)>) {
    if right_held && d.right.is_none() {
        d.right_newest = true;
    }
    if left_held && d.left.is_none() {
        d.right_newest = false;
    }
    let both = left_held && right_held;
    let (left_moves, right_moves) = (!both || !d.right_newest, !both || d.right_newest);
    let delta = |moves: bool| if moves { (dx, dy) } else { (0.0, 0.0) };
    let (ldx, ldy) = delta(left_moves);
    let (rdx, rdy) = delta(right_moves);
    (
        advance_drag(&mut d.left, left_held, ldx, ldy, range, invert_y),
        advance_drag(&mut d.right, right_held, rdx, rdy, range, invert_y),
    )
}

/// Positional unit-disc mouse selector for the radial weapon / equipment / radio
/// wheel (`hud_quick_select`, #3172). Unlike `smooth_mouse_stick` (velocity
/// filtered with a 40 ms decay to center), this holds the pointer's position on
/// the unit circle while the mouse rests and lets circular sweeps glide around
/// all slots without fighting velocity tangents.
const RADIAL_WHEEL_BASE_COUNTS: f32 = 140.0;
const RADIAL_WHEEL_DEADZONE: f32 = 0.20;
const RADIAL_WHEEL_STICK_MIN: f32 = 0.35;

static RADIAL_WHEEL_ACTIVE: AtomicBool = AtomicBool::new(false);
static RADIAL_WHEEL_GEN: AtomicU64 = AtomicU64::new(0);
static RADIAL_WHEEL: Mutex<Option<(f32, f32)>> = Mutex::new(None);

fn poll_radial_wheel(active: bool, clear_gen: u64, dx: f32, dy: f32) -> (Option<(f32, f32)>, bool) {
    poll_radial_wheel_with_hook(active, clear_gen, dx, dy, || {})
}

fn poll_radial_wheel_with_hook(
    active: bool,
    clear_gen: u64,
    dx: f32,
    dy: f32,
    before_lock: impl FnOnce(),
) -> (Option<(f32, f32)>, bool) {
    if !active && !RADIAL_WHEEL_ACTIVE.load(Ordering::Acquire) {
        return (None, false);
    }
    let range = if active {
        radial_wheel_range(look_sensitivity())
    } else {
        RADIAL_WHEEL_BASE_COUNTS
    };
    before_lock();
    let mut w = RADIAL_WHEEL.lock().unwrap_or_else(|e| e.into_inner());
    if active && RADIAL_WHEEL_GEN.load(Ordering::Acquire) != clear_gen {
        // A concurrent `clear_radial_wheel()` ran after the caller snapshotted
        // `active = true`; refuse to resurrect the selector from stale state.
        return (None, false);
    }
    let (stick, just_closed) = advance_radial_wheel(&mut w, active, dx, dy, range);
    RADIAL_WHEEL_ACTIVE.store(w.is_some(), Ordering::Release);
    (stick, just_closed)
}

fn clear_radial_wheel() {
    // Always acquire `RADIAL_WHEEL` before clearing and bump `RADIAL_WHEEL_GEN`
    // while holding the lock: `discard_motion()` can run on `WndProc`
    // concurrently with `poll_radial_wheel()` on the input polling thread, so
    // both in-flight activations and polls carrying a pre-clear `active = true`
    // snapshot are serialized and cannot resurrect `Some`/true after a clear.
    let mut w = RADIAL_WHEEL.lock().unwrap_or_else(|e| e.into_inner());
    RADIAL_WHEEL_GEN.fetch_add(1, Ordering::AcqRel);
    *w = None;
    RADIAL_WHEEL_ACTIVE.store(false, Ordering::Release);
}

fn radial_wheel_range(sens: f32) -> f32 {
    (RADIAL_WHEEL_BASE_COUNTS / sens.clamp(0.2, 5.0)).clamp(35.0, 500.0)
}

fn radial_wheel_output(pos: (f32, f32)) -> (f32, f32) {
    let len = pos.0.hypot(pos.1);
    if len < RADIAL_WHEEL_DEADZONE {
        return (0.0, 0.0);
    }
    let frac = ((len - RADIAL_WHEEL_DEADZONE) / (1.0 - RADIAL_WHEEL_DEADZONE)).min(1.0);
    let out = RADIAL_WHEEL_STICK_MIN + (1.0 - RADIAL_WHEEL_STICK_MIN) * frac;
    (pos.0 / len * out, pos.1 / len * out)
}

fn radial_wheel_selector_active(
    wheel_open: bool,
    captured: bool,
    map_open: bool,
    right_drag_held: bool,
    left_drag_held: bool,
    flight_mouse: bool,
    rs_mouse_held: bool,
) -> bool {
    wheel_open
        && captured
        && !map_open
        && !right_drag_held
        && !left_drag_held
        && !flight_mouse
        && !rs_mouse_held
}

/// Advances the radial wheel selector: while `active`, starts at center `(0, 0)`
/// and integrates raw mouse counts `(dx, -dy)` (never Y-inverted) onto the unit
/// circle; when `active` becomes `false`, resets to `None` and reports whether
/// the wheel just closed so callers can clear stale look motion.
fn advance_radial_wheel(
    slot: &mut Option<(f32, f32)>,
    active: bool,
    dx: f32,
    dy: f32,
    range: f32,
) -> (Option<(f32, f32)>, bool) {
    if !active {
        let was_active = slot.take().is_some();
        return (None, was_active);
    }
    let cur = slot.unwrap_or((0.0, 0.0));
    let pos = normalize_unit_circle(cur.0 + dx / range, cur.1 - dy / range);
    *slot = Some(pos);
    (Some(radial_wheel_output(pos)), false)
}

fn drag_range() -> f32 {
    match DRAG_RANGE_BITS.load(Ordering::Relaxed) {
        0 => DEFAULT_DRAG_RANGE,
        bits => f32::from_bits(bits),
    }
}

/// `eval_buttons` in the pilot's seat: keys bound to flying do that only.
fn eval_flight_buttons(cfg: &Bindings, keys: &[KeyState], mb: u32, direct_active: bool) -> u32 {
    let mut free = Bindings {
        buttons: cfg.buttons.iter().copied().filter(|&(vk, _)| !cfg.flight.claims(vk)).collect(),
        focus_vks: cfg.focus_vks.iter().copied().filter(|&vk| !cfg.flight.claims(vk)).collect(),
        ..cfg.clone()
    };
    // A mouse button bound to flying does not also press its stand-in pad button.
    let mut mb_free = mb;
    for (vk, bit) in [(0x04, MB_MIDDLE), (0x05, MB_X1), (0x06, MB_X2)] {
        if cfg.flight.claims(vk) {
            mb_free &= !bit;
        }
    }
    free.walk_vks.clear();
    free.soft_trigger_vks.clear();
    eval_buttons(&free, keys, mb_free, Seat::None, false, direct_active)
}

/// The seat the keyboard drives from: cars / bikes and boats with
/// `keyboard_driving` on, else none (on-foot bindings). Boats keep Space's
/// on-foot binding in [`eval_buttons`].
fn driving_seat(keyboard_driving: bool, seat: Seat) -> Seat {
    if keyboard_driving && matches!(seat, Seat::Driver | Seat::BoatDriver) {
        seat
    } else {
        Seat::None
    }
}

/// The buttons the keys press outside the pilot's seat, in `seat` from
/// [`driving_seat`]; `driving` is false while a pause or shop menu takes the
/// vehicle keys ([`driving_active`]). In a non-gameplay vehicle camera
/// (`cinematic`) and while the weapon / item / radio wheel is open
/// (`wheel_open`), whose prompts name the profile's keys, the lean and
/// handbrake keys press their bindings ([`eval_buttons_latched`]).
#[allow(clippy::too_many_arguments)]
fn seat_buttons(
    cfg: &Bindings,
    keys: &[KeyState],
    mb: u32,
    seat: Seat,
    driving: bool,
    cinematic: bool,
    wheel_open: bool,
    radio_latched: bool,
    direct_active: bool,
) -> u32 {
    eval_buttons_latched(
        cfg,
        keys,
        mb,
        seat,
        driving,
        cinematic || wheel_open,
        radio_latched,
        direct_active,
    )
}

/// The pilot's-seat keys on the pad the game's aircraft read (RT / LT throttle
/// or climb / descend, X / B yaw, the left stick pitch and roll, RB fire, L3
/// the landing gear). Move keys that are not flight
/// keys still move the left stick; LMB / RMB stay RT / LT unless claimed by
/// a flight binding.
#[allow(clippy::too_many_arguments)]
fn apply_flight_overrides(
    cfg: &Bindings,
    keys: &[KeyState],
    mb: u32,
    buttons: &mut u32,
    left_trigger: &mut f32,
    right_trigger: &mut f32,
    left_x: &mut f32,
    left_y: &mut f32,
) {
    let f = &cfg.flight;
    let held = |vks: &[u8]| held_f32(keys, mb, vks);
    let free = |vks: &[u8]| -> f32 {
        if vks.iter().any(|&vk| !f.claims(vk) && bound_vk_held(keys, mb, vk)) { 1.0 } else { 0.0 }
    };
    *left_x = (held(&f.roll_right) - held(&f.roll_left) + free(&cfg.move_right) - free(&cfg.move_left)).clamp(-1.0, 1.0);
    *left_y = (held(&f.pitch_down) - held(&f.pitch_up) + free(&cfg.move_up) - free(&cfg.move_down)).clamp(-1.0, 1.0);
    *right_trigger = right_trigger.max(held(&f.throttle_up));
    *left_trigger = left_trigger.max(held(&f.throttle_down));
    // the game's aircraft scheme (as documented in upstream PRs #482 and #794):
    // yaw left / right are X / B, fire is RB, the landing gear is L3.
    if held(&f.yaw_left) > 0.0 {
        *buttons |= X;
    }
    if held(&f.yaw_right) > 0.0 {
        *buttons |= B;
    }
    if held(&f.fire) > 0.0 {
        *buttons |= RIGHT_SHOULDER;
    }
    if held(&f.gear) > 0.0 {
        *buttons |= LEFT_STICK;
    }
}

/// Of a key axis and a mouse axis, the one pushed further.
fn stronger(key: f32, mouse: f32) -> f32 {
    if mouse.abs() > key.abs() { mouse } else { key }
}

/// A mouse button went down (its window message): held, and pressed since
/// the last poll, in one step.
fn mouse_down(bit: u32) {
    MOUSE_BUTTONS.fetch_or(bit | bit << PRESSED_SHIFT, Ordering::Relaxed);
}

/// The mouse buttons a poll sees: held now, or pressed since the last poll.
/// Reading them and taking the presses is one step, so a press the poll sees
/// held is taken with it and can't show again after its up.
fn polled_mouse_buttons(captured: bool) -> u32 {
    let state = MOUSE_BUTTONS.fetch_and(HELD, Ordering::Relaxed);
    if captured {
        (state | state >> PRESSED_SHIFT) & HELD
    } else {
        0
    }
}

/// One wheel notch (`WHEEL_DELTA`, 120) a press, and a poll with none
/// between two, so quick notches stay presses of their own (`taps` keeps
/// them for the title) instead of merging into one long press. At most
/// [`WHEEL_BACKLOG`] notches wait. Up / away from the player is positive.
fn wheel_press() -> i32 {
    const NOTCH: i32 = 120;
    if WHEEL_GAP.swap(false, Ordering::Relaxed) {
        return 0;
    }
    let mut notch = 0;
    let _ = WHEEL_ACCUM.fetch_update(Ordering::Relaxed, Ordering::Relaxed, |acc| {
        notch = acc.clamp(-NOTCH, NOTCH);
        let most = WHEEL_BACKLOG * NOTCH;
        Some((acc - notch).clamp(-most, most))
    });
    WHEEL_GAP.store(notch != 0, Ordering::Relaxed);
    notch
}

/// Wheel notches kept for later presses: a quick spin's, not a long scroll's.
const WHEEL_BACKLOG: i32 = 8;

/// Evaluates a trigger (`LT` or `RT`) from its configured bind and its hard
/// mouse-button fallback (`MB_RIGHT` / `MB_LEFT`). Rebinding the trigger to a
/// mouse button frees the hard mouse button; in the pilot's seat, any key or
/// mouse button claimed by `flight` (e.g. `flight_fire = Mouse1`) is suppressed
/// here so it does not bleed into throttle/brake.
fn trigger_for_seat(
    keys: &[KeyState],
    mb: u32,
    vk: u8,
    hard_bit: u32,
    hard_vk: u8,
    flying: bool,
    flight: &FlightBinds,
) -> f32 {
    if !(flying && flight.claims(vk)) && bound_vk_held(keys, mb, vk) {
        1.0
    } else if !is_mouse_vk(vk) && !(flying && flight.claims(hard_vk)) && mb & hard_bit != 0 {
        1.0
    } else {
        0.0
    }
}

/// Keyboard fallback for the right stick (default `I/J/K/L`, rebindable in
/// F10), normalized to the unit circle, used while the mouse is idle. Mouse
/// buttons count too, like every other binding. While flying, any key claimed
/// by a pilot-seat flight bind (e.g. `flight_pitch_down = I`) is excluded so
/// aircraft controls do not spin the camera.
fn keyboard_right_stick(cfg: &Bindings, keys: &[KeyState], mb: u32, flying: bool) -> (f32, f32) {
    let axis = |vks: &[u8]| -> f32 {
        if vks.iter().any(|&vk| !(flying && cfg.flight.claims(vk)) && bound_vk_held(keys, mb, vk)) {
            1.0
        } else {
            0.0
        }
    };
    normalize_unit_circle(
        axis(&cfg.right_stick_right) - axis(&cfg.right_stick_left),
        axis(&cfg.right_stick_up) - axis(&cfg.right_stick_down),
    )
}

/// Maps accumulated mouse-wheel notches to pad buttons: D-pad Left/Right by
/// default, or LB/RB (`LEFT_SHOULDER`/`RIGHT_SHOULDER`) while the radial wheel
/// is open when `wheel_radial_panels` / `LARP_WHEEL_RADIAL_PANELS` is enabled (#5304).
fn wheel_scroll_buttons(wheel: i32, wheel_open: bool, radial_panels: bool) -> u32 {
    if wheel > 0 {
        if wheel_open && radial_panels { LEFT_SHOULDER } else { LEFT }
    } else if wheel < 0 {
        if wheel_open && radial_panels { RIGHT_SHOULDER } else { RIGHT }
    } else {
        0
    }
}

/// Scales active left/right triggers while the `soft_trigger` modifier is held
/// so keyboard/mouse players can hold partial trigger deflection in precision
/// minigames such as vault cracking (#5553).
///
/// Note on ADS sensitivity: [`is_armed_aiming`] requires `left_trigger > 0.5`,
/// so holding `soft_trigger` with `soft_trigger_scale <= 0.5` (including the
/// `0.45` default) uses ordinary unscaled look sensitivity, while scales
/// `> 0.5` keep `ads_sensitivity` active.
fn apply_soft_trigger(held: bool, scale: f32, left_trigger: &mut f32, right_trigger: &mut f32) {
    if !held {
        return;
    }
    let s = scale.clamp(0.05, 0.95);
    *left_trigger *= s;
    *right_trigger *= s;
}

/// Whether the player is actively aiming an equipped weapon on foot (`LT > 0.5`).
fn is_armed_aiming(on_foot: bool, wheel_open: bool, unarmed: Option<bool>, left_trigger: f32) -> bool {
    on_foot && !wheel_open && unarmed == Some(false) && left_trigger > 0.5
}

/// Builds a `PadState` from PC Mouse & Keyboard when `LARP_CONTROLS=mnk` or mouse is captured.
pub(super) fn mnk_pad(keys: &[KeyState]) -> PadState {
    let cfg = load_config();

    // Snapshot the clear generation before reading `CAPTURED` / `wheel_open`:
    // `clear_radial_wheel()` bumps `RADIAL_WHEEL_GEN` after `CAPTURED` drops on
    // capture loss / F10 transitions, so a stale `wheel_active = true` snapshot
    // cannot resurrect the selector after a concurrent clear.
    let wheel_gen = RADIAL_WHEEL_GEN.load(Ordering::Acquire);
    let direct_active = crate::mousehook::active();
    let captured = CAPTURED.load(Ordering::Relaxed);
    let map_open = crate::mapmouse::is_map_active();
    MAP_OPEN_HINT.store(map_open, Ordering::Relaxed);
    LAST_MAP_POLL_US.store(super::now(), Ordering::Release);
    let (wheel_open, hud_menu) = crate::mousehook::refresh_hud_state_cache();

    let mb = polled_mouse_buttons(captured);

    // Where the player sits, read only when a seat feature is on.
    let force_on_foot = FORCE_ON_FOOT_MODE.load(Ordering::Relaxed);
    let seat = if !force_on_foot && (crate::vehicle::keyboard_driving() || cfg.flight.any()) {
        crate::vehicle::seat()
    } else {
        crate::vehicle::Seat::None
    };
    let keyboard_driving = crate::vehicle::keyboard_driving();
    let driving_seat = driving_seat(keyboard_driving, seat);
    let driving = driving_active(keyboard_driving, driving_seat, hud_menu);
    let flying = !hud_menu.blocks_vehicle_overrides()
        && cfg.flight.any()
        && seat == crate::vehicle::Seat::AircraftPilot;
    let flight_mouse = flying && captured && !map_open && FLIGHT_MOUSE.load(Ordering::Relaxed);

    // Right-Stick mouse hold (default Alt) and puzzle drag (`left_stick_drag` / `right_stick_drag`):
    // temporarily pause direct camera look and steer the analog stick directly with the mouse,
    // yielding to Windows Alt system chords (`Alt+Enter`, `Alt+Tab`, `Alt+F4`).
    let (rs_mouse_held, left_drag_held, right_drag_held) =
        mouse_stick_holds(&cfg, keys, mb, direct_active, captured, map_open);
    // The mouse is on a stick now, not the direct camera.
    let mouse_on_pad = rs_mouse_held || left_drag_held || right_drag_held || flight_mouse;
    let was_on_pad = RIGHT_STICK_MOUSE_ACTIVE.swap(mouse_on_pad, Ordering::Relaxed);
    static WAS_WHEEL_OPEN: AtomicBool = AtomicBool::new(false);
    let was_wheel = WAS_WHEEL_OPEN.swap(wheel_open, Ordering::Relaxed);
    if mouse_on_pad != was_on_pad || wheel_open != was_wheel {
        crate::mousehook::clear_motion();
        reset_look_filter();
    }

    let cinematic = driving && crate::vehicle::is_cinematic_camera_active();
    if !driving {
        WHEEL_PHONE.lock().unwrap_or_else(|e| e.into_inner()).step(Instant::now(), false, false, false, false);
    }
    let lb_held = lb_key_held(&cfg, keys, mb);
    let radio_held = any_bound_vk_held(keys, mb, &cfg.radio_vks);
    let radio_latched = {
        let mut state = RadioLatchState::from_u8(RADIO_WHEEL_LATCH.load(Ordering::Relaxed));
        let active = advance_radio_latch(&mut state, driving, radio_held, lb_held);
        RADIO_WHEEL_LATCH.store(state as u8, Ordering::Relaxed);
        active
    };
    let mut buttons = if flying {
        eval_flight_buttons(&cfg, keys, mb, direct_active)
    } else {
        seat_buttons(
            &cfg,
            keys,
            mb,
            driving_seat,
            driving,
            cinematic,
            wheel_open,
            radio_latched,
            direct_active,
        )
    };

    let wheel = wheel_press();
    buttons |= wheel_scroll_buttons(wheel, wheel_open, WHEEL_RADIAL_PANELS.load(Ordering::Relaxed));

    // Triggers: a mouse-button bind (e.g. `rt = Mouse4`) is read from the
    // mouse buttons; the hard LMB/RMB claims only stand while that trigger
    // is not itself bound to a mouse button and, in the pilot's seat, while no
    // flight binding (e.g. `flight_fire = Mouse1`) claims that key or button.
    let mut left_trigger =
        trigger_for_seat(keys, mb, cfg.left_trigger_vk, MB_RIGHT, 0x02, flying, &cfg.flight);
    let mut right_trigger =
        trigger_for_seat(keys, mb, cfg.right_trigger_vk, MB_LEFT, 0x01, flying, &cfg.flight);
    if !driving && !flying && any_bound_vk_held(keys, mb, &cfg.soft_trigger_vks) {
        let scale = match SOFT_TRIGGER_SCALE_BITS.load(Ordering::Relaxed) {
            0 => DEFAULT_SOFT_TRIGGER_SCALE,
            bits => f32::from_bits(bits),
        };
        apply_soft_trigger(true, scale, &mut left_trigger, &mut right_trigger);
    }
    let mut left_y = held_f32(keys, mb, &cfg.move_up) - held_f32(keys, mb, &cfg.move_down);
    let mut left_x = held_f32(keys, mb, &cfg.move_right) - held_f32(keys, mb, &cfg.move_left);
    if driving {
        apply_driving_overrides(
            &cfg,
            keys,
            mb,
            wheel_open,
            cinematic,
            &mut buttons,
            &mut left_trigger,
            &mut right_trigger,
            &mut left_y,
        );
        let up_held = cfg
            .buttons
            .iter()
            .any(|&(vk, bit)| bit == UP && bound_vk_held(keys, mb, vk));
        // Always step the state machine: disabling the option or entering a
        // cinematic camera must clear the inferred-open state, not preserve it
        // through a short-circuited condition.
        // Off where Ctrl presses its binding anyway (`seat_buttons`).
        let phone_enabled = WHEEL_PHONE_BACK.load(Ordering::Relaxed) && !cinematic && !wheel_open;
        let phone_open = WHEEL_PHONE
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .step(
                Instant::now(),
                phone_enabled,
                phone_enabled && up_held,
                phone_enabled && phone_input_held(&cfg, keys, mb),
                phone_enabled && wheel_phone_back_held(&cfg, keys),
            );
        apply_wheel_phone_back(&cfg, keys, phone_open, &mut buttons, &mut left_y);
    } else if flying {
        apply_flight_overrides(
            &cfg,
            keys,
            mb,
            &mut buttons,
            &mut left_trigger,
            &mut right_trigger,
            &mut left_x,
            &mut left_y,
        );
    }

    // Analog trigger keys (F11): serialize the enabled check and output
    // override with the toggle/reset so a stale poll cannot consume movement.
    if ANALOG_TRIGGERS.load(Ordering::Relaxed) {
        let dirs = analog_trigger_dirs(&cfg, keys, mb);
        let mut levels = TRIGGER_LEVELS.lock().unwrap_or_else(|e| e.into_inner());
        let enabled = ANALOG_TRIGGERS.load(Ordering::Relaxed);
        apply_analog_trigger_override(
            &mut levels,
            enabled,
            dirs,
            Instant::now(),
            &mut buttons,
            &mut left_x,
            &mut left_trigger,
            &mut right_trigger,
        );
    }

    // The world map's clicks (`crate::mapmouse`): short presses of A, B, X,
    // LB, RB and the triggers.
    let map = crate::mapmouse::pad();
    for (pressed, bit) in [
        (map.a, A),
        (map.b, B),
        (map.x, X),
        (map.left_shoulder, LEFT_SHOULDER),
        (map.right_shoulder, RIGHT_SHOULDER),
    ] {
        if pressed {
            buttons |= bit;
        }
    }
    if map.left_trigger {
        left_trigger = 1.0;
    }
    if map.right_trigger {
        right_trigger = 1.0;
    }

    // Weapon-aware extras (off unless asked): unarmed LMB melee, and the
    // aiming sensitivity. The weapon is read only when one of them is on.
    let weapon_extras = LMB_MELEE.load(Ordering::Relaxed) || ads_multiplier() != 1.0;
    let on_foot = weapon_extras && crate::vehicle::seat() == crate::vehicle::Seat::None;
    let unarmed = if weapon_extras && on_foot { crate::vehicle::is_unarmed() } else { None };
    apply_lmb_melee(on_foot, wheel_open, mb, LMB_MELEE.load(Ordering::Relaxed), unarmed, &mut buttons);
    ARMED_AIMING.store(
        is_armed_aiming(on_foot, wheel_open, unarmed, left_trigger),
        Ordering::Relaxed,
    );

    let (pending_dx, pending_dy) = take_raw_motion();
    let dx = pending_dx as f32;
    let dy = pending_dy as f32;
    let sens = camera_look_sensitivity();
    let invert_y = INVERT_Y.load(Ordering::Relaxed);
    let (left_drag, right_drag) = {
        let mut d = DRAG.lock().unwrap_or_else(|e| e.into_inner());
        advance_drags(&mut d, left_drag_held, right_drag_held, dx, dy, drag_range(), invert_y)
    };
    let wheel_active = radial_wheel_selector_active(
        wheel_open,
        captured,
        map_open,
        right_drag_held,
        left_drag_held,
        flight_mouse,
        rs_mouse_held,
    );
    let (wheel_stick, wheel_just_closed) = poll_radial_wheel(wheel_active, wheel_gen, dx, dy);
    if wheel_just_closed {
        crate::mousehook::clear_motion();
        let mut f = LOOK_FILTER.lock().unwrap_or_else(|e| e.into_inner());
        f.vx = 0.0;
        f.vy = 0.0;
        f.last = None;
        f.last_motion = None;
    }
    // With the direct camera (LARP_MOUSE_CAMERA=direct) live, the mouse turns the camera
    // itself (`mousehook`), not the stick; on the radial wheel a positional unit-disc
    // selector holds the chosen slot without snapping back to center (#3172); in menus,
    // the map, and while holding `right_stick_mouse` (Alt) for minigames it uses the stick.
    let (mut rx, mut ry) = if let Some(r) = right_drag {
        r
    } else if left_drag.is_some() {
        (0.0, 0.0)
    } else if flight_mouse {
        let (mx, my) = smooth_mouse_stick(dx, dy, sens, invert_y);
        left_x = stronger(left_x, mx);
        left_y = stronger(left_y, my);
        (0.0, 0.0)
    } else if let Some(w) = wheel_stick {
        w
    } else if !rs_mouse_held && crate::mousehook::camera_live() {
        (0.0, 0.0)
    } else if crate::mapmouse::wheel_only() && MAP_OPEN_HINT.load(Ordering::Relaxed) {
        // On the map with `LARP_MAP_MOUSE=wheel` the mouse moves nothing.
        (0.0, 0.0)
    } else {
        smooth_mouse_stick(dx, dy, sens, invert_y)
    };

    // Keyboard fallback for right stick (I/J/K/L by default), normalized to a
    // unit circle so diagonal minigame sweeps do not exceed full stick deflection.
    if rx == 0.0 && ry == 0.0 {
        (rx, ry) = keyboard_right_stick(&cfg, keys, mb, flying);
    }

    if !driving && !flying && cfg.walk_vks.iter().any(|&vk| bound_vk_held(keys, mb, vk)) {
        let scale = match WALK_SCALE_BITS.load(Ordering::Relaxed) {
            0 => DEFAULT_WALK_SCALE,
            bits => f32::from_bits(bits),
        };
        (left_x, left_y) = walk_stick(left_x, left_y, scale);
    }
    left_x = poll_smooth_steering_with_hook(
        left_x,
        super::now,
        driving,
        wheel_open,
        map_open,
        left_drag.is_some(),
        || {},
    );
    if let Some(l) = left_drag {
        (left_x, left_y) = l;
    }

    PadState {
        buttons,
        left_trigger,
        right_trigger,
        left_x,
        left_y,
        right_x: rx,
        right_y: ry,
    }
}

#[cfg(test)]
pub(crate) static INPUT_TEST_LOCK: Mutex<()> = Mutex::new(());

#[cfg(test)]
pub(crate) fn test_lock() -> std::sync::MutexGuard<'static, ()> {
    INPUT_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[cfg(windows)]
    fn gamepad_cursor_hides_only_over_foreground_client_area() {
        use windows_sys::Win32::UI::WindowsAndMessaging as wm;
        assert!(should_hide_pad_cursor(wm::WM_SETCURSOR, wm::HTCLIENT as isize, true));
        assert!(!should_hide_pad_cursor(wm::WM_SETCURSOR, wm::HTCAPTION as isize, true));
        assert!(!should_hide_pad_cursor(wm::WM_SETCURSOR, wm::HTLEFT as isize, true));
        assert!(!should_hide_pad_cursor(wm::WM_SETCURSOR, wm::HTCLIENT as isize, false));
        assert!(!should_hide_pad_cursor(wm::WM_MOUSEMOVE, wm::HTCLIENT as isize, true));
    }

    #[test]
    fn the_clip_is_checked_at_most_every_50_ms_unless_forced() {
        assert!(clip_check_due(1_000_000, 0, false));
        assert!(!clip_check_due(1_000_000 + CLIP_CHECK_US - 1, 1_000_000, false));
        assert!(clip_check_due(1_000_000 + CLIP_CHECK_US, 1_000_000, false));
        assert!(clip_check_due(1_000_001, 1_000_000, true));
    }

    #[test]
    fn a_minimized_window_has_no_centre_to_clip_to() {
        assert_eq!(client_centre(0, 0, 3440, 1440), Some((1720, 720)));
        assert_eq!(client_centre(0, 0, 0, 0), None);
        assert_eq!(client_centre(10, 10, 10, 500), None);
    }

    fn ks(vk: u8) -> KeyState {
        KeyState {
            virtual_key: vk,
            ..Default::default()
        }
    }

    #[test]
    fn modern_map_default_keeps_menu_without_an_explicit_map_entry() {
        let cfg = build_bindings(&HashMap::new());
        let pressed_m = eval_buttons(&cfg, &[ks(b'M')], 0, Seat::None, false, false);

        assert_ne!(
            pressed_m & MENU,
            0,
            "default M should press menu: {pressed_m:#x}"
        );
        assert_eq!(
            pressed_m & VIEW,
            0,
            "default M should not press view: {pressed_m:#x}"
        );
    }

    #[test]
    fn reported_keyboard_bindings_do_not_cross_wire() {
        assert_eq!(parse_vk("cntrl"), Some(0x11));
        let custom = HashMap::from([
            ("map".to_owned(), "m".to_owned()),
            ("sprint".to_owned(), "shift".to_owned()),
            ("jump".to_owned(), "space".to_owned()),
            ("crouch".to_owned(), "cntrl".to_owned()),
        ]);
        let cfg = build_bindings(&custom);
        let pressed = |vk| eval_buttons(&cfg, &[ks(vk)], 0, Seat::None, false, false);

        let map = pressed(b'M');
        assert_ne!(map & VIEW, 0, "map key should open the map, not menu: {map:#x}");
        assert_eq!(map & MENU, 0, "map key must not press menu: {map:#x}");

        let sprint = pressed(0xA0); // left Shift; right Shift uses 0xA1
        assert_ne!(sprint & A, 0, "sprint key should press A: {sprint:#x}");
        assert_eq!(sprint & X, 0, "sprint key must not press X: {sprint:#x}");

        let jump = pressed(0x20);
        assert_ne!(jump & X, 0, "jump key should press X: {jump:#x}");
        assert_eq!(jump & A, 0, "jump key must not press A: {jump:#x}");

        let crouch = pressed(0xA2); // left Ctrl; right Ctrl uses 0xA3
        assert_ne!(crouch & LEFT_STICK, 0, "crouch key should press L3: {crouch:#x}");
        assert_eq!(crouch & A, 0, "crouch key must not press A: {crouch:#x}");

        let menu = pressed(0x1B);
        assert_ne!(menu & MENU, 0, "menu key should press menu: {menu:#x}");
        assert_eq!(menu & VIEW, 0, "menu key must not press view: {menu:#x}");
    }

    #[test]
    fn ini_parses_with_utf8_bom_comments_and_sections() {
        let raw = "\u{FEFF}sensitivity = 2.5 ; fast\r\n[Controls]\r\njump = E # remap jump\r\nsprint = LSHIFT\r\n";
        let map = parse_ini_text(raw);
        assert_eq!(map.get("sensitivity").map(String::as_str), Some("2.5"));
        assert_eq!(map.get("jump").map(String::as_str), Some("E"));
        assert_eq!(map.get("sprint").map(String::as_str), Some("LSHIFT"));
    }

    #[test]
    fn action_edits_round_trip_without_changing_scene_or_gamepad_bindings() {
        let dir = std::env::temp_dir().join(format!("larp-action-roundtrip-{}", std::process::id()));
        let path = dir.join("controls.ini");
        let mut text = "[Controls]\r\naction_51 = Z\r\nrt = Mouse4\r\nphoto_action_435 = Q\r\n".to_owned();
        let mut entries = parse_ini_text(&text);
        edit_action_values(&mut entries, &mut text, &[(51, "Mouse1".to_owned()), (52, "Mouse2".to_owned())]);
        save_atomic(&path, &text, true).unwrap();
        let loaded = parse_ini_text(&read_controls(&path).unwrap());
        assert_eq!(loaded, entries);
        assert!(!loaded.contains_key("action_51"));
        assert_eq!(loaded.get("photo_action_435").map(String::as_str), Some("Q"));
        assert_eq!(build_bindings(&loaded).right_trigger_vk, 0x05);
        let actions = build_action_bindings(&loaded).unwrap();
        assert_eq!(actions.iter().find(|action| action.name == "input_attack").unwrap().sources,
            vec![(1.0, super::super::actions::Source::Key(0x01))]);
        assert_eq!(actions.iter().find(|action| action.name == "input_aim").unwrap().sources,
            vec![(1.0, super::super::actions::Source::Key(0x02))]);
        std::fs::remove_file(path).unwrap();
        std::fs::remove_dir(dir).unwrap();
    }

    #[test]
    fn switch_values_take_1_on_true_and_yes_as_on() {
        // The environment and `controls.ini` readers for invert_y,
        // wheel_invert and keyboard_driving all take these words, through
        // the shared `larp_core::switch` parser.
        for word in ["1", "on", "ON", "true", "True", "yes", "YES", " on ", "1 "] {
            assert!(switch_on("LARP_TEST", word), "{word:?} should be on");
        }
        for word in ["0", "off", "OFF", "false", "no", "", " off "] {
            assert!(!switch_on("LARP_TEST", word), "{word:?} should be off");
        }
        // The shared contract: an unknown word is on (with a warning), not
        // silently off, so a typo such as `LARP_KEYBOARD_DRIVING=maybe`
        // fails visibly here exactly as it does for other switches.
        for word in ["2", "garbage", "maybe"] {
            assert!(
                switch_on("LARP_TEST", word),
                "{word:?} (unknown) should read as on under the shared switch policy"
            );
        }
    }

    #[test]
    fn an_explicit_larp_value_wins_over_darner_while_unset_larp_falls_back() {
        use std::ffi::OsStr;
        // The selection contract `env_switch_on` applies: an explicitly set
        // `LARP_*` -- even empty, off, or not text at all -- wins over
        // `DARNER_*`; only an unset `LARP_*` falls back to it.
        for larp_value in ["", "0", "off"] {
            assert!(
                !env_switch_on_values(
                    "LARP_X",
                    Some(OsStr::new(larp_value)),
                    "DARNER_X",
                    Some(OsStr::new("1"))
                ),
                "set LARP_X={larp_value:?} must win over DARNER_X=1"
            );
        }
        #[cfg(unix)]
        {
            use std::os::unix::ffi::OsStrExt;
            assert!(
                !env_switch_on_values(
                    "LARP_X",
                    Some(OsStr::from_bytes(&[0xFF])),
                    "DARNER_X",
                    Some(OsStr::new("1"))
                ),
                "non-text LARP_X must win over DARNER_X=1"
            );
        }
        assert!(env_switch_on_values(
            "LARP_X",
            None,
            "DARNER_X",
            Some(OsStr::new("1"))
        ));
        assert!(!env_switch_on_values(
            "LARP_X",
            None,
            "DARNER_X",
            Some(OsStr::new("0"))
        ));
        assert!(!env_switch_on_values("LARP_X", None, "DARNER_X", None));
    }

    /// A controls.ini in UTF-16 (PowerShell 5's `>` and `Out-File`, Notepad's
    /// "Unicode") or in a code page (an accented comment saved as ANSI) is
    /// read, not skipped as if there were none.
    #[test]
    fn a_controls_ini_that_is_not_utf8_is_read() {
        let dir = std::env::temp_dir().join(format!("larp-controls-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("a scratch folder");
        let text = "jump = E\r\nsensitivity = 2\r\n";
        let mut le = vec![0xFF, 0xFE];
        le.extend(text.encode_utf16().flat_map(u16::to_le_bytes));
        let mut be = vec![0xFE, 0xFF];
        be.extend(text.encode_utf16().flat_map(u16::to_be_bytes));
        let ansi = b"; touche \xE9\r\njump = E\r\nsensitivity = 2\r\n".to_vec();
        for (name, bytes) in [("le.ini", le), ("be.ini", be), ("ansi.ini", ansi)] {
            let path = dir.join(name);
            std::fs::write(&path, bytes).expect("the file written");
            let map = parse_ini_text(&read_controls(&path).unwrap_or_default());
            let value = |key: &str| map.get(key).cloned();
            assert_eq!(value("jump").as_deref(), Some("E"), "{name}");
            assert_eq!(value("sensitivity").as_deref(), Some("2"), "{name}");
        }
        assert_eq!(read_controls(&dir.join("missing.ini")), None);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn directional_controls_accept_comma_separated_alternatives() {
        use larp_core::pad::PadControl as C;
        let custom = parse_ini_text(
            "move_up = W, Up, W\nmove_down = S, Down\nmove_left = A, Left\nmove_right = D, Right\n",
        );
        let cfg = build_bindings(&custom);
        assert_eq!(cfg.move_up, vec![b'W', 0x26]);
        assert_eq!(cfg.move_down, vec![b'S', 0x28]);
        assert_eq!(cfg.move_left, vec![b'A', 0x25]);
        assert_eq!(cfg.move_right, vec![b'D', 0x27]);

        let bound = bound_keys_of(&cfg);
        assert_eq!(keys_of(&bound, C::LeftStickUp), vec![b'W', 0x26]);
        assert_eq!(keys_of(&bound, C::LeftStickDown), vec![b'S', 0x28]);
        assert_eq!(keys_of(&bound, C::LeftStickLeft), vec![b'A', 0x25]);
        assert_eq!(keys_of(&bound, C::LeftStickRight), vec![b'D', 0x27]);
        assert!(any_bound_vk_held(&[ks(0x26)], 0, &cfg.move_up));
        assert!(any_bound_vk_held(&[ks(b'W')], 0, &cfg.move_up));
        assert!(!any_bound_vk_held(&[ks(b'X')], 0, &cfg.move_up));

        let unbound = build_bindings(&parse_ini_text("move_up = none\n"));
        assert!(unbound.move_up.is_empty());
    }

    #[test]
    fn mouse_button_on_a_move_key_skips_its_default_pad_button() {
        use larp_core::pad::PadControl as C;
        let cfg = build_bindings(&parse_ini_text("move_up = W, Mouse4\n"));
        assert_eq!(cfg.move_up, vec![b'W', 0x05]);
        assert_eq!(eval_buttons(&cfg, &[], MB_X1, Seat::None, false, false) & LEFT_SHOULDER, 0);
        assert_eq!(eval_buttons(&cfg, &[], MB_X1, Seat::Driver, false, false) & LEFT_SHOULDER, 0);
        assert!(any_bound_vk_held(&[], MB_X1, &cfg.move_up));
        let bound = bound_keys_of(&cfg);
        assert!(!keys_of(&bound, C::LeftShoulder).contains(&0x05));
        assert!(keys_of(&bound, C::LeftStickUp).contains(&0x05));
    }

    #[test]
    fn reset_leaves_vehicle_auto_center_to_the_launcher() {
        // The settings store and launcher environment are process-wide. Give each
        // case its own test process and a real controls.ini with an old override.
        const CASE: &str = "LARP_TEST_RESET_CAMERA_EXPECTED";
        if let Ok(expected) = std::env::var(CASE) {
            let ini = PathBuf::from(std::env::var_os("LARP_CONTROLS_INI").unwrap());
            assert!(ini.starts_with(std::env::temp_dir()));
            assert_eq!(controls_path(), ini);
            assert_eq!(vehicle_auto_center_mode(), AutoCenterMode::Auto);
            let saved = reset_defaults().unwrap();
            assert_eq!(saved, ini);
            assert_eq!(vehicle_auto_center_mode().as_str(), expected);
            let text = std::fs::read_to_string(saved).unwrap();
            assert!(!parse_ini_text(&text).contains_key("vehicle_auto_center"));
            return;
        }

        let dir = std::env::temp_dir().join(format!("larp-reset-camera-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let ini = dir.join("controls.ini");
        let thread = std::thread::current();
        for (value, expected) in [("0", "off"), ("1", "on")] {
            std::fs::write(&ini, "vehicle_auto_center = auto\n").unwrap();
            let output = std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact", thread.name().unwrap(), "--nocapture"])
                .env("LARP_VEHICLE_AUTO_CENTER", value)
                .env("LARP_CONTROLS_INI", &ini)
                .env(CASE, expected)
                .output()
                .unwrap();
            let stdout = String::from_utf8_lossy(&output.stdout);
            assert!(
                output.status.success() && stdout.contains("1 passed;"),
                "{stdout}{}",
                String::from_utf8_lossy(&output.stderr)
            );
        }
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn reset_controls_text_preserves_keyboard_driving_on_and_off() {
        for (enabled, expected) in [(false, "0"), (true, "1")] {
            let parsed = parse_ini_text(&default_controls_ini_text(enabled));
            assert_eq!(
                parsed.get("keyboard_driving").map(String::as_str),
                Some(expected)
            );
        }
    }

    #[test]
    fn walk_key_is_unbound_by_default_and_read_from_controls_ini() {
        let none = build_bindings(&parse_ini_text("sprint = SHIFT\n"));
        if std::env::var("LARP_WALK_KEY").is_err() {
            assert!(none.walk_vks.is_empty());
        }
        let cfg = build_bindings(&parse_ini_text("walk = G, Mouse4\n"));
        assert_eq!(cfg.walk_vks, vec![b'G', 0x05]);
        let off = build_bindings(&parse_ini_text("walk = none\n"));
        assert!(off.walk_vks.is_empty());
    }

    #[test]
    fn profile_of_a_file_without_the_key_keeps_existing_files_working() {
        let mut text = "sensitivity = 2.0\n".to_owned();
        let mut entries = parse_ini_text(&text);
        assert_eq!(load_profile(&mut text, &mut entries), Profile::Classic);
        assert_eq!(entries.get("sensitivity").map(String::as_str), Some("2.0"));
        assert_eq!(parse_ini_text(&text), entries);
        assert!(matches_preset(&entries, Profile::Classic));
        // Bindings from before profiles: Custom, nothing is rewritten.
        assert_eq!(infer_profile(&parse_ini_text("sprint = Ctrl\n")), Profile::Custom);
        // A file that holds exactly the Classic PC layout is recognised as it.
        assert_eq!(infer_profile(&preset_entries(Profile::Classic)), Profile::Classic);
        let modern = parse_ini_text("profile = modern\n");
        assert_eq!(infer_profile(&modern), Profile::Modern);
    }

    #[test]
    fn profile_key_is_believed_only_while_bindings_match() {
        let mut classic = preset_entries(Profile::Classic);
        classic.insert("profile".to_owned(), "classic".to_owned());
        assert_eq!(infer_profile(&classic), Profile::Classic);
        classic.insert("jump".to_owned(), "J".to_owned());
        assert_eq!(infer_profile(&classic), Profile::Custom, "one edited binding");
        let mut modern = HashMap::new();
        modern.insert("profile".to_owned(), "modern".to_owned());
        assert_eq!(infer_profile(&modern), Profile::Modern);
        modern.insert("sprint".to_owned(), "Ctrl".to_owned());
        assert_eq!(infer_profile(&modern), Profile::Custom);
        // Custom stays Custom even if the bindings equal a preset.
        let mut custom = preset_entries(Profile::Classic);
        custom.insert("profile".to_owned(), "custom".to_owned());
        assert_eq!(infer_profile(&custom), Profile::Custom);
    }

    #[test]
    fn older_classic_files_take_the_mouse_shortcut_without_overwriting_edits() {
        for (name, jump, melee) in [("classic", "MOUSE3, B", None), ("an-older-name", "none", Some("MOUSE3, B"))] {
            let mut text = "sensitivity = 2.0\n".to_owned();
            let mut entries = preset_entries(Profile::Classic);
            entries.insert("profile".into(), name.into());
            entries.insert("jump".into(), jump.into());
            entries.insert("cover".into(), "Q".into());
            entries.insert("right_stick_drag".into(), "MOUSE5".into());
            if let Some(melee) = melee {
                entries.insert("melee".into(), melee.into());
            }
            for (key, value) in &entries {
                text = upsert_ini_key(&text, key, &[], value);
            }
            entries = parse_ini_text(&text);
            assert_eq!(load_profile(&mut text, &mut entries), Profile::Classic);
            assert_eq!(entries.get("cover").map(String::as_str), Some("Q, MOUSE3"));
            assert_eq!(entries.get("jump").map(String::as_str), Some("B"));
            assert_eq!(entries.get("right_stick_drag").map(String::as_str), Some("R, MOUSE5"));
            assert_eq!(entries.get("sensitivity").map(String::as_str), Some("2.0"));
            assert_eq!(parse_ini_text(&text), entries);
        }

        let mut text = "profile = classic\ncover = E\n".to_owned();
        let mut entries = parse_ini_text(&text);
        assert_eq!(load_profile(&mut text, &mut entries), Profile::Custom);
        assert_eq!(text, "profile = classic\ncover = E\n");
    }

    #[test]
    fn an_unknown_profile_name_on_the_classic_layout_loads_as_classic_unchanged() {
        // A file written with an older name for the Classic PC profile, layout untouched.
        let mut text = "sensitivity = 1.5\n".to_owned();
        let mut entries = preset_entries(Profile::Classic);
        entries.insert("profile".into(), "an-older-name".into());
        for (key, value) in &entries {
            text = upsert_ini_key(&text, key, &[], value);
        }
        entries = parse_ini_text(&text);
        let before = entries.clone();
        assert_eq!(load_profile(&mut text, &mut entries), Profile::Classic);
        for (key, value) in &before {
            assert_eq!(entries.get(key), Some(value), "{key} kept");
        }
        assert_eq!(parse_ini_text(&text), entries);

        // The same name on a layout that is neither preset stays the user's own.
        let mut text = "profile = an-older-name\ncover = E\n".to_owned();
        let mut entries = parse_ini_text(&text);
        assert_eq!(load_profile(&mut text, &mut entries), Profile::Custom);
        assert_eq!(text, "profile = an-older-name\ncover = E\n");
    }

    #[test]
    fn switching_profile_replaces_bindings_and_keeps_options() {
        let mut text = "# my file\nsensitivity = 2.5\nsprint = Ctrl\nA = Shift\nlb = Q\nprofile = custom\n".to_owned();
        let mut entries = parse_ini_text(&text);
        apply_profile_to(&mut text, &mut entries, Profile::Classic);
        let parsed = parse_ini_text(&text);
        assert_eq!(parsed, entries, "text and entries agree");
        assert_eq!(parsed.get("sensitivity").map(String::as_str), Some("2.5"));
        assert_eq!(parsed.get("sprint").map(String::as_str), Some("SPACE"));
        assert_eq!(parsed.get("crouch").map(String::as_str), Some("SHIFT"));
        assert!(!parsed.contains_key("a") && !parsed.contains_key("lb"));
        assert_eq!(parsed.get("profile").map(String::as_str), Some("classic"));
        assert!(text.contains("# my file"));
        assert_eq!(infer_profile(&parsed), Profile::Classic);

        apply_profile_to(&mut text, &mut entries, Profile::Modern);
        let parsed = parse_ini_text(&text);
        assert_eq!(parsed.get("profile").map(String::as_str), Some("modern"));
        assert!(!parsed.contains_key("jump") && !parsed.contains_key("horn"));
        assert_eq!(parsed.get("sensitivity").map(String::as_str), Some("2.5"));
        assert_eq!(infer_profile(&parsed), Profile::Modern);
        // Modern PC is exactly the default bindings.
        assert_eq!(build_bindings(&parsed), build_bindings(&HashMap::new()));

        // Custom keeps the bindings, only names them.
        let mut text = "jump = J\n".to_owned();
        let mut entries = parse_ini_text(&text);
        apply_profile_to(&mut text, &mut entries, Profile::Custom);
        assert_eq!(parse_ini_text(&text).get("jump").map(String::as_str), Some("J"));
        assert_eq!(infer_profile(&parse_ini_text(&text)), Profile::Custom);

        // Switching from a preset to Custom preserves pad_layout; returning to a preset clears it.
        let mut modern_text = "profile = modern\njump = C\nsprint = D\nheadlights = H\n".to_owned();
        let mut modern_entries = parse_ini_text(&modern_text);
        apply_profile_to(&mut modern_text, &mut modern_entries, Profile::Custom);
        assert_eq!(modern_entries.get("pad_layout").map(String::as_str), Some("classic"));
        assert_eq!(build_bindings(&modern_entries).pad_layout, PadLayout::Classic);
        apply_profile_to(&mut modern_text, &mut modern_entries, Profile::Classic);
        assert!(!modern_entries.contains_key("pad_layout"));
        assert_eq!(build_bindings(&modern_entries).pad_layout, PadLayout::Default);

        apply_profile_to(&mut modern_text, &mut modern_entries, Profile::Custom);
        assert_eq!(modern_entries.get("pad_layout").map(String::as_str), Some("default"));
        assert_eq!(build_bindings(&modern_entries).pad_layout, PadLayout::Default);
        apply_profile_to(&mut modern_text, &mut modern_entries, Profile::Modern);
        assert!(!modern_entries.contains_key("pad_layout"));
        assert_eq!(build_bindings(&modern_entries).pad_layout, PadLayout::Classic);
    }

    #[test]
    fn classic_preset_only_uses_known_binding_keys_and_valid_keys() {
        let names = binding_key_names();
        for &(k, v) in CLASSIC_PRESET {
            assert!(names.contains(&k), "{k} is not a binding key");
            if !v.eq_ignore_ascii_case("none") {
                for part in v.split(',') {
                    assert!(parse_vk(part.trim()).is_some(), "{k} = {v}: bad key {part}");
                }
            }
        }
        assert_ne!(build_bindings(&preset_entries(Profile::Classic)), build_bindings(&HashMap::new()));
    }

    #[test]
    fn horn_and_radio_keys_act_only_in_a_vehicle() {
        let mut b = default_bindings();
        b.horn_vks = vec![b'G'];
        b.radio_vks = vec![b'Q'];
        // On foot: Q is cover (RB), G does nothing.
        assert_eq!(eval_buttons(&b, &[ks(b'Q')], 0, Seat::None, false, false), RIGHT_SHOULDER);
        assert_eq!(eval_buttons(&b, &[ks(b'G')], 0, Seat::None, false, false), 0);
        // Driving: G is the horn (LS), Q is D-pad Left (radio / vehicle menu), not cover (RB).
        assert_eq!(eval_buttons(&b, &[ks(b'G')], 0, Seat::Driver, false, false), LEFT_STICK);
        assert_eq!(eval_buttons(&b, &[ks(b'Q')], 0, Seat::Driver, false, false), LEFT);
        b.headlights_vks = vec![b'H'];
        // On foot H does nothing; under default_bindings (Modern PC / in-game Classic),
        // driving H emits headlights (X).
        assert_eq!(eval_buttons(&b, &[ks(b'H')], 0, Seat::None, false, false), 0);
        assert_eq!(eval_buttons(&b, &[ks(b'H')], 0, Seat::Driver, false, false), X);
    }

    #[test]
    fn headlights_button_follows_active_control_layout() {
        let drive_h = |b: &Bindings| eval_buttons(b, &[ks(b'H')], 0, Seat::Driver, false, false);

        // Classic PC preset targets the game's Default controller layout -> H emits B.
        let classic_pc = build_bindings(&preset_entries(Profile::Classic));
        assert_eq!(eval_buttons(&classic_pc, &[ks(b'H')], 0, Seat::None, false, false), 0);
        assert_eq!(drive_h(&classic_pc), B);

        // Modern PC targets the game's Classic controller layout -> H emits X.
        let modern_pc = build_bindings(&parse_ini_text("profile = modern\nheadlights = H\n"));
        assert_eq!(eval_buttons(&modern_pc, &[ks(b'H')], 0, Seat::None, false, false), 0);
        assert_eq!(drive_h(&modern_pc), X);

        // Custom layout started from Modern PC (keeping Space -> X) still emits X.
        let custom_from_modern = build_bindings(&parse_ini_text("profile = custom\nheadlights = H\n"));
        assert_eq!(drive_h(&custom_from_modern), X);

        // Custom layout started from Classic PC (keeping Space -> A) still emits B.
        let mut custom_from_classic_map = preset_entries(Profile::Classic);
        custom_from_classic_map.insert("profile".to_owned(), "custom".to_owned());
        custom_from_classic_map.insert("focus".to_owned(), "V".to_owned());
        let custom_from_classic = build_bindings(&custom_from_classic_map);
        assert_eq!(drive_h(&custom_from_classic), B);

        // Rebinding Space away falls back to Shift (including VK_RSHIFT 0xA1):
        // Shift -> A (Classic game layout -> X) vs Shift -> LS (Default game layout -> B).
        for shift in ["SHIFT", "LSHIFT", "RSHIFT"] {
            let classic_game = build_bindings(&parse_ini_text(&format!(
                "jump = C\nsprint = {shift}\nheadlights = H\n"
            )));
            assert_eq!(drive_h(&classic_game), X, "sprint = {shift}");

            let default_game = build_bindings(&parse_ini_text(&format!(
                "sprint = C\njump = B\ncrouch = {shift}\nheadlights = H\n"
            )));
            assert_eq!(drive_h(&default_game), B, "crouch = {shift}");
        }

        let default_rshift_sprint = build_bindings(&parse_ini_text(
            "profile = classic\nsprint = RSHIFT\njump = D\nheadlights = H\n",
        ));
        assert_eq!(drive_h(&default_rshift_sprint), B);

        // Rebinding both jump and sprint preserves layout identity across Modern vs Classic
        // origins (explicit profile, persisted pad_layout, and bare defaults).
        let dual_modern_profile = build_bindings(&parse_ini_text(
            "profile = modern\njump = C\nsprint = D\nheadlights = H\n",
        ));
        assert_eq!(drive_h(&dual_modern_profile), X);

        let dual_classic_profile = build_bindings(&parse_ini_text(
            "profile = classic\njump = C\nsprint = D\ncrouch = V\nreload = G\nheadlights = H\n",
        ));
        assert_eq!(drive_h(&dual_classic_profile), B);

        let dual_modern_pad_layout = build_bindings(&parse_ini_text(
            "profile = custom\npad_layout = classic\njump = C\nsprint = D\nheadlights = H\n",
        ));
        assert_eq!(drive_h(&dual_modern_pad_layout), X);

        let dual_classic_pad_layout = build_bindings(&parse_ini_text(
            "profile = custom\npad_layout = default\njump = C\nsprint = D\nheadlights = H\n",
        ));
        assert_eq!(drive_h(&dual_classic_pad_layout), B);

        let dual_modern_bare = build_bindings(&parse_ini_text(
            "jump = C\nsprint = D\nheadlights = H\n",
        ));
        assert_eq!(drive_h(&dual_modern_bare), X);

        let mut dual_classic_custom_map = preset_entries(Profile::Classic);
        dual_classic_custom_map.insert("profile".to_owned(), "custom".to_owned());
        dual_classic_custom_map.insert("jump".to_owned(), "C".to_owned());
        dual_classic_custom_map.insert("sprint".to_owned(), "D".to_owned());
        let dual_classic_custom = build_bindings(&dual_classic_custom_map);
        assert_eq!(drive_h(&dual_classic_custom), B);
    }

    /// 9soqko, 2026-12-09: on a bike, Tab opened the item wheel but Q (its
    /// "next panel" RB prompt) did nothing, because Q was the radio key there.
    #[test]
    fn vehicle_keys_keep_their_on_foot_action_while_the_wheel_key_is_held() {
        let b = build_bindings(&preset_entries(Profile::Classic));
        let tab_q = [ks(0x09), ks(b'Q')];
        // At the wheel, Tab + Q is LB + RB (switch the wheel's panel), not LB + D-pad Left.
        assert_eq!(eval_buttons(&b, &tab_q, 0, Seat::Driver, false, false), LEFT_SHOULDER | RIGHT_SHOULDER);
        // Q alone at the wheel is still the radio / vehicle menu.
        assert_eq!(eval_buttons(&b, &[ks(b'Q')], 0, Seat::Driver, false, false), LEFT);
        // On foot nothing changes.
        assert_eq!(eval_buttons(&b, &tab_q, 0, Seat::None, false, false), LEFT_SHOULDER | RIGHT_SHOULDER);
        // Tab + H at the wheel: H has no on-foot action, so no headlights (B) either.
        assert_eq!(eval_buttons(&b, &[ks(0x09), ks(b'H')], 0, Seat::Driver, false, false), LEFT_SHOULDER);
    }

    /// #3227 / #3449: in a non-gameplay vehicle camera (Cinematic Camera, shop
    /// menus) Classic PC Ctrl is B, Shift is L3, and the left stick is left alone.
    /// From #3247 by guhttps.
    #[test]
    fn lean_keys_keep_their_bindings_in_non_gameplay_vehicle_cameras() {
        let b = build_bindings(&preset_entries(Profile::Classic));
        for vk in [0xA2u8, 0xA3] {
            let mut buttons = eval_buttons(&b, &[ks(vk)], 0, Seat::Driver, true, false);
            assert_eq!(buttons, B);
            let (mut lt, mut rt, mut ly) = (0.0, 0.0, 0.25);
            apply_driving_overrides(&b, &[ks(vk)], 0, false, true, &mut buttons, &mut lt, &mut rt, &mut ly);
            assert_eq!(ly, 0.25, "no lean in a non-gameplay camera");
            // With the gameplay camera Ctrl still only leans.
            let mut buttons = eval_buttons(&b, &[ks(vk)], 0, Seat::Driver, false, false);
            assert_eq!(buttons, 0);
            apply_driving_overrides(&b, &[ks(vk)], 0, false, false, &mut buttons, &mut lt, &mut rt, &mut ly);
            assert_eq!(ly, -1.0);
        }
        assert_eq!(eval_buttons(&b, &[ks(0xA0)], 0, Seat::Driver, true, false), LEFT_STICK);
    }

    /// The left stick at the wheel, as `mnk_pad` hands it in from the move keys
    /// (W up, S down). Wheel closed: the gameplay camera leans with Shift /
    /// Ctrl (W / S are gas / brake, not the stick). Wheel open: nothing moves
    /// the stick, neither the lean keys nor W / S. A non-gameplay camera keeps
    /// the move keys' stick (menu up / down), wheel open or not.
    #[test]
    fn the_radial_wheel_stops_the_lean_and_the_move_keys_on_the_stick() {
        let b = build_bindings(&preset_entries(Profile::Classic));
        for (keys, stick, lean) in [
            ([ks(b'W'), ks(0xA2)], 1.0, -1.0),
            ([ks(b'S'), ks(0xA0)], -1.0, 1.0),
            ([ks(b'W'), ks(b'D')], 1.0, 0.0),
        ] {
            for (wheel_open, cinematic, expected) in [
                (true, false, 0.0),
                (true, true, stick),
                (false, false, lean),
                (false, true, stick),
            ] {
                let (mut buttons, mut lt, mut rt, mut ly) = (0u32, 0.0, 0.0, stick);
                apply_driving_overrides(
                    &b,
                    &keys,
                    0,
                    wheel_open,
                    cinematic,
                    &mut buttons,
                    &mut lt,
                    &mut rt,
                    &mut ly,
                );
                assert_eq!(
                    ly, expected,
                    "{keys:?}, wheel open {wheel_open}, cinematic {cinematic}"
                );
            }
        }
    }

    /// With the weapon / item wheel open at the wheel (`seat_buttons`), the
    /// lean keys and the handbrake key press what the profile binds them to, as
    /// the wheel's prompts name them: Modern PC (the built-in bindings) has
    /// Shift A (put an item on), Ctrl L3 and Space X (use an item); Classic PC
    /// has Shift L3, Ctrl B and Space A. A custom `sprint = RSHIFT` makes right
    /// Shift A and leaves left Shift unbound. Closed, Shift / Ctrl only lean and
    /// Space is the handbrake (A). The Cinematic Camera gives them their
    /// bindings with the wheel open or not.
    #[test]
    fn an_open_wheel_gives_the_lean_and_handbrake_keys_their_bindings() {
        let modern = build_bindings(&HashMap::new());
        let classic = build_bindings(&preset_entries(Profile::Classic));
        let custom = build_bindings(&parse_ini_text("sprint = RSHIFT\n"));
        for (b, vk, open, closed) in [
            (&modern, 0xA0u8, A, 0),
            (&modern, 0xA1, A, 0),
            (&modern, 0xA2, LEFT_STICK, 0),
            (&modern, 0x20, X, A),
            (&classic, 0xA0, LEFT_STICK, 0),
            (&classic, 0xA3, B, 0),
            (&classic, 0x20, A, A),
            (&custom, 0xA1, A, 0),
            (&custom, 0xA0, 0, 0),
        ] {
            for (cinematic, wheel_open, expected) in [
                (false, true, open),
                (false, false, closed),
                (true, true, open),
                (true, false, open),
            ] {
                assert_eq!(
                    seat_buttons(
                        b,
                        &[ks(vk)],
                        0,
                        Seat::Driver,
                        true,
                        cinematic,
                        wheel_open,
                        false,
                        false,
                    ),
                    expected,
                    "{vk:#x}, cinematic {cinematic}, wheel open {wheel_open}"
                );
            }
        }
    }

    /// #4559: the phone's back / put-away prompt is B, Ctrl in Classic PC,
    /// but at the wheel Ctrl only leaned.
    #[test]
    fn wheel_phone_ctrl_presses_b_only_while_the_phone_is_open() {
        let b = build_bindings(&preset_entries(Profile::Classic));
        let ctrl = [ks(0xA2)];
        assert!(wheel_phone_back_held(&b, &ctrl));
        assert!(!wheel_phone_back_held(&b, &[ks(0xA0)]));
        let run = |open: bool, keys: &[KeyState]| {
            let mut buttons = eval_buttons(&b, keys, 0, Seat::Driver, false, false);
            let (mut lt, mut rt, mut ly) = (0.0, 0.0, 0.0);
            apply_driving_overrides(&b, keys, 0, false, false, &mut buttons, &mut lt, &mut rt, &mut ly);
            apply_wheel_phone_back(&b, keys, open, &mut buttons, &mut ly);
            (buttons, ly)
        };
        // Phone closed: Ctrl leans back, as before.
        assert_eq!(run(false, &ctrl), (0, -1.0));
        // Phone open: Ctrl is B and does not lean; Shift still leans forward.
        assert_eq!(run(true, &ctrl), (B, 0.0));
        assert_eq!(run(true, &[ks(0xA0)]), (0, 1.0));
        assert_eq!(run(true, &[ks(0xA0), ks(0xA3)]), (B, 1.0));
        // Modern PC: B is R and Ctrl is L3, so Ctrl keeps leaning.
        let m = build_bindings(&HashMap::new());
        let (mut buttons, mut ly) = (0u32, -1.0f32);
        apply_wheel_phone_back(&m, &ctrl, true, &mut buttons, &mut ly);
        assert_eq!((buttons, ly), (0, -1.0));
    }

    #[test]
    fn wheel_phone_opens_on_the_phone_key_and_closes_when_idle_or_off_the_wheel() {
        let t0 = Instant::now();
        let at = |ms: u64| t0 + std::time::Duration::from_millis(ms);
        let mut p = WheelPhone::default();
        assert!(!p.step(at(0), true, false, false, false), "closed until the phone key");
        assert!(p.step(at(10), true, true, false, false), "D-pad Up opens it");
        assert!(p.step(at(20), true, true, false, false), "held, still open");
        assert!(p.step(at(7_000), true, false, true, false), "phone input keeps it open");
        assert!(p.step(at(14_000), true, false, false, false), "8 s after the last input");
        assert!(!p.step(at(15_100), true, false, false, false), "idle 8 s: closed");
        assert!(!p.step(at(15_200), true, false, true, false), "other input does not reopen it");
        assert!(
            !p.step(at(15_250), true, false, true, true),
            "back alone does not open the phone"
        );
        assert!(p.step(at(15_300), true, true, false, false), "a new press does");
        assert!(
            p.step(at(15_350), true, false, true, true),
            "B is forwarded while the phone is open"
        );
        assert!(
            p.step(at(15_360), true, false, true, true),
            "a held back key stays B rather than turning into lean"
        );
        assert!(
            p.step(at(15_400), true, false, false, false),
            "brief grace after release"
        );
        assert!(
            p.step(at(16_000), true, false, true, true),
            "a second back reaches the nested screen"
        );
        assert!(
            p.step(at(16_010), true, false, false, false),
            "the second back also gets a grace window"
        );
        assert!(
            p.step(at(17_999), true, false, false, false),
            "grace remains just under two seconds"
        );
        assert!(
            !p.step(at(18_011), true, false, false, false),
            "idle grace expires and Ctrl can lean again"
        );
        assert!(
            !p.step(at(18_020), false, false, false, false),
            "leaving the wheel closes it"
        );
        let mut q = WheelPhone::default();
        assert!(
            q.step(at(19_000), true, true, false, false),
            "phone is open before leaving the wheel"
        );
        assert!(
            !q.step(at(19_010), false, false, false, false),
            "leaving the wheel closes an open phone immediately"
        );
        assert!(
            !q.step(at(19_020), true, false, false, true),
            "back alone does not reopen it after leaving the wheel"
        );
        let b = build_bindings(&preset_entries(Profile::Classic));
        // The handbrake (Space, A) and radio (Q, D-pad Left) keys are not phone input.
        assert!(!phone_input_held(&b, &[ks(0x20)], 0));
        assert!(!phone_input_held(&b, &[ks(b'Q')], 0));
        assert!(phone_input_held(&b, &[ks(0x26)], 0));
        assert!(phone_input_held(&b, &[ks(0x0D)], 0));
        assert!(phone_input_held(&b, &[ks(0x08)], 0));
    }

    /// W / S drive only with keyboard_driving on (#2278); their help says so.
    #[test]
    fn the_gas_and_brake_rows_name_the_keyboard_driving_toggle() {
        for key in ["move_up", "move_down"] {
            let m = CONTROLS.iter().find(|m| m.key == key).expect("a row");
            assert!(m.about.contains("Keyboard driving"), "{key}: {}", m.about);
            assert!(!m.about.contains("restart"), "{key}: {}", m.about);
        }
    }

    #[test]
    fn the_default_hint_names_the_active_profiles_keys() {
        // #4199: the hint named the built-in (Modern PC) keys under Classic PC.
        let classic = |key: &str| default_hint_text(Profile::Classic, key).unwrap();
        assert_eq!(classic("sprint"), "Space");
        assert_eq!(classic("jump"), "B");
        assert_eq!(classic("crouch"), "Shift");
        assert_eq!(classic("walk"), "G");
        assert_eq!(classic("headlights"), "H");
        assert_eq!(classic("interact"), "none");
        assert_eq!(classic("enter_vehicle"), "F, E");
        // Modern PC and Custom set no keys of their own: the built-in text stays.
        assert_eq!(default_hint_text(Profile::Modern, "sprint"), Some("Shift".to_owned()));
        assert_eq!(default_hint_text(Profile::Modern, "jump"), Some("Space".to_owned()));
        assert_eq!(default_hint_text(Profile::Custom, "walk"), Some("none".to_owned()));
        assert_eq!(default_hint_text(Profile::Classic, "no_such_key"), None);
        // Every row the preset sets is named by it, rendered as the rows render.
        for meta in CONTROLS {
            let listed = CLASSIC_PRESET
                .iter()
                .find(|(k, _)| *k == meta.key)
                .and_then(|&(_, v)| clean_binding(v));
            assert_eq!(
                default_hint_text(Profile::Classic, meta.key),
                Some(listed.unwrap_or_else(|| meta.default_text.to_owned())),
                "{}",
                meta.key
            );
        }
    }

    #[test]
    fn f10_button_labels_match_on_foot_bindings_in_both_presets() {
        for profile in [Profile::Classic, Profile::Modern] {
            let entries = preset_entries(profile);
            let bindings = build_bindings(&entries);
            for (label, button) in [
                ("Jump / Confirm (A)", A),
                ("Melee (X)", X),
                ("Reload / Crouch / Back (B)", B),
                ("Sprint / Horn (LS)", LEFT_STICK),
            ] {
                let row = CONTROLS.iter().find(|row| row.label == label).expect(label);
                let keys = entries.get(row.key).map_or(row.default_text, String::as_str);
                for key in keys.split(',') {
                    let vk = parse_vk(key.trim()).expect(key);
                    let pressed = eval_buttons(&bindings, &[ks(vk)], 0, Seat::None, false, false);
                    assert_eq!(pressed, button, "{profile:?}: {label} on {key}");
                }
            }
        }
    }

    #[test]
    fn classic_preset_keys_emit_the_games_default_pad_actions() {
        let b = build_bindings(&preset_entries(Profile::Classic));
        let press = |vk: u8| eval_buttons(&b, &[ks(vk)], 0, Seat::None, false, false);
        // Shift runs (L3), it does not jump (A).
        assert_eq!(press(0x10), LEFT_STICK);
        // Space jumps (A), it does not melee (X).
        assert_eq!(press(0x20), A);
        // Ctrl crouches (B).
        assert_eq!(press(0x11), B);
        // F / E interact or enter (Y), not D-pad Right.
        assert_eq!(press(b'F'), Y);
        assert_eq!(press(b'E'), Y);
        // R moves the puzzle stick without pressing a pad button.
        assert_eq!(press(b'R'), 0);
        assert!(any_bound_vk_held(&[ks(b'R')], 0, &b.right_drag_vks));
        assert!(any_bound_vk_held(&[], MB_X2, &b.right_drag_vks));
        assert_eq!(press(b'Q'), RIGHT_SHOULDER);
        assert_eq!(press(b'C'), RIGHT_STICK);
        // Tab is the loadout / holster (LB); CapsLock is focus (LS+RS).
        assert_eq!(press(0x09), LEFT_SHOULDER);
        assert_eq!(press(0x14), LEFT_STICK | RIGHT_STICK);
        // Tab can stay held while the mouse switches panels (LB + RB).
        assert_eq!(
            eval_buttons(&b, &[ks(0x09)], MB_MIDDLE, Seat::None, false, false),
            LEFT_SHOULDER | RIGHT_SHOULDER,
        );
        assert_eq!(eval_buttons(&b, &[], MB_MIDDLE, Seat::None, false, false), RIGHT_SHOULDER);
        // Keyboard B still sends melee (X).
        assert_eq!(press(b'B'), X);
        // In a vehicle: Space handbrake is A (same button), G horn, Q D-pad Left, H headlights (B).
        assert_eq!(eval_buttons(&b, &[ks(0x20)], 0, Seat::Driver, false, false), A);
        assert_eq!(eval_buttons(&b, &[ks(b'G')], 0, Seat::Driver, false, false), LEFT_STICK);
        assert_eq!(eval_buttons(&b, &[ks(b'Q')], 0, Seat::Driver, false, false), LEFT);
        assert_eq!(eval_buttons(&b, &[ks(b'H')], 0, Seat::Driver, false, false), B);
        // On foot G walks (no pad button) and H is only headlights in a vehicle.
        assert_eq!(press(b'G'), 0);
        assert_eq!(press(b'H'), 0);
    }

    #[test]
    fn walk_stick_keeps_direction_and_shortens() {
        let (x, y) = walk_stick(1.0, 1.0, 0.4);
        assert!((x.hypot(y) - 0.4).abs() < 1e-5);
        assert!((x - y).abs() < 1e-6);
        let (x, y) = walk_stick(0.0, -1.0, 0.4);
        assert!(x.abs() < 1e-6 && (y + 0.4).abs() < 1e-6);
        assert_eq!(walk_stick(0.0, 0.0, 0.4), (0.0, 0.0));
    }

    #[test]
    fn a_trigger_level_moves_at_the_swing_rate_and_stays_where_it_is_left() {
        // An 800 ms swing: a key held 0.4 s takes a released trigger half way.
        assert!((move_trigger_level(0.0, 1, 0.4, 800.0) - 0.5).abs() < 1e-6);
        assert!((move_trigger_level(0.5, -1, 0.2, 800.0) - 0.25).abs() < 1e-6);
        // Never past fully pressed, never below released.
        assert_eq!(move_trigger_level(0.9, 1, 0.4, 800.0), 1.0);
        assert_eq!(move_trigger_level(0.1, -1, 0.4, 800.0), 0.0);
        // No key held: the level stays where it was left.
        assert_eq!(move_trigger_level(0.37, 0, 0.5, 800.0), 0.37);
    }

    #[test]
    fn analog_trigger_keys_follow_the_move_and_dpad_bindings() {
        let dirs = |cfg: &Bindings, held: &[u8]| {
            let keys: Vec<KeyState> = held.iter().map(|&vk| ks(vk)).collect();
            analog_trigger_dirs(cfg, &keys, 0)
        };
        let cfg = build_bindings(&HashMap::new());
        assert_eq!(dirs(&cfg, &[b'D']), (1, 0));
        assert_eq!(dirs(&cfg, &[b'A']), (-1, 0));
        assert_eq!(dirs(&cfg, &[0x26]), (0, 1)); // Up
        assert_eq!(dirs(&cfg, &[0x28]), (0, -1)); // Down
        // Both keys of a pair cancel out; other keys move nothing.
        assert_eq!(dirs(&cfg, &[b'A', b'D']), (0, 0));
        assert_eq!(dirs(&cfg, &[b'W', b'S', 0x25, 0x27]), (0, 0));
        // No key: nothing moves (and none is reported while the window lacks
        // the focus: `keys()` is empty then).
        assert_eq!(dirs(&cfg, &[]), (0, 0));
        // The two pairs at once, each its own way; one pair cancelled while
        // the other moves.
        assert_eq!(dirs(&cfg, &[b'D', 0x26]), (1, 1));
        assert_eq!(dirs(&cfg, &[b'A', 0x28]), (-1, -1));
        assert_eq!(dirs(&cfg, &[b'D', 0x28]), (1, -1));
        assert_eq!(dirs(&cfg, &[b'A', b'D', 0x26]), (0, 1));
        assert_eq!(dirs(&cfg, &[b'D', 0x26, 0x28]), (1, 0));
        // Rebound keys move the levels instead.
        let rebound = "move_left = J\nmove_right = L\ndpad_up = I\ndpad_down = K\n";
        let cfg = build_bindings(&parse_ini_text(rebound));
        assert_eq!(dirs(&cfg, &[b'L', b'I']), (1, 1));
        assert_eq!(dirs(&cfg, &[b'J', b'K']), (-1, -1));
        assert_eq!(dirs(&cfg, &[b'D', 0x26]), (0, 0));
        // A D-pad direction bound to a mouse button: that button moves the
        // right level.
        let cfg = build_bindings(&parse_ini_text("dpad_up = Mouse4\n"));
        assert_eq!(analog_trigger_dirs(&cfg, &[], MB_X1), (0, 1));
        assert_eq!(analog_trigger_dirs(&cfg, &[], 0), (0, 0));
        // A movement direction bound to a mouse button: that button moves the
        // left level, as on the D-pad side.
        let cfg = build_bindings(&parse_ini_text("move_right = Mouse4\n"));
        assert_eq!(analog_trigger_dirs(&cfg, &[], MB_X1), (1, 0));
        assert_eq!(analog_trigger_dirs(&cfg, &[], 0), (0, 0));
        assert_eq!(dirs(&cfg, &[b'D']), (0, 0));
        assert_eq!(analog_trigger_dirs(&cfg, &[ks(b'A')], MB_X1), (0, 0));
        // Every key listed for a direction moves it; an unbound one, nothing.
        let cfg = build_bindings(&parse_ini_text("move_left = A, NUM4\nmove_right = none\n"));
        assert_eq!(dirs(&cfg, &[0x64]), (-1, 0)); // NUM4
        assert_eq!(dirs(&cfg, &[b'A']), (-1, 0));
        assert_eq!(dirs(&cfg, &[b'D']), (0, 0));
    }

    #[test]
    fn trigger_levels_ramp_on_their_own_and_stay_while_no_key_moves_them() {
        let close = |got: f32, want: f32| assert!((got - want).abs() < 1e-4, "{got} != {want}");
        let t0 = Instant::now();
        let at = |ms: u64| t0 + std::time::Duration::from_millis(ms);
        let mut s = TRIGGERS_RELEASED;
        // The first poll only starts the clock.
        assert_eq!(step_trigger_levels(&mut s, (1, 1), at(0), 800.0), (0.0, 0.0));
        // Both pairs held: each level rises at the swing rate (an 800 ms
        // swing, 100 ms polls: an eighth a poll).
        for ms in [100, 200, 300, 400] {
            step_trigger_levels(&mut s, (1, 1), at(ms), 800.0);
        }
        close(s.left, 0.5);
        close(s.right, 0.5);
        // Both keys of the left pair held: it stays, the right one goes on.
        step_trigger_levels(&mut s, (0, 1), at(500), 800.0);
        close(s.left, 0.5);
        close(s.right, 0.625);
        // Opposite ways at once.
        step_trigger_levels(&mut s, (1, -1), at(600), 800.0);
        close(s.left, 0.625);
        close(s.right, 0.5);
        // No key (as while the window lacks the focus): both stay where they
        // were left, however long that lasts.
        step_trigger_levels(&mut s, (0, 0), at(60_600), 800.0);
        close(s.left, 0.625);
        close(s.right, 0.5);
        // A key held again after such a gap moves its level 0.1 s worth at
        // most.
        step_trigger_levels(&mut s, (1, 0), at(120_600), 800.0);
        close(s.left, 0.75);
        close(s.right, 0.5);
        // Released and fully pressed are the ends.
        for ms in (120_700..=122_000).step_by(100) {
            step_trigger_levels(&mut s, (1, -1), at(ms), 800.0);
        }
        assert_eq!((s.left, s.right), (1.0, 0.0));
    }

    #[test]
    fn reset_trigger_levels_releases_both_and_clears_clock() {
        let now = Instant::now();
        let mut levels = TriggerLevels {
            left: 0.625,
            right: 0.5,
            last: Some(now),
        };

        reset_trigger_levels(&mut levels);
        assert_eq!((levels.left, levels.right), (0.0, 0.0));
        assert_eq!(levels.last, None);
        // The next neutral poll starts a fresh clock and cannot restore a held level.
        assert_eq!(
            step_trigger_levels(
                &mut levels,
                (0, 0),
                now + std::time::Duration::from_secs(5),
                800.0
            ),
            (0.0, 0.0)
        );
    }

    #[cfg(windows)]
    #[test]
    fn owning_window_focus_and_teardown_messages_reset_analog_trigger_levels() {
        use windows_sys::Win32::UI::WindowsAndMessaging as wm;

        let _guard = INPUT_TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let _mock = MockOsGuard::install();
        let _reset = CaptureStateReset::save_and_reset(false);

        const OWNER: usize = 0x5A01;
        const OTHER: usize = 0x5A02;
        let owner = OWNER as windows_sys::Win32::Foundation::HWND;
        let other = OTHER as windows_sys::Win32::Foundation::HWND;
        let seed_levels = || {
            ANALOG_TRIGGERS.store(true, Ordering::Relaxed);
            let mut levels = TRIGGER_LEVELS.lock().unwrap_or_else(|e| e.into_inner());
            levels.left = 0.625;
            levels.right = 0.5;
            levels.last = Some(Instant::now());
        };
        let assert_released = || {
            let levels = TRIGGER_LEVELS.lock().unwrap_or_else(|e| e.into_inner());
            assert_eq!((levels.left, levels.right), (0.0, 0.0));
            assert_eq!(levels.last, None);
            assert!(ANALOG_TRIGGERS.load(Ordering::Relaxed));
        };

        assert!(set_capture(owner, true));
        seed_levels();
        // A background window losing focus must not reset the presenter's levels.
        assert!(!handle_window_message(other, wm::WM_KILLFOCUS, 0, 0));
        {
            let levels = TRIGGER_LEVELS.lock().unwrap_or_else(|e| e.into_inner());
            assert_eq!((levels.left, levels.right), (0.625, 0.5));
            assert!(levels.last.is_some());
        }
        assert!(!handle_window_message(owner, wm::WM_KILLFOCUS, 0, 0));
        assert_released();

        assert!(set_capture(owner, true));
        seed_levels();
        assert!(!handle_window_message(
            owner,
            wm::WM_ACTIVATE,
            wm::WA_INACTIVE as usize,
            0
        ));
        assert_released();

        // The disabled-KB+M fast path must not bypass the trigger reset.
        assert!(set_capture(owner, true));
        seed_levels();
        MNK_LIVE_ENABLED.store(false, Ordering::Relaxed);
        assert!(!handle_window_message(owner, wm::WM_KILLFOCUS, 0, 0));
        assert_released();
        MNK_LIVE_ENABLED.store(true, Ordering::Relaxed);

        assert!(set_capture(owner, true));
        seed_levels();
        assert!(!handle_window_message(owner, wm::WM_DESTROY, 0, 0));
        assert_released();
    }

    #[test]
    fn analog_trigger_poll_rechecks_enabled_before_overriding_pad_input() {
        let now = Instant::now();
        let state = Mutex::new(TriggerLevels {
            left: 0.625,
            right: 0.5,
            last: Some(now),
        });
        let enabled = AtomicBool::new(true);

        // Model the stale fast-path read, then F11 taking TRIGGER_LEVELS first.
        let enabled_before_lock = enabled.load(Ordering::Relaxed);
        assert!(enabled_before_lock);
        {
            let mut s = state.lock().unwrap_or_else(|e| e.into_inner());
            assert!(!toggle_analog_trigger_state(&mut s, &enabled));
            assert_eq!((s.left, s.right), (0.0, 0.0));
            assert_eq!(s.last, None);
        }

        let mut buttons = UP | DOWN | A;
        let mut left_x = 0.5;
        let mut left_trigger = 0.25;
        let mut right_trigger = 0.75;
        {
            let mut s = state.lock().unwrap_or_else(|e| e.into_inner());
            let enabled_after_lock = enabled.load(Ordering::Relaxed);
            apply_analog_trigger_override(
                &mut s,
                enabled_after_lock,
                (1, -1),
                now + std::time::Duration::from_millis(100),
                &mut buttons,
                &mut left_x,
                &mut left_trigger,
                &mut right_trigger,
            );
        }
        assert_eq!(buttons, UP | DOWN | A);
        assert_eq!(left_x, 0.5);
        assert_eq!((left_trigger, right_trigger), (0.25, 0.75));

        // Positive control: toggling back on restores the analog mapping.
        {
            let mut s = state.lock().unwrap_or_else(|e| e.into_inner());
            assert!(toggle_analog_trigger_state(&mut s, &enabled));
            s.last = Some(now);
            apply_analog_trigger_override(
                &mut s,
                enabled.load(Ordering::Relaxed),
                (1, -1),
                now + std::time::Duration::from_millis(100),
                &mut buttons,
                &mut left_x,
                &mut left_trigger,
                &mut right_trigger,
            );
        }
        assert_eq!(buttons, A);
        assert_eq!(left_x, 0.0);
        assert!((left_trigger - 0.125).abs() < 1e-4);
        assert_eq!(right_trigger, 0.0);
    }

    #[test]
    fn ads_sensitivity_scales_only_while_aiming_armed() {
        assert!((effective_look_sensitivity(0.8, 0.5, false) - 0.8).abs() < 1e-6);
        assert!((effective_look_sensitivity(0.8, 0.5, true) - 0.4).abs() < 1e-6);
    }

    #[cfg(windows)]
    #[test]
    fn on_the_map_the_wheel_mode_keeps_the_mouse_and_gives_the_map_the_wheel_alone() {
        use windows_sys::Win32::UI::WindowsAndMessaging as wm;
        let buttons = [
            wm::WM_LBUTTONDOWN,
            wm::WM_LBUTTONUP,
            wm::WM_RBUTTONDOWN,
            wm::WM_RBUTTONUP,
            wm::WM_MBUTTONDOWN,
            wm::WM_MBUTTONUP,
            wm::WM_XBUTTONDOWN,
            wm::WM_XBUTTONUP,
        ];
        // `LARP_MAP_MOUSE=wheel`: the wheel goes to the map and only there
        // (the play handling, which makes D-pad presses of it, never sees it).
        assert_eq!(map_route(true, wm::WM_MOUSEWHEEL), MapRoute { let_go: false, to_map: true });
        // Moves, raw input, the buttons and non-mouse window messages stay on
        // the captured path, as in play. The mouse is never let go, so nothing
        // is taken back when the map closes.
        let non_mouse = [
            wm::WM_KEYDOWN,
            wm::WM_PAINT,
            wm::WM_TIMER,
            wm::WM_SIZE,
            wm::WM_KILLFOCUS,
            wm::WM_SETCURSOR,
            wm::WM_NCHITTEST,
            wm::WM_XBUTTONUP,
        ];
        for m in [wm::WM_MOUSEMOVE, wm::WM_INPUT, wm::WM_KILLFOCUS, wm::WM_SETFOCUS, wm::WM_ACTIVATE]
            .into_iter()
            .chain(buttons)
            .chain(non_mouse)
        {
            assert_eq!(map_route(true, m), MapRoute { let_go: false, to_map: false }, "message {m:#x}");
        }
        // The full map mouse: the map takes moves, buttons (except XBUTTONUP),
        // and the wheel — and only physical mouse activity lets go of capture,
        // so non-mouse window messages leave a pad-opened map alone.
        for m in [wm::WM_MOUSEMOVE, wm::WM_MOUSEWHEEL].into_iter().chain(buttons) {
            let to_map = m != wm::WM_XBUTTONUP;
            assert_eq!(map_route(false, m), MapRoute { let_go: to_map, to_map }, "message {m:#x}");
        }
        assert_eq!(map_route(false, wm::WM_INPUT), MapRoute { let_go: true, to_map: false });
        for m in non_mouse {
            assert_eq!(map_route(false, m), MapRoute { let_go: false, to_map: false }, "message {m:#x}");
        }
    }

    #[test]
    fn only_a_deliberate_mouse_movement_counts_as_using_the_mouse() {
        assert!(!deliberate_motion(0, 0));
        assert!(!deliberate_motion(1, -2));
        assert!(deliberate_motion(-4, 0));
        assert!(deliberate_motion(2, 2));
        assert!(deliberate_motion(i32::MIN, i32::MIN));
    }

    #[test]
    fn discard_motion_clears_armed_aiming_so_look_sensitivity_stays_at_the_base() {
        let _guard = INPUT_TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        ARMED_AIMING.store(true, Ordering::Relaxed);
        discard_motion();
        assert!(!ARMED_AIMING.load(Ordering::Relaxed));
    }

    #[test]
    fn each_wheel_notch_is_a_press_of_its_own_and_a_long_scroll_is_cut_short() {
        let _guard = INPUT_TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        discard_motion();
        // Three notches up between two polls, then one down.
        WHEEL_ACCUM.store(3 * 120, Ordering::Relaxed);
        let polls: Vec<i32> = (0..7).map(|_| wheel_press()).collect();
        assert_eq!(polls, [120, 0, 120, 0, 120, 0, 0]);
        WHEEL_ACCUM.fetch_add(-120, Ordering::Relaxed);
        assert_eq!(wheel_press(), -120);
        // A smooth-scrolling wheel's part notch is a press too.
        assert_eq!(wheel_press(), 0);
        WHEEL_ACCUM.store(30, Ordering::Relaxed);
        assert_eq!(wheel_press(), 30);
        // Twenty quick notches: one now and the backlog's.
        discard_motion();
        WHEEL_ACCUM.store(20 * 120, Ordering::Relaxed);
        let presses = (0..60).filter(|_| wheel_press() != 0).count();
        assert_eq!(presses, 1 + WHEEL_BACKLOG as usize);
        discard_motion();
    }

    /// A button's up message (the window thread) between two polls.
    fn mouse_up_for_test(bit: u32) {
        MOUSE_BUTTONS.fetch_and(!bit, Ordering::Relaxed);
    }

    #[test]
    fn one_click_is_one_press_to_the_polls_in_every_order() {
        let _guard = INPUT_TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let saved = MOUSE_BUTTONS.swap(0, Ordering::Relaxed);
        let poll = || polled_mouse_buttons(true) & MB_LEFT != 0;
        // Poll, down, poll (held), poll (held), up, poll.
        let mut polls = vec![poll()];
        mouse_down(MB_LEFT);
        polls.push(poll());
        polls.push(poll());
        mouse_up_for_test(MB_LEFT);
        polls.push(poll());
        assert_eq!(polls, [false, true, true, false]);
        // Down and up both between two polls (a burst after a stall).
        mouse_down(MB_LEFT);
        mouse_up_for_test(MB_LEFT);
        assert_eq!([poll(), poll()], [true, false]);
        // Not captured: the press is dropped, not kept for a later poll.
        mouse_down(MB_LEFT);
        mouse_up_for_test(MB_LEFT);
        assert_eq!(polled_mouse_buttons(false), 0);
        assert!(!poll());
        MOUSE_BUTTONS.store(saved, Ordering::Relaxed);
    }

    /// The window thread's down message racing the title thread's poll:
    /// whichever comes first, exactly one poll shows the click. A poll that
    /// sees it held takes its press too, so the poll after its up does not
    /// show it again.
    #[test]
    fn a_down_racing_a_poll_is_one_press() {
        use std::sync::atomic::AtomicUsize;
        use std::sync::{Arc, Barrier};
        const ROUNDS: usize = 50_000;
        // Round handshakes: a round starts when GO reaches its number and
        // the down message is done when DOWN reaches it. Spinning on these
        // starts both sides within a cache-line transfer of each other; a
        // blocking barrier wakes them microseconds apart, wider than the race.
        static GO: AtomicUsize = AtomicUsize::new(0);
        static DOWN: AtomicUsize = AtomicUsize::new(0);
        fn wait_for(flag: &AtomicUsize, round: usize) {
            let mut spins = 0u32;
            while flag.load(Ordering::Acquire) != round {
                spins = spins.wrapping_add(1);
                if spins % 4096 == 0 {
                    std::thread::yield_now();
                } else {
                    std::hint::spin_loop();
                }
            }
        }
        fn pause(n: usize) {
            for _ in 0..n {
                std::hint::spin_loop();
            }
        }
        // Round r delays one side by up to 63 pauses: the down message for
        // even r, the poll for odd r, so they meet at many points.
        fn delays(round: usize) -> (usize, usize) {
            let d = (round / 2) % 64;
            if round % 2 == 0 { (d, 0) } else { (0, d) }
        }

        let _guard = INPUT_TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let saved = MOUSE_BUTTONS.swap(0, Ordering::Relaxed);
        GO.store(0, Ordering::Relaxed);
        DOWN.store(0, Ordering::Relaxed);
        let start = Arc::new(Barrier::new(2));
        let window = {
            let start = Arc::clone(&start);
            std::thread::spawn(move || {
                start.wait();
                for round in 1..=ROUNDS {
                    wait_for(&GO, round);
                    pause(delays(round).0);
                    mouse_down(MB_LEFT);
                    DOWN.store(round, Ordering::Release);
                }
            })
        };
        start.wait();
        let mut wrong = Vec::new();
        for round in 1..=ROUNDS {
            MOUSE_BUTTONS.store(0, Ordering::Relaxed);
            GO.store(round, Ordering::Release);
            pause(delays(round).1);
            let raced = polled_mouse_buttons(true) & MB_LEFT != 0;
            wait_for(&DOWN, round);
            mouse_up_for_test(MB_LEFT);
            let polls = [raced, polled_mouse_buttons(true) & MB_LEFT != 0, polled_mouse_buttons(true) & MB_LEFT != 0];
            if polls != [true, false, false] && polls != [false, true, false] {
                wrong.push((round, polls));
            }
        }
        window.join().unwrap();
        MOUSE_BUTTONS.store(saved, Ordering::Relaxed);
        assert!(wrong.is_empty(), "{} of {ROUNDS} rounds, first {:?}", wrong.len(), wrong.first());
    }


    #[test]
    fn lmb_melee_only_on_foot_unarmed_and_when_on() {
        let run = |on_foot, wheel, mb, enabled, unarmed| {
            let mut b = 0;
            apply_lmb_melee(on_foot, wheel, mb, enabled, unarmed, &mut b);
            b & X != 0
        };
        assert!(run(true, false, MB_LEFT, true, Some(true)));
        assert!(!run(true, false, MB_LEFT, false, Some(true)));
        assert!(!run(true, false, MB_LEFT, true, Some(false)));
        assert!(!run(true, false, MB_LEFT, true, None));
        assert!(!run(false, false, MB_LEFT, true, Some(true)));
        assert!(!run(true, true, MB_LEFT, true, Some(true)));
        assert!(!run(true, false, MB_RIGHT, true, Some(true)));
    }

    #[test]
    fn reset_text_leaves_walk_to_the_environment() {
        assert!(!parse_ini_text(&default_controls_ini_text(false)).contains_key("walk"));
    }

    #[test]
    fn modifier_vks_match_left_and_right_host_keys() {
        // Host reports VK_LSHIFT (0xA0), VK_RCONTROL (0xA3), VK_LMENU (0xA4)
        let keys = [ks(0xA0), ks(0xA3), ks(0xA4)];
        assert!(key_held(&keys, 0x10), "generic SHIFT must match VK_LSHIFT");
        assert!(key_held(&keys, 0xA0), "explicit LSHIFT must match VK_LSHIFT");
        assert!(!key_held(&keys, 0xA1), "explicit RSHIFT must not match VK_LSHIFT");
        assert!(key_held(&keys, 0x11), "generic CTRL must match VK_RCONTROL");
        assert!(key_held(&keys, 0x12), "generic ALT must match VK_LMENU");
    }

    fn default_bindings() -> Bindings {
        Bindings {
            buttons: vec![
                (0x1B, MENU),
                (b'V', VIEW),
                (0x10, A),
                (0x0D, A),
                (0x20, X),
                (b'R', B),
                (0x08, B),
                (b'F', Y),
                (b'E', RIGHT),
                (0x27, RIGHT),
                (0x09, LEFT_SHOULDER),
                (b'Q', RIGHT_SHOULDER),
                (0x11, LEFT_STICK),
                (b'C', RIGHT_STICK),
            ],
            focus_vks: vec![0x14],
            left_trigger_vk: b'Z',
            right_trigger_vk: b'X',
            move_up: vec![b'W'],
            move_down: vec![b'S'],
            move_left: vec![b'A'],
            move_right: vec![b'D'],
            handbrake_vk: 0x20,
            right_stick_mouse_vk: 0x12,
            right_stick_up: vec![b'I'],
            right_stick_down: vec![b'K'],
            right_stick_left: vec![b'J'],
            right_stick_right: vec![b'L'],
            walk_vks: Vec::new(),
            soft_trigger_vks: Vec::new(),
            horn_vks: Vec::new(),
            radio_vks: Vec::new(),
            headlights_vks: Vec::new(),
            pad_layout: PadLayout::Classic,
            left_drag_vks: Vec::new(),
            right_drag_vks: Vec::new(),
            flight: FlightBinds::default(),
        }
    }

    fn keys_of(
        bound: &[(larp_core::pad::PadControl, Vec<u8>)],
        control: larp_core::pad::PadControl,
    ) -> Vec<u8> {
        bound
            .iter()
            .find(|(c, _)| *c == control)
            .map(|(_, keys)| keys.clone())
            .unwrap_or_default()
    }

    #[test]
    fn prompts_get_the_keys_that_drive_each_control() {
        use larp_core::pad::PadControl as C;
        let bound = bound_keys_of(&default_bindings());
        // Issue #62: the prompts named the stand-in pad's keys (Y, X, C, F, ...)
        // while mouse & keyboard reads these.
        assert_eq!(keys_of(&bound, C::Y), vec![b'F']);
        assert_eq!(keys_of(&bound, C::X), vec![0x20]);
        assert_eq!(keys_of(&bound, C::A), vec![0x10, 0x0D]);
        assert_eq!(keys_of(&bound, C::Right), vec![b'E', 0x27]);
        assert_eq!(keys_of(&bound, C::LeftStick), vec![0x11]);
        assert_eq!(keys_of(&bound, C::RightStick), vec![b'C', 0x04]);
        assert_eq!(keys_of(&bound, C::LeftShoulder), vec![0x09, 0x05]);
        assert_eq!(keys_of(&bound, C::RightTrigger), vec![0x01, b'X']);
        assert_eq!(keys_of(&bound, C::LeftTrigger), vec![0x02, b'Z']);
        assert_eq!(keys_of(&bound, C::LeftStickUp), vec![b'W']);
        assert_eq!(keys_of(&bound, C::RightStickUp), vec![b'I']);
        assert_eq!(keys_of(&bound, C::RightStickDown), vec![b'K']);
        assert_eq!(keys_of(&bound, C::RightStickLeft), vec![b'J']);
        assert_eq!(keys_of(&bound, C::RightStickRight), vec![b'L']);
    }

    #[test]
    fn a_key_bound_twice_to_one_control_is_listed_once() {
        use larp_core::pad::PadControl as C;
        let mut cfg = default_bindings();
        cfg.buttons.push((b'F', Y));
        cfg.right_trigger_vk = 0x01;
        let bound = bound_keys_of(&cfg);
        assert_eq!(keys_of(&bound, C::Y), vec![b'F']);
        assert_eq!(keys_of(&bound, C::RightTrigger), vec![0x01]);
    }

    #[test]
    fn parse_vk_supports_extended_keys() {
        assert_eq!(parse_vk("SHIFT"), Some(0x10));
        assert_eq!(parse_vk("LSHIFT"), Some(0xA0));
        assert_eq!(parse_vk("RCTRL"), Some(0xA3));
        assert_eq!(parse_vk("F5"), Some(0x74));
        assert_eq!(parse_vk("NUM0"), Some(0x60));
        assert_eq!(parse_vk("0x45"), Some(0x45));
    }

    #[test]
    fn a_punctuation_key_shows_the_character_its_layout_prints() {
        // German layout (MapVirtualKeyW's characters on Windows 11, 0x0407).
        for (vk, layout, shown) in [
            (0xC0, 'ö', "Ö"),
            (0xBA, 'ü', "Ü"),
            (0xDE, 'ä', "Ä"),
            (0xDB, 'ß', "ß"),
            (0xBF, '#', "#"),
            (0xBB, '+', "+"),
            (0xDC, '^', "^"),
            (0xDD, '´', "´"),
            (0xE2, '<', "<"),
        ] {
            assert_eq!(key_label(vk, Some(layout)), shown, "{vk:#x}");
        }
    }

    #[test]
    fn a_key_keeps_its_name_where_the_layout_agrees_or_says_nothing() {
        // US layout: the names describe these characters.
        assert_eq!(key_label(0xC0, Some('`')), "Grave");
        assert_eq!(key_label(0xBA, Some(';')), "Semicolon");
        // Same character on the German layout.
        assert_eq!(key_label(0xBC, Some(',')), "Comma");
        // No character (no layout, or not Windows).
        assert_eq!(key_label(0xC0, None), "Grave");
        assert_eq!(key_label(0xE2, None), "0xE2");
        // Not a punctuation key: letters, F keys and the mouse keep their names.
        assert_eq!(key_label(b'Z', Some('Y')), "Z");
        assert_eq!(key_label(0x70, Some('x')), "F1");
        assert_eq!(key_label(0x05, Some('x')), "Mouse4");
        // A blank or control character is no label.
        assert_eq!(key_label(0xC0, Some(' ')), "Grave");
        assert_eq!(key_label(0xC0, Some('\u{8}')), "Grave");
    }

    /// The F10 menu and the rebind note name a key by its cap, but the settings export and
    /// controls.ini keep the US name: an export is read on other machines and layouts, and its
    /// import (`clean_binding`) only knows those names. `walk` has no line in this controls.ini,
    /// so its keys come from `LARP_WALK_KEY` and must follow the same split. The store is
    /// process-wide, so the case runs in its own process with its own controls.ini.
    #[test]
    fn the_export_keeps_key_names_while_the_menu_shows_the_layout() {
        const CASE: &str = "LARP_TEST_LAYOUT_LABELS_CASE";
        if std::env::var_os(CASE).is_some() {
            fn german(vk: u8) -> Option<char> {
                match vk {
                    0xBA => Some('ü'),
                    0xC0 => Some('ö'),
                    0xBF => Some('#'),
                    _ => None,
                }
            }
            let ini = PathBuf::from(std::env::var_os("LARP_CONTROLS_INI").unwrap());
            assert!(ini.starts_with(std::env::temp_dir()));
            assert_eq!(controls_path(), ini);
            TEST_LAYOUT.with(|layout| layout.set(Some(german)));

            // The menu shows the keys' German characters; the export keeps the
            // names another machine reads as the same keys.
            assert_eq!(format_binding("move_up"), "Ö, #");
            let exported = binding_text("move_up");
            assert_eq!(exported.as_deref(), Some("Grave, Slash"));
            assert_eq!(clean_binding(exported.as_deref().unwrap()).as_deref(), Some("Grave, Slash"));

            assert_eq!(format_binding("walk"), "Ü");
            let walk = binding_text("walk");
            assert_eq!(walk.as_deref(), Some("Semicolon"));
            assert_eq!(clean_binding(walk.as_deref().unwrap()).as_deref(), Some("Semicolon"));

            let (name, saved) = rebind_control("move_up", 0xBA).unwrap();
            assert_eq!(name, "Semicolon");
            assert_eq!(shown_key(&name), "Ü");
            assert_eq!(format_binding("move_up"), "Ü");
            assert_eq!(binding_text("move_up").as_deref(), Some("Semicolon"));
            let text = std::fs::read_to_string(saved).unwrap();
            assert_eq!(parse_ini_text(&text).get("move_up").map(String::as_str), Some("Semicolon"));
            return;
        }

        let dir = std::env::temp_dir().join(format!("larp-layout-labels-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let ini = dir.join("controls.ini");
        std::fs::write(&ini, "move_up = Grave, Slash\n").unwrap();
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", std::thread::current().name().unwrap(), "--nocapture"])
            .env("LARP_CONTROLS_INI", &ini)
            .env("LARP_WALK_KEY", "Semicolon")
            .env(CASE, "1")
            .output()
            .unwrap();
        std::fs::remove_dir_all(&dir).unwrap();
        let stdout = String::from_utf8_lossy(&output.stdout);
        assert!(
            output.status.success() && stdout.contains("1 passed;"),
            "{stdout}{}",
            String::from_utf8_lossy(&output.stderr)
        );
    }

    #[test]
    fn a_shown_key_name_falls_back_to_the_text_it_was_given() {
        assert_eq!(shown_key("F5"), "F5");
        assert_eq!(shown_key("not a key"), "not a key");
    }

    #[test]
    fn vk_name_round_trips_with_parse_vk() {
        for vk in [
            b'W', b'E', b'0', b'9', 0x20, 0x10, 0x11, 0x12, 0x09, 0x0D, 0x1B, 0x08, 0x25, 0x26,
            0x27, 0x28, 0x14, 0x2D, 0x2E, 0x24, 0x23, 0x21, 0x22, 0x70, 0x7B, 0x60, 0x69, 0x6A, 0x6B, 0x6D, 0x6E, 0x6F, 0xBD,
            0xBB, 0xBC, 0xBE, 0xBF, 0xBA, 0xDB, 0xDD, 0xDC, 0xC0, 0xDE,
        ] {
            let name = vk_name(vk);
            assert_eq!(parse_vk(&name), Some(vk), "round-trip failed for {vk:#x} ({name})");
        }
    }

    #[test]
    fn action_edits_keep_controller_mapping_and_replace_aliases() {
        let mut text = "rt = Mouse1\naction_51 = Z\ninput_move_lr = D, -A\n".to_owned();
        let mut entries = parse_ini_text(&text);
        edit_action_values(&mut entries, &mut text, &[(51, "Mouse2".into()), (65, "D, -J".into())]);
        assert_eq!(entries.get("rt").map(String::as_str), Some("Mouse1"));
        assert_eq!(entries.get("input_attack").map(String::as_str), Some("Mouse2"));
        assert!(!entries.contains_key("action_51"));
        assert_eq!(entries.get("input_move_lr").map(String::as_str), Some("D, -J"));
        assert_eq!(parse_ini_text(&text), entries);
        assert_eq!(build_bindings(&entries).right_trigger_vk, 0x01);
        let direct = build_action_bindings(&entries).unwrap();
        assert_eq!(direct.iter().find(|binding| binding.name == "input_attack").unwrap().sources,
            super::super::actions::parse_sources("Mouse2").unwrap());
    }

    #[test]
    fn first_controls_save_creates_a_missing_file_and_preserves_an_unread_file() {
        let dir = std::env::temp_dir().join(format!("larp-controls-first-save-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("controls.ini");
        let stale = dir.join(format!("controls.ini.{}.0.new", std::process::id()));
        std::fs::write(&stale, "interrupted save").unwrap();
        save_atomic(&path, "jump = E", false).unwrap();
        assert_eq!(std::fs::read_to_string(&stale).unwrap(), "interrupted save");
        // Another writer won after our complete first save was staged.
        let other = dir.join("other.new");
        std::fs::write(&other, "invert_y = 1").unwrap();
        assert!(publish_new(&other, &path).is_err());
        assert!(save_atomic(&path, "invert_y = 1", false).is_err());
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "jump = E");
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn editing_controls_keeps_the_utf8_bom_and_updates_the_first_key_once() {
        let raw = "\u{FEFF}invert_y = off\r\njump = E\r\ninvert_y = on\r\n";
        let edited = upsert_ini_key(raw, "invert_y", &[], "0");
        assert_eq!(edited, "\u{FEFF}invert_y = 0\r\njump = E\r\n");
        assert_eq!(remove_ini_keys(&edited, &["jump"]), "\u{FEFF}invert_y = 0\r\n");
    }

    #[test]
    fn editing_a_later_key_keeps_one_utf8_bom_on_the_first_line() {
        let raw = "\u{FEFF}jump = E\r\ninvert_y = off\r\n";
        let edited = upsert_ini_key(raw, "invert_y", &[], "1");
        assert_eq!(edited, "\u{FEFF}jump = E\r\ninvert_y = 1\r\n");
        assert_eq!(remove_ini_keys(&edited, &["invert_y"]), "\u{FEFF}jump = E\r\n");
    }

    #[test]
    fn upsert_ini_key_preserves_comments_and_deduplicates_aliases() {
        let raw = "# User comment\n[Controls]\na = Shift\nsensitivity = 1.5\njump = Space\n";
        let updated = upsert_ini_key(raw, "sprint", &["a"], "Ctrl");
        assert!(updated.contains("# User comment"));
        assert!(updated.contains("[Controls]"));
        assert!(updated.contains("sprint = Ctrl"));
        assert!(!updated.contains("a = Shift"));
        assert!(updated.contains("sensitivity = 1.5"));
        let parsed = parse_ini_text(&updated);
        assert_eq!(parsed.get("sprint").map(String::as_str), Some("Ctrl"));
        assert!(!parsed.contains_key("a"));
    }

    #[test]
    fn unbound_value_clears_control_binding() {
        let map = parse_ini_text("jump = none\nsprint = unbound\nshoot_key = none\n");
        let b = build_bindings(&map);
        assert!(!b.buttons.iter().any(|&(_, bit)| bit == X));
        assert!(!b.buttons.iter().any(|&(vk, bit)| bit == A && vk == 0x10));
        assert_eq!(b.right_trigger_vk, 0);
    }

    #[test]
    fn focus_presses_ls_and_rs_and_mouse4_override_suppresses_default_lb() {
        // Default: CapsLock presses LS + RS, while Mouse4 keeps default LB.
        let def = build_bindings(&HashMap::new());
        assert_eq!(eval_buttons(&def, &[ks(0x14)], 0, Seat::None, false, false), LEFT_STICK | RIGHT_STICK);
        assert_eq!(eval_buttons(&def, &[], MB_X1, Seat::None, false, false), LEFT_SHOULDER);

        // Rebound to Mouse4: Mouse4 presses LS + RS only (does not also trigger LB).
        let map = parse_ini_text("focus = Mouse4\n");
        let b = build_bindings(&map);
        assert_eq!(
            eval_buttons(&b, &[], MB_X1, Seat::None, false, false),
            LEFT_STICK | RIGHT_STICK
        );
        assert_eq!(eval_buttons(&b, &[], MB_X2, Seat::None, false, false), RIGHT_SHOULDER);
        assert_eq!(parse_vk("Mouse4"), Some(0x05));
        assert_eq!(parse_vk("Mouse5"), Some(0x06));
        assert_eq!(vk_name(0x05), "Mouse4");
        assert_eq!(vk_name(0x06), "Mouse5");
    }

    #[test]
    fn example_controls_ini_leaves_the_variables_their_options() {
        // A line in controls.ini wins over its variable (`store`), and the
        // Keyboard + Mouse launchers set LARP_KEYBOARD_DRIVING=1 and
        // LARP_VEHICLE_AUTO_CENTER=0: a copy of the example must not undo them.
        let example = parse_ini_text(include_str!("../../../../../docs/controls.example.ini"));
        for key in ["sensitivity", "mouse_sensitivity", "invert_y", "wheel_invert", "vehicle_auto_center", "keyboard_driving"] {
            assert_eq!(example.get(key), None, "{key}");
        }
    }

    #[test]
    fn melee_alias_and_mouse_button_trigger_binds() {
        assert_eq!(parse_vk("Mouse1"), Some(0x01));
        assert_eq!(parse_vk("LMB"), Some(0x01));
        assert_eq!(parse_vk("Mouse2"), Some(0x02));
        assert_eq!(vk_name(0x01), "Mouse1");
        assert_eq!(vk_name(0x02), "Mouse2");
        // `melee = Mouse4`: Mouse4 presses X (melee), not the LB fallback.
        let map = parse_ini_text("melee = Mouse4\n");
        let b = build_bindings(&map);
        assert_eq!(eval_buttons(&b, &[], MB_X1, Seat::None, false, false), X);
        // `rt = Mouse4`: Mouse4 is claimed by the trigger, no LB fallback.
        let map = parse_ini_text("rt = Mouse4\n");
        let b = build_bindings(&map);
        assert_eq!(b.right_trigger_vk, 0x05);
        assert_eq!(eval_buttons(&b, &[], MB_X1, Seat::None, false, false), 0);
        // `right_stick_left = Mouse4`: Mouse4 moves the right stick only, and
        // no longer also presses the LB fallback (the weapon wheel).
        let b = build_bindings(&parse_ini_text("right_stick_left = Mouse4\n"));
        assert_eq!(eval_buttons(&b, &[], MB_X1, Seat::None, false, false), 0);
        assert_eq!(eval_buttons(&b, &[], MB_X2, Seat::None, false, false), RIGHT_SHOULDER);
        // The prompts agree: Mouse4 shows on the right-stick row, not on LB.
        use larp_core::pad::PadControl as C;
        let bound = bound_keys_of(&b);
        assert!(!keys_of(&bound, C::LeftShoulder).contains(&0x05));
        assert_eq!(keys_of(&bound, C::RightStickLeft), vec![0x05]);
        assert!(keys_of(&bound, C::RightShoulder).contains(&0x06));
        // `rt = Mouse4`: the trigger claims Mouse4, so the LB prompt drops it too.
        let b = build_bindings(&parse_ini_text("rt = Mouse4\n"));
        assert!(!keys_of(&bound_keys_of(&b), C::LeftShoulder).contains(&0x05));
    }

    #[test]
    fn melee_adds_a_key_for_x_beside_jump() {
        let mouse4 = |b: &Bindings| eval_buttons(b, &[], MB_X1, Seat::None, false, false);
        let space = |b: &Bindings| eval_buttons(b, &[ks(0x20)], 0, Seat::None, false, false);
        // An explicit X binding and a separate melee binding both emit X.
        let b = build_bindings(&parse_ini_text("jump = SPACE\nmelee = Mouse4\n"));
        assert_eq!(mouse4(&b), X, "Mouse4 presses X, not LB");
        assert_eq!(space(&b), X, "Space still jumps");
        // Melee alone keeps jump's default key.
        let b = build_bindings(&parse_ini_text("melee = Mouse4\n"));
        assert_eq!(space(&b), X, "Space still jumps");
        // Each is cleared on its own.
        let b = build_bindings(&parse_ini_text("jump = none\nmelee = Mouse4\n"));
        assert_eq!(mouse4(&b), X);
        assert_eq!(space(&b), 0);
        let b = build_bindings(&parse_ini_text("jump = SPACE\nmelee = none\n"));
        assert_eq!(space(&b), X);
    }

    #[test]
    fn driving_space_maps_to_a_handbrake_without_on_foot_binding() {
        let cfg = default_bindings();
        let buttons = eval_buttons(&cfg, &[ks(0x20)], 0, Seat::Driver, false, false);
        assert_ne!(buttons & A, 0, "Space should press A handbrake while driving");
        assert_eq!(buttons & X, 0, "Space must not also trigger on-foot X binding");
    }

    #[test]
    fn driving_rmb_does_not_strobe_lb_while_lmb_fires_rb() {
        let cfg = default_bindings();
        let (mut buttons, mut lt, mut rt, mut ly) = (0u32, 1.0, 0.0, 0.0);
        apply_driving_overrides(&cfg, &[], MB_RIGHT, false, false, &mut buttons, &mut lt, &mut rt, &mut ly);
        assert_eq!(buttons & LEFT_SHOULDER, 0, "RMB must not press LB while driving");
        assert_eq!(lt, 0.0, "RMB must not apply brake trigger in keyboard driving");

        apply_driving_overrides(&cfg, &[], MB_LEFT, false, false, &mut buttons, &mut lt, &mut rt, &mut ly);
        assert_ne!(buttons & RIGHT_SHOULDER, 0, "LMB should press RB while driving");

        let mut wheel_buttons = 0u32;
        apply_driving_overrides(&cfg, &[], MB_LEFT, true, false, &mut wheel_buttons, &mut lt, &mut rt, &mut ly);
        assert_eq!(
            wheel_buttons & RIGHT_SHOULDER,
            0,
            "LMB must not press RB while the radial wheel is open"
        );

        // In Cinematic Camera, RMB / LMB stay LT / RT for Auto Drive speed controls.
        let (mut cin_buttons, mut cin_lt, mut cin_rt, mut cin_ly) = (0u32, 1.0, 1.0, 0.0);
        apply_driving_overrides(&cfg, &[], MB_LEFT | MB_RIGHT, false, true, &mut cin_buttons, &mut cin_lt, &mut cin_rt, &mut cin_ly);
        assert_eq!((cin_buttons, cin_lt, cin_rt), (0, 1.0, 1.0));
    }

    #[test]
    fn driving_radial_wheel_keeps_mouse_triggers_without_ws_latching() {
        let cfg = default_bindings();

        // While driving with the radial wheel open, on-foot mouse triggers
        // (RMB -> LT, LMB -> RT) stay intact for cycling items in a slot,
        // and LMB must not fire RB.
        let (mut buttons, mut lt, mut rt, mut ly) = (0u32, 1.0, 0.0, 0.0);
        apply_driving_overrides(
            &cfg,
            &[],
            MB_RIGHT,
            true,
            false,
            &mut buttons,
            &mut lt,
            &mut rt,
            &mut ly,
        );
        assert_eq!((buttons, lt, rt), (0, 1.0, 0.0));

        let (mut buttons, mut lt, mut rt, mut ly) = (0u32, 0.0, 1.0, 0.0);
        apply_driving_overrides(
            &cfg,
            &[],
            MB_LEFT,
            true,
            false,
            &mut buttons,
            &mut lt,
            &mut rt,
            &mut ly,
        );
        assert_eq!((buttons, lt, rt), (0, 0.0, 1.0));

        // Holding W / S while the radial wheel is open must not latch RT / LT
        // (which would otherwise block fresh LMB / RMB clicks or cycle items).
        let ws = [ks(b'W'), ks(b'S')];
        for cinematic in [false, true] {
            let (mut buttons, mut lt, mut rt, mut ly) = (0u32, 0.0, 0.0, 0.0);
            apply_driving_overrides(
                &cfg,
                &ws,
                0,
                true,
                cinematic,
                &mut buttons,
                &mut lt,
                &mut rt,
                &mut ly,
            );
            assert_eq!(
                (buttons, lt, rt),
                (0, 0.0, 0.0),
                "W/S must not drive LT/RT while radial wheel is open (cinematic={cinematic})"
            );
        }
    }

    #[test]
    fn driving_preserves_gas_brake_and_motorcycle_lean() {
        let cfg = default_bindings();
        let keys = [ks(b'W'), ks(0xA0)];
        let mut buttons = eval_buttons(&cfg, &keys, 0, Seat::Driver, false, false);
        let (mut lt, mut rt, mut ly) = (0.0, 0.0, 0.0);
        apply_driving_overrides(&cfg, &keys, 0, false, false, &mut buttons, &mut lt, &mut rt, &mut ly);
        assert_eq!((lt, rt, ly), (0.0, 1.0, 1.0));
        assert_eq!(buttons & A, 0, "Shift lean should suppress on-foot A binding");
    }

    #[test]
    fn driving_handbrake_sends_a_normally_and_yields_to_x_in_cinematic_mode() {
        let mut cfg = default_bindings();
        cfg.buttons.push((b'G', X));
        let space = [ks(0x20)];
        // On foot: Space remains X.
        assert_eq!(eval_buttons(&cfg, &space, 0, Seat::None, false, false), X);
        // Normal driving: Space becomes A (Handbrake) and suppresses X.
        assert_eq!(eval_buttons(&cfg, &space, 0, Seat::Driver, false, false), A);
        // Normal driving with secondary X key held simultaneously: keeps both A and X.
        let space_and_g = [ks(0x20), ks(b'G')];
        assert_eq!(eval_buttons(&cfg, &space_and_g, 0, Seat::Driver, false, false), A | X);
        // Cinematic camera in vehicle: Space yields back to X (Enable Auto Drive).
        assert_eq!(eval_buttons(&cfg, &space, 0, Seat::Driver, true, false), X);
        // Boats keep Space as X (boat-to-boat jump), never remapping to A handbrake.
        assert_eq!(eval_buttons(&cfg, &space, 0, Seat::BoatDriver, false, false), X);
        // Mouse4 bound to handbrake: stays LB on foot, pulls pure handbrake (A) while driving.
        let mut mb_cfg = default_bindings();
        mb_cfg.handbrake_vk = 0x05;
        assert_eq!(eval_buttons(&mb_cfg, &[], MB_X1, Seat::None, false, false), LEFT_SHOULDER);
        assert_eq!(eval_buttons(&mb_cfg, &[], MB_X1, Seat::Driver, false, false), A);
        assert_eq!(
            eval_buttons(&mb_cfg, &[], MB_X1, Seat::BoatDriver, false, false),
            LEFT_SHOULDER
        );
    }

    /// Space through the routing boundary (`driving_seat` then `eval_buttons`):
    /// on foot it jumps (X), on a boat it still jumps (X), in a car it is the
    /// handbrake (A) with keyboard driving on and the jump (X) with it off; an
    /// aircraft seat keeps on-foot bindings here.
    #[test]
    fn space_routes_by_seat_and_keyboard_driving() {
        let mut cfg = default_bindings();
        cfg.buttons.push((0x20, X));
        let space = [ks(0x20)];
        let press = |kbd: bool, seat: Seat| {
            eval_buttons(&cfg, &space, 0, driving_seat(kbd, seat), false, false)
        };
        for kbd in [true, false] {
            assert_eq!(press(kbd, Seat::None), X, "on foot, keyboard_driving={kbd}");
            assert_eq!(press(kbd, Seat::BoatDriver), X, "boat, keyboard_driving={kbd}");
            assert_eq!(press(kbd, Seat::AircraftPilot), X, "aircraft, keyboard_driving={kbd}");
        }
        assert_eq!(press(true, Seat::Driver), A);
        assert_eq!(press(false, Seat::Driver), X);
        assert_eq!(driving_seat(true, Seat::BoatDriver), Seat::BoatDriver);
        assert_eq!(driving_seat(false, Seat::BoatDriver), Seat::None);
    }

    #[test]
    fn auto_center_mode_parses_all_aliases_and_normalizes_right_stick() {
        assert_eq!(AutoCenterMode::parse("auto"), Some(AutoCenterMode::Auto));
        assert_eq!(AutoCenterMode::parse("pc"), Some(AutoCenterMode::Auto));
        assert_eq!(AutoCenterMode::parse("0"), Some(AutoCenterMode::Off));
        assert_eq!(AutoCenterMode::parse("off"), Some(AutoCenterMode::Off));
        assert_eq!(AutoCenterMode::parse("1"), Some(AutoCenterMode::On));
        assert_eq!(AutoCenterMode::parse("true"), Some(AutoCenterMode::On));
        assert_eq!(AutoCenterMode::parse("invalid"), None);

        assert_eq!(normalize_unit_circle(1.0, 0.0), (1.0, 0.0));

        let defaults = build_bindings(&HashMap::new());
        assert_eq!(keyboard_right_stick(&defaults, &[ks(b'I')], 0, false), (0.0, 1.0));
        assert_eq!(keyboard_right_stick(&defaults, &[ks(b'K')], 0, false), (0.0, -1.0));
        assert_eq!(keyboard_right_stick(&defaults, &[ks(b'J')], 0, false), (-1.0, 0.0));
        assert_eq!(keyboard_right_stick(&defaults, &[ks(b'L')], 0, false), (1.0, 0.0));
        let (x, y) = keyboard_right_stick(&defaults, &[ks(b'I'), ks(b'L')], 0, false);
        assert!((x.hypot(y) - 1.0).abs() < 1e-5);

        let custom = build_bindings(&parse_ini_text(
            "right_stick_up = U\nright_stick_down = N\nright_stick_left = H\nright_stick_right = K\n",
        ));
        assert_eq!(keyboard_right_stick(&custom, &[ks(b'U')], 0, false), (0.0, 1.0));
        assert_eq!(keyboard_right_stick(&custom, &[ks(b'K')], 0, false), (1.0, 0.0));

        // A mouse button bound to a direction moves the stick like a key.
        let mouse = build_bindings(&parse_ini_text("right_stick_left = Mouse4\n"));
        assert_eq!(keyboard_right_stick(&mouse, &[], MB_X1, false), (-1.0, 0.0));
        assert_eq!(keyboard_right_stick(&mouse, &[], 0, false), (0.0, 0.0));
        let (dx, dy) = normalize_unit_circle(1.0, 1.0);
        assert!((dx.hypot(dy) - 1.0).abs() < 1e-5);
    }

    #[test]
    fn modern_default_binds_no_flight_or_drag_keys() {
        let b = build_bindings(&HashMap::new());
        assert!(!b.flight.any());
        assert!(b.left_drag_vks.is_empty() && b.right_drag_vks.is_empty());
        // An explicitly selected Modern PC profile can omit its bindings.
        assert_eq!(infer_profile(&parse_ini_text("profile = modern\n")), Profile::Modern);
        let mut modern = HashMap::new();
        modern.insert("profile".to_owned(), "modern".to_owned());
        assert_eq!(with_preset_additions(&modern, Profile::Modern), modern);
    }

    #[test]
    fn classic_preset_flies_with_letter_keys_and_the_numpad() {
        let b = build_bindings(&preset_entries(Profile::Classic));
        let f = &b.flight;
        assert_eq!(f.throttle_up, vec![b'W', 0x6B]);
        assert_eq!(f.throttle_down, vec![b'S', 0x6D]);
        assert_eq!(f.yaw_left, vec![b'A', 0x67]);
        assert_eq!(f.yaw_right, vec![b'D', 0x69]);
        assert_eq!(f.pitch_down, vec![0x68, b'I']);
        assert_eq!(f.pitch_up, vec![0x65, b'K']);
        assert_eq!(f.roll_left, vec![0x64, b'J']);
        assert_eq!(f.roll_right, vec![0x66, b'L']);
        assert_eq!(f.fire, vec![0x20, 0x60]);
        assert_eq!(f.gear, vec![b'G']);
        // No key does two flight actions.
        let all: Vec<u8> = f.all().collect();
        let mut unique = all.clone();
        unique.sort_unstable();
        unique.dedup();
        assert_eq!(all.len(), unique.len(), "a key is bound to two flight actions: {all:?}");
        assert_eq!(b.left_drag_vks, vec![0x05]);
        assert_eq!(b.right_drag_vks, vec![b'R', 0x06]);
        for k in PRESET_ADDITIONS {
            assert!(CLASSIC_PRESET.iter().any(|&(n, _)| n == *k), "{k} is not in the preset");
            assert!(CONTROLS.iter().any(|m| m.key == *k && m.default_text == "none"), "{k}: unbound by default");
        }
    }

    #[test]
    fn a_classic_file_from_before_preset_additions_stays_classic_and_takes_them() {
        // The user's file: profile = classic with the layout as it shipped.
        let mut old = preset_entries(Profile::Classic);
        for k in PRESET_ADDITIONS {
            old.remove(*k);
        }
        old.insert("profile".to_owned(), "classic".to_owned());
        assert_eq!(infer_profile(&old), Profile::Classic);
        let filled = with_preset_additions(&old, Profile::Classic);
        assert_eq!(filled.get("flight_pitch_down").map(String::as_str), Some("NUM8, I"));
        assert_eq!(filled.get("left_stick_drag").map(String::as_str), Some("MOUSE4"));
        assert_eq!(filled.get("radio_wheel").map(String::as_str), Some("Q"));
        assert_eq!(filled.get("headlights").map(String::as_str), Some("H"));
        let bindings = build_bindings(&filled);
        assert_eq!(bindings.radio_vks, vec![b'Q']);
        assert_eq!(bindings.headlights_vks, vec![b'H']);
        // Without the profile line, the old exact layout is Classic PC too.
        old.remove("profile");
        assert_eq!(infer_profile(&old), Profile::Classic);
        // An edited old binding is still Custom; additions are not forced on Custom.
        old.insert("jump".to_owned(), "J".to_owned());
        assert_eq!(infer_profile(&old), Profile::Custom);
        assert!(!build_bindings(&with_preset_additions(&old, Profile::Custom)).flight.any());
        // A flight key the user cleared is respected (not refilled): Custom.
        let mut cleared = preset_entries(Profile::Classic);
        cleared.insert("profile".to_owned(), "classic".to_owned());
        cleared.insert("flight_pitch_down".to_owned(), "none".to_owned());
        assert_eq!(infer_profile(&cleared), Profile::Custom);
    }

    #[test]
    fn stock_classic_preset_additions_upgrade_and_custom_bindings_stay() {
        let mut stock = preset_entries(Profile::Classic);
        stock.remove("radio_wheel");
        stock.remove("headlights");
        for &(key, value) in PREVIOUS_CLASSIC_FLIGHT {
            stock.insert(key.into(), value.into());
        }
        stock.insert("profile".into(), "classic".into());

        let load = |entries: &mut HashMap<String, String>| {
            let mut text = entries.iter().map(|(key, value)| format!("{key} = {value}\n")).collect();
            load_profile(&mut text, entries)
        };
        let mut custom = stock.clone();
        custom.insert("flight_pitch_up".into(), "T".into());
        assert_eq!(load(&mut custom), Profile::Custom);
        assert_eq!(build_bindings(&custom).flight.pitch_up, vec![b'T']);
        assert!(!custom.contains_key("radio_wheel"));
        assert!(!custom.contains_key("headlights"));

        let mut compact = stock.clone();
        compact.remove("flight_pitch_up");
        compact.insert("flightpitchup".into(), "T".into());
        assert_eq!(load(&mut compact), Profile::Custom);
        assert_eq!(build_bindings(&compact).flight.pitch_up, vec![b'T']);

        let mut older = stock.clone();
        older.insert("right_stick_drag".into(), "MOUSE5".into());
        assert_eq!(load(&mut older), Profile::Classic);
        assert_eq!(build_bindings(&older), build_bindings(&preset_entries(Profile::Classic)));

        assert_eq!(load(&mut stock), Profile::Classic);
        assert_eq!(stock.get("radio_wheel").map(String::as_str), Some("Q"));
        assert_eq!(stock.get("headlights").map(String::as_str), Some("H"));
        assert_eq!(build_bindings(&stock), build_bindings(&preset_entries(Profile::Classic)));
    }

    #[test]
    fn switching_to_modern_removes_flight_and_drag_keys() {
        let mut text = "sensitivity = 2.0\nflight_pitch_down = NUM8\nleft_stick_drag = MOUSE4\nprofile = classic\n".to_owned();
        let mut entries = parse_ini_text(&text);
        apply_profile_to(&mut text, &mut entries, Profile::Modern);
        let parsed = parse_ini_text(&text);
        assert!(!parsed.contains_key("flight_pitch_down"));
        assert!(!parsed.contains_key("left_stick_drag"));
        assert_eq!(parsed.get("sensitivity").map(String::as_str), Some("2.0"));
        apply_profile_to(&mut text, &mut entries, Profile::Classic);
        let parsed = parse_ini_text(&text);
        assert_eq!(parsed.get("flight_roll_right").map(String::as_str), Some("NUM6, L"));
        assert_eq!(infer_profile(&parsed), Profile::Classic);
    }

    fn fly(b: &Bindings, keys: &[KeyState], mb: u32) -> (u32, f32, f32, f32, f32) {
        let mut buttons = eval_flight_buttons(b, keys, mb, true);
        let (mut lt, mut rt) = (0.0, 0.0);
        let mut lx = 0.0;
        let mut ly = 0.0;
        apply_flight_overrides(b, keys, mb, &mut buttons, &mut lt, &mut rt, &mut lx, &mut ly);
        (buttons, lt, rt, lx, ly)
    }

    #[test]
    fn pilot_seat_keys_map_to_console_pad_flight_controls() {
        let b = build_bindings(&preset_entries(Profile::Classic));
        // Pitch and roll stay independent of throttle.
        for vk in [0x68, b'I'] {
            assert_eq!(fly(&b, &[ks(vk)], 0), (0, 0.0, 0.0, 0.0, 1.0));
        }
        for vk in [0x65, b'K'] {
            assert_eq!(fly(&b, &[ks(vk)], 0), (0, 0.0, 0.0, 0.0, -1.0));
        }
        for vk in [0x64, b'J'] {
            assert_eq!(fly(&b, &[ks(vk)], 0), (0, 0.0, 0.0, -1.0, 0.0));
        }
        for vk in [0x66, b'L'] {
            assert_eq!(fly(&b, &[ks(vk)], 0), (0, 0.0, 0.0, 1.0, 0.0));
        }
        // Yaw sends the game's rudder buttons with the left stick centered.
        for vk in [b'A', 0x67] {
            assert_eq!(fly(&b, &[ks(vk)], 0), (X, 0.0, 0.0, 0.0, 0.0));
        }
        for vk in [b'D', 0x69] {
            assert_eq!(fly(&b, &[ks(vk)], 0), (B, 0.0, 0.0, 0.0, 0.0));
        }
        for vk in [b'W', 0x6B] {
            assert_eq!(fly(&b, &[ks(vk)], 0), (0, 0.0, 1.0, 0.0, 0.0));
        }
        for vk in [b'S', 0x6D] {
            assert_eq!(fly(&b, &[ks(vk)], 0), (0, 1.0, 0.0, 0.0, 0.0));
        }
        // Takeoff: keep W held and pull up with either pitch key, no mouse buttons.
        for vk in [0x65, b'K'] {
            let held = [ks(b'W'), ks(vk)];
            assert_eq!(fly(&b, &held, 0), (0, 0.0, 1.0, 0.0, -1.0));
            assert_eq!(keyboard_right_stick(&b, &held, 0, true), (0.0, 0.0));
        }
        // Helicopter: climb and pitch forward together, without mouse input.
        assert_eq!(fly(&b, &[ks(b'W'), ks(b'I')], 0), (0, 0.0, 1.0, 0.0, 1.0));
        assert_eq!(fly(&b, &[ks(b'S'), ks(b'I')], 0), (0, 1.0, 0.0, 0.0, 1.0));
        // Space / Num0 fire (RB), it does not jump / handbrake (A).
        for vk in [0x20, 0x60] {
            assert_eq!(fly(&b, &[ks(vk)], 0).0, RIGHT_SHOULDER);
        }
        // G landing gear (L3), not walk.
        assert_eq!(fly(&b, &[ks(b'G')], 0).0, LEFT_STICK);
        // LMB / RMB keep RT / LT (the triggers mnk_pad sets are not cleared).
        let (mut buttons, mut lt, mut rt, mut lx, mut ly) = (0, 1.0, 1.0, 0.0, 0.0);
        apply_flight_overrides(&b, &[], MB_LEFT | MB_RIGHT, &mut buttons, &mut lt, &mut rt, &mut lx, &mut ly);
        assert_eq!((lt, rt), (1.0, 1.0));
        // Diagonals: nose up + roll right together.
        let (_, _, _, lx, ly) = fly(&b, &[ks(0x65), ks(0x66)], 0);
        assert_eq!((lx, ly), (1.0, -1.0));
        // The key and its numpad twin together do not double the stick.
        assert_eq!(fly(&b, &[ks(b'I'), ks(0x68)], 0).4, 1.0);
    }

    #[test]
    fn flight_keys_win_over_their_on_foot_button_and_free_move_keys_still_steer() {
        // Custom: Num8 also bound to D-pad Up, W left as a move key only.
        let b = build_bindings(&parse_ini_text(
            "dpad_up = NUM8\nflight_pitch_down = NUM8\nflight_yaw_left = Q\n",
        ));
        let (buttons, _, rt, _, ly) = fly(&b, &[ks(0x68)], 0);
        assert_eq!(buttons & UP, 0, "Num8 flies, it does not press D-pad Up");
        assert_eq!(ly, 1.0);
        assert_eq!(rt, 0.0);
        // Q is yaw (X), not cover (RB); W still pushes the left stick.
        assert_eq!(fly(&b, &[ks(b'Q')], 0).0, X);
        assert_eq!(fly(&b, &[ks(b'W')], 0).4, 1.0);
        // Off the pilot seat nothing changes: Num8 is D-pad Up, Q is cover.
        assert_eq!(eval_buttons(&b, &[ks(0x68)], 0, Seat::None, false, false), UP);
        assert_eq!(eval_buttons(&b, &[ks(b'Q')], 0, Seat::None, false, false), RIGHT_SHOULDER);
    }

    #[test]
    fn flight_keys_accept_the_compact_spelling_of_upstream_pr_794() {
        let b = build_bindings(&parse_ini_text("FlightPitchDown = Num8\nflightyawleft = Q\nFlightFire = Mouse4, Space\nflightgear = G\n"));
        assert_eq!(b.flight.pitch_down, vec![0x68]);
        assert_eq!(b.flight.yaw_left, vec![b'Q']);
        assert_eq!(parse_vk("NumAdd"), Some(0x6B));
        assert_eq!(vk_name(0x6D), "NumSubtract");
        assert_eq!(b.flight.fire, vec![0x05, 0x20]);
        assert_eq!(b.flight.gear, vec![b'G']);
        // Flying with a fire key: Space does not also jump, and Mouse4 is not LB.
        assert_eq!(fly(&b, &[ks(0x20)], 0).0, RIGHT_SHOULDER);
        assert_eq!(fly(&b, &[], MB_X1).0, RIGHT_SHOULDER);
    }

    #[test]
    fn puzzle_drag_holds_its_place_and_turns_round_the_rim() {
        let range = 400.0;
        // 200 counts right: half a stick, held while the mouse rests.
        let p = drag_step((0.0, 0.0), 200.0, 0.0, range, false);
        assert!((p.0 - 0.5).abs() < 1e-6 && p.1 == 0.0);
        assert_eq!(drag_step(p, 0.0, 0.0, range, false), p);
        // Mouse up (negative counts) is stick up; invert_y flips it.
        assert!(drag_step((0.0, 0.0), 0.0, -400.0, range, false).1 > 0.99);
        assert!(drag_step((0.0, 0.0), 0.0, -400.0, range, true).1 < -0.99);
        // Pushed past the rim it stays on the unit circle and turns with the mouse.
        let rim = drag_step((0.0, 0.0), 4000.0, 0.0, range, false);
        assert!((rim.0 - 1.0).abs() < 1e-6);
        let turned = drag_step(rim, 0.0, -400.0, range, false);
        assert!((turned.0.hypot(turned.1) - 1.0).abs() < 1e-5);
        assert!(turned.1 > 0.5, "moving up at the right rim turns it upward");
        // Output: tiny drags rest, others clear the dead zone keeping the angle.
        assert_eq!(drag_output((0.01, 0.0)), (0.0, 0.0));
        let o = drag_output((0.1, 0.1));
        assert!((o.0 - o.1).abs() < 1e-6 && o.0.hypot(o.1) > DRAG_DEAD_ZONE);
        let full = drag_output((1.0, 0.0));
        assert!((full.0 - 1.0).abs() < 1e-6);
    }

    #[test]
    fn puzzle_drag_recenters_on_release_and_starts_from_the_center() {
        let mut slot = None;
        assert!(advance_drag(&mut slot, true, 400.0, 0.0, 400.0, false).is_some());
        let held = advance_drag(&mut slot, true, 0.0, 0.0, 400.0, false).unwrap();
        assert!((held.0 - 1.0).abs() < 1e-5 && held.1 == 0.0, "held where the mouse left it");
        assert_eq!(advance_drag(&mut slot, false, 50.0, 0.0, 400.0, false), None);
        assert_eq!(slot, None);
        let again = advance_drag(&mut slot, true, 0.0, 0.0, 400.0, false);
        assert_eq!(again, Some((0.0, 0.0)), "a new hold starts centered");
    }

    #[test]
    fn with_both_drags_held_the_mouse_moves_only_the_one_pressed_last() {
        let mut d = DragSticks::default();
        let (left, right) = advance_drags(&mut d, true, false, 400.0, 0.0, 400.0, false);
        assert!(left.is_some_and(|l| (l.0 - 1.0).abs() < 1e-5) && right.is_none());
        let (left, right) = advance_drags(&mut d, true, true, -400.0, 0.0, 400.0, false);
        assert!(left.is_some_and(|l| (l.0 - 1.0).abs() < 1e-5), "the left stick stays right");
        assert!(right.is_some_and(|r| (r.0 + 1.0).abs() < 1e-5), "the right stick goes left");
        let (left, right) = advance_drags(&mut d, true, true, 0.0, -400.0, 400.0, false);
        assert!(left.is_some_and(|l| (l.0 - 1.0).abs() < 1e-5));
        assert!(right.is_some_and(|r| r.1 > 0.5), "the newest drag keeps the mouse");
        let (left, right) = advance_drags(&mut d, true, false, 0.0, 400.0, 400.0, false);
        assert!(right.is_none());
        assert!(left.is_some_and(|l| l.1 < -0.5), "alone again, the left drag takes the mouse back");
    }

    #[test]
    fn side_buttons_bound_to_a_drag_do_not_press_lb_rb_or_show_in_prompts() {
        let b = build_bindings(&preset_entries(Profile::Classic));
        assert_eq!(eval_buttons(&b, &[], MB_X1, Seat::None, false, true), 0);
        assert_eq!(eval_buttons(&b, &[], MB_X2, Seat::None, false, true), 0);
        use larp_core::pad::PadControl as C;
        let bound = bound_keys_of(&b);
        assert!(!keys_of(&bound, C::LeftShoulder).contains(&0x05));
        assert!(!keys_of(&bound, C::RightShoulder).contains(&0x06));
        // Modern PC default: the side buttons are still LB / RB.
        let d = default_bindings();
        assert_eq!(eval_buttons(&d, &[], MB_X1, Seat::None, false, true), LEFT_SHOULDER);
        assert_eq!(eval_buttons(&d, &[], MB_X2, Seat::None, false, true), RIGHT_SHOULDER);
    }

    #[test]
    fn raw_input_retarget_and_capture_ownership_policies() {
        // Null HWND never triggers registration; initial non-null HWND does.
        assert!(!needs_raw_input_registration(0, 0, false));
        assert!(!needs_raw_input_registration(0, 0, true));
        assert!(!needs_raw_input_registration(0x1000, 0, true));
        assert!(needs_raw_input_registration(0, 0x1000, false));
        assert!(needs_raw_input_registration(0, 0x1000, true));

        // Same HWND never re-registers even with `force_retarget = true`.
        assert!(!needs_raw_input_registration(0x1000, 0x1000, false));
        assert!(!needs_raw_input_registration(0x1000, 0x1000, true));

        // Distinct HWND only retargets when `force_retarget = true`.
        assert!(!needs_raw_input_registration(0x1000, 0x2000, false));
        assert!(needs_raw_input_registration(0x1000, 0x2000, true));

        // Active capture ownership requires `captured == true`, non-null HWND, and exact match.
        assert!(!active_capture_matches(false, 0, 0));
        assert!(!active_capture_matches(false, 0x2000, 0x2000));
        assert!(!active_capture_matches(true, 0, 0));
        assert!(!active_capture_matches(true, 0, 0x1000));
        assert!(!active_capture_matches(true, 0x2000, 0));
        assert!(active_capture_matches(true, 0x2000, 0x2000));
        assert!(!active_capture_matches(true, 0x2000, 0x1000));

        // Window focus ownership rejects null HWNDs and falls back to RAW_INPUT_HWND when released for F10/map.
        assert!(!owns_window_focus(0, 0, 0));
        assert!(!owns_window_focus(0x2000, 0x2000, 0));
        assert!(owns_window_focus(0x2000, 0x1000, 0x2000));
        assert!(!owns_window_focus(0x2000, 0x1000, 0x1000));
        assert!(owns_window_focus(0, 0, 0x1000));
        assert!(owns_window_focus(0, 0x2000, 0x2000));
        assert!(!owns_window_focus(0, 0x2000, 0x1000));
    }

    #[cfg(windows)]
    struct MockOsGuard;

    #[cfg(windows)]
    impl MockOsGuard {
        fn install() -> Self {
            let mut guard = MOCK_OS.lock().unwrap_or_else(|e| e.into_inner());
            *guard = Some(MockOsState {
                register_result: true,
                register_hook: None,
                raw_mouse_delta: None,
                ops: Vec::new(),
                thread_cursor_counts: HashMap::new(),
                foreground: 0,
            });
            Self
        }

        fn set_foreground(hwnd: usize) {
            let mut guard = MOCK_OS.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(mock) = guard.as_mut() {
                mock.foreground = hwnd;
            }
        }

        fn set_register_result(ok: bool) {
            let mut guard = MOCK_OS.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(mock) = guard.as_mut() {
                mock.register_result = ok;
            }
        }

        fn set_register_hook(hook: Option<RegisterHook>) {
            let mut guard = MOCK_OS.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(mock) = guard.as_mut() {
                mock.register_hook = hook;
            }
        }

        fn set_raw_mouse_delta(delta: Option<(i32, i32)>) {
            let mut guard = MOCK_OS.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(mock) = guard.as_mut() {
                mock.raw_mouse_delta = delta;
            }
        }

        fn take_ops() -> Vec<MockOsOp> {
            let mut guard = MOCK_OS.lock().unwrap_or_else(|e| e.into_inner());
            guard
                .as_mut()
                .map(|mock| std::mem::take(&mut mock.ops))
                .unwrap_or_default()
        }

        fn thread_cursor_counts(tid: std::thread::ThreadId) -> (usize, usize) {
            let guard = MOCK_OS.lock().unwrap_or_else(|e| e.into_inner());
            guard
                .as_ref()
                .and_then(|mock| mock.thread_cursor_counts.get(&tid).copied())
                .unwrap_or((0, 0))
        }
    }

    #[cfg(windows)]
    impl Drop for MockOsGuard {
        fn drop(&mut self) {
            let mut guard = MOCK_OS.lock().unwrap_or_else(|e| e.into_inner());
            *guard = None;
        }
    }

    #[cfg(windows)]
    struct CaptureStateReset {
        prev_presenter_handler: Option<larp_gpu::WindowMessageHandler>,
        install_presenter: bool,
        captured: bool,
        raw_input_hwnd: usize,
        capture_hwnd: usize,
        thread_hidden_by_hwnd: usize,
        mnk_live_enabled: bool,
        rebind_capturing: bool,
        rebind_action_capture: bool,
        rebind_mouse_vk: u8,
        map_released: bool,
        map_active_for_test: bool,
        map_open_hint: bool,
        last_map_poll_us: u64,
        focus_released: bool,
        pad_last_active: bool,
        uncaptured_mouse_xy: u32,
        uncaptured_mouse_xy_valid: bool,
        menu_open: bool,
        menu_capture: u8,
        mouse_buttons: u32,
        right_stick_mouse_active: bool,
        raw_motion: u64,
        wheel_accum: i32,
        radio_wheel_latch: u8,
        analog_triggers: bool,
        trigger_levels: (f32, f32, Option<Instant>),
    }

    #[cfg(windows)]
    impl CaptureStateReset {
        fn save_and_reset(install_presenter: bool) -> Self {
            let _ = mnk_enabled();
            let prev_presenter_handler = if install_presenter {
                larp_gpu::on_presenter_message(Some(handle_window_message))
            } else {
                None
            };
            let analog_triggers = ANALOG_TRIGGERS.swap(false, Ordering::Relaxed);
            let trigger_levels = {
                let mut levels = TRIGGER_LEVELS.lock().unwrap_or_else(|e| e.into_inner());
                let saved = (levels.left, levels.right, levels.last);
                reset_trigger_levels(&mut levels);
                saved
            };
            let saved = Self {
                prev_presenter_handler,
                install_presenter,
                captured: CAPTURED.load(Ordering::Relaxed),
                raw_input_hwnd: raw_input_hwnd(),
                capture_hwnd: CAPTURE_HWND.load(Ordering::Relaxed),
                thread_hidden_by_hwnd: thread_hidden_by_hwnd(),
                mnk_live_enabled: MNK_LIVE_ENABLED.load(Ordering::Relaxed),
                rebind_capturing: REBIND_CAPTURING.load(Ordering::Relaxed),
                rebind_action_capture: REBIND_ACTION_CAPTURE.load(Ordering::Relaxed),
                rebind_mouse_vk: REBIND_MOUSE_VK.load(Ordering::Relaxed),
                map_released: MAP_RELEASED.load(Ordering::Relaxed),
                map_active_for_test: crate::mapmouse::map_active_for_test(),
                map_open_hint: MAP_OPEN_HINT.load(Ordering::Relaxed),
                last_map_poll_us: LAST_MAP_POLL_US.load(Ordering::Relaxed),
                focus_released: FOCUS_RELEASED.load(Ordering::Relaxed),
                pad_last_active: PAD_LAST_ACTIVE.load(Ordering::Relaxed),
                uncaptured_mouse_xy: UNCAPTURED_MOUSE_XY.load(Ordering::Relaxed),
                uncaptured_mouse_xy_valid: UNCAPTURED_MOUSE_XY_VALID.load(Ordering::Relaxed),
                menu_open: crate::settings::is_open(),
                menu_capture: MENU_CAPTURE.load(Ordering::Relaxed),
                mouse_buttons: MOUSE_BUTTONS.load(Ordering::Relaxed),
                right_stick_mouse_active: RIGHT_STICK_MOUSE_ACTIVE.load(Ordering::Relaxed),
                raw_motion: RAW_MOTION.load(Ordering::Relaxed),
                wheel_accum: WHEEL_ACCUM.load(Ordering::Relaxed),
                radio_wheel_latch: RADIO_WHEEL_LATCH.load(Ordering::Relaxed),
                analog_triggers,
                trigger_levels,
            };
            MNK_LIVE_ENABLED.store(true, Ordering::Relaxed);
            REBIND_CAPTURING.store(false, Ordering::Relaxed);
            REBIND_ACTION_CAPTURE.store(false, Ordering::Relaxed);
            REBIND_MOUSE_VK.store(0, Ordering::Relaxed);
            MAP_RELEASED.store(false, Ordering::Relaxed);
            crate::mapmouse::set_map_active_for_test(false);
            MAP_OPEN_HINT.store(false, Ordering::Relaxed);
            LAST_MAP_POLL_US.store(0, Ordering::Relaxed);
            FOCUS_RELEASED.store(false, Ordering::Relaxed);
            PAD_LAST_ACTIVE.store(false, Ordering::Relaxed);
            UNCAPTURED_MOUSE_XY_VALID.store(false, Ordering::Relaxed);
            crate::settings::set_menu_open_for_test(false);
            MENU_CAPTURE.store(MENU_CAP_IDLE, Ordering::Relaxed);
            CAPTURED.store(false, Ordering::Relaxed);
            *RAW_INPUT_HWND.lock().unwrap_or_else(|e| e.into_inner()) = 0;
            CAPTURE_HWND.store(0, Ordering::Relaxed);
            set_thread_hidden_by_hwnd_for_test(0);
            MOUSE_BUTTONS.store(0, Ordering::Relaxed);
            RIGHT_STICK_MOUSE_ACTIVE.store(false, Ordering::Relaxed);
            RAW_MOTION.store(0, Ordering::Relaxed);
            WHEEL_ACCUM.store(0, Ordering::Relaxed);
            RADIO_WHEEL_LATCH.store(RadioLatchState::Idle as u8, Ordering::Relaxed);
            WHEEL_GAP.store(false, Ordering::Relaxed);
            saved
        }
    }

    #[cfg(windows)]
    impl Drop for CaptureStateReset {
        fn drop(&mut self) {
            if self.install_presenter {
                let _ = larp_gpu::on_presenter_message(self.prev_presenter_handler);
            }
            CAPTURED.store(self.captured, Ordering::Relaxed);
            *RAW_INPUT_HWND.lock().unwrap_or_else(|e| e.into_inner()) = self.raw_input_hwnd;
            CAPTURE_HWND.store(self.capture_hwnd, Ordering::Relaxed);
            set_thread_hidden_by_hwnd_for_test(self.thread_hidden_by_hwnd);
            MNK_LIVE_ENABLED.store(self.mnk_live_enabled, Ordering::Relaxed);
            REBIND_CAPTURING.store(self.rebind_capturing, Ordering::Relaxed);
            REBIND_ACTION_CAPTURE.store(self.rebind_action_capture, Ordering::Relaxed);
            REBIND_MOUSE_VK.store(self.rebind_mouse_vk, Ordering::Relaxed);
            MAP_RELEASED.store(self.map_released, Ordering::Relaxed);
            crate::mapmouse::set_map_active_for_test(self.map_active_for_test);
            MAP_OPEN_HINT.store(self.map_open_hint, Ordering::Relaxed);
            LAST_MAP_POLL_US.store(self.last_map_poll_us, Ordering::Relaxed);
            FOCUS_RELEASED.store(self.focus_released, Ordering::Relaxed);
            PAD_LAST_ACTIVE.store(self.pad_last_active, Ordering::Relaxed);
            UNCAPTURED_MOUSE_XY.store(self.uncaptured_mouse_xy, Ordering::Relaxed);
            UNCAPTURED_MOUSE_XY_VALID.store(self.uncaptured_mouse_xy_valid, Ordering::Relaxed);
            crate::settings::set_menu_open_for_test(self.menu_open);
            MENU_CAPTURE.store(self.menu_capture, Ordering::Relaxed);
            MOUSE_BUTTONS.store(self.mouse_buttons, Ordering::Relaxed);
            RIGHT_STICK_MOUSE_ACTIVE.store(self.right_stick_mouse_active, Ordering::Relaxed);
            RAW_MOTION.store(self.raw_motion, Ordering::Relaxed);
            WHEEL_ACCUM.store(self.wheel_accum, Ordering::Relaxed);
            RADIO_WHEEL_LATCH.store(self.radio_wheel_latch, Ordering::Relaxed);
            {
                let mut levels = TRIGGER_LEVELS.lock().unwrap_or_else(|e| e.into_inner());
                let (left, right, last) = self.trigger_levels;
                levels.left = left;
                levels.right = right;
                levels.last = last;
            }
            ANALOG_TRIGGERS.store(self.analog_triggers, Ordering::Relaxed);
        }
    }

    #[cfg(windows)]
    #[test]
    fn action_rebinding_captures_mouse_and_wheel_without_changing_classic_capture() {
        use windows_sys::Win32::UI::WindowsAndMessaging as wm;

        let _guard = INPUT_TEST_LOCK.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let _mock = MockOsGuard::install();
        let _reset = CaptureStateReset::save_and_reset(false);
        let hwnd = 0x7101usize as windows_sys::Win32::Foundation::HWND;
        crate::settings::set_menu_open_for_test(true);
        set_capturing_action_rebind();
        for (message, wparam, expected) in [
            (wm::WM_LBUTTONDOWN, 0, 0x01),
            (wm::WM_RBUTTONDOWN, 0, 0x02),
            (wm::WM_MBUTTONDOWN, 0, 0x04),
            (wm::WM_MOUSEWHEEL, 120usize << 16, 0x07),
            (wm::WM_MOUSEWHEEL, (u16::from_ne_bytes((-120i16).to_ne_bytes()) as usize) << 16, 0x0a),
        ] {
            assert!(handle_window_message(hwnd, message, wparam, 0));
            assert_eq!(take_rebind_mouse_vk(), Some(expected));
        }
        assert_eq!(MOUSE_BUTTONS.load(Ordering::Relaxed), 0);
        set_capturing_rebind(true);
        assert!(!handle_window_message(hwnd, wm::WM_LBUTTONDOWN, 0, 0));
        assert_eq!(take_rebind_mouse_vk(), None);
    }

    #[test]
    fn controls_candidates_add_the_data_folder_last_and_each_place_once() {
        let bin = PathBuf::from("/larp/bin/controls.ini");
        let got = controls_candidates(
            vec![
                PathBuf::from("/larp/controls.ini"),
                bin.clone(),
                bin.clone(),
            ],
            std::path::Path::new("/data/7952987A/settings.ini"),
        );
        assert_eq!(
            got,
            vec![
                PathBuf::from("/larp/controls.ini"),
                bin,
                PathBuf::from("/data/7952987A/controls.ini"),
            ]
        );
    }

    #[test]
    fn controls_candidates_take_a_folder_once_whatever_its_case_or_slashes() {
        let got = controls_candidates(
            vec![
                PathBuf::from(r"C:\Games\Larp\controls.ini"),
                PathBuf::from(r"c:\games\larp\CONTROLS.INI"),
                PathBuf::from("c:/Games/Larp/controls.ini"),
            ],
            std::path::Path::new(r"C:\GAMES\LARP\settings.ini"),
        );
        // The first spelling met is the one kept.
        assert_eq!(got, vec![PathBuf::from(r"C:\Games\Larp\controls.ini")]);
    }

    #[test]
    fn first_controls_takes_the_first_readable_file_even_when_empty() {
        let root = std::env::temp_dir().join(format!("larp-controls-first-{}", std::process::id()));
        let (high, data) = (root.join("larp"), root.join("data").join("7952987A"));
        std::fs::create_dir_all(&high).unwrap();
        std::fs::create_dir_all(&data).unwrap();
        let missing = root.join("bin").join("controls.ini");
        std::fs::write(data.join("controls.ini"), "sensitivity=2.5\n").unwrap();

        // Only the title's data folder has one: it is loaded, its keys read.
        let order = [
            missing.clone(),
            high.join("controls.ini"),
            data.join("controls.ini"),
        ];
        let (found, tried) = first_controls(&order);
        let (path, text) = found.unwrap();
        assert_eq!(path, data.join("controls.ini"));
        assert_eq!(
            parse_ini_text(&text).get("sensitivity").map(String::as_str),
            Some("2.5")
        );
        assert_eq!(tried.len(), 3);

        // An empty file earlier in the order wins: loaded (no warning), no keys.
        std::fs::write(high.join("controls.ini"), "").unwrap();
        let (found, tried) = first_controls(&order);
        let (path, text) = found.unwrap();
        assert_eq!(path, high.join("controls.ini"));
        assert!(parse_ini_text(&text).is_empty());
        assert_eq!(tried.len(), 2);

        // None anywhere: nothing loaded, every place tried.
        let none = [missing.clone(), root.join("nowhere").join("controls.ini")];
        assert_eq!(
            first_controls(&none),
            (None, none.iter().map(|p| p.display().to_string()).collect())
        );
        std::fs::remove_dir_all(&root).ok();
    }

    #[test]
    fn controls_candidates_skip_a_settings_file_with_no_folder() {
        let got = controls_candidates(
            vec![PathBuf::from("controls.ini")],
            std::path::Path::new("settings.ini"),
        );
        assert_eq!(got, vec![PathBuf::from("controls.ini")]);
    }

    #[cfg(windows)]
    #[test]
    fn opening_settings_restores_the_stationary_pointer_after_releasing_capture() {
        let _guard = INPUT_TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let _mock = MockOsGuard::install();
        let _reset = CaptureStateReset::save_and_reset(false);
        let target = 0x1001;
        let hwnd = target as windows_sys::Win32::Foundation::HWND;
        assert!(set_capture(hwnd, true));
        MockOsGuard::take_ops();

        crate::settings::set_menu_open_for_test(true);
        assert!(handle_window_message(hwnd, pad_cursor::SETTINGS_OPENED, 0, 0));
        assert!(!mouse_captured());
        assert_eq!(
            MockOsGuard::take_ops(),
            vec![
                MockOsOp::Unclip,
                MockOsOp::ShowCursor,
                MockOsOp::RestoreSettingsCursor(target),
            ],
        );

        crate::settings::set_menu_open_for_test(false);
        assert!(handle_window_message(hwnd, pad_cursor::SETTINGS_OPENED, 0, 0));
        assert!(MockOsGuard::take_ops().is_empty());
    }

    #[cfg(windows)]
    #[test]
    fn syskeydown_f10_releases_mouse_capture_without_releasing_on_other_syskeys() {
        use windows_sys::Win32::UI::WindowsAndMessaging as wm;

        let _guard = INPUT_TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let _mock = MockOsGuard::install();
        let _reset = CaptureStateReset::save_and_reset(false);

        const TEST_RAW: usize = 0x1001;
        let hwnd = TEST_RAW as windows_sys::Win32::Foundation::HWND;
        assert!(set_capture(hwnd, true));

        // Non-F10 system key (VK_MENU / Alt) must leave capture intact.
        assert!(!handle_window_message(hwnd, wm::WM_SYSKEYDOWN, 0x12, 0));
        assert!(mouse_captured());
        assert_eq!(MENU_CAPTURE.load(Ordering::Relaxed), MENU_CAP_IDLE);

        // Windows delivers F10 via WM_SYSKEYDOWN: releases capture and arms handoff.
        assert!(!handle_window_message(hwnd, wm::WM_SYSKEYDOWN, 0x79, 0));
        assert!(!mouse_captured());
        assert_eq!(MENU_CAPTURE.load(Ordering::Relaxed), MENU_CAP_F10_PENDING);

        // Mouse motion before the 8 ms poll thread opens the menu must not re-capture early.
        assert!(!handle_window_message(hwnd, wm::WM_MOUSEMOVE, 0, 0));
        assert!(!mouse_captured());

        // Once the menu opens, the handoff promotes to MENU_CAP_OPEN while staying released.
        crate::settings::set_menu_open_for_test(true);
        assert!(!handle_window_message(hwnd, wm::WM_MOUSEMOVE, 0, 0));
        assert!(!mouse_captured());
        assert_eq!(MENU_CAPTURE.load(Ordering::Relaxed), MENU_CAP_OPEN);

        // Closing the menu by any route restores mouse capture on the next mouse event.
        crate::settings::set_menu_open_for_test(false);
        assert!(!handle_window_message(hwnd, wm::WM_MOUSEMOVE, 0, 0));
        assert!(mouse_captured());
        assert_eq!(MENU_CAPTURE.load(Ordering::Relaxed), MENU_CAP_IDLE);

        // If capture was already off before F10 (e.g. F6), opening/closing does not hijack it.
        assert!(!set_capture(hwnd, false));
        assert!(!handle_window_message(hwnd, wm::WM_KEYDOWN, 0x79, 0));
        crate::settings::set_menu_open_for_test(true);
        assert!(!handle_window_message(hwnd, wm::WM_MOUSEMOVE, 0, 0));
        crate::settings::set_menu_open_for_test(false);
        assert!(!handle_window_message(hwnd, wm::WM_MOUSEMOVE, 0, 0));
        assert!(!mouse_captured());

        // Losing focus while the menu is open cancels pending re-capture.
        assert!(set_capture(hwnd, true));
        assert!(!handle_window_message(hwnd, wm::WM_SYSKEYDOWN, 0x79, 0));
        crate::settings::set_menu_open_for_test(true);
        assert!(!handle_window_message(hwnd, wm::WM_MOUSEMOVE, 0, 0));
        assert!(!handle_window_message(hwnd, wm::WM_KILLFOCUS, 0, 0));
        crate::settings::set_menu_open_for_test(false);
        assert!(!handle_window_message(hwnd, wm::WM_MOUSEMOVE, 0, 0));
        assert!(!mouse_captured());
    }

    #[cfg(windows)]
    #[test]
    fn real_uncaptured_mouse_motion_reclaims_capture_after_pad_closed_menu() {
        use windows_sys::Win32::UI::WindowsAndMessaging as wm;

        let _guard = INPUT_TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let _mock = MockOsGuard::install();
        let _reset = CaptureStateReset::save_and_reset(false);
        let hwnd = 0x1001usize as windows_sys::Win32::Foundation::HWND;
        assert!(set_capture(hwnd, true));
        PAD_LAST_ACTIVE.store(true, Ordering::Relaxed);
        assert!(!handle_window_message(hwnd, wm::WM_SYSKEYDOWN, 0x79, 0));
        crate::settings::set_menu_open_for_test(true);
        assert!(!handle_window_message(hwnd, wm::WM_MOUSEMOVE, 0, 0));
        crate::settings::set_menu_open_for_test(false);
        assert!(!crate::mapmouse::is_map_active());

        // Stationary notifications do not switch ownership back to the mouse.
        assert!(!handle_window_message(hwnd, wm::WM_MOUSEMOVE, 0, 0));
        assert!(!mouse_captured());
        assert!(pad_last_active());

        // Sub-threshold movement keeps pad ownership; four client-pixel counts recapture.
        assert!(!handle_window_message(hwnd, wm::WM_MOUSEMOVE, 0, 2));
        assert!(!mouse_captured());
        assert!(pad_last_active());
        assert!(!handle_window_message(hwnd, wm::WM_MOUSEMOVE, 0, 4));
        assert!(mouse_captured());
        assert!(!pad_last_active());
    }

    #[cfg(windows)]
    #[test]
    fn pad_opened_map_keeps_capture_on_non_mouse_messages_and_releases_per_pad_activity() {
        use windows_sys::Win32::UI::WindowsAndMessaging as wm;

        let _guard = INPUT_TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let _mock = MockOsGuard::install();
        let _reset = CaptureStateReset::save_and_reset(false);
        let hwnd = 0x1001usize as windows_sys::Win32::Foundation::HWND;

        crate::mapmouse::set_map_active_for_test(true);
        assert!(crate::mapmouse::is_map_active());
        assert!(set_capture(hwnd, true));
        MockOsGuard::take_ops();

        // When pad_last_active() is false (mouse was captured before opening the map),
        // non-mouse window messages keep capture instead of popping the OS cursor.
        assert!(!pad_last_active());
        for (msg, lparam) in [
            (wm::WM_SETCURSOR, wm::HTCLIENT as isize),
            (wm::WM_NCHITTEST, 0),
            (wm::WM_TIMER, 0),
            (wm::WM_PAINT, 0),
            (wm::WM_XBUTTONUP, 0),
        ] {
            assert!(!handle_window_message(hwnd, msg, 0, lparam), "message {msg:#x}");
            assert!(mouse_captured(), "capture lost on message {msg:#x}");
            assert!(!MAP_RELEASED.load(Ordering::Relaxed), "MAP_RELEASED set on {msg:#x}");
        }
        assert!(MockOsGuard::take_ops().is_empty());

        // Real mouse activity while !pad_last_active() releases capture and marks MAP_RELEASED.
        assert!(!handle_window_message(hwnd, wm::WM_INPUT, 0, 0));
        assert!(!mouse_captured());
        assert!(MAP_RELEASED.load(Ordering::Relaxed));

        assert!(set_capture(hwnd, true));
        MAP_RELEASED.store(false, Ordering::Relaxed);
        assert!(!handle_window_message(hwnd, wm::WM_MOUSEMOVE, 0, 0));
        assert!(!mouse_captured());
        assert!(MAP_RELEASED.load(Ordering::Relaxed));

        assert!(set_capture(hwnd, true));
        MAP_RELEASED.store(false, Ordering::Relaxed);
        assert!(!handle_window_message(hwnd, wm::WM_LBUTTONDOWN, 0, 0));
        assert!(!mouse_captured());
        assert!(MAP_RELEASED.load(Ordering::Relaxed));

        // When pad_last_active() is true, non-mouse messages and sub-threshold jitter
        // preserve both capture and pad ownership; deliberate motion or clicks release.
        assert!(set_capture(hwnd, true));
        MAP_RELEASED.store(false, Ordering::Relaxed);
        PAD_LAST_ACTIVE.store(true, Ordering::Relaxed);
        assert!(pad_last_active());
        assert!(!handle_window_message(hwnd, wm::WM_SETCURSOR, 0, wm::HTCLIENT as isize));
        assert!(!handle_window_message(hwnd, wm::WM_NCHITTEST, 0, 0));
        assert!(mouse_captured());
        assert!(pad_last_active());
        assert!(!MAP_RELEASED.load(Ordering::Relaxed));

        MockOsGuard::set_raw_mouse_delta(Some((1, 1)));
        assert!(!handle_window_message(hwnd, wm::WM_INPUT, 0, 0));
        assert!(mouse_captured());
        assert!(pad_last_active());
        assert!(!MAP_RELEASED.load(Ordering::Relaxed));

        MockOsGuard::set_raw_mouse_delta(Some((4, 0)));
        assert!(!handle_window_message(hwnd, wm::WM_INPUT, 0, 0));
        assert!(!mouse_captured());
        assert!(!pad_last_active());
        assert!(MAP_RELEASED.load(Ordering::Relaxed));

        assert!(set_capture(hwnd, true));
        MAP_RELEASED.store(false, Ordering::Relaxed);
        PAD_LAST_ACTIVE.store(true, Ordering::Relaxed);
        assert!(!handle_window_message(hwnd, wm::WM_MOUSEMOVE, 0, 0));
        assert!(mouse_captured());
        assert!(pad_last_active());

        assert!(!handle_window_message(hwnd, wm::WM_LBUTTONDOWN, 0, 0));
        assert!(!mouse_captured());
        assert!(!pad_last_active());
        assert!(MAP_RELEASED.load(Ordering::Relaxed));
    }

    #[cfg(windows)]
    #[test]
    fn closed_map_menu_or_refocus_takes_the_mouse_back_without_a_mouse_move() {
        use windows_sys::Win32::UI::WindowsAndMessaging as wm;

        let _guard = INPUT_TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let _mock = MockOsGuard::install();
        let _reset = CaptureStateReset::save_and_reset(false);

        const TEST_RAW: usize = 0x1003;
        let hwnd = TEST_RAW as windows_sys::Win32::Foundation::HWND;
        MockOsGuard::set_foreground(TEST_RAW);
        let retaken_by_the_poll = || {
            let _ = MockOsGuard::take_ops();
            retake_after_release();
            assert_eq!(MockOsGuard::take_ops(), vec![MockOsOp::PostCursorSync(TEST_RAW)]);
            assert!(!handle_window_message(hwnd, wm::WM_NULL, 0, 0));
            assert!(mouse_captured());
            let _ = MockOsGuard::take_ops();
            retake_after_release();
            assert_eq!(MockOsGuard::take_ops(), vec![]);
        };

        // The map let the mouse go; it has closed since, and only the pad is used.
        assert!(set_capture(hwnd, true));
        set_capture(hwnd, false);
        MAP_RELEASED.store(true, Ordering::Relaxed);
        retaken_by_the_poll();
        assert!(!MAP_RELEASED.load(Ordering::Relaxed));

        // F10 menu opened and closed with the pad.
        assert!(!handle_window_message(hwnd, wm::WM_SYSKEYDOWN, 0x79, 0));
        crate::settings::set_menu_open_for_test(true);
        assert!(!handle_window_message(hwnd, wm::WM_NULL, 0, 0));
        retake_after_release();
        assert!(!MockOsGuard::take_ops().contains(&MockOsOp::PostCursorSync(TEST_RAW)));
        crate::settings::set_menu_open_for_test(false);
        retaken_by_the_poll();
        assert_eq!(MENU_CAPTURE.load(Ordering::Relaxed), MENU_CAP_IDLE);

        // Alt-tab away and back: not while another window is in front.
        assert!(!handle_window_message(hwnd, wm::WM_ACTIVATE, 0, 0));
        assert!(!handle_window_message(hwnd, wm::WM_KILLFOCUS, 0, 0));
        assert!(!mouse_captured());
        MockOsGuard::set_foreground(0x2222);
        let _ = MockOsGuard::take_ops();
        retake_after_release();
        assert_eq!(MockOsGuard::take_ops(), vec![]);
        assert!(!handle_window_message(hwnd, wm::WM_NULL, 0, 0));
        assert!(!mouse_captured());
        // Nor for a map let-go left pending while another window is in front.
        MAP_RELEASED.store(true, Ordering::Relaxed);
        for _ in 0..3 {
            retake_after_release();
        }
        assert_eq!(MockOsGuard::take_ops(), vec![]);
        MockOsGuard::set_foreground(TEST_RAW);
        retaken_by_the_poll();
        assert!(!MAP_RELEASED.load(Ordering::Relaxed));

        // Let go with F6 (the player's choice): a later refocus leaves it let go.
        assert!(handle_window_message(hwnd, wm::WM_KEYDOWN, 0x75, 0));
        assert!(!mouse_captured());
        assert!(!handle_window_message(hwnd, wm::WM_KILLFOCUS, 0, 0));
        let _ = MockOsGuard::take_ops();
        retake_after_release();
        assert_eq!(MockOsGuard::take_ops(), vec![]);
        assert!(!handle_window_message(hwnd, wm::WM_MOUSEMOVE, 0, 0));
        assert!(!mouse_captured());
    }

    #[cfg(windows)]
    #[test]
    fn f10_open_and_close_without_window_message_still_retakes_capture_and_keeps_pad_active() {
        use windows_sys::Win32::UI::WindowsAndMessaging as wm;

        let _guard = INPUT_TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let _mock = MockOsGuard::install();
        let _reset = CaptureStateReset::save_and_reset(false);

        const TEST_RAW: usize = 0x1005;
        let hwnd = TEST_RAW as windows_sys::Win32::Foundation::HWND;
        MockOsGuard::set_foreground(TEST_RAW);
        assert!(set_capture(hwnd, true));
        PAD_LAST_ACTIVE.store(true, Ordering::Relaxed);
        assert!(pad_last_active());

        // Windows delivers F10 via WM_SYSKEYDOWN: releases capture and leaves MENU_CAP_F10_PENDING.
        assert!(!handle_window_message(hwnd, wm::WM_SYSKEYDOWN, 0x79, 0));
        assert!(!mouse_captured());
        assert_eq!(MENU_CAPTURE.load(Ordering::Relaxed), MENU_CAP_F10_PENDING);

        // Before the 8 ms poll opens the menu, neither the poll nor a stray WM_NULL recaptures.
        let _ = MockOsGuard::take_ops();
        retake_after_release();
        assert_eq!(MockOsGuard::take_ops(), vec![]);
        assert!(!handle_window_message(hwnd, wm::WM_NULL, 0, 0));
        assert!(!mouse_captured());

        // Settings menu opens and closes with pad input only (no intervening window messages).
        crate::settings::set_menu_open_for_test(true);
        retake_after_release();
        assert!(!MockOsGuard::take_ops().contains(&MockOsOp::PostCursorSync(TEST_RAW)));
        assert_eq!(MENU_CAPTURE.load(Ordering::Relaxed), MENU_CAP_OPEN);
        crate::settings::set_menu_open_for_test(false);

        // Next poll nudges with WM_NULL, which recaptures while keeping pad_last_active().
        let _ = MockOsGuard::take_ops();
        retake_after_release();
        assert_eq!(MockOsGuard::take_ops(), vec![MockOsOp::PostCursorSync(TEST_RAW)]);
        assert!(!handle_window_message(hwnd, wm::WM_NULL, 0, 0));
        assert!(mouse_captured());
        assert!(pad_last_active());
        assert_eq!(MENU_CAPTURE.load(Ordering::Relaxed), MENU_CAP_IDLE);

        let _ = MockOsGuard::take_ops();
        retake_after_release();
        assert_eq!(MockOsGuard::take_ops(), vec![]);

        // A stationary cursor or zero-delta raw input after recapture leaves pad ownership intact.
        MockOsGuard::set_raw_mouse_delta(Some((0, 0)));
        assert!(!handle_window_message(hwnd, wm::WM_MOUSEMOVE, 0, 0));
        assert!(!handle_window_message(hwnd, wm::WM_INPUT, 0, 0));
        assert!(mouse_captured());
        assert!(pad_last_active());
    }

    #[cfg(windows)]
    #[test]
    fn a_retake_nudge_in_flight_loses_to_focus_loss_f10_and_mouse_keyboard_off() {
        use windows_sys::Win32::UI::WindowsAndMessaging as wm;

        let _guard = INPUT_TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let _mock = MockOsGuard::install();
        let _reset = CaptureStateReset::save_and_reset(false);

        const TEST_RAW: usize = 0x1004;
        let hwnd = TEST_RAW as windows_sys::Win32::Foundation::HWND;
        MockOsGuard::set_foreground(TEST_RAW);
        let nudged_after_map_let_go = || {
            MAP_RELEASED.store(true, Ordering::Relaxed);
            let _ = MockOsGuard::take_ops();
            retake_after_release();
            assert_eq!(MockOsGuard::take_ops(), vec![MockOsOp::PostCursorSync(TEST_RAW)]);
        };
        assert!(set_capture(hwnd, true));
        set_capture(hwnd, false);

        // Focus moves to another window between the nudge and its arrival: no capture.
        nudged_after_map_let_go();
        MockOsGuard::set_foreground(0x2222);
        assert!(!handle_window_message(hwnd, wm::WM_KILLFOCUS, 0, 0));
        assert!(!handle_window_message(hwnd, wm::WM_NULL, 0, 0));
        assert!(!mouse_captured());
        MockOsGuard::set_foreground(TEST_RAW);
        FOCUS_RELEASED.store(false, Ordering::Relaxed);

        // F10 opens between the nudge and its arrival: no capture, and the let-go
        // waits for the menu to close.
        nudged_after_map_let_go();
        crate::settings::set_menu_open_for_test(true);
        assert!(!handle_window_message(hwnd, wm::WM_NULL, 0, 0));
        assert!(!mouse_captured());
        crate::settings::set_menu_open_for_test(false);
        MAP_RELEASED.store(false, Ordering::Relaxed);
        MENU_CAPTURE.store(MENU_CAP_IDLE, Ordering::Relaxed);

        // Mouse & Keyboard turned off between the nudge and its arrival: no capture,
        // and the poll stops nudging while it stays off.
        nudged_after_map_let_go();
        MNK_LIVE_ENABLED.store(false, Ordering::Relaxed);
        assert!(!handle_window_message(hwnd, wm::WM_NULL, 0, 0));
        assert!(!mouse_captured());
        let _ = MockOsGuard::take_ops();
        retake_after_release();
        assert_eq!(MockOsGuard::take_ops(), vec![]);
    }

    #[cfg(windows)]
    #[test]
    fn mouse_takeover_on_map_retakes_capture_when_pad_closes_map() {
        use windows_sys::Win32::UI::WindowsAndMessaging as wm;

        let _guard = INPUT_TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let _mock = MockOsGuard::install();
        let _reset = CaptureStateReset::save_and_reset(false);

        const TEST_RAW: usize = 0x1006;
        let hwnd = TEST_RAW as windows_sys::Win32::Foundation::HWND;
        MockOsGuard::set_foreground(TEST_RAW);
        assert!(set_capture(hwnd, true));
        PAD_LAST_ACTIVE.store(true, Ordering::Relaxed);
        assert!(pad_last_active());

        // Pad opens the map: non-mouse window messages keep capture intact.
        crate::mapmouse::set_map_active_for_test(true);
        assert!(crate::mapmouse::is_map_active());
        let _ = MockOsGuard::take_ops();
        assert!(!handle_window_message(hwnd, wm::WM_SETCURSOR, 0, wm::HTCLIENT as isize));
        assert!(mouse_captured());
        assert!(!MAP_RELEASED.load(Ordering::Relaxed));
        assert!(MockOsGuard::take_ops().is_empty());

        // Mouse takes over on the map: drops capture and marks MAP_RELEASED.
        MockOsGuard::set_raw_mouse_delta(Some((4, 0)));
        assert!(!handle_window_message(hwnd, wm::WM_INPUT, 0, 0));
        assert!(!mouse_captured());
        assert!(!pad_last_active());
        assert!(MAP_RELEASED.load(Ordering::Relaxed));

        // Pad activity drives map close: poll must wait while the map is still open.
        PAD_LAST_ACTIVE.store(true, Ordering::Relaxed);
        assert!(pad_last_active());
        let _ = MockOsGuard::take_ops();
        retake_after_release();
        assert_eq!(MockOsGuard::take_ops(), vec![]);
        assert!(!handle_window_message(hwnd, wm::WM_NULL, 0, 0));
        assert!(!mouse_captured());
        assert!(MAP_RELEASED.load(Ordering::Relaxed));

        // Once the map closes, stationary mouse events still leave pad ownership uncaptured,
        // and the next poll nudges with WM_NULL to retake capture while keeping pad_last_active().
        crate::mapmouse::set_map_active_for_test(false);
        assert!(!crate::mapmouse::is_map_active());
        MockOsGuard::set_raw_mouse_delta(Some((0, 0)));
        assert!(!handle_window_message(hwnd, wm::WM_MOUSEMOVE, 0, 0));
        assert!(!handle_window_message(hwnd, wm::WM_INPUT, 0, 0));
        assert!(!mouse_captured());
        assert!(pad_last_active());
        assert!(MAP_RELEASED.load(Ordering::Relaxed));

        let _ = MockOsGuard::take_ops();
        retake_after_release();
        assert_eq!(MockOsGuard::take_ops(), vec![MockOsOp::PostCursorSync(TEST_RAW)]);
        assert!(!handle_window_message(hwnd, wm::WM_NULL, 0, 0));
        assert!(mouse_captured());
        assert!(owns_capture(TEST_RAW));
        assert!(!MAP_RELEASED.load(Ordering::Relaxed));
        assert!(pad_last_active());

        let _ = MockOsGuard::take_ops();
        retake_after_release();
        assert_eq!(MockOsGuard::take_ops(), vec![]);
    }

    #[cfg(windows)]
    #[test]
    fn presenter_hwnd_captures_retargets_raw_input_and_handles_f10_focus_and_teardown() {
        use windows_sys::Win32::UI::WindowsAndMessaging as wm;

        let _guard = INPUT_TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let _mock = MockOsGuard::install();
        let _reset = CaptureStateReset::save_and_reset(true);

        const TITLE_RAW: usize = 0x1001;
        const PRESENTER_RAW: usize = 0x2002;
        const NEXT_PRESENTER_RAW: usize = 0x3003;
        let title_hwnd = TITLE_RAW as windows_sys::Win32::Foundation::HWND;
        let presenter_hwnd = PRESENTER_RAW as windows_sys::Win32::Foundation::HWND;
        let next_presenter_hwnd = NEXT_PRESENTER_RAW as windows_sys::Win32::Foundation::HWND;

        // (a) Initial title HWND registration (plus failed registration does not latch).
        MockOsGuard::set_register_result(false);
        assert!(!handle_window_message(title_hwnd, wm::WM_MOUSEMOVE, 0, 0));
        assert_eq!(raw_input_hwnd(), 0);
        assert_eq!(MockOsGuard::take_ops(), vec![MockOsOp::RegisterRaw(TITLE_RAW)]);

        MockOsGuard::set_register_result(true);
        assert!(!handle_window_message(title_hwnd, wm::WM_MOUSEMOVE, 0, 0));
        assert_eq!(raw_input_hwnd(), TITLE_RAW);
        assert!(!mouse_captured());
        assert_eq!(CAPTURE_HWND.load(Ordering::Acquire), 0);
        assert_eq!(MockOsGuard::take_ops(), vec![MockOsOp::RegisterRaw(TITLE_RAW)]);

        // Passive mouse move on presenter does not steal Raw Input before focus/click.
        assert!(!larp_gpu::dispatch_presenter_message(
            presenter_hwnd,
            wm::WM_MOUSEMOVE,
            0,
            0,
        ));
        assert_eq!(raw_input_hwnd(), TITLE_RAW);
        assert!(MockOsGuard::take_ops().is_empty());

        // (b) Clicking PRESENTER_HWND captures on PRESENTER_HWND and retargets Raw Input.
        assert!(larp_gpu::dispatch_presenter_message(
            presenter_hwnd,
            wm::WM_LBUTTONDOWN,
            1,
            0,
        ));
        assert!(mouse_captured());
        assert_eq!(CAPTURE_HWND.load(Ordering::Acquire), PRESENTER_RAW);
        assert_eq!(raw_input_hwnd(), PRESENTER_RAW);
        assert_eq!(MOUSE_BUTTONS.load(Ordering::Relaxed) & MB_LEFT, 0);
        assert_eq!(
            MockOsGuard::take_ops(),
            vec![
                MockOsOp::RegisterRaw(PRESENTER_RAW),
                MockOsOp::ClipCenter(PRESENTER_RAW),
                MockOsOp::HideCursor,
            ]
        );

        // Subsequent click while captured on PRESENTER_HWND records MB_LEFT without re-capturing.
        assert!(!larp_gpu::dispatch_presenter_message(
            presenter_hwnd,
            wm::WM_LBUTTONDOWN,
            1,
            0,
        ));
        assert_ne!(MOUSE_BUTTONS.load(Ordering::Relaxed) & MB_LEFT, 0);
        assert!(!larp_gpu::dispatch_presenter_message(
            presenter_hwnd,
            wm::WM_LBUTTONUP,
            0,
            0,
        ));
        assert_eq!(MOUSE_BUTTONS.load(Ordering::Relaxed) & MB_LEFT, 0);
        // Down and up both before a poll (a burst after a stall): that poll
        // still sees the click, the next one does not.
        assert_ne!(polled_mouse_buttons(true) & MB_LEFT, 0);
        assert_eq!(polled_mouse_buttons(true) & MB_LEFT, 0);
        assert!(MockOsGuard::take_ops().is_empty());

        // (c) Background TITLE_HWND focus loss, deactivation, resize, or teardown must NOT
        // release PRESENTER_HWND's capture or wipe PRESENTER_HWND's Raw Input target.
        assert!(!handle_window_message(title_hwnd, wm::WM_KILLFOCUS, 0, 0));
        assert!(!handle_window_message(title_hwnd, wm::WM_ACTIVATE, 0, 0));
        assert!(!handle_window_message(title_hwnd, wm::WM_SIZE, 0, 0));
        assert!(!handle_window_message(title_hwnd, wm::WM_DESTROY, 0, 0));
        assert!(!handle_window_message(title_hwnd, wm::WM_NCDESTROY, 0, 0));
        assert!(mouse_captured());
        assert_eq!(CAPTURE_HWND.load(Ordering::Acquire), PRESENTER_RAW);
        assert_eq!(raw_input_hwnd(), PRESENTER_RAW);
        assert!(MockOsGuard::take_ops().is_empty());

        // (d) VK_F10 (WM_SYSKEYDOWN) on PRESENTER_HWND releases and re-acquires after menu close.
        assert!(!larp_gpu::dispatch_presenter_message(
            presenter_hwnd,
            wm::WM_SYSKEYDOWN,
            0x79,
            0,
        ));
        assert!(!mouse_captured());
        assert_eq!(CAPTURE_HWND.load(Ordering::Acquire), 0);
        assert_eq!(raw_input_hwnd(), PRESENTER_RAW);
        assert_eq!(MENU_CAPTURE.load(Ordering::Relaxed), MENU_CAP_F10_PENDING);
        assert_eq!(
            MockOsGuard::take_ops(),
            vec![MockOsOp::Unclip, MockOsOp::ShowCursor]
        );

        crate::settings::set_menu_open_for_test(true);
        assert!(!larp_gpu::dispatch_presenter_message(
            presenter_hwnd,
            wm::WM_MOUSEMOVE,
            0,
            0,
        ));
        assert!(!mouse_captured());
        assert_eq!(MENU_CAPTURE.load(Ordering::Relaxed), MENU_CAP_OPEN);

        // Background TITLE_HWND focus loss while F10 menu is open on PRESENTER_HWND must
        // preserve MENU_CAPTURE, and a stray TITLE_HWND mouse move after close cannot
        // steal recapture from PRESENTER_HWND.
        assert!(!handle_window_message(title_hwnd, wm::WM_KILLFOCUS, 0, 0));
        assert!(!handle_window_message(title_hwnd, wm::WM_ACTIVATE, 0, 0));
        assert_eq!(MENU_CAPTURE.load(Ordering::Relaxed), MENU_CAP_OPEN);

        crate::settings::set_menu_open_for_test(false);
        assert!(!handle_window_message(title_hwnd, wm::WM_MOUSEMOVE, 0, 0));
        assert!(!mouse_captured());
        assert_eq!(MENU_CAPTURE.load(Ordering::Relaxed), MENU_CAP_OPEN);
        assert!(MockOsGuard::take_ops().is_empty());

        assert!(!larp_gpu::dispatch_presenter_message(
            presenter_hwnd,
            wm::WM_MOUSEMOVE,
            0,
            0,
        ));
        assert!(mouse_captured());
        assert_eq!(CAPTURE_HWND.load(Ordering::Acquire), PRESENTER_RAW);
        assert_eq!(MENU_CAPTURE.load(Ordering::Relaxed), MENU_CAP_IDLE);
        assert_eq!(
            MockOsGuard::take_ops(),
            vec![MockOsOp::ClipCenter(PRESENTER_RAW), MockOsOp::HideCursor]
        );

        // (e) WM_KILLFOCUS on PRESENTER_HWND releases capture.
        assert!(!larp_gpu::dispatch_presenter_message(
            presenter_hwnd,
            wm::WM_KILLFOCUS,
            0,
            0,
        ));
        assert!(!mouse_captured());
        assert_eq!(CAPTURE_HWND.load(Ordering::Acquire), 0);
        assert_eq!(
            MockOsGuard::take_ops(),
            vec![MockOsOp::Unclip, MockOsOp::ShowCursor]
        );

        // (f) WM_DESTROY / WM_NCDESTROY on PRESENTER_HWND releases capture AND clears
        // RAW_INPUT_HWND to 0 so a new presenter HWND re-registers cleanly.
        assert!(larp_gpu::dispatch_presenter_message(
            presenter_hwnd,
            wm::WM_LBUTTONDOWN,
            1,
            0,
        ));
        assert!(mouse_captured());
        assert_eq!(CAPTURE_HWND.load(Ordering::Acquire), PRESENTER_RAW);
        let _ = MockOsGuard::take_ops();

        assert!(!larp_gpu::dispatch_presenter_message(
            presenter_hwnd,
            wm::WM_DESTROY,
            0,
            0,
        ));
        assert!(!larp_gpu::dispatch_presenter_message(
            presenter_hwnd,
            wm::WM_NCDESTROY,
            0,
            0,
        ));
        assert!(!mouse_captured());
        assert_eq!(CAPTURE_HWND.load(Ordering::Acquire), 0);
        assert_eq!(raw_input_hwnd(), 0);
        assert_eq!(
            MockOsGuard::take_ops(),
            vec![MockOsOp::Unclip, MockOsOp::ShowCursor]
        );

        assert!(!larp_gpu::dispatch_presenter_message(
            next_presenter_hwnd,
            wm::WM_MOUSEMOVE,
            0,
            0,
        ));
        assert_eq!(raw_input_hwnd(), NEXT_PRESENTER_RAW);
        assert_eq!(
            MockOsGuard::take_ops(),
            vec![MockOsOp::RegisterRaw(NEXT_PRESENTER_RAW)]
        );

        // WM_SETFOCUS retargets Raw Input, and clicking a new foreground window on the
        // same thread hands off cursor hide ownership without double-hiding.
        assert!(handle_window_message(title_hwnd, wm::WM_LBUTTONDOWN, 1, 0));
        assert_eq!(CAPTURE_HWND.load(Ordering::Acquire), TITLE_RAW);
        assert_eq!(raw_input_hwnd(), TITLE_RAW);
        let _ = MockOsGuard::take_ops();

        assert!(!larp_gpu::dispatch_presenter_message(
            next_presenter_hwnd,
            wm::WM_SETFOCUS,
            0,
            0,
        ));
        assert_eq!(raw_input_hwnd(), NEXT_PRESENTER_RAW);
        assert_eq!(
            MockOsGuard::take_ops(),
            vec![MockOsOp::RegisterRaw(NEXT_PRESENTER_RAW)]
        );

        assert!(larp_gpu::dispatch_presenter_message(
            next_presenter_hwnd,
            wm::WM_LBUTTONDOWN,
            1,
            0,
        ));
        assert!(mouse_captured());
        assert_eq!(CAPTURE_HWND.load(Ordering::Acquire), NEXT_PRESENTER_RAW);
        assert_eq!(
            MockOsGuard::take_ops(),
            vec![MockOsOp::ClipCenter(NEXT_PRESENTER_RAW)]
        );

        // WM_DESTROY clears RAW_INPUT_HWND even when MNK is temporarily disabled.
        MNK_LIVE_ENABLED.store(false, Ordering::Relaxed);
        assert!(!larp_gpu::dispatch_presenter_message(
            next_presenter_hwnd,
            wm::WM_DESTROY,
            0,
            0,
        ));
        assert_eq!(raw_input_hwnd(), 0);
    }

    #[cfg(windows)]
    #[test]
    fn per_thread_cursor_balances_across_thread_transfer_release_and_same_thread_retarget() {
        use std::sync::mpsc::sync_channel;
        use windows_sys::Win32::UI::WindowsAndMessaging as wm;

        let _guard = INPUT_TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let _mock = MockOsGuard::install();
        let _reset = CaptureStateReset::save_and_reset(false);

        const HWND_A: usize = 0x1101;
        const HWND_B: usize = 0x2202;

        enum Step {
            Capture(usize),
            Message(usize, u32),
            Release(usize),
            Quit,
        }

        std::thread::scope(|scope| {
            let (cmd_a_tx, cmd_a_rx) = sync_channel::<Step>(0);
            let (ack_a_tx, ack_a_rx) = sync_channel::<usize>(0);
            let (cmd_b_tx, cmd_b_rx) = sync_channel::<Step>(0);
            let (ack_b_tx, ack_b_rx) = sync_channel::<usize>(0);

            let handle_a = scope.spawn(move || {
                while let Ok(step) = cmd_a_rx.recv() {
                    match step {
                        Step::Capture(raw) => {
                            let h = raw as windows_sys::Win32::Foundation::HWND;
                            assert!(handle_window_message(h, wm::WM_LBUTTONDOWN, 1, 0));
                        }
                        Step::Message(raw, msg) => {
                            let h = raw as windows_sys::Win32::Foundation::HWND;
                            let _ = handle_window_message(h, msg, 0, 0);
                        }
                        Step::Release(raw) => {
                            let h = raw as windows_sys::Win32::Foundation::HWND;
                            assert!(!set_capture(h, false));
                        }
                        Step::Quit => break,
                    }
                    ack_a_tx.send(thread_hidden_by_hwnd()).unwrap();
                }
            });

            let handle_b = scope.spawn(move || {
                while let Ok(step) = cmd_b_rx.recv() {
                    match step {
                        Step::Capture(raw) => {
                            let h = raw as windows_sys::Win32::Foundation::HWND;
                            assert!(handle_window_message(h, wm::WM_LBUTTONDOWN, 1, 0));
                        }
                        Step::Message(raw, msg) => {
                            let h = raw as windows_sys::Win32::Foundation::HWND;
                            let _ = handle_window_message(h, msg, 0, 0);
                        }
                        Step::Release(raw) => {
                            let h = raw as windows_sys::Win32::Foundation::HWND;
                            assert!(!set_capture(h, false));
                        }
                        Step::Quit => break,
                    }
                    ack_b_tx.send(thread_hidden_by_hwnd()).unwrap();
                }
            });

            let tid_a = handle_a.thread().id();
            let tid_b = handle_b.thread().id();

            // 1. Thread A acquires capture for hwnd_a (hides cursor once on A).
            cmd_a_tx.send(Step::Capture(HWND_A)).unwrap();
            assert_eq!(ack_a_rx.recv().unwrap(), HWND_A);
            assert!(owns_capture(HWND_A));
            assert_eq!(MockOsGuard::thread_cursor_counts(tid_a), (1, 0));
            assert_eq!(MockOsGuard::thread_cursor_counts(tid_b), (0, 0));
            let _ = MockOsGuard::take_ops();

            // 2. Thread B transfers capture to hwnd_b: hides cursor once on B and posts WM_NULL to hwnd_a.
            cmd_b_tx.send(Step::Capture(HWND_B)).unwrap();
            assert_eq!(ack_b_rx.recv().unwrap(), HWND_B);
            assert!(owns_capture(HWND_B));
            assert!(!owns_capture(HWND_A));
            assert_eq!(
                MockOsGuard::take_ops(),
                vec![
                    MockOsOp::RegisterRaw(HWND_B),
                    MockOsOp::ClipCenter(HWND_B),
                    MockOsOp::HideCursor,
                    MockOsOp::PostCursorSync(HWND_A),
                ]
            );
            assert_eq!(MockOsGuard::thread_cursor_counts(tid_a), (1, 0));
            assert_eq!(MockOsGuard::thread_cursor_counts(tid_b), (1, 0));

            // 3. Thread A processes WM_NULL and reconciles ShowCursor back to balanced (1 == 1).
            cmd_a_tx.send(Step::Message(HWND_A, wm::WM_NULL)).unwrap();
            assert_eq!(ack_a_rx.recv().unwrap(), 0);
            assert_eq!(MockOsGuard::take_ops(), vec![MockOsOp::ShowCursor]);
            assert_eq!(MockOsGuard::thread_cursor_counts(tid_a), (1, 1));
            assert!(owns_capture(HWND_B));
            assert_eq!(MockOsGuard::thread_cursor_counts(tid_b), (1, 0));

            // 4. Thread B releases capture on focus loss and balances ShowCursor back to (1 == 1).
            cmd_b_tx.send(Step::Message(HWND_B, wm::WM_KILLFOCUS)).unwrap();
            assert_eq!(ack_b_rx.recv().unwrap(), 0);
            assert!(!mouse_captured());
            assert_eq!(
                MockOsGuard::take_ops(),
                vec![MockOsOp::Unclip, MockOsOp::ShowCursor]
            );
            assert_eq!(MockOsGuard::thread_cursor_counts(tid_b), (1, 1));

            // 5. Cross-thread release: Thread A captures hwnd_a, Thread B releases hwnd_a,
            //    emitting PostCursorSync(HWND_A) without corrupting B's ShowCursor count.
            cmd_a_tx.send(Step::Capture(HWND_A)).unwrap();
            assert_eq!(ack_a_rx.recv().unwrap(), HWND_A);
            assert_eq!(MockOsGuard::thread_cursor_counts(tid_a), (2, 1));
            let _ = MockOsGuard::take_ops();

            cmd_b_tx.send(Step::Release(HWND_A)).unwrap();
            assert_eq!(ack_b_rx.recv().unwrap(), 0);
            assert!(!mouse_captured());
            assert_eq!(
                MockOsGuard::take_ops(),
                vec![MockOsOp::Unclip, MockOsOp::PostCursorSync(HWND_A)]
            );
            assert_eq!(MockOsGuard::thread_cursor_counts(tid_b), (1, 1));

            cmd_a_tx.send(Step::Message(HWND_A, wm::WM_NULL)).unwrap();
            assert_eq!(ack_a_rx.recv().unwrap(), 0);
            assert_eq!(MockOsGuard::thread_cursor_counts(tid_a), (2, 2));

            cmd_a_tx.send(Step::Quit).unwrap();
            cmd_b_tx.send(Step::Quit).unwrap();
        });

        // 6. Same-thread transfer hwnd_a -> hwnd_b does NOT double-hide and does NOT unhide
        //    on stray messages for hwnd_a while hwnd_b holds capture.
        let tid_main = std::thread::current().id();
        let hwnd_a = HWND_A as windows_sys::Win32::Foundation::HWND;
        let hwnd_b = HWND_B as windows_sys::Win32::Foundation::HWND;
        let _ = MockOsGuard::take_ops();

        assert!(handle_window_message(hwnd_a, wm::WM_LBUTTONDOWN, 1, 0));
        assert_eq!(thread_hidden_by_hwnd(), HWND_A);
        assert_eq!(MockOsGuard::thread_cursor_counts(tid_main), (1, 0));
        let _ = MockOsGuard::take_ops();

        assert!(handle_window_message(hwnd_b, wm::WM_LBUTTONDOWN, 1, 0));
        assert!(owns_capture(HWND_B));
        assert!(!owns_capture(HWND_A));
        assert_eq!(thread_hidden_by_hwnd(), HWND_B);
        assert_eq!(MockOsGuard::thread_cursor_counts(tid_main), (1, 0));
        assert_eq!(
            MockOsGuard::take_ops(),
            vec![MockOsOp::RegisterRaw(HWND_B), MockOsOp::ClipCenter(HWND_B)]
        );

        // Stray messages on hwnd_a on the same thread must not unhide hwnd_b's cursor.
        assert!(!handle_window_message(hwnd_a, wm::WM_NULL, 0, 0));
        assert!(!handle_window_message(hwnd_a, wm::WM_MOUSEMOVE, 0, 0));
        assert!(!handle_window_message(hwnd_a, wm::WM_KILLFOCUS, 0, 0));
        assert!(owns_capture(HWND_B));
        assert_eq!(thread_hidden_by_hwnd(), HWND_B);
        assert_eq!(MockOsGuard::thread_cursor_counts(tid_main), (1, 0));
        assert!(MockOsGuard::take_ops().is_empty());

        assert!(!handle_window_message(hwnd_b, wm::WM_KILLFOCUS, 0, 0));
        assert!(!mouse_captured());
        assert_eq!(thread_hidden_by_hwnd(), 0);
        assert_eq!(MockOsGuard::thread_cursor_counts(tid_main), (1, 1));
    }

    #[cfg(windows)]
    #[test]
    fn raw_input_hwnd_serializes_concurrent_registrations_and_teardowns() {
        use std::sync::Barrier;

        let _guard = INPUT_TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let _mock = MockOsGuard::install();
        let _reset = CaptureStateReset::save_and_reset(false);

        let in_flight = Arc::new(AtomicUsize::new(0));
        let max_in_flight = Arc::new(AtomicUsize::new(0));
        let overlap_violations = Arc::new(AtomicUsize::new(0));
        let call_seq = Arc::new(AtomicUsize::new(0));
        let os_registered = Arc::new(AtomicUsize::new(0));

        {
            let in_flight = Arc::clone(&in_flight);
            let max_in_flight = Arc::clone(&max_in_flight);
            let overlap_violations = Arc::clone(&overlap_violations);
            let call_seq = Arc::clone(&call_seq);
            let os_registered = Arc::clone(&os_registered);
            MockOsGuard::set_register_hook(Some(Arc::new(move |hwnd| {
                let active = in_flight.fetch_add(1, Ordering::SeqCst) + 1;
                max_in_flight.fetch_max(active, Ordering::SeqCst);
                if active != 1 {
                    overlap_violations.fetch_add(1, Ordering::SeqCst);
                }
                std::thread::yield_now();
                let seq = call_seq.fetch_add(1, Ordering::SeqCst);
                let ok = (seq + hwnd) % 3 != 1;
                if ok {
                    os_registered.store(hwnd, Ordering::SeqCst);
                }
                in_flight.fetch_sub(1, Ordering::SeqCst);
                ok
            })));
        }

        // Null HWND never enters OS registration or mutates tracked state.
        assert!(!register_raw_mouse_for(0));
        assert!(!clear_raw_input_hwnd(0));
        assert_eq!(call_seq.load(Ordering::SeqCst), 0);

        const HWNDS: [usize; 4] = [0x4101, 0x4202, 0x4303, 0x4404];
        let barrier = Barrier::new(HWNDS.len());

        // Phase 1: concurrent register_raw_mouse_for + clear_raw_input_hwnd across 4 threads.
        std::thread::scope(|scope| {
            for (idx, &my_hwnd) in HWNDS.iter().enumerate() {
                let barrier = &barrier;
                scope.spawn(move || {
                    barrier.wait();
                    for step in 0..96usize {
                        let candidate = HWNDS[(idx + step) % HWNDS.len()];
                        if step % 3 == 2 {
                            let _ = clear_raw_input_hwnd(candidate);
                        } else {
                            let _ = register_raw_mouse_for(my_hwnd);
                        }
                    }
                });
            }
        });

        assert_eq!(overlap_violations.load(Ordering::SeqCst), 0);
        assert_eq!(max_in_flight.load(Ordering::SeqCst), 1);
        let tracked_after_mixed = raw_input_hwnd();
        assert!(
            tracked_after_mixed == 0
                || tracked_after_mixed == os_registered.load(Ordering::SeqCst)
        );

        // Phase 2: concurrent register_raw_mouse_for without clears must converge to the
        // exact last successful OS registration target.
        std::thread::scope(|scope| {
            for &my_hwnd in &HWNDS {
                let barrier = &barrier;
                scope.spawn(move || {
                    barrier.wait();
                    for _ in 0..64 {
                        let _ = register_raw_mouse_for(my_hwnd);
                    }
                });
            }
        });

        assert_eq!(overlap_violations.load(Ordering::SeqCst), 0);
        assert_eq!(max_in_flight.load(Ordering::SeqCst), 1);
        let final_os_target = os_registered.load(Ordering::SeqCst);
        assert_ne!(final_os_target, 0);
        assert_eq!(raw_input_hwnd(), final_os_target);

        // Phase 3: clearing a non-owning HWND preserves the tracked target; clearing the
        // active target resets it to 0.
        let non_owner = HWNDS
            .into_iter()
            .find(|&h| h != final_os_target)
            .unwrap();
        assert!(!clear_raw_input_hwnd(non_owner));
        assert_eq!(raw_input_hwnd(), final_os_target);
        assert!(clear_raw_input_hwnd(final_os_target));
        assert_eq!(raw_input_hwnd(), 0);
    }

    #[cfg(windows)]
    #[test]
    fn failed_raw_input_retarget_preserves_prior_capture_and_wm_input_ignores_non_owner() {
        use windows_sys::Win32::UI::WindowsAndMessaging as wm;

        let _guard = INPUT_TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let _mock = MockOsGuard::install();
        let _reset = CaptureStateReset::save_and_reset(false);

        const HWND_A: usize = 0x5101;
        const HWND_B: usize = 0x5202;
        let hwnd_a = HWND_A as windows_sys::Win32::Foundation::HWND;
        let hwnd_b = HWND_B as windows_sys::Win32::Foundation::HWND;

        // hwnd_a acquires capture cleanly.
        assert!(handle_window_message(hwnd_a, wm::WM_LBUTTONDOWN, 1, 0));
        assert!(mouse_captured());
        assert!(owns_capture(HWND_A));
        assert!(!owns_capture(HWND_B));
        assert_eq!(raw_input_hwnd(), HWND_A);
        assert_eq!(thread_hidden_by_hwnd(), HWND_A);
        let _ = MockOsGuard::take_ops();

        // Simulate RegisterRawInputDevices failing when attempting to transfer to hwnd_b.
        MockOsGuard::set_register_result(false);
        assert!(!set_capture(std::ptr::null_mut(), true));
        assert!(!set_capture(hwnd_b, true));
        // WM_LBUTTONDOWN on hwnd_b must NOT swallow the click or latch MB_LEFT on failure.
        assert!(!handle_window_message(hwnd_b, wm::WM_LBUTTONDOWN, 1, 0));

        assert!(mouse_captured());
        assert!(owns_capture(HWND_A));
        assert!(!owns_capture(HWND_B));
        assert_eq!(capture_hwnd(), HWND_A);
        assert_eq!(raw_input_hwnd(), HWND_A);
        assert_eq!(thread_hidden_by_hwnd(), HWND_A);
        assert_eq!(MOUSE_BUTTONS.load(Ordering::Relaxed) & MB_LEFT, 0);
        assert_eq!(
            MockOsGuard::take_ops(),
            vec![MockOsOp::RegisterRaw(HWND_B), MockOsOp::RegisterRaw(HWND_B)]
        );

        // WM_INPUT arriving on non-owner hwnd_b (or null HWND) is ignored while hwnd_a owns capture.
        MockOsGuard::set_raw_mouse_delta(Some((18, -11)));
        RAW_MOTION.store(0, Ordering::Relaxed);

        assert!(!handle_window_message(hwnd_a, wm::WM_MOUSEMOVE, 0, (25 << 16) | 50));
        assert_eq!(pending_motion(), (0, 0));
        assert!(!handle_window_message(hwnd_b, wm::WM_INPUT, 0, 0xCAFE));
        assert!(!handle_window_message(
            std::ptr::null_mut(),
            wm::WM_INPUT,
            0,
            0xCAFE,
        ));
        assert_eq!(pending_motion(), (0, 0));

        // WM_INPUT arriving on owning hwnd_a accumulates relative motion normally.
        assert!(!handle_window_message(hwnd_a, wm::WM_INPUT, 0, 0xCAFE));
        assert_eq!(pending_motion(), (18, -11));

        // Also verify uncaptured click when RegisterRawInputDevices fails falls through unhandled.
        assert!(!set_capture(hwnd_a, false));
        let _ = MockOsGuard::take_ops();
        assert!(!handle_window_message(hwnd_b, wm::WM_LBUTTONDOWN, 1, 0));
        assert!(!mouse_captured());
        assert_eq!(capture_hwnd(), 0);
        assert_eq!(thread_hidden_by_hwnd(), 0);
        assert_eq!(MockOsGuard::take_ops(), vec![MockOsOp::RegisterRaw(HWND_B)]);
    }

    #[test]
    fn a_raw_packet_is_taken_together_not_split() {
        let _guard = INPUT_TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        // #5954: with the two old statics, a poll after the X update and
        // before the Y update delivered (18, 0) then (0, -11). One packed
        // word: a poll before the packet lands sees nothing, after it
        // sees both axes, and concurrent packets accumulate.
        RAW_MOTION.store(0, Ordering::Relaxed);
        assert_eq!(take_raw_motion(), (0, 0));
        add_raw_motion(18, -11);
        assert_eq!(take_raw_motion(), (18, -11));
        assert_eq!(take_raw_motion(), (0, 0));
        add_raw_motion(1, 2);
        add_raw_motion(3, 4);
        assert_eq!(take_raw_motion(), (4, 6));
        // Concurrent producers, taken from while they run: every packet
        // lands exactly once. The assertion is on the drained total
        // after joining, never on timing.
        const PRODUCERS: i32 = 4;
        const PACKETS: i32 = 250;
        let producers: Vec<_> = (0..PRODUCERS)
            .map(|_| {
                std::thread::spawn(|| {
                    for _ in 0..PACKETS {
                        add_raw_motion(1, -1);
                    }
                })
            })
            .collect();
        let mut taken = (0i32, 0i32);
        while producers.iter().any(|p| !p.is_finished()) {
            let (x, y) = take_raw_motion();
            taken.0 += x;
            taken.1 += y;
        }
        for p in producers {
            p.join().unwrap();
        }
        let (x, y) = take_raw_motion();
        taken.0 += x;
        taken.1 += y;
        assert_eq!(taken, (PRODUCERS * PACKETS, -PRODUCERS * PACKETS));
        assert_eq!(take_raw_motion(), (0, 0));
    }

    #[cfg(windows)]
    #[test]
    fn disabled_mnk_releases_capture_only_for_owning_hwnd() {
        use windows_sys::Win32::UI::WindowsAndMessaging as wm;

        let _guard = INPUT_TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let _mock = MockOsGuard::install();
        let _reset = CaptureStateReset::save_and_reset(false);

        const HWND_A: usize = 0x6101;
        const HWND_B: usize = 0x6202;
        let hwnd_a = HWND_A as windows_sys::Win32::Foundation::HWND;
        let hwnd_b = HWND_B as windows_sys::Win32::Foundation::HWND;

        assert!(handle_window_message(hwnd_a, wm::WM_LBUTTONDOWN, 1, 0));
        assert!(owns_capture(HWND_A));
        assert_eq!(thread_hidden_by_hwnd(), HWND_A);
        let _ = MockOsGuard::take_ops();

        // Disable KB+M live: messages on non-owning hwnd_b must NOT drop hwnd_a's capture.
        MNK_LIVE_ENABLED.store(false, Ordering::Relaxed);
        assert!(!mnk_enabled());

        assert!(!handle_window_message(hwnd_b, wm::WM_MOUSEMOVE, 0, 0));
        assert!(!handle_window_message(hwnd_b, wm::WM_KILLFOCUS, 0, 0));
        assert!(!handle_window_message(hwnd_b, wm::WM_ACTIVATE, 0, 0));
        assert!(mouse_captured());
        assert!(owns_capture(HWND_A));
        assert_eq!(capture_hwnd(), HWND_A);
        assert_eq!(thread_hidden_by_hwnd(), HWND_A);
        assert!(MockOsGuard::take_ops().is_empty());

        // A message on owning hwnd_a releases capture cleanly.
        assert!(!handle_window_message(hwnd_a, wm::WM_MOUSEMOVE, 0, 0));
        assert!(!mouse_captured());
        assert!(!owns_capture(HWND_A));
        assert_eq!(capture_hwnd(), 0);
        assert_eq!(thread_hidden_by_hwnd(), 0);
        assert_eq!(
            MockOsGuard::take_ops(),
            vec![MockOsOp::Unclip, MockOsOp::ShowCursor]
        );
    }

    #[test]
    fn flight_claimed_mouse_trigger_and_ijkl_do_not_bleed_into_throttle_or_camera() {
        let map = parse_ini_text(
            "flight_throttle_up = W\n\
             flight_pitch_down = I\n\
             flight_pitch_up = K\n\
             flight_roll_left = A, J\n\
             flight_roll_right = D, L\n\
             flight_yaw_left = X\n\
             flight_fire = SPACE, MOUSE1\n",
        );
        let cfg = build_bindings(&map);

        // On foot: LMB still drives RT via the hard fallback, and shoot_key (X) drives RT.
        assert_eq!(trigger_for_seat(&[], MB_LEFT, cfg.right_trigger_vk, MB_LEFT, 0x01, false, &cfg.flight), 1.0);
        assert_eq!(trigger_for_seat(&[ks(b'X')], 0, cfg.right_trigger_vk, MB_LEFT, 0x01, false, &cfg.flight), 1.0);

        // Flying: LMB claimed by flight_fire and X claimed by flight_yaw_left do not bleed into RT,
        // while unclaimed RMB still drives LT.
        assert_eq!(trigger_for_seat(&[], MB_LEFT, cfg.right_trigger_vk, MB_LEFT, 0x01, true, &cfg.flight), 0.0);
        assert_eq!(trigger_for_seat(&[ks(b'X')], 0, cfg.right_trigger_vk, MB_LEFT, 0x01, true, &cfg.flight), 0.0);
        assert_eq!(trigger_for_seat(&[], MB_RIGHT, cfg.left_trigger_vk, MB_RIGHT, 0x02, true, &cfg.flight), 1.0);

        // I/J/K/L drive the right-stick fallback on foot, but not while claimed by flight keys.
        assert_eq!(keyboard_right_stick(&cfg, &[ks(b'I')], 0, false), (0.0, 1.0));
        assert_eq!(keyboard_right_stick(&cfg, &[ks(b'I')], 0, true), (0.0, 0.0));
        assert_eq!(keyboard_right_stick(&cfg, &[ks(b'J')], 0, true), (0.0, 0.0));
        assert_eq!(keyboard_right_stick(&cfg, &[ks(b'K')], 0, true), (0.0, 0.0));
        assert_eq!(keyboard_right_stick(&cfg, &[ks(b'L')], 0, true), (0.0, 0.0));
    }

    #[test]
    fn alt_system_chords_do_not_leak_into_buttons_or_stick_drag() {
        let mut map = preset_entries(Profile::Classic);
        map.insert("dpad_up".to_owned(), "F4".to_owned());
        map.insert("right_stick_mouse".to_owned(), "ALT".to_owned());
        map.insert("left_stick_drag".to_owned(), "ALT".to_owned());
        map.insert("right_stick_drag".to_owned(), "ALT".to_owned());
        let cfg = build_bindings(&map);

        for (chord_vk, standalone_button) in [(0x0D, A), (0x09, LEFT_SHOULDER), (0x73, UP)] {
            // Left/right Alt + Enter/Tab/F4 suppress both pad buttons and stick holds/drags.
            for alt_vk in [0xA4, 0xA5] {
                let chord = [ks(alt_vk), ks(chord_vk)];
                assert_eq!(eval_buttons(&cfg, &chord, 0, Seat::None, false, true), 0);
                assert_eq!(
                    mouse_stick_holds(&cfg, &chord, 0, true, true, false),
                    (false, false, false),
                );
            }
            // Standalone Enter / Tab / F4 still emit their bound pad button.
            assert_eq!(
                eval_buttons(&cfg, &[ks(chord_vk)], 0, Seat::None, false, true),
                standalone_button,
            );
        }

        // Standalone Left/Right Alt activates right-stick mouse and stick drags normally.
        for alt_vk in [0xA4, 0xA5] {
            assert_eq!(
                mouse_stick_holds(&cfg, &[ks(alt_vk)], 0, true, true, false),
                (true, true, true),
            );
        }

        // Non-Alt drag bindings (e.g. MOUSE4 / R) also yield while an Alt system chord is held.
        let mut non_alt_drag = preset_entries(Profile::Classic);
        non_alt_drag.insert("left_stick_drag".to_owned(), "MOUSE4".to_owned());
        non_alt_drag.insert("right_stick_drag".to_owned(), "R".to_owned());
        let cfg_non_alt = build_bindings(&non_alt_drag);
        assert_eq!(
            mouse_stick_holds(&cfg_non_alt, &[ks(b'R')], MB_X1, true, true, false),
            (false, true, true),
        );
        for chord_vk in [0x0D, 0x09, 0x73] {
            assert_eq!(
                mouse_stick_holds(&cfg_non_alt, &[ks(0xA4), ks(chord_vk), ks(b'R')], MB_X1, true, true, false),
                (false, false, false),
            );
        }
    }

    #[test]
    fn discard_motion_clears_drag_state_and_right_stick_mouse_flag() {
        let _guard = INPUT_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        RIGHT_STICK_MOUSE_ACTIVE.store(true, Ordering::Relaxed);
        *DRAG.lock().unwrap_or_else(|e| e.into_inner()) = DragSticks {
            left: Some((0.5, -0.5)),
            right: Some((-0.8, 0.4)),
            right_newest: false,
        };
        discard_motion();
        assert!(!RIGHT_STICK_MOUSE_ACTIVE.load(Ordering::Relaxed));
        assert_eq!(*DRAG.lock().unwrap_or_else(|e| e.into_inner()), DragSticks::default());
    }

    #[test]
    fn discard_motion_clears_smooth_steering_state() {
        let _guard = test_lock();
        let prev = *STEER.lock().unwrap_or_else(|e| e.into_inner());
        *STEER.lock().unwrap_or_else(|e| e.into_inner()) = SteerState { raw: 0.85, last_us: 1_000_000 };
        discard_motion();
        assert_eq!(*STEER.lock().unwrap_or_else(|e| e.into_inner()), SteerState::default());
        *STEER.lock().unwrap_or_else(|e| e.into_inner()) = prev;
    }

    #[test]
    fn wheel_scroll_steps_radial_panels_when_enabled_and_wheel_open() {
        // Default off: always D-pad Left / Right regardless of wheel_open.
        assert_eq!(wheel_scroll_buttons(1, false, false), LEFT);
        assert_eq!(wheel_scroll_buttons(-1, false, false), RIGHT);
        assert_eq!(wheel_scroll_buttons(1, true, false), LEFT);
        assert_eq!(wheel_scroll_buttons(-1, true, false), RIGHT);
        assert_eq!(wheel_scroll_buttons(0, true, true), 0);

        // Enabled: D-pad outside radial wheel, LB/RB while radial wheel is open.
        assert_eq!(wheel_scroll_buttons(1, false, true), LEFT);
        assert_eq!(wheel_scroll_buttons(-1, false, true), RIGHT);
        assert_eq!(wheel_scroll_buttons(1, true, true), LEFT_SHOULDER);
        assert_eq!(wheel_scroll_buttons(-1, true, true), RIGHT_SHOULDER);
    }

    #[test]
    fn smooth_steering_ramps_progressively_and_reaches_full_lock() {
        let mut s = SteerState::default();
        // First 16 ms tick clears dead zone with a gentle nudge, not instant full lock.
        let first = step_smooth_steering(&mut s, 1.0, 1_000_000, 120.0);
        assert!(first > DRAG_DEAD_ZONE && first < 0.45, "first tick should be gentle: {first}");

        // Stepping in 16 ms increments monotonically increases toward full lock.
        let mut prev = first;
        let mut t = 1_000_000;
        for _ in 0..35 {
            t += 16_000;
            let cur = step_smooth_steering(&mut s, 1.0, t, 120.0);
            assert!(cur >= prev && cur <= 1.0);
            prev = cur;
        }
        assert!(prev > 0.98, "holding key should reach near full lock: {prev}");
    }

    #[test]
    fn smooth_steering_releases_faster_than_attack_and_snaps_to_zero() {
        let mut attack = SteerState::default();
        let _ = step_smooth_steering(&mut attack, 1.0, 1_000_000, 120.0);
        let _ = step_smooth_steering(&mut attack, 1.0, 1_066_000, 120.0);
        let attack_delta = attack.raw;

        let mut release = SteerState { raw: 1.0, last_us: 1_000_000 };
        let _ = step_smooth_steering(&mut release, 0.0, 1_066_000, 120.0);
        let release_delta = 1.0 - release.raw;
        assert!(release_delta > attack_delta, "release ({release_delta}) should outpace attack ({attack_delta})");

        let mut t = 1_066_000;
        let mut out = 1.0;
        for _ in 0..30 {
            t += 16_000;
            out = step_smooth_steering(&mut release, 0.0, t, 120.0);
        }
        assert_eq!(out, 0.0);
        assert_eq!(release.raw, 0.0);
    }

    #[test]
    fn smooth_steering_counter_steer_crosses_zero_quickly() {
        let mut s = SteerState { raw: 0.85, last_us: 1_000_000 };
        // At tau=120 ms, target=-1.0 from +0.85 crosses zero in ~74 ms.
        let mut t = 1_000_000;
        let mut out = 1.0;
        for _ in 0..5 {
            t += 16_000;
            out = step_smooth_steering(&mut s, -1.0, t, 120.0);
        }
        assert!(out < 0.0, "counter-steer should cross zero within 80 ms: {out}");
    }

    #[test]
    fn smooth_steering_resets_after_idle_gap_and_preserves_profile() {
        let mut s = SteerState { raw: 0.9, last_us: 1_000_000 };
        // Gap > 250 ms resets stale steering rather than decaying from old state.
        let out = step_smooth_steering(&mut s, 0.0, 1_500_000, 120.0);
        assert_eq!(out, 0.0);
        assert_eq!(s.raw, 0.0);

        let mut entries = parse_ini_text("profile = classic\nsmooth_steering = 1\n");
        let _ = load_profile(&mut String::new(), &mut entries);
        assert_eq!(infer_profile(&entries), Profile::Classic);

        // Blanks explicitly disable; quoted words stay unstripped (matching `switch::on_off`).
        for blank in ["", "   ", "\t\r\n"] {
            assert_eq!(parse_smooth_steering_ms(blank), None, "{blank:?}");
        }
        for quoted in ["\"1\"", "\"on\"", "\"0\"", "\"off\"", "\"160\"", "\"\""] {
            assert_eq!(parse_smooth_steering_ms(quoted), None, "{quoted:?}");
        }
        assert_eq!(parse_smooth_steering_ms(" 0 "), None);
        assert_eq!(parse_smooth_steering_ms("0\r"), None);
        assert_eq!(parse_smooth_steering_ms("OFF"), None);
        assert_eq!(parse_smooth_steering_ms("false"), None);
        assert_eq!(parse_smooth_steering_ms("no"), None);
        assert_eq!(parse_smooth_steering_ms(" 1 "), Some(DEFAULT_STEERING_RAMP_MS));
        assert_eq!(parse_smooth_steering_ms("1\r"), Some(DEFAULT_STEERING_RAMP_MS));
        assert_eq!(parse_smooth_steering_ms("on"), Some(DEFAULT_STEERING_RAMP_MS));
        assert_eq!(parse_smooth_steering_ms("YES"), Some(DEFAULT_STEERING_RAMP_MS));
        assert_eq!(parse_smooth_steering_ms("true"), Some(DEFAULT_STEERING_RAMP_MS));
        assert_eq!(parse_smooth_steering_ms("160"), Some(160.0));
        assert_eq!(parse_smooth_steering_ms("10"), Some(MIN_STEERING_RAMP_MS));
        assert_eq!(parse_smooth_steering_ms("0.5"), Some(MIN_STEERING_RAMP_MS));
        assert_eq!(parse_smooth_steering_ms("900"), Some(MAX_STEERING_RAMP_MS));
        assert_eq!(parse_smooth_steering_ms("-5"), None);
        assert_eq!(parse_smooth_steering_ms("garbage"), None);
    }

    #[test]
    fn smooth_steering_gate_applies_only_while_driving_and_resets_otherwise() {
        // Active only in driver seat without wheel/map/left-drag.
        let mut s = SteerState::default();
        let out = apply_smooth_steering_gate(&mut s, 1.0, 1_000_000, 120.0, true, false, false, false);
        assert!(out > DRAG_DEAD_ZONE && out < 1.0, "expected ramped output, got {out}");
        assert!(s.raw > 0.0);

        // Leaving driver seat passes binary input through and clears filter state.
        let out = apply_smooth_steering_gate(&mut s, 1.0, 1_016_000, 120.0, false, false, false, false);
        assert_eq!(out, 1.0);
        assert_eq!(s.raw, 0.0);
        assert_eq!(s.last_us, 0);

        // Weapon wheel, map overlay, and mouse left-drag each bypass and reset state.
        for (wheel, map, drag) in [(true, false, false), (false, true, false), (false, false, true)] {
            s = SteerState { raw: 0.75, last_us: 1_000_000 };
            let out = apply_smooth_steering_gate(&mut s, -1.0, 1_016_000, 120.0, true, wheel, map, drag);
            assert_eq!(out, -1.0);
            assert_eq!(s.raw, 0.0);
            assert_eq!(s.last_us, 0);
        }

        // Disabled by default: smooth_steering_ms() returns None when bits are 0
        // and skips evaluating the clock callback.
        let _guard = test_lock();
        let prev = SMOOTH_STEERING_MS_BITS.swap(0, Ordering::Relaxed);
        assert_eq!(smooth_steering_ms(), None);
        let mut clock_called = false;
        let out = poll_smooth_steering_with_hook(
            0.75,
            || {
                clock_called = true;
                1_000_000
            },
            true,
            false,
            false,
            false,
            || {},
        );
        assert_eq!(out, 0.75);
        assert!(!clock_called);
        SMOOTH_STEERING_MS_BITS.store(prev, Ordering::Relaxed);
    }

    #[test]
    fn smooth_steering_disable_clears_stale_filter_state() {
        let _guard = test_lock();
        let prev_bits = SMOOTH_STEERING_MS_BITS.load(Ordering::Relaxed);
        let prev_steer = *STEER.lock().unwrap_or_else(|e| e.into_inner());

        set_smooth_steering_ms(Some(DEFAULT_STEERING_RAMP_MS));
        *STEER.lock().unwrap_or_else(|e| e.into_inner()) = SteerState { raw: 0.85, last_us: 1_000_000 };

        // Disabling on config reload clears STEER so re-enabling within STEER_GAP_RESET_US starts fresh.
        set_smooth_steering_ms(None);
        assert_eq!(smooth_steering_ms(), None);
        assert_eq!(*STEER.lock().unwrap_or_else(|e| e.into_inner()), SteerState::default());

        set_smooth_steering_ms(Some(DEFAULT_STEERING_RAMP_MS));
        let mut s = STEER.lock().unwrap_or_else(|e| e.into_inner());
        let out = apply_smooth_steering_gate(&mut s, 0.0, 1_016_000, DEFAULT_STEERING_RAMP_MS, true, false, false, false);
        assert_eq!(out, 0.0);
        assert_eq!(s.raw, 0.0);

        *s = prev_steer;
        drop(s);
        SMOOTH_STEERING_MS_BITS.store(prev_bits, Ordering::Release);
    }

    #[test]
    fn smooth_steering_concurrent_disable_during_poll_keeps_state_reset() {
        let _guard = test_lock();
        let prev_bits = SMOOTH_STEERING_MS_BITS.load(Ordering::Relaxed);
        let prev_steer = *STEER.lock().unwrap_or_else(|e| e.into_inner());

        set_smooth_steering_ms(Some(DEFAULT_STEERING_RAMP_MS));
        *STEER.lock().unwrap_or_else(|e| e.into_inner()) = SteerState { raw: 0.85, last_us: 1_000_000 };

        let paused = Arc::new(std::sync::Barrier::new(2));
        let resume = Arc::new(std::sync::Barrier::new(2));
        let paused_worker = Arc::clone(&paused);
        let resume_worker = Arc::clone(&resume);

        let handle = std::thread::spawn(move || {
            poll_smooth_steering_with_hook(1.0, || 1_016_000, true, false, false, false, move || {
                paused_worker.wait();
                resume_worker.wait();
            })
        });

        // Wait until the poll thread passed its outer enabled check, then disable before it locks STEER.
        paused.wait();
        set_smooth_steering_ms(None);
        resume.wait();

        let out = handle.join().expect("poll worker should not panic");
        assert_eq!(out, 1.0);
        assert_eq!(*STEER.lock().unwrap_or_else(|e| e.into_inner()), SteerState::default());

        *STEER.lock().unwrap_or_else(|e| e.into_inner()) = prev_steer;
        SMOOTH_STEERING_MS_BITS.store(prev_bits, Ordering::Release);
    }

    #[test]
    fn soft_trigger_modifier_scales_active_triggers_and_parses_config() {
        let mut lt = 1.0_f32;
        let mut rt = 1.0_f32;
        apply_soft_trigger(false, 0.45, &mut lt, &mut rt);
        assert_eq!((lt, rt), (1.0, 1.0));
        assert!(is_armed_aiming(true, false, Some(false), lt));

        apply_soft_trigger(true, 0.45, &mut lt, &mut rt);
        assert!((lt - 0.45).abs() < 1e-6);
        assert!((rt - 0.45).abs() < 1e-6);
        // Scale <= 0.5 stays below the 0.5 ADS threshold (ordinary look sensitivity).
        assert!(!is_armed_aiming(true, false, Some(false), lt));

        // Scale > 0.5 keeps ADS sensitivity active.
        let (mut lt_hi, mut rt_hi) = (1.0_f32, 0.0_f32);
        apply_soft_trigger(true, 0.60, &mut lt_hi, &mut rt_hi);
        assert!(is_armed_aiming(true, false, Some(false), lt_hi));

        let mut zero_lt = 0.0_f32;
        let mut one_rt = 1.0_f32;
        apply_soft_trigger(true, 0.01, &mut zero_lt, &mut one_rt);
        assert_eq!(zero_lt, 0.0);
        assert!((one_rt - 0.05).abs() < 1e-6);

        // Exposed in F10 -> Controls catalog, unbound by default.
        assert!(
            CONTROLS.iter().any(|m| m.key == "soft_trigger" && m.default_text == "none"),
            "soft_trigger must have a ControlMeta row"
        );

        let map = parse_ini_text("soft_trigger = V, MOUSE5\nsoft_trigger_scale = 0.65\n");
        let cfg = build_bindings(&map);
        assert_eq!(cfg.soft_trigger_vks, vec![b'V', 0x06]);
        assert!((parse_soft_trigger_scale(&map) - 0.65).abs() < 1e-6);
        // Claiming MOUSE5 prevents MB_X2 from also firing RIGHT_SHOULDER (RB).
        assert_eq!(eval_buttons(&cfg, &[], MB_X2, Seat::None, false, false) & RIGHT_SHOULDER, 0);

        let off = build_bindings(&parse_ini_text("soft_trigger = none\n"));
        assert!(off.soft_trigger_vks.is_empty());
    }

    #[test]
    fn radial_wheel_holds_sector_when_mouse_rests_and_never_snaps_to_center() {
        let mut slot = None;
        let range = radial_wheel_range(1.0);

        // Opening the wheel with no motion stays centered inside deadzone.
        let (out, closed) = advance_radial_wheel(&mut slot, true, 0.0, 0.0, range);
        assert_eq!(out, Some((0.0, 0.0)));
        assert!(!closed);

        // Micro-jitter inside RADIAL_WHEEL_DEADZONE stays centered.
        let (out, _) = advance_radial_wheel(&mut slot, true, 10.0, -5.0, range);
        assert_eq!(out, Some((0.0, 0.0)));

        // Flicking up-right selects the NE sector (mouse up = -dy -> +ry).
        let (out, _) = advance_radial_wheel(&mut slot, true, 120.0, -120.0, range);
        let (rx, ry) = out.expect("active wheel stick");
        assert!(rx > 0.5 && ry > 0.5, "expected NE sector, got ({rx}, {ry})");
        let len = rx.hypot(ry);
        assert!(len >= RADIAL_WHEEL_STICK_MIN && len <= 1.001, "len={len}");

        // Resting the mouse across many polls keeps the exact sector (no 40 ms snap-back).
        for _ in 0..50 {
            let (held, closed) = advance_radial_wheel(&mut slot, true, 0.0, 0.0, range);
            assert_eq!(held, Some((rx, ry)));
            assert!(!closed);
        }

        // Closing the wheel resets cleanly and signals `just_closed` once.
        let (out, closed) = advance_radial_wheel(&mut slot, false, 0.0, 0.0, range);
        assert_eq!(out, None);
        assert!(closed);
        assert_eq!(slot, None);
        let (out, closed) = advance_radial_wheel(&mut slot, false, 0.0, 0.0, range);
        assert_eq!(out, None);
        assert!(!closed);
    }

    #[test]
    fn radial_wheel_circular_sweep_glides_through_all_four_quadrants() {
        let mut slot = None;
        let range = radial_wheel_range(1.0);

        // Start at East (+x, 0)
        let (out, _) = advance_radial_wheel(&mut slot, true, range, 0.0, range);
        let (rx, ry) = out.unwrap();
        assert!(rx > 0.95 && ry.abs() < 0.05, "East: ({rx}, {ry})");

        // Sweep counter-clockwise: up -> North (0, +y)
        let (out, _) = advance_radial_wheel(&mut slot, true, -range, -range, range);
        let (rx, ry) = out.unwrap();
        assert!(rx.abs() < 0.05 && ry > 0.95, "North: ({rx}, {ry})");

        // Sweep to West (-x, 0)
        let (out, _) = advance_radial_wheel(&mut slot, true, -range, range, range);
        let (rx, ry) = out.unwrap();
        assert!(rx < -0.95 && ry.abs() < 0.05, "West: ({rx}, {ry})");

        // Sweep to South (0, -y)
        let (out, _) = advance_radial_wheel(&mut slot, true, range, range, range);
        let (rx, ry) = out.unwrap();
        assert!(rx.abs() < 0.05 && ry < -0.95, "South: ({rx}, {ry})");
    }

    #[test]
    fn radial_wheel_range_scales_inversely_with_sensitivity_and_clamps() {
        assert!((radial_wheel_range(1.0) - RADIAL_WHEEL_BASE_COUNTS).abs() < 0.01);
        assert!(radial_wheel_range(2.0) < radial_wheel_range(1.0));
        assert!(radial_wheel_range(0.5) > radial_wheel_range(1.0));
        assert!(radial_wheel_range(100.0) >= 35.0);
        assert!(radial_wheel_range(0.01) <= 500.0);
    }

    #[test]
    fn radial_wheel_selector_yields_to_flight_mouse_and_rs_mouse_override() {
        assert!(radial_wheel_selector_active(true, true, false, false, false, false, false));
        assert!(!radial_wheel_selector_active(true, true, false, false, false, true, false));
        assert!(!radial_wheel_selector_active(true, true, false, false, false, false, true));
        assert!(!radial_wheel_selector_active(false, true, false, false, false, false, false));
        assert!(!radial_wheel_selector_active(true, false, false, false, false, false, false));
        assert!(!radial_wheel_selector_active(true, true, true, false, false, false, false));
    }

    #[test]
    fn radial_wheel_inactive_fast_path_skips_mutex_and_clears_once_on_close() {
        let _test_guard = INPUT_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        clear_radial_wheel();
        assert!(!RADIAL_WHEEL_ACTIVE.load(Ordering::Acquire));

        // Hold the mutex on this thread: if the inactive fast path attempted to
        // lock `RADIAL_WHEEL`, this call would deadlock.
        let clear_gen = RADIAL_WHEEL_GEN.load(Ordering::Acquire);
        {
            let _held = RADIAL_WHEEL.lock().unwrap_or_else(|e| e.into_inner());
            assert_eq!(poll_radial_wheel(false, clear_gen, 12.0, -8.0), (None, false));
        }

        // Activating with a current generation acquires the mutex and sets the active flag.
        let (stick, closed) = poll_radial_wheel(true, clear_gen, 100.0, 0.0);
        assert!(stick.is_some());
        assert!(!closed);
        assert!(RADIAL_WHEEL_ACTIVE.load(Ordering::Acquire));

        // First inactive poll clears state once, reports `just_closed`, and resets the flag.
        assert_eq!(poll_radial_wheel(false, clear_gen, 0.0, 0.0), (None, true));
        assert!(!RADIAL_WHEEL_ACTIVE.load(Ordering::Acquire));

        // Subsequent inactive polls stay lock-free again.
        {
            let _held = RADIAL_WHEEL.lock().unwrap_or_else(|e| e.into_inner());
            assert_eq!(poll_radial_wheel(false, clear_gen, 0.0, 0.0), (None, false));
        }
    }

    #[test]
    fn radial_wheel_concurrent_clear_prevents_stale_poll_resurrection() {
        use std::sync::{Arc, Barrier};

        let _test_guard = INPUT_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        clear_radial_wheel();
        let stale_gen = RADIAL_WHEEL_GEN.load(Ordering::Acquire);

        let paused_before_lock = Arc::new(Barrier::new(2));
        let cleared = Arc::new(Barrier::new(2));
        let paused_worker = Arc::clone(&paused_before_lock);
        let cleared_worker = Arc::clone(&cleared);

        let worker = std::thread::spawn(move || {
            poll_radial_wheel_with_hook(true, stale_gen, 120.0, 0.0, || {
                // Simulate `mnk_pad` having snapshotted `active = true` and `stale_gen`,
                // then pausing before acquiring `RADIAL_WHEEL`.
                paused_worker.wait();
                cleared_worker.wait();
            })
        });

        // Wait until the poller has passed the fast path and is paused before locking,
        // then run a concurrent `clear_radial_wheel()` from another thread.
        paused_before_lock.wait();
        clear_radial_wheel();
        cleared.wait();

        let (stick, just_closed) = worker.join().expect("poller thread panicked");
        assert_eq!((stick, just_closed), (None, false));
        assert!(!RADIAL_WHEEL_ACTIVE.load(Ordering::Acquire));
        assert!(RADIAL_WHEEL.lock().unwrap_or_else(|e| e.into_inner()).is_none());

        // A subsequent poll with the post-clear generation still activates normally.
        let fresh_gen = RADIAL_WHEEL_GEN.load(Ordering::Acquire);
        let (stick, closed) = poll_radial_wheel(true, fresh_gen, 120.0, 0.0);
        assert!(stick.is_some());
        assert!(!closed);
        assert!(RADIAL_WHEEL_ACTIVE.load(Ordering::Acquire));
        clear_radial_wheel();
    }

    #[test]
    #[ignore = "microbenchmark: run in --release with -- --ignored --nocapture"]
    fn bench_radial_wheel_inactive_path() {
        use std::hint::black_box;
        use std::time::Instant;

        let _test_guard = INPUT_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        clear_radial_wheel();
        const ITERS: u64 = 10_000_000;

        let t0 = Instant::now();
        let mut acc_before = 0usize;
        for _ in 0..ITERS {
            let mut w = RADIAL_WHEEL.lock().unwrap_or_else(|e| e.into_inner());
            let (stick, closed) = advance_radial_wheel(
                &mut w,
                black_box(false),
                black_box(0.0),
                black_box(0.0),
                radial_wheel_range(look_sensitivity()),
            );
            acc_before += usize::from(stick.is_some()) + usize::from(closed);
        }
        let before_ns = t0.elapsed().as_nanos() as f64 / ITERS as f64;

        let t1 = Instant::now();
        let mut acc_after = 0usize;
        for _ in 0..ITERS {
            let clear_gen = RADIAL_WHEEL_GEN.load(Ordering::Acquire);
            let (stick, closed) = poll_radial_wheel(
                black_box(false),
                black_box(clear_gen),
                black_box(0.0),
                black_box(0.0),
            );
            acc_after += usize::from(stick.is_some()) + usize::from(closed);
        }
        let after_ns = t1.elapsed().as_nanos() as f64 / ITERS as f64;

        assert_eq!(acc_before, 0);
        assert_eq!(acc_after, 0);
        println!(
            "radial_wheel inactive path ({ITERS} iters): before={before_ns:.2} ns/poll (mutex+sensitivity), after={after_ns:.2} ns/poll (atomic fast path), speedup={:.1}x",
            before_ns / after_ns.max(0.001)
        );
    }

    /// The menu gate where `mnk_pad` applies it: at the wheel Classic PC's right
    /// Ctrl only leans and Modern PC's Space is the handbrake (A). With a pause or
    /// shop menu open, or the HUD unreadable, they press their bindings (Ctrl B,
    /// back; Space X). Without the HUD probe they stay vehicle keys.
    #[test]
    fn an_open_menu_gives_the_vehicle_keys_their_bindings() {
        use crate::mousehook::HudMenuState;

        let modern = build_bindings(&HashMap::new());
        let classic = build_bindings(&preset_entries(Profile::Classic));
        for (hud, menu) in [
            (HudMenuState::Closed, false),
            (HudMenuState::Unavailable, false),
            (HudMenuState::Open, true),
            (HudMenuState::Unknown, true),
        ] {
            let driving = driving_active(true, Seat::Driver, hud);
            let press = |b: &Bindings, vk: u8| {
                seat_buttons(
                    b,
                    &[ks(vk)],
                    0,
                    Seat::Driver,
                    driving,
                    false,
                    false,
                    false,
                    false,
                )
            };
            assert_eq!(
                press(&classic, 0xA3),
                if menu { B } else { 0 },
                "Classic Ctrl, {hud:?}"
            );
            assert_eq!(
                press(&modern, 0x20),
                if menu { X } else { A },
                "Modern Space, {hud:?}"
            );
        }
    }

    #[test]
    fn driving_active_yields_when_menu_or_shop_is_open() {
        use crate::mousehook::HudMenuState;
        use crate::vehicle::Seat;

        assert!(driving_active(true, Seat::Driver, HudMenuState::Closed));
        assert!(driving_active(
            true,
            Seat::Driver,
            HudMenuState::Unavailable
        ));
        assert!(!driving_active(true, Seat::Driver, HudMenuState::Open));
        assert!(!driving_active(true, Seat::Driver, HudMenuState::Unknown));
        assert!(driving_active(true, Seat::BoatDriver, HudMenuState::Closed));
        assert!(driving_active(
            true,
            Seat::BoatDriver,
            HudMenuState::Unavailable
        ));
        assert!(!driving_active(true, Seat::BoatDriver, HudMenuState::Open));
        assert!(!driving_active(
            true,
            Seat::BoatDriver,
            HudMenuState::Unknown
        ));
        assert!(!driving_active(false, Seat::Driver, HudMenuState::Closed));
        assert!(!driving_active(
            false,
            Seat::BoatDriver,
            HudMenuState::Closed
        ));
        assert!(!driving_active(true, Seat::None, HudMenuState::Closed));
    }

    #[test]
    fn radio_latch_composes_with_lb_gate_and_drops_on_unknown_hud_mid_hold() {
        use crate::mousehook::HudMenuState;
        use crate::vehicle::Seat;

        let _guard = INPUT_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let b = build_bindings(&preset_entries(Profile::Classic));
        let mut state = RadioLatchState::Idle;
        let driving = driving_active(true, Seat::Driver, HudMenuState::Closed);

        // 1. Q pressed first while driving -> arms Radio, emits D-pad Left.
        let r1 = advance_radio_latch(&mut state, driving, true, false);
        assert_eq!(state, RadioLatchState::Radio);
        assert!(r1);
        assert_eq!(
            eval_buttons_latched(&b, &[ks(b'Q')], 0, Seat::Driver, true, false, r1, false),
            LEFT,
        );

        // 2. Pressing Tab (LB) while Q stays held keeps D-pad Left latched so Tab + Q steps the wheel.
        let r2 = advance_radio_latch(&mut state, driving, true, true);
        assert_eq!(state, RadioLatchState::Radio);
        assert!(r2);
        assert_eq!(
            eval_buttons_latched(
                &b,
                &[ks(0x09), ks(b'Q')],
                0,
                Seat::Driver,
                true,
                false,
                r2,
                false,
            ),
            LEFT | LEFT_SHOULDER,
        );

        // 3. Releasing Q resets state to Idle.
        let r3 = advance_radio_latch(&mut state, driving, false, true);
        assert_eq!(state, RadioLatchState::Idle);
        assert!(!r3);

        // 4. Holding Tab (LB) first, pressing Q (Tab+Q), releasing ONLY Tab for one poll while Q stays
        //    held, then pressing Tab again: TabFirst sticks across the 1-poll LB gap so the second chord
        //    still emits LB + RB without Radio taking over.
        assert!(!advance_radio_latch(&mut state, driving, false, true));
        assert_eq!(state, RadioLatchState::Idle);
        let r4_chord = advance_radio_latch(&mut state, driving, true, true);
        assert_eq!(state, RadioLatchState::TabFirst);
        assert!(!r4_chord);
        assert_eq!(
            eval_buttons_latched(
                &b,
                &[ks(0x09), ks(b'Q')],
                0,
                Seat::Driver,
                true,
                false,
                r4_chord,
                false,
            ),
            LEFT_SHOULDER | RIGHT_SHOULDER,
        );
        let r4_gap = advance_radio_latch(&mut state, driving, true, false);
        assert_eq!(state, RadioLatchState::TabFirst);
        assert!(!r4_gap);
        let r4_second = advance_radio_latch(&mut state, driving, true, true);
        assert_eq!(state, RadioLatchState::TabFirst);
        assert!(!r4_second);
        assert_eq!(
            eval_buttons_latched(
                &b,
                &[ks(0x09), ks(b'Q')],
                0,
                Seat::Driver,
                true,
                false,
                r4_second,
                false,
            ),
            LEFT_SHOULDER | RIGHT_SHOULDER,
        );
        assert!(!advance_radio_latch(&mut state, driving, false, false));
        assert_eq!(state, RadioLatchState::Idle);

        // 5. Q-first hold gets interrupted mid-hold by HudMenuState::Unknown (e.g. pause/loading transition):
        //    transitions to TabFirst immediately and yields vehicle override.
        assert!(advance_radio_latch(&mut state, driving, true, false));
        let d_unknown = driving_active(true, Seat::Driver, HudMenuState::Unknown);
        assert!(!d_unknown);
        let r5 = advance_radio_latch(&mut state, d_unknown, true, true);
        assert_eq!(state, RadioLatchState::TabFirst);
        assert!(!r5);

        // 6. Returning to HudMenuState::Closed while Tab + Q (or Q alone) are still held must NOT re-arm Radio.
        let r6 = advance_radio_latch(&mut state, driving, true, true);
        assert_eq!(state, RadioLatchState::TabFirst);
        assert!(!r6);
        assert_eq!(
            eval_buttons_latched(
                &b,
                &[ks(0x09), ks(b'Q')],
                0,
                Seat::Driver,
                true,
                false,
                r6,
                false,
            ),
            LEFT_SHOULDER | RIGHT_SHOULDER,
        );

        // 7. discard_motion clears RADIO_WHEEL_LATCH back to Idle.
        RADIO_WHEEL_LATCH.store(RadioLatchState::Radio as u8, Ordering::Relaxed);
        discard_motion();
        assert_eq!(
            RADIO_WHEEL_LATCH.load(Ordering::Relaxed),
            RadioLatchState::Idle as u8
        );
    }
}
