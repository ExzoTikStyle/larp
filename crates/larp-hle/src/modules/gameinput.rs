//! `gameinput.dll`: input devices from the host. Gamepads (host slots 0-3)
//! come from SDL3 when its DLL is there and starts (`sdl`: XInput's pads
//! and the DualShock 4 and DualSense too), else from XInput (`host`);
//! while none is connected, the keyboard drives one
//! stand-in gamepad (`FALLBACK_BUTTONS`), and a pad that connects then goes
//! on the stand-in's device (`takeover`). The keyboard is a device of its own
//! too. A poll thread turns host state into readings (a new one per change)
//! and runs device callbacks on connect and disconnect. `LARP_INPUT_SCRIPT`
//! plays a script of presses on host slot 0 (`script`).
#![allow(non_snake_case)]
// Title code calls these through the objects, passing pointers the real API
// would trust.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::collections::VecDeque;
use std::ffi::c_void;
use std::ops::Deref;
use std::ptr::NonNull;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::{Condvar, LazyLock, Mutex, MutexGuard, PoisonError};
use std::thread::ThreadId;
use std::time::{Duration, Instant};

use super::xasync::{E_INVALIDARG, E_NOTIMPL};
use super::xgameruntime::{HRESULT, S_OK};
use crate::{HleExport, HleModule};

pub mod mouse;
pub(crate) mod actions;
mod connection;
mod drop_pause;
mod haptics;
mod taps;
mod pool;
mod takeover;
mod playstation;
mod ps5_trigger;
mod script;
mod sdl;
mod stats;

/// # Safety
/// `base` must be the mapped image identified by `hash`, before its threads start.
pub unsafe fn install_actions(hash: &str, base: usize) -> Result<(), String> {
    // SAFETY: startup supplies the mapped title image and its original hash.
    unsafe { actions::install(hash, base)?; }
    if mouse::direct_actions_active() {
        // SAFETY: the direct-action installer accepted the identified image before title startup.
        unsafe { connection::install(base)?; }
    }
    Ok(())
}

pub fn action_prompt_bindings() -> Vec<(u32, Vec<u32>)> { actions::prompt_bindings() }

pub(crate) fn map_mouse_input(vk: Option<u8>, wheel: i32, norm: [f32; 2]) {
    actions::map_mouse_input(vk, wheel, norm);
}

pub(crate) fn relative_look_counts(dx: f32, dy: f32) -> [f32; 2] {
    if mouse::direct_actions_active() { actions::camera_motion(dx, dy) } else { [dx, dy] }
}

pub fn keyboard_prompts_active() -> bool {
    mouse::direct_actions_active() && mouse::mnk_enabled()
        && action_keyboard_prompt_device(last_input())
}

fn action_keyboard_prompt_device(last: Option<LastInput>) -> bool {
    matches!(last, None | Some(LastInput::KeyboardMouse))
}

#[test]
fn action_prompt_device_follows_last_input_without_timing_out() {
    assert!(action_keyboard_prompt_device(None));
    assert!(action_keyboard_prompt_device(Some(LastInput::KeyboardMouse)));
    assert!(!action_keyboard_prompt_device(Some(LastInput::Pad)));
    assert!(!action_keyboard_prompt_device(Some(LastInput::PlayStationPad)));
    assert!(action_keyboard_prompt_device(Some(LastInput::KeyboardMouse)));
}
#[cfg(any(windows, test))]
mod touchpad;

/// Whether a PlayStation pad (DualSense, DualSense Edge, or DualShock 4) is connected over HID.
pub fn playstation_pad_present() -> bool {
    playstation::present()
}

/// Whether PlayStation capacitive touchpad world-map navigation should keep
/// the `mapmouse` camera hooks installed even under `LARP_CONTROLS=pad`.
pub(crate) fn playstation_touchpad_map_enabled() -> bool {
    playstation::touchpad_map_enabled()
}

/// Stops rumble and releases DualSense adaptive trigger resistance on all open
/// PlayStation pads before process exit (#875).
pub fn stop_playstation_rumble() -> bool {
    #[cfg(windows)]
    {
        playstation::stop_rumble()
    }
    #[cfg(not(windows))]
    {
        false
    }
}

/// Whether an XInput pad (an Xbox pad, or one a remapper shows as one) is in
/// any of the four slots right now. Asked once at start for the prompt style:
/// an empty slot can take up to ~67 ms to answer.
#[cfg(windows)]
pub fn xinput_pad_present() -> bool {
    use windows_sys::Win32::UI::Input::XboxController::{XINPUT_STATE, XInputGetState};
    (0..4u32).any(|slot| {
        let mut state = XINPUT_STATE::default();
        // SAFETY: room for the state.
        unsafe { XInputGetState(slot, &mut state) == 0 }
    })
}

#[cfg(not(windows))]
pub fn xinput_pad_present() -> bool {
    false
}

/// Installs the DualSense adaptive-trigger, R2 vehicle notch, PS5 rumble curve,
/// dynamic lightbar, and USB PadHaptics audio hooks, and registers a console
/// control handler so Ctrl+C / console close runs the orderly-shutdown hooks
/// and releases active triggers cleanly.
pub fn install_dualsense_triggers() {
    #[cfg(windows)]
    {
        playstation::install_hook();
        haptics::install();
        install_console_ctrl_handler();
    }
}

/// Updates the DualSense LED light bar colour live from the F10 menu
/// (`None` or `"dynamic"` returns control to the title's live light bar).
pub fn set_dualsense_lightbar(spec: Option<&str>) {
    playstation::set_live_lightbar(spec);
}

/// Toggles USB PadHaptics live from the F10 menu when the mixer hook is active.
/// Returns `false` if haptics was disabled at startup and requires a restart.
pub fn set_dualsense_haptics(mode: &str) -> bool {
    #[cfg(windows)]
    {
        haptics::set_live_mode(mode)
    }
    #[cfg(not(windows))]
    {
        let _ = mode;
        false
    }
}

/// Whether the PadHaptics mixer hook is installed for live toggling.
pub fn dualsense_haptics_live() -> bool {
    #[cfg(windows)]
    {
        haptics::is_hooked()
    }
    #[cfg(not(windows))]
    {
        false
    }
}

/// Updates the USB PadHaptics actuator gain live in dB from the F10 menu.
pub fn set_dualsense_haptics_gain_db(db: f32) {
    haptics::set_gain_db(db);
}

/// Updates the DualSense adaptive trigger effect intensity live from the F10 menu
/// (`"strong"`, `"medium"`, `"weak"`, or `"off"`).
pub fn set_dualsense_trigger_intensity(spec: &str) {
    playstation::set_live_trigger_intensity(spec);
}

/// Releases the pads and gives the overlay a bounded time to finish on
/// orderly exit. The run guard can also call this while unwinding.
pub fn shutdown() {
    if std::thread::panicking() {
        return shutdown_on_crash();
    }
    release_pads();
    #[cfg(windows)]
    larp_gpu::overlay::shutdown();
}

/// Signals the overlay without waiting for rasterization on fatal paths.
pub(super) fn shutdown_on_crash() {
    #[cfg(windows)]
    larp_gpu::overlay::request_stop();
    release_pads();
}

/// Releases DualSense adaptive triggers, stops PlayStation and XInput
/// rumble motors, and stops USB PadHaptics streaming.
fn release_pads() {
    #[cfg(windows)]
    {
        haptics::stop();
        playstation::stop_rumble();
        host::stop_xinput_rumble();
    }
}

/// What a console control event does before Windows' default handler ends
/// the process: for Ctrl+C (0), Ctrl+Break (1) and closing the console
/// window (2) it runs `orderly` (the orderly-shutdown hooks, so a run the
/// player ended is not taken for a crash at the next start), then `release`
/// (the pads). Other events (log-off, shut-down) do neither. Runs on the
/// thread Windows makes for the event: a panic in either step is caught
/// here, so the other step still runs and nothing unwinds into Windows.
#[cfg(any(windows, test))]
fn on_console_ctrl(ctrl_type: u32, orderly: impl FnOnce(), release: impl FnOnce()) {
    use std::panic::{AssertUnwindSafe, catch_unwind};
    if ctrl_type > 2 {
        return;
    }
    if catch_unwind(AssertUnwindSafe(orderly)).is_err() {
        tracing::warn!(
            "console control: an orderly-shutdown step panicked; the pads are still released"
        );
    }
    if catch_unwind(AssertUnwindSafe(release)).is_err() {
        tracing::warn!("console control: releasing the pads panicked");
    }
}

#[cfg(test)]
mod console_ctrl_tests {
    use super::on_console_ctrl;
    use std::cell::{Cell, RefCell};

    #[test]
    fn ctrl_c_break_and_close_run_the_orderly_shutdown_then_release_the_pads() {
        // Win32 CTRL_C_EVENT, CTRL_BREAK_EVENT, CTRL_CLOSE_EVENT.
        for ctrl_type in [0, 1, 2] {
            let order = RefCell::new(Vec::new());
            on_console_ctrl(
                ctrl_type,
                || order.borrow_mut().push("orderly"),
                || order.borrow_mut().push("release"),
            );
            assert_eq!(*order.borrow(), ["orderly", "release"], "event {ctrl_type}");
        }
        // Decoys: CTRL_LOGOFF_EVENT (5) and CTRL_SHUTDOWN_EVENT (6) run neither.
        for ctrl_type in [5, 6] {
            let (orderly, release) = (Cell::new(0), Cell::new(0));
            on_console_ctrl(
                ctrl_type,
                || orderly.set(orderly.get() + 1),
                || release.set(release.get() + 1),
            );
            assert_eq!((orderly.get(), release.get()), (0, 0), "event {ctrl_type}");
        }
    }

    #[test]
    fn a_panicking_shutdown_hook_still_releases_the_pads_and_does_not_unwind() {
        let released = Cell::new(false);
        on_console_ctrl(
            0,
            || panic!("a shutdown hook failed"),
            || released.set(true),
        );
        assert!(
            released.get(),
            "the pads are released after a hook panicked"
        );
    }
}

#[cfg(windows)]
fn install_console_ctrl_handler() {
    static INSTALLED: std::sync::Once = std::sync::Once::new();
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn SetConsoleCtrlHandler(
            handler: Option<unsafe extern "system" fn(u32) -> i32>,
            add: i32,
        ) -> i32;
    }
    unsafe extern "system" fn on_ctrl(ctrl_type: u32) -> i32 {
        on_console_ctrl(
            ctrl_type,
            super::lifecycle::run_orderly_shutdown_hooks,
            shutdown,
        );
        0 // FALSE: Windows' default handler then ends the process.
    }
    INSTALLED.call_once(|| {
        // SAFETY: valid process-lifetime console control handler.
        unsafe {
            SetConsoleCtrlHandler(Some(on_ctrl), 1);
        }
    });
}

/// The documented errors.
pub const DEVICE_DISCONNECTED: HRESULT = 0x838A_0001_u32 as i32;
pub const DEVICE_NOT_FOUND: HRESULT = 0x838A_0002_u32 as i32;
pub const READING_NOT_FOUND: HRESULT = 0x838A_0003_u32 as i32;
pub const REFERENCE_TOO_OLD: HRESULT = 0x838A_0004_u32 as i32;
const E_NOINTERFACE: HRESULT = 0x8000_4002_u32 as i32;

/// Input kinds (bits) our devices have.
const KEYBOARD_KIND: u32 = 0x10;
const GAMEPAD_KIND: u32 = 0x4_0000;
/// Device status of a connected device: connected, input enabled.
const STATUS_CONNECTED: u32 = 0x3;
const ASYNC_ENUMERATION: u32 = 1;

/// Gamepad buttons; the title maps each bit to one of its pad buttons.
const MENU: u32 = 0x1;
const VIEW: u32 = 0x2;
const A: u32 = 0x4;
const B: u32 = 0x8;
const X: u32 = 0x10;
const Y: u32 = 0x20;
const UP: u32 = 0x40;
const DOWN: u32 = 0x80;
const LEFT: u32 = 0x100;
const RIGHT: u32 = 0x200;
const LEFT_SHOULDER: u32 = 0x400;
const RIGHT_SHOULDER: u32 = 0x800;
const LEFT_STICK: u32 = 0x1000;
const RIGHT_STICK: u32 = 0x2000;

/// Devices: host pad slots, the keyboard's stand-in pad, the keyboard.
const PADS: usize = 4;
const FALLBACK: usize = PADS;
const KEYBOARD: usize = PADS + 1;
const DEVICES: usize = PADS + 2;

/// Readings kept per device for next/previous lookups.
const HISTORY: usize = 32;
const POLL: Duration = Duration::from_millis(8);

/// The keyboard's stand-in gamepad (virtual key, button); README lists it.
/// Sticks: W/A/S/D left, I/J/K/L right; triggers Z and C.
const FALLBACK_BUTTONS: [(u8, u32); 14] = [
    (0x1B, MENU), // Esc
    (0x09, VIEW), // Tab
    (0x0D, A),    // Enter
    (0x08, B),    // Backspace
    (b'X', X),
    (b'Y', Y),
    (0x26, UP), // arrows
    (0x28, DOWN),
    (0x25, LEFT),
    (0x27, RIGHT),
    (b'Q', LEFT_SHOULDER),
    (b'E', RIGHT_SHOULDER),
    (b'F', LEFT_STICK),
    (b'H', RIGHT_STICK),
];

/// A gamepad reading: triggers 0 to 1, sticks -1 to 1 (up positive).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct PadState {
    buttons: u32,
    left_trigger: f32,
    right_trigger: f32,
    left_x: f32,
    left_y: f32,
    right_x: f32,
    right_y: f32,
}

impl PadState {
    /// Whether anything on the pad is pressed or held off its rest.
    fn pressed(&self) -> bool {
        self.buttons != 0
            || [self.left_trigger, self.right_trigger, self.left_x, self.left_y, self.right_x, self.right_y]
                .iter()
                .any(|v| v.abs() > 0.25)
    }
}

/// The kind of device the player used last, for prompts that follow it
/// (`LARP_PROMPTS=auto`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LastInput {
    /// A key, a mouse button or a mouse movement.
    KeyboardMouse,
    /// A host pad read through XInput or an unclassified SDL pad.
    Pad,
    /// A DualSense or DualShock 4 read over native HID.
    PlayStationPad,
    /// A Switch Pro or paired Joy-Con identified by SDL.
    NintendoPad,
}

/// [`LastInput`] as a number; 0 until anything is used.
static LAST_INPUT: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

impl LastInput {
    const fn code(self) -> u8 {
        match self {
            Self::KeyboardMouse => 1,
            Self::Pad => 2,
            Self::PlayStationPad => 3,
            Self::NintendoPad => 4,
        }
    }

    const fn from_code(code: u8) -> Option<Self> {
        match code {
            1 => Some(Self::KeyboardMouse),
            2 => Some(Self::Pad),
            3 => Some(Self::PlayStationPad),
            4 => Some(Self::NintendoPad),
            _ => None,
        }
    }
}

fn note_input(input: LastInput) {
    LAST_INPUT.store(input.code(), Ordering::Relaxed);
}

/// The kind of device the player used last; `None` until any is used.
pub fn last_input() -> Option<LastInput> {
    LastInput::from_code(LAST_INPUT.load(Ordering::Relaxed))
}

#[cfg(test)]
#[test]
fn each_last_device_kind_reads_back_and_nothing_used_reads_as_none() {
    for input in [LastInput::Pad, LastInput::KeyboardMouse, LastInput::PlayStationPad, LastInput::NintendoPad] {
        assert_eq!(LastInput::from_code(input.code()), Some(input));
    }
    assert_eq!(LastInput::from_code(0), None);
}

/// A pad of the host's (not the script, not the keyboard) has pressed
/// something since the start.
static HOST_PAD_USED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

struct PadActivity([AtomicU64; PADS]);

impl PadActivity {
    const fn new() -> Self { Self([const { AtomicU64::new(0) }; PADS]) }

    /// True at the start of a physical input burst, once per slot until its priority expires.
    fn observe(&self, slot: usize, pad: &PadState, now: u64) -> bool {
        if !pad.pressed() {
            return false;
        }
        // A late sample must not shorten the slot's active window.
        let previous = self.0[slot].fetch_max(now.saturating_add(300_000), Ordering::Relaxed);
        previous <= now
    }

    fn gone(&self, slot: usize) { self.0[slot].store(0, Ordering::Relaxed); }

    fn maps_keys(&self, mode: mouse::ControlsMode, ever_used: bool, now: u64) -> bool {
        match mode {
            mouse::ControlsMode::Auto => !self.0.iter().any(|until| now < until.load(Ordering::Relaxed)),
            mouse::ControlsMode::Mnk | mouse::ControlsMode::Direct => true,
            // Preserve the legacy keyboard stand-in in pad mode.
            mouse::ControlsMode::Pad => !ever_used,
        }
    }
}

static ACTIVITY: PadActivity = PadActivity::new();

/// Both native HID and packet-based backends reach this before any keyboard mapping.
fn observe_host_pad(slot: usize, pad: &PadState) {
    if ACTIVITY.observe(slot, pad, now()) {
        #[cfg(windows)]
        mouse::on_controller_gesture();
    }
}

fn maps_keys() -> bool {
    ACTIVITY.maps_keys(mouse::controls_mode(), HOST_PAD_USED.load(Ordering::Relaxed), now())
}

#[cfg(test)]
#[test]
fn a_late_pad_sample_cannot_shorten_an_active_burst() {
    use mouse::ControlsMode::Auto;
    let activity = PadActivity::new();
    let pressed = PadState { buttons: A, ..Default::default() };

    assert!(activity.observe(0, &pressed, 200_000));
    assert!(!activity.observe(0, &pressed, 100_000));
    assert!(!activity.maps_keys(Auto, true, 499_999));
    assert!(activity.maps_keys(Auto, true, 500_000));
    assert!(activity.observe(0, &pressed, 500_000));
}

#[cfg(test)]
#[test]
fn idle_or_disconnected_pads_hand_mapped_input_back_without_stealing_it_from_another_pad() {
    use mouse::ControlsMode::{Auto, Direct, Mnk, Pad};
    let activity = PadActivity::new();
    let pressed = PadState { buttons: A, ..Default::default() };
    assert!(!activity.observe(0, &PadState { left_x: 0.1, ..Default::default() }, 10));
    assert!(activity.maps_keys(Auto, false, 10));
    assert!(activity.observe(0, &pressed, 100));
    assert!(!activity.maps_keys(Auto, true, 101));
    assert!(activity.maps_keys(Mnk, true, 101));
    assert!(activity.maps_keys(Direct, true, 101));
    // Polling a held, unchanged packet renews its priority.
    assert!(!activity.observe(0, &pressed, 290_100));
    activity.observe(1, &pressed, 300_000);
    activity.gone(0);
    assert!(!activity.maps_keys(Auto, true, 599_999));
    assert!(activity.maps_keys(Auto, true, 600_000));
    activity.observe(1, &pressed, 610_000);
    activity.gone(1);
    assert!(activity.maps_keys(Auto, true, 610_001));
    assert!(!activity.maps_keys(Pad, true, 610_001));
}
/// Per host slot: the times the host's state for it changed (its packet
/// number), since the last report.
static HOST_PACKETS: [AtomicU64; PADS] = [const { AtomicU64::new(0) }; PADS];
/// Per host slot: by how much its packet number rose, since the last
/// report (above [`HOST_PACKETS`]: the host's state changed more than once
/// between two polls).
static HOST_PACKET_STEPS: [AtomicU64; PADS] = [const { AtomicU64::new(0) }; PADS];

/// What a read of a host slot with a pad feeds besides its state, for
/// either host source: the counts of its packet number ([`HOST_PACKETS`],
/// [`HOST_PACKET_STEPS`]), a debug line per press and release, and
/// [`HOST_PAD_USED`].
#[derive(Default)]
struct Packets {
    /// The packet number last seen per slot.
    packet: [Option<u32>; PADS],
    /// Per slot, what was down when last read: XInput's button bits, and
    /// above them the two triggers past half way.
    down: [u32; PADS],
}

impl Packets {
    /// A read of `slot`: its packet number (a count of the host state's
    /// changes), what is down (in [`Packets::down`]'s layout), its state.
    fn read(&mut self, slot: usize, packet: u32, down: u32, pad: &PadState) {
        self.read_as(slot, packet, down, pad, LastInput::Pad);
    }

    /// Keep SDL's controller family with the input snapshot that caused it.
    fn read_as(&mut self, slot: usize, packet: u32, down: u32, pad: &PadState, input: LastInput) {
        let steps = self.packet[slot].map_or(0, |before| packet.wrapping_sub(before));
        if self.packet[slot] != Some(packet) {
            self.packet[slot] = Some(packet);
            stats::host_packet(slot, steps);
        }
        // A line per press and release, with the log's own time: beside
        // the kernel's time for the same event (`evtest` on the pad) it
        // gives the delay below this read.
        if down != self.down[slot] {
            tracing::debug!(
                "input edge: host slot {slot} buttons {:#06x} -> {:#06x}, triggers down (left, right) {:?} -> {:?}, \
                 packet number up {steps}",
                self.down[slot] & 0xffff,
                down & 0xffff,
                (self.down[slot] >> 16 & 1, self.down[slot] >> 17 & 1),
                (down >> 16 & 1, down >> 17 & 1),
            );
            self.down[slot] = down;
        }
        observe_host_pad(slot, pad);
        if pad.pressed() {
            note_input(input);
            mouse::note_pad_activity();
        }
        if !HOST_PAD_USED.load(Ordering::Relaxed) && pad.pressed() {
            HOST_PAD_USED.store(true, Ordering::Relaxed);
            tracing::debug!(slot, "input: first activity on a host pad");
        }
    }

    /// `slot` was found empty: the next pad there starts a count of its own.
    fn gone(&mut self, slot: usize) {
        if self.packet[slot].take().is_some() { ACTIVITY.gone(slot); }
    }
}

/// One key held down: scan code (0xE0xx when extended), character, key.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct KeyState {
    scan_code: u32,
    code_point: u32,
    virtual_key: u8,
    dead_key: bool,
}

const _: () = assert!(size_of::<KeyState>() == 12 && size_of::<PadState>() == 28);

/// The host's input.
trait Source: Send {
    /// The pad in host slot `slot`, `None` when the slot is empty.
    fn pad(&mut self, slot: usize) -> Option<PadState>;
    /// Keys held down; none while the title's window lacks focus.
    fn keys(&mut self) -> Vec<KeyState>;
    /// What sets a pad's motor speeds on the host (slot; low frequency,
    /// left; high frequency, right). Apart from the source: the host's call
    /// can block, and must not hold up the readings.
    fn rumbler(&self) -> Rumbler;
}

type Rumbler = Box<dyn FnMut(usize, u16, u16) + Send>;

fn fallback(keys: &[KeyState]) -> PadState {
    if mouse::mnk_enabled() {
        return mouse::mnk_pad(keys);
    }
    let on = |vk: u8| {
        if keys.iter().any(|k| k.virtual_key == vk) {
            1.0
        } else {
            0.0
        }
    };
    PadState {
        buttons: FALLBACK_BUTTONS
            .iter()
            .filter(|(vk, _)| on(*vk) != 0.0)
            .fold(0, |all, (_, bit)| all | bit),
        left_trigger: on(b'Z'),
        right_trigger: on(b'C'),
        left_x: on(b'D') - on(b'A'),
        left_y: on(b'W') - on(b'S'),
        right_x: on(b'L') - on(b'J'),
        right_y: on(b'I') - on(b'K'),
    }
}

/// A pad with the keyboard's stand-in state on top: its buttons added, and
/// a trigger or stick the keys drive taking the keys' value while held.
fn with_keys(pad: PadState, keys: &PadState) -> PadState {
    let or = |pad: f32, key: f32| if key != 0.0 { key } else { pad };
    PadState {
        buttons: pad.buttons | keys.buttons,
        left_trigger: or(pad.left_trigger, keys.left_trigger),
        right_trigger: or(pad.right_trigger, keys.right_trigger),
        left_x: or(pad.left_x, keys.left_x),
        left_y: or(pad.left_y, keys.left_y),
        right_x: or(pad.right_x, keys.right_x),
        right_y: or(pad.right_y, keys.right_y),
    }
}

fn with_puzzle_keys(pad: PadState, keys: &PadState, puzzle: bool) -> PadState {
    let mut result = with_keys(pad, keys);
    if puzzle {
        if pad.left_x.hypot(pad.left_y) > 0.25 { (result.left_x, result.left_y) = (pad.left_x, pad.left_y); }
        if pad.right_x.hypot(pad.right_y) > 0.25 { (result.right_x, result.right_y) = (pad.right_x, pad.right_y); }
    }
    result
}

fn apply_puzzle_sticks(pad: &mut PadState, stick: PadState, mode: mouse::PuzzleMode) {
    if mode != mouse::PuzzleMode::None {
        pad.left_x = stick.left_x;
        pad.left_y = stick.left_y;
        pad.right_x = stick.right_x;
        pad.right_y = stick.right_y;
    }
}

#[test]
fn puzzle_mouse_sticks_do_not_discard_physical_buttons_or_triggers() {
    let physical = PadState { buttons: A, right_trigger: 0.7, ..PadState::default() };
    let mut keys = PadState { left_x: 1.0, right_y: 1.0, ..PadState::default() };
    let stick = PadState { left_x: -0.5, left_y: 0.25, right_x: 0.5, right_y: 0.25, ..PadState::default() };
    apply_puzzle_sticks(&mut keys, stick, mouse::PuzzleMode::Both);
    let output = with_keys(physical, &keys);
    assert_eq!(output, PadState { buttons: A, right_trigger: 0.7, ..stick });
    apply_puzzle_sticks(&mut keys, PadState::default(), mouse::PuzzleMode::None);
    assert_eq!(keys, stick);
    assert_eq!(with_keys(physical, &PadState::default()), physical);
    let physical = PadState { right_x: -0.8, right_y: 0.4, ..physical };
    let output = with_puzzle_keys(physical, &keys, true);
    assert_eq!((output.right_x, output.right_y), (physical.right_x, physical.right_y));
    assert_eq!((output.left_x, output.left_y), (stick.left_x, stick.left_y));
    assert_eq!(with_puzzle_keys(physical, &keys, false), with_keys(physical, &keys));
}

#[test]
fn mapped_right_trigger_preserves_other_controller_inputs() {
    let physical = PadState {
        buttons: A | LEFT_SHOULDER,
        left_trigger: 0.7,
        right_trigger: 0.3,
        left_x: -0.4,
        left_y: 0.5,
        right_x: 0.6,
        right_y: -0.2,
    };
    let mapped = PadState { right_trigger: 1.0, ..PadState::default() };
    let combined = with_keys(physical, &mapped);
    assert_eq!(combined, PadState { right_trigger: 1.0, ..physical });
    assert_eq!(with_keys(physical, &PadState::default()), physical);
}

#[test]
fn mapped_controls_leave_unrelated_pad_inputs_and_release_back_to_physical_values() {
    let physical = PadState {
        buttons: A | B,
        left_trigger: 0.4,
        right_trigger: 0.6,
        left_x: -0.5,
        left_y: 0.7,
        right_x: 0.2,
        right_y: -0.3,
    };
    let mapped = PadState {
        buttons: X,
        right_trigger: 1.0,
        left_x: 1.0,
        ..PadState::default()
    };
    assert_eq!(with_keys(physical, &mapped), PadState {
        buttons: A | B | X,
        right_trigger: 1.0,
        left_x: 1.0,
        ..physical
    });
    assert_eq!(with_keys(physical, &PadState::default()), physical);
}

/// The performance panel's key, F9 (`larp_gpu::overlay::perf`): each
/// press shows the next size or hides the panel.
/// The title is not given the key.
fn perf_key(mut keys: Vec<KeyState>) -> Vec<KeyState> {
    const F9: u8 = 0x78;
    // (The panel also reads the key itself now and then, for when the title does not poll.)
    larp_gpu::overlay::perf::key(keys.iter().any(|k| k.virtual_key == F9));
    keys.retain(|k| k.virtual_key != F9);
    keys
}

/// The diagnostics keys: F7 (frame capture), F8 (pass recorder).
#[cfg(any(test, feature = "diagnostics"))]
const RECORD_KEYS: [u8; 2] = [0x76, 0x77];

/// The keys left once the diagnostics keys in use (`taken`, in the order
/// of [`RECORD_KEYS`]) are taken out.
#[cfg(any(test, feature = "diagnostics"))]
fn without_record_keys(mut keys: Vec<KeyState>, taken: [bool; 2]) -> Vec<KeyState> {
    keys.retain(|k| !RECORD_KEYS.iter().zip(taken).any(|(&key, taken)| taken && k.virtual_key == key));
    keys
}

/// Which diagnostics keys are in use, in the order of [`RECORD_KEYS`]:
/// F7 while frames are captured, F8 while the pass recorder is on.
#[cfg(any(test, feature = "diagnostics"))]
fn record_keys_taken() -> [bool; 2] {
    #[cfg(feature = "diagnostics")]
    let recorder = larp_gpu::passrec::on();
    #[cfg(not(feature = "diagnostics"))]
    let recorder = false;
    [larp_gpu::capture::on(), recorder]
}

/// Diagnostics: F7, while frames are captured (`LARP_CAPTURE`,
/// `larp_gpu::capture::on`), captures the next frame with its targets
/// (`larp_gpu::capture::key`); F8, while the pass recorder is on
/// (`larp_gpu::passrec`), starts or stops its continuous recording. The
/// title and the settings menu are not given a key taken here; a key not
/// in use stays theirs (F7 also switches the first-person view).
#[cfg(feature = "diagnostics")]
fn record_keys(keys: Vec<KeyState>) -> Vec<KeyState> {
    static HELD: [std::sync::atomic::AtomicBool; 2] = [const { std::sync::atomic::AtomicBool::new(false) }; 2];
    let taken = record_keys_taken();
    for (i, key) in RECORD_KEYS.into_iter().enumerate() {
        if !taken[i] {
            continue;
        }
        let held = keys.iter().any(|k| k.virtual_key == key);
        if HELD[i].swap(held, Ordering::Relaxed) != held && held {
            if i == 0 {
                larp_gpu::capture::key();
            } else {
                larp_gpu::passrec::key();
            }
        }
    }
    without_record_keys(keys, taken)
}

/// Extracts the settings-menu action bitmask, digital gamepad button bitmask
/// (excluding analog stick/trigger axes), and raw keyboard virtual keys for
/// a single poll.
fn menu_poll_state(pads: &[Option<PadState>; PADS], keys: &[KeyState]) -> (u32, u32, Vec<u8>) {
    use crate::settings as menu;
    // Virtual keys: F10, F7, the arrows, Enter, Escape, Tab, Page Up, Page Down,
    // Q and E (the tabs of the new look), Space and F (back to the default:
    // the row, the tab).
    const KEYS: [(u8, u32); 15] = [
        (0x79, menu::TOGGLE),
        (0x76, menu::FIRST_PERSON),
        (0x26, menu::UP),
        (0x28, menu::DOWN),
        (0x25, menu::LEFT),
        (0x27, menu::RIGHT),
        (0x0D, menu::CONFIRM),
        (0x1B, menu::BACK),
        (0x09, menu::NEXT_PAGE),
        (0x21, menu::PREV_PAGE),
        (0x22, menu::NEXT_PAGE),
        (0x51, menu::PREV_PAGE),
        (0x45, menu::NEXT_PAGE),
        (0x20, menu::RESET),
        (0x46, menu::RESET_ALL),
    ];
    const BUTTONS: [(u32, u32); 10] = [
        (UP, menu::UP),
        (DOWN, menu::DOWN),
        (LEFT, menu::LEFT),
        (RIGHT, menu::RIGHT),
        (A, menu::CONFIRM),
        (B, menu::BACK),
        (LEFT_SHOULDER, menu::PREV_PAGE),
        (RIGHT_SHOULDER, menu::NEXT_PAGE),
        (X, menu::RESET),
        (Y, menu::RESET_ALL),
    ];
    let mut held = KEYS
        .iter()
        .filter(|(vk, _)| keys.iter().any(|k| k.virtual_key == *vk))
        .fold(0, |all, (_, action)| all | action);
    for pad in pads.iter().flatten() {
        // Controller toggle for the F10 settings menu (Issue #32):
        // View + Menu (Back+Start / Create+Options) or LB + RB + View.
        const CHORD_VIEW_MENU: u32 = VIEW | MENU;
        const CHORD_BUMPERS_VIEW: u32 = LEFT_SHOULDER | RIGHT_SHOULDER | VIEW;
        if (pad.buttons & CHORD_VIEW_MENU) == CHORD_VIEW_MENU
            || (pad.buttons & CHORD_BUMPERS_VIEW) == CHORD_BUMPERS_VIEW
        {
            held |= menu::TOGGLE;
        }
        held |= BUTTONS.iter().filter(|(bit, _)| pad.buttons & bit != 0).fold(0, |all, (_, action)| all | action);
        // The left stick as a d-pad.
        for (on, action) in [(pad.left_y > 0.5, menu::UP), (pad.left_y < -0.5, menu::DOWN), (pad.left_x < -0.5, menu::LEFT), (pad.left_x > 0.5, menu::RIGHT)] {
            if on {
                held |= action;
            }
        }
    }
    let raw_vks: Vec<u8> = keys.iter().map(|k| k.virtual_key).collect();
    let pad_buttons = pads.iter().flatten().fold(0u32, |all, p| all | p.buttons);
    (held, pad_buttons, raw_vks)
}

/// The settings menu's share of a poll (`crate::settings`): the actions
/// held on the host's pads and keyboard. While the menu takes the input
/// the title gets pads at rest and no keys.
fn menu_input(pads: &[Option<PadState>; PADS], keys: &[KeyState]) -> bool {
    use crate::settings as menu;
    let (held, pad_buttons, raw_vks) = menu_poll_state(pads, keys);
    let pad_pressed = pads.iter().flatten().any(PadState::pressed);
    if pad_pressed || !keys.is_empty() {
        menu::from_pad(pad_pressed && keys.is_empty());
    }
    menu::input_with_state(held, pad_buttons, &raw_vks)
}

#[cfg(test)]
#[test]
fn menu_poll_state_boundary_between_analog_drift_and_digital_close_button() {
    use crate::settings as menu;
    use std::time::{Duration, Instant};

    let t0 = Instant::now();
    let t1 = t0 + Duration::from_millis(20);

    // Analog drift above the old 0.25 PadState::pressed() threshold (and up to
    // the 0.5 stick-to-direction boundary) must not hold title input after the
    // digital close button releases, while the held digital close button itself
    // remains swallowed until release (#1254).
    let drifting_close = PadState {
        buttons: B,
        left_x: 0.35,
        right_y: -0.35,
        left_trigger: 0.35,
        ..Default::default()
    };
    assert!(drifting_close.pressed());
    let pads_closing = [Some(drifting_close), None, None, None];
    let (held_close, btns_close, vks_close) = menu_poll_state(&pads_closing, &[]);
    assert_eq!(held_close, menu::BACK);
    assert_eq!(btns_close, B);
    let sw = menu::Swallow::start(held_close, btns_close, &vks_close, t0);
    // Digital close button still held: stays swallowed.
    assert!(sw.active(held_close, btns_close, &vks_close, t1));

    // Release B while keeping analog drift above 0.25: PadState::pressed() is
    // still true, but menu_poll_state emits no action or digital button, so
    // swallow ends immediately.
    let drifting_idle = PadState {
        buttons: 0,
        ..drifting_close
    };
    assert!(drifting_idle.pressed());
    let (held_drift, btns_drift, vks_drift) = menu_poll_state(&[Some(drifting_idle), None, None, None], &[]);
    assert_eq!((held_drift, btns_drift), (0, 0));
    assert!(!sw.active(held_drift, btns_drift, &vks_drift, t1));

    // Exact 0.5 boundary still emits no direction; above 0.5 maps to RIGHT
    // without setting pad_buttons, and does not keep a B-close swallow active.
    let at_half = PadState { left_x: 0.5, ..Default::default() };
    assert!(at_half.pressed());
    assert_eq!(menu_poll_state(&[Some(at_half), None, None, None], &[]).0, 0);

    let past_half = PadState { left_x: 0.55, ..Default::default() };
    let (held_past, btns_past, vks_past) = menu_poll_state(&[Some(past_half), None, None, None], &[]);
    assert_eq!((held_past, btns_past), (menu::RIGHT, 0));
    assert!(!sw.active(held_past, btns_past, &vks_past, t1));

    // The same stick direction on both sides of closing F10 must not extend
    // the block once the digital closer releases (#3646).
    let held_left = PadState { left_x: -0.55, ..Default::default() };
    let pads_left = [Some(held_left), None, None, None];
    let (left, buttons, keys) = menu_poll_state(&pads_left, &[]);
    assert_eq!((left, buttons), (menu::LEFT, 0));
    let closing = PadState { buttons: B, ..held_left };
    let (h, b, v) = menu_poll_state(&[Some(closing), None, None, None], &[]);
    let sw_deflected = menu::Swallow::start(h, b, &v, t0);
    assert!(sw_deflected.active(h, b, &v, t1));
    assert!(!sw_deflected.active(left, buttons, &keys, t1));

    // A real D-pad or keyboard Left still blocks until it releases, even
    // when the stick keeps producing that same menu action.
    let dpad = menu::Swallow::start(menu::LEFT, LEFT, &[], t0);
    assert!(dpad.active(left, LEFT, &[], t1));
    assert!(!dpad.active(left, 0, &[], t1));
    let arrow = menu::Swallow::start(menu::LEFT, 0, &[0x25], t0);
    assert!(arrow.active(left, 0, &[0x25], t1));
    assert!(!arrow.active(left, 0, &[], t1));

    // Controller close chord (View+Menu) with analog drift stays swallowed
    // across a slow (~1 s) hold while either chord button is held, then
    // releases despite ongoing drift (or at SWALLOW_MAX if held past the cap).
    let chord_close = PadState { buttons: VIEW | MENU, left_x: 0.35, ..Default::default() };
    let (ch, cb, cv) = menu_poll_state(&[Some(chord_close), None, None, None], &[]);
    assert_eq!((ch, cb), (menu::TOGGLE, VIEW | MENU));
    let sw_chord = menu::Swallow::start(ch, cb, &cv, t0);
    let at_1s = t0 + Duration::from_secs(1);
    assert!(sw_chord.active(ch, cb, &cv, at_1s));
    let view_only = PadState { buttons: VIEW, left_x: 0.35, ..Default::default() };
    let (vh, vb, vv) = menu_poll_state(&[Some(view_only), None, None, None], &[]);
    assert!(sw_chord.active(vh, vb, &vv, at_1s));
    let menu_only = PadState { buttons: MENU, left_x: 0.35, ..Default::default() };
    let (mh, mb, mv) = menu_poll_state(&[Some(menu_only), None, None, None], &[]);
    assert!(sw_chord.active(mh, mb, &mv, at_1s));
    assert!(!sw_chord.active(held_drift, btns_drift, &vks_drift, at_1s + Duration::from_millis(50)));
    assert!(!sw_chord.active(ch, cb, &cv, t0 + menu::SWALLOW_MAX));
}

#[cfg(test)]
#[test]
fn f7_switches_first_person_unless_frame_capture_is_on() {
    use crate::settings as menu;
    let key = |virtual_key| KeyState { virtual_key, ..Default::default() };
    let first_person = |keys: Vec<KeyState>| menu_poll_state(&[None; PADS], &keys).0 & menu::FIRST_PERSON;
    // No capture folder, recorder off: F7 and F8 are left alone, and F7
    // reaches the first-person switch.
    let kept = without_record_keys(vec![key(0x76), key(0x77), key(b'W')], [false, false]);
    assert_eq!(kept.iter().map(|k| k.virtual_key).collect::<Vec<_>>(), [0x76, 0x77, b'W']);
    assert_eq!(first_person(kept), menu::FIRST_PERSON);
    // Capturing: F7 is the capture key's alone.
    let kept = without_record_keys(vec![key(0x76), key(0x77), key(b'W')], [true, false]);
    assert_eq!(kept.iter().map(|k| k.virtual_key).collect::<Vec<_>>(), [0x77, b'W']);
    assert_eq!(first_person(kept), 0);
    // Recorder on: only F8 is taken.
    let kept = without_record_keys(vec![key(0x76), key(0x77)], [false, true]);
    assert_eq!(kept.iter().map(|k| k.virtual_key).collect::<Vec<_>>(), [0x76]);
    // What record_keys takes: F7 only with a capture folder, so with
    // LARP_CAPTURE unset (as in CI) F7 reaches the first-person switch.
    let capturing = std::env::var_os("LARP_CAPTURE").is_some();
    assert_eq!(record_keys_taken()[0], capturing);
    if !capturing {
        assert_eq!(first_person(without_record_keys(vec![key(0x76)], record_keys_taken())), menu::FIRST_PERSON);
    }
}

#[repr(C)]
struct Table<const N: usize>([*const (); N]);
// SAFETY: function addresses only.
unsafe impl<const N: usize> Sync for Table<N> {}

/// The input object; one per hub.
#[repr(C)]
pub struct Object {
    vtable: &'static Table<22>,
    hub: *const Hub,
}

#[repr(C)]
pub struct Device {
    vtable: &'static Table<21>,
    hub: *const Hub,
    index: usize,
    info: DeviceInfo,
}

/// What a device says about itself. The title reads `id` (+0x20); the rest
/// follows the public layout and is zero where we have nothing to say.
#[repr(C)]
#[derive(Default)]
#[allow(dead_code)] // read by title code
struct DeviceInfo {
    size: u32,
    vendor: u16,
    product: u16,
    revision: u16,
    interface: u8,
    collection: u8,
    usage: [u16; 2],
    versions: [u16; 8],
    id: [u8; 32],
    root_id: [u8; 32],
    family: i32,
    capabilities: u32,
    supported_input: u32,
    rumble_motors: u32,
    /// Counts and optional detail pointers.
    rest: [u64; 26],
}

const _: () = assert!(std::mem::offset_of!(DeviceInfo, id) == 0x20);

fn kind(index: usize) -> u32 {
    if index == KEYBOARD {
        KEYBOARD_KIND
    } else {
        GAMEPAD_KIND
    }
}

impl Device {
    fn new(index: usize) -> Device {
        let mut id = [0; 32];
        id[..4].copy_from_slice(b"larp");
        id[31] = index as u8 + 1;
        let info = DeviceInfo {
            size: size_of::<DeviceInfo>() as u32,
            id,
            root_id: id,
            supported_input: kind(index),
            // Low and high frequency, plus trigger motors when DualSense
            // adaptive triggers are not explicitly disabled (allows late-connected
            // PlayStation pads to receive trigger rumble fallback too). The
            // stand-in's device has them for the pad that takes it over.
            rumble_motors: if index <= FALLBACK {
                if playstation::hooks_enabled() { 0xF } else { 0x3 }
            } else {
                0
            },
            ..Default::default()
        };
        Device {
            vtable: &DEVICE,
            hub: std::ptr::null(),
            index,
            info,
        }
    }

    fn hub(&self) -> &'static Hub {
        // SAFETY: set by `Hub::new`; hubs are never freed.
        unsafe { &*self.hub }
    }
}

#[derive(PartialEq)]
enum Value {
    Pad(PadState),
    Keys(Vec<KeyState>),
}

#[repr(C)]
pub struct Reading {
    vtable: &'static Table<25>,
    refs: AtomicU32,
    device: *const Device,
    sequence: u64,
    timestamp: u64,
    value: Value,
}

impl Reading {
    fn kind(&self) -> u32 {
        match self.value {
            Value::Pad(_) => GAMEPAD_KIND,
            Value::Keys(_) => KEYBOARD_KIND,
        }
    }
}

/// A counted reference to a reading.
struct Ref(NonNull<Reading>);

impl Ref {
    fn new(reading: Reading) -> Ref {
        Ref(NonNull::from(Box::leak(Box::new(reading))))
    }

    /// Another reference, for the title.
    fn share(&self) -> *const Reading {
        reading_add_ref(self.0.as_ptr());
        self.0.as_ptr()
    }
}

impl Deref for Ref {
    type Target = Reading;
    fn deref(&self) -> &Reading {
        // SAFETY: we hold a reference, so it is alive.
        unsafe { self.0.as_ref() }
    }
}

impl Drop for Ref {
    fn drop(&mut self) {
        reading_release(self.0.as_ptr());
    }
}

type DeviceCallback = extern "system" fn(u64, *mut c_void, *const Device, u64, u32, u32);

#[derive(Clone, Copy)]
struct Registration {
    token: u64,
    /// One device's address, or 0 for any.
    device: usize,
    kind: u32,
    status: u32,
    context: usize,
    callback: DeviceCallback,
}

impl Registration {
    fn matches(&self, devices: &[Device; DEVICES], index: usize) -> bool {
        kind(index) & self.kind != 0
            && (self.device == 0 || self.device == &devices[index] as *const Device as usize)
    }

    fn event(&self, device: usize, timestamp: u64, current: u32, previous: u32) -> Event {
        Event {
            registration: *self,
            device,
            timestamp,
            current,
            previous,
        }
    }
}

struct Event {
    registration: Registration,
    device: usize,
    timestamp: u64,
    current: u32,
    previous: u32,
}

#[derive(Default)]
struct Slot {
    connected: bool,
    sequence: u64,
    history: VecDeque<Ref>,
}

struct FishingReel {
    started: u64,
    until: u64,
    direction: f32,
    center: f32,
    last_wheel: Option<u64>,
    streak: u8,
    rapid_started: Option<u64>,
    rapid_angle: f32,
    rapid_direction: f32,
}

impl Default for FishingReel {
    fn default() -> Self {
        Self { started: 0, until: 0, direction: 1.0, center: -3.0 * std::f32::consts::FRAC_PI_4, last_wheel: None, streak: 0, rapid_started: None, rapid_angle: 0.0, rapid_direction: 1.0 }
    }
}

impl FishingReel {
    fn sway_angle(&self, now: u64) -> f32 {
        let phase = (now.saturating_sub(self.started) % 470_000) as f32 / 470_000.0;
        self.center + self.direction * 0.35 * (phase * std::f32::consts::TAU).sin()
    }

    fn update(&mut self, active: bool, wheel: i32, now: u64) -> Option<(f32, f32)> {
        if !active { *self = Self::default(); return None; }
        if self.rapid_started.is_some_and(|start| now.saturating_sub(start) >= 300_000) {
            self.center = self.rapid_angle + self.rapid_direction * std::f32::consts::TAU;
            self.started = now;
            self.rapid_started = None;
        }
        if wheel != 0 {
            if now >= self.until { *self = Self::default(); self.started = now; }
            let direction = if wheel < 0 { 1.0 } else { -1.0 };
            if self.direction != direction || self.last_wheel.is_none_or(|last| now.saturating_sub(last) > 600_000) { self.streak = 0; }
            self.direction = direction;
            self.last_wheel = Some(now);
            self.until = now.saturating_add(2_000_000);
            if self.rapid_started.is_none() {
                let notches = ((wheel.unsigned_abs().saturating_add(119) / 120).max(1)).min(3) as u8;
                self.streak = self.streak.saturating_add(notches);
                if self.streak >= 3 {
                    self.rapid_angle = self.sway_angle(now);
                    self.rapid_direction = direction;
                    self.rapid_started = Some(now);
                    self.streak = 0;
                }
            }
        }
        if now >= self.until { return None; }
        let angle = if let Some(start) = self.rapid_started {
            self.rapid_angle + self.rapid_direction * std::f32::consts::TAU * (now.saturating_sub(start) as f32 / 300_000.0)
        } else { self.sway_angle(now) };
        let (y, x) = angle.sin_cos();
        Some((x, y))
    }
}

#[cfg(test)]
mod fishing_reel_tests {
    use super::FishingReel;

    #[test]
    fn streak_resets_only_after_six_hundred_milliseconds() {
        let mut reel = FishingReel::default();
        reel.update(true, -120, 1_000_000);
        reel.update(true, -120, 1_600_000);
        assert_eq!(reel.streak, 2);
        assert!(reel.rapid_started.is_none());
        reel.update(true, -120, 2_200_001);
        assert_eq!(reel.streak, 1);
        assert!(reel.rapid_started.is_none());
        reel.update(true, -120, 2_300_000);
        reel.update(true, -120, 2_400_000);
        assert_eq!(reel.rapid_started, Some(2_400_000));
    }

    #[test]
    fn third_notch_completes_one_rotation_in_three_hundred_milliseconds() {
        let mut reel = FishingReel::default();
        reel.update(true, -120, 1_000_000);
        reel.update(true, -120, 1_100_000);
        let start = reel.update(true, -120, 1_200_000).unwrap();
        assert_eq!(reel.rapid_started, Some(1_200_000));
        let midpoint = reel.update(true, 0, 1_350_000).unwrap();
        assert!((start.0 + midpoint.0).abs() < 0.0001 && (start.1 + midpoint.1).abs() < 0.0001);
        let almost = reel.update(true, 0, 1_499_999).unwrap();
        assert!(reel.rapid_started.is_some());
        let end = reel.update(true, 0, 1_500_000).unwrap();
        assert!(reel.rapid_started.is_none());
        assert!((start.0 - end.0).abs() < 0.0001 && (start.1 - end.1).abs() < 0.0001);
        assert!((almost.0 - end.0).abs() < 0.0001 && (almost.1 - end.1).abs() < 0.0001);
    }

    #[test]
    fn scroll_refreshes_the_two_second_expiry_without_extending_it() {
        let mut reel = FishingReel::default();
        reel.update(true, -120, 1_000_000);
        assert_eq!(reel.until, 3_000_000);
        reel.update(true, -120, 2_000_000);
        assert_eq!(reel.until, 4_000_000);
        assert!(reel.update(true, 0, 3_999_999).is_some());
        assert_eq!(reel.update(true, 0, 4_000_000), None);
    }

    #[test]
    fn leaving_fishing_clears_the_reel_state() {
        let mut reel = FishingReel::default();
        reel.update(true, -120, 1_000_000);
        reel.update(true, -120, 1_100_000);
        reel.update(true, -120, 1_200_000);
        assert!(reel.rapid_started.is_some());
        assert_eq!(reel.update(false, 0, 1_250_000), None);
        assert!(reel.rapid_started.is_none());
        assert_eq!(reel.streak, 0);
        assert_eq!(reel.until, 0);
        assert_eq!(reel.update(true, 0, 1_300_000), None);
    }
}

struct State {
    mapped: bool,
    drop_pause: drop_pause::DropPause,
    takeover: takeover::Takeover,
    taps: [taps::Taps; FALLBACK + 1],
    puzzle: mouse::PuzzleStick,
    fishing_reel: FishingReel,
    slots: [Slot; DEVICES],
    callbacks: Vec<Registration>,
    /// Asynchronous enumerations, delivered by the next poll.
    pending: Vec<Event>,
    /// Device callbacks running now: token and thread.
    running: Vec<(u64, ThreadId)>,
}

pub struct Hub {
    object: Object,
    devices: [Device; DEVICES],
    /// Apart from the state: XInput can be slow, and the title reads
    /// readings every frame.
    source: Mutex<Box<dyn Source>>,
    /// Sets motor speeds on the host; taken by the rumble thread alone.
    rumbler: Mutex<Rumbler>,
    /// The motor levels the title asked for last on each pad and the rumble
    /// thread has not set yet: [`RUMBLE_SET`], the low motor's level << 16,
    /// the high's.
    rumble: [AtomicU64; PADS],
    state: Mutex<State>,
    /// A device callback returned.
    returned: Condvar,
}

fn lock<T: ?Sized>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

// SAFETY: the back pointers are set before the hub is shared and never
// change; what changes sits behind the mutex or is atomic.
unsafe impl Send for Hub {}
// SAFETY: as above.
unsafe impl Sync for Hub {}

static START: LazyLock<Instant> = LazyLock::new(Instant::now);

/// Microseconds, the clock of every timestamp we hand out.
fn now() -> u64 {
    START.elapsed().as_micros() as u64
}

impl Hub {
    fn new(source: Box<dyn Source>) -> &'static Hub {
        let hub = Box::into_raw(Box::new(Hub {
            object: Object {
                vtable: &INPUT,
                hub: std::ptr::null(),
            },
            devices: std::array::from_fn(Device::new),
            rumbler: Mutex::new(source.rumbler()),
            rumble: [const { AtomicU64::new(0) }; PADS],
            source: Mutex::new(source),
            state: Mutex::new(State {
                mapped: true,
                drop_pause: Default::default(),
                takeover: Default::default(),
                taps: Default::default(),
                puzzle: Default::default(),
                fishing_reel: Default::default(),
                slots: Default::default(),
                callbacks: Vec::new(),
                pending: Vec::new(),
                running: Vec::new(),
            }),
            returned: Condvar::new(),
        }));
        // SAFETY: just allocated and never freed; nothing else sees it yet.
        unsafe {
            (*hub).object.hub = hub;
            for device in &mut (*hub).devices {
                device.hub = hub;
            }
            &*hub
        }
    }

    /// A hub over the host's input, polled from now on.
    fn start(source: Box<dyn Source>) -> &'static Hub {
        let hub = Hub::new(source);
        larp_gpu::on_every_report(stats::report);
        larp_gpu::queue::on_present(stats::presented);
        hub.poll();
        std::thread::spawn(move || {
            larp_tracy::thread_name("gameinput: poll");
            super::placement::title_thread();
            loop {
                std::thread::sleep(POLL);
                hub.poll();
            }
        });
        std::thread::spawn(move || {
            larp_tracy::thread_name("gameinput: rumble");
            loop {
                std::thread::sleep(POLL);
                hub.rumble();
            }
        });
        hub
    }

    /// Sets on the host the motor levels the title asked for since the last
    /// time, the newest per pad.
    fn rumble(&self) {
        for (slot, wanted) in self.rumble.iter().enumerate() {
            let wanted = wanted.swap(0, Ordering::Relaxed);
            if wanted & RUMBLE_SET != 0 {
                (lock(&self.rumbler))(slot, (wanted >> 16) as u16, wanted as u16);
            }
        }
    }

    fn state(&self) -> MutexGuard<'_, State> {
        lock(&self.state)
    }

    /// Reads the host once; device callbacks run on the calling thread.
    fn poll(&self) {
        stats::poll_begins();
        let (pads, keys) = {
            let asked = Instant::now();
            let mut source = lock(&self.source);
            let wait = asked.elapsed();
            let mut pads: [_; PADS] = std::array::from_fn(|slot| source.pad(slot));
            // `LARP_TRAINER=1`: publish host pad buttons to Z-ROX's shared page and hold menu buttons while open.
            let all_buttons = pads.iter().flatten().fold(0u32, |b, p| b | p.buttons);
            let held_by_trainer = menu_share::exchange(all_buttons);
            if held_by_trainer != 0 {
                for pad in pads.iter_mut().flatten() {
                    pad.buttons &= !held_by_trainer;
                }
            }
            let typed = Instant::now();
            let keys = source.keys();
            stats::poll_host(wait, typed.elapsed());
            (pads, keys)
        };
        #[cfg(feature = "diagnostics")]
        let keys = record_keys(keys);
        let keys = perf_key(keys);
        // Neutralise mapped mouse buttons as well as host keys/pads while
        // the settings overlay or pipeline prewarm owns input.
        let blocked = menu_input(&pads, &keys) || larp_gpu::pipeline::holding_input();
        let events = self.state().poll(&self.devices, pads, keys, blocked);
        stats::polled();
        self.deliver(events);
    }

    /// Runs callbacks, never under our lock: they call back into us. One
    /// unregistered since the event was taken does not run, and
    /// `UnregisterCallback` waits for one that runs.
    fn deliver(&self, events: Vec<Event>) {
        let me = std::thread::current().id();
        for e in events {
            let r = e.registration;
            {
                let mut state = self.state();
                if !state.callbacks.iter().any(|c| c.token == r.token) {
                    continue;
                }
                state.running.push((r.token, me));
            }
            (r.callback)(
                r.token,
                r.context as *mut c_void,
                &self.devices[e.device],
                e.timestamp,
                e.current,
                e.previous,
            );
            let mut state = self.state();
            if let Some(i) = state.running.iter().position(|&x| x == (r.token, me)) {
                state.running.swap_remove(i);
            }
            self.returned.notify_all();
        }
    }

    fn index(&self, device: *const Device) -> Option<usize> {
        self.devices.iter().position(|d| std::ptr::eq(d, device))
    }
}

impl State {
    fn poll(
        &mut self,
        devices: &[Device; DEVICES],
        mut pads: [Option<PadState>; PADS],
        mut keys: Vec<KeyState>,
        blocked: bool,
    ) -> Vec<Event> {
        let now = now();
        let mut events = std::mem::take(&mut self.pending);
        #[cfg(windows)]
        mouse::retake_after_release();
        if blocked {
            pads = pads.map(|p| p.map(|_| PadState::default()));
            keys.clear();
        } else if !keys.is_empty() {
            mouse::note_kbm_activity();
        }
        if !keys.is_empty() {
            note_input(LastInput::KeyboardMouse);
        }
        let any_pad = pads.iter().any(Option::is_some);
        // While the pad in use is gone, no stand-in: the title shows its own
        // "controller disconnected" screen.
        let held_back = self.drop_pause.poll(drop_pause::Seen {
            any_pad,
            last: last_input(),
            blocked,
        });
        let mapped = !blocked && maps_keys();
        if std::mem::replace(&mut self.mapped, mapped) != mapped {
            // Relative mouse packets received during the other device's turn
            // must not all become one turn of the camera on hand-off.
            mouse::discard_motion();
        }
        let direct = mouse::direct_actions_active();
        if direct { actions::publish(&keys, mapped && mouse::mnk_enabled()); }
        let typed = if mapped && direct {
            let buttons = mouse::action_buttons();
            let enabled = mouse::mnk_enabled();
            let seat = if enabled { crate::vehicle::seat() } else { crate::vehicle::Seat::None };
            let audio = enabled && actions::vehicle_audio_active();
            let puzzle = if enabled && mouse::mouse_captured() { actions::puzzle_mode() } else { mouse::PuzzleMode::None };
            let wheel_active = enabled && puzzle == mouse::PuzzleMode::None && !audio && (crate::mousehook::refresh_hud_state_cache().0 || actions::wheel_opening(&keys, buttons, enabled));
            let radar = enabled && actions::radar_active() && mouse::mouse_captured();
            let fishing = enabled && actions::fishing_active() && mouse::mouse_captured() && !wheel_active && !radar;
            let motion = mouse::wheel_pad_motion(wheel_active || radar || fishing);
            let mut pad = actions::direct_pad(&keys, buttons, seat, enabled, wheel_active, motion);
            if let Some((x, y)) = self.fishing_reel.update(fishing, motion.2, now) {
                pad.right_x = x;
                pad.right_y = -y;
            }
            let stick = mouse::puzzle_pad(&mut self.puzzle, puzzle);
            apply_puzzle_sticks(&mut pad, stick, puzzle);
            if !audio && !wheel_active && !radar && seat != crate::vehicle::Seat::AircraftPilot && mouse::mouse_captured() && !crate::mapmouse::is_map_active()
                && actions::fire(&keys, buttons, enabled) { pad.right_trigger = 1.0; }
            pad
        } else {
            mouse::puzzle_pad(&mut self.puzzle, mouse::PuzzleMode::None);
            self.fishing_reel.update(false, 0, now);
            if mapped { fallback(&keys) } else { PadState::default() }
        };
        let capture = mapped && mouse::mouse_captured();
        let puzzle_active = capture && direct && (actions::puzzle_mode() != mouse::PuzzleMode::None || actions::pool_placing() || actions::fishing_active());
        let gym_active = capture && direct && actions::gym_active(now);
        // A pad that connected beside the stand-in is on its device, so the
        // device the title took as its gamepad stays.
        let own = std::array::from_fn(|slot| self.slots[slot].connected);
        let taken_over = self.takeover.poll(&mut pads, own, self.slots[FALLBACK].connected);
        let fallback = taken_over.or_else(|| (!any_pad && !held_back).then(PadState::default));
        for (slot, pad) in pads.into_iter().chain([fallback]).enumerate() {
            // The keyboard also presses every connected pad: hosts list
            // pads that press nothing (a keyboard's analog-joystick
            // interface, a virtual copy of a pad), and with one listed the
            // stand-in is gone, so a title waiting on "its" pad (at its
            // start screen) never heard the keyboard.
            let mut keys = self.taps[slot].poll(typed, capture && pad.is_some(), now);
            if gym_active && pad.is_some() { self.taps[slot].preserve_analog_triggers(typed, &mut keys); }
            let pad = pad.map(|p| {
                let mut result = with_puzzle_keys(p, &keys, puzzle_active);
                if gym_active {
                    result.left_trigger = result.left_trigger.max(p.left_trigger);
                    result.right_trigger = result.right_trigger.max(p.right_trigger);
                }
                result
            });
            self.update(devices, slot, pad.map(Value::Pad), now, &mut events);
        }
        self.update(devices, KEYBOARD, Some(Value::Keys(if direct { Vec::new() } else { keys })), now, &mut events);
        events
    }

    /// Records a device's state: a reading when it changed, callbacks when
    /// the device came or went.
    fn update(
        &mut self,
        devices: &[Device; DEVICES],
        index: usize,
        value: Option<Value>,
        now: u64,
        events: &mut Vec<Event>,
    ) {
        let slot = &mut self.slots[index];
        let was = slot.connected;
        slot.connected = value.is_some();
        if let Some(value) = value
            && (!was || slot.history.back().is_none_or(|r| r.value != value))
        {
            slot.sequence += 1;
            if let Value::Pad(pad) = &value {
                stats::changed(index, slot.sequence, now, pad);
            }
            if slot.history.len() == HISTORY {
                slot.history.pop_front();
            }
            slot.history.push_back(Ref::new(Reading {
                vtable: &READING,
                refs: AtomicU32::new(1),
                device: &devices[index],
                sequence: slot.sequence,
                timestamp: now,
                value,
            }));
        }
        if was != slot.connected {
            tracing::debug!(device = index, connected = !was, "input device: connection changed");
            let (current, previous) = if was {
                (0, STATUS_CONNECTED)
            } else {
                (STATUS_CONNECTED, 0)
            };
            events.extend(
                self.callbacks
                    .iter()
                    .filter(|r| r.matches(devices, index) && r.status & STATUS_CONNECTED != 0)
                    .map(|r| r.event(index, now, current, previous)),
            );
        }
    }
}

#[cfg(test)]
mod connection_tests {
    use super::*;

    extern "system" fn ignore(_: u64, _: *mut c_void, _: *const Device, _: u64, _: u32, _: u32) {}

    /// A hub's state with the title registered for gamepad connections.
    fn state() -> State {
        State {
            mapped: true,
            drop_pause: Default::default(),
            takeover: Default::default(),
            taps: Default::default(),
            puzzle: Default::default(),
            fishing_reel: Default::default(),
            slots: Default::default(),
            callbacks: vec![Registration {
                token: 1,
                device: 0,
                kind: GAMEPAD_KIND,
                status: STATUS_CONNECTED,
                context: 0,
                callback: ignore,
            }],
            pending: Vec::new(),
            running: Vec::new(),
        }
    }

    /// What the title is told in one poll: (device, connected) per callback.
    fn told(
        state: &mut State,
        devices: &[Device; DEVICES],
        pads: [Option<PadState>; PADS],
    ) -> Vec<(usize, bool)> {
        let events = state.poll(devices, pads, Vec::new(), false);
        events
            .iter()
            .map(|e| (e.device, e.current & STATUS_CONNECTED != 0))
            .collect()
    }

    #[test]
    fn a_pad_connecting_beside_the_stand_in_leaves_the_titles_gamepad_connected() {
        let _guard = mouse::test_lock();
        let devices: [Device; DEVICES] = std::array::from_fn(Device::new);
        let pad = Some(PadState::default());
        let mut s = state();
        assert_eq!(told(&mut s, &devices, [None; PADS]), [(FALLBACK, true)]);
        // The title is told of no change: the device it took as its gamepad
        // stays, and no "controller disconnected" screen comes up.
        assert_eq!(told(&mut s, &devices, [None, pad, None, None]), []);
        assert_eq!(told(&mut s, &devices, [None, pad, None, None]), []);
        // A second pad is a device of its own.
        assert_eq!(told(&mut s, &devices, [None, pad, pad, None]), [(2, true)]);
        // A pad there from the start is a device of its own, and the stand-in
        // never connects.
        let mut s = state();
        assert_eq!(told(&mut s, &devices, [pad, None, None, None]), [(0, true)]);
    }
}

/// The host's input: pads from SDL when it starts, else from XInput and,
/// unless `LARP_DUALSENSE=0`, PlayStation pads over HID; the keyboard either
/// way.
fn host() -> Box<dyn Source> {
    match sdl::start() {
        Ok(sdl) => sdl,
        Err(why) => {
            let hid = playstation::mode() != playstation::Mode::Off;
            tracing::warn!("{}", no_sdl_note(hid, &why));
            Box::new(host::Host::default())
        }
    }
}

/// The log line when SDL does not start, saying which pads larp's own backend
/// reads: XInput's, and DualShock 4 / DualSense over HID when `hid`.
fn no_sdl_note(hid: bool, why: &str) -> String {
    if hid {
        format!("host pads: from XInput, and DualShock 4 / DualSense over HID: {why}")
    } else {
        format!(
            "host pads: from XInput only (LARP_DUALSENSE=0 turns off DualShock 4 / DualSense over HID): {why}"
        )
    }
}

#[cfg(test)]
#[test]
fn no_sdl_note_names_the_hid_pads_only_when_they_are_read() {
    let on = no_sdl_note(true, "SDL3.dll not loaded from X");
    assert_eq!(
        on,
        "host pads: from XInput, and DualShock 4 / DualSense over HID: SDL3.dll not loaded from X"
    );
    let off = no_sdl_note(false, "SDL3.dll not loaded from X");
    assert!(off.starts_with("host pads: from XInput only"));
    assert!(off.contains("LARP_DUALSENSE=0"));
    assert!(off.ends_with(": SDL3.dll not loaded from X"));
}

static HUB: LazyLock<&'static Hub> = LazyLock::new(|| Hub::start(script::wrap(host())));

type This = *const Object;
type Out = *mut *const c_void;

/// The DLL's only export (ordinal 1): the input object, static and shared.
pub extern "system" fn GameInputCreate(out: *mut This) -> HRESULT {
    tracing::debug!("GameInputCreate: called");
    if out.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: checked non-null; the title passes room for a pointer.
    unsafe { out.write(&HUB.object) };
    S_OK
}

fn hub(this: This) -> &'static Hub {
    // SAFETY: `this` is a hub's object; hubs are never freed.
    unsafe { &*(*this).hub }
}

/// Clears a COM out pointer and returns `hr`.
fn fail(out: Out, hr: HRESULT) -> HRESULT {
    if !out.is_null() {
        // SAFETY: checked non-null; the title passes room for a pointer.
        unsafe { out.write(std::ptr::null()) };
    }
    hr
}

/// Gives the title a reference to `reading`, or fails as with none.
fn hand(out: Out, reading: Option<&Ref>) -> HRESULT {
    match reading {
        _ if out.is_null() => E_INVALIDARG,
        Some(reading) => {
            // SAFETY: checked non-null; the title passes room for a pointer.
            unsafe { out.write(reading.share().cast()) };
            S_OK
        }
        None => fail(out, READING_NOT_FOUND),
    }
}

extern "system" fn no_interface(_: *const c_void, _iid: *const c_void, out: Out) -> HRESULT {
    tracing::warn!("input: QueryInterface not implemented");
    fail(out, E_NOINTERFACE)
}
/// The input object and devices live as long as the process.
extern "system" fn add_ref(_: *const c_void) -> u32 {
    1
}

extern "system" fn timestamp(_: This) -> u64 {
    stats::timestamp();
    now()
}

extern "system" fn current_reading(
    this: This,
    kind: u32,
    device: *const Device,
    out: Out,
) -> HRESULT {
    let hub = hub(this);
    stats::call(stats::Call::Current, hub.index(device));
    let mut state = hub.state();
    let newest = |i: usize| {
        state.slots[i]
            .history
            .back()
            .filter(|r| r.kind() & kind != 0)
    };
    let found = if device.is_null() {
        (0..DEVICES)
            .filter(|&i| state.slots[i].connected)
            .filter_map(newest)
            .max_by_key(|r| r.timestamp)
    } else {
        match hub.index(device) {
            None => return fail(out, E_INVALIDARG),
            Some(i) if !state.slots[i].connected => return fail(out, DEVICE_DISCONNECTED),
            Some(i) => newest(i),
        }
    };
    tracing::trace!(
        kind = format_args!("{kind:#x}"),
        device = ?hub.index(device),
        sequence = found.map(|r| r.sequence),
        "input: current reading"
    );
    counted(&state, hub.index(device), found, true);
    let seen = found.and_then(|r| match r.value {
        Value::Pad(p) => Some((hub.index(r.device)?, p)),
        _ => None,
    });
    let result = hand(out, found);
    if result == S_OK && let Some((slot, pad)) = seen { state.taps[slot].read(pad); }
    result
}

/// Counts what a reading call on `device` answers (`stats`).
fn counted(state: &State, device: Option<usize>, found: Option<&Ref>, current: bool) {
    match found {
        Some(r) if matches!(r.value, Value::Pad(_)) => {
            // SAFETY: our readings name one of the hub's devices.
            let index = unsafe { (*r.device).index };
            let newest = state.slots[index].sequence;
            stats::pad_reading(index, r.sequence, r.timestamp, newest, current);
        }
        Some(_) => {}
        None => stats::failed(device, false),
    }
}

/// The reading after (`forward`) or before `reference` on its device.
fn relative(
    this: This,
    reference: *const Reading,
    kind: u32,
    device: *const Device,
    out: Out,
    forward: bool,
) -> HRESULT {
    if reference.is_null() {
        return fail(out, E_INVALIDARG);
    }
    let hub = hub(this);
    // SAFETY: a reading we handed out and the title still holds.
    let reference = unsafe { &*reference };
    let call = if forward {
        stats::Call::Next
    } else {
        stats::Call::Previous
    };
    stats::call(call, hub.index(reference.device));
    // shortcut: with no device given only the reference's device is walked,
    // not every device's readings in time order; the title walks
    // only keyboard readings (one device) and the current pad's previous one.
    let Some(index) = hub.index(reference.device) else {
        return fail(out, E_INVALIDARG);
    };
    if !device.is_null() && !std::ptr::eq(device, reference.device) {
        return fail(out, E_INVALIDARG);
    }
    let state = hub.state();
    let history = &state.slots[index].history;
    if history
        .front()
        .is_none_or(|oldest| reference.sequence < oldest.sequence)
    {
        stats::failed(Some(index), true);
        return fail(out, REFERENCE_TOO_OLD);
    }
    let wanted = |r: &&Ref| r.kind() & kind != 0;
    let found = if forward {
        history
            .iter()
            .filter(|r| r.sequence > reference.sequence)
            .find(wanted)
    } else {
        history
            .iter()
            .rev()
            .filter(|r| r.sequence < reference.sequence)
            .find(wanted)
    };
    counted(&state, Some(index), found, false);
    hand(out, found)
}
extern "system" fn next_reading(
    this: This,
    reference: *const Reading,
    kind: u32,
    device: *const Device,
    out: Out,
) -> HRESULT {
    relative(this, reference, kind, device, out, true)
}
extern "system" fn previous_reading(
    this: This,
    reference: *const Reading,
    kind: u32,
    device: *const Device,
    out: Out,
) -> HRESULT {
    relative(this, reference, kind, device, out, false)
}
/// The device's reading at `time`, among those still kept.
extern "system" fn temporal_reading(
    this: This,
    time: u64,
    device: *const Device,
    out: Out,
) -> HRESULT {
    let hub = hub(this);
    stats::call(stats::Call::Temporal, hub.index(device));
    let Some(index) = hub.index(device) else {
        return fail(out, E_INVALIDARG);
    };
    let state = hub.state();
    let history = &state.slots[index].history;
    let found = history.iter().rev().find(|r| r.timestamp <= time);
    counted(&state, Some(index), found, false);
    hand(out, found)
}

static NEXT_TOKEN: AtomicU64 = AtomicU64::new(1);

fn token(out: *mut u64) -> HRESULT {
    if !out.is_null() {
        // SAFETY: checked non-null.
        unsafe { out.write(NEXT_TOKEN.fetch_add(1, Ordering::Relaxed)) };
    }
    S_OK
}

// shortcut: reading callbacks never run; the title registers none
// (it polls).
extern "system" fn register_reading(
    _: This,
    _device: *const c_void,
    _kind: u32,
    _threshold: f32,
    _context: *mut c_void,
    _callback: *const c_void,
    out: *mut u64,
) -> HRESULT {
    tracing::warn!("input: reading callbacks are never called");
    token(out)
}

/// Device callbacks run on our poll thread when a device comes or goes.
/// Enumeration reports the devices already there: blocking on the caller's
/// thread before we return (the title registers holding a lock its callback
/// takes again), asynchronous on the next poll.
extern "system" fn register_device(
    this: This,
    device: *const Device,
    kind: u32,
    status: u32,
    enumeration: u32,
    context: *mut c_void,
    callback: Option<DeviceCallback>,
    out: *mut u64,
) -> HRESULT {
    let Some(callback) = callback else {
        return E_INVALIDARG;
    };
    let hub = hub(this);
    let registration = Registration {
        token: NEXT_TOKEN.fetch_add(1, Ordering::Relaxed),
        device: device as usize,
        kind,
        status,
        context: context as usize,
        callback,
    };
    let mut found = Vec::new();
    {
        let mut state = hub.state();
        if enumeration != 0 && status & STATUS_CONNECTED != 0 {
            let now = now();
            found = (0..DEVICES)
                .filter(|&i| state.slots[i].connected && registration.matches(&hub.devices, i))
                .map(|i| registration.event(i, now, STATUS_CONNECTED, 0))
                .collect();
        }
        tracing::debug!(
            kind = format_args!("{kind:#x}"),
            enumeration,
            devices = found.len(),
            "input: device callback registered"
        );
        state.callbacks.push(registration);
        if enumeration == ASYNC_ENUMERATION {
            state.pending.append(&mut found);
        }
    }
    if !out.is_null() {
        // SAFETY: checked non-null.
        unsafe { out.write(registration.token) };
    }
    hub.deliver(found);
    S_OK
}
/// Guide button and keyboard layout callbacks: neither ever changes here.
extern "system" fn register_other(
    _: This,
    _device: *const c_void,
    _context: *mut c_void,
    _callback: *const c_void,
    out: *mut u64,
) -> HRESULT {
    token(out)
}

fn forget(this: This, token: u64) {
    let mut state = hub(this).state();
    state.callbacks.retain(|r| r.token != token);
    state.pending.retain(|e| e.registration.token != token);
}
extern "system" fn stop_callback(this: This, token: u64) {
    forget(this, token);
}
/// Stops the callback, then waits up to `timeout` µs for a call of it that
/// is running; false on time-out, or from inside that callback (it cannot
/// wait for itself), as documented. Either way it is never called again.
extern "system" fn unregister_callback(this: This, token: u64, timeout: u64) -> bool {
    forget(this, token);
    let hub = hub(this);
    let me = std::thread::current().id();
    let deadline = Instant::now().checked_add(Duration::from_micros(timeout));
    let mut state = hub.state();
    loop {
        let running = state.running.iter().filter(|r| r.0 == token);
        if running.clone().any(|r| r.1 == me) {
            return false;
        }
        if running.count() == 0 {
            return true;
        }
        state = match deadline {
            None => hub.returned.wait(state).unwrap_or_else(PoisonError::into_inner),
            Some(deadline) => {
                let Some(left) = deadline.checked_duration_since(Instant::now()) else {
                    return false;
                };
                let waited = hub.returned.wait_timeout(state, left);
                waited.unwrap_or_else(PoisonError::into_inner).0
            }
        };
    }
}

/// Dispatcher and aggregate device: no title of ours asks for them.
extern "system" fn create_dispatcher(_: This, out: Out) -> HRESULT {
    tracing::warn!("input: dispatcher not implemented");
    fail(out, E_NOTIMPL)
}
extern "system" fn create_aggregate(_: This, _kind: u32, out: Out) -> HRESULT {
    tracing::warn!("input: aggregate device not implemented");
    fail(out, E_NOTIMPL)
}
extern "system" fn find_by_id(this: This, id: *const [u8; 32], out: Out) -> HRESULT {
    if id.is_null() || out.is_null() {
        return fail(out, E_INVALIDARG);
    }
    // SAFETY: checked non-null; the title passes a device id.
    let id = unsafe { &*id };
    match hub(this).devices.iter().find(|d| d.info.id == *id) {
        Some(device) => {
            // SAFETY: checked non-null.
            unsafe { out.write((device as *const Device).cast()) };
            S_OK
        }
        None => fail(out, DEVICE_NOT_FOUND),
    }
}
/// Lookup by object, platform handle or platform string: our devices have
/// none of these.
extern "system" fn find_device(_: This, _value: *const c_void, out: Out) -> HRESULT {
    fail(out, DEVICE_NOT_FOUND)
}
extern "system" fn enable_oem_device(
    _: This,
    _vendor: u16,
    _product: u16,
    _interface: u8,
    _collection: u8,
) -> HRESULT {
    S_OK
}
extern "system" fn set_focus_policy(_: This, _policy: u32) {}

static INPUT: Table<22> = Table([
    no_interface as *const (),        // 0x00
    add_ref as *const (),             // 0x08 AddRef
    add_ref as *const (),             // 0x10 Release
    timestamp as *const (),           // 0x18
    current_reading as *const (),     // 0x20
    next_reading as *const (),        // 0x28
    previous_reading as *const (),    // 0x30
    temporal_reading as *const (),    // 0x38
    register_reading as *const (),    // 0x40
    register_device as *const (),     // 0x48
    register_other as *const (),      // 0x50 guide button
    register_other as *const (),      // 0x58 keyboard layout
    stop_callback as *const (),       // 0x60
    unregister_callback as *const (), // 0x68
    create_dispatcher as *const (),   // 0x70
    create_aggregate as *const (),    // 0x78
    find_by_id as *const (),          // 0x80
    find_device as *const (),         // 0x88 by object
    find_device as *const (),         // 0x90 by platform handle
    find_device as *const (),         // 0x98 by platform string
    enable_oem_device as *const (),   // 0xa0
    set_focus_policy as *const (),    // 0xa8
]);

extern "system" fn device_info(this: *const Device) -> *const DeviceInfo {
    // SAFETY: one of our devices.
    unsafe { &(*this).info }
}
extern "system" fn device_status(this: *const Device) -> u32 {
    // SAFETY: one of our devices.
    let device = unsafe { &*this };
    if device.hub().state().slots[device.index].connected {
        STATUS_CONNECTED
    } else {
        0
    }
}
/// The host slot that rumble set on device `index` goes to: a pad's own, and
/// for the stand-in's device the slot of the pad on it (`taken_over`), if
/// any. The keyboard has none.
fn rumble_slot(index: usize, taken_over: impl FnOnce() -> Option<usize>) -> Option<usize> {
    match index {
        FALLBACK => taken_over(),
        slot if slot < PADS => Some(slot),
        _ => None,
    }
}

#[cfg(test)]
#[test]
fn rumble_on_the_stand_in_device_reaches_the_pad_on_it() {
    assert_eq!(rumble_slot(FALLBACK, || Some(2)), Some(2));
    assert_eq!(rumble_slot(FALLBACK, || None), None);
    assert_eq!(rumble_slot(1, || Some(2)), Some(1));
    assert_eq!(rumble_slot(KEYBOARD, || Some(2)), None);
}

// shortcut: trigger motors are dropped. XInput has none; SDL drives them
// (`SDL_RumbleGamepadTriggers`) on pads that have them, and is not asked to.
// The title sends trigger levels in slot 0x50.
extern "system" fn set_rumble(this: *const Device, params: *const [f32; 4]) {
    // SAFETY: one of our devices.
    let device = unsafe { &*this };
    let Some(slot) = rumble_slot(device.index, || device.hub().state().takeover.slot()) else {
        return;
    };
    let [low, high, left_trigger, right_trigger] = if params.is_null() {
        [0.0; 4]
    } else {
        // SAFETY: checked non-null; four motor levels.
        unsafe { *params }
    };
    if playstation::enabled() {
        playstation::set_levels(left_trigger, right_trigger);
    }
    let speed = |level: f32| (level.clamp(0.0, 1.0) * f32::from(u16::MAX)) as u16;
    // The call returns at once, as the API's does: the levels are left for
    // the rumble thread, which sets the newest on the host. The title calls
    // this from its input update; the host's call can block, and under the
    // source's lock it held up the readings as well.
    let asked = Instant::now();
    let wanted = RUMBLE_SET | u64::from(speed(low)) << 16 | u64::from(speed(high));
    device.hub().rumble[slot].store(wanted, Ordering::Relaxed);
    stats::rumble(asked.elapsed());
}

const RUMBLE_SET: u64 = 1 << 32;
extern "system" fn unsupported<const SLOT: usize>(_: *const c_void) -> HRESULT {
    tracing::warn!(
        slot = format_args!("{SLOT:#x}"),
        "input device: method not implemented"
    );
    E_NOTIMPL
}

static DEVICE: Table<21> = Table([
    no_interface as *const (),        // 0x00
    add_ref as *const (),             // 0x08 AddRef
    add_ref as *const (),             // 0x10 Release
    device_info as *const (),         // 0x18
    device_status as *const (),       // 0x20
    unsupported::<0x28> as *const (), // battery
    unsupported::<0x30> as *const (), // force feedback
    unsupported::<0x38> as *const (), //
    unsupported::<0x40> as *const (), //
    unsupported::<0x48> as *const (), // haptics
    set_rumble as *const (),          // 0x50
    unsupported::<0x58> as *const (), // input synchronization
    unsupported::<0x60> as *const (), //
    unsupported::<0x68> as *const (), // power off
    unsupported::<0x70> as *const (), // raw device access
    unsupported::<0x78> as *const (), //
    unsupported::<0x80> as *const (), //
    unsupported::<0x88> as *const (), //
    unsupported::<0x90> as *const (), //
    unsupported::<0x98> as *const (), //
    unsupported::<0xa0> as *const (), //
]);

fn reading<'a>(this: *const Reading) -> &'a Reading {
    // SAFETY: a reading we handed out and the title still holds.
    unsafe { &*this }
}
extern "system" fn reading_add_ref(this: *const Reading) -> u32 {
    reading(this).refs.fetch_add(1, Ordering::Relaxed) + 1
}
extern "system" fn reading_release(this: *const Reading) -> u32 {
    let left = reading(this).refs.fetch_sub(1, Ordering::AcqRel) - 1;
    if left == 0 {
        // SAFETY: the last reference is gone; `Ref::new` boxed it.
        drop(unsafe { Box::from_raw(this.cast_mut()) });
    }
    left
}
extern "system" fn input_kind(this: *const Reading) -> u32 {
    reading(this).kind()
}
extern "system" fn sequence_number(this: *const Reading, kind: u32) -> u64 {
    let reading = reading(this);
    if reading.kind() & kind != 0 {
        reading.sequence
    } else {
        0
    }
}
extern "system" fn reading_timestamp(this: *const Reading) -> u64 {
    reading(this).timestamp
}
extern "system" fn reading_device(this: *const Reading, out: *mut *const Device) {
    if !out.is_null() {
        // SAFETY: checked non-null; devices need no reference.
        unsafe { out.write(reading(this).device) };
    }
}
extern "system" fn key_count(this: *const Reading) -> u32 {
    match &reading(this).value {
        Value::Keys(keys) => keys.len() as u32,
        Value::Pad(_) => 0,
    }
}
extern "system" fn key_state(this: *const Reading, count: u32, out: *mut KeyState) -> u32 {
    let Value::Keys(keys) = &reading(this).value else {
        return 0;
    };
    if out.is_null() {
        return 0;
    }
    let n = keys.len().min(count as usize);
    // SAFETY: the title passes room for `count` keys.
    unsafe { std::ptr::copy_nonoverlapping(keys.as_ptr(), out, n) };
    n as u32
}
extern "system" fn gamepad_state(this: *const Reading, out: *mut PadState) -> bool {
    match &reading(this).value {
        Value::Pad(state) if !out.is_null() => {
            // SAFETY: checked non-null.
            unsafe { out.write(*state) };
            true
        }
        _ => false,
    }
}
/// Kinds our devices do not have: no count, no state.
extern "system" fn nothing(_: *const c_void) -> usize {
    0
}

static READING: Table<25> = Table([
    no_interface as *const (),      // 0x00
    reading_add_ref as *const (),   // 0x08
    reading_release as *const (),   // 0x10
    input_kind as *const (),        // 0x18
    sequence_number as *const (),   // 0x20
    reading_timestamp as *const (), // 0x28
    reading_device as *const (),    // 0x30
    nothing as *const (),           // 0x38 raw report
    nothing as *const (),           // 0x40 controller axes, buttons, switches
    nothing as *const (),           // 0x48
    nothing as *const (),           // 0x50
    nothing as *const (),           // 0x58
    nothing as *const (),           // 0x60
    nothing as *const (),           // 0x68
    key_count as *const (),         // 0x70
    key_state as *const (),         // 0x78
    nothing as *const (),           // 0x80 mouse
    nothing as *const (),           // 0x88 touch
    nothing as *const (),           // 0x90
    nothing as *const (),           // 0x98 motion
    nothing as *const (),           // 0xa0 arcade stick
    nothing as *const (),           // 0xa8 flight stick
    gamepad_state as *const (),     // 0xb0
    nothing as *const (),           // 0xb8 racing wheel
    nothing as *const (),           // 0xc0 UI navigation
]);

pub(crate) fn module() -> HleModule {
    HleModule {
        name: "gameinput",
        dlls: &["gameinput.dll"],
        // Titles import it by ordinal only.
        exports: vec![HleExport {
            name: "#1",
            address: GameInputCreate as *const () as usize,
        }],
    }
}

/// Host input: XInput pads, the keyboard while our process has focus.
mod host {
    use std::time::{Duration, Instant};

    use windows_sys::Win32::System::Threading::GetCurrentProcessId;
    use windows_sys::Win32::UI::Input::KeyboardAndMouse::{
        GetAsyncKeyState, MAPVK_VK_TO_VSC_EX, MapVirtualKeyW, VK_DELETE, VK_DOWN, VK_INSERT,
        VK_PRIOR, VK_RETURN,
    };
    use windows_sys::Win32::UI::Input::XboxController::{
        XINPUT_GAMEPAD, XINPUT_GAMEPAD_A, XINPUT_GAMEPAD_B, XINPUT_GAMEPAD_BACK,
        XINPUT_GAMEPAD_DPAD_DOWN, XINPUT_GAMEPAD_DPAD_LEFT, XINPUT_GAMEPAD_DPAD_RIGHT,
        XINPUT_GAMEPAD_DPAD_UP, XINPUT_GAMEPAD_LEFT_SHOULDER, XINPUT_GAMEPAD_LEFT_THUMB,
        XINPUT_GAMEPAD_RIGHT_SHOULDER, XINPUT_GAMEPAD_RIGHT_THUMB, XINPUT_GAMEPAD_START,
        XINPUT_GAMEPAD_X, XINPUT_GAMEPAD_Y, XINPUT_STATE, XINPUT_VIBRATION, XInputGetState,
        XInputSetState,
    };
    use windows_sys::Win32::UI::WindowsAndMessaging::{
        GetForegroundWindow, GetWindowThreadProcessId,
    };

    use super::*;

    /// Asking XInput about an empty slot is slow (up to 67 ms),
    /// so a thread of its own does it, this often
    /// ([`empty_slots`]); the poll thread asks only about slots with a pad.
    const EMPTY_SLOT_RECHECK: Duration = Duration::from_secs(1);
    /// Per host slot: a pad was there when it was last asked about.
    static CONNECTED: [std::sync::atomic::AtomicBool; PADS] = [const { std::sync::atomic::AtomicBool::new(false) }; PADS];
    /// A trigger pressed past this counts as down in the edge lines.
    const TRIGGER_DOWN: u8 = 128;

    /// Asks XInput about every slot that had no pad when last asked.
    fn empty_slots() {
        for (slot, connected) in CONNECTED.iter().enumerate() {
            if connected.load(Ordering::Relaxed) {
                continue;
            }
            let mut state = XINPUT_STATE::default();
            let asked = Instant::now();
            // SAFETY: room for the state.
            let found = unsafe { XInputGetState(slot as u32, &mut state) } == 0;
            stats::get_state(asked.elapsed(), false);
            connected.store(found, Ordering::Relaxed);
        }
    }

    const BUTTONS: [(u16, u32); 14] = [
        (XINPUT_GAMEPAD_START, MENU),
        (XINPUT_GAMEPAD_BACK, VIEW),
        (XINPUT_GAMEPAD_A, A),
        (XINPUT_GAMEPAD_B, B),
        (XINPUT_GAMEPAD_X, X),
        (XINPUT_GAMEPAD_Y, Y),
        (XINPUT_GAMEPAD_DPAD_UP, UP),
        (XINPUT_GAMEPAD_DPAD_DOWN, DOWN),
        (XINPUT_GAMEPAD_DPAD_LEFT, LEFT),
        (XINPUT_GAMEPAD_DPAD_RIGHT, RIGHT),
        (XINPUT_GAMEPAD_LEFT_SHOULDER, LEFT_SHOULDER),
        (XINPUT_GAMEPAD_RIGHT_SHOULDER, RIGHT_SHOULDER),
        (XINPUT_GAMEPAD_LEFT_THUMB, LEFT_STICK),
        (XINPUT_GAMEPAD_RIGHT_THUMB, RIGHT_STICK),
    ];

    /// Raw values, no dead zone: titles apply their own.
    pub(super) fn convert(pad: &XINPUT_GAMEPAD) -> PadState {
        let stick = |v: i16| (f32::from(v) / 32767.0).max(-1.0);
        PadState {
            buttons: BUTTONS
                .iter()
                .filter(|(host, _)| pad.wButtons & host != 0)
                .fold(0, |all, (_, bit)| all | bit),
            left_trigger: f32::from(pad.bLeftTrigger) / 255.0,
            right_trigger: f32::from(pad.bRightTrigger) / 255.0,
            left_x: stick(pad.sThumbLX),
            left_y: stick(pad.sThumbLY),
            right_x: stick(pad.sThumbRX),
            right_y: stick(pad.sThumbRY),
        }
    }

    /// Our button bits as XInput's.
    pub(super) fn xinput_buttons(buttons: u32) -> u16 {
        BUTTONS.iter().filter(|(_, bit)| buttons & bit != 0).fold(0, |all, (host, _)| all | host)
    }

    /// Native PlayStation HID pad IDs currently assigned to each slot.
    static PS_SLOT_IDS: [AtomicU64; PADS] = [const { AtomicU64::new(u64::MAX) }; PADS];

    fn ps_slot(slot: usize, id: u64) {
        if PS_SLOT_IDS[slot].load(Ordering::Relaxed) != id {
            ACTIVITY.gone(slot);
            PS_SLOT_IDS[slot].store(id, Ordering::Relaxed);
        }
    }

    fn xinput_state(slot: usize, packets: &mut Packets) -> Option<XINPUT_STATE> {
        if CONNECTED[slot].load(Ordering::Relaxed) {
            let mut state = XINPUT_STATE::default();
            let asked = Instant::now();
            // SAFETY: room for the state.
            let failed = unsafe { XInputGetState(slot as u32, &mut state) } != 0;
            stats::get_state(asked.elapsed(), !failed);
            if !failed {
                return Some(state);
            }
            CONNECTED[slot].store(false, Ordering::Relaxed);
            packets.gone(slot);
        }
        None
    }

    #[derive(Default)]
    pub(super) struct Host {
        xinput: [Option<XINPUT_STATE>; PADS],
        packets: Packets,
        ps_cache: Vec<(u64, PadState)>,
    }

    impl Source for Host {
        fn pad(&mut self, slot: usize) -> Option<PadState> {
            // The slots are asked about once here, so that the first poll
            // sees the pads there are, then by a thread of their own.
            static EMPTY: std::sync::Once = std::sync::Once::new();
            EMPTY.call_once(|| {
                empty_slots();
                std::thread::spawn(|| {
                    larp_tracy::thread_name("gameinput: empty slots");
                    loop {
                        std::thread::sleep(EMPTY_SLOT_RECHECK);
                        empty_slots();
                    }
                });
            });
            if slot == 0 {
                if super::playstation::mode() == super::playstation::Mode::Off {
                    self.ps_cache.clear();
                } else {
                    super::playstation::pads_into(&mut self.ps_cache);
                }
                self.xinput = super::playstation::read_xinput_slots(
                    |i| xinput_state(i, &mut self.packets),
                    |i| ps_slot(i, u64::MAX),
                );
            }
            // Publish readings in slot order so automatic button prompts follow
            // the same input when both kinds of pad are active in one poll.
            if let Some(state) = &self.xinput[slot] {
                let down = u32::from(state.Gamepad.wButtons)
                    | (u32::from(state.Gamepad.bLeftTrigger >= TRIGGER_DOWN) << 16)
                    | (u32::from(state.Gamepad.bRightTrigger >= TRIGGER_DOWN) << 17);
                let pad = convert(&state.Gamepad);
                self.packets.read(slot, state.dwPacketNumber, down, &pad);
                return Some(pad);
            }
            if let Some((ps_id, ps_pad)) = super::playstation::hid_for_slot(slot, &self.ps_cache, |i| {
                PS_SLOT_IDS[i].load(Ordering::Relaxed)
            }) {
                ps_slot(slot, ps_id);
                observe_host_pad(slot, &ps_pad);
                if ps_pad.pressed() {
                    note_input(LastInput::PlayStationPad);
                    mouse::note_pad_activity();
                }
                return Some(ps_pad);
            }
            ps_slot(slot, u64::MAX);
            None
        }

        fn keys(&mut self) -> Vec<KeyState> {
            keys()
        }

        fn rumbler(&self) -> Rumbler {
            Box::new(|slot, low, high| {
                let ps_id = PS_SLOT_IDS[slot].load(Ordering::Relaxed);
                if ps_id != u64::MAX {
                    super::playstation::rumble(ps_id, low, high);
                    return;
                }
                let speeds = XINPUT_VIBRATION {
                    wLeftMotorSpeed: low,
                    wRightMotorSpeed: high,
                };
                let asked = Instant::now();
                // SAFETY: a valid vibration; an empty slot just fails.
                unsafe { XInputSetState(slot as u32, &speeds) };
                stats::set_state(asked.elapsed());
            })
        }
    }

    /// Stops motors on any connected XInput pad on exit (idempotent; no-op when
    /// no XInput slot was marked connected).
    pub(super) fn stop_xinput_rumble() {
        let zero = XINPUT_VIBRATION {
            wLeftMotorSpeed: 0,
            wRightMotorSpeed: 0,
        };
        for (slot, connected) in CONNECTED.iter().enumerate() {
            if connected.swap(false, Ordering::AcqRel) {
                // SAFETY: plain struct; an empty slot just fails.
                unsafe { XInputSetState(slot as u32, &zero) };
            }
        }
    }

    /// Keys held down while our process has focus, none without it.
    pub(super) fn keys() -> Vec<KeyState> {
        if !focused() {
            return Vec::new();
        }
        // Left/right modifier keys only, as devices report them; no mouse buttons (below 0x08).
        let held = (0x08..=0xFE_u8)
            .filter(|vk| !(0x10..=0x12).contains(vk))
            // SAFETY: plain queries.
            .filter(|&vk| unsafe { GetAsyncKeyState(i32::from(vk)) } < 0);
        SHARED_KEYS.key_states(held)
    }

    // Set 1 scan codes of the numeric keypad, which sits in the same place
    // on every layout. Wine's MapVirtualKeyW answers 0 for these VKs, so
    // the title would read a keypad key with no scan code.
    const fn keypad_scan(vk: u8) -> u32 {
        match vk {
            0x60 => 0x52, // VK_NUMPAD0
            0x61 => 0x4F,
            0x62 => 0x50,
            0x63 => 0x51,
            0x64 => 0x4B,
            0x65 => 0x4C,
            0x66 => 0x4D,
            0x67 => 0x47,
            0x68 => 0x48,
            0x69 => 0x49, // VK_NUMPAD9
            0x6A => 0x37, // VK_MULTIPLY
            0x6B => 0x4E, // VK_ADD
            0x6D => 0x4A, // VK_SUBTRACT
            0x6E => 0x53, // VK_DECIMAL
            0x6F => 0xE035, // VK_DIVIDE
            _ => 0,
        }
    }

    /// The keypad's fixed scan code, or the layout mapping for other keys.
    const fn scan_for(vk: u8, mapped: u32) -> u32 {
        let fixed = keypad_scan(vk);
        if fixed != 0 { fixed } else { mapped }
    }

    // Both Enter keys share VK_RETURN. With Num Lock off, the keypad also
    // shares VKs with the navigation cluster. Only the window message tells
    // us which physical key was pressed. GetAsyncKeyState still gates the VK.
    fn shared_key(vk: u16) -> bool {
        matches!(vk, VK_RETURN | VK_PRIOR..=VK_DOWN | VK_INSERT | VK_DELETE)
    }

    #[derive(Clone, Copy)]
    struct KeySides {
        plain: bool,
        extended: bool,
    }

    type KeyTable = [KeySides; 256];
    const NO_KEYS: KeyTable = [KeySides { plain: false, extended: false }; 256];
    struct SharedKeys(Mutex<Option<KeyTable>>);

    static SHARED_KEYS: SharedKeys = SharedKeys::new();

    /// Remember the extended bit before the window routes keys to the menu.
    pub(super) fn keyboard_message(message: u32, wparam: usize, lparam: isize) {
        SHARED_KEYS.message(message, wparam, lparam);
    }

    impl SharedKeys {
        const fn new() -> Self {
            Self(Mutex::new(None))
        }

        fn message(&self, message: u32, wparam: usize, lparam: isize) {
            use windows_sys::Win32::UI::WindowsAndMessaging as wm;

            let down = match message {
                wm::WM_KEYDOWN | wm::WM_SYSKEYDOWN => true,
                wm::WM_KEYUP | wm::WM_SYSKEYUP => false,
                wm::WM_SETFOCUS => {
                    *lock(&self.0) = Some(NO_KEYS);
                    return;
                }
                wm::WM_KILLFOCUS => {
                    *lock(&self.0) = None;
                    return;
                }
                _ => return,
            };
            let Ok(vk) = u8::try_from(wparam) else { return };
            if shared_key(u16::from(vk)) {
                let mut keys = lock(&self.0);
                let keys = keys.get_or_insert(NO_KEYS);
                let sides = &mut keys[usize::from(vk)];
                if lparam & (1 << 24) != 0 {
                    sides.extended = down;
                } else {
                    sides.plain = down;
                }
            }
        }

        fn sides(&self, vk: u8) -> KeySides {
            // Polling can beat WM_KEYDOWN. Once the window reports focus
            // or keys, wait for the extended bit to avoid reporting main
            // Enter just before keypad Enter.
            if let Some(keys) = lock(&self.0).as_ref() {
                return keys[usize::from(vk)];
            }
            // Without window messages, assume the main keyboard.
            let enter = u16::from(vk) == VK_RETURN;
            KeySides { plain: enter, extended: !enter }
        }

        fn key_states(&self, held: impl Iterator<Item = u8>) -> Vec<KeyState> {
            let mut keys = Vec::new();
            for vk in held {
                // SAFETY: plain layout query.
                let scan = scan_for(vk, unsafe { MapVirtualKeyW(u32::from(vk), MAPVK_VK_TO_VSC_EX) });
                let key = |scan_code| KeyState {
                    scan_code,
                    virtual_key: vk,
                    // The title reads only scan codes and virtual keys.
                    ..Default::default()
                };
                if !shared_key(u16::from(vk)) || scan == 0 {
                    keys.push(key(scan));
                    continue;
                }
                // MapVirtualKeyW can return the keypad scan for either key.
                let sides = self.sides(vk);
                let base = scan & 0xFF;
                if sides.plain {
                    keys.push(key(base));
                }
                if sides.extended {
                    keys.push(key(base | 0xE000));
                }
            }
            keys
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn key_states_preserve_order_and_virtual_keys() {
            let keys = SharedKeys::new().key_states([b'A', b'B', b'Z'].into_iter());

            assert_eq!(
                keys.iter().map(|key| key.virtual_key).collect::<Vec<_>>(),
                [b'A', b'B', b'Z']
            );
            assert!(keys.iter().all(|key| key.code_point == 0 && !key.dead_key));
        }

        fn read_pair(keys: Vec<KeyState>) -> [(u8, u32); 2] {
            let reading = Reading {
                vtable: &READING,
                refs: AtomicU32::new(1),
                device: std::ptr::null(),
                sequence: 1,
                timestamp: 0,
                value: Value::Keys(keys),
            };
            let mut out = [KeyState::default(); 2];
            assert_eq!(key_count(&reading), 2);
            assert_eq!(key_state(&reading, 2, out.as_mut_ptr()), 2);
            out.map(|key| (key.virtual_key, key.scan_code))
        }

        #[test]
        fn keypad_keys_keep_a_scan_code_when_the_layout_gives_none() {
            use windows_sys::Win32::UI::Input::KeyboardAndMouse::*;

            // Set 1 make codes from the Win32 keyboard input table.
            for (vk, scan) in [
                (VK_NUMPAD0, 0x52),
                (VK_NUMPAD1, 0x4F),
                (VK_NUMPAD2, 0x50),
                (VK_NUMPAD3, 0x51),
                (VK_NUMPAD4, 0x4B),
                (VK_NUMPAD5, 0x4C),
                (VK_NUMPAD6, 0x4D),
                (VK_NUMPAD7, 0x47),
                (VK_NUMPAD8, 0x48),
                (VK_NUMPAD9, 0x49),
                (VK_MULTIPLY, 0x37),
                (VK_ADD, 0x4E),
                (VK_SUBTRACT, 0x4A),
                (VK_DECIMAL, 0x53),
                (VK_DIVIDE, 0xE035),
            ] {
                // Wine's MapVirtualKeyW answers 0 for keypad VKs.
                assert_eq!(scan_for(vk as u8, 0), scan, "VK {vk:#x}");
            }
            // Keypad positions stay fixed even if the host returns a wrong mapping.
            assert_eq!(scan_for(VK_NUMPAD8 as u8, 0x48), 0x48);
            assert_eq!(scan_for(VK_DECIMAL as u8, 0x79), 0x53);
            assert_eq!(scan_for(VK_NUMPAD1 as u8, 0x79), 0x4F);
            assert_eq!(scan_for(b'A', 0x1E), 0x1E);
            assert_eq!(scan_for(b'A', 0), 0);
            assert_eq!(scan_for(VK_SEPARATOR as u8, 0), 0);
        }

        /// Wine answers the reverse lookup of E0 1D, E0 38 and E0 35 with
        /// the key without E0 (left Ctrl, left Alt, the main `/`); the exact
        /// extended scan codes are checked before it, so only these three
        /// folds are let through.
        fn host_folds_to_plain_key(extended: u16, plain: u16, vk: u32) -> bool {
            use windows_sys::Win32::UI::Input::KeyboardAndMouse::*;
            matches!(extended, VK_RCONTROL | VK_RMENU | VK_DIVIDE) && vk == u32::from(plain)
        }

        #[test]
        fn only_three_folds_to_the_plain_key_pass_the_reverse_lookup() {
            use windows_sys::Win32::UI::Input::KeyboardAndMouse::*;

            for (extended, plain) in [
                (VK_RCONTROL, VK_LCONTROL),
                (VK_RMENU, VK_LMENU),
                (VK_DIVIDE, VK_OEM_2),
            ] {
                assert!(host_folds_to_plain_key(extended, plain, u32::from(plain)));
            }
            for (extended, plain, vk) in [
                (VK_RMENU, VK_LMENU, VK_LCONTROL),
                (VK_RCONTROL, VK_LCONTROL, VK_LMENU),
                (VK_DIVIDE, VK_OEM_2, VK_OEM_MINUS),
                (VK_RMENU, VK_LMENU, VK_RMENU),
                (VK_UP, VK_NUMPAD8, VK_NUMPAD8),
                (VK_DELETE, VK_DECIMAL, VK_DECIMAL),
                (VK_RMENU, VK_LMENU, 0),
            ] {
                assert!(
                    !host_folds_to_plain_key(extended, plain, u32::from(vk)),
                    "{extended:#x} to {vk:#x}"
                );
            }
        }

        #[test]
        fn extended_scan_codes_survive_keyboard_readings() {
            use windows_sys::Win32::UI::Input::KeyboardAndMouse::*;
            use windows_sys::Win32::UI::WindowsAndMessaging as wm;

            // Set 1 make codes from the Win32 keyboard input table. The key
            // at 0x35 prints different characters on different layouts.
            // SAFETY: plain layout query.
            let slash = unsafe { MapVirtualKeyW(0x35, MAPVK_VSC_TO_VK_EX) } as u16;
            let mut wrong = Vec::new();
            for (extended, plain, scan) in [
                (VK_UP, VK_NUMPAD8, 0x48),
                (VK_DOWN, VK_NUMPAD2, 0x50),
                (VK_LEFT, VK_NUMPAD4, 0x4B),
                (VK_RIGHT, VK_NUMPAD6, 0x4D),
                (VK_INSERT, VK_NUMPAD0, 0x52),
                (VK_DELETE, VK_DECIMAL, 0x53),
                (VK_HOME, VK_NUMPAD7, 0x47),
                (VK_END, VK_NUMPAD1, 0x4F),
                (VK_PRIOR, VK_NUMPAD9, 0x49),
                (VK_NEXT, VK_NUMPAD3, 0x51),
                (VK_RCONTROL, VK_LCONTROL, 0x1D),
                (VK_RMENU, VK_LMENU, 0x38),
                (VK_DIVIDE, slash, 0x35),
            ] {
                let pair = [extended as u8, plain as u8];
                let keyboard = SharedKeys::new();
                let out = read_pair(keyboard.key_states(pair.into_iter()));
                let want = [(pair[0], 0xE000 | scan), (pair[1], scan)];
                if out != want {
                    wrong.push(format!(
                        "{extended:#x}/{plain:#x}: read {out:x?}, want {want:x?}"
                    ));
                    continue;
                }
                keyboard.message(wm::WM_SETFOCUS, 0, 0);
                keyboard.message(wm::WM_KEYDOWN, usize::from(extended), 1 << 24);
                keyboard.message(wm::WM_KEYDOWN, usize::from(plain), 0);
                let held = read_pair(keyboard.key_states(pair.into_iter()));
                if held != out {
                    wrong.push(format!(
                        "{extended:#x}/{plain:#x}: held {held:x?}, want {out:x?}"
                    ));
                }
                // SAFETY: plain layout query. The non-extended keypad scan
                // alone cannot recover Num Lock, so check its VK above.
                let vk = unsafe { MapVirtualKeyW(out[0].1, MAPVK_VSC_TO_VK_EX) };
                if vk != u32::from(extended) && !host_folds_to_plain_key(extended, plain, vk) {
                    wrong.push(format!(
                        "{extended:#x}: {:#x} maps back to {vk:#x}",
                        out[0].1
                    ));
                }
            }
            assert!(wrong.is_empty(), "{}", wrong.join("\n"));
        }

        #[test]
        fn shared_virtual_keys_keep_both_physical_keys_until_release() {
            use windows_sys::Win32::UI::Input::KeyboardAndMouse::VK_UP;
            use windows_sys::Win32::UI::WindowsAndMessaging as wm;

            const EXTENDED: isize = 1 << 24;
            for (vk, scan, fallback) in [(VK_RETURN, 0x1C, 0x1C), (VK_UP, 0x48, 0xE048)] {
                let keyboard = SharedKeys::new();
                let held = || keyboard.key_states(std::iter::once(vk as u8));
                let message = |msg, flags| keyboard.message(msg, usize::from(vk), flags);
                let single = |scan_code| {
                    assert_eq!(
                        held(),
                        [KeyState { virtual_key: vk as u8, scan_code, ..Default::default() }]
                    );
                };
                single(fallback);
                message(wm::WM_SETFOCUS, 0);
                assert!(held().is_empty());
                message(wm::WM_KEYDOWN, EXTENDED);
                single(0xE000 | scan);
                message(wm::WM_KEYDOWN, 0);
                message(wm::WM_KEYDOWN, 1 << 30);
                assert_eq!(
                    read_pair(held()),
                    [(vk as u8, scan), (vk as u8, 0xE000 | scan)]
                );
                message(wm::WM_KEYUP, EXTENDED);
                single(scan);
                message(wm::WM_SYSKEYDOWN, EXTENDED);
                message(wm::WM_SYSKEYUP, 0);
                single(0xE000 | scan);
                message(wm::WM_KEYUP, EXTENDED);
                assert!(held().is_empty());
                message(wm::WM_KEYDOWN, EXTENDED);
                assert!(keyboard.key_states(std::iter::empty()).is_empty());
                message(wm::WM_KEYDOWN, 0);
                message(wm::WM_KILLFOCUS, 0);
                single(fallback);
            }
        }
    }

    /// The foreground window is one of ours (the title's or our fallback).
    fn focused() -> bool {
        let mut process = 0;
        // SAFETY: plain queries; a null window gives process 0.
        unsafe {
            GetWindowThreadProcessId(GetForegroundWindow(), &mut process);
            process == GetCurrentProcessId()
        }
    }

}

/// `LARP_TRAINER=1` (off by default): a page shared with a mod menu running inside the title
/// (the Z-ROX trainer). We publish the host pads' buttons there, and while the menu says it is
/// open, the buttons that drive it (D-pad, A, B, LB, RB) are held back from the title, so they
/// move the menu and not the game. The menu writes a heartbeat; one that stops (the menu gone)
/// ends the hold within a second. Without the switch no page is mapped and nothing changes.
///
/// Ported from Darner / Zettrox's `cgbj-controller-hold.patch` (Z-ROX), GPL-3.0.
mod menu_share {
    use super::{A, B, DOWN, LEFT, LEFT_SHOULDER, RIGHT, RIGHT_SHOULDER, UP};
    use std::sync::atomic::{AtomicU32, Ordering};
    use std::sync::{LazyLock, Mutex};
    use std::time::{Duration, Instant};

    /// "ZROX" in the address, 64 KiB aligned; the menu looks for the page here.
    pub const ADDRESS: usize = 0x5A52_4F58_0000;
    const MAGIC: u32 = 0x5A52_4F58;
    const MENU_BUTTONS: u32 = UP | DOWN | LEFT | RIGHT | A | B | LEFT_SHOULDER | RIGHT_SHOULDER;

    #[repr(C)]
    struct Page {
        magic: AtomicU32,
        version: AtomicU32,
        buttons: AtomicU32,
        menu_open: AtomicU32,
        heartbeat: AtomicU32,
    }

    static PAGE: LazyLock<Option<&'static Page>> =
        LazyLock::new(|| if super::super::trainer() { map() } else { None });
    static BEAT: Mutex<(u32, Option<Instant>)> = Mutex::new((0, None));

    #[cfg(windows)]
    fn map() -> Option<&'static Page> {
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc};
        // SAFETY: a fresh committed page at a fixed address, or null if it is taken.
        let at = unsafe { VirtualAlloc(ADDRESS as *const _, 4096, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) };
        if at as usize != ADDRESS {
            tracing::info!("trainer menu page not mapped (address taken)");
            return None;
        }
        // SAFETY: committed, zeroed, ours for the process' life; only atomics live there.
        let page = unsafe { &*(at as *const Page) };
        page.version.store(1, Ordering::Relaxed);
        page.magic.store(MAGIC, Ordering::Release);
        tracing::info!("trainer menu page mapped (LARP_TRAINER=1)");
        Some(page)
    }

    #[cfg(not(windows))]
    fn map() -> Option<&'static Page> {
        None
    }

    /// Publishes the host pads' `buttons`; returns the buttons to hold back from the title.
    pub fn exchange(buttons: u32) -> u32 {
        let Some(page) = *PAGE else { return 0 };
        page.buttons.store(buttons, Ordering::Release);
        if page.menu_open.load(Ordering::Acquire) != 1 {
            return 0;
        }
        let beat = page.heartbeat.load(Ordering::Acquire);
        let mut last = BEAT.lock().unwrap_or_else(|e| e.into_inner());
        let now = Instant::now();
        if last.0 != beat || last.1.is_none() {
            *last = (beat, Some(now));
        }
        if last.1.is_some_and(|t| now.duration_since(t) > Duration::from_secs(1)) {
            return 0;
        }
        MENU_BUTTONS
    }
}
