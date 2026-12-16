//! DLSS Frame Generation and Reflex through NVIDIA Streamline: the second
//! frame generation backend, ported from Darner (`darner-gpu::streamline`,
//! its Linux/NVIDIA fork "ultimate"), where it is the path that shows
//! generated frames under Proton.
//!
//! `LARP_FG_BACKEND` picks the backend of DLSS frame generation:
//!
//! - `streamline` (opt-in, never the default): Streamline's `sl.interposer.dll`
//!   and its plugins (`sl.dlss_g.dll`, `sl.reflex.dll`, `sl.pcl.dll`,
//!   `sl.common.dll`, `nvngx_dlssg.dll`) are loaded from a folder
//!   ([`dir`]) when the host device is made; the direct queue is made through
//!   Streamline's device proxy and the swap chain through its DXGI factory
//!   proxy, so the swap chain is Streamline's and DLSS-G generates and paces
//!   the frames itself at each of our presents. Every present is tagged with
//!   the copies of the frame's depth and motion vectors that
//!   [`crate::dlssfg`] takes at the title's upscaler dispatch, and with
//!   constants made from the same camera. Reflex's sleep and PCL markers
//!   ([`crate::reflex`]) go through Streamline (DLSS-G needs them).
//! - `ngx` (the default, on Windows and under Wine alike): larp's own path, NGX's frame generation
//!   evaluated by the layer and paced by its own thread ([`crate::dlssfg`]).
//!
//! `LARP_STREAMLINE_DIR` names the folder; without it the first of
//! `<exe>\streamline` and `<exe>\dlss` that
//! holds `sl.interposer.dll`. `LARP_STREAMLINE_VERIFY=0` skips the
//! signature check of the interposer. `LARP_STREAMLINE_LOG=<folder>`:
//! Streamline's own verbose log there. `LARP_SL_BUFFERS` (2..8, default 4):
//! back buffers of the swap chain while Streamline owns it.
//! `LARP_SL_PRESENT_QUEUE` (a switch word, off by default): the swap chain presents
//! on a direct queue of its own ([`present_queue`]), so the wait Streamline
//! puts on the presenting queue while frame generation runs holds that queue
//! and not the one the frames are drawn on.
//!
//! How many frames are generated follows the layer's frame generation
//! setting (its menu: 2x to 6x), within what DLSS-G says this card gives.
//! Anything missing leaves our plain present as it was, with a warning.
//!
//! With MFG Unlocker asked for (`LARP_MFG_UNLOCKER`), `LARP_FG_BACKEND` not
//! set and Streamline's files found ([`find_runtime`]), `larp run` picks
//! this backend itself ([`prefer`]): the unlocker lets DLSS frame generation
//! through only once Streamline has started (`slInit`, `slSetD3DDevice`),
//! and refuses every creation on the `ngx` path (`0xBAD00001`).
//!
//! Without `LARP_FG_BACKEND=streamline` (or that pick) nothing of this module runs:
//! [`init`] is not called, nothing is loaded, and every hook in
//! `crate::host`, `crate::dlssfg` and `crate::reflex` sees it as off.

#![allow(clippy::not_unsafe_ptr_arg_deref)]

pub(crate) mod abi;

use std::any::Any;
use std::ffi::{CStr, c_char, c_void};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering::*};
use std::sync::{Mutex, MutexGuard, OnceLock, RwLock, TryLockError};

use windows::Win32::Foundation::{CloseHandle, HANDLE};
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::*;
use windows::Win32::System::Threading::{CreateEventW, WaitForSingleObject};
use windows::core::Interface;

const INTERPOSER: &str = "sl.interposer.dll";
/// The project id NGX is given (engine "custom", no NVIDIA application id).
const PROJECT_ID: &CStr = c"4e1b7a3c-52d9-4f60-8c2e-91a7d3b5f04c";
const ENGINE_VERSION: &CStr = c"larp 0.1";
/// Frame generation wants viewport 0.
const VIEWPORT_FG: u32 = 0;
/// `D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE`: the state of rest of
/// the input copies of `crate::dlssfg`.
const INPUT_STATE: u32 = 0x40;

macro_rules! once {
    ($level:ident, $($arg:tt)*) => {{
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| tracing::$level!($($arg)*));
    }};
}

/// Whether DLSS frame generation goes through Streamline: only with
/// `LARP_FG_BACKEND=streamline` (or `sl`), or when `larp run` picked it for
/// MFG Unlocker ([`prefer`]). Else larp's own NGX path, on Windows and
/// under Wine alike.
pub fn backend_streamline() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = asks_streamline(std::env::var_os("LARP_FG_BACKEND").as_deref());
        if on {
            tracing::info!("frame generation: Streamline backend asked for (LARP_FG_BACKEND=streamline)");
        }
        on || PREFERRED.load(Acquire)
    })
}

/// `LARP_FG_BACKEND` names Streamline (`streamline` or `sl`), as
/// [`larp_core::switch::word`] reads it.
fn asks_streamline(value: Option<&std::ffi::OsStr>) -> bool {
    let backends = ["ngx", "streamline", "sl"];
    let backend = larp_core::switch::word_in("LARP_FG_BACKEND", value, &backends);
    matches!(backend, Some("streamline" | "sl"))
}

/// [`prefer`] was called.
static PREFERRED: AtomicBool = AtomicBool::new(false);

/// Picks the Streamline backend without `LARP_FG_BACKEND`: `larp run` does
/// when MFG Unlocker is asked for, the variable is not set and
/// [`find_runtime`] found Streamline (the unlocker lets DLSS frame
/// generation through only after Streamline's start). Call before the host
/// device is made; later it changes nothing.
pub fn prefer() {
    PREFERRED.store(true, Release);
}

struct Library(windows_sys::Win32::Foundation::HMODULE);

impl Drop for Library {
    fn drop(&mut self) {
        // SAFETY: this owns the reference LoadLibraryExW took.
        unsafe { windows_sys::Win32::Foundation::FreeLibrary(self.0) };
    }
}

// SAFETY: a module handle.
unsafe impl Send for Library {}
// SAFETY: as above.
unsafe impl Sync for Library {}

struct Sl {
    _library: Library,
    init: abi::SlInit,
    is_feature_supported: abi::SlIsFeatureSupported,
    set_tag_for_frame: abi::SlSetTagForFrame,
    get_feature_requirements: abi::SlGetFeatureRequirements,
    get_feature_version: abi::SlGetFeatureVersion,
    upgrade_interface: abi::SlUpgradeInterface,
    set_constants: abi::SlSetConstants,
    get_native_interface: abi::SlGetNativeInterface,
    get_feature_function: abi::SlGetFeatureFunction,
    get_new_frame_token: abi::SlGetNewFrameToken,
    set_d3d_device: abi::SlSetD3DDevice,
}

static SL: OnceLock<Sl> = OnceLock::new();

#[derive(Default)]
struct Functions {
    dlssg_set_options: Option<abi::SlDlssgSetOptions>,
    dlssg_get_state: Option<abi::SlDlssgGetState>,
    reflex_set_options: Option<abi::SlReflexSetOptions>,
    reflex_get_state: Option<abi::SlReflexGetState>,
    reflex_sleep: Option<abi::SlReflexSleep>,
    pcl_set_marker: Option<abi::SlPclSetMarker>,
}

static FUNCTIONS: OnceLock<Functions> = OnceLock::new();
/// slInit said DLSS-G and Reflex are supported on this adapter.
static SUPPORTED: AtomicBool = AtomicBool::new(false);
/// The device was handed over and the functions found.
static FG_READY: AtomicBool = AtomicBool::new(false);
static REFLEX_READY: AtomicBool = AtomicBool::new(false);
/// Our swap chain is Streamline's proxy.
static SWAP_CHAIN_PROXIED: AtomicBool = AtomicBool::new(false);
/// Why Streamline is not in, for the menu's status.
static WHY_NOT: OnceLock<String> = OnceLock::new();
/// The card Streamline's support was checked on ([`default_adapter`]).
static CHECKED_ON: OnceLock<windows::Win32::Foundation::LUID> = OnceLock::new();

struct Proxies {
    _device: ID3D12Device,
    queue: ID3D12CommandQueue,
    /// With `LARP_SL_PRESENT_QUEUE`: the queue the swap chain presents on
    /// ([`present_queue`]); `None`: the frames' own queue presents.
    present: Option<PresentQueue>,
}

/// [`Proxies::present`]: a second direct queue of Streamline's device proxy.
struct PresentQueue {
    /// The proxy the swap chain is made on ([`swap_chain_factory`]).
    proxy: ID3D12CommandQueue,
    /// The native queue behind it: the present, its waits and its signal go
    /// there.
    native: ID3D12CommandQueue,
    /// A fence of the host device, signalled on `native` behind each present
    /// ([`signal_present_queue`]): reached, frame generation's work for that
    /// present has run, since Streamline holds the presenting queue until it
    /// has.
    fence: ID3D12Fence,
}

// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for Proxies {}
// SAFETY: as above.
unsafe impl Sync for Proxies {}

static PROXIES: OnceLock<Proxies> = OnceLock::new();

/// `LARP_SL_PRESENT_QUEUE`: the swap chain presents on a direct queue of its
/// own. On D3D12 Streamline holds the queue that presents until frame
/// generation's work is done (`sl_dlss_g.h`: the mode that holds no queue of
/// the client is Vulkan's alone), so presenting on the frames' own queue
/// holds the next frame's lists behind frame generation. Off unless a switch
/// word turns it on, until the queue of its own has run on Windows NVIDIA
/// (MFG Unlocker included), Windows AMD and Linux; then it is the default and
/// the switch goes, with the single-queue path.
fn own_present_queue() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| larp_core::switch::on("LARP_SL_PRESENT_QUEUE"))
}

/// The swap chain in use was made on the present queue ([`swap_chain_made`]).
/// Apart from [`SWAP_CHAIN_PROXIED`], so that one, and [`live`], are as
/// without the present queue when `LARP_SL_PRESENT_QUEUE` is off.
static OWN_PRESENT_ACTIVE: AtomicBool = AtomicBool::new(false);

/// The present queue, where the swap chain in use presents on it.
fn own_present() -> Option<&'static PresentQueue> {
    // Acquire: pairs with the Release store in `swap_chain_made`, made once
    // the swap chain on that queue is.
    if !OWN_PRESENT_ACTIVE.load(Acquire) {
        return None;
    }
    PROXIES.get()?.present.as_ref()
}

/// The native queue the swap chain presents on, where it is not the host's
/// graphics queue ([`own_present_queue`]); `None` otherwise, and then
/// nothing of the present queue's runs.
pub(crate) fn present_queue() -> Option<&'static ID3D12CommandQueue> {
    own_present().map(|present| &present.native)
}

// What a present gives frame generation (its back buffer, the copies of
// depth and motion vectors) is free again once the present queue's fence
// (`PresentQueue::fence`) reaches the value signalled right behind that
// present. On D3D12 Streamline holds the presenting queue until DLSS-G's
// work for a present has run (`eBlockPresentingClientQueue`, its only D3D12
// mode), so that signal runs after all of it, its reading of the inputs
// included. That is later than DLSS-G's own inputs fence
// (`inputsProcessingCompletionFence`), but it is our own fence, whose
// values name one present each, where a value read from Streamline's may
// still name an earlier present while its present thread runs behind. A
// value is kept only once its signal went to the queue
// ([`signal_present_queue`]), so nothing waits for a value never signalled;
// 0 waits for nothing. With two sets of copies taken in turn, a frame writes
// the set of the present two before it, whose signal was reached a frame
// ago: in practice no wait.

/// The present queue's fence, whether or not the swap chain in use is on
/// that queue: a value taken while it was (a back buffer's, a set of
/// copies', a host list's wait) is still waited for afterwards.
pub(crate) fn present_fence() -> Option<&'static ID3D12Fence> {
    PROXIES.get()?.present.as_ref().map(|present| &present.fence)
}

/// A fence's completed value is all bits set once its device was removed:
/// never a value reached.
pub(crate) fn fence_device_removed(completed: u64) -> bool {
    completed == u64::MAX
}

/// The fence whose completed value is `completed` reached `target`; a
/// removed device's fence reaches nothing ([`fence_device_removed`]).
pub(crate) fn fence_reached(completed: u64, target: u64) -> bool {
    !fence_device_removed(completed) && completed >= target
}

/// For a diagnostic line: where a fence whose completed value is
/// `completed` stands against `target` (`0`: no signal to reach;
/// [`fence_reached`]).
pub(crate) fn fence_progress(completed: u64, target: u64) -> &'static str {
    if fence_device_removed(completed) {
        "device removed"
    } else if target == 0 {
        "none"
    } else if fence_reached(completed, target) {
        "reached"
    } else {
        "not reached"
    }
}

/// Whether the present queue's fence has reached a value (0: nothing to
/// wait for), as of now: one query of the fence, so it can be made before a
/// lock is taken and asked under it. Never waits.
pub(crate) fn present_reached_by_now() -> impl Fn(u64) -> bool {
    // SAFETY: a plain query of a live fence.
    let completed = present_fence().map(|fence| unsafe { fence.GetCompletedValue() });
    move |value| value == 0 || completed.is_some_and(|completed| fence_reached(completed, value))
}

/// The most back buffers of a swap chain Streamline owns (`LARP_SL_BUFFERS`).
const MOST_BUFFERS: u32 = 8;

/// The present queue's signals and what waits for them, as values of its
/// fence (0: none).
struct PresentSync<T> {
    /// The last value signalled.
    signalled: u64,
    /// By back buffer index: the value signalled behind its last present.
    back_buffers: [u64; MOST_BUFFERS as usize],
    /// Objects frame generation may still read, each with its value.
    retired: Vec<(u64, T)>,
    /// Set when a drain timed out or failed without reaching its target:
    /// `(target, completed)` observed when it stopped waiting. While the fence
    /// stays at `completed` on a live device, later drains return immediately
    /// without waiting another [`DRAIN_SLICES`] or keeping another event handle.
    stuck_drain: Option<(u64, u64)>,
}

impl<T> PresentSync<T> {
    const fn new() -> Self {
        PresentSync {
            signalled: 0,
            back_buffers: [0; MOST_BUFFERS as usize],
            retired: Vec::new(),
            stuck_drain: None,
        }
    }

    /// `value` was signalled behind a present to back buffer `back_buffer`.
    fn signalled(&mut self, back_buffer: usize, value: u64) {
        self.signalled = self.signalled.max(value);
        if let Some(buffer) = self.back_buffers.get_mut(back_buffer) {
            *buffer = value;
        }
    }

    /// Takes the retired objects whose value the fence, at `completed`,
    /// reached.
    fn take_reached(&mut self, completed: u64) -> Vec<T> {
        let mut done = Vec::new();
        let mut at = 0;
        while at < self.retired.len() {
            if fence_reached(completed, self.retired[at].0) {
                done.push(self.retired.swap_remove(at).1);
            } else {
                at += 1;
            }
        }
        done
    }

    /// Before waiting for `target` with the fence at `completed` and
    /// `device_removed` queried from the host device:
    /// - `Some(Drained::DeviceRemoved)` if the fence or device reports removal;
    /// - `Some(Drained::Reached)` if the fence reached `target` (clears latch);
    /// - `Some(Drained::TimedOut)` if an earlier drain latched at
    ///   `(target, completed)` with no progress since (skip waiting and handle
    ///   allocation);
    /// - `None` if a bounded wait should run (clears any stale latch because
    ///   `completed` advanced or `target` changed).
    fn drain_preflight(&mut self, target: u64, completed: u64, device_removed: bool) -> Option<Drained> {
        if device_removed || fence_device_removed(completed) {
            return Some(Drained::DeviceRemoved);
        }
        if fence_reached(completed, target) {
            self.stuck_drain = None;
            return Some(Drained::Reached);
        }
        if self.stuck_drain == Some((target, completed)) {
            return Some(Drained::TimedOut);
        }
        self.stuck_drain = None;
        None
    }
}

/// How a bounded wait for frame generation's queue fence ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[must_use]
pub(crate) enum Drained {
    Reached,
    TimedOut,
    DeviceRemoved,
    /// The wait could not be set up or failed.
    Failed,
}

/// After a drain to `target` that ended `outcome` with the fence at
/// `completed`: the objects to let go (those due by `target` when reached,
/// none otherwise so they stay alive while they may still be read), plus
/// latching `stuck_drain` on a timeout or wait failure so later frames do not
/// block for another [`DRAIN_SLICES`] or keep another event handle while
/// nothing has changed.
fn after_drain<T>(sync: &mut PresentSync<T>, outcome: Drained, target: u64, completed: u64) -> Vec<T> {
    match outcome {
        Drained::Reached => {
            sync.stuck_drain = None;
            sync.take_reached(target)
        }
        Drained::TimedOut | Drained::Failed => {
            sync.stuck_drain = Some((target, completed));
            Vec::new()
        }
        Drained::DeviceRemoved => Vec::new(),
    }
}

/// The 1 s slices a drain waits at most.
const DRAIN_SLICES: u32 = 30;

/// Lock order: [`STATE`] before this; nothing is taken while it is held,
/// and no wait, signal or present is made under it.
static PRESENT_SYNC: Mutex<PresentSync<Box<dyn Any + Send>>> = Mutex::new(PresentSync::new());

fn present_sync() -> MutexGuard<'static, PresentSync<Box<dyn Any + Send>>> {
    PRESENT_SYNC.lock().unwrap_or_else(|e| e.into_inner())
}

/// Right after the present to back buffer `back_buffer`: the present
/// queue's fence is signalled behind it, and the value comes back (0 where
/// the swap chain does not present on a queue of its own). Only the
/// presenting thread calls this, under the presenter's lock.
pub(crate) fn signal_present_queue(back_buffer: u32) -> windows::core::Result<u64> {
    let Some(present) = own_present() else { return Ok(0) };
    let value = present_sync().signalled + 1;
    // SAFETY: our queue and our fence.
    unsafe { present.native.Signal(&present.fence, value) }?;
    // Kept only now that the signal went to the queue.
    present_sync().signalled(back_buffer as usize, value);
    Ok(value)
}

/// The value the present's copy into back buffer `index` waits for: the
/// one signalled behind that buffer's last present (0: none).
pub(crate) fn back_buffer_release(index: u32) -> u64 {
    present_sync().back_buffers.get(index as usize).copied().unwrap_or(0)
}

/// Lets `object` go once the present queue's fence reaches `value` (frame
/// generation is done with what a present gave it), and then once the
/// host's submissions running at that point have run (`crate::host::retire`).
pub(crate) fn retire_after_present(value: u64, object: Box<dyn Any + Send>) {
    if present_reached_by_now()(value) {
        crate::host::retire(object);
    } else {
        present_sync().retired.push((value, object));
    }
}

/// [`retire_after_present`] for copies tagged at a present before the one
/// being made: behind the last signal.
fn retire_kept(object: Box<dyn Any + Send>) {
    let value = present_sync().signalled;
    retire_after_present(value, object);
}

/// A Win32 event of our own, closed when dropped.
struct Event(HANDLE);

impl Drop for Event {
    fn drop(&mut self) {
        // SAFETY: an event handle this owns.
        unsafe {
            let _ = CloseHandle(self.0);
        }
    }
}

/// Waits, in 1 s slices up to [`DRAIN_SLICES`], for `fence` to reach
/// `target`; says so when it takes long, and stops when the host device is
/// removed.
fn wait_fence(device: &ID3D12Device, fence: &ID3D12Fence, target: u64, why: &str) -> Drained {
    // SAFETY: a plain query of a live fence.
    let completed = unsafe { fence.GetCompletedValue() };
    if fence_device_removed(completed) {
        tracing::warn!(why, "Streamline: the present queue was not drained: the device was removed");
        return Drained::DeviceRemoved;
    }
    if fence_reached(completed, target) {
        return Drained::Reached;
    }
    // SAFETY: a new unnamed auto-reset event.
    let event = match unsafe { CreateEventW(None, false, false, None) } {
        Ok(handle) => Event(handle),
        Err(e) => {
            tracing::warn!(error = %e, why, "Streamline: the present queue was not drained: no event to wait on");
            return Drained::Failed;
        }
    };
    // SAFETY: a live fence and our event; the event is not closed while the
    // fence may still set it (see below).
    if let Err(e) = unsafe { fence.SetEventOnCompletion(target, event.0) } {
        tracing::warn!(error = %e, why, "Streamline: the present queue was not drained: its fence takes no event");
        return Drained::Failed;
    }
    let started = std::time::Instant::now();
    let outcome = crate::host::wait_card_bounded(
        DRAIN_SLICES,
        |slice| {
            // SAFETY: our event.
            let waited = crate::host::WaitSlice::from_win32(unsafe { WaitForSingleObject(event.0, 1_000) });
            if waited == crate::host::WaitSlice::TimedOut && slice == 4 {
                // SAFETY: a plain query of a live fence.
                let completed = unsafe { fence.GetCompletedValue() };
                tracing::warn!(why, target, completed, "Streamline: the present queue's drain still waits after 5 s");
            }
            waited
        },
        // SAFETY: a plain query.
        || unsafe { device.GetDeviceRemovedReason() }.is_err(),
    );
    let ms = started.elapsed().as_millis() as u64;
    let ended = match outcome {
        crate::host::CardWaitOutcome::Signaled => {
            // SAFETY: a plain query of a live fence.
            let completed = unsafe { fence.GetCompletedValue() };
            // A removed device sets the event with every value reached.
            return if fence_reached(completed, target) { Drained::Reached } else { Drained::DeviceRemoved };
        }
        crate::host::CardWaitOutcome::DeviceRemoved => Drained::DeviceRemoved,
        crate::host::CardWaitOutcome::LongWait => Drained::TimedOut,
        crate::host::CardWaitOutcome::WaitFailed(_) => Drained::Failed,
    };
    tracing::warn!(
        why,
        target,
        ms,
        outcome = ?ended,
        "Streamline: the present queue was not drained; what frame generation may still read is kept"
    );
    // The fence may still set the event: a closed handle could by then
    // name another object, so it stays open.
    std::mem::forget(event);
    ended
}

/// Waits until the present queue has run every present signalled so far,
/// then lets go of what waited for them. Bounded ([`DRAIN_SLICES`] seconds)
/// and hands device removal to [`crate::host::fail`] so a lost device ends
/// with a report rather than spinning silently; `why` names the caller in the
/// log. Latches after a timed-out or failed drain on a live device so later
/// frames return `false` immediately without re-waiting or allocating another
/// event handle until the fence advances or the device is removed.
/// `true` when there is no present queue or it got there; `false` otherwise,
/// keeping every retained object alive.
#[must_use]
pub(crate) fn drain_present_queue(device: &ID3D12Device, why: &str) -> bool {
    let Some(fence) = present_fence() else { return true };
    let target = present_sync().signalled;
    if target == 0 {
        // Nothing was presented on it yet.
        return true;
    }
    // SAFETY: plain queries of the live fence and host device.
    let completed = unsafe { fence.GetCompletedValue() };
    let device_removed = unsafe { device.GetDeviceRemovedReason() }.is_err();
    let outcome = match present_sync().drain_preflight(target, completed, device_removed) {
        Some(Drained::DeviceRemoved) => {
            crate::host::fail(format_args!(
                "host GPU device removed while Streamline's present queue drained {why}"
            ));
        }
        Some(Drained::Reached) => Drained::Reached,
        Some(Drained::TimedOut) => return false,
        Some(Drained::Failed) => unreachable!("drain_preflight never returns Failed"),
        None => wait_fence(device, fence, target, why),
    };
    if outcome == Drained::DeviceRemoved {
        crate::host::fail(format_args!(
            "host GPU device removed while Streamline's present queue drained {why}"
        ));
    }
    // SAFETY: plain query of the live fence; records where it stood after the
    // wait so `stuck_drain` latches against the post-wait progress.
    let after_completed = if outcome == Drained::Reached {
        target
    } else {
        unsafe { fence.GetCompletedValue() }
    };
    if fence_device_removed(after_completed) {
        crate::host::fail(format_args!(
            "host GPU device removed while Streamline's present queue drained {why}"
        ));
    }
    let objects = after_drain(&mut *present_sync(), outcome, target, after_completed);
    for object in objects {
        crate::host::retire(object);
    }
    outcome == Drained::Reached
}

/// After a present behind which the present queue signalled `signalled` (0:
/// not on a queue of its own): the copies it gave frame generation wait for
/// that value ([`crate::dlssfg::finish_streamline_present`]), and what
/// waited for an earlier one is let go.
fn stamp_present(signalled: u64) {
    crate::dlssfg::finish_streamline_present(signalled);
    let Some(fence) = present_fence() else { return };
    // SAFETY: a plain query of a live fence.
    let completed = unsafe { fence.GetCompletedValue() };
    let done = present_sync().take_reached(completed);
    for object in done {
        crate::host::retire(object);
    }
}

/// Frame generation through Streamline can run: device and swap chain are
/// its proxies.
pub(crate) fn live() -> bool {
    FG_READY.load(Acquire) && SWAP_CHAIN_PROXIED.load(Acquire)
}

/// The device was handed to Streamline for frame generation (its swap chain
/// is made through it when the presenter is made).
pub(crate) fn ready() -> bool {
    FG_READY.load(Acquire)
}

/// Reflex goes through Streamline ([`crate::reflex`]).
pub(crate) fn reflex_ready() -> bool {
    REFLEX_READY.load(Acquire)
}

/// The back buffers of a swap chain Streamline owns.
pub(crate) fn buffers() -> u32 {
    static N: OnceLock<u32> = OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("LARP_SL_BUFFERS").ok().and_then(|v| v.trim().parse::<u32>().ok()).filter(|n| (2..=MOST_BUFFERS).contains(n)).unwrap_or(4)
    })
}

/// The folder Streamline is loaded from: `LARP_STREAMLINE_DIR`, else the
/// first of the usual places that holds the interposer.
pub fn dir() -> Option<PathBuf> {
    if let Some(v) = larp_core::config::env_path("LARP_STREAMLINE_DIR") {
        return Some(v);
    }
    usual_dirs().into_iter().find(|d| d.join(INTERPOSER).is_file())
}

/// The usual places of Streamline's folder, in the order they are tried.
fn usual_dirs() -> Vec<PathBuf> {
    let mut candidates = Vec::new();
    if let Some(exe_dir) = std::env::current_exe().ok().and_then(|p| p.parent().map(Path::to_path_buf)) {
        candidates.push(exe_dir.join("streamline"));
        candidates.push(exe_dir.join("dlss"));
    }
    if let Some(dlss) = larp_core::config::env_path("LARP_DLSS_PATH") {
        candidates.push(dlss);
    }
    candidates
}

/// What Streamline loads from its folder for frame generation, besides the
/// interposer: the plugins of the features [`init`] asks for.
const PLUGINS: [&str; 4] = ["sl.common.dll", "sl.dlss_g.dll", "sl.reflex.dll", "sl.pcl.dll"];

/// A file of Streamline's that is not there, and the folders it was looked
/// for in.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MissingFile {
    pub file: &'static str,
    pub searched: Vec<PathBuf>,
}

/// The folder [`dir`] gives if the interposer and every plugin of frame
/// generation are in it, else the first file missing. Nothing is loaded or
/// verified here: [`init`] does both.
pub fn find_runtime() -> Result<PathBuf, MissingFile> {
    let Some(dir) = dir().filter(|d| d.join(INTERPOSER).is_file()) else {
        let searched = match larp_core::config::env_path("LARP_STREAMLINE_DIR") {
            Some(v) => vec![v],
            None => usual_dirs(),
        };
        return Err(MissingFile { file: INTERPOSER, searched });
    };
    match PLUGINS.iter().find(|file| !dir.join(file).is_file()) {
        Some(&file) => Err(MissingFile { file, searched: vec![dir] }),
        None => Ok(dir),
    }
}

/// Loads Streamline and asks for DLSS-G, Reflex and PCL; call once, before
/// the host device is made, and only with [`backend_streamline`] (the
/// caller checks; this checks again). Fails soft: logged, and the plain
/// present stays.
pub(crate) fn init() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        if !backend_streamline() {
            return;
        }
        match load_and_init() {
            Ok(()) => {}
            Err(why) => {
                tracing::warn!("Streamline frame generation (LARP_FG_BACKEND=streamline): {why}; larp's own present stays");
                let _ = WHY_NOT.set(why);
            }
        }
    });
}

/// The folder `LARP_STREAMLINE_LOG` names, or `None` when it is unset,
/// empty or `0`. Only the `0` compare trims: `cmd` keeps the space of
/// `set LARP_STREAMLINE_LOG=0 && ...` in the value, and that must still
/// switch the log off instead of naming a folder called `0 `. Any other
/// value is the folder as written, surrounding spaces included.
fn log_folder(value: Option<&std::ffi::OsStr>) -> Option<PathBuf> {
    value
        .filter(|v| {
            !v.is_empty()
                && larp_core::switch::match_word(&v.to_string_lossy(), &["0"]).is_none()
        })
        .map(PathBuf::from)
}

fn load_and_init() -> Result<(), String> {
    let dir = dir().ok_or_else(|| {
        format!("no {INTERPOSER} found (LARP_STREAMLINE_DIR, <exe>\\streamline, <exe>\\dlss)")
    })?;
    let path = std::path::absolute(dir.join(INTERPOSER)).map_err(|e| e.to_string())?;
    if !path.is_file() {
        return Err(format!("no {INTERPOSER} in {}", dir.display()));
    }
    if std::env::var("LARP_STREAMLINE_VERIFY").is_ok_and(|v| {
        larp_core::switch::match_word(&v, &["0"]).is_some()
    }) {
        tracing::warn!("Streamline: the interposer's signature is not checked (LARP_STREAMLINE_VERIFY=0)");
    } else {
        verify_signature(&path)?;
    }
    let loaded = load(&path)?;
    let _ = SL.set(loaded);
    let sl = SL.get().ok_or("Streamline was loaded twice")?;
    let dlss_dir = crate::dlss::model_folder().map(PathBuf::from).filter(|d| d.is_dir());
    let search_dirs = plugin_search_paths(&dir, dlss_dir.as_deref());
    let wide_dirs: Vec<Vec<u16>> = search_dirs.iter().map(|p| wide(p)).collect();
    let paths: Vec<*const u16> = wide_dirs.iter().map(|w| w.as_ptr()).collect();
    let log_dir = log_folder(std::env::var_os("LARP_STREAMLINE_LOG").as_deref());
    let log_wide = log_dir.as_deref().map(wide);
    let features = [abi::FEATURE_DLSS_G, abi::FEATURE_REFLEX, abi::FEATURE_PCL];
    let preferences = abi::Preferences {
        base: abi::BaseStructure::new(abi::PREFERENCES, 1),
        show_console: false,
        log_level: if log_dir.is_some() { abi::LOG_VERBOSE } else { abi::LOG_DEFAULT },
        paths_to_plugins: paths.as_ptr(),
        num_paths_to_plugins: paths.len() as u32,
        path_to_logs_and_data: log_wide.as_ref().map_or(std::ptr::null(), |w| w.as_ptr()),
        allocate_callback: std::ptr::null(),
        release_callback: std::ptr::null(),
        log_message_callback: Some(log_message),
        // No downloads (OTA): only what is in the folder runs.
        flags: abi::DISABLE_CL_STATE_TRACKING
            | abi::DISABLE_DEBUG_TEXT
            | abi::USE_MANUAL_HOOKING
            | abi::USE_DXGI_FACTORY_PROXY
            | abi::USE_FRAME_BASED_RESOURCE_TAGGING,
        features_to_load: features.as_ptr(),
        num_features_to_load: features.len() as u32,
        application_id: 0,
        engine: abi::ENGINE_CUSTOM,
        engine_version: ENGINE_VERSION.as_ptr(),
        project_id: PROJECT_ID.as_ptr(),
        render_api: abi::RENDER_API_D3D12,
    };
    // SAFETY: a filled preferences structure; the library copies what it keeps.
    let code = unsafe { (sl.init)(&preferences, abi::SDK_VERSION) };
    if code != 0 {
        return Err(format!("slInit failed: {} ({code})", abi::result_name(code)));
    }
    let adapter = default_adapter();
    let luid = adapter.as_ref().map(|a| a.1);
    if let Some(luid) = luid {
        let _ = CHECKED_ON.set(luid);
    }
    let supported = |feature: u32, name: &str| -> bool {
        let Some(luid) = luid else { return false };
        let info = abi::AdapterInfo {
            base: abi::BaseStructure::new(abi::ADAPTER_INFO, 1),
            device_luid: std::ptr::from_ref(&luid).cast(),
            device_luid_size: size_of_val(&luid) as u32,
            vk_physical_device: std::ptr::null_mut(),
        };
        // SAFETY: an adapter description that lives through the call.
        let code = unsafe { (sl.is_feature_supported)(feature, &info) };
        let needs = requirements(sl, feature);
        if code == abi::RESULT_OK {
            tracing::info!(requirements = needs, "Streamline: {name} is supported on this GPU");
            true
        } else {
            tracing::warn!(requirements = needs, "Streamline: {name} is not supported here: {} ({code})", abi::result_name(code));
            false
        }
    };
    let framegen = supported(abi::FEATURE_DLSS_G, "DLSS Frame Generation");
    let reflex = supported(abi::FEATURE_REFLEX, "Reflex");
    tracing::info!(
        library = %path.display(),
        adapter = adapter.as_ref().map_or("?", |a| a.0.as_str()),
        framegen,
        reflex,
        "Streamline loaded (manual hooking, no downloads)"
    );
    if !(framegen && reflex) {
        return Err("DLSS Frame Generation or Reflex is not supported on this adapter (see above)".into());
    }
    SUPPORTED.store(true, Release);
    Ok(())
}

fn requirements(sl: &Sl, feature: u32) -> String {
    // SAFETY: plain data; pointers null, counts zero.
    let mut r: abi::FeatureRequirements = unsafe { std::mem::zeroed() };
    r.base = abi::BaseStructure::new(abi::FEATURE_REQUIREMENTS, 2);
    // SAFETY: a structure to fill.
    if unsafe { (sl.get_feature_requirements)(feature, &mut r) } != 0 {
        return "?".into();
    }
    format!(
        "OS {} (needs {}), driver {} (needs {}){}{}",
        r.os_version_detected,
        r.os_version_required,
        r.driver_version_detected,
        r.driver_version_required,
        if r.flags & abi::REQUIRES_HARDWARE_SCHEDULING != 0 { ", hardware GPU scheduling" } else { "" },
        if r.flags & abi::REQUIRES_VSYNC_OFF != 0 { ", v-sync off" } else { "" },
    )
}

/// The card the host device is made on first (`host::create_host_device`,
/// #852): the first hardware card of DXGI's high-performance order, else
/// DXGI's first card. On a hybrid laptop DXGI's first card is often the
/// integrated GPU, which Streamline was asked about before (#617).
fn default_adapter() -> Option<(String, windows::Win32::Foundation::LUID)> {
    // SAFETY: plain factory and adapter queries.
    unsafe {
        let mut listed = Vec::new();
        if let Ok(factory) = CreateDXGIFactory2::<IDXGIFactory6>(DXGI_CREATE_FACTORY_FLAGS(0)) {
            // As in create_host_device: the order ends at the first error.
            while let Ok(adapter) = factory.EnumAdapterByGpuPreference::<IDXGIAdapter1>(
                listed.len() as u32,
                DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE,
            ) {
                listed.push(adapter.GetDesc1().ok());
            }
        }
        let desc = match first_tried(&listed) {
            // A card without a description is tried there too; it has no
            // LUID to check here.
            Some(at) => listed[at]?,
            None => CreateDXGIFactory1::<IDXGIFactory1>()
                .ok()?
                .EnumAdapters1(0)
                .ok()?
                .GetDesc1()
                .ok()?,
        };
        let len = desc.Description.iter().position(|&c| c == 0).unwrap_or(desc.Description.len());
        Some((String::from_utf16_lossy(&desc.Description[..len]), desc.AdapterLuid))
    }
}

/// The place of the first card of `listed` that `create_host_device` tries:
/// not a software adapter (a card without a description is tried too).
fn first_tried(listed: &[Option<DXGI_ADAPTER_DESC1>]) -> Option<usize> {
    listed.iter().position(|desc| {
        desc.is_none_or(|desc| desc.Flags & (DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32) == 0)
    })
}

/// Matches Streamline's per-present `setDynamicMFGParams failed` log line on
/// Wine/dxvk-nvapi, which lacks `NvAPI_D3D_SetReflexSync`.
fn is_wine_rsync_mfg_noise(text: &str) -> bool {
    text.contains("setDynamicMFGParams failed")
}

unsafe extern "C" fn log_message(kind: u32, message: *const c_char) {
    if message.is_null() {
        return;
    }
    // SAFETY: a NUL-terminated message for the call.
    let text = unsafe { CStr::from_ptr(message) }.to_string_lossy();
    let text = text.trim_end();
    // (Every plugin in the folder that was not asked for says so.)
    if text.contains("since it is was not requested by the host") {
        return;
    }
    if is_wine_rsync_mfg_noise(text) && crate::host::on_wine() {
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| {
            tracing::warn!(
                target: "streamline",
                "{text} (suppressed on subsequent presents: Wine/dxvk-nvapi lacks NvAPI_D3D_SetReflexSync)"
            );
        });
        return;
    }
    static SAID: AtomicU64 = AtomicU64::new(0);
    match kind {
        abi::LOG_ERROR | abi::LOG_WARN => {
            // A bound: Streamline repeats itself every frame when unhappy.
            let n = SAID.fetch_add(1, Relaxed);
            if n < 200 || n.is_multiple_of(1000) {
                if kind == abi::LOG_ERROR {
                    tracing::error!(target: "streamline", "{text}");
                } else {
                    tracing::warn!(target: "streamline", "{text}");
                }
            }
        }
        _ => tracing::debug!(target: "streamline", "{text}"),
    }
}

fn wide(path: &Path) -> Vec<u16> {
    use std::os::windows::ffi::OsStrExt;
    path.as_os_str().encode_wide().chain([0]).collect()
}

/// Plugin and NGX feature search folders passed to `slInit`: Streamline's own
/// folder always comes first (so Streamline loads its plugins from there),
/// followed by the DLSS model folder (`LARP_DLSS_PATH` / `<exe>\dlss`) when
/// distinct. Streamline's `sl.common` forwards all `paths_to_plugins` entries
/// to `NVSDK_NGX_FeatureCommonInfo::PathListInfo` on `slSetD3DDevice`, so
/// omitting the DLSS folder causes larp's subsequent NGX DLSS Super Resolution
/// init to fail with `0xBAD00004` (`FeatureNotFound`) unless `nvngx_dlss.dll`
/// is duplicated into `<exe>\streamline` (issue #1080).
fn plugin_search_paths(streamline_dir: &Path, dlss_dir: Option<&Path>) -> Vec<PathBuf> {
    let primary = std::path::absolute(streamline_dir).unwrap_or_else(|_| streamline_dir.to_path_buf());
    let mut dirs = vec![primary.clone()];
    if let Some(dlss) = dlss_dir {
        let secondary = std::path::absolute(dlss).unwrap_or_else(|_| dlss.to_path_buf());
        if !same_path(&primary, &secondary) {
            dirs.push(secondary);
        }
    }
    dirs
}

fn same_path(a: &Path, b: &Path) -> bool {
    if let (Ok(ca), Ok(cb)) = (std::fs::canonicalize(a), std::fs::canonicalize(b)) {
        return ca == cb;
    }
    let norm = |p: &Path| {
        p.to_string_lossy()
            .trim_end_matches(['\\', '/'])
            .replace('/', "\\")
            .to_ascii_lowercase()
    };
    norm(a) == norm(b)
}

/// The interposer is NVIDIA's, by its Authenticode signature.
fn verify_signature(path: &Path) -> Result<(), String> {
    use windows_sys::Win32::Security::WinTrust::*;
    let file = wide(path);
    let mut info = WINTRUST_FILE_INFO {
        cbStruct: size_of::<WINTRUST_FILE_INFO>() as u32,
        pcwszFilePath: file.as_ptr(),
        hFile: std::ptr::null_mut(),
        pgKnownSubject: std::ptr::null_mut(),
    };
    let mut data = WINTRUST_DATA {
        cbStruct: size_of::<WINTRUST_DATA>() as u32,
        dwUIChoice: WTD_UI_NONE,
        fdwRevocationChecks: WTD_REVOKE_NONE,
        dwUnionChoice: WTD_CHOICE_FILE,
        Anonymous: WINTRUST_DATA_0 { pFile: &mut info },
        dwStateAction: WTD_STATEACTION_VERIFY,
        dwProvFlags: WTD_CACHE_ONLY_URL_RETRIEVAL | WTD_REVOCATION_CHECK_NONE,
        ..Default::default()
    };
    let mut action = WINTRUST_ACTION_GENERIC_VERIFY_V2;
    // SAFETY: filled structures that live through both calls.
    let code = unsafe { WinVerifyTrust(std::ptr::null_mut(), &mut action, (&raw mut data).cast()) };
    data.dwStateAction = WTD_STATEACTION_CLOSE;
    // SAFETY: as above; closes the state the first call opened.
    unsafe { WinVerifyTrust(std::ptr::null_mut(), &mut action, (&raw mut data).cast()) };
    if code == 0 {
        Ok(())
    } else {
        Err(format!(
            "{} is not validly signed ({:#x}; LARP_STREAMLINE_VERIFY=0 skips the check)",
            path.display(),
            code as u32
        ))
    }
}

fn load(path: &Path) -> Result<Sl, String> {
    use windows_sys::Win32::System::LibraryLoader::{
        GetProcAddress, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR, LOAD_LIBRARY_SEARCH_SYSTEM32, LoadLibraryExW,
    };
    let file = wide(path);
    // Its own folder and System32 only, never the current folder.
    // SAFETY: a NUL-terminated full path.
    let module =
        unsafe { LoadLibraryExW(file.as_ptr(), std::ptr::null_mut(), LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_SYSTEM32) };
    if module.is_null() {
        return Err(format!("{INTERPOSER} did not load ({})", std::io::Error::last_os_error()));
    }
    let library = Library(module);
    let find = |name: &CStr| {
        // SAFETY: a loaded module and a NUL-terminated name.
        unsafe { GetProcAddress(module, name.as_ptr().cast()) }
            .map(|f| f as *const c_void)
            .ok_or_else(|| format!("{INTERPOSER} has no {}", name.to_string_lossy()))
    };
    macro_rules! get {
        ($name:literal, $t:ty) => {
            // SAFETY: the export of that name has the header's signature.
            unsafe { std::mem::transmute::<*const c_void, $t>(find($name)?) }
        };
    }
    Ok(Sl {
        init: get!(c"slInit", abi::SlInit),
        is_feature_supported: get!(c"slIsFeatureSupported", abi::SlIsFeatureSupported),
        set_tag_for_frame: get!(c"slSetTagForFrame", abi::SlSetTagForFrame),
        get_feature_requirements: get!(c"slGetFeatureRequirements", abi::SlGetFeatureRequirements),
        get_feature_version: get!(c"slGetFeatureVersion", abi::SlGetFeatureVersion),
        upgrade_interface: get!(c"slUpgradeInterface", abi::SlUpgradeInterface),
        set_constants: get!(c"slSetConstants", abi::SlSetConstants),
        get_native_interface: get!(c"slGetNativeInterface", abi::SlGetNativeInterface),
        get_feature_function: get!(c"slGetFeatureFunction", abi::SlGetFeatureFunction),
        get_new_frame_token: get!(c"slGetNewFrameToken", abi::SlGetNewFrameToken),
        set_d3d_device: get!(c"slSetD3DDevice", abi::SlSetD3DDevice),
        _library: library,
    })
}

fn log_version(sl: &Sl, feature: u32, name: &str) {
    let mut version = abi::FeatureVersion {
        base: abi::BaseStructure::new(abi::FEATURE_VERSION, 1),
        version_sl: abi::Version::default(),
        version_ngx: abi::Version::default(),
    };
    // SAFETY: a structure to fill.
    let code = unsafe { (sl.get_feature_version)(feature, &mut version) };
    if code == 0 {
        tracing::info!(streamline = %version.version_sl, ngx = %version.version_ngx, "Streamline: {name} loaded");
    }
}

/// Why Streamline stays out: the host device was made on another card than
/// its support was checked on (that card could not make the device the
/// layer needs, and `create_host_device` went on to the next one).
fn another_card(
    checked: Option<windows::Win32::Foundation::LUID>,
    made: windows::Win32::Foundation::LUID,
) -> Option<String> {
    let checked = checked?;
    (checked != made)
        .then(|| "the device was made on a different card from the one checked".to_owned())
}

#[cfg(test)]
mod card_tests {
    use super::{another_card, first_tried};
    use windows::Win32::Foundation::LUID;
    use windows::Win32::Graphics::Dxgi::{DXGI_ADAPTER_DESC1, DXGI_ADAPTER_FLAG_SOFTWARE};

    fn luid(low: u32) -> LUID {
        LUID {
            LowPart: low,
            HighPart: 0,
        }
    }

    fn card(low: u32, software: bool) -> DXGI_ADAPTER_DESC1 {
        DXGI_ADAPTER_DESC1 {
            AdapterLuid: luid(low),
            Flags: if software {
                DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32
            } else {
                0
            },
            ..Default::default()
        }
    }

    /// #617: checked on the integrated GPU, device made on the dedicated one.
    #[test]
    fn streamline_stays_out_when_the_device_is_on_another_card() {
        assert_eq!(another_card(Some(luid(1)), luid(1)), None);
        assert_eq!(another_card(None, luid(1)), None);
        assert!(
            another_card(Some(luid(2)), luid(1)).is_some_and(|why| why.contains("different card"))
        );
    }

    #[test]
    fn the_first_hardware_card_of_the_order_is_checked() {
        let order = [
            Some(card(9, true)),
            Some(card(1, false)),
            Some(card(2, false)),
        ];
        assert_eq!(first_tried(&order), Some(1));
        // A card without a description is tried, as create_host_device does.
        assert_eq!(first_tried(&[Some(card(9, true)), None]), Some(1));
        assert_eq!(first_tried(&[Some(card(9, true))]), None);
        assert_eq!(first_tried(&[]), None);
    }
}

/// The host device is made: it is handed to Streamline, and the direct
/// queue is made through Streamline's device proxy. The native queue behind
/// that proxy is returned for the host's own submissions (the swap chain is
/// made on the proxy, [`swap_chain_factory`]); `None`: the host makes its
/// queue as before.
pub(crate) fn device_made(device: &ID3D12Device) -> Option<ID3D12CommandQueue> {
    if !SUPPORTED.load(Acquire) {
        return None;
    }
    // SAFETY: a plain query of the device.
    let made = unsafe { device.GetAdapterLuid() };
    if let Some(why) = another_card(CHECKED_ON.get().copied(), made) {
        SUPPORTED.store(false, Release);
        tracing::warn!("Streamline frame generation: {why}; larp's own present stays");
        let _ = WHY_NOT.set(why);
        return None;
    }
    let sl = SL.get()?;
    // SAFETY: the native device.
    let code = unsafe { (sl.set_d3d_device)(device.as_raw()) };
    if code != 0 {
        tracing::warn!("Streamline: slSetD3DDevice failed: {} ({code}); frame generation through it stays off", abi::result_name(code));
        return None;
    }
    const REFLEX_GET_STATE: &CStr = c"slReflexGetState";
    let function = |feature: u32, name: &CStr| -> Option<*mut c_void> {
        let mut f = std::ptr::null_mut();
        // SAFETY: a NUL-terminated name and an out pointer.
        let code = unsafe { (sl.get_feature_function)(feature, name.as_ptr(), &mut f) };
        if code != 0 || f.is_null() {
            // Only the meter needs GetState. Its absence leaves Reflex and DLSS-G usable.
            if name != REFLEX_GET_STATE {
                tracing::warn!("Streamline: no {} ({}, {code})", name.to_string_lossy(), abi::result_name(code));
            }
            return None;
        }
        Some(f)
    };
    macro_rules! f {
        ($feature:expr, $name:expr, $t:ty) => {
            // SAFETY: the function of that name has the header's signature.
            function($feature, $name).map(|f| unsafe { std::mem::transmute::<*mut c_void, $t>(f) })
        };
    }
    let functions = Functions {
        dlssg_set_options: f!(abi::FEATURE_DLSS_G, c"slDLSSGSetOptions", abi::SlDlssgSetOptions),
        dlssg_get_state: f!(abi::FEATURE_DLSS_G, c"slDLSSGGetState", abi::SlDlssgGetState),
        reflex_set_options: f!(abi::FEATURE_REFLEX, c"slReflexSetOptions", abi::SlReflexSetOptions),
        reflex_get_state: f!(abi::FEATURE_REFLEX, REFLEX_GET_STATE, abi::SlReflexGetState),
        reflex_sleep: f!(abi::FEATURE_REFLEX, c"slReflexSleep", abi::SlReflexSleep),
        pcl_set_marker: f!(abi::FEATURE_PCL, c"slPCLSetMarker", abi::SlPclSetMarker),
    };
    log_version(sl, abi::FEATURE_DLSS_G, "DLSS Frame Generation");
    log_version(sl, abi::FEATURE_REFLEX, "Reflex");
    let reflex = functions.reflex_set_options.is_some() && functions.reflex_sleep.is_some() && functions.pcl_set_marker.is_some();
    let have = reflex && functions.dlssg_set_options.is_some() && functions.dlssg_get_state.is_some();
    let _ = FUNCTIONS.set(functions);
    REFLEX_READY.store(reflex, Release);
    let queue = if have { proxied_queue(sl, device) } else { None };
    FG_READY.store(queue.is_some(), Release);
    if queue.is_none() {
        tracing::warn!("Streamline: DLSS Frame Generation stays off: the device hand-over did not complete");
    }
    queue
}

fn proxied_queue(sl: &Sl, device: &ID3D12Device) -> Option<ID3D12CommandQueue> {
    let mut raw = device.as_raw();
    // SAFETY: an owned reference of ours; on success `raw` is a new proxy
    // that holds its own reference to the device.
    let code = unsafe { (sl.upgrade_interface)(&mut raw) };
    if code != 0 || raw.is_null() || raw == device.as_raw() {
        tracing::warn!("Streamline: the device was not upgraded: {} ({code})", abi::result_name(code));
        return None;
    }
    // SAFETY: the proxy's one reference, now ours.
    let proxy_device = unsafe { ID3D12Device::from_raw(raw) };
    let desc = D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() };
    // SAFETY: plain queue creation through the proxy.
    let proxy_queue: ID3D12CommandQueue = match unsafe { proxy_device.CreateCommandQueue(&desc) } {
        Ok(q) => q,
        Err(e) => {
            tracing::warn!(error = %e, "Streamline: no queue from the device proxy");
            return None;
        }
    };
    let native = native_queue(sl, &proxy_queue)?;
    tracing::info!("Streamline: the direct queue was made through the device proxy (frame generation)");
    let present = if own_present_queue() { present_queue_made(sl, &proxy_device, device, &desc) } else { None };
    let _ = PROXIES.set(Proxies { _device: proxy_device, queue: proxy_queue, present });
    Some(native)
}

/// The native queue behind a proxy queue of Streamline's.
fn native_queue(sl: &Sl, proxy: &ID3D12CommandQueue) -> Option<ID3D12CommandQueue> {
    let mut native = std::ptr::null_mut();
    // SAFETY: a proxy queue; the native one comes back with a reference.
    let code = unsafe { (sl.get_native_interface)(proxy.as_raw(), &mut native) };
    if code != 0 || native.is_null() {
        tracing::warn!("Streamline: no native queue behind the proxy: {} ({code})", abi::result_name(code));
        return None;
    }
    // SAFETY: the reference slGetNativeInterface added.
    Some(unsafe { ID3D12CommandQueue::from_raw(native) })
}

/// [`Proxies::present`]: a second direct queue through `proxy_device`, the
/// native queue behind it and a fence on `device` (the native device). Any
/// of them missing: warned, and the frames' queue presents, as without
/// `LARP_SL_PRESENT_QUEUE`.
fn present_queue_made(
    sl: &Sl,
    proxy_device: &ID3D12Device,
    device: &ID3D12Device,
    desc: &D3D12_COMMAND_QUEUE_DESC,
) -> Option<PresentQueue> {
    const STAYS: &str = "the frames' queue presents (LARP_SL_PRESENT_QUEUE)";
    // SAFETY: plain queue creation through the proxy.
    let proxy: ID3D12CommandQueue = match unsafe { proxy_device.CreateCommandQueue(desc) } {
        Ok(q) => q,
        Err(e) => {
            tracing::warn!(error = %e, "Streamline: no present queue from the device proxy; {STAYS}");
            return None;
        }
    };
    let Some(native) = native_queue(sl, &proxy) else {
        tracing::warn!("Streamline: no native present queue; {STAYS}");
        return None;
    };
    // SAFETY: plain fence creation on the native device.
    let fence = match unsafe { device.CreateFence::<ID3D12Fence>(0, D3D12_FENCE_FLAG_NONE) } {
        Ok(fence) => fence,
        Err(e) => {
            tracing::warn!(error = %e, "Streamline: no fence for the present queue; {STAYS}");
            return None;
        }
    };
    tracing::info!(
        "Streamline: the swap chain presents on a queue of its own, so frame generation does not hold the frames' queue (LARP_SL_PRESENT_QUEUE)"
    );
    Some(PresentQueue { proxy, native, fence })
}

/// Streamline's proxy of `factory` and its proxy of the queue the swap chain
/// presents on (the present queue's, [`own_present_queue`], else the direct
/// queue's); `None` where frame generation through it is not ready. A swap
/// chain is about to be made: until [`swap_chain_made`] says it is the
/// proxy's, none is.
pub(crate) fn swap_chain_factory(factory: &IDXGIFactory2) -> Option<(IDXGIFactory2, ID3D12CommandQueue)> {
    OWN_PRESENT_ACTIVE.store(false, Release);
    if !FG_READY.load(Acquire) {
        return None;
    }
    let sl = SL.get()?;
    let proxies = PROXIES.get()?;
    let queue = proxies.present.as_ref().map_or(&proxies.queue, |present| &present.proxy).clone();
    let mut raw = factory.as_raw();
    // SAFETY: as for the device: a new proxy with its own reference.
    let code = unsafe { (sl.upgrade_interface)(&mut raw) };
    if code != 0 || raw.is_null() || raw == factory.as_raw() {
        tracing::warn!("Streamline: the DXGI factory was not upgraded: {} ({code})", abi::result_name(code));
        FG_READY.store(false, Release);
        return None;
    }
    // SAFETY: the proxy's reference, now ours.
    Some((unsafe { IDXGIFactory2::from_raw(raw) }, queue))
}

pub(crate) fn swap_chain_made(proxied: bool, error: Option<&windows::core::Error>) {
    SWAP_CHAIN_PROXIED.store(proxied, Release);
    // Release: pairs with the Acquire load in `own_present`. Made through
    // `swap_chain_factory`, which hands out the present queue's proxy
    // wherever there is one.
    OWN_PRESENT_ACTIVE.store(proxied && PROXIES.get().is_some_and(|p| p.present.is_some()), Release);
    if proxied {
        tracing::info!(buffers = buffers(), "Streamline: our swap chain is Streamline's proxy; DLSS Frame Generation runs on its presents");
    } else {
        FG_READY.store(false, Release);
        tracing::warn!(
            error = error.map(|e| e.to_string()).unwrap_or_default(),
            "Streamline: the swap chain could not be made through the proxy; made as before, frame generation off"
        );
    }
}

/// The swap chain was let go: nothing presents on the present queue until
/// [`swap_chain_made`] says so of the next one.
pub(crate) fn swap_chain_retired() {
    OWN_PRESENT_ACTIVE.store(false, Release);
}

fn frame_token(sl: &Sl, index: u32) -> Option<*mut abi::FrameToken> {
    let mut token = std::ptr::null_mut();
    // SAFETY: an out pointer and an index.
    let code = unsafe { (sl.get_new_frame_token)(&mut token, &index) };
    (code == 0 && !token.is_null()).then_some(token)
}

/// Frame numbers given to Streamline are 32-bit and never 0.
fn index(frame: u64) -> u32 {
    (frame as u32).max(1)
}

// Reflex through Streamline, for `crate::reflex` (same frame numbers, same
// marker kinds: SL's PCL markers are NVAPI's).

// GetState writes lowLatencyAvailable, which PCL markers read via Reflex.
// Sleep and SetOptions also share plugin state, but markers must not wait for Sleep.
// Order: reflex::GIVING (SetOptions and markers) -> REFLEX_STATE_GATE.read()
// -> REFLEX_DIRECT.lock() (SetOptions and Sleep). GetState takes only
// REFLEX_STATE_GATE.try_write() and skips a busy sample.
static REFLEX_STATE_GATE: RwLock<Option<ReflexBuffer>> = RwLock::new(None);
static REFLEX_DIRECT: Mutex<()> = Mutex::new(());

fn with_reflex_direct<R>(call: impl FnOnce() -> R) -> R {
    let _state = REFLEX_STATE_GATE.read().unwrap_or_else(|e| e.into_inner());
    let _direct = REFLEX_DIRECT.lock().unwrap_or_else(|e| e.into_inner());
    call()
}

fn with_pcl_marker<R>(call: impl FnOnce() -> R) -> R {
    let _state = REFLEX_STATE_GATE.read().unwrap_or_else(|e| e.into_inner());
    call()
}

/// `slReflexSetOptions`: 0 off, 1 low latency, 2 with boost. The SL result.
pub(crate) fn reflex_set(mode: u32) -> i32 {
    let Some(set) = FUNCTIONS.get().and_then(|f| f.reflex_set_options) else { return -1 };
    let options = abi::ReflexOptions {
        base: abi::BaseStructure::new(abi::REFLEX_OPTIONS, 1),
        mode,
        frame_limit_us: 0,
        use_markers_to_optimize: false,
        virtual_key: 0,
        id_thread: 0,
    };
    with_reflex_direct(|| {
        // SAFETY: initialized options, serialized with Sleep and GetState.
        unsafe { set(&options) }
    })
}

// Keep Send and Sync local to this unchained output buffer. Other SL structures
// may point to a caller's extensions through BaseStructure::next.
struct ReflexBuffer(Box<abi::ReflexState>);

// SAFETY: all next pointers are initialized to null before each synchronous
// query, never followed by us, and the plugin retains no reference.
unsafe impl Send for ReflexBuffer {}

// SAFETY: readers never dereference the extension pointers. Only reports()
// passes the storage to the plugin, with exclusive access for the entire call.
unsafe impl Sync for ReflexBuffer {}

impl ReflexBuffer {
    fn new() -> Self {
        // SAFETY: integers, bools and raw pointers all admit zero. Construct
        // directly on the heap, including in unoptimized builds.
        Self(unsafe { Box::<abi::ReflexState>::new_zeroed().assume_init() })
    }

    fn reports(&mut self, query: impl FnOnce(&mut abi::ReflexState) -> i32) -> Option<Vec<crate::reflex::FrameTiming>> {
        let state = self.0.as_mut();
        state.base = abi::BaseStructure::new(abi::REFLEX_STATE, 2);
        state.low_latency_available = false;
        state.latency_report_available = false;
        state.stats_window_message = 0;
        state.flash_indicator_driver_controlled = false;
        state.frame_report.fill(abi::ReflexReport::default());
        state.frame_report2.fill(abi::ReflexReport2::default());
        if query(state) != abi::RESULT_OK || !state.latency_report_available {
            return None;
        }
        Some(state.frame_report.iter().map(crate::reflex::FrameTiming::from).collect())
    }
}

/// Latest driver reports for the periodic frame meter, if the plugin has them.
pub(crate) fn reflex_latency_reports() -> Option<Vec<crate::reflex::FrameTiming>> {
    let get = FUNCTIONS.get()?.reflex_get_state?;
    try_reflex_reports(|state| {
        // SAFETY: the live plugin gets exclusive, initialized v2 storage.
        unsafe { get(state) }
    })
}

fn try_reflex_reports(query: impl FnOnce(&mut abi::ReflexState) -> i32) -> Option<Vec<crate::reflex::FrameTiming>> {
    let mut buffer = match REFLEX_STATE_GATE.try_write() {
        Ok(guard) => guard,
        Err(TryLockError::WouldBlock) => return None,
        Err(TryLockError::Poisoned(e)) => e.into_inner(),
    };
    let reports = buffer.get_or_insert_with(ReflexBuffer::new).reports(query);
    drop(buffer);
    reports
}

/// `slReflexSleep` for frame `frame`.
pub(crate) fn reflex_sleep(frame: u64) -> i32 {
    let (Some(sl), Some(sleep)) = (SL.get(), FUNCTIONS.get().and_then(|f| f.reflex_sleep)) else { return -1 };
    let Some(token) = frame_token(sl, index(frame)) else { return -1 };
    with_reflex_direct(|| {
        // SAFETY: a live frame token, serialized with SetOptions and GetState.
        unsafe { sleep(token) }
    })
}

/// `slPCLSetMarker` of `kind` (NVAPI's numbering) for frame `frame`.
pub(crate) fn pcl_marker(frame: u64, kind: u32) -> i32 {
    let (Some(sl), Some(marker)) = (SL.get(), FUNCTIONS.get().and_then(|f| f.pcl_set_marker)) else { return -1 };
    let Some(token) = frame_token(sl, index(frame)) else { return -1 };
    with_pcl_marker(|| {
        // SAFETY: a live frame token, serialized with GetState.
        unsafe { marker(kind, token) }
    })
}

// Frame generation at the present.

#[derive(Default)]
struct State {
    /// Frame generation on, and the frames generated to each it was asked.
    on: bool,
    generated: u32,
    /// The most the card generates natively, as DLSS-G reported (0 not asked yet).
    native_most: u32,
    /// The most the card generates, within DLSS-G and MFG unlocker limits (0 not asked yet).
    most: u32,
    /// True after `slDLSSGSetOptions` stepped down from a rejected higher count.
    stepped_down: bool,
    /// The input copies tagged last: kept until a later present.
    kept: Vec<Box<dyn std::any::Any + Send>>,
    /// Render, motion-vector and output sizes of the last usable present.
    previous_sizes: Option<[[u32; 2]; 3]>,
    /// When the last present was made.
    last_present: Option<std::time::Instant>,
    /// Presents in a row that [`State::watch`] counted as stalled.
    stalled: u32,
    /// Restarts since a generated frame was last shown.
    restarts: u32,
    /// The next [`switch`] turns frame generation off for one present.
    restart: bool,
}

/// So many presents in a row without a generated frame, with the game in front
/// and DLSS-G's status 0: the generator has stopped and is restarted.
const STALLED_PRESENTS: u32 = 90;
/// Restarts tried until a generated frame is shown again.
const MOST_RESTARTS: u32 = 3;
/// After a longer gap between presents the last frame's history is not used.
const HISTORY_GAP: std::time::Duration = std::time::Duration::from_millis(100);

impl State {
    /// The last usable present's sizes, for a present made at `now`: none after
    /// a gap, so that DLSS-G is told to start its history anew.
    fn take_previous(&mut self, now: std::time::Instant) -> Option<[[u32; 2]; 3]> {
        let last = self.last_present.replace(now);
        let late = last.is_some_and(|last| now.saturating_duration_since(last) > HISTORY_GAP);
        self.previous_sizes.take().filter(|_| !late)
    }

    /// One present at which DLSS-G said `status` and `shown` frames. `counts`:
    /// the game is in front (DLSS-G generates nothing behind other windows) and
    /// the count is DLSS-G's own. True when it asks for a restart.
    fn watch(&mut self, status: u32, shown: u32, counts: bool) -> bool {
        if shown > 1 {
            self.restarts = 0;
        }
        if shown > 1 || status != 0 || !counts || !self.on {
            self.stalled = 0;
            return false;
        }
        self.stalled = self.stalled.saturating_add(1);
        if self.stalled < STALLED_PRESENTS || self.restarts >= MOST_RESTARTS {
            return false;
        }
        self.stalled = 0;
        self.restarts += 1;
        self.restart = true;
        true
    }
}

/// Streamline did what was asked: its warning that memory runs low is no failure.
fn accepted(code: i32) -> bool {
    code == abi::RESULT_OK || code == abi::RESULT_WARN_OUT_OF_VRAM
}

static STATE: Mutex<Option<State>> = Mutex::new(None);
static FG_PER: AtomicU32 = AtomicU32::new(1);
static FG_STATUS: AtomicU32 = AtomicU32::new(0);
static TAGGED: AtomicU64 = AtomicU64::new(0);
static UNTAGGED: AtomicU64 = AtomicU64::new(0);
static SHOWN: AtomicU64 = AtomicU64::new(0);
static PRESENTS: AtomicU64 = AtomicU64::new(0);
/// Presents in a row with frame generation on at which DLSS-G said it showed
/// no generated frame ([`quiet_step`]).
static QUIET: AtomicU32 = AtomicU32::new(0);

/// So many presents in a row with frame generation on and no generated frame
/// shown: the generator did not start (about ten seconds of play; DLSS-G
/// shows generated frames from its first presents on).
const QUIET_PRESENTS: u32 = 600;

/// The count of presents in a row without a generated frame after one more
/// at which `shown` frames were shown for the title's one, and whether this
/// present is the one at which it is said ([`QUIET_PRESENTS`], once until a
/// generated frame is shown again).
fn quiet_step(quiet: u32, shown: u32) -> (u32, bool) {
    if shown > 1 {
        return (0, false);
    }
    let quiet = quiet.saturating_add(1);
    (quiet, quiet == QUIET_PRESENTS)
}

/// Frame generation is on through Streamline, yet no generated frame has
/// been shown for [`QUIET_PRESENTS`] presents: whatever answers for DLSS-G
/// accepted the options and generates nothing. That is what MFG Unlocker
/// does on RTX 20/30 when its own start fails ("DLSS frame generation could
/// not start on this GPU", #4478): Streamline says supported, the options
/// are taken, and every present shows the title's frame alone. Never said
/// with OptiScaler beside `larp.exe`: the frames are then its generator's,
/// and DLSS-G's count of them is not its account.
fn refused(quiet: u32, optiscaler: bool) -> bool {
    quiet >= QUIET_PRESENTS && !optiscaler
}

/// What to do about [`refused`], for the log and the menu's status.
const REFUSED_ADVICE: &str = "with MFG Unlocker on an RTX 20/30 card add OptiScaler (FGInput=dlssg, FGOutput=xefg), or set the frame generator to FSR and remove the unlocker: docs/frame-generation.md";

/// Where the picture is in a back buffer of `size`: the part `bars` (the
/// window's aspect viewport) covers, or all of it where there are no bars.
fn picture_in(bars: Option<D3D12_VIEWPORT>, size: [u32; 2]) -> abi::Extent {
    bars.map_or(abi::Extent::sized(size), |v| picture_extent(&v))
}

/// The back buffer's pixels a viewport covers (the pixels whose centres
/// are inside it), as Streamline's extent.
fn picture_extent(v: &D3D12_VIEWPORT) -> abi::Extent {
    let edge = |x: f32| (x - 0.5).ceil().max(0.0) as u32;
    let (left, top) = (edge(v.TopLeftX), edge(v.TopLeftY));
    abi::Extent {
        top,
        left,
        width: edge(v.TopLeftX + v.Width).saturating_sub(left),
        height: edge(v.TopLeftY + v.Height).saturating_sub(top),
    }
}

/// Before the present of frame `frame` (its Reflex number) of a picture of
/// `size` (the back buffer's): the frame's constants and tags, and frame
/// generation switched as the layer's setting asks. Call only on a swap
/// chain that is Streamline's ([`live`]).
pub(crate) fn before_present(frame: u64, size: [u32; 2]) {
    if !live() {
        return;
    }
    let (Some(sl), Some(functions)) = (SL.get(), FUNCTIONS.get()) else { return };
    PRESENTS.fetch_add(1, Relaxed);
    let wanted = crate::dlssfg::asked_count();
    let mut state = STATE.lock().unwrap_or_else(|e| e.into_inner());
    let state = state.get_or_insert_with(State::default);
    let inputs = crate::dlssfg::for_streamline(wanted != 0 && frame != 0);
    let previous_sizes = state.take_previous(std::time::Instant::now());
    if frame == 0 {
        // Reflex is not active: no frame number, no markers, no generation.
        if wanted != 0 {
            once!(warn, "Streamline: a present without a Reflex frame number (Reflex refused?): frame generation needs Reflex");
        }
        switch(functions, state, false, wanted, size);
        return;
    }
    let Some(token) = frame_token(sl, index(frame)) else {
        once!(warn, frame, "Streamline: no frame token");
        switch(functions, state, false, wanted, size);
        return;
    };
    let viewport = abi::ViewportHandle::new(VIEWPORT_FG);
    let sizes = inputs.as_ref().map(|f| [f.render, f.vectors_size, size]);
    let tag = |f: &crate::dlssfg::ForStreamline| {
        let constants = f.constants(previous_sizes != sizes);
        // SAFETY: constants for this frame and viewport.
        let code = unsafe { (sl.set_constants)(&constants, token, &viewport) };
        if code != 0 {
            once!(warn, "Streamline: slSetConstants: {} ({code})", abi::result_name(code));
            return false;
        }
        let mut depth = abi::Resource::texture(f.depth.as_raw(), INPUT_STATE);
        let mut vectors = abi::Resource::texture(f.vectors.as_raw(), INPUT_STATE);
        // Where the picture is in the back buffer: all of it, or the middle
        // with bars where the window's aspect differs (`planes::aspect_viewport`).
        // Untold, DLSS-G lays the depth and vectors over the whole buffer, the
        // bars included, so they miss the picture and every edge that moves
        // gets a halo in the generated frames (a 2560x1440 swap chain on a
        // 3440x1440 monitor: each vector 1.34x too wide).
        let picture = picture_in(crate::planes::aspect_viewport(size), size);
        let tags = [
            abi::ResourceTag::new(&mut depth, abi::BUFFER_DEPTH, abi::VALID_UNTIL_PRESENT, abi::Extent::sized(f.render)),
            abi::ResourceTag::new(&mut vectors, abi::BUFFER_MOTION_VECTORS, abi::VALID_UNTIL_PRESENT, abi::Extent::sized(f.vectors_size)),
            abi::ResourceTag::new(std::ptr::null_mut(), abi::BUFFER_BACKBUFFER, abi::VALID_UNTIL_PRESENT, picture),
        ];
        // SAFETY: tags of live textures of ours in their state of rest;
        // the lists that wrote them were submitted before this present.
        let code = unsafe { (sl.set_tag_for_frame)(token, &viewport, tags.as_ptr(), tags.len() as u32, std::ptr::null_mut()) };
        if code != 0 {
            once!(warn, "Streamline: slSetTagForFrame: {} ({code})", abi::result_name(code));
            return false;
        }
        once!(
            info,
            render = ?f.render,
            motion_vectors = ?f.vectors_size,
            back_buffer = ?size,
            camera = f.has_camera(),
            near = constants.camera_near,
            far = constants.camera_far,
            fov = constants.camera_fov,
            depth_inverted = constants.depth_inverted,
            jitter = ?constants.jitter_offset,
            mvec_scale = ?constants.mvec_scale,
            picture = ?picture,
            "Streamline: the first frame with depth and motion vectors tagged"
        );
        true
    };
    let clear_tags = || {
        let tags = [abi::BUFFER_DEPTH, abi::BUFFER_MOTION_VECTORS, abi::BUFFER_BACKBUFFER]
            .map(|kind| abi::ResourceTag::new(std::ptr::null_mut(), kind, abi::VALID_UNTIL_PRESENT, abi::Extent::sized(size)));
        // SAFETY: null tags.
        unsafe { (sl.set_tag_for_frame)(token, &viewport, tags.as_ptr(), tags.len() as u32, std::ptr::null_mut()) };
    };
    present_with_tags(state, inputs, sizes, tag, clear_tags, |f| f.keep, |state, on| {
        switch(functions, state, on, wanted, size)
    });
}

/// Only successfully tagged inputs can enable generation for this present.
fn present_with_tags<T>(
    state: &mut State,
    inputs: Option<T>,
    sizes: Option<[[u32; 2]; 3]>,
    tag: impl FnOnce(&T) -> bool,
    clear_tags: impl FnOnce(),
    keep: impl FnOnce(T) -> Box<dyn std::any::Any + Send>,
    switch: impl FnOnce(&mut State, bool),
) {
    let tagged = inputs.as_ref().is_some_and(tag);
    if !tagged && state.on {
        // A menu, load or rejected input invalidates the previous tags.
        clear_tags();
    }
    if tagged { &TAGGED } else { &UNTAGGED }.fetch_add(1, Relaxed);
    if let Some(f) = inputs {
        state.kept.push(keep(f));
        let keep_limit = kept_limit(buffers());
        while state.kept.len() > keep_limit {
            let old = state.kept.remove(0);
            // On the present queue, frame generation may still read them.
            retire_kept(old);
        }
    }
    switch(state, tagged);
    if tagged && state.on {
        state.previous_sizes = sizes;
    }
}

/// Keeps enough prior tagged input textures alive to cover the proxy
/// swapchain depth plus two frames in flight.
fn kept_limit(swapchain_buffers: u32) -> usize {
    (swapchain_buffers as usize).saturating_add(2)
}

fn switch(functions: &Functions, state: &mut State, on: bool, wanted: u32, size: [u32; 2]) {
    let Some(set_options) = functions.dlssg_set_options else { return };
    let viewport = abi::ViewportHandle::new(VIEWPORT_FG);
    if wanted == 0 {
        state.restarts = 0;
    }
    // A restart is this present with frame generation off and its resources
    // released; the next one turns it on again.
    let restart = std::mem::take(&mut state.restart) && state.on;
    let on = on && wanted != 0 && !restart;
    if on && state.native_most == 0 {
        crate::mfg::try_unlock_loaded_providers();
        let mut options = abi::DlssgOptions::new(abi::DLSSG_ON);
        options.num_back_buffers = buffers();
        options.color_width = size[0];
        options.color_height = size[1];
        let mut s = abi::DlssgState::default();
        // SAFETY: a structure to fill, options informing the estimate.
        let code = functions.dlssg_get_state.map_or(-1, |get| unsafe { get(&viewport, &mut s, &options) });
        crate::mfg::try_unlock_loaded_providers();
        let native_most = if accepted(code) { s.num_frames_to_generate_max.clamp(1, 5) } else { 1 };
        state.native_most = native_most;
        state.most = crate::mfg::effective_max_generated(native_most).clamp(1, 5);
        tracing::info!(most = state.most, native_most, code, "Streamline: DLSS Frame Generation: most frames generated to each on this card");
    } else if on && state.native_most != 0 && !state.stepped_down {
        let refreshed = crate::mfg::effective_max_generated(state.native_most).clamp(1, 5);
        if refreshed != state.most {
            state.most = refreshed;
        }
    }
    let generated = if on { wanted.min(state.most.max(1)) } else { 0 };
    if on == state.on && generated == state.generated {
        return;
    }
    if on {
        crate::mfg::try_unlock_loaded_providers();
    }
    let try_set = |enable: bool, gen_count: u32| -> i32 {
        let mut options = abi::DlssgOptions::new(if enable { abi::DLSSG_ON } else { abi::DLSSG_OFF });
        options.num_frames_to_generate = gen_count.max(1);
        options.flags = if restart { 0 } else { abi::DLSSG_RETAIN_RESOURCES_WHEN_OFF };
        options.num_back_buffers = buffers();
        options.color_width = size[0];
        options.color_height = size[1];
        options.on_error_callback = Some(present_error);
        // SAFETY: filled options for viewport 0, on the presenting thread.
        unsafe { set_options(&viewport, &options) }
    };
    let was_on = state.on;
    let code = try_set(on, generated);
    tracing::info!(on, times = if on { generated + 1 } else { 1 }, code, result = abi::result_name(code), "Streamline: DLSS Frame Generation switched");
    if accepted(code) {
        if on && !was_on {
            state.stalled = 0;
            crate::mfg::try_unlock_loaded_providers();
        }
        state.on = on;
        state.generated = generated;
        if on && !crate::mfg::gate_patched() {
            crate::mfg::try_unlock_loaded_providers();
            let unlocked = crate::mfg::effective_max_generated(state.native_most.max(1)).clamp(1, 5);
            if unlocked > state.most {
                state.most = unlocked;
                tracing::info!(most = state.most, "Streamline: DLSS Frame Generation: Ada MFG gate unlocked after provider load");
            }
        }
        if !on {
            FG_PER.store(1, Relaxed);
            QUIET.store(0, Relaxed);
        }
        return;
    }
    if on && generated > 1 {
        let mut fallbacks = Vec::with_capacity(2);
        let native = state.native_most.clamp(1, 5);
        if generated > native {
            fallbacks.push(native);
        }
        let last = fallbacks.last().copied().unwrap_or(generated);
        if last > 1 {
            fallbacks.push(1);
        }
        for fallback in fallbacks {
            let code = try_set(true, fallback);
            tracing::warn!(
                requested_times = generated + 1,
                fallback_times = fallback + 1,
                code,
                result = abi::result_name(code),
                "Streamline: slDLSSGSetOptions stepped down generated frames"
            );
            if accepted(code) {
                state.on = true;
                state.generated = fallback;
                state.most = state.most.min(fallback);
                state.stepped_down = true;
                return;
            }
        }
    }
}

unsafe extern "C" fn present_error(error: *const i32) {
    // SAFETY: the error for the call.
    let code = unsafe { error.as_ref() }.copied().unwrap_or(0);
    once!(warn, hresult = format_args!("{:#x}", code as u32), "Streamline: DLSS Frame Generation: a present failed");
}

fn extra_generated(num_frames_actually_presented: u32) -> u32 {
    num_frames_actually_presented.saturating_sub(1)
}

fn apply_after_present_state(fg_per: &AtomicU32, presented: Option<u32>) -> u32 {
    let value = presented.map_or(1, |n| n.max(1));
    fg_per.store(value, Relaxed);
    extra_generated(value)
}

fn shown_per_frame_from(is_live: bool, fg_per: &AtomicU32) -> u32 {
    if is_live { fg_per.load(Relaxed).max(1) } else { 1 }
}

/// After the present, behind which the present queue signalled `signalled`
/// ([`signal_present_queue`], 0: none): what it gave frame generation waits
/// for that value ([`stamp_present`]), and what DLSS-G says it showed is
/// counted.
pub(crate) fn after_present(signalled: u64) {
    stamp_present(signalled);
    if !live() {
        apply_after_present_state(&FG_PER, None);
        return;
    }
    let Some(get_state) = FUNCTIONS.get().and_then(|f| f.dlssg_get_state) else {
        apply_after_present_state(&FG_PER, None);
        return;
    };
    let on = STATE.lock().unwrap_or_else(|e| e.into_inner()).as_ref().is_some_and(|s| s.on);
    if !on {
        apply_after_present_state(&FG_PER, None);
        return;
    }
    let mut state = abi::DlssgState::default();
    let viewport = abi::ViewportHandle::new(VIEWPORT_FG);
    // SAFETY: a structure to fill, no options.
    let code = unsafe { get_state(&viewport, &mut state, std::ptr::null()) };
    if !accepted(code) {
        apply_after_present_state(&FG_PER, None);
        return;
    }
    let extra = apply_after_present_state(&FG_PER, Some(state.num_frames_actually_presented));
    let (quiet, say) = quiet_step(QUIET.load(Relaxed), state.num_frames_actually_presented);
    QUIET.store(quiet, Relaxed);
    if say && refused(quiet, crate::mfg::optiscaler().is_some()) {
        tracing::warn!(
            presents = quiet,
            external_unlocker = crate::mfg::external_loaded(),
            "Streamline: DLSS Frame Generation is on, but no generated frame was shown: the generator did not start; {REFUSED_ADVICE}"
        );
    }
    SHOWN.fetch_add(u64::from(state.num_frames_actually_presented), Relaxed);
    crate::overlay::perf::presented_more(u64::from(extra));
    let before = FG_STATUS.swap(state.status, Relaxed);
    if state.status != before {
        tracing::warn!(
            status = format_args!("{:#x}", state.status),
            "Streamline: DLSS Frame Generation status changed (0 ok, 1 output too small, 2 Reflex not seen, 4 HDR format, 8 constants invalid, 16 back buffer index not asked)"
        );
    }
    let shown = state.num_frames_actually_presented;
    let counts = shown <= 1 && crate::mfg::optiscaler().is_none() && crate::overlay::perf::in_front();
    if let Some(s) = STATE.lock().unwrap_or_else(|e| e.into_inner()).as_mut()
        && s.watch(state.status, shown, counts)
    {
        tracing::warn!(
            attempt = s.restarts,
            most = MOST_RESTARTS,
            "Streamline: no generated frame shown for {STALLED_PRESENTS} presents: DLSS Frame Generation is turned off for one present and on again"
        );
    }
}

/// Switch off frame generation before replacing the back buffers. On failure
/// keep the current swap chain and retry at the next present.
#[must_use]
pub(crate) fn resizing() -> bool {
    // Lock order: the host holds the presenter lock before taking STATE.
    let mut state = STATE.lock().unwrap_or_else(|e| e.into_inner());
    resizing_with(live(), state.as_mut(), &FG_PER, &QUIET, |options| {
        let set_options = FUNCTIONS.get()?.dlssg_set_options?;
        let viewport = abi::ViewportHandle::new(VIEWPORT_FG);
        // SAFETY: the presenting thread keeps the viewport and options alive for the call.
        Some(unsafe { set_options(&viewport, options) })
    })
}

fn resizing_with(
    live: bool,
    state: Option<&mut State>,
    fg_per: &AtomicU32,
    quiet: &AtomicU32,
    set_options: impl FnOnce(&abi::DlssgOptions) -> Option<i32>,
) -> bool {
    let Some(s) = state.filter(|s| s.on) else { return true };
    if !live {
        once!(warn, "Streamline: frame generation is still on but Streamline is unavailable, retrying the swap chain change at the next present (said once)");
        return false;
    }
    let options = abi::DlssgOptions::new(abi::DLSSG_OFF);
    let Some(code) = set_options(&options) else {
        once!(warn, "Streamline: slDLSSGSetOptions unavailable, retrying the swap chain change at the next present (said once)");
        return false;
    };
    if code != abi::RESULT_OK {
        once!(warn, code, result = abi::result_name(code),
            "Streamline: slDLSSGSetOptions failed to disable frame generation, retrying the swap chain change at the next present (said once)");
        return false;
    }
    s.on = false;
    s.generated = 0;
    s.previous_sizes = None;
    fg_per.store(1, Relaxed);
    quiet.store(0, Relaxed);
    true
}

/// Frames shown for each of the title's, as DLSS-G last said (1: none
/// generated).
pub fn shown_per_frame() -> u32 {
    shown_per_frame_from(live(), &FG_PER)
}

/// For the layer's menu: what Streamline does, or why it does not.
pub(crate) fn status() -> Option<String> {
    if !backend_streamline() {
        return None;
    }
    if let Some(why) = WHY_NOT.get() {
        return Some(format!("Streamline: {why}."));
    }
    if !live() {
        return Some("Streamline: not in (see the log).".to_owned());
    }
    let state = STATE.lock().unwrap_or_else(|e| e.into_inner());
    let mut said = match state.as_ref() {
        Some(s) if s.on && refused(QUIET.load(Relaxed), crate::mfg::optiscaler().is_some()) => format!(
            "DLSS-G through Streamline: {}x asked, but no generated frame is shown (the generator did not start: {REFUSED_ADVICE}).",
            s.generated + 1
        ),
        Some(s) if s.on => format!("DLSS-G through Streamline: {}x (shown {}x).", s.generated + 1, FG_PER.load(Relaxed)),
        _ => "DLSS-G through Streamline: off (on at the next frame with the upscaler's inputs).".to_owned(),
    };
    drop(state);
    if let Some(note) = crate::mfg::status_note() {
        said.push(' ');
        said.push_str(&note);
    }
    Some(said)
}

/// A line for the frame-rate report.
#[allow(dead_code)]
pub(crate) fn line(frames: f64) {
    if !live() {
        return;
    }
    let presents = PRESENTS.swap(0, Relaxed);
    if presents == 0 {
        return;
    }
    tracing::debug!(
        "  Streamline frame generation: {presents} presents ({:.2} per title frame), {} tagged, {} without inputs, {} frames shown by DLSS-G, status {:#x}",
        presents as f64 / frames.max(1.0),
        TAGGED.swap(0, Relaxed),
        UNTAGGED.swap(0, Relaxed),
        SHOWN.swap(0, Relaxed),
        FG_STATUS.load(Relaxed),
    );
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;

    /// Exercise consecutive frame tokens with local input slots and a scripted driver.
    pub(crate) fn check_deferred_frame(
        off_error: i32,
        mut change: impl FnMut(bool, &dyn Fn(bool) -> Option<[u32; 2]>) -> bool,
    ) {
        let sizes = Some([[1280, 720], [960, 540], [1920, 1080]]);
        let mut state = State::default();
        let fg_per = AtomicU32::new(3);
        let quiet = AtomicU32::new(7);
        let submitted = Mutex::new(Some([1, 2]));
        let earlier = Mutex::new(None);
        let take = |enabled| crate::dlssfg::take_streamline_frame(enabled, &submitted, &earlier, |ids| {
            *earlier.lock().unwrap() = Some(ids);
            Some(ids)
        });
        let mut pending = vec![(2, [3, 4]), (4, [5, 6])];
        let mut tags = Vec::new();
        let mut enables = Vec::new();
        let mut present = |token, state: &mut State| {
            present_with_tags(state, take(true), sizes, |ids| {
                tags.push((token, *ids));
                true
            }, || panic!("unexpected null tags on token {token}"), |ids| Box::new(ids), |state, on| {
                if on && !state.on {
                    enables.push(token);
                }
                state.on = on;
                state.generated = if on { 2 } else { 0 };
            });
        };
        present(1, &mut state);
        assert!(state.on);
        *submitted.lock().unwrap() = crate::dlssfg::take_pending(&mut pending, 2);
        let released = resizing_with(true, Some(&mut state), &fg_per, &quiet, |options| {
            assert_eq!(options.mode, abi::DLSSG_OFF);
            Some(off_error)
        });
        assert!(!change(released, &take));
        let history_after_skip = *earlier.lock().unwrap();
        assert!(state.on);
        assert_eq!(state.generated, 2);
        assert_eq!(state.previous_sizes, sizes);
        assert_eq!((fg_per.load(Relaxed), quiet.load(Relaxed)), (3, 7));

        let released = resizing_with(true, Some(&mut state), &fg_per, &quiet, |_| Some(abi::RESULT_OK));
        assert!(change(released, &take));
        assert!(!state.on);
        present(3, &mut state); // No new dispatch after the skipped token 2.
        let enabled_without_dispatch = state.on;
        *submitted.lock().unwrap() = crate::dlssfg::take_pending(&mut pending, 4);
        assert!(change(true, &take));
        present(4, &mut state);
        assert_eq!(tags, [(1, [1, 2]), (4, [5, 6])]);
        assert_eq!(enables, [1, 4]);
        assert!(!enabled_without_dispatch);
        assert_eq!(history_after_skip, None);
    }

    #[test]
    fn resizing_without_streamline_defers_only_while_generation_is_on() {
        let sizes = Some([[1280, 720], [960, 540], [1920, 1080]]);
        let mut state = State { on: true, generated: 2, previous_sizes: sizes, ..State::default() };
        let fg_per = AtomicU32::new(3);
        let quiet = AtomicU32::new(7);
        let resize = |state: Option<&mut State>| {
            resizing_with(false, state, &fg_per, &quiet, |_| panic!("Streamline is not live"))
        };
        assert!(resize(None));
        assert!(resize(Some(&mut State::default())));
        assert!(!resize(Some(&mut state)));
        assert!(state.on);
        assert_eq!(state.generated, 2);
        assert_eq!(state.previous_sizes, sizes);
        assert_eq!(fg_per.load(Relaxed), 3);
        assert_eq!(quiet.load(Relaxed), 7);
    }

    #[test]
    fn resizing_retries_until_streamline_releases_the_old_buffers() {
        let sizes = Some([[1280, 720], [960, 540], [1920, 1080]]);
        let mut state = State { on: true, generated: 2, previous_sizes: sizes, ..State::default() };
        let fg_per = AtomicU32::new(3);
        let quiet = AtomicU32::new(7);
        for result in [Some(abi::RESULT_FEATURE_NOT_SUPPORTED), Some(abi::RESULT_WARN_OUT_OF_VRAM), None] {
            let ready = resizing_with(true, Some(&mut state), &fg_per, &quiet, |options| {
                assert_eq!(options.mode, abi::DLSSG_OFF);
                assert_eq!(options.flags & abi::DLSSG_RETAIN_RESOURCES_WHEN_OFF, 0);
                result
            });
            assert!(!ready, "resize allowed after {result:?}");
            assert!(state.on);
            assert_eq!(state.generated, 2);
            assert_eq!(state.previous_sizes, sizes);
            assert_eq!(fg_per.load(Relaxed), 3);
            assert_eq!(quiet.load(Relaxed), 7);
        }
        assert!(resizing_with(true, Some(&mut state), &fg_per, &quiet, |_| Some(abi::RESULT_OK)));
        assert!(!state.on);
        assert_eq!(state.generated, 0);
        assert_eq!(state.previous_sizes, None);
        assert_eq!(fg_per.load(Relaxed), 1);
        assert_eq!(quiet.load(Relaxed), 0);
        assert!(resizing_with(true, Some(&mut state), &fg_per, &quiet, |_| panic!("already off")));
    }

    #[test]
    fn reflex_latency_skips_direct_calls_and_markers_without_delaying_markers() {
        std::thread::scope(|scope| {
            let probe = |also_mark: bool| {
                let (tx, rx) = std::sync::mpsc::channel();
                scope.spawn(move || {
                    if also_mark {
                        assert!(matches!(REFLEX_DIRECT.try_lock(), Err(TryLockError::WouldBlock)));
                    }
                    let mut called = false;
                    let reports = try_reflex_reports(|state| {
                        called = true;
                        state.latency_report_available = true;
                        abi::RESULT_OK
                    });
                    let marker = also_mark.then(|| with_pcl_marker(|| abi::RESULT_OK));
                    let _ = tx.send((called, reports.is_some(), marker));
                });
                // Release the outer gate before joining even if a call blocks.
                rx.recv_timeout(std::time::Duration::from_secs(5))
            };
            let direct = with_reflex_direct(|| probe(true));
            assert_eq!(direct, Ok((false, false, Some(abi::RESULT_OK))), "marker during Sleep");
            let marker = with_pcl_marker(|| probe(false));
            assert_eq!(marker, Ok((false, false, None)), "GetState during a PCL marker");
        });

        let mut reports = try_reflex_reports(|state| {
            state.latency_report_available = true;
            state.frame_report[63].frame_id = 79;
            state.frame_report[63].gpu_render_start_time = 1_000;
            state.frame_report[63].gpu_render_end_time = 2_250;
            abi::RESULT_OK
        }).expect("GetState after all readers release");
        assert_eq!(reports.len(), 64);
        let mut last = 78;
        let line = crate::reflex::latency_line_for_test(&mut reports, &mut last);
        assert_eq!(last, 79);
        assert_eq!(line.as_deref(), Some("frames=1, gpu n=1 avg=1.25 ms max=1.25 ms"));
        assert!(crate::reflex::latency_line_for_test(&mut reports, &mut last).is_none());
    }

    #[test]
    fn reflex_latency_requires_success_and_available_reports_on_each_query() {
        let mut buffer = ReflexBuffer::new();
        let failed = buffer.reports(|state| {
            assert_eq!(state.base.kind, abi::REFLEX_STATE);
            assert_eq!(state.base.version, 2);
            assert!(state.base.next.is_null());
            assert_eq!(state.frame_report[63].base.kind, abi::REFLEX_REPORT);
            assert_eq!(state.frame_report2[63].base.kind, abi::REFLEX_REPORT2);
            state.latency_report_available = true;
            state.frame_report[63].frame_id = 77;
            -1
        });
        assert!(failed.is_none());
        assert!(buffer.reports(|state| {
            assert_eq!(state.frame_report[63].frame_id, 0);
            state.frame_report[0].frame_id = 78;
            abi::RESULT_OK
        }).is_none());
        let reports = buffer.reports(|state| {
            assert_eq!(state.frame_report[0].frame_id, 0);
            state.latency_report_available = true;
            abi::RESULT_OK
        });
        assert!(reports.is_some());
    }

    #[test]
    fn a_barred_picture_is_its_part_of_the_back_buffer() {
        // 2560x1440 shown on 3440x1440: 1905.1 wide, centred.
        let w = 2560.0 * (2560.0 / 1440.0) / (3440.0 / 1440.0);
        let v = D3D12_VIEWPORT { TopLeftX: (2560.0 - w) / 2.0, TopLeftY: 0.0, Width: w, Height: 1440.0, MinDepth: 0.0, MaxDepth: 1.0 };
        let e = picture_extent(&v);
        assert_eq!((e.top, e.height), (0, 1440));
        assert!(e.width == 1905 || e.width == 1906, "{e:?}");
        assert!(e.left.abs_diff(2560 - e.left - e.width) <= 1, "{e:?}");
        // 2560x1440 shown on 1920x1200: 1296 high, 72 rows of bar above and below.
        let v = D3D12_VIEWPORT { TopLeftX: 0.0, TopLeftY: 72.0, Width: 2560.0, Height: 1296.0, MinDepth: 0.0, MaxDepth: 1.0 };
        assert_eq!(picture_extent(&v), abi::Extent { top: 72, left: 0, width: 2560, height: 1296 });
        // No bars (a matching aspect, or LARP_STRETCH=1): the whole buffer, not an empty extent.
        assert_eq!(picture_in(None, [2560, 1440]), abi::Extent::sized([2560, 1440]));
        assert_eq!(picture_in(Some(v), [2560, 1440]), picture_extent(&v));
        // A viewport over all of it: the whole buffer too.
        let whole = D3D12_VIEWPORT { TopLeftX: 0.0, TopLeftY: 0.0, Width: 2560.0, Height: 1440.0, MinDepth: 0.0, MaxDepth: 1.0 };
        assert_eq!(picture_extent(&whole), abi::Extent::sized([2560, 1440]));
    }

    #[test]
    fn backend_variable_asks_streamline_only_by_its_names() {
        let asks = |v: &str| asks_streamline(Some(std::ffi::OsStr::new(v)));
        assert!(asks("streamline"));
        assert!(asks("sl"));
        assert!(asks("SL"));
        assert!(asks(" Streamline\r"));
        assert!(!asks_streamline(None), "unset");
        for v in ["ngx", "NGX", "", "streamlin", "1"] {
            assert!(!asks(v), "{v:?}");
        }
    }

    #[test]
    fn streamline_log_zero_is_off_even_with_cmds_trailing_space() {
        let folder = |v: &str| log_folder(Some(std::ffi::OsStr::new(v)));
        assert_eq!(log_folder(None), None, "unset");
        for value in ["", "0", "0 ", " 0", "0\t", " 0\r\n"] {
            assert_eq!(folder(value), None, "{value:?} should switch the log off");
        }
        assert_eq!(folder(r"C:\logs"), Some(PathBuf::from(r"C:\logs")));
        // Only the sentinel compare trims: a folder value is used as written.
        assert_eq!(folder(r"C:\logs "), Some(PathBuf::from(r"C:\logs ")));
        assert_eq!(folder("0logs"), Some(PathBuf::from("0logs")));
    }

    /// #4478: MFG Unlocker's own start failed on an RTX 3070; Streamline
    /// took the options and every present showed the title's frame alone.
    #[test]
    fn a_generator_that_never_shows_a_frame_is_said_once_and_not_with_optiscaler() {
        let mut quiet = 0;
        let mut said = 0;
        for _ in 0..QUIET_PRESENTS * 3 {
            let (next, say) = quiet_step(quiet, 1);
            quiet = next;
            said += u32::from(say);
        }
        assert_eq!(said, 1, "said once");
        assert!(refused(quiet, false));
        assert!(!refused(quiet, true), "OptiScaler's frames are not in DLSS-G's count");
        assert!(!refused(QUIET_PRESENTS - 1, false));
        // DLSS-G says 0 before its first present: counted like 1.
        assert_eq!(quiet_step(5, 0), (6, false));
        // A generated frame shown starts the count anew, and it is said again later.
        assert_eq!(quiet_step(quiet, 3), (0, false));
        assert_eq!(quiet_step(QUIET_PRESENTS - 1, 1), (QUIET_PRESENTS, true));
        assert_eq!(quiet_step(u32::MAX, 1), (u32::MAX, false));
    }

    #[test]
    fn a_stall_asks_for_a_restart_only_in_front_and_three_times_at_most() {
        let mut state = State { on: true, generated: 1, ..State::default() };
        let asked = |state: &mut State, presents: u32, status, shown, counts| {
            (0..presents).filter(|_| state.watch(status, shown, counts)).count()
        };
        // Behind other windows, with OptiScaler, or with a status of its own: no stall.
        assert_eq!(asked(&mut state, STALLED_PRESENTS * 5, 0, 1, false), 0);
        assert_eq!(asked(&mut state, STALLED_PRESENTS * 5, 2, 1, true), 0);
        // The presents must follow one another.
        assert_eq!(asked(&mut state, STALLED_PRESENTS - 1, 0, 1, true), 0);
        assert_eq!(asked(&mut state, 1, 0, 1, false), 0);
        assert_eq!(asked(&mut state, STALLED_PRESENTS - 1, 0, 1, true), 0);
        assert!(!state.restart);
        assert_eq!(asked(&mut state, 1, 0, 1, true), 1);
        assert!(state.restart);
        assert_eq!(asked(&mut state, STALLED_PRESENTS * 10, 0, 1, true), 2);
        // A generated frame gives the three back.
        assert_eq!(asked(&mut state, 1, 0, 2, false), 0);
        assert_eq!(asked(&mut state, STALLED_PRESENTS * 10, 0, 1, true), 3);
        state.on = false;
        state.restarts = 0;
        assert_eq!(asked(&mut state, STALLED_PRESENTS * 5, 0, 1, true), 0);
    }

    #[test]
    fn a_restart_is_one_present_with_the_resources_released() {
        use std::cell::{Cell, RefCell};
        thread_local! {
            static CALLS: RefCell<Vec<(u32, u32)>> = const { RefCell::new(Vec::new()) };
            static ANSWER: Cell<i32> = const { Cell::new(abi::RESULT_OK) };
        }
        unsafe extern "C" fn set(_: *const abi::ViewportHandle, options: *const abi::DlssgOptions) -> i32 {
            // SAFETY: `switch` passes filled options.
            let options = unsafe { &*options };
            CALLS.with_borrow_mut(|calls| calls.push((options.mode, options.flags)));
            ANSWER.get()
        }
        const KEEP: u32 = abi::DLSSG_RETAIN_RESOURCES_WHEN_OFF;
        let functions = Functions { dlssg_set_options: Some(set), ..Functions::default() };
        let present = |state: &mut State, tagged, wanted, answer| {
            ANSWER.set(answer);
            switch(&functions, state, tagged, wanted, [1920, 1080]);
            CALLS.take()
        };
        let mut state = State { native_most: 1, most: 1, ..State::default() };
        assert_eq!(present(&mut state, true, 1, abi::RESULT_OK), [(abi::DLSSG_ON, KEEP)]);

        // Off at one present, on at the next, then nothing more to say.
        state.restart = true;
        assert_eq!(present(&mut state, true, 1, abi::RESULT_OK), [(abi::DLSSG_OFF, 0)]);
        assert!(!state.on);
        assert_eq!(present(&mut state, true, 1, abi::RESULT_OK), [(abi::DLSSG_ON, KEEP)]);
        assert!(state.on);
        assert!(present(&mut state, true, 1, abi::RESULT_OK).is_empty());

        // Refused: said once, not at every present; the watch may ask again.
        state.restart = true;
        assert_eq!(present(&mut state, true, 1, -1), [(abi::DLSSG_OFF, 0)]);
        assert!(state.on);
        assert!(present(&mut state, true, 1, -1).is_empty());

        // A frame without inputs releases them too, and no second off follows.
        state.restart = true;
        assert_eq!(present(&mut state, false, 1, abi::RESULT_OK), [(abi::DLSSG_OFF, 0)]);
        assert!(present(&mut state, false, 1, abi::RESULT_OK).is_empty());
        assert_eq!(present(&mut state, true, 1, abi::RESULT_OK), [(abi::DLSSG_ON, KEEP)]);

        // Off by the setting keeps the resources and gives the restarts back.
        state.restarts = MOST_RESTARTS;
        assert_eq!(present(&mut state, false, 0, abi::RESULT_OK), [(abi::DLSSG_OFF, KEEP)]);
        assert_eq!(state.restarts, 0);
    }

    #[test]
    fn history_starts_anew_after_a_gap() {
        let sizes = Some([[1280, 720], [960, 540], [1920, 1080]]);
        let start = std::time::Instant::now();
        let mut state = State { previous_sizes: sizes, ..State::default() };
        assert_eq!(state.take_previous(start), sizes);
        assert_eq!(state.take_previous(start), None, "taken");
        state.previous_sizes = sizes;
        assert_eq!(state.take_previous(start + HISTORY_GAP), sizes);
        state.previous_sizes = sizes;
        assert_eq!(state.take_previous(start + HISTORY_GAP * 3), None);
    }

    #[test]
    fn plugin_search_paths_includes_distinct_dlss_folder_second() {
        let sl = Path::new(r"C:\Larp\bin\streamline");
        let dlss = Path::new(r"C:\Larp\bin\dlss");
        let paths = plugin_search_paths(sl, Some(dlss));
        assert_eq!(paths.len(), 2);
        assert!(same_path(&paths[0], sl));
        assert!(same_path(&paths[1], dlss));
    }

    #[test]
    fn plugin_search_paths_deduplicates_same_folder_and_omits_none() {
        let sl = Path::new(r"C:\Larp\bin\streamline");
        let sl_variant = Path::new(r"c:/larp/bin/streamline/");
        assert_eq!(plugin_search_paths(sl, Some(sl_variant)).len(), 1);
        assert_eq!(plugin_search_paths(sl, None).len(), 1);
    }

    #[test]
    fn extra_generated_counts_only_frames_beyond_title_present() {
        assert_eq!(extra_generated(0), 0);
        assert_eq!(extra_generated(1), 0);
        assert_eq!(extra_generated(2), 1);
        assert_eq!(extra_generated(3), 2);
        assert_eq!(extra_generated(4), 3);
        assert_eq!(shown_per_frame(), 1);
    }

    #[test]
    fn shown_per_frame_resets_after_failed_after_present_query() {
        let fg_per = AtomicU32::new(1);
        assert_eq!(shown_per_frame_from(true, &fg_per), 1);

        assert_eq!(apply_after_present_state(&fg_per, Some(3)), 2);
        assert_eq!(fg_per.load(Relaxed), 3);
        assert_eq!(shown_per_frame_from(true, &fg_per), 3);
        assert_eq!(shown_per_frame_from(false, &fg_per), 1);

        assert_eq!(apply_after_present_state(&fg_per, None), 0);
        assert_eq!(fg_per.load(Relaxed), 1);
        assert_eq!(shown_per_frame_from(true, &fg_per), 1);
    }

    #[test]
    fn kept_limit_scales_with_swapchain_buffers_and_saturates() {
        assert_eq!(kept_limit(0), 2);
        assert_eq!(kept_limit(2), 4);
        assert_eq!(kept_limit(4), 6);
        assert_eq!(kept_limit(u32::MAX), (u32::MAX as usize).saturating_add(2));
    }

    #[test]
    fn suppresses_only_wine_rsync_dynamic_mfg_noise() {
        assert!(is_wine_rsync_mfg_noise(
            "[20-14-47][streamline][error][tid:612][3s:687ms:391us]rsync.cpp:660[setDynamicMFGParams] RSYNC: setDynamicMFGParams failed with status 1"
        ));
        assert!(!is_wine_rsync_mfg_noise(
            "generic.cpp:1408[setReflexSyncFG] NvAPI_D3D_SetReflexSync(...) failed error -3"
        ));
        assert!(!is_wine_rsync_mfg_noise(
            "sl.dlss_g: DLSS Frame Generation present failed"
        ));
    }

    /// A removed device's fence reads all bits set: that is no value reached,
    /// or a wait for it would let go of what the card may still read.
    #[test]
    fn a_removed_devices_fence_reaches_nothing() {
        assert!(fence_device_removed(u64::MAX));
        assert!(!fence_device_removed(u64::MAX - 1));
        for target in [0, 1, 7, u64::MAX - 1, u64::MAX] {
            assert!(!fence_reached(u64::MAX, target), "target {target}");
        }
        // Positive controls: a live fence reaches what it passed.
        assert!(fence_reached(7, 7));
        assert!(fence_reached(8, 7));
        assert!(!fence_reached(6, 7));
        assert!(fence_reached(u64::MAX - 1, u64::MAX - 1));
        assert!(fence_reached(0, 0));
    }

    /// A removed device's fence is named as such, never "reached", whatever
    /// the target; a target of 0 means no signal was queued; a live fence is
    /// reached at or past a positive target.
    #[test]
    fn fence_progress_tells_removed_reached_and_behind_apart() {
        for target in [0, 7, u64::MAX] {
            assert_eq!(fence_progress(u64::MAX, target), "device removed", "target {target}");
        }
        assert_eq!(fence_progress(0, 0), "none");
        assert_eq!(fence_progress(7, 0), "none");
        assert_eq!(fence_progress(7, 7), "reached");
        assert_eq!(fence_progress(8, 7), "reached");
        assert_eq!(fence_progress(6, 7), "not reached");
        assert_eq!(fence_progress(u64::MAX - 1, u64::MAX), "not reached");
    }

    #[test]
    fn retired_objects_go_once_the_fence_passes_their_present() {
        let mut sync: PresentSync<&str> = PresentSync::new();
        sync.signalled(0, 1);
        sync.signalled(1, 2);
        assert_eq!((sync.signalled, sync.back_buffers[0], sync.back_buffers[1], sync.back_buffers[2]), (2, 1, 2, 0));
        sync.retired.push((2, "second present's copies"));
        sync.retired.push((1, "first present's copies"));
        assert!(sync.take_reached(0).is_empty(), "nothing reached yet");
        assert_eq!(sync.take_reached(1), vec!["first present's copies"]);
        assert!(sync.take_reached(u64::MAX).is_empty(), "a removed device reaches nothing");
        assert_eq!(sync.take_reached(2), vec!["second present's copies"]);
        assert!(sync.retired.is_empty());
        // A back buffer index past the most is not tracked (and no panic).
        sync.signalled(MOST_BUFFERS as usize, 3);
        assert_eq!(sync.signalled, 3);
    }

    #[test]
    fn a_drain_that_did_not_reach_everything_lets_nothing_go() {
        for outcome in [Drained::TimedOut, Drained::DeviceRemoved, Drained::Failed] {
            let mut sync: PresentSync<&str> = PresentSync::new();
            sync.signalled(2, 1);
            sync.retired.push((1, "due"));
            assert!(after_drain(&mut sync, outcome, 1, 0).is_empty(), "{outcome:?}");
            assert_eq!(sync.retired.len(), 1, "{outcome:?}: kept");
        }
        // Positive control: a drain that reached its target lets go of what
        // was due by then, and only that.
        let mut sync: PresentSync<&str> = PresentSync::new();
        sync.signalled(2, 1);
        sync.retired.push((1, "due"));
        sync.retired.push((2, "signalled after the drain began"));
        assert_eq!(after_drain(&mut sync, Drained::Reached, 1, 1), vec!["due"]);
        assert_eq!(sync.retired.len(), 1);
    }

    /// A timed-out or failed drain latches at `(target, completed)` so later
    /// frames return immediately without waiting another 30 s or keeping
    /// another event handle until the fence advances, reaches target, or the
    /// device is removed.
    #[test]
    fn a_stuck_drain_latches_until_the_fence_or_device_state_changes() {
        let mut sync: PresentSync<&str> = PresentSync::new();
        sync.signalled(0, 5);
        sync.retired.push((5, "in flight"));

        // First call needs a real wait.
        assert_eq!(sync.drain_preflight(5, 3, false), None);
        // Timeout at completed=3 latches and keeps retained objects.
        assert!(after_drain(&mut sync, Drained::TimedOut, 5, 3).is_empty());
        assert_eq!(sync.retired.len(), 1);

        // Unchanged fence on a live device returns TimedOut immediately (no re-wait).
        assert_eq!(sync.drain_preflight(5, 3, false), Some(Drained::TimedOut));
        assert_eq!(sync.retired.len(), 1);

        // Device removal still takes precedence even while latched.
        assert_eq!(sync.drain_preflight(5, 3, true), Some(Drained::DeviceRemoved));
        assert_eq!(sync.drain_preflight(5, u64::MAX, false), Some(Drained::DeviceRemoved));

        // Fence progress clears the latch so the wait can retry cleanly.
        assert_eq!(sync.drain_preflight(5, 4, false), None);
        assert_eq!(sync.stuck_drain, None);

        // Re-latch on a WaitFailed and verify reaching target clears it and releases objects.
        assert!(after_drain(&mut sync, Drained::Failed, 5, 4).is_empty());
        assert_eq!(sync.drain_preflight(5, 4, false), Some(Drained::TimedOut));
        assert_eq!(sync.drain_preflight(5, 5, false), Some(Drained::Reached));
        assert_eq!(after_drain(&mut sync, Drained::Reached, 5, 5), vec!["in flight"]);
        assert!(sync.retired.is_empty());
        assert_eq!(sync.stuck_drain, None);
    }
}
