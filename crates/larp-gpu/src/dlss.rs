//! NVIDIA DLSS or AMD FSR in place of the title's FidelityFX upscaler
//! (on by default; `LARP_UPSCALER=off` leaves the title as it is).
//!
//! The title calls FidelityFX through four imports of
//! `amd_fidelityfx_loader_xbox.dll`; `apps/larp` puts [`create_context`],
//! [`destroy_context`], [`query`] and [`dispatch`] in their slots, so the
//! console's FidelityFX code never runs. The descriptions are FidelityFX's
//! public API (`ffx_api.h`, `ffx_upscale.h`): a context is an object of
//! ours, made for DLSS or for FSR ([`crate::fsr`]) as the upscaler taken
//! when the title makes it. On a DLSS context the jitter queries are
//! answered as FSR answers them, and a dispatch is a DLSS evaluation
//! recorded into the title's host list where the dispatch stands; on an
//! FSR context both are AMD's runtime's. The title picks the FidelityFX path
//! only on a Series S; `apps/larp` detours its pick, after [`prepare`]
//! or [`crate::fsr::prepare`] said one of the two is ready.
//!
//! DittoSR ([`DITTO`]) is a third answer, on the FSR path with its own
//! FidelityFX runtime ([`crate::ffx::Library::Ditto`]).
//!
//! Which upscaler answers (the title's own, DLSS or FSR), and at what part
//! of the output size the title renders for DLSS or FSR, is asked for at any
//! time ([`ask_upscaler`], [`ask_scale`]: the layer's settings) and taken up
//! where the title takes up its own
//! settings: at its start and at its frame reset, which makes the
//! render-size targets, the upscaler and its context again from sizes it
//! asks for anew: every reset
//! destroys the title's FidelityFX context and makes it again (its callback
//! 18, "FidelityFX upscaler (FSR)"), so a change between DLSS and FSR is
//! a context of the other kind. The reset's
//! callback that sets those sizes is detoured ([`resetting`]) and what is
//! asked is taken there, so every size the reset reads is the new one and
//! none read before it is; outside a reset the title is answered as it was
//! at the last. A change asks the title for the reset by the request its
//! own settings raise, on the title's render thread as it begins a frame
//! ([`render_frame_begins`]). The thread matters: the render thread tests
//! the request twice at a frame's end, before and after it lets the update
//! thread go on. A reset found at the first test runs while the update
//! thread waits; one found only at the second runs while the update thread
//! builds the next frame, which is then recorded with pointers the reset
//! freed (the cascade shadows' shader instance, for one). Raised on the
//! render thread at its frame's begin, the request is there at the first test.
//!
//! NGX is called by function pointer from the driver's core library
//! (`_nvngx.dll`), not linked: nothing of NVIDIA's is part of this program.
//! Its parameter maps are a C++ interface, called through its table of
//! virtual functions, whose layout is checked at start ([`Layout`]).

use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::sync::{Arc, Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::ID3D12Resource;
use windows::core::Interface;

use crate::object::This;

/// The title's upscaler is answered by DLSS or FSR where the host has one
/// (checked when the title loads; with neither, the title keeps its own).
/// `LARP_UPSCALER=off` (or `0`, its number) leaves the title's own, unhooked.
pub fn wanted() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| wanted_for(std::env::var("LARP_UPSCALER").ok().as_deref()))
}

/// [`wanted`] for the variable's value: every value but `off` or `0`, the
/// settings' off by its text or its number (`larp_hle::settings`).
fn wanted_for(value: Option<&str>) -> bool {
    value.is_none_or(|v| {
        let v = v.trim();
        !(v.eq_ignore_ascii_case("off") || v == "0")
    })
}

#[cfg(test)]
mod wanted_tests {
    use super::wanted_for;

    #[test]
    fn upscaler_off_by_text_or_number_is_unhooked() {
        assert!(wanted_for(None));
        for off in ["off", " OFF ", "0", " 0 "] {
            assert!(!wanted_for(Some(off)), "{off:?}");
        }
        for on in ["dlss", "fsr", "dittosr", "1", "2", "3", ""] {
            assert!(wanted_for(Some(on)), "{on:?}");
        }
    }
}

/// The upscalers: the title's own (TAA2), DLSS, FSR.
pub const OWN: u32 = 0;
pub const DLSS: u32 = 1;
pub const FSR: u32 = 2;
pub const DITTO: u32 = 3;
/// Asked for: the default ([`ask_upscaler`]).
const DEFAULT: u32 = u32::MAX;

/// What is asked for: the upscaler, and the render size as a part of the
/// output size (an `f32`'s bits).
static ASKED_UPSCALER: AtomicU32 = AtomicU32::new(DEFAULT);
static ASKED_SCALE: AtomicU32 = AtomicU32::new(0x3F00_0000);

/// What the title is answered with: the scale's bits, the upscaler above
/// them ([`UPSCALER_SHIFT`]); nothing until the title first asks.
static TAKEN: AtomicU64 = AtomicU64::new(NOT_TAKEN);
const NOT_TAKEN: u64 = u64::MAX;
const UPSCALER_SHIFT: u32 = 32;

/// Why DLSS and FSR, by their number less one, cannot answer in this run.
static MISSING: [OnceLock<String>; 3] = [const { OnceLock::new() }; 3];

/// The title's request for its frame reset (`g_frame_reset_request`, a
/// byte), as an address; 0 where the reset is not hooked, and what is asked
/// later than the start is then for the next start.
static RESET_REQUEST: AtomicUsize = AtomicUsize::new(0);

/// The title's render thread tells its frames' begins
/// ([`render_frame_begins`]); without them the request is not raised.
static RENDER_THREAD: AtomicBool = AtomicBool::new(false);

/// Why neither DLSS nor FSR answers in this run, where neither can.
static NOT_USED: OnceLock<String> = OnceLock::new();

/// Whether `upscaler` can answer in this run.
fn ready(upscaler: u32) -> bool {
    match upscaler {
        DLSS => NGX.get().is_some(),
        FSR => crate::fsr::ready(crate::ffx::Library::Amd),
        DITTO => crate::fsr::ready(crate::ffx::Library::Ditto),
        _ => true,
    }
}

fn name(upscaler: u32) -> &'static str {
    match upscaler {
        DLSS => "DLSS",
        FSR => "FSR",
        DITTO => "DittoSR",
        _ => "the title's own",
    }
}

/// The upscaler of what is asked or taken.
fn upscaler_of(taken: u64) -> u32 {
    (taken >> UPSCALER_SHIFT) as u32
}

/// The upscaler asked for, as it can answer: the default is DLSS where it
/// is ready, else FSR where it is, else the title's own; one asked that is
/// not ready leaves the title's own ([`status`] says why).
fn asked_upscaler() -> u32 {
    match ASKED_UPSCALER.load(Relaxed) {
        DEFAULT => [DLSS, FSR].into_iter().find(|&u| ready(u)).unwrap_or(OWN),
        u if ready(u) => u,
        _ => OWN,
    }
}

fn asked_for() -> u64 {
    u64::from(ASKED_SCALE.load(Relaxed)) | u64::from(asked_upscaler()) << UPSCALER_SHIFT
}

/// Asks for an upscaler: [`OWN`], [`DLSS`] or [`FSR`]; `None` (or any other
/// number) for the default. From any thread, taken at the title's frame
/// reset (module comment).
pub fn ask_upscaler(which: Option<u32>) {
    let which = which.filter(|w| matches!(*w, OWN | DLSS | FSR | DITTO)).unwrap_or(DEFAULT);
    ASKED_UPSCALER.store(which, Relaxed);
}

/// `upscaler` ([`DLSS`] or [`FSR`]) cannot answer in this run: why, for
/// [`status`].
pub fn missing(upscaler: u32, why: &str) {
    if let Some(slot) = upscaler.checked_sub(1).and_then(|i| MISSING.get(i as usize)) {
        let _ = slot.set(why.to_owned());
    }
}

/// Why `upscaler` cannot answer in this run, where [`missing`] was told.
pub(crate) fn why_missing(upscaler: u32) -> Option<&'static str> {
    MISSING.get(upscaler.checked_sub(1)? as usize)?.get().map(String::as_str)
}

/// Asks for a render size of `scale` of the output size (to the title's
/// grid: [`render_size`]); from any thread, taken at the title's frame
/// reset.
pub fn ask_scale(scale: f64) {
    ASKED_SCALE.store((scale as f32).to_bits(), Relaxed);
}

/// The title's frame reset is hooked ([`resetting`] is called from it) and
/// its request is the byte at `request`.
pub fn reset_hooked(request: usize) {
    RESET_REQUEST.store(request, Relaxed);
}

/// The begin of the render thread's frames is hooked
/// ([`render_frame_begins`] is called from it).
pub fn render_thread_hooked() {
    RENDER_THREAD.store(true, Relaxed);
}

/// Neither DLSS nor FSR can answer in this run: why, for [`status`].
pub fn not_used(why: &str) {
    let _ = NOT_USED.set(why.to_owned());
}

/// What is asked for is taken while the title runs.
pub fn live() -> bool {
    NOT_USED.get().is_none() && RESET_REQUEST.load(Relaxed) != 0 && RENDER_THREAD.load(Relaxed)
}

/// For the settings menu: how the upscaler stands against what was asked
/// for: which answers (and FSR's version), why one asked is not there, or
/// when what is asked is taken; empty with nothing to say.
pub fn status() -> String {
    if let Some(why) = NOT_USED.get() {
        return larp_core::i18n::format("status.not_there", &[why]);
    }
    let mut said = Vec::new();
    let asked = ASKED_UPSCALER.load(Relaxed);
    if matches!(asked, DLSS | FSR | DITTO) && !ready(asked) {
        let why = MISSING[asked as usize - 1]
            .get()
            .map(String::as_str)
            .unwrap_or_else(|| larp_core::i18n::text("status.not_readied"));
        said.push(larp_core::i18n::format("status.upscaler_missing", &[&name(asked), &why]));
    }
    match TAKEN.load(Relaxed) {
        taken if taken != NOT_TAKEN && taken != asked_for() => {
            let key = if live() { "status.waits_frame_reset" } else { "status.taken_next_start" };
            said.push(larp_core::i18n::text(key).to_owned());
        }
        taken => match upscaler_of(if taken == NOT_TAKEN { asked_for() } else { taken }) {
            DLSS => said.push(larp_core::i18n::text("status.dlss_answers").to_owned()),
            DITTO => said.push(match crate::fsr::version(crate::ffx::Library::Ditto) {
                Some(v) => larp_core::i18n::format("status.ditto_version_answers", &[&v]),
                None => larp_core::i18n::text("status.ditto_answers").to_owned(),
            }),
            FSR => said.push(match crate::fsr::version(crate::ffx::Library::Amd) {
                Some(v) => larp_core::i18n::format("status.fsr_version_answers", &[&v]),
                None => larp_core::i18n::text("status.fsr_answers").to_owned(),
            }),
            _ => {}
        },
    }
    said.join(" ")
}

/// What the title is answered with: at its first question what is asked,
/// from then on what its last frame reset took ([`resetting`]).
fn taken() -> u64 {
    let asked = asked_for();
    match TAKEN.compare_exchange(NOT_TAKEN, asked, Relaxed, Relaxed) {
        Ok(_) => asked,
        Err(taken) => taken,
    }
}

/// The title's render thread begins a frame: while what is asked is not
/// what the title was answered with, its request for the frame reset is
/// raised, here and on this thread so that the frame's end finds it at its
/// first test (module comment), and at every frame until the reset has
/// taken it.
pub fn render_frame_begins() {
    let request = RESET_REQUEST.load(Relaxed);
    let taken = TAKEN.load(Relaxed);
    let scale_waits = own_scale_waits(upscaler_of(taken), OWN_SCALE.load(Relaxed), OWN_TAKEN.load(Relaxed));
    if request != 0 && taken != NOT_TAKEN && (taken != asked_for() || scale_waits) {
        // SAFETY: the title's global in its mapped image, a byte its own
        // code sets to 1 (`frame_reset_request`) and reads on its update
        // and render threads.
        unsafe { (request as *mut u8).write_volatile(1) };
    }
}

/// The upscaler that answers as the title was last told, or as asked
/// before it was told anything (for the settings menu): [`OWN`], [`DLSS`]
/// or [`FSR`].
pub(crate) fn upscaler() -> u32 {
    upscaler_of(match TAKEN.load(Relaxed) {
        NOT_TAKEN => asked_for(),
        taken => taken,
    })
}

/// DLSS or FSR answers as the title was last told, or as asked before it
/// was told anything (for the settings menu).
pub(crate) fn on() -> bool {
    upscaler() != OWN
}

/// The title's frame reset is about to set its output and render size, the
/// first thing it makes again: what is asked is taken from here on.
pub fn resetting() {
    crate::slotfree::frame_reset();
    OWN_TAKEN.store(OWN_SCALE.load(Relaxed), Relaxed);
    let asked = asked_for();
    let was = TAKEN.swap(asked, Relaxed);
    if was != asked {
        tracing::info!(
            upscaler = name(upscaler_of(asked)),
            scale = f32::from_bits(asked as u32),
            "upscaler: the settings' choice taken at the title's frame reset"
        );
    }
}

/// DLSS or FSR answers in place of the title's own upscaler (for the
/// detour of its pick): the layer answers the title's FidelityFX path.
pub fn answers() -> bool {
    wanted() && NOT_USED.get().is_none() && upscaler_of(taken()) != OWN
}

/// The render size on the path DLSS or FSR answers for an output of `width` x
/// `height`: the scale taken of it ([`larp_core::upscale::lit_scale`]).
pub fn render_size(width: i32, height: i32) -> (i32, i32) {
    let asked = f64::from(f32::from_bits(taken() as u32));
    let scale = larp_core::upscale::lit_scale(width, height, asked);
    let size = larp_core::upscale::scaled_size(width, height, scale);
    if scale < asked {
        static SAID: AtomicBool = AtomicBool::new(false);
        if !SAID.swap(true, Relaxed) {
            tracing::info!(
                asked,
                scale,
                output = format_args!("{width}x{height}"),
                render = format_args!("{}x{}", size.0, size.1),
                "upscaler: the render size is held to 4096 pixels a side, the most the title's tiled lighting reaches \
                 (said once)"
            );
        }
    }
    size
}

/// The title's render scale as the settings set it, for its own temporal
/// upscaler (TAA2): the numerator in the high half, the denominator in the
/// low; 0 while the settings leave it at the title's, which is two thirds
/// of the output whatever the scale says.
static OWN_SCALE: AtomicU64 = AtomicU64::new(0);
/// [`OWN_SCALE`] as the title's last frame reset took it.
static OWN_TAKEN: AtomicU64 = AtomicU64::new(0);

/// Whether the title's own upscaler, answering, still has its sizes from
/// another render scale than the settings ask: its frame reset is then
/// asked for ([`render_frame_begins`]). The title's settings manager asks
/// for one only when the value in its block changes, and the console
/// default leaves the block as it was (1/1 to the console default changes
/// nothing there).
fn own_scale_waits(upscaler: u32, scale: u64, taken: u64) -> bool {
    upscaler == OWN && scale != taken
}

/// Asks for a render size of `numerator / denominator` of the output size
/// on the title's own upscaler, or (`None`) for the title's own two thirds.
/// From any thread, taken at the title's next frame reset.
pub fn ask_own_scale(ratio: Option<(u32, u32)>) {
    let packed = match ratio {
        Some((n, d)) if n > 0 && d > 0 && n <= d => u64::from(n) << 32 | u64::from(d),
        _ => 0,
    };
    OWN_SCALE.store(packed, Relaxed);
}

/// The render size and the size it resolves to for an output of `width` x
/// `height` on the title's own upscaler, if the settings set its render
/// scale: each render side the output's times the scale as the title works
/// it out (`numerator * side / denominator`, rounding down), resolved to
/// the whole output as FidelityFX's is.
pub fn own_sizes(width: i32, height: i32) -> Option<((i32, i32), (i32, i32))> {
    own_sizes_at(OWN_SCALE.load(Relaxed), width, height)
}

fn own_sizes_at(packed: u64, width: i32, height: i32) -> Option<((i32, i32), (i32, i32))> {
    if packed == 0 || width <= 0 || height <= 0 {
        return None;
    }
    let (n, d) = (i64::from((packed >> 32) as u32), i64::from(packed as u32));
    let side = |output: i32| ((n * i64::from(output)) / d).clamp(1, i64::from(output)) as i32;
    Some(((side(width), side(height)), (width, height)))
}

#[cfg(test)]
mod own_scale_tests {
    use super::{DLSS, OWN, own_scale_waits, own_sizes_at};

    #[test]
    fn a_scale_change_the_block_does_not_show_still_resets_the_frame() {
        // 1/1 to the console default: the title's block holds 1/1 both ways.
        assert!(own_scale_waits(OWN, 0, packed(1, 1)));
        assert!(own_scale_waits(OWN, packed(1, 1), 0));
        assert!(!own_scale_waits(OWN, packed(1, 1), packed(1, 1)));
        // DLSS or FSR answering: the own upscaler's scale is not used.
        assert!(!own_scale_waits(DLSS, packed(1, 1), 0));
    }

    fn packed(n: u64, d: u64) -> u64 {
        n << 32 | d
    }

    #[test]
    fn the_titles_own_two_thirds_is_kept_while_nothing_is_set() {
        assert_eq!(own_sizes_at(0, 2560, 1440), None);
    }

    #[test]
    fn one_to_one_renders_the_whole_output() {
        assert_eq!(own_sizes_at(packed(1, 1), 2560, 1440), Some(((2560, 1440), (2560, 1440))));
    }

    #[test]
    fn a_part_is_of_the_output_not_of_two_thirds_of_it() {
        // 2/3 of 1440p, not 2/3 of the title's 1706x960.
        assert_eq!(own_sizes_at(packed(2, 3), 2560, 1440), Some(((1706, 960), (2560, 1440))));
        assert_eq!(own_sizes_at(packed(1, 2), 2560, 1440), Some(((1280, 720), (2560, 1440))));
        assert_eq!(own_sizes_at(packed(29, 30), 3840, 2160), Some(((3712, 2088), (3840, 2160))));
    }

    #[test]
    fn no_output_size_is_left_to_the_title() {
        assert_eq!(own_sizes_at(packed(1, 1), 0, 1440), None);
    }
}

// FidelityFX API constants (`ffx_api.h`, `ffx_upscale.h`).
const FFX_OK: u32 = 0;
const FFX_ERROR: u32 = 1;
const FFX_UNKNOWN_DESCTYPE: u32 = 2;
const FFX_PARAMETER: u32 = 6;
const CREATE_UPSCALE: u64 = 0x0001_0000;
const DISPATCH_UPSCALE: u64 = 0x0001_0001;
const QUERY_PHASE_COUNT: u64 = 0x0001_0004;
const QUERY_JITTER_OFFSET: u64 = 0x0001_0005;
const QUERY_GPU_MEMORY: u64 = 0x0001_0008;
/// `FFX_UPSCALE_ENABLE_*` create flags.
const FFX_HDR: u32 = 1 << 0;
const FFX_DISPLAY_RESOLUTION_MV: u32 = 1 << 1;
const FFX_MV_JITTERED: u32 = 1 << 2;
const FFX_DEPTH_INVERTED: u32 = 1 << 3;
const FFX_AUTO_EXPOSURE: u32 = 1 << 5;

// NGX constants (`nvsdk_ngx_defs.h`).
const NGX_VERSION_API: u32 = 0x15;
const NGX_ENGINE_CUSTOM: i32 = 0;
const NGX_FEATURE_SUPER_SAMPLING: i32 = 1;
const DLSS_IS_HDR: i32 = 1 << 0;
const DLSS_MV_LOW_RES: i32 = 1 << 1;
const DLSS_MV_JITTERED: i32 = 1 << 2;
const DLSS_DEPTH_INVERTED: i32 = 1 << 3;
const DLSS_AUTO_EXPOSURE: i32 = 1 << 6;
/// `NVSDK_NGX_DLSS_Hint_Render_Preset_K`: the first transformer model, asked
/// by default at every mode on RTX 20/30, whose tensor cores have no FP8
/// math, and elsewhere at DLAA, Ultra Quality, Quality and Balanced
/// ([`default_preset`]).
const PRESET_K: u32 = 11;
/// `NVSDK_NGX_DLSS_Hint_Render_Preset_L`: the transformer model for Ultra
/// Performance, asked by default there on every adapter but RTX 20/30.
const PRESET_L: u32 = 12;
/// `NVSDK_NGX_DLSS_Hint_Render_Preset_M`: the transformer model for
/// Performance, asked by default there on every adapter but RTX 20/30.
const PRESET_M: u32 = 13;
/// `NVSDK_NGX_PerfQuality_Value`: the mode a feature is made for.
const PQ_MAX_PERF: i32 = 0;
const PQ_BALANCED: i32 = 1;
const PQ_MAX_QUALITY: i32 = 2;
const PQ_ULTRA_PERFORMANCE: i32 = 3;
const PQ_ULTRA_QUALITY: i32 = 4;
const PQ_DLAA: i32 = 5;

/// `NVSDK_NGX_SUCCEED`.
pub(crate) fn succeeded(result: u32) -> bool {
    result & 0xFFF0_0000 != 0xBAD0_0000
}

/// What NGX's header says of a failure.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ResultName {
    /// The header's name for it, without the `NVSDK_NGX_Result_` or
    /// `NVSDK_NGX_Result_FAIL_` before it.
    pub name: &'static str,
    /// The header's comment on it, in short.
    pub meaning: &'static str,
}

/// The name and meaning NGX's header gives a failure (`NVSDK_NGX_Result`).
/// None: a success, or a failure the header has no name for.
///
/// From `include/nvsdk_ngx_defs.h` of NVIDIA/DLSS (commit 9981c63), lines
/// 96 to 178; each arm names the line of its value.
pub(crate) fn result_name(result: u32) -> Option<ResultName> {
    let (name, meaning) = match result {
        // Line 102.
        0xBAD0_0000 => ("Fail", "a failure of no named kind"),
        // Line 106.
        0xBAD0_0001 => (
            "FeatureNotSupported",
            "not supported by this system, card or graphics API",
        ),
        // Line 113.
        0xBAD0_0002 => (
            "PlatformError",
            "an error in the graphics API, the operating system or a library NGX uses, such as NvAPI",
        ),
        // Line 118.
        0xBAD0_0003 => (
            "FeatureAlreadyExists",
            "a feature with the same parameters exists already",
        ),
        // Line 121.
        0xBAD0_0004 => ("FeatureNotFound", "no feature of this handle was found"),
        // Line 125.
        0xBAD0_0005 => (
            "InvalidParameter",
            "a parameter had the wrong value or type, or a required one was missing",
        ),
        // Line 130.
        0xBAD0_0006 => (
            "ScratchBufferTooSmall",
            "a scratch buffer was needed, and none or too small a one was given",
        ),
        // Line 134.
        0xBAD0_0007 => ("NotInitialized", "NGX was not initialised"),
        // Line 138.
        0xBAD0_0008 => (
            "UnsupportedInputFormat",
            "an input buffer has a format that is not supported",
        ),
        // Line 143.
        0xBAD0_0009 => (
            "RWFlagMissing",
            "an output buffer does not allow unordered access",
        ),
        // Line 146.
        0xBAD0_000A => ("MissingInput", "a required input was not given"),
        // Line 150.
        0xBAD0_000B => (
            "UnableToInitializeFeature",
            "the feature could not be initialised, likely because its library was not found",
        ),
        // Line 154.
        0xBAD0_000C => ("OutOfDate", "a newer driver or feature library is needed"),
        // Line 158.
        0xBAD0_000D => ("OutOfGPUMemory", "not enough GPU memory"),
        // Line 161.
        0xBAD0_000E => (
            "UnsupportedFormat",
            "a buffer has a format that is not supported",
        ),
        // Line 165.
        0xBAD0_000F => (
            "UnableToWriteToAppDataPath",
            "NGX has no permission to write to its data folder",
        ),
        // Line 169.
        0xBAD0_0010 => (
            "UnsupportedParameter",
            "a parameter or its value is not supported by this version",
        ),
        // Line 173.
        0xBAD0_0011 => (
            "Denied",
            "NVIDIA has restricted the feature for this application",
        ),
        // Line 177.
        0xBAD0_0012 => (
            "NotImplemented",
            "not implemented in this version of NGX, the driver or the feature library",
        ),
        _ => return None,
    };
    Some(ResultName { name, meaning })
}

/// A result code as a message shows it: the number, and where the header
/// names it ([`result_name`]) the name and meaning, as in
/// `0xbad00005 (InvalidParameter: a parameter had the wrong value ...)`.
pub(crate) fn result_text(result: u32) -> String {
    match result_name(result) {
        Some(ResultName { name, meaning }) => format!("{result:#x} ({name}: {meaning})"),
        None => format!("{result:#x}"),
    }
}

/// A feature's `FeatureInitResult` capability parameter as a message shows
/// it: a result code ([`result_text`]) NGX gives as a signed integer, or
/// that NGX gave none.
pub(crate) fn init_result_text(init_result: Option<i32>) -> String {
    init_result.map_or("not given".to_owned(), |result| result_text(result as u32))
}

#[cfg(test)]
mod result_tests {
    use super::{init_result_text, result_name, result_text, succeeded};

    /// Every failure of the header's `NVSDK_NGX_Result`, in its order.
    const NAMES: [(u32, &str); 19] = [
        (0xBAD0_0000, "Fail"),
        (0xBAD0_0001, "FeatureNotSupported"),
        (0xBAD0_0002, "PlatformError"),
        (0xBAD0_0003, "FeatureAlreadyExists"),
        (0xBAD0_0004, "FeatureNotFound"),
        (0xBAD0_0005, "InvalidParameter"),
        (0xBAD0_0006, "ScratchBufferTooSmall"),
        (0xBAD0_0007, "NotInitialized"),
        (0xBAD0_0008, "UnsupportedInputFormat"),
        (0xBAD0_0009, "RWFlagMissing"),
        (0xBAD0_000A, "MissingInput"),
        (0xBAD0_000B, "UnableToInitializeFeature"),
        (0xBAD0_000C, "OutOfDate"),
        (0xBAD0_000D, "OutOfGPUMemory"),
        (0xBAD0_000E, "UnsupportedFormat"),
        (0xBAD0_000F, "UnableToWriteToAppDataPath"),
        (0xBAD0_0010, "UnsupportedParameter"),
        (0xBAD0_0011, "Denied"),
        (0xBAD0_0012, "NotImplemented"),
    ];

    #[test]
    fn every_failure_of_the_header_has_its_name() {
        for (at, (result, name)) in NAMES.into_iter().enumerate() {
            assert_eq!(result, 0xBAD0_0000 + at as u32, "{name}");
            assert!(!succeeded(result), "{name}");
            assert_eq!(
                result_name(result).map(|named| named.name),
                Some(name),
                "{result:#x}"
            );
        }
    }

    #[test]
    fn every_name_has_a_meaning_of_its_own() {
        let meanings: std::collections::BTreeSet<&str> = NAMES
            .iter()
            .filter_map(|&(result, _)| result_name(result))
            .map(|named| named.meaning)
            .collect();
        assert_eq!(meanings.len(), NAMES.len(), "{meanings:?}");
        assert!(meanings.iter().all(|meaning| !meaning.is_empty()));
    }

    #[test]
    fn a_result_the_header_names_is_shown_with_its_name_and_meaning() {
        assert_eq!(
            result_text(0xBAD0_0005),
            "0xbad00005 (InvalidParameter: a parameter had the wrong value or type, or a required one was missing)"
        );
        assert_eq!(
            result_text(0xBAD0_0000),
            "0xbad00000 (Fail: a failure of no named kind)"
        );
        assert!(result_text(0xBAD0_0012).starts_with("0xbad00012 (NotImplemented: "));
    }

    #[test]
    fn a_result_the_header_does_not_name_is_shown_as_its_number() {
        // One past the header's last, a success and a number of another library's.
        for (result, shown) in [
            (0xBAD0_0013, "0xbad00013"),
            (1, "0x1"),
            (0x8007_000E, "0x8007000e"),
        ] {
            assert_eq!(result_name(result), None, "{shown}");
            assert_eq!(result_text(result), shown);
        }
    }

    #[test]
    fn a_feature_init_result_is_shown_as_the_result_code_it_is() {
        // 0xBAD0000B as NGX gives it, in a signed integer.
        let shown = init_result_text(Some(0xBAD0_000B_u32 as i32));
        assert!(
            shown.starts_with("0xbad0000b (UnableToInitializeFeature: "),
            "{shown}"
        );
        assert_eq!(init_result_text(Some(1)), "0x1");
        assert_eq!(init_result_text(None), "not given");
    }
}

// The core's exports (`nvsdk_ngx.h`; `__cdecl`, the Win64 convention).
type InitProjectId = unsafe extern "C" fn(
    project: *const u8,
    engine: i32,
    engine_version: *const u8,
    data_path: *const u16,
    device: *mut c_void,
    version: u32,
    info: *const CommonInfo,
) -> u32;
pub(crate) type GetParams = unsafe extern "C" fn(out: *mut *mut Params) -> u32;
pub(crate) type DestroyParams = unsafe extern "C" fn(params: *mut Params) -> u32;
pub(crate) type CreateFeature =
    unsafe extern "C" fn(list: *mut c_void, feature: i32, params: *mut Params, handle: *mut *mut c_void) -> u32;
pub(crate) type EvaluateFeature =
    unsafe extern "C" fn(list: *mut c_void, handle: *const c_void, params: *const Params, progress: *const c_void) -> u32;
pub(crate) type ReleaseFeature = unsafe extern "C" fn(handle: *mut c_void) -> u32;
type LogCallback = unsafe extern "C" fn(message: *const u8, level: u32, feature: i32);

/// `NVSDK_NGX_FeatureCommonInfo`.
#[repr(C)]
struct CommonInfo {
    paths: *const *const u16,
    path_count: u32,
    internal: *mut c_void,
    log: Option<LogCallback>,
    log_level: u32,
    other_sinks_off: bool,
}

/// `NVSDK_NGX_Parameter`: a C++ object, its virtual function table first.
#[repr(C)]
pub(crate) struct Params {
    vtable: *const usize,
}

/// Where each `Set` and `Get` overload of `NVSDK_NGX_Parameter` is in its
/// table. Declared: `Set` for u64, f32, f64, u32, i32, D3D11, D3D12,
/// pointer, the same eight `Get`, then `Reset`. MSVC places the overloads
/// of one name in reverse order of declaration; which layout the core has
/// is found at start ([`probe`]).
#[derive(Clone, Copy, Debug)]
pub(crate) struct Layout {
    set_u32: usize,
    set_i32: usize,
    set_f32: usize,
    set_d3d12: usize,
    set_pointer: usize,
    get_u32: usize,
    get_i32: usize,
    get_f32: usize,
    name: &'static str,
}

const LAYOUTS: [Layout; 2] = [
    Layout {
        set_u32: 4,
        set_i32: 3,
        set_f32: 6,
        set_d3d12: 1,
        set_pointer: 0,
        get_u32: 12,
        get_i32: 11,
        get_f32: 14,
        name: "overloads in reverse order",
    },
    Layout {
        set_u32: 3,
        set_i32: 4,
        set_f32: 1,
        set_d3d12: 6,
        set_pointer: 7,
        get_u32: 11,
        get_i32: 12,
        get_f32: 9,
        name: "overloads in declared order",
    },
];

/// A parameter map of NGX's and the layout of its table.
#[derive(Clone, Copy)]
pub(crate) struct Map {
    pub(crate) params: *mut Params,
    pub(crate) layout: Layout,
}

impl Map {
    fn slot(&self, index: usize) -> usize {
        // SAFETY: a live map from the core; its table has 17 entries and
        // every index here is below that.
        unsafe { (*self.params).vtable.add(index).read() }
    }

    pub(crate) fn set_u32(&self, name: &std::ffi::CStr, value: u32) {
        // SAFETY: the table's entry for this overload ([`Layout`]).
        let f: unsafe extern "C" fn(*mut Params, *const u8, u32) =
            unsafe { std::mem::transmute(self.slot(self.layout.set_u32)) };
        // SAFETY: a live map and a terminated name.
        unsafe { f(self.params, name.as_ptr().cast(), value) };
    }

    pub(crate) fn set_i32(&self, name: &std::ffi::CStr, value: i32) {
        // SAFETY: as `set_u32`.
        let f: unsafe extern "C" fn(*mut Params, *const u8, i32) =
            unsafe { std::mem::transmute(self.slot(self.layout.set_i32)) };
        // SAFETY: as `set_u32`.
        unsafe { f(self.params, name.as_ptr().cast(), value) };
    }

    pub(crate) fn set_f32(&self, name: &std::ffi::CStr, value: f32) {
        // SAFETY: as `set_u32`.
        let f: unsafe extern "C" fn(*mut Params, *const u8, f32) =
            unsafe { std::mem::transmute(self.slot(self.layout.set_f32)) };
        // SAFETY: as `set_u32`.
        unsafe { f(self.params, name.as_ptr().cast(), value) };
    }

    pub(crate) fn set_resource(&self, name: &std::ffi::CStr, value: *mut c_void) {
        // SAFETY: as `set_u32`.
        let f: unsafe extern "C" fn(*mut Params, *const u8, *mut c_void) =
            unsafe { std::mem::transmute(self.slot(self.layout.set_d3d12)) };
        // SAFETY: as `set_u32`; NGX holds no reference to the resource.
        unsafe { f(self.params, name.as_ptr().cast(), value) };
    }

    /// A pointer the feature reads at its evaluation (a matrix): it must stay
    /// valid until then.
    pub(crate) fn set_pointer(&self, name: &std::ffi::CStr, value: *const c_void) {
        // SAFETY: as `set_u32`.
        let f: unsafe extern "C" fn(*mut Params, *const u8, *const c_void) =
            unsafe { std::mem::transmute(self.slot(self.layout.set_pointer)) };
        // SAFETY: as `set_u32`.
        unsafe { f(self.params, name.as_ptr().cast(), value) };
    }

    /// A `Get` overload into eight bytes (wider than any of the kinds read).
    fn get(&self, index: usize, name: &std::ffi::CStr) -> Option<u64> {
        let mut out = 0u64;
        // SAFETY: the table's entry; every overload takes a pointer to at
        // most eight bytes.
        let f: unsafe extern "C" fn(*const Params, *const u8, *mut u64) -> u32 =
            unsafe { std::mem::transmute(self.slot(index)) };
        // SAFETY: a live map, a terminated name and eight writable bytes.
        let result = unsafe { f(self.params, name.as_ptr().cast(), &mut out) };
        succeeded(result).then_some(out)
    }

    pub(crate) fn get_i32(&self, name: &std::ffi::CStr) -> Option<i32> {
        self.get(self.layout.get_i32, name).map(|v| v as u32 as i32)
    }

    pub(crate) fn get_u32(&self, name: &std::ffi::CStr) -> Option<u32> {
        self.get(self.layout.get_u32, name).map(|v| v as u32)
    }
}

/// The core's functions and what init gave.
pub(crate) struct Ngx {
    pub(crate) capability: GetParams,
    pub(crate) allocate: GetParams,
    pub(crate) destroy: DestroyParams,
    pub(crate) create: CreateFeature,
    pub(crate) evaluate: EvaluateFeature,
    pub(crate) release: ReleaseFeature,
    pub(crate) layout: Layout,
    /// The adapter's architecture, which picks the default presets.
    arch: crate::mfg::Arch,
    /// The preset `LARP_DLSS_PRESET` names for every mode, if it names one.
    preset_override: Option<u32>,
    negate_jitter: bool,
}

impl Ngx {
    /// The preset NGX is asked for a feature of the mode `quality`.
    fn preset_for(&self, quality: i32) -> u32 {
        preset_for_mode(self.arch, self.preset_override, quality)
    }
}

// SAFETY: function pointers into the core, and plain values.
unsafe impl Send for Ngx {}
// SAFETY: as above; calls into NGX go under [`LOCK`].
unsafe impl Sync for Ngx {}

static NGX: OnceLock<Ngx> = OnceLock::new();

/// NGX, once [`prepare`] made it ready.
pub(crate) fn ngx() -> Option<&'static Ngx> {
    NGX.get()
}

/// NGX's calls are not thread-safe: every one goes under this.
static LOCK: Mutex<()> = Mutex::new(());

pub(crate) fn lock() -> std::sync::MutexGuard<'static, ()> {
    LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

/// A UTF-16 string, terminated.
fn wide(s: &str) -> Vec<u16> {
    s.encode_utf16().chain(Some(0)).collect()
}

/// The folders the registry names for NGX's core, in the order NVIDIA's
/// own loader reads them (`nvsdk_ngx_loader.h`): the driver's keys (a
/// driver installed into the driver store), then the older location, which
/// is the one Wine and Proton set. The loader's first source, a query of
/// the adapter for the same path, is not made.
fn core_folders() -> Vec<String> {
    [
        (r"SYSTEM\CurrentControlSet\Services\nvlddmkm\Parameters\NGXCore", "NGXPath"),
        (r"SYSTEM\CurrentControlSet\Services\nvlddmkm\NGXCore", "NGXPath"),
        (r"SOFTWARE\NVIDIA Corporation\Global\NGXCore", "FullPath"),
    ]
    .into_iter()
    .filter_map(|(key, value)| registry_text(key, value))
    .collect()
}

/// A text value under `HKEY_LOCAL_MACHINE`.
fn registry_text(key: &str, value: &str) -> Option<String> {
    use windows_sys::Win32::System::Registry::{HKEY_LOCAL_MACHINE, RRF_RT_REG_SZ, RegGetValueW};
    let key = wide(key);
    let value = wide(value);
    let mut buffer = vec![0u16; 1024];
    let mut bytes = (buffer.len() * 2) as u32;
    // SAFETY: terminated strings and a buffer of `bytes` bytes.
    let status = unsafe {
        RegGetValueW(
            HKEY_LOCAL_MACHINE,
            key.as_ptr(),
            value.as_ptr(),
            RRF_RT_REG_SZ,
            std::ptr::null_mut(),
            buffer.as_mut_ptr().cast(),
            &mut bytes,
        )
    };
    if status != 0 {
        return None;
    }
    let len = buffer.iter().position(|&c| c == 0).unwrap_or(buffer.len());
    Some(String::from_utf16_lossy(&buffer[..len]))
}

/// Loads NGX's core: from the registry's folders, else by name.
fn load_core() -> Result<(usize, String), String> {
    use windows_sys::Win32::System::LibraryLoader::LoadLibraryW;
    let mut tried = Vec::new();
    let named = core_folders().into_iter().map(|folder| format!(r"{}\_nvngx.dll", folder.trim_end_matches('\\')));
    for path in named.chain(["_nvngx.dll".to_owned(), "nvngx.dll".to_owned()]) {
        let w = wide(&path);
        // SAFETY: a terminated path.
        let module = unsafe { LoadLibraryW(w.as_ptr()) };
        if !module.is_null() {
            return Ok((module as usize, path));
        }
        tried.push(path);
    }
    Err(format!("no NGX core ({})", tried.join(", ")))
}

fn export(module: usize, name: &std::ffi::CStr) -> Result<usize, String> {
    use windows_sys::Win32::System::LibraryLoader::GetProcAddress;
    // SAFETY: a loaded module and a terminated name.
    match unsafe { GetProcAddress(module as _, name.as_ptr().cast()) } {
        Some(f) => Ok(f as usize),
        None => Err(format!("the NGX core has no {}", name.to_string_lossy())),
    }
}

/// The model folder (`LARP_DLSS_PATH`), or `dlss\` beside `larp.exe` if present:
/// NGX looks for its models there after the program's own folder.
pub(crate) fn model_folder() -> Option<String> {
    folder_of(std::env::var("LARP_DLSS_PATH").ok()).or_else(|| {
        std::env::current_exe()
            .ok()
            .and_then(|e| e.parent().map(|d| d.join("dlss")))
            .filter(|d| d.is_dir())
            .map(|d| d.display().to_string())
    })
}

/// The folder a variable of the value `value` names, without the spaces
/// and quotes cmd keeps (`set LARP_DLSS_PATH="D:\My Games\dlss"`): none where
/// it is not set or nothing is left.
fn folder_of(value: Option<String>) -> Option<String> {
    value
        .and_then(|v| larp_core::config::env_path_value(std::ffi::OsStr::new(&v)))
        .map(|p| p.display().to_string())
}

#[cfg(test)]
#[test]
fn a_variable_that_is_unset_empty_or_blank_names_no_folder() {
    for value in [None, Some(""), Some("  "), Some("\t")] {
        assert_eq!(folder_of(value.map(str::to_owned)), None, "{value:?}");
    }
    let named = Some(r"C:\Larp\bin\dlss".to_owned());
    assert_eq!(folder_of(named.clone()), named);
    for value in [r#""C:\Larp\bin\dlss""#, r"C:\Larp\bin\dlss ", r#" "C:\Larp\bin\dlss" "#] {
        assert_eq!(folder_of(Some(value.to_owned())), named, "{value:?}");
    }
    assert_eq!(folder_of(Some(r#""""#.to_owned())), None);
}

/// NGX's own log lines (`LARP_DLSS_LOG=1`).
unsafe extern "C" fn ngx_log(message: *const u8, _level: u32, _feature: i32) {
    if message.is_null() {
        return;
    }
    // SAFETY: NGX passes a terminated string, valid for the call.
    let text = unsafe { std::ffi::CStr::from_ptr(message.cast()) };
    // This callback is registered only when LARP_DLSS_LOG=1. Keep it at INFO
    // so an opt-in NGX capture is available in ordinary release builds too;
    // the release logging cap intentionally filters DEBUG events.
    tracing::info!(
        "NGX: the library says: {}",
        text.to_string_lossy().trim_end()
    );
}

/// Which layout the core's parameter maps have: an integer and a float set
/// and read back on a map of its own. None if neither layout reads them.
fn probe(allocate: GetParams, destroy: DestroyParams) -> Option<Layout> {
    for layout in LAYOUTS {
        let mut params = std::ptr::null_mut();
        // SAFETY: the core's export; it writes the map's pointer.
        if !succeeded(unsafe { allocate(&mut params) }) || params.is_null() {
            return None;
        }
        let map = Map { params, layout };
        map.set_u32(c"larp.probe.u32", 0x1234_5678);
        map.set_f32(c"larp.probe.f32", 2.5);
        let whole = map.get_u32(c"larp.probe.u32") == Some(0x1234_5678)
            && map.get(layout.get_f32, c"larp.probe.f32").map(|v| v as u32) == Some(2.5f32.to_bits());
        // SAFETY: a map from `allocate`.
        unsafe { destroy(params) };
        if whole {
            return Some(layout);
        }
    }
    None
}

/// The preset NGX is asked for a feature of the mode `quality` (a
/// `PerfQualityValue`) when `LARP_DLSS_PRESET` names none: K at every mode
/// before Ada, whose tensor cores have no FP8 math; from Ada on and on any
/// other adapter, NVIDIA's table by mode: M at Performance, L at Ultra
/// Performance, K at DLAA, Ultra Quality, Quality and Balanced.
fn default_preset(arch: crate::mfg::Arch, quality: i32) -> u32 {
    use crate::mfg::Arch;
    match arch {
        Arch::AmpereTuring => PRESET_K,
        Arch::Ada | Arch::Blackwell | Arch::Other => match quality {
            PQ_MAX_PERF => PRESET_M,
            PQ_ULTRA_PERFORMANCE => PRESET_L,
            _ => PRESET_K,
        },
    }
}

/// The preset for a feature of the mode `quality`: the one
/// `LARP_DLSS_PRESET` names, at every mode, else [`default_preset`].
fn preset_for_mode(arch: crate::mfg::Arch, override_preset: Option<u32>, quality: i32) -> u32 {
    override_preset.unwrap_or_else(|| default_preset(arch, quality))
}

/// The preset `LARP_DLSS_PRESET` names (a letter or the number), if it names
/// one NGX has. Read once, at NGX's start: a value it does not know is said
/// once, and the defaults by architecture and mode are asked.
fn preset_override() -> Option<u32> {
    let value = std::env::var("LARP_DLSS_PRESET").ok();
    match parse_preset(value.as_deref()) {
        Ok(preset) => preset,
        Err(v) => {
            tracing::warn!(
                "LARP_DLSS_PRESET=\"{v}\" is no preset NGX has (A to O, or 0 to 15): \
                 the default presets by architecture and mode are asked"
            );
            None
        }
    }
}

/// `LARP_DLSS_PRESET`'s value as NGX's preset number: `A`..`O` are 1..15,
/// and a number is taken as it is if NGX has it (0, its default, to 15).
/// Unset or blank names none; anything else is the trimmed value, refused.
fn parse_preset(value: Option<&str>) -> Result<Option<u32>, &str> {
    let v = value.unwrap_or("").trim();
    if v.is_empty() {
        return Ok(None);
    }
    match v.parse::<u32>() {
        Ok(n @ 0..=15) => Ok(Some(n)),
        Ok(_) => Err(v),
        Err(_) => match v.to_ascii_uppercase().as_bytes() {
            [c @ b'A'..=b'O'] => Ok(Some(u32::from(c - b'A') + 1)),
            _ => Err(v),
        },
    }
}

fn preset_name(preset: u32) -> String {
    match preset {
        1..=15 => char::from(b'A' + (preset - 1) as u8).to_string(),
        n => n.to_string(),
    }
}

/// Makes NGX ready on the host device, before the title runs: loads the
/// core, initialises it with a project identifier, asks whether DLSS is
/// there and checks the parameter maps' layout. Ok: the line to print;
/// Err: why DLSS is not used.
pub fn prepare() -> Result<String, String> {
    let _zone = larp_tracy::zone!("upscaler: prepare");
    let host = crate::host::host().ok_or("no host D3D12 device")?;
    let (module, core) = load_core()?;
    let init = export(module, c"NVSDK_NGX_D3D12_Init_ProjectID")?;
    let get_capability = export(module, c"NVSDK_NGX_D3D12_GetCapabilityParameters")?;
    let allocate = export(module, c"NVSDK_NGX_D3D12_AllocateParameters")?;
    let destroy = export(module, c"NVSDK_NGX_D3D12_DestroyParameters")?;
    let create = export(module, c"NVSDK_NGX_D3D12_CreateFeature")?;
    let evaluate = export(module, c"NVSDK_NGX_D3D12_EvaluateFeature")?;
    let release = export(module, c"NVSDK_NGX_D3D12_ReleaseFeature")?;
    // SAFETY: the core's exports, of these signatures (`nvsdk_ngx.h`).
    let (init, get_capability, allocate, destroy, create, evaluate, release): (
        InitProjectId,
        GetParams,
        GetParams,
        DestroyParams,
        CreateFeature,
        EvaluateFeature,
        ReleaseFeature,
    ) = unsafe {
        (
            std::mem::transmute::<usize, InitProjectId>(init),
            std::mem::transmute::<usize, GetParams>(get_capability),
            std::mem::transmute::<usize, GetParams>(allocate),
            std::mem::transmute::<usize, DestroyParams>(destroy),
            std::mem::transmute::<usize, CreateFeature>(create),
            std::mem::transmute::<usize, EvaluateFeature>(evaluate),
            std::mem::transmute::<usize, ReleaseFeature>(release),
        )
    };
    // The model's folder, searched after the program's own (or `dlss\` beside `larp.exe`).
    let model = model_folder();
    // Kept for the run: NGX may look in the folder after init returns.
    let paths: &'static [*const u16] = Box::leak(
        model.as_deref().map(|p| Box::leak(wide(p).into_boxed_slice()).as_ptr()).into_iter().collect(),
    );
    let log = larp_core::switch::on("LARP_DLSS_LOG");
    let info: &'static CommonInfo = Box::leak(Box::new(CommonInfo {
        paths: if paths.is_empty() { std::ptr::null() } else { paths.as_ptr() },
        path_count: paths.len() as u32,
        internal: std::ptr::null_mut(),
        log: log.then_some(ngx_log as LogCallback),
        log_level: u32::from(log),
        other_sinks_off: false,
    }));
    // NGX writes its own files (logs) under this folder.
    let data = wide(&std::env::temp_dir().to_string_lossy());
    // A project identifier of ours (GUID form), engine "custom".
    const PROJECT: &std::ffi::CStr = c"6e0c1f52-5b0a-4c1e-9d63-2f1a7c9b4d10";
    // SAFETY: the export, with terminated strings, the live host device and
    // an information block that outlives the call.
    let result = unsafe {
        init(
            PROJECT.as_ptr().cast(),
            NGX_ENGINE_CUSTOM,
            c"1.0".as_ptr().cast(),
            data.as_ptr(),
            host.device.as_raw(),
            NGX_VERSION_API,
            info,
        )
    };
    if !succeeded(result) {
        return Err(format!(
            "NGX init refused ({}; core {core})",
            result_text(result)
        ));
    }
    let layout = probe(allocate, destroy).ok_or("NGX's parameter maps have neither known layout")?;
    let mut caps = std::ptr::null_mut();
    // SAFETY: the export; it writes the map's pointer.
    let result = unsafe { get_capability(&mut caps) };
    if !succeeded(result) || caps.is_null() {
        return Err(format!(
            "NGX gave no capability parameters ({})",
            result_text(result)
        ));
    }
    let map = Map { params: caps, layout };
    let available = map.get_i32(c"SuperSampling.Available");
    let old_driver = map.get_i32(c"SuperSampling.NeedsUpdatedDriver");
    let init_result = map.get_i32(c"SuperSampling.FeatureInitResult");
    // SAFETY: a map from `get_capability`, which the caller destroys.
    unsafe { destroy(caps) };
    if old_driver.is_some_and(|v| v != 0) {
        return Err("DLSS needs a newer driver".to_owned());
    }
    if available != Some(1) {
        return Err(format!(
            "DLSS is not available (SuperSampling.Available {available:?}, FeatureInitResult {}; \
             model folder {})",
            init_result_text(init_result),
            model.as_deref().unwrap_or("none: LARP_DLSS_PATH unset")
        ));
    }
    let arch = crate::mfg::arch();
    let preset_override = preset_override();
    let presets = match (preset_override, arch) {
        (Some(preset), _) => format!("preset {} (LARP_DLSS_PRESET)", preset_name(preset)),
        (None, crate::mfg::Arch::AmpereTuring) => "preset K (default for RTX 20/30)".to_owned(),
        (None, _) => "presets K/M/L by mode (default for Ada/Blackwell and other adapters)".to_owned(),
    };
    let negate_jitter = parse_negate_jitter(std::env::var("LARP_DLSS_JITTER").ok().as_deref());
    let _ = NGX.set(Ngx {
        capability: get_capability,
        allocate,
        destroy,
        create,
        evaluate,
        release,
        layout,
        arch,
        preset_override,
        negate_jitter,
    });
    Ok(format!(
        "NGX core {core}, model folder {}, {presets}, parameter maps with {}{}",
        model.as_deref().unwrap_or("none (the program's own)"),
        layout.name,
        if negate_jitter { ", jitter negated (LARP_DLSS_JITTER=negate)" } else { "" }
    ))
}

/// `LARP_DLSS_JITTER=negate`, as [`larp_core::switch::word`] reads it.
fn parse_negate_jitter(value: Option<&str>) -> bool {
    let value = value.map(std::ffi::OsStr::new);
    larp_core::switch::word_in("LARP_DLSS_JITTER", value, &["negate"]).is_some()
}

/// The title's mode pick went through the detour: `picked` is what the
/// title's function gave, `answered` what the title is told.
pub fn mode_picked(picked: u32, answered: u32) {
    static SAID: AtomicBool = AtomicBool::new(false);
    if picked != answered && !SAID.swap(true, Relaxed) {
        tracing::debug!(picked, answered, "upscaler: the title's mode pick answered with FidelityFX in place of its own, run by DLSS or FSR");
    }
    FORCED.fetch_add(u64::from(picked != answered), Relaxed);
}

/// A DLSS feature and the parameter map it is evaluated with. Released
/// when the last share goes: the context's, and each host list's that made
/// or evaluated it ([`crate::host::HostList::hold`]), let go once it has run.
struct Feature {
    handle: usize,
    params: usize,
    /// Read and written under the NGX lock, together with the evaluation.
    history: crate::ffx::History,
}

/// What a feature is made for, or a dispatch asks of one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Shape {
    /// The render size: the most the feature takes, the size a dispatch
    /// renders at.
    render: [u32; 2],
    output: [u32; 2],
    /// The mode (`PerfQualityValue`), which picks the feature's preset.
    quality: i32,
    /// Finds the exposure itself (the context's flag, or a dispatch without
    /// an exposure texture).
    auto_exposure: bool,
}

/// Whether a render size is at most its output on both sides. NGX refuses a
/// feature made for a larger one, and a feature cannot be given more than it
/// was made for, so a dispatch of such a size is not passed to NGX.
fn fits_output(render: [u32; 2], output: [u32; 2]) -> bool {
    render[0] <= output[0] && render[1] <= output[1]
}

/// Whether a feature made for `made` evaluates a dispatch that asks
/// `asked`: the same output and mode, a render size it takes, and its own
/// exposure where the dispatch gives none.
fn feature_fits(made: Shape, asked: Shape) -> bool {
    made.output == asked.output
        && asked.render[0] <= made.render[0]
        && asked.render[1] <= made.render[1]
        && made.quality == asked.quality
        && (made.auto_exposure || !asked.auto_exposure)
}

/// The shape to make a feature for, in place of one made for `prev`, so that
/// it takes a dispatch that asks `asked` (whose render size is at most its
/// output: [`fits_output`]). Within one output size and mode each render side
/// only grows, so a dynamic resolution that changes both sides does not make
/// the feature again at every swing. Never more than the output.
fn feature_shape_for_create(prev: Option<Shape>, asked: Shape) -> Shape {
    let kept = prev.filter(|made| made.output == asked.output && made.quality == asked.quality);
    let render = std::array::from_fn(|i| {
        kept.map_or(0, |made| made.render[i]).max(asked.render[i]).min(asked.output[i])
    });
    Shape { render, ..asked }
}

/// What a context has of NGX: the feature (an `F`) it evaluates.
enum Slot<F> {
    Empty,
    Made(Shape, Arc<F>),
    /// The last feature asked for could not be made: not tried again as long
    /// as the title asks the same.
    Refused(Shape),
}

/// What a context's [`Slot`] has for a dispatch.
enum Found<F> {
    Fits(Arc<F>),
    Refused,
    /// A feature of this shape is to be made.
    Missing(Shape),
}

impl<F> Slot<F> {
    fn find(&self, asked: Shape) -> Found<F> {
        match self {
            Slot::Made(made, feature) if feature_fits(*made, asked) => Found::Fits(feature.clone()),
            Slot::Made(made, _) => Found::Missing(feature_shape_for_create(Some(*made), asked)),
            Slot::Refused(refused) if *refused == feature_shape_for_create(None, asked) => Found::Refused,
            Slot::Refused(_) | Slot::Empty => Found::Missing(feature_shape_for_create(None, asked)),
        }
    }
}

/// The feature in `slot` for a dispatch that asks `asked`, made by `make` for
/// the shape it is given if there is none that fits, and whether `make` ran.
/// None: NGX refuses it.
///
/// `make` runs under `ngx` alone (NGX's calls are serialised), never under
/// the slot's lock. The order of the two is `ngx`, then `slot`, and the slot
/// is looked at again under `ngx`: of two lists that miss at once the second
/// finds what the first made. The feature replaced goes after both are let
/// go, because its release takes `ngx` ([`Feature`]'s `Drop`).
fn find_or_make<F>(
    slot: &Mutex<Slot<F>>,
    ngx: &Mutex<()>,
    asked: Shape,
    make: impl FnOnce(Shape) -> Option<F>,
) -> (Option<Arc<F>>, bool) {
    let find = || slot.lock().unwrap_or_else(|e| e.into_inner()).find(asked);
    match find() {
        Found::Fits(feature) => return (Some(feature), false),
        Found::Refused => return (None, false),
        Found::Missing(_) => {}
    }
    let (feature, replaced) = {
        let _held = ngx.lock().unwrap_or_else(|e| e.into_inner());
        let shape = match find() {
            Found::Fits(feature) => return (Some(feature), false),
            Found::Refused => return (None, false),
            Found::Missing(shape) => shape,
        };
        let feature = make(shape).map(Arc::new);
        let now = match &feature {
            Some(feature) => Slot::Made(shape, feature.clone()),
            None => Slot::Refused(shape),
        };
        let replaced = std::mem::replace(&mut *slot.lock().unwrap_or_else(|e| e.into_inner()), now);
        (feature, replaced)
    };
    drop(replaced);
    (feature, true)
}

impl Drop for Feature {
    fn drop(&mut self) {
        let Some(ngx) = NGX.get() else { return };
        let _held = lock();
        // SAFETY: a handle and a map from the core, used by nothing that is
        // still to run (every list that evaluated it held a share).
        unsafe {
            let result = (ngx.release)(self.handle as *mut c_void);
            if !succeeded(result) {
                tracing::warn!(result = %result_text(result), "DLSS: a feature could not be released");
            }
            (ngx.destroy)(self.params as *mut Params);
        }
        RELEASED.fetch_add(1, Relaxed);
    }
}

/// A context the title made.
struct Context {
    flags: u32,
    max_render: [u32; 2],
    max_upscale: [u32; 2],
    /// Held for a look or a swap only, never across a call into NGX
    /// ([`find_or_make`]).
    feature: Mutex<Slot<Feature>>,
    /// Includes dispatches for which the title's list or inputs were unavailable.
    dispatches: AtomicU64,
    /// Made for FSR: the runtime's side ([`crate::fsr`]); none, for DLSS.
    fsr: Option<crate::fsr::Context>,
}

/// Since the start: features made and released, the detour's answers that
/// were not the title's.
static CREATED: AtomicU64 = AtomicU64::new(0);
static RELEASED: AtomicU64 = AtomicU64::new(0);
static FORCED: AtomicU64 = AtomicU64::new(0);
/// Since the last report: evaluations, failed evaluations or creations,
/// resets asked, dispatches with nothing recorded (no host list or
/// resource), dispatches without an exposure texture, queries by type
/// (phase count, jitter, memory, other), and descriptions not known.
static EVALUATED: AtomicU64 = AtomicU64::new(0);
static FAILED: AtomicU64 = AtomicU64::new(0);
static RESETS: AtomicU64 = AtomicU64::new(0);
static SKIPPED: AtomicU64 = AtomicU64::new(0);
static NO_EXPOSURE: AtomicU64 = AtomicU64::new(0);
/// Diagnostics, since the last report: dispatches whose reactive mask NGX was
/// not given ([`MaskUse::Left`]), and DLSS dispatches with a scalar (jitter,
/// motion vector scale, pre-exposure, frame time) not finite or of a sign
/// none has, replaced.
#[cfg(feature = "diagnostics")]
static MISSING_REACTIVE: AtomicU64 = AtomicU64::new(0);
#[cfg(feature = "diagnostics")]
static SANITIZED_SCALARS: AtomicU64 = AtomicU64::new(0);
static QUERIES: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
/// The last dispatch's render and output size.
static SIZES: [AtomicU32; 4] = [const { AtomicU32::new(0) }; 4];
/// The jitter passed since the last report: x and y, least and most.
static JITTER: Mutex<Option<[f32; 4]>> = Mutex::new(None);
/// Diagnostics: the pre-exposures since the last report.
#[cfg(feature = "diagnostics")]
static PRE_EXPOSURES: Mutex<PreExposures> = Mutex::new(PreExposures { title: None, not_finite: 0, given: None });

/// Diagnostics: the pre-exposure as the title's dispatches have it, and as NGX
/// was given it, kept apart: one that cannot be used is replaced on the way
/// ([`crate::ffx::sanitize_pre_exposure`]).
#[cfg(any(feature = "diagnostics", test))]
#[derive(Default)]
struct PreExposures {
    /// Least and most of the finite ones in the title's dispatches, to DLSS
    /// or FSR.
    title: Option<[f32; 2]>,
    /// How many of the title's were not finite.
    not_finite: u64,
    /// Least and most of those DLSS was evaluated with.
    given: Option<[f32; 2]>,
}

#[cfg(any(feature = "diagnostics", test))]
impl PreExposures {
    fn widened(range: Option<[f32; 2]>, v: f32) -> Option<[f32; 2]> {
        Some(range.map_or([v, v], |[least, most]| [least.min(v), most.max(v)]))
    }

    /// The title's dispatch has `v`.
    fn title_has(&mut self, v: f32) {
        if v.is_finite() {
            self.title = Self::widened(self.title, v);
        } else {
            self.not_finite += 1;
        }
    }

    /// DLSS was evaluated with `v`.
    fn dlss_got(&mut self, v: f32) {
        self.given = Self::widened(self.given, v);
    }
}

#[cfg(any(feature = "diagnostics", test))]
impl std::fmt::Display for PreExposures {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let range = |range: Option<[f32; 2]>| range.map_or("none".to_owned(), |[least, most]| format!("{least}..{most}"));
        write!(
            f,
            "pre-exposure in the title's dispatches {}, {} not finite, given to DLSS {}",
            range(self.title),
            self.not_finite,
            range(self.given)
        )
    }
}

/// Diagnostics: what a dispatch asks, as far as it stays the same from
/// frame to frame: the seven resources (colour, depth, motion vectors,
/// exposure, reactive mask, transparency and composition mask, output), the
/// render and output sizes, a reset, and whether the pre-exposure and the
/// frame's time are finite and above 0.
#[cfg(feature = "diagnostics")]
#[derive(Clone, Copy, PartialEq, Eq)]
struct Asked {
    resources: [usize; 7],
    sizes: [u32; 4],
    reset: bool,
    sound: [bool; 2],
}

/// Diagnostics: a line at each dispatch that asks something other than the
/// one before it ([`Asked`]), the first 200: the log then has the frame at
/// which the title changed a resource, asked a reset or passed a value no
/// evaluation can use (a picture that goes black and stays so after a
/// change of scene is one of these, or is not the upscaler's).
#[cfg(feature = "diagnostics")]
fn asked(now: Asked, pre_exposure: f32, frame_ms: f32) {
    static LAST: Mutex<Option<Asked>> = Mutex::new(None);
    static SAID: AtomicU64 = AtomicU64::new(0);
    PRE_EXPOSURES.lock().unwrap_or_else(|e| e.into_inner()).title_has(pre_exposure);
    let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
    if *last == Some(now) {
        return;
    }
    let first = last.is_none();
    *last = Some(now);
    drop(last);
    if first || SAID.fetch_add(1, Relaxed) >= 200 {
        return;
    }
    let [colour, depth, vectors, exposure, reactive, transparency, output] = now.resources;
    tracing::debug!(
        frame = crate::frame::current(),
        colour = format_args!("{colour:#x}"),
        depth = format_args!("{depth:#x}"),
        motion_vectors = format_args!("{vectors:#x}"),
        exposure = format_args!("{exposure:#x}"),
        reactive = format_args!("{reactive:#x}"),
        transparency = format_args!("{transparency:#x}"),
        output = format_args!("{output:#x}"),
        render = format_args!("{}x{}", now.sizes[0], now.sizes[1]),
        upscale = format_args!("{}x{}", now.sizes[2], now.sizes[3]),
        reset = now.reset,
        pre_exposure,
        frame_ms,
        "upscaler: a dispatch asks other than the one before it"
    );
}

fn header_type(desc: *const u8) -> u64 {
    // SAFETY: the title passes a description, its type first.
    unsafe { desc.cast::<u64>().read_unaligned() }
}

fn read<T: Copy>(desc: *const u8, offset: usize) -> T {
    // SAFETY: a field of the description the title passed, by the layout
    // of `ffx_upscale.h`.
    unsafe { desc.add(offset).cast::<T>().read_unaligned() }
}

/// `ffxCreateContext(context, description, allocator)`: a context for the
/// upscaler taken ([`upscaler_of`]), fixed for its life; with the title's
/// own taken (the title took the FidelityFX path itself), for the default.
/// A context is written whatever the runtime answered: the title does not
/// test the result (`gctx_ffx_fsr_create_context_q`).
pub extern "system" fn create_context(context: *mut *mut c_void, desc: *const u8, _alloc: *const c_void) -> u32 {
    let _zone = larp_tracy::zone!("upscaler: create context");
    if context.is_null() || desc.is_null() {
        return FFX_PARAMETER;
    }
    if header_type(desc) != CREATE_UPSCALE {
        once_unknown("create", header_type(desc));
        return FFX_UNKNOWN_DESCTYPE;
    }
    let upscaler = match upscaler_of(taken()) {
        OWN => [DLSS, FSR, DITTO].into_iter().find(|&u| ready(u)).unwrap_or(DLSS),
        u => u,
    };
    let (fsr, code) = match upscaler {
        FSR | DITTO => {
            let library = if upscaler == DITTO { crate::ffx::Library::Ditto } else { crate::ffx::Library::Amd };
            let (fsr, code) = crate::fsr::create(library, desc);
            (Some(fsr), code)
        }
        _ => (None, FFX_OK),
    };
    let ctx = Context {
        flags: read(desc, 0x10),
        max_render: [read(desc, 0x14), read(desc, 0x18)],
        max_upscale: [read(desc, 0x1C), read(desc, 0x20)],
        feature: Mutex::new(Slot::Empty),
        dispatches: AtomicU64::new(0),
        fsr,
    };
    tracing::info!(
        upscaler = name(upscaler),
        flags = format_args!("{:#x}", ctx.flags),
        hdr = ctx.flags & FFX_HDR != 0,
        depth_inverted = ctx.flags & FFX_DEPTH_INVERTED != 0,
        auto_exposure = ctx.flags & FFX_AUTO_EXPOSURE != 0,
        max_render = format_args!("{}x{}", ctx.max_render[0], ctx.max_render[1]),
        max_upscale = format_args!("{}x{}", ctx.max_upscale[0], ctx.max_upscale[1]),
        "upscaler: the title made its FidelityFX context"
    );
    // SAFETY: the title's slot for the context.
    unsafe { context.write(Box::into_raw(Box::new(ctx)).cast()) };
    code
}

/// `ffxDestroyContext(context, allocator)`.
pub extern "system" fn destroy_context(context: *mut *mut c_void, _alloc: *const c_void) -> u32 {
    if context.is_null() {
        return FFX_PARAMETER;
    }
    // SAFETY: the title's slot, holding what `create_context` wrote.
    let ctx = unsafe { context.read() };
    if ctx.is_null() {
        return FFX_PARAMETER;
    }
    // SAFETY: made by `create_context`; the title destroys it once.
    drop(unsafe { Box::from_raw(ctx.cast::<Context>()) });
    // SAFETY: the title's slot.
    unsafe { context.write(std::ptr::null_mut()) };
    tracing::debug!("upscaler: the title destroyed its FidelityFX context");
    FFX_OK
}

/// FSR's Halton number (`ffx_fsr3upscaler.cpp` `halton`).
fn halton(index: i32, base: i32) -> f32 {
    let (mut f, mut result) = (1.0f32, 0.0f32);
    let mut current = index;
    while current > 0 {
        f /= base as f32;
        result += f * (current % base) as f32;
        current = (current as f32 / base as f32).floor() as i32;
    }
    result
}

/// `ffxQuery(context, description)`: on an FSR context the runtime's
/// answer ([`crate::fsr::query`]), else answered here.
pub extern "system" fn query(context: *mut *mut c_void, desc: *mut u8) -> u32 {
    if desc.is_null() {
        return FFX_PARAMETER;
    }
    // SAFETY: the title's slot, holding what `create_context` wrote.
    let ctx = if context.is_null() { std::ptr::null_mut() } else { unsafe { context.read() } };
    if !ctx.is_null() {
        // SAFETY: made by `create_context`, alive until the title destroys
        // it.
        let ctx = unsafe { &*ctx.cast::<Context>() };
        if let Some(fsr) = &ctx.fsr
            && let Some(code) = crate::fsr::query(fsr, desc)
        {
            let i = match header_type(desc) {
                QUERY_PHASE_COUNT => 0,
                QUERY_JITTER_OFFSET => 1,
                _ => 2,
            };
            QUERIES[i].fetch_add(1, Relaxed);
            return code;
        }
    }
    let desc = desc.cast_const();
    match header_type(desc) {
        QUERY_PHASE_COUNT => {
            QUERIES[0].fetch_add(1, Relaxed);
            let render: u32 = read(desc, 0x10);
            let display: u32 = read(desc, 0x14);
            let out: *mut i32 = read(desc, 0x18);
            if render == 0 || out.is_null() {
                return FFX_PARAMETER;
            }
            // As FSR: 8 times the ratio of pixel areas.
            let count = (8.0f32 * (display as f32 / render as f32).powf(2.0)) as i32;
            // SAFETY: the title's out pointer.
            unsafe { out.write(count) };
            FFX_OK
        }
        QUERY_JITTER_OFFSET => {
            QUERIES[1].fetch_add(1, Relaxed);
            let index: i32 = read(desc, 0x10);
            let count: i32 = read(desc, 0x14);
            let (x, y): (*mut f32, *mut f32) = (read(desc, 0x18), read(desc, 0x20));
            if count <= 0 || x.is_null() || y.is_null() {
                return FFX_PARAMETER;
            }
            let i = index.rem_euclid(count) + 1;
            // SAFETY: the title's out pointers.
            unsafe {
                x.write(halton(i, 2) - 0.5);
                y.write(halton(i, 3) - 0.5);
            }
            FFX_OK
        }
        QUERY_GPU_MEMORY => {
            QUERIES[2].fetch_add(1, Relaxed);
            let out: *mut u64 = read(desc, 0x10);
            if out.is_null() {
                return FFX_PARAMETER;
            }
            // SAFETY: `FfxApiEffectMemoryUsage`: total, aliasable.
            unsafe {
                out.write_unaligned(0);
                out.add(1).write_unaligned(0);
            }
            FFX_OK
        }
        other => {
            QUERIES[3].fetch_add(1, Relaxed);
            once_unknown("query", other);
            FFX_UNKNOWN_DESCTYPE
        }
    }
}

fn once_unknown(call: &str, kind: u64) {
    static SAID: AtomicBool = AtomicBool::new(false);
    if !SAID.swap(true, Relaxed) {
        tracing::warn!(call, kind = format_args!("{kind:#x}"), "DLSS: a FidelityFX description of a kind not answered (said once)");
    }
}

fn once_failed(what: &str, result: u32) {
    FAILED.fetch_add(1, Relaxed);
    static SAID: AtomicBool = AtomicBool::new(false);
    if !SAID.swap(true, Relaxed) {
        tracing::error!(
            what,
            result = %result_text(result),
            "DLSS: a call failed; the title's upscaled picture is not written (said once; counted)"
        );
    }
}

/// The perf-quality value for a render-to-output ratio. A size on the
/// title's grid ([`larp_core::upscale::GRID`]) lies a little to either side
/// of its mode's ratio. Ultra Quality (0.77) is asked as Quality: NGX does
/// not take its own value for it (`PQ_ULTRA_QUALITY`) at creation.
fn perf_quality(ratio: f32) -> i32 {
    match ratio {
        r if r >= 0.98 => PQ_DLAA,
        r if r >= 0.65 => PQ_MAX_QUALITY, // 0.667
        r if r >= 0.57 => PQ_BALANCED,    // 0.58
        r if r >= 0.49 => PQ_MAX_PERF,    // 0.5
        _ => PQ_ULTRA_PERFORMANCE,        // 0.333
    }
}

/// Makes a feature on `list` for `shape`: a render size up to its render
/// size, its output size and mode.
fn make_feature(ngx: &Ngx, ctx: &Context, list: *mut c_void, shape: Shape) -> Option<Feature> {
    let Shape { render, output, quality, auto_exposure } = shape;
    let _zone = larp_tracy::zone!("upscaler: make the feature");
    let mut params = std::ptr::null_mut();
    // SAFETY: the export; it writes the map's pointer.
    let result = unsafe { (ngx.allocate)(&mut params) };
    if !succeeded(result) || params.is_null() {
        once_failed("allocating a parameter map", result);
        return None;
    }
    let map = Map { params, layout: ngx.layout };
    let mut flags = 0;
    if ctx.flags & FFX_HDR != 0 {
        flags |= DLSS_IS_HDR;
    }
    if ctx.flags & FFX_DISPLAY_RESOLUTION_MV == 0 {
        flags |= DLSS_MV_LOW_RES;
    }
    if ctx.flags & FFX_MV_JITTERED != 0 {
        flags |= DLSS_MV_JITTERED;
    }
    if ctx.flags & FFX_DEPTH_INVERTED != 0 {
        flags |= DLSS_DEPTH_INVERTED;
    }
    if auto_exposure {
        flags |= DLSS_AUTO_EXPOSURE;
    }
    map.set_u32(c"CreationNodeMask", 1);
    map.set_u32(c"VisibilityNodeMask", 1);
    map.set_u32(c"Width", render[0]);
    map.set_u32(c"Height", render[1]);
    map.set_u32(c"OutWidth", output[0]);
    map.set_u32(c"OutHeight", output[1]);
    map.set_i32(c"PerfQualityValue", quality);
    map.set_i32(c"DLSS.Feature.Create.Flags", flags);
    map.set_i32(c"DLSS.Enable.Output.Subrects", 0);
    map.set_i32(c"FreeMemOnReleaseFeature", 1);
    for (hint, mode) in [
        (c"DLSS.Hint.Render.Preset.DLAA", PQ_DLAA),
        (c"DLSS.Hint.Render.Preset.Quality", PQ_MAX_QUALITY),
        (c"DLSS.Hint.Render.Preset.Balanced", PQ_BALANCED),
        (c"DLSS.Hint.Render.Preset.Performance", PQ_MAX_PERF),
        (c"DLSS.Hint.Render.Preset.UltraPerformance", PQ_ULTRA_PERFORMANCE),
        (c"DLSS.Hint.Render.Preset.UltraQuality", PQ_ULTRA_QUALITY),
    ] {
        map.set_u32(hint, ngx.preset_for(mode));
    }
    let mut handle = std::ptr::null_mut();
    // (What the feature takes of the card is in no pool of the account:
    // the system's figures around its making say it.)
    let memory = |when| {
        if let Some(host) = crate::host::host() {
            host.log_video_memory(when);
        }
    };
    memory("right before the DLSS feature is made");
    // SAFETY: an open host list, a map of the core's and its out pointer.
    let result = unsafe { (ngx.create)(list, NGX_FEATURE_SUPER_SAMPLING, params, &mut handle) };
    memory("right after the DLSS feature is made");
    if !succeeded(result) || handle.is_null() {
        // SAFETY: a map from `allocate`.
        unsafe { (ngx.destroy)(params) };
        once_failed("creating the feature", result);
        return None;
    }
    CREATED.fetch_add(1, Relaxed);
    tracing::info!(
        render = format_args!("{}x{}", render[0], render[1]),
        output = format_args!("{}x{}", output[0], output[1]),
        perf_quality = quality,
        preset = preset_name(ngx.preset_for(quality)),
        flags = format_args!("{flags:#x}"),
        "DLSS: feature made"
    );
    Some(Feature {
        handle: handle as usize,
        params: params as usize,
        history: crate::ffx::History::default(),
    })
}

/// A title resource's host copy, made readable as a draw's shader view is
/// (`draw.rs` `readable`): the title hands its upscaler inputs in a layout
/// shaders read them in.
fn input(list: &crate::host::HostList, resource: This) -> Option<*mut c_void> {
    input_resource(list, resource).map(ID3D12Resource::as_raw)
}

/// As [`input`], the host copy itself (for [`crate::fsr`]).
pub(crate) fn input_resource<'a>(list: &crate::host::HostList, resource: This) -> Option<&'a ID3D12Resource> {
    if resource.is_null() {
        return None;
    }
    let placed = place(list, resource);
    read_by_shaders(list, resource, placed);
    crate::resource::host_resource(resource)
}

/// Whether an input is a view the title placed in the memory of another
/// texture (`crate::resource::alias_of`). On the host it is a texture of its
/// own, which a copy brings up to date (`crate::texture::alias`). It rests in
/// the common layout, which holds both that copy's write and a shader's read,
/// and the title's barriers do not name it: it is never moved for an
/// evaluation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Placed {
    No,
    /// Holds what the host wrote to the texture it is placed in.
    Current,
    /// The copy could not be made: it holds something older.
    Stale,
}

/// Brings input `resource` up to date if it is a placed view. The copy is
/// recorded here, in the layouts the title left, so this comes before any
/// input is moved.
fn place(list: &crate::host::HostList, resource: This) -> Placed {
    match crate::resource::alias_of(resource) {
        None => Placed::No,
        Some(source) if crate::texture::alias(list, resource, source) => Placed::Current,
        Some(_) => Placed::Stale,
    }
}

/// Notes that compute shaders read input `resource` from here on, in the
/// layout it then is in.
fn read_by_shaders(list: &crate::host::HostList, resource: This, placed: Placed) {
    const NON_PIXEL_SHADER_RESOURCE: u32 = 0x40;
    #[cfg(feature = "diagnostics")]
    if placed != Placed::Current
        && let Some(t) = crate::resource::host_resource(resource)
        && crate::texture::title_written(t)
    {
        crate::texture::used(resource);
    }
    #[cfg(not(feature = "diagnostics"))]
    let _ = placed;
    crate::list::uses(list, resource, NON_PIXEL_SHADER_RESOURCE);
}

/// The output's host copy: the title hands its upscaler an output in the
/// unordered access layout.
fn output(list: &crate::host::HostList, resource: This) -> Option<*mut c_void> {
    output_resource(list, resource).map(ID3D12Resource::as_raw)
}

/// As [`output`], the host copy itself (for [`crate::fsr`]).
pub(crate) fn output_resource<'a>(list: &crate::host::HostList, resource: This) -> Option<&'a ID3D12Resource> {
    const UNORDERED_ACCESS: u32 = 0x8;
    if resource.is_null() {
        return None;
    }
    crate::list::uses(list, resource, UNORDERED_ACCESS);
    crate::resource::host_resource(resource)
}

/// Where the dispatch description (`ffx_upscale.h`) names the reactive mask
/// and the transparency and composition mask: an `FfxApiResource` each,
/// 0x30 bytes apart from colour at 0x18. DLSS has no input for the second
/// (the diagnostics name it).
const REACTIVE: usize = 0xD8;
#[cfg(feature = "diagnostics")]
const TRANSPARENCY: usize = 0x108;
const _: () = {
    assert!(std::mem::size_of::<crate::ffx::Resource>() == 0x30);
    assert!(REACTIVE + std::mem::offset_of!(crate::ffx::Resource, state) == 0x100);
};

/// How the title's reactive mask goes into an evaluation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum MaskUse {
    /// Not given to NGX, which evaluates without one.
    Left,
    /// Given in the layout it is in.
    AsIs,
    /// Given, moved between these legacy D3D12 states for the evaluation and
    /// back after it.
    Moved { from: u32, to: u32 },
}

/// How the reactive mask `mask`, which the title states in
/// `FfxApiResourceState` `stated`, goes into an evaluation that also reads
/// `inputs` and writes `output`. Asked with what became of its copy
/// ([`place`]), so no move is decided before the copy stands.
///
/// Left out: none named, one with no host texture (`has_host`), one whose
/// copy failed (its old contents would mark the wrong pixels), and the output
/// itself, which is not read while it is written. Moved: only a texture the
/// title's barriers drive and no other place names, stated in no read of
/// compute shaders; another place's texture stays as that place needs it.
fn mask_use(mask: This, stated: u32, placed: Placed, has_host: bool, inputs: &[This], output: This) -> MaskUse {
    if mask.is_null() || !has_host || placed == Placed::Stale || mask == output {
        return MaskUse::Left;
    }
    if placed == Placed::Current || stated & crate::ffx::STATE_COMPUTE_READ != 0 || inputs.contains(&mask) {
        return MaskUse::AsIs;
    }
    MaskUse::Moved {
        from: crate::ffx::legacy_state(stated),
        to: crate::ffx::legacy_state(crate::ffx::STATE_COMPUTE_READ),
    }
}

/// Records a cross-queue layout bracket on `list` when DLSS temporarily moves
/// a read-only reactive mask around evaluation (`MaskUse::Moved`), so a
/// concurrent read on another host queue does not overlap with the transition.
fn note_moved_mask(
    list: &crate::host::HostList,
    mask: MaskUse,
    copy: Option<&std::sync::Arc<crate::resource::HostTexture>>,
) {
    if matches!(mask, MaskUse::Moved { .. })
        && let Some(copy) = copy
    {
        list.note_bracket(copy);
    }
}

/// Runs `evaluate` with the reactive mask moved as `mask` says: `barrier` is
/// called with the states before and after right ahead of it, and the other
/// way round right behind it, so the title's own barriers find the mask where
/// the title left it.
fn with_mask_moved<R>(mask: MaskUse, barrier: impl Fn(u32, u32), evaluate: impl FnOnce() -> R) -> R {
    if let MaskUse::Moved { from, to } = mask {
        barrier(from, to);
    }
    let result = evaluate();
    if let MaskUse::Moved { from, to } = mask {
        barrier(to, from);
    }
    result
}

/// The context's feature for a dispatch that asks `asked`, made on `list` if
/// it has none that fits; none where NGX refuses it. The list holds the
/// feature from here: what its making and its evaluation record needs it
/// until the list has run.
fn ensure_feature(
    ngx: &Ngx,
    ctx: &Context,
    list: &crate::host::HostList,
    state: &mut crate::draw::State,
    asked: Shape,
) -> Option<Arc<Feature>> {
    let (feature, made_here) = find_or_make(&ctx.feature, &LOCK, asked, |shape| {
        crate::cardzones::own(list, CARD_UPSCALING);
        make_feature(ngx, ctx, list.list.as_raw(), shape)
    });
    match &feature {
        Some(feature) => list.hold(Box::new(feature.clone())),
        None if made_here => {
            // A failed creation may have set heaps, a root signature or
            // a pipeline of NGX's: the title's next draw sets its own.
            state.after_foreign(list);
            crate::cardzones::own(list, crate::cardzones::AFTER_UPSCALER);
        }
        None => {}
    }
    feature
}

/// What the card's time in the feature's making and evaluation goes under
/// (`crate::cardzones`).
pub(crate) const CARD_UPSCALING: &str = "layer: DLSS upscaling";

/// `ffxDispatch(context, description)`: on an FSR context the runtime's
/// dispatch ([`crate::fsr::dispatch`]), else DLSS evaluated where the
/// title's list stands.
pub extern "system" fn dispatch(context: *mut *mut c_void, desc: *const u8) -> u32 {
    let _zone = larp_tracy::zone!("upscaler: evaluate");
    if context.is_null() || desc.is_null() {
        return FFX_PARAMETER;
    }
    if header_type(desc) != DISPATCH_UPSCALE {
        once_unknown("dispatch", header_type(desc));
        return FFX_UNKNOWN_DESCTYPE;
    }
    // SAFETY: the title's slot, holding what `create_context` wrote.
    let ctx = unsafe { context.read() };
    if ctx.is_null() {
        return FFX_PARAMETER;
    }
    // SAFETY: made by `create_context`, alive until the title destroys it.
    let ctx = unsafe { &*ctx.cast::<Context>() };
    let title_list = read::<usize>(desc, 0x10) as This;
    // `FfxApiResource`: the resource first, 0x30 bytes each.
    let resource = |offset: usize| read::<usize>(desc, offset) as This;
    let (color, depth, vectors, exposure, reactive, out) =
        (resource(0x18), resource(0x48), resource(0x78), resource(0xA8), resource(REACTIVE), resource(0x138));
    let reactive_state: u32 = read(desc, REACTIVE + std::mem::offset_of!(crate::ffx::Resource, state));
    let title_jitter: [f32; 2] = [read(desc, 0x168), read(desc, 0x16C)];
    // Sanitized before it is negated: a jitter not finite is 0, never NaN.
    let (mut jitter, odd_jitter) = crate::ffx::sanitize_jitter(title_jitter);
    if ctx.fsr.is_none() && NGX.get().is_some_and(|ngx| ngx.negate_jitter) {
        jitter = [-jitter[0], -jitter[1]];
    }
    let title_scale: [f32; 2] = [read(desc, 0x170), read(desc, 0x174)];
    let render: [u32; 2] = [read(desc, 0x178), read(desc, 0x17C)];
    let upscale: [u32; 2] = [read(desc, 0x180), read(desc, 0x184)];
    let title_frame_ms: f32 = read(desc, 0x190);
    let title_pre_exposure: f32 = read(desc, 0x194);
    let reset = read::<u8>(desc, 0x198) != 0;
    let dispatch_flags: u32 = read(desc, 0x1AC);
    if dispatch_flags != 0 && ctx.fsr.is_none() {
        static SAID: AtomicBool = AtomicBool::new(false);
        if !SAID.swap(true, Relaxed) {
            tracing::warn!(flags = format_args!("{dispatch_flags:#x}"), "DLSS: a dispatch has FidelityFX flags DLSS has no input for (said once)");
        }
    }
    for (i, v) in render.iter().chain(&upscale).enumerate() {
        SIZES[i].store(*v, Relaxed);
    }
    {
        let mut j = JITTER.lock().unwrap_or_else(|e| e.into_inner());
        let j = j.get_or_insert([f32::MAX, f32::MIN, f32::MAX, f32::MIN]);
        *j = [j[0].min(jitter[0]), j[1].max(jitter[0]), j[2].min(jitter[1]), j[3].max(jitter[1])];
    }
    {
        static SAID: AtomicBool = AtomicBool::new(false);
        if !SAID.swap(true, Relaxed) {
            tracing::debug!(
                render = format_args!("{}x{}", render[0], render[1]),
                upscale = format_args!("{}x{}", upscale[0], upscale[1]),
                jitter = format_args!("{} {}", jitter[0], jitter[1]),
                motion_scale = format_args!("{} {}", title_scale[0], title_scale[1]),
                frame_ms = title_frame_ms,
                pre_exposure = title_pre_exposure,
                reset,
                exposure_given = !exposure.is_null(),
                upscaler = if ctx.fsr.is_some() { "FSR" } else { "DLSS" },
                "upscaler: the title's first upscaler dispatch"
            );
        }
    }
    #[cfg(feature = "diagnostics")]
    asked(
        Asked {
            resources: [color, depth, vectors, exposure, reactive, resource(TRANSPARENCY), out].map(|r| r as usize),
            sizes: [render[0], render[1], upscale[0], upscale[1]],
            reset,
            sound: [
                title_pre_exposure.is_finite() && title_pre_exposure > 0.0,
                title_frame_ms.is_finite() && title_frame_ms > 0.0,
            ],
        },
        title_pre_exposure,
        title_frame_ms,
    );
    if let Some(fsr) = &ctx.fsr {
        return crate::fsr::dispatch(fsr, ctx.flags, desc, title_list);
    }
    let Some(ngx) = NGX.get() else { return FFX_ERROR };
    // NGX is given usable values only; the diagnostics above have the title's.
    let (scale, odd_scale) = crate::ffx::sanitize_motion_scale(title_scale);
    let (pre_exposure, odd_pre_exposure) = crate::ffx::sanitize_pre_exposure(title_pre_exposure);
    let (frame_ms, odd_frame_ms) = crate::ffx::sanitize_frame_ms(title_frame_ms);
    if odd_jitter || odd_scale || odd_pre_exposure || odd_frame_ms {
        #[cfg(feature = "diagnostics")]
        SANITIZED_SCALARS.fetch_add(1, Relaxed);
        static SAID: AtomicBool = AtomicBool::new(false);
        if !SAID.swap(true, Relaxed) {
            tracing::warn!(
                jitter = ?title_jitter,
                motion_scale = ?title_scale,
                pre_exposure = title_pre_exposure,
                frame_ms = title_frame_ms,
                "DLSS: dispatch scalars that were not finite or out of range were replaced (said once)"
            );
        }
    }
    // Numbered before anything can skip it, so the dispatch after a skipped
    // one is known not to follow the history ([`crate::ffx::History`]).
    let dispatch = ctx.dispatches.fetch_add(1, Relaxed).wrapping_add(1);
    if !fits_output(render, upscale) {
        SKIPPED.fetch_add(1, Relaxed);
        static SAID: AtomicBool = AtomicBool::new(false);
        if !SAID.swap(true, Relaxed) {
            tracing::warn!(
                render = format_args!("{}x{}", render[0], render[1]),
                output = format_args!("{}x{}", upscale[0], upscale[1]),
                "DLSS: a dispatch recorded nothing; its render size is larger than its output, which NGX does not \
                 take, and the output keeps what it had (said once; counted)"
            );
        }
        return FFX_ERROR;
    }
    let mut code = FFX_ERROR;
    let mut ran = false;
    let (title_depth, title_vectors, title_out) = (depth, vectors, out);
    let title_inputs = [color, depth, vectors, exposure];
    crate::list::with_state(title_list, |list, state| {
        ran = true;
        let found = (input(list, color), input(list, depth), input(list, vectors), output(list, out));
        let (Some(color), Some(depth), Some(vectors), Some(out)) = found else {
            SKIPPED.fetch_add(1, Relaxed);
            static SAID: AtomicBool = AtomicBool::new(false);
            if !SAID.swap(true, Relaxed) {
                tracing::warn!(
                    colour = found.0.is_some(),
                    depth = found.1.is_some(),
                    motion_vectors = found.2.is_some(),
                    output = found.3.is_some(),
                    "DLSS: a dispatch recorded nothing; a resource the title named has no host copy (false), and the \
                     output keeps what it had (said once; counted)"
                );
            }
            return;
        };
        let exposure = input(list, exposure);
        if exposure.is_none() {
            NO_EXPOSURE.fetch_add(1, Relaxed);
        }
        // The last of the copies into placed views: all of them stand before
        // the mask is moved, which is around the evaluation alone.
        let placed = place(list, reactive);
        let host_mask = crate::resource::host_resource(reactive).map(ID3D12Resource::as_raw);
        let mask = mask_use(reactive, reactive_state, placed, host_mask.is_some(), &title_inputs, title_out);
        if mask == MaskUse::Left && !reactive.is_null() {
            #[cfg(feature = "diagnostics")]
            MISSING_REACTIVE.fetch_add(1, Relaxed);
            static SAID: AtomicBool = AtomicBool::new(false);
            if !SAID.swap(true, Relaxed) {
                tracing::warn!(
                    host_copy = host_mask.is_some(),
                    out_of_date = placed == Placed::Stale,
                    is_the_output = reactive == title_out,
                    "DLSS: the reactive mask the title named cannot be read and is left out (said once)"
                );
            }
        }
        // Made for the render size and mode at hand, not the context's
        // most render size: that is the output size on this title, and
        // made every mode a DLAA feature.
        let asked = Shape {
            render,
            output: upscale,
            quality: perf_quality(render[0] as f32 / upscale[0].max(1) as f32),
            // With no exposure texture the feature finds the exposure.
            auto_exposure: ctx.flags & FFX_AUTO_EXPOSURE != 0 || exposure.is_none(),
        };
        let Some(feature) = ensure_feature(ngx, ctx, list, state, asked) else { return };
        crate::cardzones::own(list, "layer: upscaler (DLSS)");
        let map = Map { params: feature.params as *mut Params, layout: ngx.layout };
        crate::cardzones::own(list, CARD_UPSCALING);
        note_moved_mask(list, mask, crate::resource::host_copy(reactive).as_ref());
        let move_mask = |from, to| crate::barriers::title_transition(list, reactive as usize, u32::MAX, from, to);
        let (result, reset) = with_mask_moved(mask, move_mask, || {
            // Null where none is given, so the map (kept from frame to
            // frame) never holds an earlier frame's mask.
            let mut mask_given = std::ptr::null_mut();
            if mask != MaskUse::Left {
                read_by_shaders(list, reactive, placed);
                mask_given = host_mask.unwrap_or(std::ptr::null_mut());
            }
            let _held = lock();
            if feature.history.skipped(dispatch) && !reset {
                // Said for the first few: a release build counts resets nowhere else.
                static SAID: AtomicU64 = AtomicU64::new(0);
                if SAID.fetch_add(1, Relaxed) < 3 {
                    tracing::info!(
                        dispatch,
                        "DLSS: history restarted, the upscaler did not get the dispatch before this one (said 3 times at most)"
                    );
                }
            }
            let reset = feature.history.needs_reset(dispatch, reset);
            map.set_resource(c"Color", color);
            map.set_resource(c"Output", out);
            map.set_resource(c"Depth", depth);
            map.set_resource(c"MotionVectors", vectors);
            map.set_resource(c"ExposureTexture", exposure.unwrap_or(std::ptr::null_mut()));
            map.set_resource(c"DLSS.Input.Bias.Current.Color.Mask", mask_given);
            map.set_u32(c"DLSS.Input.Bias.Current.Color.Subrect.Base.X", 0);
            map.set_u32(c"DLSS.Input.Bias.Current.Color.Subrect.Base.Y", 0);
            map.set_f32(c"Jitter.Offset.X", jitter[0]);
            map.set_f32(c"Jitter.Offset.Y", jitter[1]);
            map.set_f32(c"MV.Scale.X", scale[0]);
            map.set_f32(c"MV.Scale.Y", scale[1]);
            map.set_i32(c"Reset", i32::from(reset));
            map.set_f32(c"Sharpness", 0.0);
            map.set_u32(c"DLSS.Render.Subrect.Dimensions.Width", render[0]);
            map.set_u32(c"DLSS.Render.Subrect.Dimensions.Height", render[1]);
            map.set_f32(c"DLSS.Pre.Exposure", pre_exposure);
            map.set_f32(c"DLSS.Exposure.Scale", 1.0);
            map.set_f32(c"FrameTimeDeltaInMsec", frame_ms);
            // SAFETY: an open host list, a live feature and its map.
            let result = unsafe {
                (ngx.evaluate)(list.list.as_raw(), feature.handle as *const c_void, map.params, std::ptr::null())
            };
            feature.history.evaluated(dispatch, succeeded(result));
            (result, reset)
        });
        #[cfg(feature = "diagnostics")]
        PRE_EXPOSURES.lock().unwrap_or_else(|e| e.into_inner()).dlss_got(pre_exposure);
        // NGX left the list in a state of its own.
        state.after_foreign(list);
        if succeeded(result) {
            EVALUATED.fetch_add(1, Relaxed);
            RESETS.fetch_add(u64::from(reset), Relaxed);
            code = FFX_OK;
            crate::sharpen::record(list, state, out, ctx.flags & FFX_HDR != 0);
            // The frame's depth, motion vectors and camera, for the frame
            // generated at its present.
            crate::dlssfg::dispatched(
                list,
                title_list,
                &crate::dlssfg::Dispatched {
                    depth: title_depth,
                    vectors: title_vectors,
                    render,
                    upscale,
                    vectors_scale: scale,
                    jitter,
                    reset,
                    planes: [read(desc, 0x19C), read(desc, 0x1A0)],
                    fov: read(desc, 0x1A4),
                    depth_inverted: ctx.flags & FFX_DEPTH_INVERTED != 0,
                    vectors_jittered: ctx.flags & FFX_MV_JITTERED != 0,
                    vectors_at_output: ctx.flags & FFX_DISPLAY_RESOLUTION_MV != 0,
                },
            );
        } else {
            once_failed("evaluating", result);
        }
        crate::cardzones::own(list, crate::cardzones::AFTER_UPSCALER);
    });
    if !ran {
        SKIPPED.fetch_add(1, Relaxed);
        static SAID: AtomicBool = AtomicBool::new(false);
        if !SAID.swap(true, Relaxed) {
            tracing::warn!(
                list = format_args!("{:#x}", title_list as usize),
                "DLSS: a dispatch recorded nothing; the list the title named has no host list, and the output keeps \
                 what it had (said once; counted)"
            );
        }
    }
    code
}

#[cfg(test)]
mod tests {
    use std::cell::RefCell;
    use std::sync::atomic::{AtomicU32, Ordering::Relaxed};
    use std::sync::{Arc, Barrier, Mutex};

    use super::{
        MaskUse, Placed, PreExposures, Shape, Slot, default_preset, feature_fits, feature_shape_for_create, find_or_make,
        fits_output, mask_use, parse_negate_jitter, parse_preset, perf_quality, preset_for_mode, with_mask_moved,
    };
    use crate::ffx::History;
    use crate::mfg::Arch;
    use crate::object::This;

    // `NVSDK_NGX_PerfQuality_Value`, in the header's order.
    const MAX_PERF: i32 = 0;
    const BALANCED: i32 = 1;
    const MAX_QUALITY: i32 = 2;
    const ULTRA_PERFORMANCE: i32 = 3;
    const ULTRA_QUALITY: i32 = 4;
    const DLAA: i32 = 5;
    const MODES: [i32; 6] = [MAX_PERF, BALANCED, MAX_QUALITY, ULTRA_PERFORMANCE, ULTRA_QUALITY, DLAA];
    // NGX's render-preset hint numbers: A is 1, so K is 11, L 12, M 13.
    const K: u32 = 11;
    const L: u32 = 12;
    const M: u32 = 13;

    #[test]
    fn negate_jitter_flag_trims_environment_whitespace() {
        assert!(parse_negate_jitter(Some("negate")));
        assert!(parse_negate_jitter(Some(" negate \r\n")));
        assert!(!parse_negate_jitter(None));
        assert!(!parse_negate_jitter(Some("")));
        assert!(!parse_negate_jitter(Some("on")));
        assert!(!parse_negate_jitter(Some("negated")));
    }

    #[test]
    fn negate_jitter_word_ignores_case() {
        assert!(parse_negate_jitter(Some("NEGATE")));
        assert!(parse_negate_jitter(Some(" Negate\r")));
    }

    #[test]
    fn a_missed_dispatch_resets_history_once() {
        let history = History::default();
        assert!(history.needs_reset(1, false));
        history.evaluated(1, true);
        assert!(!history.needs_reset(2, false));
        // Dispatch 2 has no host list or input, so NGX never sees it.
        assert!(history.needs_reset(3, false));
        history.evaluated(3, true);
        assert!(!history.needs_reset(4, false));
    }

    #[test]
    fn a_failed_camera_cut_is_retried_on_the_next_evaluation() {
        let history = History::default();
        history.evaluated(1, true);
        assert!(history.needs_reset(2, true));
        history.evaluated(2, false);
        assert!(history.needs_reset(3, false));
        history.evaluated(3, false);
        assert!(history.needs_reset(4, false));
        history.evaluated(4, true);
        assert!(!history.needs_reset(5, false));
        assert!(History::default().needs_reset(5, false));
    }

    #[test]
    fn only_a_history_a_dispatch_does_not_follow_counts_as_skipped() {
        let history = History::default();
        // A new feature and one whose evaluation failed have no history to skip from.
        assert!(!history.skipped(1));
        history.evaluated(1, true);
        assert!(!history.skipped(2));
        assert!(history.skipped(3));
        history.evaluated(3, false);
        assert!(!history.skipped(4));
    }

    #[test]
    fn the_dlss_preset_is_a_letter_or_a_number_ngx_knows_else_refused() {
        // Unset or blank: none named, nothing to say.
        for value in [None, Some(""), Some("  "), Some("\t")] {
            assert_eq!(parse_preset(value), Ok(None), "{value:?}");
        }
        assert_eq!(parse_preset(Some("L")), Ok(Some(L)));
        assert_eq!(parse_preset(Some(" k ")), Ok(Some(K)));
        assert_eq!(parse_preset(Some("13")), Ok(Some(M)));
        assert_eq!(parse_preset(Some("0")), Ok(Some(0)));
        assert_eq!(parse_preset(Some("15")), Ok(Some(15)));
        // Refused, with the trimmed value for the warning: the caller asks the defaults.
        for value in ["Z", " z ", "KL", "16", "99", "-1", "1.5"] {
            assert_eq!(parse_preset(Some(value)), Err(value.trim()), "{value:?}");
        }
    }

    #[test]
    fn rtx_20_30_ask_k_at_every_mode() {
        for mode in MODES {
            assert_eq!(default_preset(Arch::AmpereTuring, mode), K, "mode {mode}");
        }
    }

    #[test]
    fn from_ada_on_the_preset_follows_nvidias_table_by_mode() {
        for arch in [Arch::Ada, Arch::Blackwell, Arch::Other] {
            for (mode, preset) in [
                (DLAA, K),
                (ULTRA_QUALITY, K),
                (MAX_QUALITY, K),
                (BALANCED, K),
                (MAX_PERF, M),
                (ULTRA_PERFORMANCE, L),
            ] {
                assert_eq!(default_preset(arch, mode), preset, "{arch:?} mode {mode}");
            }
        }
    }

    #[test]
    fn an_asked_preset_wins_over_the_default_at_every_mode() {
        for arch in [Arch::AmpereTuring, Arch::Ada, Arch::Blackwell, Arch::Other] {
            for mode in MODES {
                for asked in [0, K, L, M, 15] {
                    assert_eq!(preset_for_mode(arch, Some(asked), mode), asked, "{arch:?} mode {mode}");
                }
                assert_eq!(preset_for_mode(arch, None, mode), default_preset(arch, mode), "{arch:?} mode {mode}");
            }
        }
    }

    #[test]
    fn each_modes_ratio_gives_its_perf_quality_value() {
        // NVIDIA's render-to-output ratios per mode; Ultra Quality is asked as Quality.
        assert_eq!(perf_quality(1.0), DLAA);
        assert_eq!(perf_quality(0.77), MAX_QUALITY);
        assert_eq!(perf_quality(2.0 / 3.0), MAX_QUALITY);
        assert_eq!(perf_quality(0.58), BALANCED);
        assert_eq!(perf_quality(0.5), MAX_PERF);
        assert_eq!(perf_quality(1.0 / 3.0), ULTRA_PERFORMANCE);
    }

    fn shape(render: [u32; 2], quality: i32, auto_exposure: bool) -> Shape {
        Shape { render, output: [2560, 1440], quality, auto_exposure }
    }

    #[test]
    fn a_feature_of_another_mode_is_made_again() {
        // Quality at 1440p, then Performance: the smaller render size alone would fit.
        let made = shape([1707, 960], MAX_QUALITY, false);
        assert!(!feature_fits(made, shape([1280, 720], MAX_PERF, false)));
        // A feature made at the output size (DLAA) does not answer Quality.
        assert!(!feature_fits(shape([2560, 1440], DLAA, false), shape([1707, 960], MAX_QUALITY, false)));
    }

    #[test]
    fn a_feature_of_the_same_mode_takes_a_render_size_up_to_its_own() {
        let made = shape([1707, 960], MAX_QUALITY, false);
        assert!(feature_fits(made, made));
        assert!(feature_fits(made, shape([1700, 956], MAX_QUALITY, false)));
        assert!(!feature_fits(made, shape([1708, 960], MAX_QUALITY, false)));
        assert!(!feature_fits(made, shape([1707, 961], MAX_QUALITY, false)));
    }

    #[test]
    fn rebuilding_within_one_mode_grows_each_axis_monotonically() {
        let made = shape([1280, 720], MAX_PERF, false);
        // Wider but shorter within the same mode keeps the taller height.
        let grown = feature_shape_for_create(Some(made), shape([1344, 704], MAX_PERF, false));
        assert_eq!(grown.render, [1344, 720]);
        assert!(feature_fits(grown, made));
        assert!(feature_fits(grown, shape([1344, 704], MAX_PERF, false)));
        // Switching modes or output size starts from the asked size, not the old one.
        let switched = feature_shape_for_create(Some(shape([2560, 1440], DLAA, false)), made);
        assert_eq!(switched.render, [1280, 720]);
        let other_out = Shape { output: [3840, 2160], ..made };
        assert_eq!(feature_shape_for_create(Some(shape([2000, 1120], MAX_PERF, false)), other_out).render, [1280, 720]);
    }

    #[test]
    fn a_feature_of_another_output_size_is_made_again() {
        let made = shape([1707, 960], MAX_QUALITY, false);
        let asked = Shape { output: [3840, 2160], ..made };
        assert!(!feature_fits(made, asked));
    }

    #[test]
    fn a_feature_that_finds_the_exposure_answers_either_way_one_that_does_not_only_with_a_texture() {
        let finds = shape([1707, 960], MAX_QUALITY, true);
        let given = shape([1707, 960], MAX_QUALITY, false);
        assert!(feature_fits(finds, given));
        assert!(feature_fits(finds, finds));
        assert!(!feature_fits(given, finds));
    }

    #[test]
    fn a_feature_renders_at_most_the_output_and_at_least_the_dispatch() {
        let out = [2560, 1440];
        let at = |render: [u32; 2]| Shape { render, output: out, quality: MAX_QUALITY, auto_exposure: false };
        // The usual case: the dispatch's own size, under the output.
        assert_eq!(feature_shape_for_create(None, at([1707, 960])).render, [1707, 960]);
        // In place of one larger than the output: held to the output.
        assert_eq!(feature_shape_for_create(Some(at([3840, 2160])), at([1707, 960])).render, out);
        // Larger on one side: that side alone.
        assert_eq!(feature_shape_for_create(Some(at([3840, 720])), at([1707, 960])).render, [2560, 960]);
        // A dispatch past the one there: the dispatch's size.
        assert_eq!(feature_shape_for_create(Some(at([1280, 720])), at([1707, 960])).render, [1707, 960]);
        // Native: the output.
        assert_eq!(feature_shape_for_create(Some(at(out)), at(out)).render, out);
    }

    #[test]
    fn what_is_made_for_a_dispatch_that_fits_its_output_always_takes_it() {
        let sides = [1, 720, 1440];
        let sizes = || sides.into_iter().flat_map(|w| sides.map(|h| [w, h]));
        for output in sizes() {
            for render in sizes().filter(|&r| fits_output(r, output)) {
                let asked = Shape { render, output, quality: MAX_QUALITY, auto_exposure: true };
                for before in sizes() {
                    let made = feature_shape_for_create(Some(Shape { render: before, ..asked }), asked);
                    assert!(feature_fits(made, asked), "{before:?} then {asked:?}: {made:?}");
                    assert!(fits_output(made.render, output), "{before:?} then {asked:?}: {made:?}");
                }
            }
        }
    }

    #[test]
    fn a_render_size_past_the_output_on_either_side_does_not_fit_it() {
        assert!(fits_output([2560, 1440], [2560, 1440]));
        assert!(!fits_output([2561, 1440], [2560, 1440]));
        assert!(!fits_output([2560, 1441], [2560, 1440]));
        // Fewer pixels on one side do not make up for more on the other.
        assert!(!fits_output([1440, 2560], [2560, 1440]));
    }

    /// Stands for a feature: its number, and the locks it looks at when it is
    /// dropped (a feature's release takes the NGX lock).
    struct Probe {
        number: u32,
        locks: &'static Locks,
    }

    struct Locks {
        ngx: Mutex<()>,
        slot: Mutex<Slot<Probe>>,
        /// Each feature dropped: its number, and whether both locks were free.
        dropped: Mutex<Vec<(u32, bool)>>,
    }

    impl Locks {
        fn new() -> &'static Self {
            Box::leak(Box::new(Self { ngx: Mutex::new(()), slot: Mutex::new(Slot::Empty), dropped: Mutex::default() }))
        }

        fn ask(&'static self, asked: Shape, make: impl FnOnce(Shape) -> Option<u32>) -> (Option<u32>, bool) {
            let (feature, made) =
                find_or_make(&self.slot, &self.ngx, asked, |s| make(s).map(|number| Probe { number, locks: self }));
            (feature.map(|f| f.number), made)
        }
    }

    impl Drop for Probe {
        fn drop(&mut self) {
            let free = self.locks.ngx.try_lock().is_ok() && self.locks.slot.try_lock().is_ok();
            self.locks.dropped.lock().unwrap().push((self.number, free));
        }
    }

    #[test]
    fn a_feature_is_made_under_ngxs_lock_alone_and_kept() {
        let locks = Locks::new();
        let asked = shape([1280, 720], MAX_PERF, false);
        let made = locks.ask(asked, |s| {
            assert_eq!(s, asked);
            assert!(locks.ngx.try_lock().is_err(), "NGX's calls are serialised");
            assert!(locks.slot.try_lock().is_ok(), "the context's slot is locked across the call into NGX");
            Some(1)
        });
        assert_eq!(made, (Some(1), true));
        assert_eq!(locks.ask(asked, |_| panic!("made twice")), (Some(1), false));
        // Grown within the mode, and the one it replaces goes with no lock held.
        let taller = locks.ask(shape([1200, 736], MAX_PERF, false), |s| {
            assert_eq!(s.render, [1280, 736]);
            Some(2)
        });
        assert_eq!(taller, (Some(2), true));
        assert_eq!(*locks.dropped.lock().unwrap(), [(1, true)]);
    }

    #[test]
    fn a_refused_feature_is_asked_again_only_after_another_shape() {
        let locks = Locks::new();
        let (quality, perf) = (shape([1707, 960], MAX_QUALITY, false), shape([1280, 720], MAX_PERF, false));
        assert_eq!(locks.ask(perf, |_| Some(1)), (Some(1), true));
        assert_eq!(locks.ask(quality, |_| None), (None, true));
        // The one before it does not stay on the card, and goes with no lock held.
        assert_eq!(*locks.dropped.lock().unwrap(), [(1, true)]);
        assert_eq!(locks.ask(quality, |_| panic!("asked again")), (None, false));
        assert_eq!(locks.ask(perf, |_| Some(2)), (Some(2), true));
        assert_eq!(locks.ask(quality, |_| Some(3)), (Some(3), true));
    }

    #[test]
    fn lists_that_miss_at_once_share_one_feature() {
        const LISTS: usize = 8;
        let locks = Locks::new();
        let (start, made) = (Barrier::new(LISTS), AtomicU32::new(0));
        let asked = shape([1280, 720], MAX_PERF, false);
        let ask = || {
            start.wait();
            locks.ask(asked, |_| {
                // Room for the others to miss and wait for NGX.
                (0..1000).for_each(|_| std::thread::yield_now());
                Some(made.fetch_add(1, Relaxed) + 1)
            })
        };
        let got: Vec<_> = std::thread::scope(|s| {
            let lists: Vec<_> = (0..LISTS).map(|_| s.spawn(ask)).collect();
            lists.into_iter().map(|list| list.join().unwrap()).collect()
        });
        assert!(got.iter().all(|(feature, _)| *feature == Some(1)), "{got:?}");
        assert_eq!(got.iter().filter(|(_, made_here)| *made_here).count(), 1, "{got:?}");
        assert!(locks.dropped.lock().unwrap().is_empty());
    }

    #[test]
    fn a_replaced_feature_lives_while_a_list_holds_it() {
        let locks = Locks::new();
        let (held, _) = find_or_make(&locks.slot, &locks.ngx, shape([1280, 720], MAX_PERF, false), |_| {
            Some(Probe { number: 1, locks })
        });
        locks.ask(shape([1707, 960], MAX_QUALITY, false), |_| Some(2));
        assert!(locks.dropped.lock().unwrap().is_empty());
        assert_eq!(held.as_ref().map(Arc::strong_count), Some(1), "the list's share is the last");
        drop(held);
        assert_eq!(*locks.dropped.lock().unwrap(), [(1, true)]);
    }

    /// A title resource numbered `n`, never read.
    fn title(n: usize) -> This {
        std::ptr::without_provenance(n * 0x100)
    }

    // `FfxApiResourceState`s; the legacy D3D12 states they stand for are
    // unordered access 0x8, non-pixel read 0x40, pixel read 0x80 and render
    // target 0x4.
    const COMMON: u32 = 1 << 0;
    const WRITTEN: u32 = 1 << 1;
    const COMPUTE_READ: u32 = 1 << 2;
    const PIXEL_READ: u32 = 1 << 3;
    const RENDER_TARGET: u32 = 1 << 8;

    /// [`mask_use`] beside colour 1, depth 2, motion vectors 3, exposure 4 and
    /// output 6.
    fn mask(resource: This, stated: u32, placed: Placed, has_host: bool) -> MaskUse {
        mask_use(resource, stated, placed, has_host, &[1, 2, 3, 4].map(title), title(6))
    }

    #[test]
    fn a_mask_not_readable_by_compute_is_moved_to_a_shader_resource() {
        for (stated, from) in [(WRITTEN, 0x8), (RENDER_TARGET, 0x4), (PIXEL_READ, 0x80), (COMMON, 0), (0, 0)] {
            assert_eq!(mask(title(5), stated, Placed::No, true), MaskUse::Moved { from, to: 0x40 }, "stated {stated:#x}");
        }
        for stated in [COMPUTE_READ, PIXEL_READ | COMPUTE_READ] {
            assert_eq!(mask(title(5), stated, Placed::No, true), MaskUse::AsIs, "stated {stated:#x}");
        }
    }

    #[test]
    fn a_placed_mask_stays_where_its_copy_left_it_and_is_left_out_when_the_copy_failed() {
        // What the title states is its own object's; the host's texture is in
        // the layout the copy wrote it in, whatever that says.
        for stated in [WRITTEN, RENDER_TARGET, COMPUTE_READ] {
            assert_eq!(mask(title(5), stated, Placed::Current, true), MaskUse::AsIs, "stated {stated:#x}");
            assert_eq!(mask(title(5), stated, Placed::Stale, true), MaskUse::Left, "stated {stated:#x}");
        }
    }

    #[test]
    fn a_mask_another_place_names_is_not_moved() {
        for (n, what) in [(1, "colour"), (2, "depth"), (3, "motion vectors"), (4, "exposure")] {
            assert_eq!(mask(title(n), WRITTEN, Placed::No, true), MaskUse::AsIs, "{what}");
        }
        // The output is written by the evaluation: not read by it too.
        for stated in [WRITTEN, COMPUTE_READ] {
            assert_eq!(mask(title(6), stated, Placed::No, true), MaskUse::Left, "stated {stated:#x}");
        }
    }

    #[test]
    fn no_mask_or_one_without_a_host_texture_is_left_out() {
        assert_eq!(mask(title(5), WRITTEN, Placed::No, false), MaskUse::Left);
        // None named, beside an exposure that is not named either.
        let inputs = [title(1), title(2), title(3), std::ptr::null()];
        assert_eq!(mask_use(std::ptr::null(), 0, Placed::No, false, &inputs, title(6)), MaskUse::Left);
    }

    #[test]
    fn a_moved_mask_goes_there_right_before_the_evaluation_and_back_right_after() {
        #[derive(Debug, PartialEq)]
        enum Did {
            Barrier(u32, u32),
            Evaluate,
        }
        let run = |mask| {
            let did = RefCell::new(Vec::new());
            let barrier = |from, to| did.borrow_mut().push(Did::Barrier(from, to));
            let result = with_mask_moved(mask, barrier, || {
                did.borrow_mut().push(Did::Evaluate);
                7
            });
            assert_eq!(result, 7, "the evaluation's result is given back");
            did.into_inner()
        };
        let moved = [Did::Barrier(0x8, 0x40), Did::Evaluate, Did::Barrier(0x40, 0x8)];
        assert_eq!(run(MaskUse::Moved { from: 0x8, to: 0x40 }), moved);
        assert_eq!(run(MaskUse::AsIs), [Did::Evaluate]);
        assert_eq!(run(MaskUse::Left), [Did::Evaluate]);
    }

    #[test]
    fn a_moved_read_only_reactive_mask_orders_against_another_queues_read() {
        const COMPUTE_READ_STATE: u32 = 0x40;
        const COPY_SRC: u32 = 1 << 4;
        let texture = crate::resource::copyback_tests::host_texture();
        let [(dlss_list, _a), (other_queue, _b)] =
            std::array::from_fn(|_| crate::host::pix_test_support::mock_host_list());
        other_queue.uses(std::ptr::null(), &texture, COMPUTE_READ_STATE);
        dlss_list.uses(std::ptr::null(), &texture, COMPUTE_READ_STATE);

        // Read-only mask already in compute-read state: no temporary move,
        // so concurrent reads on the two host queues may overlap.
        let as_is = mask(title(5), COMPUTE_READ, Placed::No, true);
        assert_eq!(as_is, MaskUse::AsIs);
        super::note_moved_mask(&dlss_list, as_is, Some(&texture));
        assert!(!crate::host::touch_orders_lists(&dlss_list, &other_queue));

        // Read-only mask stated in COMMON (0), COPY_SRC, or PIXEL_READ: moved
        // around DLSS evaluation without writing it; cross-queue order must
        // hold in both directions.
        for (stated, from) in [(0, 0), (COMMON, 0), (COPY_SRC, 0x800), (PIXEL_READ, 0x80)] {
            let (moved_list, _c) = crate::host::pix_test_support::mock_host_list();
            moved_list.uses(std::ptr::null(), &texture, COMPUTE_READ_STATE);
            let m = mask(title(5), stated, Placed::No, true);
            assert_eq!(m, MaskUse::Moved { from, to: COMPUTE_READ_STATE }, "stated {stated:#x}");
            super::note_moved_mask(&moved_list, m, Some(&texture));
            assert!(
                crate::host::touch_orders_lists(&moved_list, &other_queue),
                "stated {stated:#x}"
            );
            assert!(
                crate::host::touch_orders_lists(&other_queue, &moved_list),
                "stated {stated:#x}"
            );
        }
    }

    #[test]
    fn the_report_tells_the_titles_pre_exposures_from_those_dlss_got() {
        let mut seen = PreExposures::default();
        assert_eq!(seen.to_string(), "pre-exposure in the title's dispatches none, 0 not finite, given to DLSS none");
        for title in [0.5, f32::NAN, 0.0, -2.0, f32::INFINITY, 4.0] {
            seen.title_has(title);
            seen.dlss_got(crate::ffx::sanitize_pre_exposure(title).0);
        }
        // Got: 0.5 and 4 as they are, 1 for each of the others.
        assert_eq!(seen.to_string(), "pre-exposure in the title's dispatches -2..4, 2 not finite, given to DLSS 0.5..4");
    }
}

/// The report's line (diagnostics builds): what was counted since the last.
#[cfg(feature = "diagnostics")]
pub(crate) fn report(frames: f64) {
    if NGX.get().is_none() && !crate::fsr::ready(crate::ffx::Library::Amd) && !crate::fsr::ready(crate::ffx::Library::Ditto) {
        return;
    }
    let per = |v: &AtomicU64| v.swap(0, Relaxed) as f64 / frames;
    let jitter = JITTER.lock().unwrap_or_else(|e| e.into_inner()).take();
    let jitter = jitter.map_or("none".to_owned(), |j| format!("x {:.3}..{:.3}, y {:.3}..{:.3}", j[0], j[1], j[2], j[3]));
    let s: Vec<u32> = SIZES.iter().map(|v| v.load(Relaxed)).collect();
    let pre = std::mem::take(&mut *PRE_EXPOSURES.lock().unwrap_or_else(|e| e.into_inner()));
    let fsr = crate::fsr::report(frames);
    tracing::debug!(
        "  upscaler (LARP_UPSCALER) per frame: DLSS {:.2} evaluated, {:.2} failed, {:.2} resets, {:.2} dispatches \
         with nothing recorded (no host list or resource), {:.2} without an exposure texture, {:.2} with a reactive \
         mask left out (no host copy, or an out of date one), {:.2} with a scalar sanitized; {fsr}; queries {:.2} \
         phase counts, {:.2} jitters, {:.2} memory, {:.2} other; jitter passed {jitter}; {pre}; \
         last render {}x{}, output {}x{}; since the start {} DLSS features made, {} released, {} mode picks answered \
         with FidelityFX",
        per(&EVALUATED),
        per(&FAILED),
        per(&RESETS),
        per(&SKIPPED),
        per(&NO_EXPOSURE),
        per(&MISSING_REACTIVE),
        per(&SANITIZED_SCALARS),
        per(&QUERIES[0]),
        per(&QUERIES[1]),
        per(&QUERIES[2]),
        per(&QUERIES[3]),
        s[0],
        s[1],
        s[2],
        s[3],
        CREATED.load(Relaxed),
        RELEASED.load(Relaxed),
        FORCED.load(Relaxed),
    );
}
