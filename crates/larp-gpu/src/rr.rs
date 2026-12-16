//! DLSS Ray Reconstruction: DLSS's denoising upscaler in place of its
//! super resolution, fed guides made from the title's G-buffer.
//!
//! Host-side work only: what the title renders is not changed, and no
//! console API is behind it. The title's G-buffer pass is found by the
//! shape of its bind and its first draw ([`PASS`], [`gbuffer`]); at the
//! upscaler's dispatch its albedo, normal and specular targets are converted
//! into the three guides ([`preflight`], [`gather`], `convert`).
//!
//! # Where the conversion runs
//!
//! The title records its lists side by side, so a list's recording knows the
//! layout of a target only where the list itself drew into it or moved it:
//! there the conversion is recorded in the list, ahead of the upscaler's
//! evaluation. A dispatch in another list than the pass's leaves the
//! conversion to its submission ([`Place::Prelude`]): then the layouts every
//! list before it left are known, and it runs in a list of its own just
//! ahead of the dispatch's. Between the two there is no right barrier to
//! record, and the frame goes without guides.
//!
//! The evaluation is in the dispatch's list by then and reads the guides
//! whatever becomes of the pass, so the submission looks again at what it
//! converts ([`settle`]): the pass submitted last, be it another than the
//! recording found. With none it can read, the guides get their defaults,
//! and the next evaluation starts a new history ([`prelude_skipped`]).
//!
//! # When it runs
//!
//! Asked for in the settings ([`ask`]), on an NVIDIA host whose NGX has the
//! feature ([`set_available`]), with DLSS as the upscaler, and not stopped
//! after failures ([`evaluation_failed`]): then [`active`], the one flag the
//! bind path reads. A frame that cannot be given guides goes without them
//! and super resolution answers it, for one of the reasons of [`Fallback`]:
//! each is counted on the report line (`report_into`) and, but for the
//! loading screens' and menus' lack of a G-buffer, said once.

mod convert;
pub(crate) mod gbuffer;

#[cfg(any(feature = "diagnostics", test))]
use std::fmt::Write as _;
#[cfg(any(feature = "diagnostics", test))]
use std::sync::atomic::AtomicU64;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, Ordering::{Acquire, Relaxed, Release}};
use std::sync::{Arc, Mutex};

use windows::Win32::Graphics::Direct3D12::{D3D12_COMMAND_LIST_TYPE_DIRECT, ID3D12Resource};
use windows::Win32::Graphics::Dxgi::Common::{
    DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_FORMAT_R8G8B8A8_UNORM_SRGB, DXGI_FORMAT_R16G16_FLOAT,
};
use windows::core::Interface;

use crate::barriers::{LAYOUT_RENDER_TARGET, LAYOUT_UNDEFINED, ReadBracket, classify_compute_read};
use crate::host::HostList;
use crate::resource::HeldTexture;

pub(crate) use convert::{Prelude, Source, ZONE};

/// [`active`], worked out by [`refresh`].
static ACTIVE: AtomicBool = AtomicBool::new(false);

/// What the settings asked: [`UNSET`], [`OFF`] or [`ON`].
static ASKED: AtomicU8 = AtomicU8::new(UNSET);
const UNSET: u8 = 0;
const OFF: u8 = 1;
const ON: u8 = 2;

/// NGX has the feature on this host (`crate::dlss` `prepare`).
static AVAILABLE: AtomicBool = AtomicBool::new(false);

/// Held while [`ACTIVE`] is worked out: the last of two racing refreshes
/// reads what the first stored.
static REFRESH: Mutex<()> = Mutex::new(());

/// Cached once the host device exists, so menu redraws never re-query the
/// adapter description and refreshes read a consistent value under [`REFRESH`].
static NVIDIA: std::sync::OnceLock<bool> = std::sync::OnceLock::new();

/// The upscaler [`on_upscaler_changed`] last saw.
static UPSCALER: AtomicU32 = AtomicU32::new(u32::MAX);

/// Evaluations in a row that failed, and whether [`GIVE_UP_AFTER`] of them
/// stopped ray reconstruction until [`start_again`].
static EVAL_FAIL_STREAK: AtomicU32 = AtomicU32::new(0);
static STOPPED_AFTER_FAILURES: AtomicBool = AtomicBool::new(false);
/// Half a second to a second of frames: a failure that lasts so long does
/// not go by itself.
const GIVE_UP_AFTER: u32 = 30;

/// Frames are upscaled with ray reconstruction now, for [`status`]: set by a
/// frame that was, cleared when it is turned off or stopped and after
/// [`WAITING_AFTER`] frames in a row without it.
static ACTIVE_RUNNING: AtomicBool = AtomicBool::new(false);
static FALLBACK_STREAK: AtomicU32 = AtomicU32::new(0);
/// More than a camera cut or a late G-buffer costs, so the status does not
/// flicker between two texts.
const WAITING_AFTER: u32 = 8;

/// Per-RR-feature history invalidation token shared between a DLSS RR
/// feature and every [`Prelude`] recorded for it. When a prelude cannot read
/// a G-buffer at submission and writes neutral guide defaults instead,
/// [`prelude_skipped`] marks only that feature's token so another context's
/// RR feature cannot consume or clear the pending reset.
///
/// Limitation: NGX records its `Reset` parameter when the command list is
/// recorded, before submission. If a title records two consecutive RR
/// evaluations on the same feature before submitting the first and the first
/// prelude skips at submission, the already-recorded second list has already
/// baked its `Reset` flag; the next newly recorded evaluation on that feature
/// consumes the dirty token and restarts history.
#[derive(Clone, Default)]
pub(crate) struct HistoryToken(Arc<AtomicBool>);

impl HistoryToken {
    /// A fresh clean history token for one RR feature.
    pub(crate) fn new() -> Self {
        Self(Arc::new(AtomicBool::new(false)))
    }

    /// Marks this feature's history dirty so its next recorded evaluation
    /// restarts temporal accumulation.
    pub(crate) fn mark_dirty(&self) {
        self.0.store(true, Relaxed);
    }

    /// Returns whether this feature's history was marked dirty since the last
    /// evaluation recording, clearing the flag once read.
    pub(crate) fn take_dirty(&self) -> bool {
        self.0.swap(false, Relaxed)
    }
}

/// Whether ray reconstruction runs: asked for, on an NVIDIA host, with DLSS
/// as the active upscaler and the feature there, and not stopped.
fn ready_from(asked: bool, nvidia: bool, dlss: bool, available: bool, stopped: bool) -> bool {
    asked && nvidia && dlss && available && !stopped
}

/// The host is an NVIDIA card on NVIDIA's driver; false before the host is
/// made (it is made before NGX tells availability, which refreshes).
fn nvidia_host() -> bool {
    if let Some(&yes) = NVIDIA.get() {
        return yes;
    }
    let Some(host) = crate::host::host_if_initialized() else {
        return false;
    };
    *NVIDIA.get_or_init(|| host.is_discrete_nvidia())
}

fn refresh() {
    // Prime the cached adapter flag outside the lock so no host call runs under it.
    let _ = nvidia_host();
    let _held = REFRESH.lock().unwrap_or_else(|e| e.into_inner());
    // The lock orders these reads after the stores of any refresh before it.
    let on = ready_from(
        asked(),
        NVIDIA.get().copied().unwrap_or(false),
        crate::dlss::upscaler() == crate::dlss::DLSS,
        AVAILABLE.load(Relaxed),
        STOPPED_AFTER_FAILURES.load(Relaxed),
    );
    ACTIVE.store(on, Relaxed);
    if !on {
        ACTIVE_RUNNING.store(false, Relaxed);
    }
}

/// Forgets the failures: ray reconstruction may be tried again from here on,
/// because something it depends on changed.
fn start_again() {
    EVAL_FAIL_STREAK.store(0, Relaxed);
    if STOPPED_AFTER_FAILURES.swap(false, Relaxed) {
        refresh();
    }
}

/// Lets go of what frames left behind: the G-buffer passes found and the
/// guides. Lists that used the guides keep them until they have run.
pub(crate) fn forget() {
    reset_guides(None);
    release_targets();
}

/// The active upscaler may have changed: works out [`active`] again, forgets
/// the failures if it did change, and lets everything go where ray
/// reconstruction no longer runs (after switching to FSR, for instance).
pub(crate) fn on_upscaler_changed() {
    let now = crate::dlss::upscaler();
    if UPSCALER.swap(now, Relaxed) != now {
        start_again();
    }
    refresh();
    if !active() {
        forget();
    }
}

/// The render or output size of the upscaler's dispatches changed: what
/// failed at the one before may work at this one.
pub(crate) fn on_size_changed() {
    start_again();
}

/// The swap chain is made again, with no submission in flight: the passes
/// found, the guides and the failures belong to the picture before it.
pub(crate) fn on_swap_chain_recreated() {
    forget();
    start_again();
}

/// The last of the DLSS contexts is gone (`crate::dlss`), whether it ever ran
/// ray reconstruction or not: what its frames left behind goes, and what is
/// told of them starts anew.
pub(crate) fn on_last_context_destroyed() {
    forget();
    start_again();
    ACTIVE_RUNNING.store(false, Relaxed);
    FALLBACK_STREAK.store(0, Relaxed);
}

/// Asks for ray reconstruction (`Some(true)`), against it (`Some(false)`),
/// or neither (`None`, which leaves it off). From any thread. Turned off, it
/// lets the G-buffer passes and the guides go at once; its NGX feature goes
/// with the upscaler's next dispatch. Turned on or off, its failures are
/// forgotten.
pub fn ask(on: Option<bool>) {
    let now = match on {
        None => UNSET,
        Some(false) => OFF,
        Some(true) => ON,
    };
    let was = ASKED.swap(now, Relaxed);
    if (was == ON) != (now == ON) {
        start_again();
    }
    refresh();
    if now != ON {
        forget();
    }
}

/// NGX on this host has the feature (`yes`) or not.
pub(crate) fn set_available(yes: bool) {
    AVAILABLE.store(yes, Relaxed);
    refresh();
}

/// Ray reconstruction runs (module comment): the bind path's one check.
#[inline]
pub(crate) fn active() -> bool {
    ACTIVE.load(Relaxed)
}

/// Ray reconstruction is asked for.
pub(crate) fn asked() -> bool {
    ASKED.load(Relaxed) == ON
}

/// What [`status`] tells from.
#[derive(Clone, Copy)]
struct Standing {
    asked: bool,
    nvidia: bool,
    dlss: bool,
    available: bool,
    stopped: bool,
    running: bool,
}

/// The settings menu's text key and its English text, for a locale that
/// does not have it: the first of its needs that is missing, else whether
/// frames get it.
fn status_text(s: Standing) -> (&'static str, &'static str) {
    if !s.asked {
        ("status.rr_off", "Ray Reconstruction off.")
    } else if !s.nvidia {
        (
            "status.rr_no_rtx",
            "Ray Reconstruction needs an NVIDIA RTX card.",
        )
    } else if !s.dlss {
        (
            "status.rr_no_dlss",
            "Ray Reconstruction needs DLSS as the upscaler.",
        )
    } else if !s.available {
        (
            "status.rr_no_runtime",
            "Ray Reconstruction needs nvngx_dlssd.dll in the dlss folder.",
        )
    } else if s.stopped {
        (
            "status.rr_stopped",
            "Ray Reconstruction stopped after repeated failures; turn it off and on to try again.",
        )
    } else if s.running {
        ("status.rr_on", "Ray Reconstruction on.")
    } else {
        (
            "status.rr_waiting",
            "Ray Reconstruction is ready and waits for a frame it can use.",
        )
    }
}

/// For the settings menu: whether frames are upscaled with ray
/// reconstruction now, or what it lacks or waits for.
pub fn status() -> String {
    let (key, english) = status_text(Standing {
        asked: asked(),
        nvidia: nvidia_host(),
        dlss: crate::dlss::upscaler() == crate::dlss::DLSS,
        available: AVAILABLE.load(Relaxed),
        stopped: STOPPED_AFTER_FAILURES.load(Relaxed),
        running: ACTIVE_RUNNING.load(Relaxed),
    });
    larp_core::i18n::lookup(key).unwrap_or(english).to_owned()
}

/// The render targets of the title's G-buffer pass, by their view formats
/// (DXGI), and whether it binds a depth target: what a bind must match to
/// be taken for it.
pub(crate) struct PassShape {
    pub(crate) formats: [u32; 6],
    pub(crate) depth: bool,
}

const RGBA8: u32 = DXGI_FORMAT_R8G8B8A8_UNORM.0 as u32;
const RGBA8_SRGB: u32 = DXGI_FORMAT_R8G8B8A8_UNORM_SRGB.0 as u32;
const RG16F: u32 = DXGI_FORMAT_R16G16_FLOAT.0 as u32;

/// The title's G-buffer pass: six targets, R8G8B8A8_UNORM_SRGB (29), three
/// R8G8B8A8_UNORM (28), R16G16_FLOAT (34), R8G8B8A8_UNORM (28), and a
/// depth target. The guides read three:
///
/// - [`ALBEDO`]: the diffuse albedo, sRGB-encoded (its sRGB view reads it
///   linear).
/// - [`NORMALS`]: `.r` the gloss (1 - perceptual roughness), `.gba` the
///   world-space normal in 24 octahedral bits.
/// - [`SPECULAR`]: the specular F0 per channel, stored as `x`, read as
///   `x² (2 - x²)`.
///
/// The decoding (`convert`) is the inverse of the title's encoding, in the
/// title's arithmetic (`docs/agents/shaders.md`).
pub(crate) const PASS: PassShape = PassShape {
    formats: [RGBA8_SRGB, RGBA8, RGBA8, RGBA8, RG16F, RGBA8],
    depth: true,
};
const _: () = assert!(PASS.formats[0] == 29 && PASS.formats[1] == 28 && PASS.formats[4] == 34);

/// The pass's targets the guides are made from, in the order of the
/// conversion's reads (t0, t1, t2).
const ALBEDO: usize = 0;
const NORMALS: usize = 1;
const SPECULAR: usize = 2;

/// Frames a drawn G-buffer pass stays usable for: the pass and the
/// upscaler's dispatch share a frame, and two absorb frame generation's
/// overlap of one frame's recording with the next.
const FRESH_FRAMES: u64 = 2;

/// The legacy state of a read by a compute shader
/// (`D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE`).
const NON_PIXEL_SHADER_RESOURCE: u32 = 0x40;

/// Why a frame went without ray reconstruction.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Fallback {
    /// No G-buffer pass in the list or in one submitted before it (loading
    /// screens and menus: not said).
    NoGbuffer,
    /// The last G-buffer pass is older than [`FRESH_FRAMES`], or of a frame
    /// ahead of the dispatch's.
    Stale,
    /// A target is not at the render size.
    Size,
    /// A target's title texture is gone or stands for another host texture.
    Reused,
    /// A target's memory was given to another texture.
    Aliased,
    /// A target is in no known layout, in one a compute shader cannot read
    /// it from, or used by the list in a way that leaves neither the list nor
    /// its submission a place to convert it ([`Place`]).
    Layout,
    /// The dispatch is in a list of one of the title's compute queues, whose
    /// work may run beside the graphics queue's: the guides are written on
    /// one queue only.
    Queue,
    /// The conversion pass or its guides could not be made, or a target
    /// takes no view it can be read through.
    Conversion,
    /// The card has no room for the guides.
    Budget,
    /// Every slot of the conversion's views is held by a list in flight.
    RingFull,
    /// NGX refused the feature.
    Refused,
    /// NGX's evaluation failed.
    Evaluate,
    /// Turned off or stopped since the dispatch began.
    Stopped,
}

impl Fallback {
    const ALL: [Fallback; 13] = [
        Fallback::NoGbuffer,
        Fallback::Stale,
        Fallback::Size,
        Fallback::Reused,
        Fallback::Aliased,
        Fallback::Layout,
        Fallback::Queue,
        Fallback::Conversion,
        Fallback::Budget,
        Fallback::RingFull,
        Fallback::Refused,
        Fallback::Evaluate,
        Fallback::Stopped,
    ];
    const COUNT: usize = Self::ALL.len();

    /// Its words on the report line and in its warning.
    fn label(self) -> &'static str {
        match self {
            Fallback::NoGbuffer => "no G-buffer pass",
            Fallback::Stale => "G-buffer pass of another frame",
            Fallback::Size => "G-buffer not at the render size",
            Fallback::Reused => "G-buffer target reused",
            Fallback::Aliased => "G-buffer target aliased",
            Fallback::Layout => "G-buffer target in no readable layout",
            Fallback::Queue => "dispatch not on the graphics queue",
            Fallback::Conversion => "guides not made",
            Fallback::Budget => "no video memory for the guides",
            Fallback::RingFull => "guide views all in flight",
            Fallback::Refused => "NGX refused the feature",
            Fallback::Evaluate => "NGX evaluation failed",
            Fallback::Stopped => "turned off meanwhile",
        }
    }

    /// Its place in [`Fallback::ALL`] and the counters.
    fn index(self) -> usize {
        self as usize
    }
}

impl std::fmt::Display for Fallback {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.label())
    }
}

const _: () = assert!(Fallback::COUNT <= u32::BITS as usize);

#[cfg(any(feature = "diagnostics", test))]
static FELL_BACK: [AtomicU64; Fallback::COUNT] = [const { AtomicU64::new(0) }; Fallback::COUNT];
#[cfg(any(feature = "diagnostics", test))]
static USED: AtomicU64 = AtomicU64::new(0);
#[cfg(any(feature = "diagnostics", test))]
static NO_CAMERA: AtomicU64 = AtomicU64::new(0);
#[cfg(any(feature = "diagnostics", test))]
static PRELUDES_SKIPPED: AtomicU64 = AtomicU64::new(0);
/// The reasons said, a bit each by [`Fallback::index`].
static WARNED: AtomicU32 = AtomicU32::new(0);

/// A frame went without ray reconstruction, for `why`: counted, and said
/// once a reason but for [`Fallback::NoGbuffer`].
pub(crate) fn fell_back(why: Fallback) {
    let idx = why.index();
    #[cfg(any(feature = "diagnostics", test))]
    FELL_BACK[idx].fetch_add(1, Relaxed);
    if FALLBACK_STREAK.fetch_add(1, Relaxed).saturating_add(1) >= WAITING_AFTER {
        ACTIVE_RUNNING.store(false, Relaxed);
    }
    if why != Fallback::NoGbuffer && WARNED.fetch_or(1 << idx, Relaxed) & (1 << idx) == 0 {
        tracing::warn!(
            "ray reconstruction: a frame went without it, with super resolution in its place: {} (said once)",
            why.label()
        );
    }
}

/// A frame was upscaled with ray reconstruction.
pub(crate) fn note_used() {
    #[cfg(any(feature = "diagnostics", test))]
    USED.fetch_add(1, Relaxed);
    EVAL_FAIL_STREAK.store(0, Relaxed);
    FALLBACK_STREAK.store(0, Relaxed);
    ACTIVE_RUNNING.store(true, Relaxed);
}

/// A conversion left to its list's submission ([`Place::Prelude`]) could not
/// read a G-buffer, for `why`: that frame is upscaled with neutral guide
/// defaults (or, if even command-list creation failed, prior guide contents).
/// Marks only `history` (the owning RR feature's token) so its next recorded
/// evaluation restarts history without affecting any other RR context.
pub(crate) fn prelude_skipped(history: &HistoryToken, why: std::fmt::Arguments<'_>) {
    #[cfg(any(feature = "diagnostics", test))]
    PRELUDES_SKIPPED.fetch_add(1, Relaxed);
    history.mark_dirty();
    static SAID: AtomicBool = AtomicBool::new(false);
    if !SAID.swap(true, Relaxed) {
        tracing::warn!(
            "ray reconstruction: a frame's guides were not made from its G-buffer at its submission, so the history \
             starts again behind it: {why} (said once)"
        );
    }
}

/// NGX's evaluation failed ([`Fallback::Evaluate`], counted here): whether
/// ray reconstruction is stopped, by the [`GIVE_UP_AFTER`]th in a row, until
/// [`start_again`]. The guides go then; the caller lets its feature go.
pub(crate) fn evaluation_failed() -> bool {
    fell_back(Fallback::Evaluate);
    if EVAL_FAIL_STREAK.fetch_add(1, Relaxed).saturating_add(1) < GIVE_UP_AFTER {
        return false;
    }
    if STOPPED_AFTER_FAILURES.swap(true, Relaxed) {
        return true;
    }
    refresh();
    forget();
    static SAID: AtomicBool = AtomicBool::new(false);
    if !SAID.swap(true, Relaxed) {
        tracing::warn!(
            "ray reconstruction: stopped after {GIVE_UP_AFTER} failed evaluations in a row, super resolution \
             answers; turning it off and on, another size or another upscaler tries it again (said once)"
        );
    }
    true
}

/// Forgets the G-buffer passes found: all of them for `None`, else those
/// drawn before frame `keep`.
pub(crate) fn reset_guides(keep: Option<u64>) {
    gbuffer::reset(keep);
}

/// Lets the guides go; lists that used them keep them until they have run.
pub(crate) fn release_targets() {
    convert::release_targets();
}

/// The report's counts since its last line.
#[cfg(any(feature = "diagnostics", test))]
struct Counts {
    used: u64,
    fell_back: [u64; Fallback::COUNT],
    no_camera: u64,
    preludes_skipped: u64,
}

/// Appends ray reconstruction's part of the report line to `line`, with the
/// counts since the last call: nothing while it is not asked for and has
/// nothing to count.
#[cfg(any(feature = "diagnostics", test))]
pub(crate) fn report_into(line: &mut String) {
    let counts = Counts {
        used: USED.swap(0, Relaxed),
        fell_back: std::array::from_fn(|i| FELL_BACK[i].swap(0, Relaxed)),
        no_camera: NO_CAMERA.swap(0, Relaxed),
        preludes_skipped: PRELUDES_SKIPPED.swap(0, Relaxed),
    };
    write_report(line, asked(), &counts);
}

#[cfg(any(feature = "diagnostics", test))]
fn write_report(line: &mut String, asked: bool, c: &Counts) {
    if !asked
        && c.used == 0
        && c.no_camera == 0
        && c.preludes_skipped == 0
        && c.fell_back.iter().all(|&n| n == 0)
    {
        return;
    }
    if !line.is_empty() {
        line.push_str("; ");
    }
    // Writing to a String cannot fail.
    let _ = write!(line, "ray reconstruction: {} frames with it", c.used);
    let mut first = true;
    for (why, &n) in Fallback::ALL.iter().zip(&c.fell_back) {
        if n == 0 {
            continue;
        }
        line.push_str(if first { ", without it: " } else { ", " });
        first = false;
        let _ = write!(line, "{} {n} frames", why.label());
    }
    if c.no_camera != 0 {
        let _ = write!(line, ", {} frames without the camera", c.no_camera);
    }
    if c.preludes_skipped != 0 {
        let _ = write!(
            line,
            ", {} frames without guides of their own",
            c.preludes_skipped
        );
    }
}

/// The guides of a frame, at the render size, in the common layout once
/// the list has run to the conversion.
pub(crate) struct Guides {
    pub(crate) diffuse_albedo: ID3D12Resource,
    pub(crate) specular_albedo: ID3D12Resource,
    pub(crate) normals_roughness: ID3D12Resource,
}

/// What ray reconstruction keeps of one recording of a host list
/// Conversion state recorded on an [`OnList`].
const CONVERSION_NONE: u8 = 0;
const CONVERSION_INLINE: u8 = 1;
const CONVERSION_PRELUDE: u8 = 2;

/// (`HostList::rr`): gone with the recording, whether it ran or not.
#[derive(Default)]
pub(crate) struct OnList {
    /// The title's list it records for is one of the graphics queue's: the
    /// only ones that feed the guides or read them. Host lists are reused
    /// between title lists of every type, so each recording says it.
    graphics: AtomicBool,
    /// `gbuffer` holds something: a submission of any other list reads this
    /// alone.
    noted: AtomicBool,
    gbuffer: Mutex<gbuffer::OnList>,
    /// Whether the list holds a conversion, and where it runs
    /// (`CONVERSION_*`): recorded in the list (`CONVERSION_INLINE`) or left to
    /// its submission (`CONVERSION_PRELUDE`).
    conversion: AtomicU8,
    /// The one left to its submission, which may run it more than once: it
    /// stays until the recording goes.
    prelude: Mutex<Option<Arc<Prelude>>>,
}

impl OnList {
    /// The host list records for a title list of type `kind` from here on.
    pub(crate) fn records_for(&self, kind: u32) {
        self.graphics.store(on_graphics_queue(Some(kind)), Relaxed);
    }

    /// The list, in its recording `recording_id`, drew into `pass` in
    /// `frame`: its own latest pass of that size, and every list's once it is
    /// submitted ([`gbuffer::submitted`]).
    pub(crate) fn note_gbuffer(
        &self,
        pass: gbuffer::GbufferCandidate,
        frame: u64,
        recording_id: u64,
    ) {
        if self.graphics.load(Relaxed) {
            self.noting().drew(pass, frame, recording_id);
        }
    }

    /// The list bound the pass without a target it needs: no pass drawn
    /// before this point is the latest for `what`.
    pub(crate) fn forget_gbuffer(&self, what: &gbuffer::Forgotten) {
        if self.graphics.load(Relaxed) {
            self.noting().forget(what);
        }
    }

    fn noting(&self) -> std::sync::MutexGuard<'_, gbuffer::OnList> {
        self.noted.store(true, Relaxed);
        self.events()
    }

    fn events(&self) -> std::sync::MutexGuard<'_, gbuffer::OnList> {
        self.gbuffer.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// The pass the list itself drew at `render` pixels.
    pub(crate) fn own_gbuffer(&self, render: [u32; 2]) -> Option<gbuffer::Bound> {
        if !self.noted.load(Relaxed) {
            return None;
        }
        self.events().own(render)
    }

    /// Whether the list bound the pass at `render` pixels without a target:
    /// an earlier list's is not its latest then.
    fn forgot_gbuffer(&self, render: [u32; 2]) -> bool {
        self.noted.load(Relaxed) && self.events().forgot(render)
    }

    /// What the list did to the pass, for its submission. It stays on the
    /// list: one named twice in a submission draws its passes twice.
    pub(crate) fn gbuffer_events(&self) -> Option<gbuffer::OnList> {
        self.noted.load(Relaxed).then(|| self.events().clone())
    }

    /// What the list did to the pass, taken off it.
    pub(crate) fn take_gbuffer(&self) -> Option<gbuffer::OnList> {
        if !self.noted.load(Relaxed) {
            return None;
        }
        self.noted.store(false, Relaxed);
        Some(std::mem::take(&mut *self.events()))
    }

    /// Whether the list holds a conversion (inline or prelude) and consumes
    /// ray reconstruction's shared guides.
    pub(crate) fn has_conversion(&self) -> bool {
        self.conversion.load(Relaxed) != CONVERSION_NONE
    }

    /// Whether the list itself records the conversion inline (and therefore
    /// issues enhanced barriers on the shared guides).
    pub(crate) fn has_inline_conversion(&self) -> bool {
        self.conversion.load(Relaxed) == CONVERSION_INLINE
    }

    fn note_inline_conversion(&self) {
        self.conversion.store(CONVERSION_INLINE, Relaxed);
    }

    fn set_prelude(&self, prelude: Prelude) {
        *self.left() = Some(Arc::new(prelude));
        self.conversion.store(CONVERSION_PRELUDE, Release);
    }

    /// The conversion left to the list's submission.
    pub(crate) fn prelude(&self) -> Option<Arc<Prelude>> {
        if self.conversion.load(Acquire) != CONVERSION_PRELUDE {
            return None;
        }
        self.left().clone()
    }

    fn left(&self) -> std::sync::MutexGuard<'_, Option<Arc<Prelude>>> {
        self.prelude.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Whether the list must run for what it holds of ray reconstruction's.
    pub(crate) fn has_work(&self) -> bool {
        self.noted.load(Relaxed) || self.has_conversion()
    }

    /// The recording goes, and what it did to the pass and left to its
    /// submission with it: not submitted, it is no other list's.
    pub(crate) fn clear(&self) {
        self.graphics.store(false, Relaxed);
        self.take_gbuffer();
        // Its last release is host calls: none under the lock.
        let left = self.left().take();
        drop(left);
        self.conversion.store(CONVERSION_NONE, Relaxed);
    }
}

/// What [`preflight`] found for a frame, for [`gather`] in the same list:
/// the pass, its three targets, held, and how each is read.
pub(crate) struct Sources {
    bound: gbuffer::Bound,
    held: [HeldTexture; gbuffer::READ],
    reads: convert::Reads,
    render: [u32; 2],
    frame: u64,
    /// The list that dispatches drew the pass.
    drawn_here: bool,
}

/// Whether a list of the title's of type `kind` may write the guides. Only
/// its graphics queue's: the guides are the same three textures from frame
/// to frame, and nothing orders a compute queue's lists against that
/// queue's. (The host's lists are of one type for both its queues, so the
/// title's list says it, not the host's.)
fn on_graphics_queue(kind: Option<u32>) -> bool {
    kind == Some(D3D12_COMMAND_LIST_TYPE_DIRECT.0 as u32)
}

/// Whether a pass drawn in frame `drawn` may feed a dispatch of frame `now`.
fn fresh(drawn: u64, now: u64) -> bool {
    now.checked_sub(drawn)
        .is_some_and(|age| age <= FRESH_FRAMES)
}

/// What a target's host texture is, as far as it decides whether it is read.
#[derive(Clone, Copy)]
struct Facts {
    host: usize,
    size: [u32; 2],
    mip_levels: u16,
    deny_shader_resource: bool,
}

/// Whether the texture a title target now stands for (`now`) is the one it
/// was bound as (`bound`) and one that can be read at `render` pixels.
fn usable(bound: &gbuffer::Target, now: Facts, render: [u32; 2]) -> Result<(), Fallback> {
    if now.host != bound.host {
        return Err(Fallback::Reused);
    }
    if now.deny_shader_resource || now.mip_levels == 0 {
        return Err(Fallback::Conversion);
    }
    if now.size != render {
        return Err(Fallback::Size);
    }
    Ok(())
}

/// The host texture of the pass's target `target`, held, where it still
/// stands for the title texture it did at the bind.
fn hold(target: &gbuffer::Target, render: [u32; 2]) -> Result<HeldTexture, Fallback> {
    let held = crate::resource::held_texture(target.title).ok_or(Fallback::Reused)?;
    let now = Facts {
        host: held.resource.as_raw() as usize,
        size: [held.width, held.height],
        mip_levels: held.mip_levels,
        deny_shader_resource: held.deny_shader_resource,
    };
    usable(target, now, render).map(|()| held)
}

/// The format of the view a target of view format `rendered` is read
/// through, by what its texture takes (`allows`), and whether the values
/// read are still sRGB-encoded.
fn read_format(rendered: u32, allows: impl Fn(u32) -> bool) -> Result<(u32, bool), Fallback> {
    if allows(rendered) {
        return Ok((rendered, false));
    }
    if rendered == RGBA8_SRGB && allows(RGBA8) {
        return Ok((RGBA8, true));
    }
    Err(Fallback::Conversion)
}

/// The pass's targets `targets`, held, and how a conversion at `render`
/// pixels reads them. Err where one no longer stands for the texture it was
/// bound as, or cannot be read.
fn readable(
    targets: &[gbuffer::Target; gbuffer::READ],
    render: [u32; 2],
) -> Result<([HeldTexture; gbuffer::READ], convert::Reads), Fallback> {
    let [albedo, normals, specular] = targets;
    let held = [
        hold(albedo, render)?,
        hold(normals, render)?,
        hold(specular, render)?,
    ];
    let view = |i: usize| {
        let (format, encoded) = read_format(targets[i].format, |f| held[i].allows_srv_format(f))?;
        Ok((
            convert::read_view(&held[i].resource, format, render)?,
            encoded,
        ))
    };
    let (albedo, decode_srgb) = view(ALBEDO)?;
    let reads = convert::Reads {
        textures: held.each_ref().map(|h| h.host.clone()),
        views: [albedo, view(NORMALS)?.0, view(SPECULAR)?.0],
        decode_srgb,
    };
    Ok((held, reads))
}

/// What a dispatch's list and those submitted so far say of one target's
/// first level.
#[derive(Clone, Copy, Debug)]
struct Seen {
    /// Its memory is the alias pool's.
    alias: bool,
    /// Its layout by the list's own barriers so far.
    own: Option<u32>,
    /// The list writes it.
    written: bool,
    /// Its layout by the lists submitted so far.
    submitted: Option<u32>,
}

impl Seen {
    fn of(list: &HostList, h: &HeldTexture) -> Seen {
        Seen {
            alias: h.alias,
            own: list.own_layout_of(&h.host, 0),
            written: list.writes(&h.host),
            submitted: h.host.layout_of(0),
        }
    }

    /// Err for no layout, so no contents: another texture of the pool has the
    /// memory now, or nothing was ever written.
    fn known(self, layout: Option<u32>) -> Result<u32, Fallback> {
        layout
            .filter(|&l| l != LAYOUT_UNDEFINED)
            .ok_or(if self.alias {
                Fallback::Aliased
            } else {
                Fallback::Layout
            })
    }
}

/// Where a frame's conversion goes (module comment).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Place {
    /// Into the dispatch's list, with the layout each target is moved from
    /// for the read and back to, `None` where it is read in the one it is in.
    Inline([Option<u32>; gbuffer::READ]),
    /// Into a list that runs just ahead of the dispatch's, recorded at its
    /// submission.
    Prelude,
}

/// Where the conversion of the targets `seen` goes, for a dispatch whose list
/// drew the pass (`drawn_here`) or not and holds a conversion already
/// (`converted`) or not.
///
/// Inline conversion is allowed **only** when `drawn_here` is true: this list
/// itself drew the G-buffer pass, so no sibling list submitted ahead of it
/// can replace which pass is latest. Allowing inline conversion for an
/// externally sourced pass (`!drawn_here`) even when every target has a local
/// barrier would bake stale descriptors for pass A inline and bypass
/// submission-time reconciliation ([`settle`]) if a sibling list drawing
/// pass B is submitted ahead of this dispatch list.
///
/// A barrier names the layout a texture is in, so when `drawn_here` is true
/// each target uses its own local barrier layout or `LAYOUT_RENDER_TARGET`
/// (which drawing into it guarantees).
///
/// The guides are one set of textures written through enhanced barriers and
/// read by NGX through legacy implicit promotion from `COMMON`, which decays
/// back to `COMMON` only at the end of an `ExecuteCommandLists` call. One
/// command list therefore holds at most one conversion (inline or prelude).
///
/// For an externally sourced pass (`!drawn_here`), the submission knows every
/// layout ahead of the list but none inside it, so [`Place::Prelude`] is used
/// only when the list neither moved nor wrote any of the targets; otherwise
/// we conservatively fall back to DLSS SR (`Err(Fallback::Layout)`).
fn place(
    drawn_here: bool,
    converted: bool,
    seen: [Seen; gbuffer::READ],
) -> Result<Place, Fallback> {
    if converted {
        return Err(Fallback::Layout);
    }
    let read = |layout| classify_compute_read(layout).ok_or(Fallback::Layout);
    if drawn_here {
        let mut from = [None; gbuffer::READ];
        for (s, from) in seen.into_iter().zip(&mut from) {
            let layout = match s.own {
                Some(own) => s.known(Some(own))?,
                None => s.known(s.submitted).map(|_| LAYOUT_RENDER_TARGET)?,
            };
            *from = match read(layout)? {
                ReadBracket::AlreadyReadable => None,
                ReadBracket::Transition { before_layout, .. } => Some(before_layout),
            };
        }
        return Ok(Place::Inline(from));
    }
    if seen.iter().any(|s| s.own.is_some() || s.written) {
        return Err(Fallback::Layout);
    }
    for s in seen {
        read(s.known(s.submitted)?)?;
    }
    Ok(Place::Prelude)
}

/// [`place`] for the targets `held` as `list` has them now.
fn place_in(
    list: &HostList,
    held: &[HeldTexture; gbuffer::READ],
    drawn_here: bool,
) -> Result<Place, Fallback> {
    if !held
        .iter()
        .all(|h| crate::barriers::takes_compute_read(&h.host))
    {
        return Err(Fallback::Layout);
    }
    let seen = held.each_ref().map(|h| Seen::of(list, h));
    place(drawn_here, list.rr.has_conversion(), seen)
}

/// Whether the dispatch of `frame` at `render` pixels, recorded into `list`
/// (the host's list of a title list of type `kind`), can be given guides,
/// with `headroom` bytes of the card free (`crate::cardmem::headroom`, read
/// before the title's list was locked): asked before NGX's feature is made,
/// so a frame without a G-buffer makes none. Records nothing. Err: why the
/// frame goes without them, for the caller to count ([`fell_back`]).
pub(crate) fn preflight(
    list: &HostList,
    kind: Option<u32>,
    render: [u32; 2],
    frame: u64,
    headroom: Option<u64>,
) -> Result<Sources, Fallback> {
    if !active() {
        return Err(Fallback::Stopped);
    }
    // Menus and loading screens may never reach admission. Let the guides
    // go now, but keep the frame's own fallback reason if it has one.
    let budget = convert::check_pressure(headroom);
    if !on_graphics_queue(kind) {
        return Err(Fallback::Queue);
    }
    let own = list.rr.own_gbuffer(render);
    let drawn_here = own.is_some();
    let bound = match own {
        Some(bound) => bound,
        None if list.rr.forgot_gbuffer(render) => return Err(Fallback::NoGbuffer),
        None => gbuffer::latest_submitted_for(render).pass()?,
    };
    if !fresh(bound.frame, frame) {
        return Err(Fallback::Stale);
    }
    let (held, reads) = readable(&bound.targets, render)?;
    place_in(list, &held, drawn_here)?;
    budget?;
    convert::admit(render, headroom, frame)?;
    Ok(Sources {
        bound,
        held,
        reads,
        render,
        frame,
        drawn_here,
    })
}

/// Records into `list`, or leaves to its submission ([`Place`]), the
/// conversion of what [`preflight`] found for it into the guides, with the
/// dispatch's camera where it is known. `history` is the owning RR feature's
/// invalidation token, stored on any deferred [`Prelude`]. Err: why the frame
/// goes without them, for the caller to count ([`fell_back`]); nothing was
/// recorded then.
pub(crate) fn gather(
    list: &HostList,
    state: &mut crate::draw::State,
    sources: &Sources,
    view: Option<crate::dlssfg::DispatchView>,
    history: &HistoryToken,
) -> Result<Guides, Fallback> {
    // Worked out again: a submission of another list may have left a target
    // in no layout since the preflight.
    let place = place_in(list, &sources.held, sources.drawn_here)?;
    for h in &sources.held {
        list.keep(&h.resource);
    }
    let camera = view.as_ref().map(convert::Camera::of);
    #[cfg(any(feature = "diagnostics", test))]
    if camera.is_none() {
        // (The specular albedo is then made at one view angle for every pixel.)
        NO_CAMERA.fetch_add(1, Relaxed);
    }
    let pass = convert::Pass {
        render: sources.render,
        frame: sources.frame,
        reads: &sources.reads,
        camera,
    };
    let guides = match place {
        Place::Inline(from) => {
            let mut brackets = convert::Brackets::default();
            for ((target, h), from) in sources.bound.targets.iter().zip(&sources.held).zip(from) {
                if let Some(layout) = from {
                    brackets.add(&h.host, layout)?;
                }
                list.uses(
                    target.title as crate::object::This,
                    &h.host,
                    NON_PIXEL_SHADER_RESOURCE,
                );
            }
            let guides = convert::record(list, state, &pass, &brackets)?;
            // Taken to another layout and back: no read of another queue's may
            // run beside it, though the list writes none of them.
            for (h, from) in sources.held.iter().zip(from) {
                if from.is_some() {
                    list.note_bracket(&h.host);
                }
            }
            list.rr.note_inline_conversion();
            guides
        }
        Place::Prelude => {
            // Asked for here, where the frame can still go without.
            if !list.has_rr_side() {
                return Err(Fallback::Conversion);
            }
            let prelude = convert::ahead(list, &pass, sources.bound, history.clone())?;
            let guides = prelude.guides();
            // (The targets are not named as a use of the list's: it is none,
            // and the layouts inside the list stay the title's.)
            list.rr.set_prelude(prelude);
            guides
        }
    };
    let [diffuse_albedo, specular_albedo, normals_roughness] = guides;
    Ok(Guides {
        diffuse_albedo,
        specular_albedo,
        normals_roughness,
    })
}

/// The pass a conversion left to its submission reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Latest {
    /// The targets its recording found, drawn to since or not.
    Picked,
    /// Those of another pass, submitted since.
    Another(gbuffer::Bound),
}

/// Which pass a dispatch of `frame` reads whose recording found `picked`,
/// where `found` is the latest one submitted ahead of it. Err: none.
///
/// Not [`fresh`]: the title's lists are recorded side by side, so one
/// submitted ahead of the dispatch's may have drawn the pass in a frame the
/// layer counts as a later one. The order of the submission is what makes it
/// the dispatch's.
fn reconcile(
    found: gbuffer::Found,
    picked: &gbuffer::Bound,
    frame: u64,
) -> Result<Latest, Fallback> {
    let now = found.pass()?;
    if now.frame.abs_diff(frame) > FRESH_FRAMES {
        return Err(Fallback::Stale);
    }
    Ok(if now.targets == picked.targets {
        Latest::Picked
    } else {
        Latest::Another(now)
    })
}

/// At the submission of `list`, with every list ahead of it submitted: what
/// the conversion `prelude` left to it reads, in the layouts those lists left
/// it in. The targets of another pass than the recording found are kept by
/// `list` from here on. Err: nothing can be read, and the conversion writes
/// the guides' defaults, for the caller to tell ([`prelude_skipped`]).
pub(crate) fn settle(list: &HostList, prelude: &Prelude) -> Result<Source, Fallback> {
    let render = prelude.render();
    let found = gbuffer::latest_submitted_for(render);
    match reconcile(found, &prelude.picked, prelude.frame)? {
        // Held since the recording.
        Latest::Picked => Source::of(prelude.reads.clone()),
        Latest::Another(pass) => {
            let (_, reads) = readable(&pass.targets, render)?;
            // Reject any replacement target that the dispatch list had already
            // written or transitioned on subresource 0 before recording its RR
            // evaluation: the prelude runs ahead of the dispatch list, so it
            // would otherwise read pre-modification contents.
            if reads
                .textures
                .iter()
                .any(|t| prelude.interfered_before_eval(t))
            {
                return Err(Fallback::Layout);
            }
            let source = Source::of(reads)?;
            for texture in source.held() {
                list.keep(&texture.texture);
            }
            list.hold(Box::new(source.held().clone()));
            Ok(source)
        }
    }
}

/// The tests that read or set this module's state take turns, and leave ray
/// reconstruction off.
#[cfg(test)]
pub(crate) struct Alone {
    _held: std::sync::MutexGuard<'static, ()>,
}

#[cfg(test)]
impl Alone {
    pub(crate) fn new() -> Alone {
        static ALONE: Mutex<()> = Mutex::new(());
        let held = ALONE.lock().unwrap_or_else(|e| e.into_inner());
        ask(None);
        start_again();
        Alone { _held: held }
    }

    /// As if everything it needs were there (no test has NGX).
    pub(crate) fn active(&self) {
        ASKED.store(ON, Relaxed);
        ACTIVE.store(true, Relaxed);
    }

    /// The frames counted as without it, for `why`, since the last report.
    pub(crate) fn fell_back(&self, why: Fallback) -> u64 {
        FELL_BACK[why.index()].load(Relaxed)
    }
}

#[cfg(test)]
impl Drop for Alone {
    fn drop(&mut self) {
        ask(None);
        start_again();
    }
}

#[cfg(test)]
mod hardware_test;

#[cfg(test)]
mod tests {
    use super::*;

    const RENDER: [u32; 2] = [2560, 1440];

    #[test]
    fn ready_from_requires_every_need_and_no_stop() {
        assert!(
            ready_from(true, true, true, true, false),
            "positive control"
        );
        for (asked, nvidia, dlss, available, stopped) in [
            (false, true, true, true, false),
            (true, false, true, true, false),
            (true, true, false, true, false),
            (true, true, true, false, false),
            (true, true, true, true, true),
        ] {
            assert!(
                !ready_from(asked, nvidia, dlss, available, stopped),
                "asked {asked}, nvidia {nvidia}, dlss {dlss}, available {available}, stopped {stopped}"
            );
        }
    }

    #[test]
    fn status_names_the_first_missing_need_then_whether_frames_get_it() {
        let on = Standing {
            asked: true,
            nvidia: true,
            dlss: true,
            available: true,
            stopped: false,
            running: true,
        };
        let key = |s| status_text(s).0;
        assert_eq!(key(on), "status.rr_on");
        assert_eq!(
            key(Standing {
                running: false,
                ..on
            }),
            "status.rr_waiting"
        );
        assert_eq!(
            key(Standing {
                stopped: true,
                ..on
            }),
            "status.rr_stopped"
        );
        assert_eq!(
            key(Standing {
                available: false,
                ..on
            }),
            "status.rr_no_runtime"
        );
        assert_eq!(key(Standing { dlss: false, ..on }), "status.rr_no_dlss");
        assert_eq!(
            key(Standing {
                nvidia: false,
                ..on
            }),
            "status.rr_no_rtx"
        );
        assert_eq!(key(Standing { asked: false, ..on }), "status.rr_off");
        // Of two missing, the one no setting changes comes first.
        assert_eq!(
            key(Standing {
                nvidia: false,
                dlss: false,
                ..on
            }),
            "status.rr_no_rtx"
        );
        assert_eq!(
            key(Standing {
                dlss: false,
                available: false,
                ..on
            }),
            "status.rr_no_dlss"
        );
    }

    #[test]
    fn frames_are_said_to_run_only_while_they_do() {
        let alone = Alone::new();
        alone.active();
        let running = || ACTIVE_RUNNING.load(Relaxed);
        assert!(!running(), "asked for, no frame yet");
        note_used();
        assert!(running());
        for frame in 1..WAITING_AFTER {
            fell_back(Fallback::NoGbuffer);
            assert!(running(), "{frame} frames without it");
        }
        fell_back(Fallback::NoGbuffer);
        assert!(!running(), "{WAITING_AFTER} in a row");
        // One frame with it starts the count anew.
        note_used();
        fell_back(Fallback::Stale);
        assert!(running());
        ask(Some(false));
        assert!(!running(), "turned off");
    }

    #[test]
    fn thirty_failures_in_a_row_stop_it_until_something_changes() {
        let alone = Alone::new();
        let stopped = || STOPPED_AFTER_FAILURES.load(Relaxed);
        let fail = |times: u32| (0..times).map(|_| evaluation_failed()).collect::<Vec<_>>();
        alone.active();
        assert_eq!(fail(29), [false; 29]);
        assert!(!stopped() && active());
        // A success between them starts the count anew.
        note_used();
        assert_eq!(fail(29), [false; 29]);
        gbuffer::submit_for_test(RENDER, 1);
        assert!(matches!(
            gbuffer::latest_submitted_for(RENDER),
            gbuffer::Found::Matched(_)
        ));
        assert_eq!(fail(1), [true], "the thirtieth");
        assert!(stopped() && !active() && !ACTIVE_RUNNING.load(Relaxed));
        assert!(
            matches!(gbuffer::latest_submitted_for(RENDER), gbuffer::Found::None),
            "let go"
        );

        // Asked what it is asked already: nothing changed.
        ask(Some(true));
        assert!(stopped());
        let changes: [(&str, fn()); 4] = [
            ("turned off and on", || {
                ask(Some(false));
                ask(Some(true));
            }),
            ("another size", on_size_changed),
            ("another swap chain", on_swap_chain_recreated),
            ("another upscaler", || {
                UPSCALER.store(u32::MAX, Relaxed);
                on_upscaler_changed();
            }),
        ];
        for (what, change) in changes {
            STOPPED_AFTER_FAILURES.store(true, Relaxed);
            EVAL_FAIL_STREAK.store(GIVE_UP_AFTER, Relaxed);
            change();
            assert!(!stopped(), "{what}");
            assert_eq!(EVAL_FAIL_STREAK.load(Relaxed), 0, "{what}");
        }
        // The same upscaler told again is no change.
        STOPPED_AFTER_FAILURES.store(true, Relaxed);
        on_upscaler_changed();
        assert!(stopped());
    }

    #[test]
    fn turning_it_off_and_a_new_swap_chain_forget_the_passes_at_once() {
        let alone = Alone::new();
        let changes: [(&str, fn()); 3] = [
            ("off", || ask(Some(false))),
            ("unset", || ask(None)),
            ("a new swap chain", on_swap_chain_recreated),
        ];
        for (what, change) in changes {
            alone.active();
            gbuffer::submit_for_test(RENDER, 7);
            assert!(
                matches!(
                    gbuffer::latest_submitted_for(RENDER),
                    gbuffer::Found::Matched(_)
                ),
                "{what}"
            );
            change();
            assert!(
                matches!(gbuffer::latest_submitted_for(RENDER), gbuffer::Found::None),
                "{what}"
            );
        }
        // Off: a list that was on its way leaves no pass.
        ask(Some(false));
        gbuffer::submit_for_test(RENDER, 8);
        assert!(matches!(
            gbuffer::latest_submitted_for(RENDER),
            gbuffer::Found::None
        ));
    }

    #[test]
    fn the_last_context_takes_the_passes_the_guides_and_what_is_told_of_them() {
        let alone = Alone::new();
        alone.active();
        gbuffer::submit_for_test(RENDER, 7);
        note_used();
        fell_back(Fallback::Stale);
        EVAL_FAIL_STREAK.store(3, Relaxed);
        let generation = convert::generation();
        on_last_context_destroyed();
        assert!(matches!(
            gbuffer::latest_submitted_for(RENDER),
            gbuffer::Found::None
        ));
        assert_ne!(convert::generation(), generation);
        assert!(!ACTIVE_RUNNING.load(Relaxed));
        let streaks = || {
            (
                FALLBACK_STREAK.load(Relaxed),
                EVAL_FAIL_STREAK.load(Relaxed),
            )
        };
        assert_eq!(streaks(), (0, 0));
        assert!(asked(), "what the settings ask stays");
        // Stopped by failures: it may start again with the next context.
        STOPPED_AFTER_FAILURES.store(true, Relaxed);
        on_last_context_destroyed();
        assert!(!STOPPED_AFTER_FAILURES.load(Relaxed));
    }

    #[test]
    fn a_pass_is_fresh_for_two_frames_and_never_ahead_of_the_dispatch() {
        for (drawn, now, is) in [
            (10, 10, true),
            (10, 11, true),
            (10, 12, true),
            (10, 13, false),
            (11, 10, false),
            (u64::MAX, 0, false),
            (0, u64::MAX, false),
        ] {
            assert_eq!(
                fresh(drawn, now),
                is,
                "drawn in {drawn}, dispatched in {now}"
            );
        }
    }

    #[test]
    fn only_the_graphics_queues_lists_may_write_the_guides() {
        // `D3D12_COMMAND_LIST_TYPE`: direct 0, bundle 1, compute 2, copy 3.
        assert!(on_graphics_queue(Some(0)));
        for kind in [Some(1), Some(2), Some(3), None] {
            assert!(!on_graphics_queue(kind), "{kind:?}");
        }
    }

    #[test]
    fn a_target_is_read_only_as_the_texture_it_was_bound_as() {
        let bound = gbuffer::Target {
            title: 0x100,
            host: 0x200,
            format: 28,
            size: RENDER,
        };
        let now = Facts {
            host: 0x200,
            size: RENDER,
            mip_levels: 1,
            deny_shader_resource: false,
        };
        let says = |now| usable(&bound, now, RENDER);
        assert_eq!(says(now), Ok(()), "positive control");
        assert_eq!(
            says(Facts {
                mip_levels: 5,
                ..now
            }),
            Ok(()),
            "its first level is read"
        );
        assert_eq!(says(Facts { host: 0x300, ..now }), Err(Fallback::Reused));
        assert_eq!(
            says(Facts {
                deny_shader_resource: true,
                ..now
            }),
            Err(Fallback::Conversion)
        );
        assert_eq!(
            says(Facts {
                mip_levels: 0,
                ..now
            }),
            Err(Fallback::Conversion)
        );
        assert_eq!(
            says(Facts {
                size: [2560, 1439],
                ..now
            }),
            Err(Fallback::Size)
        );
        assert_eq!(
            says(Facts {
                size: [1440, 2560],
                ..now
            }),
            Err(Fallback::Size)
        );
    }

    #[test]
    fn srgb_albedo_is_read_decoded_or_decoded_by_the_conversion() {
        // DXGI: 28 R8G8B8A8_UNORM, 29 R8G8B8A8_UNORM_SRGB.
        let takes = |formats: &'static [u32]| move |f| formats.contains(&f);
        assert_eq!(read_format(29, takes(&[28, 29])), Ok((29, false)));
        assert_eq!(read_format(29, takes(&[29])), Ok((29, false)));
        assert_eq!(
            read_format(29, takes(&[28])),
            Ok((28, true)),
            "encoded: the shader decodes"
        );
        assert_eq!(read_format(29, takes(&[])), Err(Fallback::Conversion));
        // The others are read as they were rendered or not at all.
        assert_eq!(read_format(28, takes(&[28])), Ok((28, false)));
        assert_eq!(read_format(28, takes(&[29])), Err(Fallback::Conversion));
    }

    /// A target the list neither moved nor wrote, submitted in `layout`.
    fn submitted_in(layout: u32) -> Seen {
        Seen {
            alias: false,
            own: None,
            written: false,
            submitted: Some(layout),
        }
    }

    /// `D3D12_BARRIER_LAYOUT`: common 0, generic read 1, render target 2,
    /// unordered access 3, depth write 4, shader resource 6, copy
    /// destination 8.
    #[test]
    fn a_list_converts_what_it_drew_from_the_layout_it_gave_it() {
        // When the list itself drew the pass, its own barrier decides,
        // whatever was submitted before.
        for other in [None, Some(0), Some(2), Some(LAYOUT_UNDEFINED)] {
            let own = |layout| Seen {
                own: Some(layout),
                submitted: other,
                ..submitted_in(0)
            };
            let at = |seen| place(true, false, seen);
            assert_eq!(
                at([own(2), own(3), own(8)]),
                Ok(Place::Inline([Some(2), Some(3), Some(8)]))
            );
            assert_eq!(at([own(0), own(1), own(6)]), Ok(Place::Inline([None; 3])));
            assert_eq!(
                at([own(6), own(6), own(4)]),
                Err(Fallback::Layout),
                "a depth layout"
            );
            // A second conversion in the same command list is refused
            // (no ExecuteCommandLists decay boundary between NGX and the
            // next enhanced barrier on the shared guides).
            assert_eq!(
                place(true, true, [own(2), own(3), own(8)]),
                Err(Fallback::Layout)
            );
            // An externally sourced pass (!drawn_here) is never converted
            // inline even when all three targets have local barriers: a
            // sibling list drawing another pass may be submitted ahead of
            // this list and would bypass prelude reconciliation.
            assert_eq!(
                place(false, false, [own(2), own(3), own(8)]),
                Err(Fallback::Layout),
                "externally sourced pass with all three locally moved must not convert inline"
            );
            assert_eq!(
                place(false, false, [own(0), own(1), own(6)]),
                Err(Fallback::Layout),
                "externally sourced pass with all three locally moved readable must not convert inline"
            );
        }
        // Drawn into and not moved since: a render target, though the lists
        // submitted so far left it readable.
        let drawn = Seen {
            written: true,
            ..submitted_in(6)
        };
        let moved = Seen {
            own: Some(1),
            ..drawn
        };
        assert_eq!(
            place(true, false, [drawn, moved, drawn]),
            Ok(Place::Inline([Some(2), None, Some(2)]))
        );
    }

    #[test]
    fn another_lists_pass_is_converted_at_the_submission_or_not_at_all() {
        let at = |seen| place(false, false, seen);
        // Any layout a compute shader's read can be had from.
        for layout in [0, 1, 2, 3, 6, 8] {
            assert_eq!(at([submitted_in(layout); 3]), Ok(Place::Prelude));
        }
        assert_eq!(at([submitted_in(4); 3]), Err(Fallback::Layout));
        // The list moved or wrote some or all of them: never converted inline
        // for an externally sourced pass, and the prelude cannot know local
        // layouts either, so conservatively fall back to SR.
        let still = submitted_in(6);
        let moved = Seen {
            own: Some(6),
            ..still
        };
        let written = Seen {
            written: true,
            ..still
        };
        for seen in [
            [moved, still, still],
            [still, moved, moved],
            [moved, moved, moved],
            [still, still, written],
            [moved, moved, written],
        ] {
            assert_eq!(at(seen), Err(Fallback::Layout), "{seen:?}");
        }
        // The list holds a conversion already.
        assert_eq!(place(false, true, [still; 3]), Err(Fallback::Layout));
    }

    #[test]
    fn a_target_in_no_layout_is_refused() {
        for (alias, why) in [(true, Fallback::Aliased), (false, Fallback::Layout)] {
            for submitted in [None, Some(LAYOUT_UNDEFINED)] {
                let gone = Seen {
                    alias,
                    submitted,
                    ..submitted_in(6)
                };
                for drawn_here in [false, true] {
                    let seen = [submitted_in(6), gone, submitted_in(6)];
                    assert_eq!(place(drawn_here, false, seen), Err(why));
                }
            }
            // By the list's own barrier on a locally drawn pass, though it was
            // submitted as readable.
            let discarded = Seen {
                alias,
                own: Some(LAYOUT_UNDEFINED),
                ..submitted_in(6)
            };
            assert_eq!(place(true, false, [discarded; 3]), Err(why));
            assert_eq!(place(false, false, [discarded; 3]), Err(Fallback::Layout));
        }
    }

    #[test]
    fn a_dispatch_without_a_usable_pass_is_turned_away() {
        let alone = Alone::new();
        let (list, _log) = crate::host::pix_test_support::mock_host_list();
        let ask = |kind, render, frame| preflight(&list, kind, render, frame, None).err();
        assert_eq!(
            ask(Some(0), RENDER, 5),
            Some(Fallback::Stopped),
            "not active"
        );
        alone.active();
        assert_eq!(ask(Some(0), RENDER, 5), Some(Fallback::NoGbuffer));
        gbuffer::submit_for_test(RENDER, 5);
        assert_eq!(
            ask(Some(2), RENDER, 5),
            Some(Fallback::Queue),
            "a compute list"
        );
        assert_eq!(ask(Some(0), [1920, 1080], 5), Some(Fallback::Size));
        assert_eq!(
            ask(Some(0), RENDER, 8),
            Some(Fallback::Stale),
            "three frames old"
        );
        assert_eq!(
            ask(Some(0), RENDER, 4),
            Some(Fallback::Stale),
            "of a later frame"
        );
        // Fresh and of the size, but its title textures are no live ones.
        assert_eq!(ask(Some(0), RENDER, 7), Some(Fallback::Reused));
        // The list bound the pass without a texture: the earlier one is not
        // its latest.
        list.rr.records_for(0);
        assert_eq!(gbuffer::note_bind(&list, &incomplete_bind()), None);
        assert_eq!(ask(Some(0), RENDER, 7), Some(Fallback::NoGbuffer));
        // Its own pass is, and the one it is asked about.
        list.rr
            .note_gbuffer(gbuffer::candidate_for_test(RENDER), 9, list.id());
        assert_eq!(ask(Some(0), RENDER, 7), Some(Fallback::Stale));
        assert_eq!(ask(Some(0), RENDER, 9), Some(Fallback::Reused));
    }

    /// A pass drawn in `frame` into targets of its own for each `base`.
    fn pass_of(base: usize, frame: u64) -> gbuffer::OnList {
        let mut events = gbuffer::OnList::default();
        events.drew(gbuffer::candidate_at_for_test(base, RENDER), frame, 1);
        events
    }

    /// The bind of the pass at `RENDER` without a texture.
    fn incomplete_bind() -> gbuffer::Bind {
        let mut bind = gbuffer::Bind::default();
        for format in PASS.formats {
            bind.push(gbuffer::Target {
                format,
                size: RENDER,
                ..Default::default()
            });
        }
        bind
    }

    #[test]
    fn the_submission_reads_the_pass_that_is_the_latest_there() {
        let alone = Alone::new();
        alone.active();
        let latest = || gbuffer::latest_submitted_for(RENDER);
        gbuffer::submitted(&pass_of(0x1000, 10), 1);
        let picked = latest().pass().expect("the recording's");
        let says = || reconcile(latest(), &picked, 10);
        assert_eq!(says(), Ok(Latest::Picked), "nothing submitted since");
        // Drawn to again since: the same targets, held already.
        gbuffer::submitted(&pass_of(0x1000, 11), 2);
        assert_eq!(says(), Ok(Latest::Picked));

        gbuffer::submitted(&pass_of(0x9000, 10), 3);
        let another = latest().pass().expect("another pass");
        assert_ne!(another.targets, picked.targets);
        assert_eq!(says(), Ok(Latest::Another(another)));
        // Its title textures are no live ones: nothing to read.
        assert_eq!(
            readable(&another.targets, RENDER).err(),
            Some(Fallback::Reused)
        );
        // One target of the three is another texture: another pass.
        let mut one = picked;
        one.targets[SPECULAR].host += 1;
        assert_eq!(
            reconcile(gbuffer::Found::Matched(one), &picked, 10),
            Ok(Latest::Another(one))
        );
    }

    #[test]
    fn a_pass_lost_since_the_recording_is_not_read_at_the_submission() {
        let alone = Alone::new();
        alone.active();
        let latest = || gbuffer::latest_submitted_for(RENDER);
        gbuffer::submitted(&pass_of(0x1000, 10), 1);
        let picked = latest().pass().expect("the recording's");
        let says = |frame| reconcile(latest(), &picked, frame);
        // Two frames either way: lists recorded side by side.
        for (frame, verdict) in [
            (8, Ok(Latest::Picked)),
            (12, Ok(Latest::Picked)),
            (7, Err(Fallback::Stale)),
            (13, Err(Fallback::Stale)),
        ] {
            assert_eq!(says(frame), verdict, "dispatched in {frame}");
        }
        // A list ahead bound the pass without its targets.
        let (list, _log) = crate::host::pix_test_support::mock_host_list();
        list.rr.records_for(0);
        assert_eq!(gbuffer::note_bind(&list, &incomplete_bind()), None);
        gbuffer::submitted(&list.rr.gbuffer_events().expect("the bind"), 2);
        assert_eq!(says(10), Err(Fallback::NoGbuffer));
        // Only a pass of another size is there.
        gbuffer::submit_for_test([1024; 2], 10);
        assert_eq!(says(10), Err(Fallback::Size));
    }

    #[test]
    fn a_frame_without_guides_of_its_own_restarts_only_its_features_history_once() {
        let _alone = Alone::new();
        let feature_a = HistoryToken::new();
        let feature_b = HistoryToken::new();
        assert!(!feature_a.take_dirty(), "nothing happened");
        assert!(!feature_b.take_dirty(), "nothing happened");

        // Context A skips a prelude twice: only A's token is marked dirty.
        let prelude_a = feature_a.clone();
        prelude_skipped(&prelude_a, format_args!("a test"));
        prelude_skipped(&prelude_a, format_args!("a test"));
        // Interleaved context B must not see or clear A's dirty reset.
        assert!(!feature_b.take_dirty(), "context B must not steal context A's reset");
        // Context A consumes its reset once.
        assert!(feature_a.take_dirty());
        assert!(!feature_a.take_dirty(), "told once");
        // Super resolution fallback does not mark any RR feature's token.
        fell_back(Fallback::Stale);
        assert!(!feature_a.take_dirty());
        assert!(!feature_b.take_dirty());
    }

    #[test]
    fn a_list_has_work_of_ray_reconstructions_until_it_is_cleared() {
        let (list, _log) = crate::host::pix_test_support::mock_host_list();
        list.rr.records_for(0);
        assert!(!list.rr.has_work(), "every list is told whose it is");
        list.rr
            .note_gbuffer(gbuffer::candidate_for_test(RENDER), 1, list.id());
        assert!(list.rr.has_work());
        // One submission may name the list again: its work stays.
        for _ in 0..2 {
            assert!(list.rr.gbuffer_events().is_some());
            assert!(list.rr.has_work());
        }
        list.rr.clear();
        assert!(!list.rr.has_work() && list.rr.gbuffer_events().is_none());
        list.rr.note_inline_conversion();
        assert!(list.rr.has_work());
        list.rr.clear();
        assert!(!list.rr.has_work());
    }

    #[test]
    fn report_lists_used_and_nonzero_fallbacks_only() {
        let none = Counts {
            used: 0,
            fell_back: [0; Fallback::COUNT],
            no_camera: 0,
            preludes_skipped: 0,
        };
        let mut line = String::new();
        write_report(&mut line, false, &none);
        assert!(line.is_empty(), "not asked and nothing counted: {line:?}");
        write_report(&mut line, true, &none);
        assert_eq!(line, "ray reconstruction: 0 frames with it");

        let mut fell_back = [0; Fallback::COUNT];
        fell_back[Fallback::Stale.index()] = 2;
        fell_back[Fallback::Refused.index()] = 1;
        let counts = Counts {
            used: 118,
            fell_back,
            no_camera: 3,
            preludes_skipped: 4,
        };
        let mut line = String::from("frames: 120");
        write_report(&mut line, true, &counts);
        assert_eq!(
            line,
            "frames: 120; ray reconstruction: 118 frames with it, without it: G-buffer pass of another frame \
             2 frames, NGX refused the feature 1 frames, 3 frames without the camera, 4 frames without guides \
             of their own"
        );
    }

    #[test]
    fn the_report_counts_frames_not_binds() {
        let _alone = Alone::new();
        let mut line = String::new();
        report_into(&mut line);
        line.clear();
        // A bind that lacks its textures is no frame without ray
        // reconstruction: the dispatch is, if it finds no pass.
        let mut bind = gbuffer::Bind::default();
        for format in PASS.formats {
            bind.push(gbuffer::Target {
                format,
                ..Default::default()
            });
        }
        let (list, _log) = crate::host::pix_test_support::mock_host_list();
        assert_eq!(gbuffer::note_bind(&list, &bind), None);
        report_into(&mut line);
        assert_eq!(line, "");
        fell_back(Fallback::RingFull);
        report_into(&mut line);
        assert_eq!(
            line,
            "ray reconstruction: 0 frames with it, without it: guide views all in flight 1 frames"
        );
        line.clear();
        report_into(&mut line);
        assert_eq!(line, "", "counted once");
    }

    #[test]
    fn fallback_indices_follow_all() {
        for (i, why) in Fallback::ALL.iter().enumerate() {
            assert_eq!(why.index(), i, "{why:?}");
        }
    }
}
