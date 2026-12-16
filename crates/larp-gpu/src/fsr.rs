//! AMD FSR in place of the title's FidelityFX upscaler: the second answer
//! of [`crate::dlss`], whose four entry points pass a context made for FSR
//! here. The title's descriptions are FidelityFX's public API, the same
//! structures AMD's PC runtime takes ([`crate::ffx`]), so FSR is the title's
//! own calls passed on with what names the console replaced by the host's:
//! the backend description, the command list and the resources.
//!
//! The runtime picks the newest upscaler the card has (FSR 4 on the AMD
//! cards that have it, else FSR 3.1); [`version`] says which.
//!
//! The third answer of [`crate::dlss`], DittoSR, is the same path on its
//! own runtime ([`ffx::Library::Ditto`]): a context remembers the runtime
//! that made it, and its queries and dispatches go to that one.
//!
//! AMD's documents ask that every input be readable by a compute shader
//! when the dispatch is recorded, and the output writable
//! (`super-resolution-upscaler.md`, "Input resources"). A title texture's
//! host texture is driven by enhanced barriers alone (`crate::barriers`),
//! and is in the layout the title's barriers leave it in: the state the
//! title states in the description. So each resource is stated as the
//! title states it where that holds the read or unordered access the
//! runtime needs; one stated without (the title's reactive and
//! transparency masks, left as its mask pass wrote them,
//! `gctx_ffx_dispatch_pass_q`) is moved for the
//! dispatch and back by a transition of the title's kind
//! ([`crate::barriers::title_transition`]), once however many places name it
//! ([`moves`]). A view the title placed in another texture's memory is
//! brought up to date before any of those ([`Placed`]). Not known, the SDK having no
//! backend source: whether the runtime records barriers of its own on what
//! it is handed.

use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex, OnceLock};

use windows::core::Interface;

use crate::ffx::{self, Header};
use crate::object::This;

/// `ffxCreateContextDescUpscale`.
#[repr(C)]
#[derive(Clone, Copy)]
struct CreateUpscale {
    header: Header,
    flags: u32,
    max_render: [u32; 2],
    max_upscale: [u32; 2],
    message: Option<Message>,
}

/// `ffxCreateContextDescUpscaleVersion`: the version of the headers the
/// descriptions' layout is from.
#[repr(C)]
struct UpscaleVersion {
    header: Header,
    version: u32,
}

/// `ffxApiMessage`.
type Message = unsafe extern "C" fn(kind: u32, text: *const u16);

/// `ffxDispatchDescUpscale` (its booleans as bytes, as the title writes
/// them).
#[repr(C)]
#[derive(Clone, Copy)]
struct DispatchUpscale {
    header: Header,
    command_list: *mut c_void,
    /// Colour, depth, motion vectors, exposure, reactive, transparency and
    /// composition, output.
    resources: [ffx::Resource; RESOURCE_COUNT],
    jitter: [f32; 2],
    vectors_scale: [f32; 2],
    render: [u32; 2],
    upscale: [u32; 2],
    sharpen: u8,
    sharpness: f32,
    frame_ms: f32,
    pre_exposure: f32,
    reset: u8,
    planes: [f32; 2],
    fov: f32,
    meters: f32,
    flags: u32,
}

const _: () = {
    assert!(std::mem::size_of::<ffx::Resource>() == 0x30);
    assert!(std::mem::size_of::<CreateUpscale>() == 0x30);
    assert!(std::mem::offset_of!(DispatchUpscale, jitter) == 0x168);
    assert!(std::mem::offset_of!(DispatchUpscale, sharpness) == 0x18C);
    assert!(std::mem::offset_of!(DispatchUpscale, reset) == 0x198);
    assert!(std::mem::size_of::<DispatchUpscale>() == 0x1B0);
};

const RESOURCE_COUNT: usize = 7;
const DEPTH: usize = 1;
const MOTION_VECTORS: usize = 2;
const OUTPUT: usize = 6;
/// Colour, depth, motion vectors and output must all have host resources.
const REQUIRED: [usize; 4] = [0, DEPTH, MOTION_VECTORS, OUTPUT];

/// What the runtime reads the resource at place `i` as.
fn slot(i: usize) -> ffx::Slot {
    match i {
        DEPTH => ffx::Slot::Depth,
        MOTION_VECTORS => ffx::Slot::MotionVectors,
        _ => ffx::Slot::Color,
    }
}

fn missing_slots<'a, T>(
    host: &[Option<T>; RESOURCE_COUNT],
    slots: &'a mut [usize; REQUIRED.len()],
) -> &'a [usize] {
    let mut count = 0;
    for i in REQUIRED {
        if host[i].is_none() {
            slots[count] = i;
            count += 1;
        }
    }
    &slots[..count]
}

/// The optional masks by their place: exposure, reactive, and transparency
/// and composition. The runtime runs without each, so a dispatch whose
/// title named one that has no host copy, or only an out of date one
/// ([`readable`]), goes on without it.
const OPTIONAL: [usize; 3] = [3, 4, 5];

/// Whether an input is a view the title placed in the memory of another
/// texture (`crate::resource::alias_of`). On the host it is a texture of its
/// own, which a copy brings up to date (`crate::texture::alias`). It rests in
/// the common layout, which holds both that copy's write and a shader's read,
/// and the title's barriers do not name it: it is never moved for a dispatch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Placed {
    No,
    /// Holds what the host wrote to the texture it is placed in.
    Current,
    /// The copy could not be made: it holds something older.
    Stale,
}

/// Brings input `resource` up to date if it is a placed view. The copy is
/// recorded here, so this comes before any input is moved.
fn place(list: &crate::host::HostList, resource: This) -> Placed {
    match crate::resource::alias_of(resource) {
        None => Placed::No,
        Some(source) if crate::texture::alias(list, resource, source) => Placed::Current,
        Some(_) => Placed::Stale,
    }
}

/// The resources a dispatch reads and writes of those the title `named`:
/// without any placed input whose copy could not be made ([`Placed::Stale`],
/// whose old contents would mark the wrong pixels in an optional mask or
/// corrupt a required input, so a stale required input skips the dispatch and
/// resets history), and without any optional mask that names the output
/// resource (which cannot be both a compute-read input and an unordered-access
/// output at once).
fn readable(named: &[This; RESOURCE_COUNT], placed: &[Placed; RESOURCE_COUNT]) -> [This; RESOURCE_COUNT] {
    let out = named[OUTPUT];
    std::array::from_fn(|i| {
        if i != OUTPUT && placed[i] == Placed::Stale {
            std::ptr::null()
        } else if OPTIONAL.contains(&i) && !out.is_null() && named[i] == out {
            std::ptr::null()
        } else {
            named[i]
        }
    })
}

/// Phase-two host resource lookup over already-prepared inputs: consumes only
/// resources whose alias copies ran in phase one (`place`) and never retries a
/// failed copy ([`Placed::Stale`]).
fn resolve_prepared<T>(
    read: &[This; RESOURCE_COUNT],
    placed: &[Placed; RESOURCE_COUNT],
    mut output: impl FnMut(This) -> Option<T>,
    mut input: impl FnMut(This, bool) -> Option<T>,
) -> [Option<T>; RESOURCE_COUNT] {
    std::array::from_fn(|i| {
        let resource = read[i];
        if resource.is_null() {
            return None;
        }
        match (i, placed[i]) {
            (OUTPUT, _) => output(resource),
            (_, Placed::Current) => input(resource, true),
            (_, Placed::No) => input(resource, false),
            (_, Placed::Stale) => None,
        }
    })
}

/// The frame-generation handoff for a dispatched FSR frame: preserves the
/// title's original camera planes and field of view so an infinite far plane
/// retains its identity when matched against the title's camera
/// (`crate::dlssfg::View::of_dispatch`), while `d` carries any finite surrogate
/// required by a non-infinite FSR context.
fn frame_gen_dispatch(
    title: &DispatchUpscale,
    d: &DispatchUpscale,
    ctx_flags: u32,
) -> crate::dlssfg::Dispatched {
    crate::dlssfg::Dispatched {
        depth: title.resources[DEPTH].resource as This,
        vectors: title.resources[MOTION_VECTORS].resource as This,
        render: title.render,
        upscale: title.upscale,
        vectors_scale: d.vectors_scale,
        jitter: d.jitter,
        reset: d.reset != 0,
        planes: title.planes,
        fov: title.fov,
        depth_inverted: ctx_flags & DEPTH_INVERTED != 0,
        vectors_jittered: ctx_flags & MV_JITTERED != 0,
        vectors_at_output: ctx_flags & DISPLAY_RESOLUTION_MV != 0,
    }
}

/// The `FfxApiResourceState` the runtime needs the resource at place `i` in.
fn needs(i: usize) -> u32 {
    if i == OUTPUT { ffx::STATE_UNORDERED_ACCESS } else { ffx::STATE_COMPUTE_READ }
}

/// A title texture moved for a dispatch, and back after it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Move {
    resource: This,
    /// `FfxApiResourceState`s.
    from: u32,
    to: u32,
}

/// The moves a dispatch needs: one for each texture whose state as the title
/// `stated` it does not hold the runtime's use, whatever number of places
/// name it, so that it is moved once and put back once. The first place that
/// needs the move says from which state. A placed view is not moved
/// ([`Placed`]), nor a resource with no host copy (`has_host`).
fn moves(
    named: &[This; RESOURCE_COUNT],
    stated: &[u32; RESOURCE_COUNT],
    placed: &[Placed; RESOURCE_COUNT],
    has_host: impl Fn(This) -> bool,
) -> [Option<Move>; RESOURCE_COUNT] {
    let mut moves = [None::<Move>; RESOURCE_COUNT];
    for i in 0..RESOURCE_COUNT {
        let resource = named[i];
        if resource.is_null()
            || placed[i] != Placed::No
            || stated[i] & needs(i) != 0
            || moves.iter().flatten().any(|m| m.resource == resource)
            || !has_host(resource)
        {
            continue;
        }
        moves[i] = Some(Move { resource, from: stated[i], to: needs(i) });
    }
    moves
}

/// The state the resource at place `i` is in for the runtime: the one it was
/// moved to, at every place that names it; a placed view in the read its
/// layout holds; else as the title `stated` it.
fn state_at(
    i: usize,
    named: &[This; RESOURCE_COUNT],
    stated: &[u32; RESOURCE_COUNT],
    placed: &[Placed; RESOURCE_COUNT],
    moves: &[Option<Move>; RESOURCE_COUNT],
) -> u32 {
    if placed[i] != Placed::No {
        return needs(i);
    }
    moves.iter().flatten().find(|m| m.resource == named[i]).map_or(stated[i], |m| m.to)
}

/// For each of [`OPTIONAL`], whether the title named a resource there that
/// the runtime is not given.
fn missing_optional_slots<T>(named: &[This; RESOURCE_COUNT], host: &[Option<T>; RESOURCE_COUNT]) -> [bool; OPTIONAL.len()] {
    OPTIONAL.map(|i| !named[i].is_null() && host[i].is_none())
}

/// `FFX_UPSCALE_ENABLE_*` create flags the frame generation is told.
const DISPLAY_RESOLUTION_MV: u32 = 1 << 1;
const MV_JITTERED: u32 = 1 << 2;
const DEPTH_INVERTED: u32 = 1 << 3;
/// The title's depth has an infinite far plane
/// (`FFX_UPSCALE_ENABLE_DEPTH_INFINITE`, 0x10).
const DEPTH_INFINITE: u32 = 1 << 4;
/// FSR's optional automatic exposure adjustment (`FFX_UPSCALE_ENABLE_AUTO_EXPOSURE`, 0x20).
const AUTO_EXPOSURE: u32 = 1 << 5;
/// The runtime checks the descriptions it is given and says what it finds
/// through the message callback (`FFX_UPSCALE_ENABLE_DEBUG_CHECKING`, 0x80).
const DEBUG_CHECKING: u32 = 1 << 7;

/// The flags a context is made with: the title's, without automatic
/// exposure on AMD's runtime when `disable_auto_exposure`
/// (`LARP_FSR_AUTO_EXPOSURE=0`), and with AMD's debug checker when
/// `debug_checking` (diagnostics builds).
fn create_flags(title_flags: u32, library: ffx::Library, disable_auto_exposure: bool, debug_checking: bool) -> u32 {
    let mut flags = title_flags;
    if library == ffx::Library::Amd && disable_auto_exposure {
        flags &= !AUTO_EXPOSURE;
    }
    if library == ffx::Library::Amd && debug_checking {
        flags |= DEBUG_CHECKING;
    }
    flags
}

/// The variable that pins one of the upscaler versions AMD's runtime offers.
const VERSION_VAR: &str = "LARP_FSR_VERSION";

static WITHOUT_AUTO_EXPOSURE: OnceLock<bool> = OnceLock::new();
static PRE_EXPOSURE: OnceLock<Option<f32>> = OnceLock::new();

/// `LARP_FSR_AUTO_EXPOSURE` turns the title's automatic exposure off only
/// with an off word; unset, empty or any other value keeps the title's flag.
fn parse_without_auto_exposure(value: Option<&str>) -> bool {
    larp_core::switch::asked_in("LARP_FSR_AUTO_EXPOSURE", value.map(std::ffi::OsStr::new)) == Some(false)
}

fn without_auto_exposure() -> bool {
    *WITHOUT_AUTO_EXPOSURE.get_or_init(|| {
        parse_without_auto_exposure(std::env::var("LARP_FSR_AUTO_EXPOSURE").ok().as_deref())
    })
}

fn parse_pre_exposure(value: Option<&str>) -> Option<f32> {
    value?
        .trim()
        .parse::<f32>()
        .ok()
        .filter(|value| value.is_finite() && *value > 0.0)
}

fn pre_exposure_override() -> Option<f32> {
    *PRE_EXPOSURE
        .get_or_init(|| parse_pre_exposure(std::env::var("LARP_FSR_PRE_EXPOSURE").ok().as_deref()))
}

/// The far plane a context made with `flags` takes its depth to have.
fn far_plane(flags: u32) -> ffx::FarPlane {
    if flags & DEPTH_INFINITE != 0 { ffx::FarPlane::Infinite } else { ffx::FarPlane::Finite }
}

/// The dispatch's scalars made ones the runtime can use ([`crate::ffx`]'s
/// sanitizers) on a context of `far_plane`, the pre-exposure being
/// `pre_exposure_override` when given. True when one of them was malformed
/// (not finite, or of a sign or size none has).
fn sanitize_dispatch_scalars(d: &mut DispatchUpscale, far_plane: ffx::FarPlane, pre_exposure_override: Option<f32>) -> bool {
    let (jitter, odd_jitter) = ffx::sanitize_jitter(d.jitter);
    let (vectors_scale, odd_scale) = ffx::sanitize_motion_scale(d.vectors_scale);
    let (frame_ms, odd_frame_ms) = ffx::sanitize_frame_ms(d.frame_ms);
    let (planes, odd_planes) = ffx::sanitize_camera_planes(d.planes, far_plane);
    let (fov, odd_fov) = ffx::sanitize_fov(d.fov);
    let (meters, odd_meters) = ffx::sanitize_meters(d.meters);
    let (pre_exposure, odd_pre_exposure) = match pre_exposure_override {
        Some(v) => (v, false),
        None => ffx::sanitize_pre_exposure(d.pre_exposure),
    };
    d.jitter = jitter;
    d.vectors_scale = vectors_scale;
    d.frame_ms = frame_ms;
    d.planes = planes;
    d.fov = fov;
    d.meters = meters;
    d.pre_exposure = pre_exposure;
    odd_jitter || odd_scale || odd_frame_ms || odd_planes || odd_fov || odd_meters || odd_pre_exposure
}

/// Each runtime's answer ([`ffx::Library`]), at the first ask.
static PREPARED: [OnceLock<Result<String, String>>; 2] = [const { OnceLock::new() }; 2];

/// Makes a runtime ready ([`crate::ffx::prepare`]) and checks that it
/// offers an upscaler on the host device. Ok: the line to print; Err: why
/// it is not used.
pub fn prepare(library: ffx::Library) -> Result<String, String> {
    PREPARED[library as usize]
        .get_or_init(|| {
            let line = ffx::prepare(library)?;
            if ffx::versions(library, ffx::CREATE_UPSCALE).is_empty() {
                return Err(format!("the FidelityFX runtime offers no upscaler on this device ({line})"));
            }
            Ok(line)
        })
        .clone()
}

/// The runtime can answer: [`prepare`] found it and an upscaler.
pub fn ready(library: ffx::Library) -> bool {
    PREPARED[library as usize].get().is_some_and(Result::is_ok)
}

/// The version the last context made runs, as the runtime names it.
static RUNNING: [Mutex<Option<String>>; 2] = [const { Mutex::new(None) }; 2];

/// The version that answers: the one the last context made runs, else the
/// newest the runtime offers (the one it picks).
pub fn version(library: ffx::Library) -> Option<String> {
    let running = RUNNING[library as usize].lock().unwrap_or_else(|e| e.into_inner()).clone();
    running.or_else(|| {
        if ready(library) { ffx::versions(library, ffx::CREATE_UPSCALE).into_iter().next().map(|v| v.1) } else { None }
    })
}

/// The runtime's context. Destroyed when the last share goes: the title's
/// context's, and each host list's that recorded a dispatch of it
/// ([`crate::host::HostList::hold`]), let go once it has run: the runtime
/// releases its resources at once.
struct Runtime {
    /// The runtime that made it.
    library: ffx::Library,
    /// One caller at a time (`crate::ffx::Api`).
    context: Mutex<ffx::Context>,
}

// SAFETY: the runtime's handle, used under its lock.
unsafe impl Send for Runtime {}
// SAFETY: as above.
unsafe impl Sync for Runtime {}

impl Drop for Runtime {
    fn drop(&mut self) {
        let Some(api) = ffx::api(self.library) else { return };
        let context = self.context.get_mut().unwrap_or_else(|e| e.into_inner());
        // SAFETY: a context the runtime made, used by nothing still to run.
        let result = unsafe { (api.destroy)(context, std::ptr::null()) };
        if result != ffx::OK {
            tracing::warn!(result, upscaler = self.library.name(), "upscaler: a FidelityFX context could not be destroyed");
        }
        DESTROYED.fetch_add(1, Relaxed);
    }
}

/// The FSR side of a context the title made: the runtime's, if it made one.
pub(crate) struct Context {
    runtime: Option<Arc<Runtime>>,
    /// The title's dispatches so far, those that recorded nothing included.
    dispatches: AtomicU64,
    /// Whether the next dispatch can reproject from the last one; read and
    /// written under the runtime context lock.
    history: ffx::History,
}

impl Context {
    fn new(runtime: Option<Arc<Runtime>>) -> Self {
        Self { runtime, dispatches: AtomicU64::new(0), history: ffx::History::default() }
    }
}

/// Since the start: contexts made and destroyed, and refused.
static CREATED: AtomicU64 = AtomicU64::new(0);
static DESTROYED: AtomicU64 = AtomicU64::new(0);
static REFUSED: AtomicU64 = AtomicU64::new(0);
/// Since the last report: dispatches recorded, failed, with nothing
/// recorded (no host list, resource or context), and recorded with the
/// history reset (asked by the title, or the dispatch before never ran).
static EVALUATED: AtomicU64 = AtomicU64::new(0);
static FAILED: AtomicU64 = AtomicU64::new(0);
static SKIPPED: AtomicU64 = AtomicU64::new(0);
static RESETS: AtomicU64 = AtomicU64::new(0);
/// Diagnostics, since the last report: dispatches with a scalar replaced
/// ([`sanitize_dispatch_scalars`]), and with an optional mask the title
/// named that the runtime was not given, by [`OPTIONAL`] place.
#[cfg(feature = "diagnostics")]
static SANITIZED_SCALARS: AtomicU64 = AtomicU64::new(0);
#[cfg(feature = "diagnostics")]
static MISSING_OPTIONAL: [AtomicU64; OPTIONAL.len()] = [const { AtomicU64::new(0) }; OPTIONAL.len()];

/// The runtime's messages, the first 50.
unsafe extern "C" fn message(kind: u32, text: *const u16) {
    static SAID: AtomicU64 = AtomicU64::new(0);
    if text.is_null() || SAID.fetch_add(1, Relaxed) >= 50 {
        return;
    }
    let mut len = 0;
    // SAFETY: the runtime passes a terminated string, valid for the call.
    while unsafe { text.add(len).read() } != 0 {
        len += 1;
    }
    // SAFETY: `len` characters, read above.
    let text = String::from_utf16_lossy(unsafe { std::slice::from_raw_parts(text, len) });
    let kind = if kind == 0 { "error" } else { "warning" };
    tracing::warn!(kind, "upscaler: the FidelityFX runtime says: {}", text.trim_end());
}

/// The version description in the chain of the title's creation, if it has
/// one.
fn title_version(desc: *const u8) -> Option<u32> {
    // SAFETY: the title's description, its header first.
    let mut next = unsafe { desc.cast::<Header>().read_unaligned() }.next;
    // (The title chains two: its console backend's and the version.)
    for _ in 0..8 {
        if next.is_null() {
            return None;
        }
        // SAFETY: a description of the title's chain.
        let header = unsafe { next.read_unaligned() };
        if header.kind == ffx::CREATE_UPSCALE_VERSION {
            // SAFETY: `ffxCreateContextDescUpscaleVersion`.
            return Some(unsafe { next.cast::<UpscaleVersion>().read_unaligned() }.version);
        }
        next = header.next;
    }
    None
}

/// The title's `ffxCreateContextDescUpscale` made on the PC runtime: its
/// flags and sizes, its version description, the host device's backend in
/// place of its console's, and a message callback of ours (the title gives
/// none). Returns the context and the runtime's result; a refused context
/// has no runtime, and its dispatches record nothing.
pub(crate) fn create(library: ffx::Library, desc: *const u8) -> (Context, u32) {
    let _zone = larp_tracy::zone!("upscaler: FidelityFX context");
    let name = library.name();
    // SAFETY: the title's description of this type.
    let title = unsafe { desc.cast::<CreateUpscale>().read_unaligned() };
    let refused = |why: &str, result: u32| {
        REFUSED.fetch_add(1, Relaxed);
        tracing::error!(
            result,
            "{name}: the title's upscaler context was not made: {why}; its dispatches record nothing and the output \
             keeps what it had"
        );
        (Context::new(None), if result == ffx::OK { ffx::ERROR } else { result })
    };
    let Some(api) = ffx::api(library) else { return refused("no FidelityFX runtime", ffx::ERROR) };
    let Some(backend) = ffx::backend() else { return refused("no host device", ffx::ERROR) };
    let version = title_version(desc);
    let flags = create_flags(title.flags, library, without_auto_exposure(), cfg!(feature = "diagnostics"));
    // (DittoSR offers no choice of version.)
    let offered =
        if library == ffx::Library::Amd { ffx::versions(library, ffx::CREATE_UPSCALE) } else { Vec::new() };
    let requested = std::env::var(VERSION_VAR).ok();
    let pinned = ffx::resolve_version_override(name, VERSION_VAR, library, requested.as_deref(), &offered);
    // (What the context takes of the card is in no pool of the account:
    // the system's figures around its making say it.)
    let memory = |when| {
        if let Some(host) = crate::host::host() {
            host.log_video_memory(when);
        }
    };
    // The runtime's result of the last attempt, for a refusal.
    let mut last = ffx::OK;
    memory("right before the upscaler's FidelityFX context is made");
    let made = ffx::create_context_with_fallback(name, VERSION_VAR, library, pinned.as_ref(), &offered, |override_id| {
        // Each attempt's chain lives in this call's frame: creation, the
        // host backend, the title's version description if it gave one,
        // and the provider to pin if one is asked.
        let mut backend = backend;
        let mut override_desc =
            override_id.map(|id| ffx::OverrideVersion { header: Header::new(ffx::OVERRIDE_VERSION), version: id });
        let override_next = override_desc.as_mut().map_or(std::ptr::null_mut(), |o| std::ptr::from_mut(&mut o.header));
        let mut version_desc = version
            .map(|version| UpscaleVersion { header: Header { kind: ffx::CREATE_UPSCALE_VERSION, next: override_next }, version });
        backend.header.next = version_desc.as_mut().map_or(override_next, |v| std::ptr::from_mut(&mut v.header));
        let mut create = CreateUpscale {
            header: Header { kind: ffx::CREATE_UPSCALE, next: &mut backend.header },
            flags,
            max_render: title.max_render,
            max_upscale: title.max_upscale,
            message: Some(message as Message),
        };
        let mut context: ffx::Context = std::ptr::null_mut();
        // SAFETY: the runtime's call with a chain of our descriptions, all
        // in this frame and alive for the call.
        let result = unsafe { (api.create)(&mut context, &mut create.header, std::ptr::null()) };
        last = result;
        // (A refusal leaves no context to destroy: the runtime clears the
        // handle on entry and stores one only when it returns OK, and by
        // then it may have freed the provider a destruction would go through.)
        if result == ffx::OK && !context.is_null() { Ok(context) } else { Err(format!("FidelityFX result {result}")) }
    });
    memory("right after the upscaler's FidelityFX context is made");
    let mut context = match made {
        Ok(context) => context,
        Err(why) => return refused(&format!("the runtime refused it ({why})"), last),
    };
    CREATED.fetch_add(1, Relaxed);
    let running = ffx::provider(library, &mut context);
    tracing::info!(
        flags = format_args!("{:#x}", flags),
        title_flags = format_args!("{:#x}", title.flags),
        auto_exposure = flags & AUTO_EXPOSURE != 0,
        pre_exposure = if library == ffx::Library::Amd {
            pre_exposure_override()
        } else {
            None
        },
        max_render = format_args!("{}x{}", title.max_render[0], title.max_render[1]),
        max_upscale = format_args!("{}x{}", title.max_upscale[0], title.max_upscale[1]),
        headers = version.map_or("none".to_owned(), |v| format!("{}.{}.{}", v >> 22, (v >> 12) & 0x3FF, v & 0xFFF)),
        runs = running.as_deref().unwrap_or("?"),
        "{name}: the title's upscaler context made"
    );
    *RUNNING[library as usize].lock().unwrap_or_else(|e| e.into_inner()) = running;
    (Context::new(Some(Arc::new(Runtime { library, context: Mutex::new(context) }))), ffx::OK)
}

/// `ffxQuery` on an FSR context: the jitter phase count, jitter offset and
/// memory queries passed to the runtime on its context, with no chain (each
/// is a header, plain values and out pointers into the title's memory).
/// None: not passed (no runtime context, or another query), for
/// [`crate::dlss::query`] to answer.
pub(crate) fn query(ctx: &Context, desc: *mut u8) -> Option<u32> {
    let runtime = ctx.runtime.as_ref()?;
    let api = ffx::api(runtime.library)?;
    // SAFETY: the title's description, its header first.
    let kind = unsafe { desc.cast::<Header>().read_unaligned() }.kind;
    let size = match kind {
        ffx::QUERY_UPSCALE_JITTER_PHASE_COUNT => 0x20,
        ffx::QUERY_UPSCALE_JITTER_OFFSET => 0x28,
        ffx::QUERY_UPSCALE_GPU_MEMORY => 0x18,
        _ => return None,
    };
    let mut copy = [0u64; 5];
    // SAFETY: the title's description of `size` bytes, into ours of 40.
    unsafe { std::ptr::copy_nonoverlapping(desc.cast_const(), copy.as_mut_ptr().cast::<u8>(), size) };
    copy[1] = 0;
    let mut context = runtime.context.lock().unwrap_or_else(|e| e.into_inner());
    // SAFETY: the runtime's context and a description of the type it names.
    Some(unsafe { (api.query)(&mut *context, copy.as_mut_ptr().cast()) })
}

fn once_failed(what: &str, result: u32) {
    FAILED.fetch_add(1, Relaxed);
    static SAID: AtomicBool = AtomicBool::new(false);
    if !SAID.swap(true, Relaxed) {
        tracing::error!(
            what,
            result,
            "upscaler (FidelityFX): a call failed; the title's upscaled picture is not written (said once; counted)"
        );
    }
}

/// What the card's time in a dispatch of `library`'s upscaler goes under
/// (`crate::cardzones`).
pub(crate) fn card_name(library: ffx::Library) -> &'static str {
    match library {
        ffx::Library::Amd => "layer: FSR upscaling",
        ffx::Library::Ditto => "layer: DittoSR upscaling",
    }
}

/// `ffxDispatch` on an FSR context: the title's description recorded by the
/// runtime into the title's host list where the dispatch stands, with the
/// host list and host resources in place of the title's (each described as
/// the host texture is, the runtime's views being made of it), and the
/// layer's sharpening ([`crate::sharpen`]; the title asks none).
pub(crate) fn dispatch(ctx: &Context, ctx_flags: u32, desc: *const u8, title_list: This) -> u32 {
    let _zone = larp_tracy::zone!("upscaler: FSR dispatch");
    // Numbered before anything can skip it, so the dispatch after a skipped
    // one is known not to follow the history ([`ffx::History`]).
    let dispatch = ctx.dispatches.fetch_add(1, Relaxed).wrapping_add(1);
    // SAFETY: the title's description of this type.
    let title = unsafe { desc.cast::<DispatchUpscale>().read_unaligned() };
    let Some(runtime) = ctx.runtime.clone() else {
        SKIPPED.fetch_add(1, Relaxed);
        return ffx::ERROR;
    };
    let Some(api) = ffx::api(runtime.library) else { return ffx::ERROR };
    let mut code = ffx::ERROR;
    let mut ran = false;
    crate::list::with_state(title_list, |list, state| {
        ran = true;
        // Time the dispatch as its own zone in the `LARP_CARD_TIMES` sums.
        crate::cardzones::own(list, "layer: upscaler (FSR)");
        let named = title.resources.map(|r| r.resource as This);
        let stated = title.resources.map(|r| r.state);
        // The copies into placed views first: a copy writes the view in the
        // common layout, and reads its source as the title left it.
        let placed = std::array::from_fn(|i| if i == OUTPUT { Placed::No } else { place(list, named[i]) });
        let read = readable(&named, &placed);
        // Each resource stated as the title states it, where that holds
        // the runtime's use; else moved for the dispatch (module comment).
        let moved = moves(&read, &stated, &placed, |r| crate::resource::host_side(r).is_some());
        for m in moved.iter().flatten() {
            if let Some(copy) = crate::resource::host_copy(m.resource) {
                list.note_bracket(&copy);
            }
            crate::barriers::title_transition(
                list,
                m.resource as usize,
                u32::MAX,
                ffx::legacy_state(m.from),
                ffx::legacy_state(m.to),
            );
        }
        // Phase two consumes only already-prepared resources: never retry
        // `place` after transitions have begun, and never pass a stale alias.
        let host = resolve_prepared(
            &read,
            &placed,
            |r| crate::dlss::output_resource(list, r),
            |r, was_placed| {
                #[cfg(feature = "diagnostics")]
                if !was_placed
                    && let Some(t) = crate::resource::host_resource(r)
                    && crate::texture::title_written(t)
                {
                    crate::texture::used(r);
                }
                #[cfg(not(feature = "diagnostics"))]
                let _ = was_placed;
                crate::list::uses(list, r, ffx::legacy_state(ffx::STATE_COMPUTE_READ));
                crate::resource::host_resource(r)
            },
        );
        let mut slots = [0; REQUIRED.len()];
        let missing = missing_slots(&host, &mut slots);
        let mut result = None;
        if missing.is_empty() {
            let missing_optional = missing_optional_slots(&named, &host);
            #[cfg(feature = "diagnostics")]
            for (counter, dropped) in MISSING_OPTIONAL.iter().zip(missing_optional) {
                counter.fetch_add(u64::from(dropped), Relaxed);
            }
            if missing_optional[1] || missing_optional[2] {
                static SAID: AtomicBool = AtomicBool::new(false);
                if !SAID.swap(true, Relaxed) {
                    tracing::warn!(
                        reactive = missing_optional[1],
                        transparency = missing_optional[2],
                        "upscaler (FidelityFX): an optional mask the title named has no host copy, or an out of date one, and was dropped (said once)"
                    );
                }
            }
            let mut d = title;
            d.header.next = std::ptr::null_mut();
            d.command_list = list.list.as_raw();
            for (i, resource) in d.resources.iter_mut().enumerate() {
                let state = state_at(i, &read, &stated, &placed, &moved);
                *resource = match host[i] {
                    Some(h) => ffx::resource_with_format(h, state, title.resources[i].description.format, slot(i)),
                    None => ffx::Resource::NONE,
                };
            }
            crate::cardzones::own(list, card_name(runtime.library));
            let sharpness = crate::sharpen::strength();
            d.sharpen = u8::from(sharpness > 0.0);
            d.sharpness = sharpness;
            let pre_exposure = if runtime.library == ffx::Library::Amd { pre_exposure_override() } else { None };
            if sanitize_dispatch_scalars(&mut d, far_plane(ctx_flags), pre_exposure) {
                #[cfg(feature = "diagnostics")]
                SANITIZED_SCALARS.fetch_add(1, Relaxed);
                static SAID: AtomicBool = AtomicBool::new(false);
                if !SAID.swap(true, Relaxed) {
                    tracing::warn!(
                        jitter = ?title.jitter,
                        vectors_scale = ?title.vectors_scale,
                        frame_ms = title.frame_ms,
                        pre_exposure = title.pre_exposure,
                        planes = ?title.planes,
                        fov = title.fov,
                        meters = title.meters,
                        "upscaler (FidelityFX): dispatch scalars that were not finite or out of range were replaced (said once)"
                    );
                }
            }
            let mut context = runtime.context.lock().unwrap_or_else(|e| e.into_inner());
            if ctx.history.skipped(dispatch) && title.reset == 0 {
                // Said for the first few: a release build counts resets nowhere else.
                static SAID: AtomicU64 = AtomicU64::new(0);
                if SAID.fetch_add(1, Relaxed) < 3 {
                    tracing::info!(
                        dispatch,
                        "FSR: history restarted, the upscaler did not get the dispatch before this one (said 3 times at most)"
                    );
                }
            }
            d.reset = u8::from(ctx.history.needs_reset(dispatch, title.reset != 0));
            // SAFETY: the runtime's context, an open host list and live
            // host resources.
            let r = unsafe { (api.dispatch)(&mut *context, &d.header) };
            ctx.history.evaluated(dispatch, r == ffx::OK);
            result = Some((r, d));
        } else {
            SKIPPED.fetch_add(1, Relaxed);
            static SAID: AtomicBool = AtomicBool::new(false);
            if !SAID.swap(true, Relaxed) {
                tracing::warn!(
                    missing = ?missing,
                    "upscaler (FidelityFX): a dispatch recorded nothing; a resource the title named (by its place: colour 0, depth 1, \
                     motion vectors 2, output 6) has no host copy or an out of date placed view, and the output keeps what it had (said once; counted)"
                );
            }
        }
        for m in moved.iter().flatten() {
            crate::barriers::title_transition(
                list,
                m.resource as usize,
                u32::MAX,
                ffx::legacy_state(m.to),
                ffx::legacy_state(m.from),
            );
        }
        let Some((result, d)) = result else { return };
        // The runtime left the list in a state of its own.
        state.after_foreign(list);
        // The list's run needs the context: destroyed only after it.
        list.hold(Box::new(runtime.clone()));
        if result != ffx::OK {
            once_failed("dispatching", result);
            crate::cardzones::own(list, crate::cardzones::AFTER_UPSCALER);
            return;
        }
        EVALUATED.fetch_add(1, Relaxed);
        RESETS.fetch_add(u64::from(d.reset), Relaxed);
        code = ffx::OK;
        // The frame's depth, motion vectors and original camera projection,
        // for the frame generated at its present.
        let fg = frame_gen_dispatch(&title, &d, ctx_flags);
        crate::dlssfg::dispatched(list, title_list, &fg);
        crate::cardzones::own(list, crate::cardzones::AFTER_UPSCALER);
    });
    if !ran {
        SKIPPED.fetch_add(1, Relaxed);
    }
    code
}

/// The FSR part of the upscaler's report line (diagnostics builds).
#[cfg(feature = "diagnostics")]
pub(crate) fn report(frames: f64) -> String {
    let per = |v: &AtomicU64| v.swap(0, Relaxed) as f64 / frames;
    format!(
        "FidelityFX (FSR, DittoSR) {:.2} dispatched, {:.2} failed, {:.2} resets, {:.2} with nothing recorded (no host list, \
         resource or context), {:.2} with a scalar sanitized, {:.2} / {:.2} / {:.2} with an exposure / reactive / \
         transparency mask that has no host copy or an out of date one; since the start {} contexts made, {} destroyed, {} refused",
        per(&EVALUATED),
        per(&FAILED),
        per(&RESETS),
        per(&SKIPPED),
        per(&SANITIZED_SCALARS),
        per(&MISSING_OPTIONAL[0]),
        per(&MISSING_OPTIONAL[1]),
        per(&MISSING_OPTIONAL[2]),
        CREATED.load(Relaxed),
        DESTROYED.load(Relaxed),
        REFUSED.load(Relaxed),
    )
}


#[cfg(test)]
mod tests {
    use super::{
        create_flags, far_plane, frame_gen_dispatch, missing_optional_slots, missing_slots, moves, parse_pre_exposure,
        parse_without_auto_exposure, readable, resolve_prepared, sanitize_dispatch_scalars, slot, state_at, DispatchUpscale, Move,
        Placed, DEPTH_INFINITE, DEPTH_INVERTED, OUTPUT, REQUIRED, RESOURCE_COUNT,
    };
    use crate::ffx::FarPlane::{Finite, Infinite};
    use crate::ffx::{self, Header};
    use crate::object::{Object, This};

    /// A dispatch description with every scalar usable: the values a title
    /// gives for one frame at 60 Hz with a camera 0.1..1000 away and a 60°
    /// vertical field of view.
    fn usable() -> DispatchUpscale {
        DispatchUpscale {
            header: Header::new(ffx::DISPATCH_UPSCALE),
            command_list: std::ptr::null_mut(),
            resources: [ffx::Resource::NONE; RESOURCE_COUNT],
            jitter: [0.25, -0.375],
            vectors_scale: [-1920.0, 1080.0],
            render: [1920, 1080],
            upscale: [3840, 2160],
            sharpen: 0,
            sharpness: 0.0,
            frame_ms: 16.0,
            pre_exposure: 0.5,
            reset: 0,
            planes: [0.1, 1000.0],
            fov: std::f32::consts::FRAC_PI_3,
            meters: 1.0,
            flags: 0,
        }
    }

    /// The scalars [`sanitize_dispatch_scalars`] owns, to compare whole.
    fn scalars(d: &DispatchUpscale) -> ([f32; 2], [f32; 2], f32, f32, [f32; 2], f32, f32) {
        (d.jitter, d.vectors_scale, d.frame_ms, d.pre_exposure, d.planes, d.fov, d.meters)
    }

    #[test]
    fn usable_dispatch_scalars_pass_unchanged_and_unflagged() {
        let mut d = usable();
        assert!(!sanitize_dispatch_scalars(&mut d, Finite, None), "nothing malformed in {:?}", scalars(&usable()));
        assert_eq!(scalars(&d), scalars(&usable()));
        // The other fields are the title's, untouched.
        assert_eq!((d.render, d.upscale, d.reset, d.flags), ([1920, 1080], [3840, 2160], 0, 0));
    }

    #[test]
    fn malformed_dispatch_scalars_are_replaced_with_usable_defaults_and_flagged() {
        // Each field alone, so one sanitizer's flag cannot hide another's.
        let cases: [(&str, fn(&mut DispatchUpscale), fn(&DispatchUpscale) -> bool); 9] = [
            ("jitter NaN", |d| d.jitter = [f32::NAN, 0.25], |d| d.jitter == [0.0, 0.25]),
            ("vectors scale inf", |d| d.vectors_scale = [f32::INFINITY, 1080.0], |d| d.vectors_scale == [1.0, 1080.0]),
            ("frame time NaN", |d| d.frame_ms = f32::NAN, |d| d.frame_ms == 16.667),
            ("frame time negative", |d| d.frame_ms = -4.0, |d| d.frame_ms == 16.667),
            ("pre-exposure negative", |d| d.pre_exposure = -2.0, |d| d.pre_exposure == 1.0),
            ("pre-exposure NaN", |d| d.pre_exposure = f32::NAN, |d| d.pre_exposure == 1.0),
            ("near plane negative", |d| d.planes = [-0.1, 1000.0], |d| d.planes == [0.1, 1000.0]),
            ("fov negative", |d| d.fov = -1.0, |d| d.fov == 1.0),
            ("meters inf", |d| d.meters = f32::NEG_INFINITY, |d| d.meters == 1.0),
        ];
        for (what, break_it, fixed) in cases {
            let mut d = usable();
            break_it(&mut d);
            assert!(sanitize_dispatch_scalars(&mut d, Finite, None), "{what}: not flagged, got {:?}", scalars(&d));
            assert!(fixed(&d), "{what}: got {:?}", scalars(&d));
        }
    }

    #[test]
    fn unset_dispatch_scalars_get_defaults_without_a_flag() {
        // 0 is the title's unset for the vectors' scale and the pre-exposure
        // (AMD's runtime needs a pre-exposure above 0), and frame times are
        // clamped to 0.1..=250 ms; none of these is malformed.
        let mut d = usable();
        d.vectors_scale = [0.0, 0.0];
        d.pre_exposure = 0.0;
        d.frame_ms = 1000.0;
        assert!(!sanitize_dispatch_scalars(&mut d, Finite, None), "got {:?}", scalars(&d));
        assert_eq!((d.vectors_scale, d.pre_exposure, d.frame_ms), ([1.0, 1.0], 1.0, 250.0));
    }

    #[test]
    fn the_contexts_flags_say_how_an_infinite_far_plane_is_given() {
        // `FFX_UPSCALE_ENABLE_*` (ffx_upscale.h): jitter cancellation 0x4,
        // depth inverted 0x8, depth infinite 0x10.
        assert_eq!(far_plane(0x29), Finite);
        assert_eq!(far_plane(0x29 | 0x4), Finite, "the jitter's bit is not the far plane's");
        assert_eq!(far_plane(0x29 | 0x10), Infinite);
        for (far, planes) in [(Finite, [0.1 / f32::EPSILON, 0.1]), (Infinite, [f32::MAX, 0.1])] {
            let mut d = usable();
            d.planes = [f32::INFINITY, 0.1];
            assert!(!sanitize_dispatch_scalars(&mut d, far, None), "{far:?}: got {:?}", d.planes);
            assert_eq!(d.planes, planes, "{far:?}");
        }
    }

    #[test]
    fn a_pre_exposure_override_replaces_the_title_value_without_a_flag() {
        for title in [0.5, 0.0, -2.0, f32::NAN] {
            let mut d = usable();
            d.pre_exposure = title;
            assert!(!sanitize_dispatch_scalars(&mut d, Finite, Some(0.25)), "title pre-exposure {title}");
            assert_eq!(d.pre_exposure, 0.25, "title pre-exposure {title}");
        }
    }

    #[test]
    fn create_flags_drop_auto_exposure_only_on_amd_when_asked_and_add_debug_checking_when_asked() {
        use crate::ffx::Library::{Amd, Ditto};
        // `FFX_UPSCALE_ENABLE_*` (ffx_upscale.h): high dynamic range 0x1,
        // depth inverted 0x8, auto exposure 0x20, debug checking 0x80.
        let title = 0x1 | 0x8 | 0x20;
        assert_eq!(create_flags(title, Amd, false, false), 0x29);
        assert_eq!(create_flags(title, Amd, true, false), 0x09);
        assert_eq!(create_flags(title, Ditto, true, false), 0x29);
        assert_eq!(create_flags(title, Amd, false, true), 0xA9);
        assert_eq!(create_flags(title, Amd, true, true), 0x89);
        assert_eq!(create_flags(title, Ditto, true, true), 0x29);
        assert_eq!(create_flags(0x80, Amd, false, false), 0x80, "the title's own debug bit is kept");
    }

    /// A title resource numbered `n`, never read.
    fn title(n: usize) -> This {
        std::ptr::without_provenance(n * 0x100)
    }

    /// One resource at each place.
    fn each() -> [This; RESOURCE_COUNT] {
        std::array::from_fn(|i| title(i + 1))
    }

    const READ: u32 = ffx::STATE_COMPUTE_READ;
    const WRITE: u32 = ffx::STATE_UNORDERED_ACCESS;
    const COPIED_TO: u32 = 1 << 5;
    /// Every place in the state the runtime needs it in.
    const HELD: [u32; RESOURCE_COUNT] = [READ, READ, READ, READ, READ, READ, WRITE];
    const NONE_PLACED: [Placed; RESOURCE_COUNT] = [Placed::No; RESOURCE_COUNT];

    fn with<T: Copy>(mut of: [T; RESOURCE_COUNT], changes: &[(usize, T)]) -> [T; RESOURCE_COUNT] {
        for &(i, v) in changes {
            of[i] = v;
        }
        of
    }

    fn moved(named: &[This; RESOURCE_COUNT], stated: &[u32; RESOURCE_COUNT], placed: &[Placed; RESOURCE_COUNT]) -> Vec<Move> {
        moves(named, stated, placed, |_| true).into_iter().flatten().collect()
    }

    #[test]
    fn only_a_texture_stated_without_the_runtimes_use_is_moved() {
        assert_eq!(moved(&each(), &HELD, &NONE_PLACED), []);
        // The masks left as their pass wrote them, and an output left as read.
        let stated = with(HELD, &[(4, WRITE), (5, COPIED_TO), (6, READ)]);
        let want = [
            Move { resource: title(5), from: WRITE, to: READ },
            Move { resource: title(6), from: COPIED_TO, to: READ },
            Move { resource: title(7), from: READ, to: WRITE },
        ];
        assert_eq!(moved(&each(), &stated, &NONE_PLACED), want);
        // None named, and none on the host: nothing to move.
        let named = with(each(), &[(4, std::ptr::null())]);
        let got: Vec<_> = moves(&named, &stated, &NONE_PLACED, |r| r != title(6)).into_iter().flatten().collect();
        assert_eq!(got, want[2..]);
    }

    #[test]
    fn a_texture_named_at_several_places_is_moved_once_and_stated_so_at_each() {
        // One mask as the reactive and the transparency one, one texture as
        // the depth and the exposure; the colour apart from them.
        let named = with(each(), &[(5, title(5)), (3, title(2))]);
        let stated = with(HELD, &[(0, COPIED_TO), (1, WRITE), (3, WRITE), (4, WRITE), (5, WRITE)]);
        let moves = moves(&named, &stated, &NONE_PLACED, |_| true);
        assert_eq!(
            moves.iter().flatten().copied().collect::<Vec<_>>(),
            [
                Move { resource: title(1), from: COPIED_TO, to: READ },
                Move { resource: title(2), from: WRITE, to: READ },
                Move { resource: title(5), from: WRITE, to: READ },
            ]
        );
        let states: [u32; RESOURCE_COUNT] = std::array::from_fn(|i| state_at(i, &named, &stated, &NONE_PLACED, &moves));
        assert_eq!(states, HELD);
    }

    #[test]
    fn a_placed_view_stays_in_its_layout_and_is_stated_as_read() {
        let stated = with(HELD, &[(0, WRITE), (4, WRITE)]);
        for how in [Placed::Current, Placed::Stale] {
            let placed = with(NONE_PLACED, &[(0, how)]);
            // The mask at place 4, not placed, is still moved.
            let moves = moves(&each(), &stated, &placed, |_| true);
            assert_eq!(moves.iter().flatten().copied().collect::<Vec<_>>(), [Move { resource: title(5), from: WRITE, to: READ }]);
            assert_eq!(state_at(0, &each(), &stated, &placed, &moves), READ, "{how:?}");
        }
        // A place the title states rightly keeps the title's whole state.
        let both = ffx::STATE_PIXEL_COMPUTE_READ;
        assert_eq!(state_at(1, &each(), &with(HELD, &[(1, both)]), &NONE_PLACED, &[None; RESOURCE_COUNT]), both);
    }

    #[test]
    fn an_out_of_date_placed_input_is_dropped_and_a_required_one_skips_dispatch_and_resets_history() {
        let null = std::ptr::null();
        for i in 0..OUTPUT {
            let placed = with(NONE_PLACED, &[(i, Placed::Stale)]);
            let read = readable(&each(), &placed);
            assert_eq!(read, with(each(), &[(i, null)]), "stale input at place {i} must be dropped");
            assert_eq!(readable(&each(), &with(NONE_PLACED, &[(i, Placed::Current)])), each(), "place {i}");

            let mut input_calls = Vec::new();
            let host = resolve_prepared(
                &read,
                &placed,
                |r| Some(r),
                |r, was_placed| {
                    input_calls.push((r, was_placed));
                    Some(r)
                },
            );
            assert!(host[i].is_none(), "stale input at place {i} must resolve to None");
            assert!(!input_calls.iter().any(|&(r, _)| r == title(i + 1)), "stale input at place {i} must never be retried");

            // Defense in depth: even with non-null `read`, `resolve_prepared`
            // never invokes the resolver on `Placed::Stale`.
            let mut called_stale = false;
            let direct = resolve_prepared(
                &each(),
                &placed,
                |r| Some(r),
                |r, _| {
                    if r == title(i + 1) {
                        called_stale = true;
                    }
                    Some(r)
                },
            );
            assert!(!called_stale, "resolve_prepared must not call input resolver for Placed::Stale at {i}");
            assert!(direct[i].is_none());

            let mut slots = [0; REQUIRED.len()];
            if REQUIRED.contains(&i) {
                assert_eq!(missing_slots(&host, &mut slots), &[i], "stale required input at {i} must skip dispatch");
            } else {
                assert_eq!(missing_slots(&host, &mut slots), &[], "stale optional input at {i} must not skip dispatch");
            }
        }
        // Optional stale mask is counted as dropped while dispatch continues.
        let placed = with(NONE_PLACED, &[(4, Placed::Stale)]);
        let read = readable(&each(), &placed);
        let host = resolve_prepared(&read, &placed, |r| Some(r), |r, _| Some(r));
        assert_eq!(missing_optional_slots(&each(), &host), [false, true, false]);
        assert_eq!(missing_slots(&host, &mut [0; REQUIRED.len()]), []);

        // Skipping a dispatch because of a stale required input leaves that
        // dispatch number unevaluated so the following dispatch resets history.
        let history = ffx::History::default();
        assert!(history.needs_reset(1, false));
        history.evaluated(1, true);
        assert!(!history.needs_reset(2, false));
        // Dispatch 2 skipped (missing/stale required input): never calls evaluated(2, true).
        assert!(history.skipped(3));
        assert!(history.needs_reset(3, false), "next dispatch after skipped stale required input must reset history");
    }

    #[test]
    fn an_optional_mask_naming_the_output_is_omitted_before_moves() {
        let out = title(OUTPUT + 1);
        for opt in [3, 4, 5] {
            let named = with(each(), &[(opt, out)]);
            let stated = with(HELD, &[(opt, WRITE), (OUTPUT, READ)]);
            let read = readable(&named, &NONE_PLACED);
            assert!(read[opt].is_null(), "optional slot {opt} aliasing output must be omitted");
            assert_eq!(read[OUTPUT], out, "output itself stays intact");

            let moved = moves(&read, &stated, &NONE_PLACED, |_| true);
            assert_eq!(
                moved.iter().flatten().copied().collect::<Vec<_>>(),
                [Move { resource: out, from: READ, to: WRITE }],
                "slot {opt} aliasing output must only move output to UAV"
            );
            assert_eq!(state_at(OUTPUT, &read, &stated, &NONE_PLACED, &moved), WRITE);

            let host = resolve_prepared(&read, &NONE_PLACED, |r| Some(r), |r, _| Some(r));
            assert!(host[opt].is_none());
            assert_eq!(host[OUTPUT], Some(out));
            let mut expected_missing = [false; 3];
            expected_missing[opt - 3] = true;
            assert_eq!(missing_optional_slots(&named, &host), expected_missing);
        }
    }

    #[test]
    fn infinite_far_plane_handoff_preserves_camera_identity_for_frame_generation() {
        let camera_with_far = |far: f32| crate::dlssfg::Camera {
            matrix: [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
            near: 0.1,
            far,
            fov_degrees: 60.0,
            aspect: 16.0 / 9.0,
        };
        let inf_camera = camera_with_far(f32::INFINITY);

        for (planes, depth_flag) in [
            ([0.1, f32::INFINITY], 0u32),
            ([f32::INFINITY, 0.1], DEPTH_INVERTED),
            ([0.1, f32::MAX], 0u32),
            ([f32::MAX, 0.1], DEPTH_INVERTED),
        ] {
            for ctx_inf_flag in [0u32, DEPTH_INFINITE] {
                let ctx_flags = depth_flag | ctx_inf_flag;
                let mut title = usable();
                title.planes = planes;
                let mut d = title;
                assert!(
                    !sanitize_dispatch_scalars(&mut d, far_plane(ctx_flags), None),
                    "valid infinite planes {planes:?} flags {ctx_flags:#x} must not be flagged malformed"
                );
                let fg = frame_gen_dispatch(&title, &d, ctx_flags);

                // Provider receives finite surrogate when context lacks DEPTH_INFINITE.
                if ctx_inf_flag == 0 {
                    let expected_far = 0.1 / f32::EPSILON;
                    let expected_d = if planes[0] == 0.1 { [0.1, expected_far] } else { [expected_far, 0.1] };
                    assert_eq!(d.planes, expected_d, "finite FSR context must still get finite surrogate");
                    // Regression proof: passing `d.planes` instead of `title.planes` fails camera matching.
                    let mut broken = frame_gen_dispatch(&title, &d, ctx_flags);
                    broken.planes = d.planes;
                    assert!(
                        !crate::dlssfg::dispatched_matches_camera(&inf_camera, &broken),
                        "finite surrogate {d_planes:?} must fail infinite camera matching",
                        d_planes = d.planes
                    );
                } else {
                    let expected_d = if planes[0] == 0.1 { [0.1, f32::MAX] } else { [f32::MAX, 0.1] };
                    assert_eq!(d.planes, expected_d, "infinite FSR context keeps f32::MAX");
                }

                // Frame-generation handoff matches infinite camera across both plane orders,
                // both infinite representations, and both context flag settings.
                assert!(
                    crate::dlssfg::dispatched_matches_camera(&inf_camera, &fg),
                    "handoff must match infinite camera for planes={planes:?} flags={ctx_flags:#x}"
                );
                // FSRFG's own finite-context conversion still succeeds on the forwarded planes.
                let (fg_sanitized, odd) = ffx::sanitize_camera_planes(fg.planes, Finite);
                assert!(!odd && fg_sanitized.iter().all(|v| v.is_finite() && *v > 0.0));
            }
        }

        // Finite camera matches in both plane orders; malformed title planes do not forge a match.
        let finite_camera = camera_with_far(1000.0);
        for (planes, depth_flag) in [([0.1, 1000.0], 0u32), ([1000.0, 0.1], DEPTH_INVERTED)] {
            let mut title = usable();
            title.planes = planes;
            let mut d = title;
            assert!(!sanitize_dispatch_scalars(&mut d, Finite, None));
            let fg = frame_gen_dispatch(&title, &d, depth_flag);
            assert!(crate::dlssfg::dispatched_matches_camera(&finite_camera, &fg));
        }
        let mut bad = usable();
        bad.planes = [-0.1, 1000.0];
        let mut d = bad;
        assert!(sanitize_dispatch_scalars(&mut d, Finite, None));
        let fg = frame_gen_dispatch(&bad, &d, 0);
        assert!(
            !crate::dlssfg::dispatched_matches_camera(&finite_camera, &fg),
            "malformed title planes must not falsely match a camera via sanitized defaults"
        );
    }

    #[test]
    fn each_place_is_read_as_what_it_holds() {
        use crate::ffx::Slot::{Color, Depth, MotionVectors};
        assert_eq!(std::array::from_fn(slot), [Color, Depth, MotionVectors, Color, Color, Color, Color]);
    }

    #[test]
    fn missing_optional_slots_name_only_title_masks_without_a_host_copy() {
        let named_at = |places: &[usize]| -> [This; RESOURCE_COUNT] {
            std::array::from_fn(|i| {
                if places.contains(&i) { std::ptr::NonNull::<Object>::dangling().as_ptr().cast_const() } else { std::ptr::null() }
            })
        };
        let host_at = |places: &[usize]| -> [Option<()>; RESOURCE_COUNT] { std::array::from_fn(|i| places.contains(&i).then_some(())) };
        // Every slot named, none copied: exposure, reactive and transparency
        // missing; the required slots (0, 1, 2, 6) are not this helper's.
        assert_eq!(missing_optional_slots(&named_at(&[0, 1, 2, 3, 4, 5, 6]), &host_at(&[])), [true, true, true]);
        // Named and copied: nothing missing.
        assert_eq!(missing_optional_slots(&named_at(&[3, 4, 5]), &host_at(&[3, 4, 5])), [false, false, false]);
        // Not named: nothing missing, copied or not.
        assert_eq!(missing_optional_slots(&named_at(&[]), &host_at(&[])), [false, false, false]);
        // Each place alone, with the others named and copied as decoys.
        assert_eq!(missing_optional_slots(&named_at(&[3, 4, 5]), &host_at(&[4, 5])), [true, false, false]);
        assert_eq!(missing_optional_slots(&named_at(&[3, 4, 5]), &host_at(&[3, 5])), [false, true, false]);
        assert_eq!(missing_optional_slots(&named_at(&[3, 4, 5]), &host_at(&[3, 4])), [false, false, true]);
        // A required slot named without a copy does not count here.
        assert_eq!(missing_optional_slots(&named_at(&[0, 4]), &host_at(&[4])), [false, false, false]);
    }

    #[test]
    fn missing_slots_report_only_absent_required_resources_in_dispatch_order() {
        let mut slots = [0; REQUIRED.len()];
        for mask in 0u8..128 {
            let host: [_; RESOURCE_COUNT] = std::array::from_fn(|i| (mask & (1 << i) != 0).then_some(()));
            let expected: Vec<_> = [0, 1, 2, 6].into_iter().filter(|&i| host[i].is_none()).collect();
            assert_eq!(missing_slots(&host, &mut slots), expected, "presence mask {mask:#09b}");
        }
    }

    #[test]
    fn auto_exposure_override_only_disables_explicitly() {
        assert!(!parse_without_auto_exposure(None));
        assert!(!parse_without_auto_exposure(Some("1")));
        assert!(!parse_without_auto_exposure(Some("on")));
        assert!(!parse_without_auto_exposure(Some(" true ")));
        assert!(parse_without_auto_exposure(Some("0")));
        assert!(parse_without_auto_exposure(Some(" off ")));
        assert!(parse_without_auto_exposure(Some("FALSE")));
        assert!(parse_without_auto_exposure(Some("no")));
        // The shared switch words: one pair of quotes as cmd keeps them, and
        // an empty or unknown value keeps the title's auto-exposure.
        assert!(parse_without_auto_exposure(Some("\"0\"")));
        assert!(parse_without_auto_exposure(Some("\"off\"")));
        assert!(!parse_without_auto_exposure(Some("")));
        assert!(!parse_without_auto_exposure(Some("maybe")));
        assert!(!parse_without_auto_exposure(Some("\"1\"")));
    }

    #[test]
    fn pre_exposure_override_accepts_only_positive_finite_floats() {
        assert_eq!(parse_pre_exposure(None), None);
        assert_eq!(parse_pre_exposure(Some("0.25")), Some(0.25));
        assert_eq!(parse_pre_exposure(Some(" 1.0 ")), Some(1.0));
        assert_eq!(parse_pre_exposure(Some("0")), None);
        assert_eq!(parse_pre_exposure(Some("-0.25")), None);
        assert_eq!(parse_pre_exposure(Some("NaN")), None);
        assert_eq!(parse_pre_exposure(Some("inf")), None);
        assert_eq!(parse_pre_exposure(Some("invalid")), None);
    }
}
