//! Frame generation between the title's presented frames, by one of two
//! generators: NVIDIA's DLSS frame generation, or AMD's FSR frame
//! generation ([`crate::fsrfg`]). How many frames are generated to each of
//! the title's (none, or one to five: 2x to 6x) and by which
//! generator are asked for at any time ([`ask`], [`ask_generator`], from the
//! layer's settings: at the start and from its menu), within what the
//! generator offers ([`offered`]: DLSS up to five, FSR one); off until
//! asked. Unless one is named, DLSS generates where NGX offers frame
//! generation, else FSR where AMD's runtime does. Either generator works
//! with either of the layer's upscalers: both answer the title's upscaler
//! dispatch, which gives frame generation its inputs.
//!
//! DittoSR's generator ([`Generator::Ditto`]) is the FSR path
//! ([`crate::fsrfg`]) on DittoSR's runtime ([`crate::ffx::Library::Ditto`]),
//! one frame to each of the title's. It is named, never the default.
//!
//! DLSS's feature is NGX's frame generation, made and evaluated through the
//! same core the upscaler uses ([`crate::dlss`]); nothing of NVIDIA's is
//! linked. FSR's context is made and driven through AMD's runtime
//! ([`crate::ffx`]). Both write into the same pictures of ours, and need
//! the same three things of each of the title's frames:
//!
//! - its depth and motion vectors, which the title names in its upscaler
//!   dispatch and may write again before its present: [`dispatched`] copies
//!   them, in the title's list where the dispatch stands, into textures of
//!   ours;
//! - its camera, read from the title's viewport record at the same point
//!   (through what `apps/larp` set with [`set_camera_source`]);
//! - its final picture, which is what the title presents: [`present`].
//!
//! The title records a frame's dispatch, submits its lists and presents on
//! different threads, and it records the next frame while this one is still
//! to be presented; so what [`dispatched`] gathers waits by title list until
//! that list is submitted ([`submitted`], on the thread that also presents).
//!
//! At a present the frames between the last picture and this one are
//! generated on a list of ours and the first is shown at once; the others
//! and the title's own picture, kept in a texture of ours, are shown at
//! even steps of the title's frame time by a thread of ours ([`pacer`]).
//! The title's present call never waits for any of it.
//!
//! Where the title presents more planes than its picture (`crate::planes`:
//! its interface, of another size), frames are generated from the picture
//! alone, at its own size. The other planes are copied into textures of
//! ours at the present, since the title draws into its own again before
//! the last of the frame's pictures is shown, and every picture shown is
//! drawn over the window with those copies blended over it: the generated
//! ones carry the interface of the frame they lead up to, and no interface
//! goes through the generation.
//!
//! A count asked for is taken at the title's next present ([`switch`]),
//! the one point where nothing of ours is between two of its frames but
//! what still waits to be shown of the last, which every present catches
//! up with:
//!
//! - on: the presenting side ([`Presenting`]) is made there and the pacer
//!   started; inputs gathered before are let go, so the first frame
//!   generated to is one whose dispatch was copied after; the feature is
//!   made at the first frame with inputs;
//! - off: what waits of the last frame is caught up with, our lists are
//!   waited for, and the title's presents go the plain way. The presenting
//!   side keeps everything named by its lists until the fence catches up;
//! - from one count to another: the feature stays, since the count is
//!   given to it with each evaluation (`DLSSG.MultiFrameCount`), not at its
//!   making; our pictures are made again for the new count and its next
//!   evaluation starts anew;
//! - from one generator to the other: the other's feature is made at the
//!   next frame with inputs, and the one before goes once the lists that
//!   named it have run; the generation starts anew.
//!
//! A generator given up after failures ([`give_up`]) goes off at the next
//! present and stays off: a count asked of it later is not taken, and
//! [`offered`] says why; unless one is named, the other generates if it
//! can. A feature a generator refuses to make is not asked of it again
//! for the same picture, render size and flags; it steps aside meanwhile,
//! and the other does not take over.

use std::collections::VecDeque;
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering::{AcqRel, Acquire, Relaxed, Release}};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, Once, OnceLock};
use std::time::{Duration, Instant};

use windows::Win32::Foundation::{CloseHandle, HANDLE, WAIT_OBJECT_0};
use windows::Win32::Graphics::Direct3D12::{
    D3D12_COMMAND_LIST_TYPE_DIRECT, D3D12_FENCE_FLAG_NONE, D3D12_HEAP_FLAG_NONE, D3D12_HEAP_PROPERTIES,
    D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_DESC, D3D12_RESOURCE_DIMENSION_TEXTURE2D,
    D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
    D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_FLAG_NONE,
    D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
    D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_PRESENT, D3D12_RESOURCE_STATE_RENDER_TARGET,
    D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATES, ID3D12CommandAllocator, ID3D12Fence,
    ID3D12GraphicsCommandList, ID3D12Resource,
};
use windows::Win32::Graphics::Dxgi::Common::{
    DXGI_FORMAT, DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_FORMAT_R10G10B10A2_UNORM, DXGI_FORMAT_R16G16B16A16_FLOAT,
    DXGI_SAMPLE_DESC,
};
use windows::Win32::Graphics::Dxgi::IDXGISwapChain3;
use windows::Win32::System::Threading::{CreateEventW, ResetEvent, SetEvent, WaitForMultipleObjects, WaitForSingleObject};
use windows::core::Interface;

use crate::dlss::{Map, Params, init_result_text, result_text, succeeded};
use crate::host::{Host, HostList, WaitSlice, transition};
use crate::object::This;
use crate::reflex::Presentation;
use crate::slfg::{Drained, fence_device_removed, fence_reached};

/// `NVSDK_NGX_Feature_FrameGeneration`.
const NGX_FEATURE_FRAME_GENERATION: i32 = 11;

/// `NVSDK_NGX_Result_FAIL_InvalidParameter`.
const NGX_INVALID_PARAMETER: u32 = 0xBAD0_0005;

/// The most frames generated to one of the title's (a 6x rate).
const MOST_GENERATED: u32 = 5;

/// The state our input copies are in between the lists that use them.
const INPUT_REST: D3D12_RESOURCE_STATES = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;

/// The state our pictures (the kept frame and the generated ones) are in
/// between the lists that use them: the two they are shown from, a copy
/// where a picture has the window's size and nothing lies over it, a draw
/// where not.
const PICTURE_REST: D3D12_RESOURCE_STATES =
    D3D12_RESOURCE_STATES(D3D12_RESOURCE_STATE_COPY_SOURCE.0 | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE.0);

/// The state our copies of the planes over the picture are in between the
/// lists that use them: the one they are drawn from.
const OVER_REST: D3D12_RESOURCE_STATES = D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE;

/// Resting state of the separate UI target registered with AMD's proxy swap
/// chain (`ffx::STATE_PIXEL_COMPUTE_READ`, matching AMD's FidelityFX SDK
/// sample so `uiResourceCopyList` and our command list agree on both 3.1.x
/// and 4.0.x providers).
const PROXY_UI_REST: D3D12_RESOURCE_STATES = D3D12_RESOURCE_STATES(
    D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE.0 | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE.0,
);

/// Evaluations that fail in a row before a generator is given up for the
/// run.
const FAILURES_TO_GIVE_UP: u32 = 8;

/// The frames FSR generates to one of the title's: the one between two of
/// them (`frame-interpolation.md`).
const FSR_MOST: u32 = 1;

/// What generates the frames.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Generator {
    /// NVIDIA's, through NGX.
    Dlss,
    /// AMD's, through its FidelityFX runtime ([`crate::fsrfg`]).
    Fsr,
    /// The layer's own, from the title's motion vectors ([`crate::mvfg`]).
    Mvfg,
    /// DittoSR's, through its runtime, on the same path as AMD's.
    Ditto,
}

impl Generator {
    const ALL: [Generator; 4] = [Generator::Dlss, Generator::Fsr, Generator::Mvfg, Generator::Ditto];

    // MVFG scatters one key per motion texel. The vendor contexts take the depth grid.
    fn input_size(self, render: [u32; 2], vectors_size: [u32; 2]) -> [u32; 2] {
        match self {
            Generator::Mvfg => vectors_size,
            Generator::Dlss | Generator::Fsr | Generator::Ditto => render,
        }
    }

    fn index(self) -> usize {
        self as usize
    }

    pub fn name(self) -> &'static str {
        match self {
            Generator::Dlss => "DLSS",
            Generator::Fsr => "FSR",
            Generator::Mvfg => "MVFG",
            Generator::Ditto => "DittoSR",
        }
    }

    /// What the card's time in its generation goes under
    /// (`crate::cardzones`).
    fn card_name(self) -> &'static str {
        match self {
            Generator::Dlss => "layer: DLSS frame generation",
            Generator::Fsr => "layer: FSR frame generation",
            Generator::Mvfg => "layer: MVFG frame generation",
            Generator::Ditto => "layer: DittoSR frame generation",
        }
    }

    /// The FidelityFX runtime of a generator on the FSR path.
    fn library(self) -> crate::ffx::Library {
        match self {
            Generator::Ditto => crate::ffx::Library::Ditto,
            _ => crate::ffx::Library::Amd,
        }
    }
}

/// The count last given to [`ask`].
static ASKED: AtomicU32 = AtomicU32::new(0);

/// The generator last given to [`ask_generator`]: 1 DLSS, 2 FSR, 3 MVFG,
/// 4 DittoSR, 0 the default.
static ASKED_GENERATOR: AtomicU32 = AtomicU32::new(0);

/// [`prepare`]'s findings by generator: the raw hardware/driver most frames
/// each generates to one of the title's, or why it is not there.
/// (`crate::mfg::effective_max_generated` is applied dynamically so late
/// `nvngx_dlssg.dll` loads on Ada/Blackwell are never frozen at 2x.)
static OFFERED: [OnceLock<Result<u32, String>>; 4] = [const { OnceLock::new() }; 4];

/// The versions of FSR frame generation AMD's runtime offers on the card,
/// newest first; and the one it runs for the last context made.
static FSR_VERSIONS: OnceLock<Vec<String>> = OnceLock::new();
static FSR_RUNS: Mutex<Option<String>> = Mutex::new(None);

/// Why a generator was given up for the run, once it was.
static GAVE_UP: [OnceLock<String>; 4] = [const { OnceLock::new() }; 4];

/// Frame generation does without [`prepare`] only where the layer does not
/// answer the title's upscaler.
const NO_UPSCALER: &str =
    "the layer does not answer the title's upscaler, and the frame's depth and motion vectors come from its dispatch";

const NO_CAMERA_HOOK: &str = "no hook for this build (the title's viewport records): no camera";

/// Why `generator` has no answer of [`prepare`]'s: the layer does not answer
/// the title's upscaler. Where that is because the generator's own runtime
/// is not there (no `fsr\` or `dlss\` folder, as with an UPDATE package
/// extracted alone), that is what is said: it is what the user can mend.
fn not_prepared(generator: Generator) -> String {
    let upscaler = match generator {
        Generator::Dlss => Some(crate::dlss::DLSS),
        Generator::Fsr => Some(crate::dlss::FSR),
        Generator::Ditto => Some(crate::dlss::DITTO),
        Generator::Mvfg => None,
    };
    no_upscaler(upscaler.and_then(crate::dlss::why_missing))
}

/// [`not_prepared`]'s words, by why the generator's runtime is not there.
fn no_upscaler(runtime: Option<&str>) -> String {
    match runtime {
        Some(why) => format!("its runtime is not there ({why}), so the layer does not answer the title's upscaler"),
        None => NO_UPSCALER.to_owned(),
    }
}

/// `generator` can generate in this run.
fn can(generator: Generator) -> bool {
    GAVE_UP[generator.index()].get().is_none() && matches!(OFFERED[generator.index()].get(), Some(Ok(_)))
}

/// The most frames `generator` can generate to one of the title's, or why
/// it cannot in this run.
fn offered_by(generator: Generator) -> Result<u32, String> {
    if let Some(why) = GAVE_UP[generator.index()].get() {
        return Err(format!("given up for the rest of the run: {why}"));
    }
    let raw = OFFERED[generator.index()].get().cloned().unwrap_or_else(|| Err(not_prepared(generator)))?;
    Ok(match generator {
        Generator::Dlss => crate::mfg::effective_max_generated(raw).clamp(1, MOST_GENERATED),
        _ => raw,
    })
}

/// The generator [`ask_generator`] named; unless it named one, DLSS where it
/// can generate, else FSR where it can.
fn chosen() -> Generator {
    match ASKED_GENERATOR.load(Relaxed) {
        1 => Generator::Dlss,
        2 => Generator::Fsr,
        3 => Generator::Mvfg,
        4 => Generator::Ditto,
        _ if !can(Generator::Dlss) && can(Generator::Fsr) => Generator::Fsr,
        _ => Generator::Dlss,
    }
}

/// The generator that generates when frames are asked for, and the most
/// frames it can generate to one of the title's (DLSS 1 to 3, FSR 1); or
/// why there is no frame generation in this run (no upscaler of the
/// layer's, no camera hook, an old driver, no AMD runtime, given up after
/// failures, ...).
pub fn offered() -> Result<(Generator, u32), String> {
    let generator = chosen();
    offered_by(generator).map(|most| (generator, most)).map_err(|why| {
        if ASKED_GENERATOR.load(Relaxed) == 0 {
            let fsr = offered_by(Generator::Fsr).err().unwrap_or_default();
            format!("DLSS: {why}; FSR: {fsr}")
        } else {
            format!("{}: {why}", generator.name())
        }
    })
}

/// Asks for `count` frames generated to each of the title's (0: off), from
/// any thread at any time; taken at the title's next present. What will be
/// generated: `count` within what [`offered`] says, 0 where it offers none.
pub fn ask(count: u32) -> u32 {
    ASKED.store(count.min(MOST_GENERATED), Relaxed);
    wanted().1
}

/// Asks for a generator (1 DLSS, 2 FSR, 3 MVFG, 4 DittoSR; `None`: the
/// default, DLSS where it can generate, else FSR), from any thread at any
/// time; taken at the title's next present.
pub fn ask_generator(which: Option<u32>) {
    ASKED_GENERATOR.store(
        match which {
            Some(n @ (1..=4)) => n,
            _ => 0,
        },
        Relaxed,
    );
}

/// For the settings menu: how frame generation stands against what was
/// asked for, and which generator generates; empty while none is asked for.
pub fn status() -> String {
    let asked = asked();
    if asked == 0 {
        return String::new();
    }
    if let Some(said) = crate::slfg::status() {
        return said;
    }
    let (generator, most) = match offered() {
        Ok(found) => found,
        Err(why) => return larp_core::i18n::format("status.not_there", &[&why]),
    };
    // The layer's upscaler, whose dispatch gives the inputs: as the title
    // was last told, without fixing what it is told first.
    if !crate::dlss::on() {
        return larp_core::i18n::text("status.fg_needs_upscaler").to_owned();
    }
    let count = asked.min(most);
    let mut said = if (running(), generated_each()) != (Some(generator), count) {
        larp_core::i18n::format("status.fg_next_present", &[&generator.name()])
    } else {
        match generator {
            Generator::Dlss => larp_core::i18n::format("status.fg_dlss_active", &[&count, &(count + 1)]),
            Generator::Fsr => larp_core::i18n::format("status.fg_fsr_active", &[&count, &(count + 1), &fsr_version()]),
            Generator::Mvfg => larp_core::i18n::format("status.fg_mvfg_active", &[&count, &(count + 1)]),
            Generator::Ditto => larp_core::i18n::format("status.fg_ditto_active", &[&count, &(count + 1)]),
        }
    };
    if asked > most {
        said.push(' ');
        said.push_str(&larp_core::i18n::format("status.fg_most", &[&(most + 1)]));
    }
    if generator == Generator::Dlss
        && let Some(note) = crate::mfg::status_note()
    {
        said.push(' ');
        said.push_str(&note);
    }
    said
}

/// The version of FSR frame generation that runs: the one AMD's runtime
/// named for the last context made, else the newest it offers, which it
/// makes unless told otherwise.
fn fsr_version() -> String {
    held(&FSR_RUNS).clone().unwrap_or_else(|| {
        FSR_VERSIONS.get().and_then(|v| v.first()).map_or_else(|| "?".to_owned(), |v| format!("{v} (offered)"))
    })
}

/// What was asked for.
fn asked() -> u32 {
    ASKED.load(Relaxed)
}

/// The generator asked for, and the count asked for within what it offers.
fn wanted() -> (Generator, u32) {
    let generator = chosen();
    match offered_by(generator) {
        Ok(most) if can(generator) => (generator, asked().min(most)),
        _ => (generator, 0),
    }
}

/// The frames generated to each of the title's as of its last present (0:
/// off), and the generator (its index and one; 0: off); changed only by
/// [`switch`] and swap-chain retirement, serialized by the host presenter.
/// A buffer resize temporarily takes the presenting side without changing them.
static GENERATED_EACH: AtomicU32 = AtomicU32::new(0);
static RUNNING: AtomicU32 = AtomicU32::new(0);

/// The frames generated to each of the title's now (0: off).
pub fn generated_each() -> u32 {
    GENERATED_EACH.load(Relaxed)
}

/// The generator that generates now.
pub fn running() -> Option<Generator> {
    Generator::ALL.into_iter().find(|g| g.index() as u32 + 1 == RUNNING.load(Relaxed))
}

fn held<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|e| e.into_inner())
}

/// The title's camera for the frame it is drawing: its camera matrix (rows
/// right, up, back and position in the world; a point of the camera's
/// space times the matrix is the point in the world) and its projection's
/// near and far distance, vertical field of view in degrees and aspect.
#[derive(Clone, Copy, Debug)]
pub struct Camera {
    pub matrix: [[f32; 4]; 4],
    pub near: f32,
    pub far: f32,
    pub fov_degrees: f32,
    pub aspect: f32,
}

static CAMERA_SOURCE: OnceLock<fn() -> Option<Camera>> = OnceLock::new();

/// Sets what reads the title's camera on the thread that records its
/// upscaler dispatch. Without one no frame is generated.
pub fn set_camera_source(source: fn() -> Option<Camera>) {
    let _ = CAMERA_SOURCE.set(source);
}

/// Asks each generator whether it is there, and keeps the answers for
/// [`offered`]: NGX, once [`crate::dlss::prepare`] made it ready, and AMD's
/// runtime, once [`crate::ffx::prepare`] loaded it. The lines to print:
/// each generator's answer, and what frame generation starts with.
pub fn prepare() -> Vec<String> {
    let mut lines = Vec::new();
    for generator in Generator::ALL {
        let _ = OFFERED[generator.index()].get_or_init(|| match generator {
            Generator::Dlss => available_dlss(),
            Generator::Fsr => available_fsr(),
            Generator::Mvfg => available_mvfg(),
            Generator::Ditto => available_ditto(),
        });
        let found = offered_by(generator);
        let name = generator.name();
        lines.push(match found {
            Ok(most) => format!(
                "frame generation by {name} available: at most {most} generated to each frame of the title ({}x){}",
                most + 1,
                match generator {
                    Generator::Dlss | Generator::Mvfg | Generator::Ditto => String::new(),
                    Generator::Fsr => format!("; versions {}", FSR_VERSIONS.get().map_or(String::new(), |v| v.join(", "))),
                }
            ),
            Err(why) => format!("frame generation by {name} not there: {why}"),
        });
    }
    let ((generator, start), asked) = (wanted(), asked());
    let name = generator.name();
    lines.push(format!(
        "frame generation {}; changed in the layer's menu, made at the first present it is on for",
        match start {
            0 => "off at the start".to_owned(),
            n if n < asked => format!("by {name} at the start, {n} generated to each frame ({}x; asked {}x)", n + 1, asked + 1),
            n => format!("by {name} at the start, {n} generated to each frame ({}x)", n + 1),
        },
    ));
    lines
}

/// The most frames NGX's feature generates to one of the title's, or why
/// it is not there.
fn available_dlss() -> Result<u32, String> {
    let ngx = crate::dlss::ngx().ok_or("NGX is not ready (DLSS's line says why)")?;
    if CAMERA_SOURCE.get().is_none() {
        return Err(NO_CAMERA_HOOK.to_owned());
    }
    let _held = crate::dlss::lock();
    let mut caps = std::ptr::null_mut();
    // SAFETY: the core's export; it writes the map's pointer.
    let result = unsafe { (ngx.capability)(&mut caps) };
    if !succeeded(result) || caps.is_null() {
        return Err(format!(
            "NGX gave no capability parameters ({})",
            result_text(result)
        ));
    }
    let map = Map { params: caps, layout: ngx.layout };
    let available = map.get_i32(c"FrameGeneration.Available");
    let old_driver = map.get_i32(c"FrameGeneration.NeedsUpdatedDriver");
    let init_result = map.get_i32(c"FrameGeneration.FeatureInitResult");
    let driver = (map.get_u32(c"FrameGeneration.MinDriverVersionMajor"), map.get_u32(c"FrameGeneration.MinDriverVersionMinor"));
    let most = map.get_u32(c"DLSSG.MultiFrameCountMax");
    // SAFETY: a map from the capability call, which the caller destroys.
    unsafe { (ngx.destroy)(caps) };
    if old_driver.is_some_and(|v| v != 0) {
        return Err(format!("frame generation needs a newer driver (at least {:?}.{:?})", driver.0, driver.1));
    }
    if available != Some(1) {
        return Err(format!(
            "frame generation is not available (FrameGeneration.Available {available:?}, FeatureInitResult \
             {}; the model nvngx_dlssg.dll is looked for in {})",
            init_result_text(init_result),
            models_place(crate::dlss::model_folder().is_some())
        ));
    }
    if let Some(note) = count_note(most, crate::dlss::model_folder().is_some(), dlssg_version) {
        tracing::info!("{note}");
    }
    crate::mfg::try_unlock_loaded_providers();
    Ok(most.unwrap_or(1).clamp(1, MOST_GENERATED))
}

/// Where NGX looks for the model `nvngx_dlssg.dll`, as a message says it:
/// `folder_named` is whether `LARP_DLSS_PATH` names a model folder
/// (`crate::dlss::model_folder`); without one NGX has the program's own.
fn models_place(folder_named: bool) -> &'static str {
    let named = folder_named;
    if named {
        "the model folder LARP_DLSS_PATH"
    } else {
        "larp.exe's folder, as LARP_DLSS_PATH names no model folder"
    }
}

/// What is said where NGX reports no maximum of generated frames and 1 is
/// taken: `most` is its `DLSSG.MultiFrameCountMax`, none where it has none.
/// Nothing where it reports one. `folder_named` is as for [`models_place`];
/// `dlssg_version` gives what is said of the model's version
/// ([`dlssg_version`]), and is asked only for a note.
fn count_note(
    most: Option<u32>,
    folder_named: bool,
    dlssg_version: impl FnOnce() -> String,
) -> Option<String> {
    most.is_none().then(|| {
        format!(
            "frame generation by DLSS: NGX reports no maximum number of generated frames \
             (DLSSG.MultiFrameCountMax), so at most 1 is generated to each frame of the title (2x)\n  3x and 4x may \
             need a newer nvngx_dlssg.dll in {}; {}",
            models_place(folder_named),
            dlssg_version()
        )
    })
}

/// The file version of a program file (a DLL), as its version resource
/// holds it: major, minor, build and revision. Read from the resource's
/// `VS_FIXEDFILEINFO`, found by its signature with the structure version
/// 1.0 behind it (`verrsrc.h`); the signature alone is also in the code of
/// a file that reads version resources itself.
fn file_version(file: &[u8]) -> Option<[u16; 4]> {
    // The signature, then the structure's version where the whole is sought.
    let start = [0xFEEF_04BD_u32.to_le_bytes(), 0x0001_0000_u32.to_le_bytes()].concat();
    let at = file.windows(start.len()).position(|w| w == start)?;
    let u32_at = |at: usize| Some(u32::from_le_bytes(file.get(at..at + 4)?.try_into().ok()?));
    let (most, least) = (u32_at(at + 8)?, u32_at(at + 12)?);
    Some([
        (most >> 16) as u16,
        most as u16,
        (least >> 16) as u16,
        least as u16,
    ])
}

/// Formats a 4-part DLL file version (`VS_FIXEDFILEINFO`) as
/// `major.minor.build.revision`.
fn format_version(version: [u16; 4]) -> String {
    format!("{}.{}.{}.{}", version[0], version[1], version[2], version[3])
}

/// A DLL loaded in this process: its full path and its `VS_FIXEDFILEINFO` file
/// version.
#[cfg_attr(test, derive(Clone))]
struct LoadedDll {
    path: String,
    version: [u16; 4],
}

/// Queries the loaded module `name` for its on-disk path and `VS_FIXEDFILEINFO`
/// version, pinning the module handle with `GetModuleHandleExW` while reading
/// its path. Returns `None` if the module is not loaded, its path is truncated,
/// or its version resource cannot be read.
fn loaded_dll_path_and_version(name: &str) -> Option<(std::ffi::OsString, [u16; 4])> {
    use std::os::windows::ffi::OsStringExt;
    use windows_sys::Win32::Foundation::FreeLibrary;
    use windows_sys::Win32::System::LibraryLoader::{GetModuleFileNameW, GetModuleHandleExW};
    let wide: Vec<u16> = name.encode_utf16().chain(Some(0)).collect();
    let mut module = std::ptr::null_mut();
    // SAFETY: null-terminated module name and valid out-pointer; increments refcount on success.
    if unsafe { GetModuleHandleExW(0, wide.as_ptr(), &mut module) } == 0 || module.is_null() {
        return None;
    }
    let mut path = [0u16; 1024];
    // SAFETY: pinned module handle and buffer of the length given.
    let length =
        unsafe { GetModuleFileNameW(module, path.as_mut_ptr(), path.len() as u32) } as usize;
    // SAFETY: releases the reference acquired by GetModuleHandleExW above.
    unsafe { FreeLibrary(module) };
    // The whole buffer: a path cut short.
    let path = path
        .get(..length)
        .filter(|p| !p.is_empty() && p.len() < 1024)?;
    let os_path = std::ffi::OsString::from_wide(path);
    let version = file_version(&std::fs::read(&os_path).ok()?)?;
    Some((os_path, version))
}

/// Queries the loaded module `name` for its display path and version (used only
/// on `0xbad00005` failure diagnostics).
fn loaded_dll_info(name: &str) -> Option<LoadedDll> {
    let (os_path, version) = loaded_dll_path_and_version(name)?;
    Some(LoadedDll {
        path: os_path.to_string_lossy().into_owned(),
        version,
    })
}

/// Whether the loaded `nvngx_dlss.dll` and `nvngx_dlssg.dll` 4-part file
/// versions differ.
fn version_mismatch(sr_ver: [u16; 4], fg_ver: [u16; 4]) -> bool {
    sr_ver != fg_ver
}

/// Warning text when loaded `nvngx_dlss.dll` and `nvngx_dlssg.dll` versions
/// disagree after `0xbad00005` (`InvalidParameter`); `None` when all four
/// version components match.
fn version_mismatch_warning(
    sr: &LoadedDll,
    fg: &LoadedDll,
    model_folder: Option<&str>,
    on_wine: bool,
) -> Option<String> {
    if !version_mismatch(sr.version, fg.version) {
        return None;
    }
    let place = match model_folder {
        Some(folder) => format!("the DLSS model folder ({folder}) or larp.exe's folder"),
        None => "larp.exe's folder (or a folder named by LARP_DLSS_PATH)".to_owned(),
    };
    let wine_note = if on_wine {
        "; under Wine/Proton, the host NVIDIA driver's Wine copy of nvngx_dlssg.dll can shadow or mismatch a bundled nvngx_dlss.dll"
    } else {
        ""
    };
    Some(format!(
        "DLSS frame generation: nvngx_dlss.dll ({sr_ver} at {sr_path}) and nvngx_dlssg.dll \
         ({fg_ver} at {fg_path}) have mismatched versions; mismatched DLSS / DLSS-G DLLs can \
         fail evaluation with 0xbad00005 (InvalidParameter); place a matching pair in {place} \
         (NGX searches larp.exe's folder before the model folder; if 0xbad00005 recurs after \
         restarting, re-check the loaded paths reported here{wine_note})",
        sr_ver = format_version(sr.version),
        sr_path = sr.path,
        fg_ver = format_version(fg.version),
        fg_path = fg.path,
    ))
}

/// State for the one-shot `0xbad00005` DLL version mismatch check.
///
/// Retains already-read metadata for either DLL across retries so a loaded DLL
/// is not re-read from disk on repeated `0xbad00005` failures while the
/// companion DLL is absent, and stops all probing once both DLLs have been
/// compared.
struct VersionMismatchCheck {
    done: bool,
    sr: Option<LoadedDll>,
    fg: Option<LoadedDll>,
}

impl VersionMismatchCheck {
    const fn new() -> Self {
        Self {
            done: false,
            sr: None,
            fg: None,
        }
    }

    fn evaluate<F, M>(
        &mut self,
        mut lookup: F,
        model_folder: M,
        on_wine: bool,
    ) -> Option<([u16; 4], [u16; 4], String)>
    where
        F: FnMut(&str) -> Option<LoadedDll>,
        M: FnOnce() -> Option<String>,
    {
        if self.done {
            return None;
        }
        if self.sr.is_none() {
            self.sr = lookup("nvngx_dlss.dll");
        }
        if self.fg.is_none() {
            self.fg = lookup("nvngx_dlssg.dll");
        }
        let (Some(sr), Some(fg)) = (&self.sr, &self.fg) else {
            return None;
        };
        self.done = true;
        let sr_ver = sr.version;
        let fg_ver = fg.version;
        let folder = model_folder();
        let message = version_mismatch_warning(sr, fg, folder.as_deref(), on_wine);
        self.sr = None;
        self.fg = None;
        message.map(|msg| (sr_ver, fg_ver, msg))
    }
}

/// Checks once (only after an `InvalidParameter` / `0xbad00005` evaluation
/// failure) whether loaded `nvngx_dlss.dll` and `nvngx_dlssg.dll` have
/// mismatched versions, emitting at most one warning per run. Caches
/// already-read per-module metadata across retries if only one DLL is loaded,
/// and does zero work on healthy runs.
fn warn_if_dlss_version_mismatch() {
    static CHECKED: AtomicBool = AtomicBool::new(false);
    static STATE: Mutex<VersionMismatchCheck> = Mutex::new(VersionMismatchCheck::new());
    if CHECKED.load(Acquire) {
        return;
    }
    let mut state = STATE.lock().unwrap_or_else(|e| e.into_inner());
    let warning = state.evaluate(loaded_dll_info, crate::dlss::model_folder, crate::host::on_wine());
    if state.done {
        CHECKED.store(true, Release);
    }
    drop(state);
    if let Some((sr_ver, fg_ver, message)) = warning {
        tracing::warn!(
            sr_version = %format_version(sr_ver),
            fg_version = %format_version(fg_ver),
            "{message}"
        );
    }
}

/// What a message says of the version of DLSS frame generation's model,
/// `nvngx_dlssg.dll`: `loaded` is the version of the file the process has
/// loaded by that name, `in_folder` that of the file in the model folder.
/// NGX may load a model from elsewhere (one it downloaded, under a name of
/// its own), so only a loaded file's version is said to be the one in use.
fn dlssg_version_said(loaded: Option<[u16; 4]>, in_folder: Option<[u16; 4]>) -> String {
    match (loaded, in_folder) {
        (Some(version), _) => {
            format!("the nvngx_dlssg.dll loaded is version {}", format_version(version))
        }
        (None, Some(version)) => format!(
            "the nvngx_dlssg.dll in the model folder is version {}; NGX may have loaded another",
            format_version(version)
        ),
        (None, None) => {
            "no nvngx_dlssg.dll is loaded by that name or in the model folder: its version is not known".to_owned()
        }
    }
}

/// [`dlssg_version_said`] of this process and its model folder; the
/// folder's file is read only where none is loaded.
fn dlssg_version() -> String {
    const FILE: &str = "nvngx_dlssg.dll";
    let in_folder = || {
        let folder = crate::dlss::model_folder()?;
        file_version(&std::fs::read(std::path::Path::new(&folder).join(FILE)).ok()?)
    };
    let loaded = loaded_dll_path_and_version(FILE).map(|(_, version)| version);
    let in_folder = if loaded.is_none() { in_folder() } else { None };
    dlssg_version_said(loaded, in_folder)
}

#[cfg(test)]
mod dlssg_version_tests {
    use super::{
        LoadedDll, NO_UPSCALER, VersionMismatchCheck, count_note, dlssg_version,
        dlssg_version_said, file_version, format_version, models_place, no_upscaler,
        version_mismatch, version_mismatch_warning,
    };

    /// A `VS_FIXEDFILEINFO` up to its file version.
    fn fixed(structure: u32, version: [u16; 4]) -> Vec<u8> {
        let [major, minor, build, revision] = version.map(u32::from);
        [
            0xFEEF_04BD,
            structure,
            (major << 16) | minor,
            (build << 16) | revision,
        ]
        .into_iter()
        .flat_map(u32::to_le_bytes)
        .collect()
    }

    /// #4191: with no `fsr\` folder the menu said only that the layer does
    /// not answer the title's upscaler, not that the runtime is missing.
    #[test]
    fn a_generator_not_prepared_says_why_its_runtime_is_not_there() {
        let said = no_upscaler(Some("no fsr/amd_fidelityfx_loader_dx12.dll"));
        assert!(said.starts_with("its runtime is not there (no fsr/amd_fidelityfx_loader_dx12.dll)"), "{said}");
        assert_eq!(no_upscaler(None), NO_UPSCALER);
    }

    #[test]
    fn a_file_version_is_read_from_the_version_resource() {
        let mut file = vec![0x4D, 0x5A, 0x90, 0x00, 0x03];
        file.extend(fixed(0x0001_0000, [310, 2, 1, 0]));
        file.extend([0u8; 16]);
        assert_eq!(file_version(&file), Some([310, 2, 1, 0]));
    }

    /// The driver's `nvngx_dlssg.dll` 310.2.1 has the signature three times
    /// in its code before its resource, each with other bytes behind it.
    #[test]
    fn the_signature_in_code_before_the_resource_is_passed_over() {
        let mut file = fixed(0x00D8_850F, [442, 0, 18432, 0]);
        file.extend([0xCC; 3]);
        file.extend(fixed(0x0001_0000, [310, 9, 16, 0]));
        assert_eq!(file_version(&file), Some([310, 9, 16, 0]));
    }

    #[test]
    fn a_file_without_a_version_resource_has_no_version() {
        assert_eq!(file_version(b"MZ, and nothing of a version"), None);
        assert_eq!(file_version(&fixed(0x00D8_850F, [442, 0, 18432, 0])), None);
        // The resource cut short of its version.
        assert_eq!(
            file_version(&fixed(0x0001_0000, [310, 2, 1, 0])[..12]),
            None
        );
        assert_eq!(file_version(&[]), None);
    }

    #[test]
    fn the_loaded_file_is_the_one_whose_version_is_said_to_be_in_use() {
        let said = dlssg_version_said(Some([310, 2, 1, 0]), Some([310, 9, 16, 0]));
        assert_eq!(said, "the nvngx_dlssg.dll loaded is version 310.2.1.0");
    }

    #[test]
    fn the_folders_file_is_not_said_to_be_the_one_in_use() {
        let said = dlssg_version_said(None, Some([310, 9, 16, 0]));
        assert_eq!(
            said,
            "the nvngx_dlssg.dll in the model folder is version 310.9.16.0; NGX may have loaded another"
        );
    }

    #[test]
    fn no_file_found_is_said_so() {
        let said = dlssg_version_said(None, None);
        assert_eq!(
            said,
            "no nvngx_dlssg.dll is loaded by that name or in the model folder: its version is not known"
        );
    }

    /// Whatever this process and its environment have, one of the three is said.
    #[test]
    fn something_is_said_of_this_process() {
        let said = dlssg_version();
        assert!(said.contains("nvngx_dlssg.dll"), "{said}");
    }

    #[test]
    fn a_missing_most_count_is_noted_with_the_models_version() {
        let note = count_note(None, true, || {
            "the nvngx_dlssg.dll loaded is version 310.2.1.0".to_owned()
        })
        .expect("a note");
        assert!(
            note.contains("at most 1 is generated to each frame of the title (2x)"),
            "{note}"
        );
        assert!(note.starts_with("frame generation by DLSS: "), "{note}");
        assert!(note.contains("DLSSG.MultiFrameCountMax"), "{note}");
        assert!(
            note.contains("3x and 4x may need a newer nvngx_dlssg.dll"),
            "{note}"
        );
        assert!(
            note.ends_with(
                "in the model folder LARP_DLSS_PATH; the nvngx_dlssg.dll loaded is version 310.2.1.0"
            ),
            "{note}"
        );
    }

    #[test]
    fn without_a_model_folder_the_note_names_the_programs_own() {
        let note =
            count_note(None, false, || "its version is not known".to_owned()).expect("a note");
        assert!(
            note.ends_with(
                "nvngx_dlssg.dll in larp.exe's folder, as LARP_DLSS_PATH names no model folder; its version is not known"
            ),
            "{note}"
        );
        assert!(!note.contains("the model folder LARP_DLSS_PATH"), "{note}");
    }

    #[test]
    fn the_models_place_is_the_folder_named_or_the_programs_own() {
        assert_eq!(models_place(true), "the model folder LARP_DLSS_PATH");
        assert_eq!(
            models_place(false),
            "larp.exe's folder, as LARP_DLSS_PATH names no model folder"
        );
    }

    #[test]
    fn a_most_count_ngx_reports_is_not_noted_and_no_file_is_read() {
        for most in [1, 3] {
            assert_eq!(
                count_note(Some(most), true, || panic!("the version was asked for")),
                None
            );
            assert_eq!(
                count_note(Some(most), false, || panic!("the version was asked for")),
                None
            );
        }
    }

    #[test]
    fn format_version_joins_all_four_parts() {
        assert_eq!(format_version([310, 9, 16, 0]), "310.9.16.0");
        assert_eq!(format_version([310, 2, 1, 0]), "310.2.1.0");
        assert_eq!(format_version([3, 7, 20, 4]), "3.7.20.4");
    }

    #[test]
    fn matching_dlss_versions_are_not_mismatched() {
        assert!(!version_mismatch([310, 9, 16, 0], [310, 9, 16, 0]));
        assert!(!version_mismatch([3, 7, 20, 4], [3, 7, 20, 4]));
    }

    #[test]
    fn differing_dlss_and_dlssg_versions_are_mismatched() {
        assert!(version_mismatch([310, 9, 16, 0], [310, 2, 1, 0]));
        assert!(version_mismatch([310, 9, 16, 0], [310, 9, 15, 0]));
        assert!(version_mismatch([310, 9, 16, 0], [310, 9, 16, 1]));
        assert!(version_mismatch([3, 7, 20, 0], [310, 2, 1, 0]));
    }

    #[test]
    fn version_mismatch_warning_names_both_paths_versions_and_remediation() {
        let sr = LoadedDll {
            path: r"Z:\larp\dlss\nvngx_dlss.dll".to_owned(),
            version: [310, 9, 16, 0],
        };
        let fg_old = LoadedDll {
            path: r"C:\windows\system32\nvngx_dlssg.dll".to_owned(),
            version: [310, 2, 1, 0],
        };
        let fg_same = LoadedDll {
            path: r"Z:\larp\dlss\nvngx_dlssg.dll".to_owned(),
            version: [310, 9, 16, 0],
        };

        assert_eq!(
            version_mismatch_warning(&sr, &fg_same, Some(r"Z:\larp\dlss"), true),
            None
        );

        let warned_wine = version_mismatch_warning(&sr, &fg_old, Some(r"Z:\larp\dlss"), true)
            .expect("mismatch warning on Wine");
        assert!(warned_wine.contains("310.9.16.0"), "{warned_wine}");
        assert!(warned_wine.contains("310.2.1.0"), "{warned_wine}");
        assert!(warned_wine.contains(&sr.path), "{warned_wine}");
        assert!(warned_wine.contains(&fg_old.path), "{warned_wine}");
        assert!(warned_wine.contains("0xbad00005"), "{warned_wine}");
        assert!(warned_wine.contains(r"Z:\larp\dlss"), "{warned_wine}");
        assert!(warned_wine.contains("Wine/Proton"), "{warned_wine}");

        let warned_win = version_mismatch_warning(&sr, &fg_old, None, false)
            .expect("mismatch warning on native Windows");
        assert!(warned_win.contains("larp.exe's folder"), "{warned_win}");
        assert!(warned_win.contains("LARP_DLSS_PATH"), "{warned_win}");
        assert!(!warned_win.contains("Wine/Proton"), "{warned_win}");
    }

    #[test]
    fn mismatch_check_caches_present_dll_across_retries_until_companion_loads() {
        use std::cell::Cell;

        let sr = LoadedDll {
            path: r"Z:\larp\dlss\nvngx_dlss.dll".to_owned(),
            version: [310, 9, 16, 0],
        };
        let fg = LoadedDll {
            path: r"C:\windows\system32\nvngx_dlssg.dll".to_owned(),
            version: [310, 2, 1, 0],
        };

        let mut check = VersionMismatchCheck::new();
        let sr_lookups = Cell::new(0usize);
        let fg_lookups = Cell::new(0usize);
        let fg_loaded = Cell::new(false);

        let lookup = |name: &str| match name {
            "nvngx_dlss.dll" => {
                sr_lookups.set(sr_lookups.get() + 1);
                Some(sr.clone())
            }
            "nvngx_dlssg.dll" => {
                fg_lookups.set(fg_lookups.get() + 1);
                fg_loaded.get().then(|| fg.clone())
            }
            other => panic!("unexpected module query: {other}"),
        };

        // First two retries: only nvngx_dlss.dll is loaded. It must be read once and cached.
        assert!(check.evaluate(lookup, || panic!("folder queried early"), true).is_none());
        assert!(check.evaluate(lookup, || panic!("folder queried early"), true).is_none());
        assert!(!check.done);
        assert_eq!(sr_lookups.get(), 1);
        assert_eq!(fg_lookups.get(), 2);

        // Third retry: companion DLL loads; cached SR metadata is reused and warning fires once.
        fg_loaded.set(true);
        let (sr_ver, fg_ver, msg) = check
            .evaluate(lookup, || Some(r"Z:\larp\dlss".to_owned()), true)
            .expect("mismatch warning once both DLLs are loaded");
        assert_eq!(sr_ver, [310, 9, 16, 0]);
        assert_eq!(fg_ver, [310, 2, 1, 0]);
        assert!(msg.contains("310.9.16.0") && msg.contains("310.2.1.0"), "{msg}");
        assert!(check.done);
        assert_eq!(sr_lookups.get(), 1);
        assert_eq!(fg_lookups.get(), 3);

        // Subsequent retries after completion must perform zero lookups.
        assert!(check.evaluate(lookup, || panic!("folder queried after done"), true).is_none());
        assert_eq!(sr_lookups.get(), 1);
        assert_eq!(fg_lookups.get(), 3);
    }

    #[test]
    fn mismatch_check_does_not_reread_fg_dll_when_sr_is_never_loaded() {
        let fg = LoadedDll {
            path: r"C:\windows\system32\nvngx_dlssg.dll".to_owned(),
            version: [310, 2, 1, 0],
        };

        let mut check = VersionMismatchCheck::new();
        let mut sr_lookups = 0usize;
        let mut fg_lookups = 0usize;

        for _ in 0..8 {
            let res = check.evaluate(
                |name| match name {
                    "nvngx_dlss.dll" => {
                        sr_lookups += 1;
                        None
                    }
                    "nvngx_dlssg.dll" => {
                        fg_lookups += 1;
                        Some(fg.clone())
                    }
                    other => panic!("unexpected module query: {other}"),
                },
                || panic!("folder queried while SR absent"),
                false,
            );
            assert!(res.is_none());
        }

        // Only nvngx_dlss.dll (not loaded) is probed on retries; loaded nvngx_dlssg.dll is read once.
        assert_eq!(sr_lookups, 8);
        assert_eq!(fg_lookups, 1);
        assert!(!check.done);
    }
}

/// The most frames FSR generates to one of the title's, or why it is not
/// there: AMD's runtime, and a version of its frame generation for the card.
/// The layer's own generator needs only the frame's inputs, which come with the title's upscaler dispatch.
fn available_mvfg() -> Result<u32, String> {
    if CAMERA_SOURCE.get().is_none() {
        return Err(NO_CAMERA_HOOK.to_owned());
    }
    Ok(crate::mvfg::MOST)
}

fn available_fsr() -> Result<u32, String> {
    let amd = crate::ffx::Library::Amd;
    crate::ffx::prepare(amd).map_err(|why| format!("AMD's FidelityFX runtime is not there: {why}"))?;
    if CAMERA_SOURCE.get().is_none() {
        return Err(NO_CAMERA_HOOK.to_owned());
    }
    let versions: Vec<String> =
        crate::ffx::versions(amd, crate::ffx::CREATE_FRAMEGENERATION).into_iter().map(|(_, name)| name).collect();
    if versions.is_empty() {
        return Err("AMD's FidelityFX runtime offers no frame generation on this card".to_owned());
    }
    let _ = FSR_VERSIONS.set(versions);
    Ok(FSR_MOST)
}

/// The most frames DittoSR generates to one of the title's, or why it is
/// not there: its runtime. It lists no frame generation versions; whether
/// it makes a context (its ini's `frame_gen=1`) is found when one is made.
fn available_ditto() -> Result<u32, String> {
    crate::ffx::prepare(crate::ffx::Library::Ditto).map_err(|why| format!("DittoSR is not there: {why}"))?;
    if CAMERA_SOURCE.get().is_none() {
        return Err(NO_CAMERA_HOOK.to_owned());
    }
    Ok(FSR_MOST)
}

/// What the layer's answer to the title's upscaler dispatch (DLSS's or
/// FSR's) knows of the frame.
pub(crate) struct Dispatched {
    /// The title's depth and motion vector textures.
    pub depth: This,
    pub vectors: This,
    pub render: [u32; 2],
    pub upscale: [u32; 2],
    pub vectors_scale: [f32; 2],
    /// As passed to the upscaler, in render pixels.
    pub jitter: [f32; 2],
    pub reset: bool,
    /// The two plane distances of the description (the title swaps them
    /// when its depth is inverted) and its vertical field of view, radians.
    pub planes: [f32; 2],
    pub fov: f32,
    pub depth_inverted: bool,
    pub vectors_jittered: bool,
    pub vectors_at_output: bool,
}

/// Our copies of a frame's depth and motion vectors. Whoever names them in
/// a list holds a share until the list has run.
struct InputCopies {
    depth: ID3D12Resource,
    vectors: ID3D12Resource,
    /// Width, height and format of the title's two textures.
    made_for: [(u64, u32, i32); 2],
}

fn input_sizes_fit(render: [u32; 2], vectors: [u32; 2], made_for: [(u64, u32, i32); 2]) -> bool {
    [render, vectors].into_iter().zip(made_for).all(|(size, (width, height, _))| {
        !size.contains(&0) && u64::from(size[0]) <= width && size[1] <= height
    })
}

/// A frame's inputs, from its dispatch to its present.
struct Inputs {
    copies: Arc<InputCopies>,
    /// The set of [`COPIES`] they are in.
    slot: usize,
    render: [u32; 2],
    /// The part of the motion vector texture the frame uses.
    vectors_size: [u32; 2],
    vectors_scale: [f32; 2],
    jitter: [f32; 2],
    reset: bool,
    planes: [f32; 2],
    fov: f32,
    depth_inverted: bool,
    vectors_jittered: bool,
    vectors_at_output: bool,
    camera: Option<Camera>,
}

/// The most sets of copies frames take in turn ([`COPIES`]) where the swap
/// chain presents on a queue of its own: frame generation then reads a
/// frame's copies on that queue while the next frames are drawn on ours, so
/// the set given to the present being made, the set of a frame submitted
/// meanwhile and the set the next frame writes are three.
const COPY_SETS_MOST: usize = 3;

/// How many sets of copies frames take in turn: one where the frames' own
/// queue presents (frame generation's reading is then ahead of whatever
/// that queue runs next), else up to [`COPY_SETS_MOST`].
fn copy_sets() -> usize {
    if crate::slfg::present_queue().is_some() { COPY_SETS_MOST } else { 1 }
}

/// A set of copies of [`CopyPool`], and what writing it again waits for.
struct CopySlot<C> {
    copies: Option<C>,
    /// The present queue fence's value at which frame generation is done
    /// with these copies (`crate::slfg::present_fence`, 0: nothing to wait
    /// for), as said after the last present that gave them to it.
    release: u64,
    /// The title list whose recorded, not yet submitted upscaler dispatch
    /// writes this set.
    owner: Option<usize>,
}

impl<C> CopySlot<C> {
    const fn empty() -> Self {
        CopySlot { copies: None, release: 0, owner: None }
    }
}

/// [`CopyPool::pick`]'s choice: the set, and the present queue fence's
/// value the host queue waits for before the list that writes it runs (0:
/// none, it was reached).
#[derive(Debug, PartialEq, Eq)]
struct Picked {
    slot: usize,
    wait: u64,
}

/// Which set of copies an upscaler dispatch writes. With one set, always
/// the first, as with no present queue of its own. With more, never a set
/// frame generation may still read unless the host queue waits for it: not
/// the set given to the present being made, nor the set of the inputs
/// submitted for the next present, nor a set another title list's recorded
/// dispatch writes. The same title list keeps its set until its submission,
/// so a list that records two dispatches, or one discarded and recorded
/// again, writes one set.
struct CopyPool<C> {
    slots: [CopySlot<C>; COPY_SETS_MOST],
    /// The set given to the present being made ([`for_streamline`] to
    /// [`finish_streamline_present`]).
    presenting: Option<usize>,
    /// The set given to the last present made.
    last_tagged: Option<usize>,
}

impl<C> CopyPool<C> {
    const fn new() -> Self {
        CopyPool { slots: [CopySlot::empty(), CopySlot::empty(), CopySlot::empty()], presenting: None, last_tagged: None }
    }

    /// Whether a recorded dispatch holds any set.
    fn owned(&self) -> bool {
        self.slots.iter().any(|slot| slot.owner.is_some())
    }

    /// Title list `key` was submitted or its recording discarded: its set
    /// is not held for it any more (submitted inputs hold theirs through
    /// [`SUBMITTED`]).
    fn let_go(&mut self, key: usize) {
        for slot in &mut self.slots {
            if slot.owner == Some(key) {
                slot.owner = None;
            }
        }
    }

    /// The set `slot` was given to the present being made.
    fn give_to_present(&mut self, slot: usize) {
        self.presenting = Some(slot);
    }

    /// Drops the [`CopyPool::give_to_present`] reservation for a frame that
    /// was rejected before `Present`, without touching `last_tagged` or any
    /// slot's `release`.
    fn cancel_present(&mut self) {
        self.presenting = None;
    }

    /// The set title list `key`'s dispatch writes, held for it until its
    /// submission or its discard ([`CopyPool::let_go`]); `None` when every
    /// set is in use. `sets` is [`copy_sets`]; `submitted` is the set of
    /// [`SUBMITTED`]'s inputs; `reached` says whether the present queue's
    /// fence reached a value. Preferred, in order: the set the list holds
    /// already; a set made before whose release was reached, not the last
    /// present's; such a set not reached (the queue waits); a set not made
    /// yet; the last present's set (the queue waits).
    fn pick(&mut self, key: usize, sets: usize, submitted: Option<usize>, reached: impl Fn(u64) -> bool) -> Option<Picked> {
        if sets <= 1 {
            return Some(Picked { slot: 0, wait: 0 });
        }
        let sets = sets.min(COPY_SETS_MOST);
        if let Some(slot) = self.slots[..sets].iter().position(|slot| slot.owner == Some(key)) {
            return Some(self.reserve(slot, key, &reached));
        }
        let last = self.last_tagged;
        let choice = self
            .first_free(sets, submitted, |at, slot| slot.copies.is_some() && Some(at) != last && reached(slot.release))
            .or_else(|| self.first_free(sets, submitted, |at, slot| slot.copies.is_some() && Some(at) != last))
            .or_else(|| self.first_free(sets, submitted, |_, slot| slot.copies.is_none()))
            .or_else(|| self.first_free(sets, submitted, |_, slot| slot.copies.is_some()))?;
        Some(self.reserve(choice, key, &reached))
    }

    /// The first of the first `sets` sets that no one else holds or reads
    /// and that `want` takes.
    fn first_free(&self, sets: usize, submitted: Option<usize>, want: impl Fn(usize, &CopySlot<C>) -> bool) -> Option<usize> {
        self.slots[..sets]
            .iter()
            .enumerate()
            .position(|(at, slot)| slot.owner.is_none() && Some(at) != submitted && Some(at) != self.presenting && want(at, slot))
    }

    fn reserve(&mut self, slot: usize, key: usize, reached: &impl Fn(u64) -> bool) -> Picked {
        let chosen = &mut self.slots[slot];
        chosen.owner = Some(key);
        Picked { slot, wait: if reached(chosen.release) { 0 } else { chosen.release } }
    }

    /// New copies in set `slot`; the ones it held, with when frame
    /// generation is done with them. Nothing reads the new ones yet.
    fn install(&mut self, slot: usize, copies: C) -> Option<(C, u64)> {
        let chosen = &mut self.slots[slot];
        let release = std::mem::take(&mut chosen.release);
        chosen.copies.replace(copies).map(|old| (old, release))
    }

    /// The present the set of [`CopyPool::give_to_present`] was given to is
    /// made, and frame generation is done with it once the present queue's
    /// fence reaches `release` (0: at once): it is written again only after
    /// that. No set given: nothing changes.
    fn presented(&mut self, release: u64) {
        let Some(at) = self.presenting.take() else { return };
        self.last_tagged = Some(at);
        self.slots[at].release = release;
    }

    /// Takes every set's copies with when frame generation is done with
    /// them, and forgets which set is where.
    fn forget(&mut self) -> Vec<(C, u64)> {
        self.presenting = None;
        self.last_tagged = None;
        let mut taken = Vec::new();
        for slot in &mut self.slots {
            let slot = std::mem::replace(slot, CopySlot::empty());
            if let Some(copies) = slot.copies {
                taken.push((copies, slot.release));
            }
        }
        taken
    }
}

/// The sets of copies frames take in turn ([`CopyPool`]). Lock order: before
/// [`SUBMITTED`]; [`PENDING`] is never held when it is taken.
static COPIES: Mutex<CopyPool<Arc<InputCopies>>> = Mutex::new(CopyPool::new());

/// A set of [`COPIES`] is held for a recorded dispatch ([`CopyPool::owned`]).
static COPY_OWNED: AtomicBool = AtomicBool::new(false);

/// Dispatches whose copies were left out since the last report: every set
/// was in use.
static NO_COPY_SET: AtomicU64 = AtomicU64::new(0);

/// Dispatches whose copies were left out since the last report:
/// [`COPY_WAITS_MOST`] host lists waited already.
static WAITS_FULL: AtomicU64 = AtomicU64::new(0);

/// A host list that waits before it runs: an upscaler dispatch recorded
/// into it writes a set of copies frame generation may still read until the
/// present queue's fence reaches `value`.
#[derive(Debug, PartialEq, Eq)]
struct CopyWait {
    /// The host list's command list, as a raw pointer (only compared).
    host: usize,
    /// The title list it was recorded for, until the title submits that
    /// list; `None` after. Its host lists may run later than that (a part
    /// held behind a memory value wait), after the title reset the list.
    title: Option<usize>,
    value: u64,
}

/// The waits of host lists not yet sent to a host queue ([`COPY_WAITS`]).
struct CopyWaits(Vec<CopyWait>);

impl CopyWaits {
    const fn new() -> Self {
        CopyWaits(Vec::new())
    }

    /// Host list `host` of title list `title` waits for `value`; a second
    /// wait of the same pair keeps the later value. `false`, nothing noted,
    /// where [`COPY_WAITS_MOST`] wait already.
    fn register(&mut self, host: usize, title: usize, value: u64) -> bool {
        if let Some(wait) = self.0.iter_mut().find(|wait| wait.host == host && wait.title == Some(title)) {
            wait.value = wait.value.max(value);
            return true;
        }
        if self.0.len() >= COPY_WAITS_MOST {
            return false;
        }
        self.0.push(CopyWait { host, title: Some(title), value });
        true
    }

    /// The title submitted list `title`: the waits of its host lists stay
    /// until those are sent, whatever the title does with its list.
    fn hand_over(&mut self, title: usize) {
        for wait in &mut self.0 {
            if wait.title == Some(title) {
                wait.title = None;
            }
        }
    }

    /// Title list `title`'s recording was discarded before it was submitted:
    /// its host lists never run, nor go their waits.
    fn discard(&mut self, title: usize) {
        self.0.retain(|wait| wait.title != Some(title));
    }

    /// The host lists `sent` says are about to go to a queue: their waits
    /// taken, and the latest value of them back (0: none).
    fn take_max(&mut self, sent: impl Fn(usize) -> bool) -> u64 {
        let mut most = 0;
        self.0.retain(|wait| {
            let taken = sent(wait.host);
            if taken {
                most = most.max(wait.value);
            }
            !taken
        });
        most
    }
}

/// Waits of host lists not yet sent ([`copy_waits`]); and whether there are
/// any, changed only under that lock. Taken with no other lock held.
static COPY_WAITS: Mutex<CopyWaits> = Mutex::new(CopyWaits::new());
static COPY_WAITS_ANY: AtomicBool = AtomicBool::new(false);

/// The most [`COPY_WAITS`] at once. A wait goes when its host list is sent
/// or its recording discarded; this bounds what host lists never sent
/// would leave. A dispatch past it has its copies left out (its frame is
/// presented without inputs) rather than a wait dropped.
const COPY_WAITS_MOST: usize = 64;

/// Inputs by the title list their dispatch was recorded into, until that
/// list is submitted; and whether there are any.
static PENDING: Mutex<Vec<(usize, Inputs)>> = Mutex::new(Vec::new());
static PENDING_ANY: AtomicBool = AtomicBool::new(false);

/// The inputs of the dispatch last submitted, until a present takes them.
static SUBMITTED: Mutex<Option<Inputs>> = Mutex::new(None);

// Since the last report.
/// By generator ([`Generator::index`]).
static GENERATED: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
static PRESENTED: AtomicU64 = AtomicU64::new(0);
static TITLE_FRAMES: AtomicU64 = AtomicU64::new(0);
/// By generator.
static FAILED: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
static NO_INPUTS: AtomicU64 = AtomicU64::new(0);
static NO_CAMERA: AtomicU64 = AtomicU64::new(0);
static STEPPED_ASIDE: AtomicU64 = AtomicU64::new(0);
static RESETS: AtomicU64 = AtomicU64::new(0);
static LATE: AtomicU64 = AtomicU64::new(0);
static DROPPED: AtomicU64 = AtomicU64::new(0);
static COPIED: AtomicU64 = AtomicU64::new(0);
static UNSUBMITTED: AtomicU64 = AtomicU64::new(0);
/// Since the start; by generator.
static FEATURES: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
static COPIES_MADE: AtomicU64 = AtomicU64::new(0);

fn describe(texture: &ID3D12Resource) -> (D3D12_RESOURCE_DESC, (u64, u32, i32)) {
    // SAFETY: a live resource.
    let desc = unsafe { texture.GetDesc() };
    (desc, (desc.Width, desc.Height, desc.Format.0))
}

/// A texture of ours like `desc`, in `state`.
pub(crate) fn texture(desc: &D3D12_RESOURCE_DESC, state: D3D12_RESOURCE_STATES) -> Option<ID3D12Resource> {
    let host = crate::host::host()?;
    let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
    let mut made: Option<ID3D12Resource> = None;
    // SAFETY: plain creation of a texture.
    match unsafe { host.device.CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, desc, state, None, &mut made) } {
        Ok(()) => made.inspect(|t| {
            crate::hostmem::committed(crate::hostmem::Pool::FrameGen, &heap, t);
            crate::residency::set_resource(&host.device, t, crate::residency::Priority::Critical);
        }),
        Err(e) => {
            static SAID: AtomicBool = AtomicBool::new(false);
            if !SAID.swap(true, Relaxed) {
                tracing::warn!(
                    error = %e,
                    width = desc.Width,
                    height = desc.Height,
                    format = desc.Format.0,
                    "frame generation: a texture of ours could not be made (said once)"
                );
            }
            None
        }
    }
}

/// Our copies for a depth and a motion vector texture of the title, in the
/// set a dispatch of title list `key` writes ([`CopyPool::pick`]): the ones
/// there are if they fit, else new ones; with the release its list waits
/// for first, if any. `None`: a texture could not be made, or every set is
/// in use.
fn input_copies(depth: &ID3D12Resource, vectors: &ID3D12Resource, key: usize) -> Option<(Arc<InputCopies>, Picked)> {
    let (depth_desc, depth_key) = describe(depth);
    let (vectors_desc, vectors_key) = describe(vectors);
    let made_for = [depth_key, vectors_key];
    let sets = copy_sets();
    if sets <= 1 {
        // One set: the first, made again in place where it does not fit.
        let mut pool = held(&COPIES);
        let slot = &mut pool.slots[0].copies;
        if let Some(copies) = slot.as_ref().filter(|c| c.made_for == made_for) {
            return Some((copies.clone(), Picked { slot: 0, wait: 0 }));
        }
        let made = make_copies(depth_desc, vectors_desc, made_for)?;
        *slot = Some(made.clone());
        return Some((made, Picked { slot: 0, wait: 0 }));
    }
    let reached = crate::slfg::present_reached_by_now();
    let (picked, fits) = {
        let mut pool = held(&COPIES);
        let submitted = held(&SUBMITTED).as_ref().map(|inputs| inputs.slot);
        let Some(picked) = pool.pick(key, sets, submitted, reached) else {
            drop(pool);
            NO_COPY_SET.fetch_add(1, Relaxed);
            static SAID: AtomicBool = AtomicBool::new(false);
            if !SAID.swap(true, Relaxed) {
                tracing::warn!(
                    sets,
                    "frame generation: every set of input copies is in use; a frame goes without depth and motion vectors (said once)"
                );
            }
            return None;
        };
        COPY_OWNED.store(true, Relaxed);
        let fits = pool.slots[picked.slot].copies.as_ref().filter(|c| c.made_for == made_for).cloned();
        (picked, fits)
    };
    if let Some(copies) = fits {
        return Some((copies, picked));
    }
    // The set is held for `key`: no other dispatch takes it meanwhile.
    let made = make_copies(depth_desc, vectors_desc, made_for)?;
    let old = held(&COPIES).install(picked.slot, made.clone());
    if let Some((old, release)) = old {
        let_go_copies(old, release);
    }
    // New textures: frame generation reads none of them yet.
    Some((made, Picked { slot: picked.slot, wait: 0 }))
}

/// New copies for a depth and a motion vector texture of the title
/// described by `depth_desc` and `vectors_desc` (`made_for`).
fn make_copies(
    depth_desc: D3D12_RESOURCE_DESC,
    vectors_desc: D3D12_RESOURCE_DESC,
    made_for: [(u64, u32, i32); 2],
) -> Option<Arc<InputCopies>> {
    // As the title's, less what only its own use needs: a copy is written
    // by copies and read by the feature.
    let like = |mut desc: D3D12_RESOURCE_DESC| {
        desc.Alignment = 0;
        desc.Flags &= D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL;
        desc
    };
    let made = Arc::new(InputCopies {
        depth: texture(&like(depth_desc), INPUT_REST)?,
        vectors: texture(&like(vectors_desc), INPUT_REST)?,
        made_for,
    });
    let [depth_key, vectors_key] = made_for;
    COPIES_MADE.fetch_add(1, Relaxed);
    tracing::debug!(
        depth = format_args!("{}x{} format {}", depth_key.0, depth_key.1, depth_key.2),
        motion_vectors = format_args!("{}x{} format {}", vectors_key.0, vectors_key.1, vectors_key.2),
        "frame generation: copies of the frame's depth and motion vectors made"
    );
    Some(made)
}

/// Lets go of copies a set held: at once where no present on a queue of its
/// own gave them to frame generation (`release` 0; a list that names them
/// holds a share of its own until it has run), else once frame generation
/// is done with them.
fn let_go_copies(copies: Arc<InputCopies>, release: u64) {
    if release == 0 {
        drop(copies);
    } else {
        crate::slfg::retire_after_present(release, Box::new(copies));
    }
}

/// Notes that `list`, a host list of title list `key`, waits for the
/// present queue's fence to reach `value` before it runs ([`copy_waits`]).
/// `false`, counted and said once, where [`COPY_WAITS_MOST`] wait already:
/// then its copies are not recorded.
fn wait_before(key: usize, list: &HostList, value: u64) -> bool {
    let mut waits = held(&COPY_WAITS);
    if waits.register(list.list.as_raw() as usize, key, value) {
        COPY_WAITS_ANY.store(true, Relaxed);
        return true;
    }
    drop(waits);
    WAITS_FULL.fetch_add(1, Relaxed);
    static SAID: AtomicBool = AtomicBool::new(false);
    if !SAID.swap(true, Relaxed) {
        tracing::warn!(
            waiting = COPY_WAITS_MOST,
            "frame generation: too many lists not yet submitted wait for frame generation; a frame goes without depth and motion vectors (said once)"
        );
    }
    false
}

/// Before `runs` go to a host queue: the present queue fence's value they
/// wait for first (0: none), their waits taken. Their upscaler dispatches
/// write a set of copies frame generation may still read
/// (`crate::slfg::present_queue`). One relaxed load where no list waits.
pub(crate) fn copy_waits(runs: &[&HostList]) -> u64 {
    if !COPY_WAITS_ANY.load(Relaxed) {
        return 0;
    }
    let mut waits = held(&COPY_WAITS);
    let value = waits.take_max(|host| runs.iter().any(|run| run.list.as_raw() as usize == host));
    COPY_WAITS_ANY.store(!waits.0.is_empty(), Relaxed);
    value
}

/// The present [`for_streamline`] gave inputs to is made, and frame
/// generation is done with them once the present queue's fence reaches
/// `release` (0: at once; `crate::slfg::after_present`): their set is
/// written again only after that. No inputs given: nothing changes.
pub(crate) fn finish_streamline_present(release: u64) {
    held(&COPIES).presented(release);
}

/// What the card's time in [`dispatched`]'s copies goes under
/// (`crate::cardzones`).
pub(crate) const CARD_INPUTS: &str = "layer: frame generation's copies of depth and motion vectors";

/// The title's upscaler dispatch was answered on `list`, the host side of
/// `title_list`: the frame's depth and motion vectors are copied where the
/// dispatch stands, and its camera is read.
pub(crate) fn dispatched(list: &HostList, title_list: This, d: &Dispatched) {
    // Streamline's frame generation (`crate::slfg`) tags the same copies.
    if generated_each() == 0 && !(crate::slfg::live() && asked() != 0) {
        return;
    }
    let _zone = larp_tracy::zone!("frame generation: copy the frame's inputs");
    let (Some(depth), Some(vectors)) = (crate::resource::host_resource(d.depth), crate::resource::host_resource(d.vectors)) else {
        return;
    };
    let key = title_list as usize;
    let Some((copies, picked)) = input_copies(depth, vectors, key) else { return };
    // Frame generation may still read the set on the present queue: the
    // host queue that runs `list` waits for it first.
    if picked.wait != 0 && !wait_before(key, list, picked.wait) {
        return;
    }
    const COPY_SOURCE: u32 = 0x800;
    crate::list::uses(list, d.depth, COPY_SOURCE);
    crate::list::uses(list, d.vectors, COPY_SOURCE);
    crate::cardzones::own(list, CARD_INPUTS);
    // SAFETY: an open host list; the title's two textures in the layouts
    // it hands them to its upscaler in, which shaders read and so a copy
    // may (`crate::barriers`); our two, which every list leaves in their
    // state of rest.
    unsafe {
        list.list.ResourceBarrier(&[
            transition(&copies.depth, INPUT_REST, D3D12_RESOURCE_STATE_COPY_DEST),
            transition(&copies.vectors, INPUT_REST, D3D12_RESOURCE_STATE_COPY_DEST),
        ]);
        list.list.CopyResource(&copies.depth, depth);
        list.list.CopyResource(&copies.vectors, vectors);
        list.list.ResourceBarrier(&[
            transition(&copies.depth, D3D12_RESOURCE_STATE_COPY_DEST, INPUT_REST),
            transition(&copies.vectors, D3D12_RESOURCE_STATE_COPY_DEST, INPUT_REST),
        ]);
    }
    list.hold(Box::new(copies.clone()));
    COPIED.fetch_add(1, Relaxed);
    let inputs = Inputs {
        copies,
        slot: picked.slot,
        render: d.render,
        vectors_size: if d.vectors_at_output { d.upscale } else { d.render },
        vectors_scale: d.vectors_scale,
        jitter: d.jitter,
        reset: d.reset,
        planes: d.planes,
        fov: d.fov,
        depth_inverted: d.depth_inverted,
        vectors_jittered: d.vectors_jittered,
        vectors_at_output: d.vectors_at_output,
        camera: CAMERA_SOURCE.get().and_then(|read| read()),
    };
    let mut pending = held(&PENDING);
    // A list may record another upscaler dispatch before it is submitted.
    pending.retain(|(k, _)| *k != key);
    if pending.len() >= 8 {
        pending.remove(0);
        UNSUBMITTED.fetch_add(1, Relaxed);
    }
    pending.push((key, inputs));
    PENDING_ANY.store(true, Relaxed);
}

/// Test seam: whether `d`'s forwarded camera planes, field of view and depth
/// direction match `camera` under [`View::of_dispatch`].
#[cfg(test)]
pub(crate) fn dispatched_matches_camera(camera: &Camera, d: &Dispatched) -> bool {
    View::of_dispatch(camera, d.planes, d.fov, d.depth_inverted).is_some()
}

/// Remove only the dispatch recorded on this list.
pub(super) fn take_pending<T>(pending: &mut Vec<(usize, T)>, list: usize) -> Option<T> {
    let index = pending.iter().position(|(key, _)| *key == list)?;
    Some(pending.remove(index).1)
}

/// The title discards this recording on list reset or destruction. Inputs
/// already moved to SUBMITTED still belong to the upcoming present.
pub(crate) fn discard_recording(list: This) {
    let key = list as usize;
    if PENDING_ANY.load(Relaxed) {
        let mut pending = held(&PENDING);
        let _ = take_pending(&mut pending, key);
        PENDING_ANY.store(!pending.is_empty(), Relaxed);
    }
    // Its copies are never written: neither its set nor the waits of its
    // host lists not submitted stay (those of a submission do, until they
    // are sent: [`CopyWaits::hand_over`]).
    if COPY_OWNED.load(Relaxed) {
        let mut pool = held(&COPIES);
        pool.let_go(key);
        COPY_OWNED.store(pool.owned(), Relaxed);
    }
    if COPY_WAITS_ANY.load(Relaxed) {
        let mut waits = held(&COPY_WAITS);
        waits.discard(key);
        COPY_WAITS_ANY.store(!waits.0.is_empty(), Relaxed);
    }
}

/// The title submits `lists`, in this order, on the thread that presents:
/// on the card's queue now, or held by their queue until its waits are met
/// or that queue presents.
pub(crate) fn submitted(lists: &[This]) {
    if PENDING_ANY.load(Relaxed) {
        let mut pending = held(&PENDING);
        for &list in lists {
            if let Some(mut inputs) = take_pending(&mut pending, list as usize) {
                let mut submitted = held(&SUBMITTED);
                // A dispatch no present took: its reset still counts.
                inputs.reset |= submitted.as_ref().is_some_and(|earlier| earlier.reset);
                *submitted = Some(inputs);
            }
        }
        PENDING_ANY.store(!pending.is_empty(), Relaxed);
    }
    // Their sets are held through SUBMITTED now, or by no one (a dispatch
    // whose inputs were dropped unsubmitted). After PENDING is let go: the
    // lock order puts COPIES first.
    if COPY_OWNED.load(Relaxed) {
        let mut pool = held(&COPIES);
        for &list in lists {
            pool.let_go(list as usize);
        }
        COPY_OWNED.store(pool.owned(), Relaxed);
    }
    // Their host lists' waits stay until those are sent, also where they
    // are held behind a wait and the title resets its list first.
    if COPY_WAITS_ANY.load(Relaxed) {
        let mut waits = held(&COPY_WAITS);
        for &list in lists {
            waits.hand_over(list as usize);
        }
    }
}

#[cfg(test)]
#[test]
fn a_discarded_recording_has_no_inputs_when_its_list_is_reused() {
    let mut pending = vec![(1, "discarded recording"), (2, "another list")];
    assert_eq!(take_pending(&mut pending, 1), Some("discarded recording"));
    assert_eq!(take_pending(&mut pending, 1), None);
    assert_eq!(take_pending(&mut pending, 2), Some("another list"));
}

#[cfg(test)]
mod copy_pool_tests {
    use super::{COPY_SETS_MOST, COPY_WAITS_MOST, CopyPool, CopyWaits, Picked, take_submitted_for_present};

    type Pool = CopyPool<&'static str>;

    const LIST_A: usize = 0xa0;
    const LIST_B: usize = 0xb0;
    const LIST_C: usize = 0xc0;

    /// A pick by `key` with the present queue's fence at `completed`, copies
    /// made where the set has none.
    fn pick(pool: &mut Pool, key: usize, submitted: Option<usize>, completed: u64) -> Option<Picked> {
        let picked = pool.pick(key, COPY_SETS_MOST, submitted, |value| value <= completed)?;
        if pool.slots[picked.slot].copies.is_none() {
            let _ = pool.install(picked.slot, "copies");
        }
        Some(picked)
    }

    /// One frame: `key` dispatches, is submitted, its inputs are presented
    /// and frame generation is done with them at `release`. Its set.
    fn frame(pool: &mut Pool, key: usize, completed: u64, release: u64) -> usize {
        let slot = pick(pool, key, None, completed).expect("a free set").slot;
        pool.let_go(key);
        pool.give_to_present(slot);
        pool.presented(release);
        slot
    }

    #[test]
    fn one_set_is_always_the_first_with_nothing_waited_for() {
        let mut pool = Pool::new();
        let _ = pool.install(0, "copies");
        pool.give_to_present(0);
        pool.presented(10);
        pool.give_to_present(0);
        for key in [LIST_A, LIST_B] {
            assert_eq!(pool.pick(key, 1, Some(0), |_| false), Some(Picked { slot: 0, wait: 0 }));
        }
        assert!(!pool.owned(), "one set is held by no one");
        // Positive control: with more sets, that set is out.
        let picked = pool.pick(LIST_C, COPY_SETS_MOST, Some(0), |_| false).expect("a free set");
        assert_ne!(picked.slot, 0);
    }

    #[test]
    fn frames_take_two_sets_in_turn_and_never_make_a_third() {
        let mut pool = Pool::new();
        let mut slots = Vec::new();
        for n in 1..=6 {
            // Frame generation is done with every frame before the next one.
            slots.push(frame(&mut pool, LIST_A, n, n));
        }
        assert_eq!(slots, [0, 1, 0, 1, 0, 1]);
        assert!(pool.slots[2].copies.is_none(), "no third set made");
        // Frame generation still reading: the next frame takes the other
        // set, made before, and its queue waits for that set's release.
        let mut pool = Pool::new();
        assert_eq!(frame(&mut pool, LIST_A, 0, 10), 0);
        assert_eq!(frame(&mut pool, LIST_A, 0, 11), 1);
        assert_eq!(pick(&mut pool, LIST_A, None, 0), Some(Picked { slot: 0, wait: 10 }));
        assert!(pool.slots[2].copies.is_none(), "a wait, not a third set");
        // Reached by then: no wait.
        let mut pool = Pool::new();
        frame(&mut pool, LIST_A, 0, 10);
        frame(&mut pool, LIST_A, 0, 11);
        assert_eq!(pick(&mut pool, LIST_A, None, 10), Some(Picked { slot: 0, wait: 0 }));
    }

    /// Turning to the other set at every dispatch let a second dispatch
    /// before the present, or one recorded again after a discard, write the
    /// set frame generation was reading.
    #[test]
    fn dispatches_before_the_present_keep_one_set() {
        let mut pool = Pool::new();
        frame(&mut pool, LIST_A, 0, 10);
        frame(&mut pool, LIST_A, 0, 11);
        assert_eq!(pool.last_tagged, Some(1));
        let first = pick(&mut pool, LIST_A, None, 0).expect("a free set").slot;
        assert_ne!(first, 1, "not the set the last present gave frame generation");
        for _ in 0..3 {
            assert_eq!(pick(&mut pool, LIST_A, None, 0).map(|p| p.slot), Some(first), "the same list keeps its set");
        }
        // Another list recording meanwhile writes neither.
        let other = pick(&mut pool, LIST_B, None, 0).expect("a free set").slot;
        assert!(other != first && other != 1, "{other}");
        // A's dispatch submitted: its set is SUBMITTED's now. A list
        // recording before the present takes neither that one nor B's: the
        // last present's set is left, and its queue waits for it.
        pool.let_go(LIST_A);
        assert_eq!(pick(&mut pool, LIST_C, Some(first), 0), Some(Picked { slot: 1, wait: 11 }));
    }

    #[test]
    fn a_discarded_recording_never_moves_onto_the_set_being_read() {
        let mut pool = Pool::new();
        frame(&mut pool, LIST_A, 0, 10);
        frame(&mut pool, LIST_A, 0, 11);
        let tagged = pool.last_tagged.expect("a present made");
        for _ in 0..4 {
            let slot = pick(&mut pool, LIST_A, None, 0).expect("a free set").slot;
            assert_ne!(slot, tagged);
            // The title resets the list without submitting it.
            pool.let_go(LIST_A);
            assert!(!pool.owned());
        }
    }

    #[test]
    fn a_frame_recorded_while_two_others_are_in_flight_takes_a_third_set() {
        let mut pool = Pool::new();
        frame(&mut pool, LIST_A, 0, 10);
        frame(&mut pool, LIST_A, 0, 11);
        // Frame N is being presented from set 0, frame N+1 submitted in set 1.
        pool.give_to_present(0);
        let submitted = Some(1);
        let picked = pick(&mut pool, LIST_C, submitted, 0).expect("a third set");
        assert_eq!(picked, Picked { slot: 2, wait: 0 }, "a new set, nothing to wait for");
        // Nothing else is free: no fourth dispatch writes 0, 1 or 2.
        assert_eq!(pick(&mut pool, LIST_B, submitted, u64::MAX - 1), None);
        // Positive control: once the present is made, its set waits for its
        // release and is the one left.
        pool.presented(12);
        assert_eq!(pick(&mut pool, LIST_B, submitted, 0), Some(Picked { slot: 0, wait: 12 }));
    }

    #[test]
    fn replaced_and_forgotten_copies_carry_their_release() {
        let mut pool = Pool::new();
        frame(&mut pool, LIST_A, 0, 10);
        assert_eq!(pool.install(0, "bigger copies"), Some(("copies", 10)));
        assert_eq!(pool.slots[0].release, 0, "nothing reads the new ones yet");
        frame(&mut pool, LIST_B, 0, 11);
        let mut forgotten = pool.forget();
        forgotten.sort_by_key(|(copies, _)| *copies);
        assert_eq!(forgotten, vec![("bigger copies", 0), ("copies", 11)]);
        assert_eq!((pool.presenting, pool.last_tagged), (None, None));
        assert!(pool.slots.iter().all(|slot| slot.copies.is_none() && slot.release == 0 && slot.owner.is_none()));
    }

    const HOST_A: usize = 0x1a0;
    const HOST_B: usize = 0x1b0;

    /// A list after a memory value wait is held and runs after the title may
    /// have reset or dropped its list: the wait of its host list stays.
    #[test]
    fn a_submitted_lists_wait_outlives_the_titles_reset() {
        let mut waits = CopyWaits::new();
        assert!(waits.register(HOST_A, LIST_A, 5));
        // A decoy of another title list, not submitted, which the title
        // resets too.
        assert!(waits.register(HOST_B, LIST_B, 9));
        waits.hand_over(LIST_A);
        waits.discard(LIST_A);
        waits.discard(LIST_B);
        assert_eq!(waits.take_max(|host| host == HOST_B), 0, "a discarded recording's wait went");
        assert_eq!(waits.take_max(|host| host == HOST_A), 5, "the held part still waits");
        assert!(waits.0.is_empty(), "taken once sent");
    }

    #[test]
    fn a_recording_discarded_before_its_submission_waits_for_nothing() {
        let mut waits = CopyWaits::new();
        assert!(waits.register(HOST_A, LIST_A, 5));
        assert!(waits.register(HOST_B, LIST_B, 9));
        waits.discard(LIST_A);
        assert_eq!(waits.take_max(|host| host == HOST_A), 0);
        // Positive control: the other title list's wait is untouched.
        assert_eq!(waits.take_max(|host| host == HOST_B), 9);
    }

    #[test]
    fn waits_of_one_submission_combine_to_the_latest() {
        let mut waits = CopyWaits::new();
        assert!(waits.register(HOST_A, LIST_A, 5));
        // Recorded again into the same host list: one wait, the later value,
        // whichever order they come in.
        assert!(waits.register(HOST_A, LIST_A, 7));
        assert!(waits.register(HOST_A, LIST_A, 6));
        assert_eq!(waits.0.len(), 1);
        assert!(waits.register(HOST_B, LIST_B, 4));
        // A list not in this submission keeps its wait.
        assert!(waits.register(0x1c0, LIST_C, 12));
        assert_eq!(waits.take_max(|host| host == HOST_A || host == HOST_B), 7);
        assert_eq!(waits.take_max(|host| host == HOST_A || host == HOST_B), 0, "taken once");
        assert_eq!(waits.take_max(|_| true), 12);
    }

    #[test]
    fn waits_past_the_most_are_refused_not_dropped() {
        let mut waits = CopyWaits::new();
        for host in 0..COPY_WAITS_MOST {
            assert!(waits.register(host, LIST_A, host as u64 + 1));
        }
        assert!(!waits.register(COPY_WAITS_MOST, LIST_A, 1000), "refused when full");
        // Positive control: a wait already noted still takes a later value.
        assert!(waits.register(0, LIST_A, 2000));
        assert_eq!(waits.take_max(|_| true), 2000);
    }

    /// Taking `SUBMITTED` for Streamline must mark `presenting` under the same
    /// lock pair so a concurrent recorder cannot pick the slot with its old
    /// reached release while validation runs, and a rejection frees it without
    /// altering `last_tagged` or its release.
    #[test]
    fn submitted_to_presenting_handoff_never_exposes_slot_to_a_concurrent_pick() {
        let mut pool = Pool::new();
        assert_eq!(frame(&mut pool, LIST_A, 1, 1), 0);
        assert_eq!(frame(&mut pool, LIST_A, 2, 2), 1);
        assert_eq!(pool.last_tagged, Some(1));

        let next = pick(&mut pool, LIST_A, None, 2).expect("reuses reached slot 0");
        assert_eq!(next, Picked { slot: 0, wait: 0 });
        let mut submitted = Some(next.slot);
        pool.let_go(LIST_A);

        let handed = take_submitted_for_present(&mut pool, &mut submitted, true, |&slot| slot);
        assert_eq!(handed, Some(0));
        assert_eq!(submitted, None);
        assert_eq!(pool.presenting, Some(0));

        // Concurrent recorder during validation: slot 0 is still protected.
        let concurrent = pick(&mut pool, LIST_B, submitted, 2).expect("another free slot");
        assert_ne!(concurrent.slot, 0, "presenting slot must not be handed out mid-validation");
        pool.let_go(LIST_B);

        // Rejection releases `presenting` without clobbering `last_tagged` or `release`.
        pool.cancel_present();
        assert_eq!(pool.presenting, None);
        assert_eq!(pool.last_tagged, Some(1));
        assert_eq!(pool.slots[0].release, 1);
        assert_eq!(pick(&mut pool, LIST_C, None, 2), Some(Picked { slot: 0, wait: 0 }));
        pool.let_go(LIST_C);

        // Disabled path consumes `SUBMITTED` without reserving `presenting`.
        let mut disabled = Some(1usize);
        assert_eq!(take_submitted_for_present(&mut pool, &mut disabled, false, |&slot| slot), None);
        assert_eq!(disabled, None);
        assert_eq!(pool.presenting, None);
    }
}

type M4 = [[f64; 4]; 4];

fn mul(a: &M4, b: &M4) -> M4 {
    let mut out = [[0.0; 4]; 4];
    for (i, row) in out.iter_mut().enumerate() {
        for (j, v) in row.iter_mut().enumerate() {
            *v = (0..4).map(|k| a[i][k] * b[k][j]).sum();
        }
    }
    out
}

fn single(m: &M4) -> [[f32; 4]; 4] {
    m.map(|row| row.map(|v| v as f32))
}

/// A far plane from here on is at infinity: the projections leave it out, and
/// the far distance that goes with them is this one, which is finite.
const FAR_LIMIT: f32 = 1e30;

/// A camera as the feature wants it. Vectors are rows and a matrix stands
/// to their right, as in the title: translation in the fourth row.
#[derive(Clone, Copy)]
struct View {
    /// Camera space to the world, and back.
    to_world: M4,
    from_world: M4,
    /// Camera space to clip space without jitter, and back.
    to_clip: M4,
    from_clip: M4,
    near: f32,
    far: f32,
    /// Radians.
    fov: f32,
    aspect: f32,
}

impl View {
    /// From the title's camera, if it is one: finite, its axes of length
    /// one and at right angles, and its projection the one the dispatch
    /// names.
    fn of(camera: &Camera, inputs: &Inputs) -> Option<View> {
        View::of_dispatch(camera, inputs.planes, inputs.fov, inputs.depth_inverted)
    }

    /// [`View::of`], from what it reads of the dispatch: its two planes, its
    /// field of view in radians and whether its depth is inverted.
    ///
    /// The dispatch names the camera's projection when its near plane, its
    /// far plane and its field of view are each the record's to a thousandth.
    /// A far plane at infinity ([`FAR_LIMIT`]) is the record's only if the
    /// record's is there too, and the projection is then the one without a
    /// far plane. A dispatch with a plane or a field of view no projection
    /// has (not a number, not positive, half a turn or more) names none.
    fn of_dispatch(camera: &Camera, planes: [f32; 2], dispatch_fov: f32, depth_inverted: bool) -> Option<View> {
        let m = camera.matrix;
        let axis = |i: usize| [f64::from(m[i][0]), f64::from(m[i][1]), f64::from(m[i][2])];
        let (right, up, back, at) = (axis(0), axis(1), axis(2), axis(3));
        let dot = |a: [f64; 3], b: [f64; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
        let all = [right, up, back, at];
        if !all.iter().flatten().all(|v| v.is_finite()) {
            return None;
        }
        let unit = |a: [f64; 3]| (dot(a, a) - 1.0).abs() < 0.02;
        let square = |a: [f64; 3], b: [f64; 3]| dot(a, b).abs() < 0.02;
        if !(unit(right) && unit(up) && unit(back) && square(right, up) && square(up, back) && square(back, right)) {
            return None;
        }
        // Whichever way round the record has them (the title swaps the
        // dispatch's two when its depth is inverted).
        let distance = |v: f32| if v >= FAR_LIMIT { f64::INFINITY } else { f64::from(v) };
        let (near, far) = (distance(camera.near.min(camera.far)), distance(camera.near.max(camera.far)));
        let fov = f64::from(camera.fov_degrees).to_radians();
        let aspect = f64::from(camera.aspect);
        if !(near > 0.0 && far > near && fov > 0.01 && fov < 3.1 && aspect > 0.1 && aspect < 10.0) {
            return None;
        }
        // (`min` and `max` below pass over a NaN, so it is refused first.)
        let dispatch_fov = f64::from(dispatch_fov);
        if !(planes.iter().all(|&p| p > 0.0) && dispatch_fov > 0.0 && dispatch_fov < std::f64::consts::PI) {
            return None;
        }
        // The dispatch's planes and field of view come from this record.
        let (least, most) = (distance(planes[0].min(planes[1])), distance(planes[0].max(planes[1])));
        // (Infinity is close to itself alone: a share of it bounds nothing.)
        let close = |a: f64, b: f64| a == b || (a - b).abs() <= 1e-3 * a.abs().max(b.abs()).min(f64::MAX);
        if !(close(near, least) && close(far, most) && close(fov, dispatch_fov)) {
            return None;
        }
        let to_world = [
            [right[0], right[1], right[2], 0.0],
            [up[0], up[1], up[2], 0.0],
            [back[0], back[1], back[2], 0.0],
            [at[0], at[1], at[2], 1.0],
        ];
        // The inverse of a rotation and a translation.
        let from_world = [
            [right[0], up[0], back[0], 0.0],
            [right[1], up[1], back[1], 0.0],
            [right[2], up[2], back[2], 0.0],
            [-dot(at, right), -dot(at, up), -dot(at, back), 1.0],
        ];
        // The camera looks down its negative third axis; depth runs from 0
        // at the near plane to 1 at the far one, or the other way round.
        let (sx, sy) = (1.0 / ((fov / 2.0).tan() * aspect), 1.0 / (fov / 2.0).tan());
        let (a, b) = match (far.is_infinite(), depth_inverted) {
            (false, true) => (near / (far - near), near * far / (far - near)),
            (false, false) => (far / (near - far), near * far / (near - far)),
            (true, true) => (0.0, near),
            (true, false) => (-1.0, -near),
        };
        let to_clip = [[sx, 0.0, 0.0, 0.0], [0.0, sy, 0.0, 0.0], [0.0, 0.0, a, -1.0], [0.0, 0.0, b, 0.0]];
        let from_clip = [[1.0 / sx, 0.0, 0.0, 0.0], [0.0, 1.0 / sy, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0 / b], [0.0, 0.0, -1.0, a / b]];
        Some(View { to_world, from_world, to_clip, from_clip, near: near as f32, far: (far as f32).min(FAR_LIMIT), fov: fov as f32, aspect: aspect as f32 })
    }

    /// This camera's clip space to `other`'s.
    fn clip_to_clip_of(&self, other: &View) -> M4 {
        mul(&mul(&mul(&self.from_clip, &self.to_world), &other.from_world), &other.to_clip)
    }

    /// The camera in the world: its right, up and forward axes and its
    /// position.
    fn axes(&self) -> [[f32; 3]; 4] {
        let row = |i: usize, sign: f64| [0, 1, 2].map(|j| (self.to_world[i][j] * sign) as f32);
        [row(0, 1.0), row(1, 1.0), row(2, -1.0), row(3, 1.0)]
    }
}

/// Camera matrices and world basis for a single upscaler dispatch,
/// derived from the title's viewport record and validated against the
/// dispatch's planes and field of view ([`View::of_dispatch`]). Row-major,
/// right-handed (`clip = [x, y, z, 1] * M`), matching NVIDIA NGX
/// expectations; the camera looks down its negative `back` axis.
#[derive(Clone, Copy, Debug)]
pub(crate) struct DispatchView {
    /// The world to camera space, and camera space to clip space without
    /// jitter.
    pub(crate) world_to_view: [[f32; 4]; 4],
    pub(crate) view_to_clip: [[f32; 4]; 4],
    /// The camera's axes in the world, of length one: `back` points away
    /// from what it looks at (forward is its negative).
    pub(crate) right: [f32; 3],
    pub(crate) up: [f32; 3],
    pub(crate) back: [f32; 3],
    /// The projection's horizontal and vertical scale: one over the tangent
    /// of half the field of view, the horizontal one divided by the aspect.
    pub(crate) scale: [f32; 2],
}

impl DispatchView {
    fn from_view(view: &View) -> Self {
        let axis = |i: usize| [0, 1, 2].map(|j| view.to_world[i][j] as f32);
        DispatchView {
            world_to_view: single(&view.from_world),
            view_to_clip: single(&view.to_clip),
            right: axis(0),
            up: axis(1),
            back: axis(2),
            scale: [view.to_clip[0][0] as f32, view.to_clip[1][1] as f32],
        }
    }

    /// [`dispatch_view`] for camera record `camera`.
    fn of_dispatch(camera: &Camera, planes: [f32; 2], fov: f32, depth_inverted: bool) -> Option<Self> {
        View::of_dispatch(camera, planes, fov, depth_inverted).map(|view| DispatchView::from_view(&view))
    }
}

/// The title's camera for the dispatch being recorded, on the thread that
/// records it ([`set_camera_source`]), as a [`DispatchView`]: `None` without
/// a camera source, without a camera this frame, or when the camera is no
/// camera or not the one the dispatch's two planes (either way round),
/// field of view in radians and depth direction name ([`View::of_dispatch`]).
pub(crate) fn dispatch_view(planes: [f32; 2], fov: f32, depth_inverted: bool) -> Option<DispatchView> {
    let camera = CAMERA_SOURCE.get()?()?;
    DispatchView::of_dispatch(&camera, planes, fov, depth_inverted)
}

/// A list of ours and its allocator, our fence's value behind its last
/// run, and that run's marks for the card's time.
struct OwnList {
    allocator: ID3D12CommandAllocator,
    list: ID3D12GraphicsCommandList,
    sent: u64,
    zones: crate::cardzones::OwnerLanded,
    /// The picture its last run put into the window ([`Presenting::show`]);
    /// none for its other work.
    shown: Option<Shown>,
}

/// What the card's time goes under (`crate::cardzones`) in the list that
/// generates, before the generation; and in a list that shows a picture.
const CARD_KEPT: &str = "layer: frame generation's copies of the title's picture";
const CARD_SHOWN: &str = "layer: frame generation's pictures into the window";

/// Of lists whose last runs our fence was signalled `sent` behind (0: never
/// run), the places of those that have run by the fence's value `finished`,
/// in the order they ran.
fn ran_in_order(sent: impl Iterator<Item = u64>, finished: u64) -> Vec<usize> {
    let mut ran: Vec<(u64, usize)> = sent
        .enumerate()
        .filter(|&(_, sent)| sent != 0 && sent <= finished)
        .map(|(place, sent)| (sent, place))
        .collect();
    ran.sort_unstable();
    ran.into_iter().map(|(_, place)| place).collect()
}

/// The pictures of ours a frame goes through: the title's own, kept until
/// it is shown, and the generated ones; and our copies of the planes the
/// title lays over its picture, each with the format it is read in.
struct Pictures {
    kept: ID3D12Resource,
    generated: Vec<ID3D12Resource>,
    over: Vec<(ID3D12Resource, DXGI_FORMAT)>,
    made_for: (u32, u32, i32),
    /// Width, height and format of each of the title's planes over it.
    over_for: Vec<(u64, u32, i32)>,
}

/// What a generator's feature is made for: one is made again when any of
/// it changes.
#[derive(Clone, Copy, PartialEq, Debug)]
struct Made {
    generator: Generator,
    /// The pictures' width, height and format.
    picture: (u32, u32, i32),
    render: [u32; 2],
    /// FSR's creation flags ([`crate::fsrfg::flags`]); 0 for DLSS.
    flags: u32,
}

#[cfg(test)]
#[test]
fn mvfg_context_matches_the_motion_grid_for_both_vector_resolutions() {
    let render = [1280, 720];
    let display = [1920, 1080];
    assert_eq!(Generator::Mvfg.input_size(render, render), render);
    assert_eq!(Generator::Mvfg.input_size(render, display), display);
    for generator in [Generator::Dlss, Generator::Fsr, Generator::Ditto] {
        assert_eq!(generator.input_size(render, display), render);
    }
    let copies = [(1280, 720, 0), (1920, 1080, 0)];
    assert!(input_sizes_fit(render, display, copies));
    assert!(!input_sizes_fit(display, display, copies));
    assert!(!input_sizes_fit(render, [1920, 1081], copies));
    assert!(!input_sizes_fit(render, [0, 1080], copies));
}

/// A generator's feature: NGX's, or AMD's context.
struct Feature {
    of: Of,
    made_for: Made,
}

enum Of {
    Ngx(NgxFeature),
    Fsr(crate::fsrfg::Context),
    Mvfg(crate::mvfg::Context),
}

/// NGX's feature and the map it is evaluated with.
struct NgxFeature {
    handle: usize,
    params: usize,
}

impl Drop for NgxFeature {
    fn drop(&mut self) {
        let Some(ngx) = crate::dlss::ngx() else { return };
        let _held = crate::dlss::lock();
        // SAFETY: a handle and a map from the core; every list of ours that
        // evaluated the feature has run ([`Presenting::retire`], or waited
        // for when frame generation goes off: [`switch`]).
        unsafe {
            let result = (ngx.release)(self.handle as *mut c_void);
            if !succeeded(result) {
                tracing::warn!(result = %result_text(result), "DLSS frame generation: the feature could not be released");
            }
            (ngx.destroy)(self.params as *mut Params);
        }
    }
}

/// One of our pictures to show.
#[derive(Clone, Copy, PartialEq)]
enum Shown {
    Generated(usize),
    Kept,
}

/// A late pacer cannot display pictures at deadlines already passed.
/// Keep the newest one due, but never skip the title's own picture.
fn take_due(waiting: &mut VecDeque<(Instant, Shown)>, now: Instant) -> Option<(Shown, u64)> {
    let mut skipped = 0;
    while let Some(&(at, shown)) = waiting.front() {
        if at > now { break; }
        waiting.pop_front();
        if shown == Shown::Kept || waiting.front().is_none_or(|&(next, _)| next > now) {
            return Some((shown, skipped));
        }
        skipped += 1;
    }
    None
}

/// From 4× up (three or more pictures waiting), shifting every pending
/// deadline can consume the entire gap before the next render. Fit them
/// between the first generated frame and the original title-frame deadline
/// instead. The title frame never moves later: when the first generated frame
/// is ready only after its deadline, the generated ones are clamped to it and
/// `take_due` skips them. 2× and 3× keep the uniform shift.
fn anchor_deadlines(waiting: &mut VecDeque<(Instant, Shown)>, start: Instant, shift: Duration) {
    let n = waiting.len() as u32;
    if n >= 3 {
        let last = waiting.back().unwrap().0;
        let first = (start + shift).min(last);
        let span = last.saturating_duration_since(first);
        for (i, (at, _)) in waiting.iter_mut().enumerate() {
            *at = first + span * (i as u32 + 1) / n;
        }
    } else {
        for (at, _) in waiting {
            *at += shift;
        }
    }
}

#[cfg(test)]
#[test]
fn four_x_anchor_preserves_the_title_deadline() {
    let start = Instant::now();
    let at = |ms| start + Duration::from_millis(ms);
    let times = |q: &VecDeque<(Instant, Shown)>| q.iter().map(|(at, _)| *at).collect::<Vec<_>>();
    let mut pending = VecDeque::from([
        (at(8), Shown::Generated(1)),
        (at(16), Shown::Generated(2)),
        (at(24), Shown::Kept),
    ]);
    anchor_deadlines(&mut pending, start, Duration::from_millis(6));
    assert_eq!(times(&pending), [at(12), at(18), at(24)]);

    // 5× and 6×: the title's own deadline stays, the generated ones are fitted before it.
    let mut five_x = VecDeque::from([
        (at(10), Shown::Generated(1)),
        (at(20), Shown::Generated(2)),
        (at(30), Shown::Generated(3)),
        (at(40), Shown::Kept),
    ]);
    anchor_deadlines(&mut five_x, start, Duration::from_millis(8));
    assert_eq!(times(&five_x), [at(16), at(24), at(32), at(40)]);
    let mut six_x = VecDeque::from([
        (at(8), Shown::Generated(1)),
        (at(16), Shown::Generated(2)),
        (at(24), Shown::Generated(3)),
        (at(32), Shown::Generated(4)),
        (at(40), Shown::Kept),
    ]);
    anchor_deadlines(&mut six_x, start, Duration::from_millis(5));
    assert_eq!(times(&six_x), [at(12), at(19), at(26), at(33), at(40)]);

    // 2× and 3× keep the uniform shift.
    let mut two_x = VecDeque::from([(at(16), Shown::Kept)]);
    anchor_deadlines(&mut two_x, start, Duration::from_millis(6));
    assert_eq!(times(&two_x), [at(22)]);
    let mut three_x = VecDeque::from([(at(10), Shown::Generated(1)), (at(20), Shown::Kept)]);
    anchor_deadlines(&mut three_x, start, Duration::from_millis(6));
    assert_eq!(times(&three_x), [at(16), at(26)]);

    // A first frame made after the title's deadline keeps the title at 24 ms;
    // the late generated frames are clamped to it and skipped.
    let mut late = VecDeque::from([
        (at(8), Shown::Generated(1)),
        (at(16), Shown::Generated(2)),
        (at(24), Shown::Kept),
    ]);
    anchor_deadlines(&mut late, start, Duration::from_millis(30));
    assert_eq!(times(&late), [at(24), at(24), at(24)]);
    assert!(take_due(&mut late, at(24)) == Some((Shown::Kept, 2)));
    assert!(late.is_empty());
}

#[cfg(test)]
#[test]
fn four_x_wake_past_the_cap_keeps_the_title_deadline() {
    // The pacer's own path at 4x: a 32 ms title interval, a fence wake at
    // 25 ms, the shift capped by `anchor_wait_cap` (7 ms).
    let start = Instant::now();
    let at = |ms| start + Duration::from_millis(ms);
    let most = anchor_wait_cap(Duration::from_millis(32), 3);
    assert_eq!(most, Duration::from_millis(7));
    let took = Duration::from_millis(25);
    let mut pending = VecDeque::from([
        (at(8), Shown::Generated(1)),
        (at(16), Shown::Generated(2)),
        (at(24), Shown::Kept),
    ]);
    anchor_deadlines(&mut pending, start, took.min(most));
    assert_eq!(pending.back().map(|&(at, _)| at), Some(at(24)));
    // A uniform shift would leave `Kept` due at 31 ms and show `Generated(2)` at 25.
    assert!(take_due(&mut pending, start + took) == Some((Shown::Kept, 2)));
    assert!(pending.is_empty());
}

#[cfg(test)]
#[test]
fn late_pacer_skips_only_superseded_generated_pictures() {
    let t = Instant::now();
    let at = |ms| t + Duration::from_millis(ms);
    let batch = || VecDeque::from([(at(8), Shown::Generated(1)), (at(16), Shown::Generated(2)), (at(24), Shown::Kept)]);
    let mut q = batch();
    assert!(take_due(&mut q, at(7)).is_none());
    for (ms, want) in [(8, Shown::Generated(1)), (16, Shown::Generated(2)), (24, Shown::Kept)] {
        assert!(take_due(&mut q, at(ms)) == Some((want, 0)));
    }
    let mut q = batch();
    assert!(take_due(&mut q, at(17)) == Some((Shown::Generated(2), 1)));
    assert!(take_due(&mut q, at(24)) == Some((Shown::Kept, 0)));
    let mut q = batch();
    assert!(take_due(&mut q, at(40)) == Some((Shown::Kept, 2)));
    assert!(q.is_empty());
}

/// Everything the presenting side has, under one lock: the thread that
/// presents the title's frames and [`pacer`] take turns.
struct Presenting {
    swap_chain: IDXGISwapChain3,
    /// The size and format of the swap chain's buffers.
    window: ([u32; 2], DXGI_FORMAT),
    fence: ID3D12Fence,
    /// The value last signalled behind a list of ours.
    sent: u64,
    /// Auto-reset Win32 event signalled when `fence` reaches `sent`.
    event: HANDLE,
    /// Once a drain fails, poll that submission on later presents without
    /// registering another event or spending another two seconds on it.
    deferred: Option<(u64, Drained)>,
    lists: Vec<OwnList>,
    pictures: Option<Arc<Pictures>>,
    /// Window-sized premultiplied-alpha UI target registered with AMD's proxy
    /// swap chain (`PROXY_UI_REST` between uses) when separate UI planes are present.
    proxy_ui: Option<(ID3D12Resource, [u32; 2], i32)>,
    feature: Option<Arc<Feature>>,
    /// What a feature that could not be made was asked for: not asked again.
    refused: Option<Made>,
    /// Things lists of ours name, each until our fence passes its value.
    retiring: Vec<(u64, Box<dyn std::any::Any + Send>)>,
    /// The pictures still to show of the title's last frame, with their times.
    waiting: VecDeque<(Instant, Shown)>,
    /// The title's last present, and the time between its presents.
    last: Option<Instant>,
    /// When a generated picture was last successfully shown.
    #[cfg(feature = "diagnostics")]
    last_generated_shown: Option<Instant>,
    /// Whether the current gap in shown generated pictures has been logged.
    #[cfg(feature = "diagnostics")]
    generated_gap_reported: bool,
    /// Whether the current long-present interval has been logged.
    #[cfg(feature = "diagnostics")]
    long_interval_reported: bool,
    interval: Duration,
    /// The last frame's camera, if the frame before this one was generated to.
    earlier: Option<View>,
    /// The next evaluation starts anew: the frame before it was not given
    /// to the feature.
    anew: bool,
    /// The time between the title's last two presents.
    step: Duration,
    failures: u32,
    /// The first generated picture of the title's last frame, until the card
    /// has made it: our fence's value behind it, the title's present, and
    /// when it was sent ([`Anchor`]).
    /// The pictures that wait are shown at their steps from when it is made
    /// ([`pacer`]), not from the present: it is shown the moment it is made,
    /// a generation's time after the present, and the title's own picture,
    /// ready long before its time, would otherwise follow it by that much
    /// less than a step (short and long steps in turn).
    anchor: Option<Anchor>,
    /// Closed-loop GPU-work-midpoint pacer for 2x FG (`LARP_FG_MIDFRAME`).
    mid: Midframe,
    /// Every picture [`Self::show`] presents, from the title's present (the first generated
    /// one, and the title's own when generation fails) and from [`pacer`] (the rest).
    meter: ShownMeter,
    /// The picture the next [`Self::run`] puts into the window, set by [`Self::show`].
    showing: Option<Shown>,
}

/// Packed manual 2x midframe tracking state: `(gen: 32b, state: 16b, lists: 16b)`.
/// Sharing a single atomic word binds every submission's state snapshot and list-count
/// increment to the same frame generation, so a submitter paused across disable and
/// rollover cannot add stale command lists into the next frame's sample or inject late.
static MIDFRAME: AtomicU64 = AtomicU64::new(0);

const MIDFRAME_COUNT_BITS: u32 = 16;
const MIDFRAME_COUNT_MASK: u64 = (1u64 << MIDFRAME_COUNT_BITS) - 1;
const MIDFRAME_MAX_COUNT: u32 = MIDFRAME_COUNT_MASK as u32;
const MIDFRAME_STATE_SHIFT: u32 = MIDFRAME_COUNT_BITS;
const MIDFRAME_GEN_SHIFT: u32 = MIDFRAME_COUNT_BITS * 2;
const MIDFRAME_GEN_MASK: u32 = u32::MAX;

/// Encoded state sentinel when manual 2x midframe tracking is disabled
/// (FG off, Streamline FG, FSR proxy, 3x/4x FG, stepped-aside frames, resize).
const MIDFRAME_DISABLED: u32 = 0;

/// Encoded state sentinel when manual 2x FG is active and counting command
/// lists, while midframe injection is disarmed for the current frame.
const MIDFRAME_COUNTING: u32 = MIDFRAME_MAX_COUNT;

const fn next_midframe_gen(epoch: u32) -> u32 {
    epoch.wrapping_add(1) & MIDFRAME_GEN_MASK
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum MidframeState {
    Disabled,
    Counting,
    Armed(u32),
}

impl MidframeState {
    const fn decode_raw(raw: u32) -> Self {
        let masked = raw & MIDFRAME_MAX_COUNT;
        match masked {
            MIDFRAME_DISABLED => Self::Disabled,
            MIDFRAME_COUNTING => Self::Counting,
            target => Self::Armed(target),
        }
    }

    const fn encode_raw(self) -> u32 {
        match self {
            Self::Disabled => MIDFRAME_DISABLED,
            Self::Counting => MIDFRAME_COUNTING,
            Self::Armed(target) => {
                if target == MIDFRAME_DISABLED {
                    1
                } else if target >= MIDFRAME_COUNTING {
                    MIDFRAME_COUNTING - 1
                } else {
                    target
                }
            }
        }
    }

    const fn for_present(target: usize) -> Self {
        if target == 0 {
            Self::Counting
        } else if target >= MIDFRAME_COUNTING as usize {
            Self::Armed(MIDFRAME_COUNTING - 1)
        } else {
            Self::Armed(target as u32)
        }
    }

    const fn is_armed(self) -> bool {
        matches!(self, Self::Armed(_))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct MidframePacked {
    epoch: u32,
    state: MidframeState,
    lists: u32,
}

impl MidframePacked {
    const fn new(epoch: u32, state: MidframeState, lists: u32) -> Self {
        Self {
            epoch: epoch & MIDFRAME_GEN_MASK,
            state,
            lists: if lists > MIDFRAME_MAX_COUNT { MIDFRAME_MAX_COUNT } else { lists },
        }
    }

    const fn decode(raw: u64) -> Self {
        Self {
            epoch: ((raw >> MIDFRAME_GEN_SHIFT) as u32) & MIDFRAME_GEN_MASK,
            state: MidframeState::decode_raw(((raw >> MIDFRAME_STATE_SHIFT) & MIDFRAME_COUNT_MASK) as u32),
            lists: (raw & MIDFRAME_COUNT_MASK) as u32,
        }
    }

    fn encode(self) -> u64 {
        (u64::from(self.epoch & MIDFRAME_GEN_MASK) << MIDFRAME_GEN_SHIFT)
            | (u64::from(self.state.encode_raw()) << MIDFRAME_STATE_SHIFT)
            | u64::from(if self.lists > MIDFRAME_MAX_COUNT {
                MIDFRAME_MAX_COUNT
            } else {
                self.lists
            })
    }
}

/// Atomic word operations abstracted so `loom` can model midframe state
/// transitions alongside `std::sync::atomic::AtomicU64`.
trait MidframeWord {
    fn load_acquire(&self) -> u64;
    fn fetch_update_acqrel_acquire(&self, f: impl FnMut(u64) -> Option<u64>) -> Result<u64, u64>;
    fn compare_exchange_acqrel_acquire(&self, current: u64, new: u64) -> Result<u64, u64>;
}

impl MidframeWord for AtomicU64 {
    #[inline]
    fn load_acquire(&self) -> u64 {
        // Acquire: pairs with AcqRel RMWs in disable_midframe_word,
        // disarm_midframe_injection_word, midframe_record_lists_after_load,
        // and midframe_finish_frame.
        self.load(Acquire)
    }

    #[inline]
    fn fetch_update_acqrel_acquire(&self, f: impl FnMut(u64) -> Option<u64>) -> Result<u64, u64> {
        // AcqRel/Acquire: participates in the single modification-order chain on `MIDFRAME`.
        self.fetch_update(AcqRel, Acquire, f)
    }

    #[inline]
    fn compare_exchange_acqrel_acquire(&self, current: u64, new: u64) -> Result<u64, u64> {
        self.compare_exchange(current, new, AcqRel, Acquire)
    }
}

fn midframe_packed() -> MidframePacked {
    MidframePacked::decode(MIDFRAME.load_acquire())
}

fn midframe_state() -> MidframeState {
    midframe_packed().state
}

/// Atomically bumps the generation, resets the list count to zero, and transitions to `Disabled`.
fn disable_midframe_word<A: MidframeWord>(word: &A) {
    let _ = word.fetch_update_acqrel_acquire(|raw| {
        let cur = MidframePacked::decode(raw);
        Some(MidframePacked::new(next_midframe_gen(cur.epoch), MidframeState::Disabled, 0).encode())
    });
}

fn disable_midframe() {
    disable_midframe_word(&MIDFRAME);
}

/// Transitions `Armed(_)` -> `Counting` within the same frame without overwriting `Disabled`
/// or disarming a newer generation when `expected_epoch` is given. Returns `true` if updated.
fn disarm_midframe_injection_word<A: MidframeWord>(word: &A, expected_epoch: Option<u32>) -> bool {
    word.fetch_update_acqrel_acquire(|raw| {
        let cur = MidframePacked::decode(raw);
        if expected_epoch.is_some_and(|e| cur.epoch != (e & MIDFRAME_GEN_MASK)) {
            return None;
        }
        match cur.state {
            MidframeState::Armed(_) => {
                Some(MidframePacked::new(cur.epoch, MidframeState::Counting, cur.lists).encode())
            }
            MidframeState::Disabled | MidframeState::Counting => None,
        }
    })
    .is_ok()
}

fn disarm_midframe_injection() {
    let _ = disarm_midframe_injection_word(&MIDFRAME, None);
}

/// Adds `n_lists` only if the word is still active in `initial.epoch`, preventing a paused
/// submitter from adding old counts after disable or frame rollover. Returns `(total, epoch)`
/// when an armed threshold is reached.
fn midframe_record_lists_after_load<A: MidframeWord>(
    word: &A,
    initial: MidframePacked,
    n_lists: usize,
) -> Option<(usize, u32)> {
    if n_lists == 0 || initial.state == MidframeState::Disabled {
        return None;
    }
    let add = u32::try_from(n_lists).unwrap_or(MIDFRAME_MAX_COUNT);
    let prev_raw = word
        .fetch_update_acqrel_acquire(|raw| {
            let cur = MidframePacked::decode(raw);
            if cur.epoch != initial.epoch || cur.state == MidframeState::Disabled {
                return None;
            }
            let next = MidframePacked::new(
                cur.epoch,
                cur.state,
                cur.lists.saturating_add(add),
            );
            Some(next.encode())
        })
        .ok()?;
    let prev = MidframePacked::decode(prev_raw);
    let total = prev.lists.saturating_add(add).min(MIDFRAME_MAX_COUNT);
    match prev.state {
        MidframeState::Armed(target) if total >= target => Some((total as usize, prev.epoch)),
        MidframeState::Disabled | MidframeState::Counting | MidframeState::Armed(_) => None,
    }
}

fn midframe_record_lists<A: MidframeWord>(word: &A, n_lists: usize) -> Option<(usize, u32)> {
    if n_lists == 0 {
        return None;
    }
    let initial = MidframePacked::decode(word.load_acquire());
    midframe_record_lists_after_load(word, initial, n_lists)
}

fn midframe_finish_frame<A: MidframeWord>(
    word: &A,
    mid: &mut Midframe,
    each: u32,
    arm: bool,
) -> MidframeState {
    // Atomically harvest the completed frame's count and invalidate any in-flight
    // `initial.epoch` snapshot by advancing `epoch` and clearing to `(closed_epoch, Disabled, 0)`.
    let prev_raw = word
        .fetch_update_acqrel_acquire(|raw| {
            let cur = MidframePacked::decode(raw);
            Some(MidframePacked::new(next_midframe_gen(cur.epoch), MidframeState::Disabled, 0).encode())
        })
        .expect("unconditional harvest update cannot return None");
    let prev_word = MidframePacked::decode(prev_raw);
    let closed_word = MidframePacked::new(next_midframe_gen(prev_word.epoch), MidframeState::Disabled, 0);
    let prev = if prev_word.state == MidframeState::Disabled { 0 } else { prev_word.lists as usize };
    let target = mid.arm_for_next_frame(prev, each);
    let next = if each != 1 {
        MidframeState::Disabled
    } else if arm {
        MidframeState::for_present(mid.target_for_present(target))
    } else {
        // Manual 2x FG stays active even when injection is disarmed (e.g., p.sent <= before),
        // so keep counting the next frame's lists rather than discarding its sample.
        MidframeState::Counting
    };
    if next == MidframeState::Disabled {
        return MidframeState::Disabled;
    }
    // Publish the next frame only if no concurrent `disable_midframe()` bumped `epoch`
    // while `arm_for_next_frame` ran (e.g. a swap-chain resize between harvest and publish).
    let published = MidframePacked::new(next_midframe_gen(closed_word.epoch), next, 0);
    if word
        .compare_exchange_acqrel_acquire(closed_word.encode(), published.encode())
        .is_ok()
    {
        next
    } else {
        MidframeState::Disabled
    }
}

/// Whether single-queue GPU-work-midpoint pacing is enabled for 2x FG
/// ([`midframe_decide`] of `LARP_FG_MIDFRAME` and the driver's graphics
/// queue count). Decided once, and said once with the count where it can be
/// read ([`Host::graphics_queues`]: under vkd3d-proton).
fn midframe_on(host: &Host) -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let queues = host.graphics_queues();
        let asked = larp_core::switch::asked("LARP_FG_MIDFRAME");
        let on = midframe_decide(asked, queues.ok().map(|q| q.count));
        let state = if on { "on" } else { "off" };
        let why = if asked.is_some() { "set by LARP_FG_MIDFRAME" } else { "the default" };
        match queues {
            Ok(q) => tracing::info!(
                graphics_queues = q.count,
                source = q.from.name(),
                "frame generation: midframe pacing {state} ({why}; Vulkan graphics queues: {}, from {})",
                q.count,
                q.from.name()
            ),
            // Under Wine the device is vkd3d-proton's, so the count is expected.
            Err(e) if crate::host::on_wine() => tracing::warn!(
                error = e,
                "frame generation: midframe pacing {state} ({why}; Vulkan graphics queues not known)"
            ),
            Err(e) => tracing::info!(
                error = e,
                "frame generation: midframe pacing {state} ({why}; graphics queues not known)"
            ),
        }
        on
    })
}

/// Midframe pacing from `LARP_FG_MIDFRAME` (`asked`: on or off wins) and,
/// when it is unset, [`midframe_default`] of the graphics queue count.
fn midframe_decide(asked: Option<bool>, queue_count: Option<u32>) -> bool {
    asked.unwrap_or_else(|| midframe_default(queue_count))
}

/// Midframe pacing's default: on wherever the driver's graphics queue count
/// (its queue family's `queueCount`) is known, which is under vkd3d-proton
/// ([`Host::graphics_queues`]), whatever the count; off where it is not (a
/// native D3D12 driver: measured on one card only, below, so there
/// `LARP_FG_MIDFRAME=1` turns it on until a second card is measured).
///
/// The count does not decide whether the pictures need it: the title's
/// graphics work and the lists that put our pictures into the window both
/// run on host queue [`crate::queues::GRAPHICS`], one D3D12 queue (and under
/// vkd3d-proton one Vulkan queue, with 1 graphics queue in the family or
/// 16). A picture timed from the CPU lands on the card behind whatever of
/// the title's next frame was sent before it. Steps on the card's clock
/// (`LARP_CARD_TIMES`, `ShownMeter`), without it and with it:
///
/// - RTX 4090 under Proton, 16 queues: the title's picture reached the
///   window a median 7-10 ms before the next generated one and 21-23 ms
///   after the one before it, a quarter of the steps under a quarter of the
///   average; with it, 15-16 ms each way and none.
/// - RTX 3070 Ti on Windows 11 (native driver, `LARP_FG_MIDFRAME=1`), FSR
///   2x from about 20 fps with the card at 97-100%: 2 ms into the generated
///   picture and 40-44 ms into the title's, 39-40% of the steps under a
///   quarter of the average, 95th percentile 44-51 ms; with it, 23 ms each
///   way, 0-0.3% and 29 ms.
fn midframe_default(queue_count: Option<u32>) -> bool {
    queue_count.is_some()
}

/// [`Presenting::anchor`]: the first generated picture the pacer waits for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Anchor {
    /// Our fence's value behind the picture.
    value: u64,
    /// The title's present: the times of the pictures that wait count from
    /// here.
    since: Instant,
    /// When the picture went onto the card's queue, a preparation (the
    /// generation's own work on this thread) after `since`. How deep the
    /// queue is, which is how long the card took to make it, counts from
    /// here: counted from the present, a slow preparation in front of an
    /// idle card reads as a deep queue.
    sent: Instant,
}

/// How long the card took to make the anchor's picture, of the `took` since
/// the title's present: what is left after the time it was prepared in.
fn queue_time(took: Duration, anchor: &Anchor) -> Duration {
    took.saturating_sub(anchor.sent.saturating_duration_since(anchor.since))
}

/// A sample the card has not completed in this long is not one (a stalled
/// queue, a fence that will not get there): [`Midframe::drain_completed_at`]
/// lets it go, and the pacer stops looking every 500 us for it.
const OBSERVE_STALE: Duration = Duration::from_secs(1);

struct Midframe {
    prev_lists: f64,
    split_frac: f64,
    /// True while recent 2x frames completed in `< step / 2` (shallow GPU queue:
    /// FPS-capped, CPU-bound, or menu). Suppresses arming `MIDFRAME_TARGET` at
    /// `present()` so `graphics_submitted()` cannot hijack `Kept` early before
    /// `pacer()`'s anchor wait finishes.
    shallow_queue: bool,
    /// Pending GPU fence observations: `(fence_value, sent_at, is_generated, was_injected)`,
    /// `sent_at` being when the picture went onto the queue (not the title's present).
    observe: VecDeque<(u64, Instant, bool, bool)>,
    last_gpu_gen: Option<Instant>,
    last_gpu_kept: Option<Instant>,
    last_dt_gen_to_kept: Option<(f64, bool)>,
}

impl Midframe {
    fn new() -> Self {
        Self {
            prev_lists: 0.0,
            split_frac: 0.50,
            shallow_queue: false,
            observe: VecDeque::new(),
            last_gpu_gen: None,
            last_gpu_kept: None,
            last_dt_gen_to_kept: None,
        }
    }

    /// Updates smoothed command-list count from the completed frame and returns
    /// the next frame's injection threshold (0 when midframe pacing should not arm).
    fn arm_for_next_frame(&mut self, prev: usize, each: u32) -> usize {
        if prev > 0 {
            self.prev_lists = if self.prev_lists == 0.0 {
                prev as f64
            } else {
                self.prev_lists * 0.85 + prev as f64 * 0.15
            };
        }
        if each == 1 && self.prev_lists >= 4.0 {
            (self.prev_lists * self.split_frac).round().clamp(1.0, self.prev_lists) as usize
        } else {
            0
        }
    }

    /// Returns `target` only when the GPU queue is not shallow, keeping
    /// `MIDFRAME_TARGET` disarmed while FPS-capped / CPU-bound.
    fn target_for_present(&self, target: usize) -> usize {
        if self.shallow_queue { 0 } else { target }
    }

    fn note_queue_depth(&mut self, took: Duration, step: Duration) {
        self.shallow_queue = took < step / 2;
    }

    fn push_observe(&mut self, fence: u64, sent_at: Instant, is_gen: bool, injected: bool) {
        if self.observe.len() >= 12 {
            self.observe.pop_front();
        }
        self.observe.push_back((fence, sent_at, is_gen, injected));
    }

    /// Records one completed GPU present timestamp and nudges `split_frac` so
    /// `Gen -> Kept` and `Kept -> Gen` converge to an equal 50/50 split.
    fn record_gpu_completion(&mut self, now: Instant, is_gen: bool, injected: bool) {
        if is_gen {
            if let Some(t_kept) = self.last_gpu_kept {
                let dt2 = now.saturating_duration_since(t_kept).as_secs_f64() * 1e3;
                if (0.1..=150.0).contains(&dt2)
                    && let Some((dt1, was_injected)) = self.last_dt_gen_to_kept.take()
                    && was_injected
                {
                    let total = dt1 + dt2;
                    if (4.0..=150.0).contains(&total) {
                        let ratio = dt1 / total;
                        let err = (ratio - 0.50).clamp(-0.20, 0.20);
                        self.split_frac = (self.split_frac - 0.10 * err).clamp(0.10, 0.90);
                    }
                }
            }
            self.last_gpu_gen = Some(now);
        } else {
            if let Some(t_gen) = self.last_gpu_gen {
                let dt1 = now.saturating_duration_since(t_gen).as_secs_f64() * 1e3;
                if (0.1..=150.0).contains(&dt1) {
                    self.last_dt_gen_to_kept = Some((dt1, injected));
                }
            }
            self.last_gpu_kept = Some(now);
        }
    }

    fn drain_completed(&mut self, fence: &ID3D12Fence, step: Duration) {
        // SAFETY: our fence.
        let done = unsafe { fence.GetCompletedValue() };
        self.drain_completed_at(done, Instant::now(), step);
    }

    fn drain_completed_at(&mut self, done: u64, now: Instant, step: Duration) {
        while let Some(&(val, sent_at, is_gen, injected)) = self.observe.front() {
            if !fence_reached(done, val) {
                // Not completed. One that has waited [`OBSERVE_STALE`] is let
                // go unrecorded, and the next looked at; a later completion
                // cannot pair with it (`record_gpu_completion` takes no gap
                // over 150 ms).
                if now.saturating_duration_since(sent_at) >= OBSERVE_STALE {
                    self.observe.pop_front();
                    continue;
                }
                break;
            }
            self.observe.pop_front();
            if is_gen {
                self.note_queue_depth(now.saturating_duration_since(sent_at), step);
            }
            self.record_gpu_completion(now, is_gen, injected);
        }
    }

    fn reset_for_mode_switch(&mut self) {
        self.observe.clear();
        self.shallow_queue = false;
        self.last_gpu_gen = None;
        self.last_gpu_kept = None;
        self.last_dt_gen_to_kept = None;
    }
}

/// What the batch that crosses the midframe target does with the title's
/// picture that waits ([`crossing`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Crossing {
    /// A deep queue: the picture goes onto the queue now.
    Inject,
    /// A shallow queue: disarmed, the pacer's timer shows the picture.
    Shallow,
    /// Too early to tell: stays armed for the next batch or the pacer.
    Wait,
}

/// The pacer judges a frame's queue by how long the card took to make the
/// generated picture (under half a step: shallow, the card is idle and a
/// picture put on the queue now would land at once, right behind the
/// generated one). A batch can cross the target before the pacer has looked;
/// `judged` is then `Some((made, since the picture was sent))` (sent, not
/// the title's present: [`Anchor::sent`]), and the same rule is applied here, so that the order of the two threads does not
/// change the outcome. `None`: the pacer has looked and left the target
/// armed, or no wait was started (`LARP_FG_PACE_MADE=0`).
fn crossing(judged: Option<(bool, Duration)>, step: Duration) -> Crossing {
    match judged {
        None => Crossing::Inject,
        // Half a step gone with the picture not made, or only just: deep.
        Some((_, took)) if took >= step / 2 => Crossing::Inject,
        Some((true, _)) => Crossing::Shallow,
        Some((false, _)) => Crossing::Wait,
    }
}

/// Called on the graphics submission thread right after a batch of `n_lists`
/// command lists has been sent to `GRAPHICS` (with no `Host` lock held).
/// When `LARP_FG_MIDFRAME` is active and `Kept(N)` is still waiting while Frame N+1
/// crosses the self-calibrated GPU-work midpoint, injects `Kept(N)` directly
/// onto `GRAPHICS` so `Gen(N) -> Kept(N)` and `Kept(N) -> Gen(N+1)` split the
/// GPU frame evenly on a single graphics queue.
pub(crate) fn graphics_submitted(host: &Host, n_lists: usize) {
    if !midframe_on(host) || n_lists == 0 {
        return;
    }
    let Some((total, trigger_gen)) = midframe_record_lists(&MIDFRAME, n_lists) else {
        return;
    };
    let mut presenting = held(&PRESENTING);
    let Some(p) = presenting.as_mut() else {
        disable_midframe();
        return;
    };
    let packed = midframe_packed();
    if packed.epoch != trigger_gen {
        return;
    }
    let MidframeState::Armed(target) = packed.state else {
        return;
    };
    if total < target as usize {
        return;
    }
    // The pacer may not have judged this frame's queue yet (`Presenting::anchor`
    // still set): the batch must not take the title's picture ahead of that.
    let judged = p.anchor.map(|anchor| {
        // SAFETY: our fence.
        let made = fence_reached(unsafe { p.fence.GetCompletedValue() }, anchor.value);
        (made, anchor.sent.elapsed())
    });
    let each = (p.waiting.len() as u32).max(generated_each()).max(1);
    let step = p.interval / (each + 1);
    match crossing(judged, step) {
        Crossing::Inject => {}
        Crossing::Shallow => {
            // The pacer times it from the CPU clock, as it does unarmed.
            let _ = disarm_midframe_injection_word(&MIDFRAME, Some(trigger_gen));
            if let Some((_, took)) = judged {
                p.mid.note_queue_depth(took, step);
            }
            drop(presenting);
            wake_pacer();
            return;
        }
        // Still armed: the next batch looks again, and the pacer's own
        // judgement or its safety time shows the picture if none comes.
        Crossing::Wait => return,
    }
    let _ = disarm_midframe_injection_word(&MIDFRAME, Some(trigger_gen));
    if let Some((_, shown)) = p.waiting.pop_front() {
        p.let_go_of_anchor();
        let before = p.sent;
        p.show(host, shown, None);
        if p.sent > before {
            p.mid.push_observe(p.sent, Instant::now(), false, true);
        }
        drop(presenting);
        wake_pacer();
    }
}

// SAFETY: host objects that are free-threaded (a swap chain, a fence, lists
// used by whoever holds the lock), an event handle (usable from any thread),
// and plain values.
unsafe impl Send for Presenting {}
// SAFETY: two integers that name NGX objects, used under `crate::dlss::lock`.
unsafe impl Send for NgxFeature {}
// SAFETY: as above.
unsafe impl Sync for NgxFeature {}

static PRESENTING: Mutex<Option<Presenting>> = Mutex::new(None);

/// Title presents and resizes are serialized by the host. Leave the slot
/// empty for the pacer while draining, then restore the entire owner on
/// failure so neither a new presenter nor a resize can bypass its fence.
fn take_drained<T>(slot: &Mutex<Option<T>>, wait: impl FnOnce(&mut T) -> Drained) -> Result<Option<T>, ()> {
    let Some(mut owner) = held(slot).take() else { return Ok(None) };
    if wait(&mut owner) != Drained::Reached {
        *held(slot) = Some(owner);
        return Err(());
    }
    Ok(Some(owner))
}

/// A wake can belong to a previous registration. Only the fence reading
/// authorizes retirement, including at the timeout boundary.
fn wait_for_lists(
    sent: u64,
    deferred: &mut Option<(u64, Drained)>,
    mut completed: impl FnMut() -> u64,
    wait: impl FnOnce(u32) -> Option<WaitSlice>,
) -> Drained {
    const LIMIT_MS: u32 = 2_000;
    let mut check = || {
        let done = completed();
        if fence_device_removed(done) {
            Some(Drained::DeviceRemoved)
        } else {
            fence_reached(done, sent).then_some(Drained::Reached)
        }
    };
    if let Some(outcome) = check() {
        *deferred = None;
        return outcome;
    }
    if let Some((target, outcome)) = *deferred && target == sent {
        return outcome;
    }
    let until = Instant::now() + Duration::from_millis(u64::from(LIMIT_MS));
    let result = wait(LIMIT_MS);
    let outcome = loop {
        if let Some(outcome) = check() {
            *deferred = None;
            return outcome;
        }
        match result {
            None | Some(WaitSlice::Failed(_)) => break Drained::Failed,
            Some(WaitSlice::Signaled) if Instant::now() < until => std::thread::sleep(Duration::from_micros(200)),
            _ => break Drained::TimedOut,
        }
    };
    *deferred = Some((sent, outcome));
    outcome
}

#[cfg(test)]
mod wait_tests {
    use super::*;

    #[test]
    fn only_a_real_fence_value_releases_the_presenter() {
        for (result, expected) in [
            (Some(WaitSlice::TimedOut), Drained::TimedOut),
            (Some(WaitSlice::Failed(u32::MAX)), Drained::Failed),
            (None, Drained::Failed),
        ] {
            let resource = Arc::new(());
            let live = Arc::downgrade(&resource);
            let slot = Mutex::new(Some((resource, None)));
            let drain = |done| take_drained(&slot, |(_, deferred)| {
                assert!(slot.try_lock().is_ok(), "wait outside the presenter lock");
                wait_for_lists(7, deferred, || done, |_| panic!("do not re-arm the same wait"))
            });
            let first = take_drained(&slot, |(_, deferred)| {
                let outcome = wait_for_lists(7, deferred, || 5, |ms| {
                    assert_eq!(ms, 2_000);
                    result
                });
                assert_eq!(outcome, expected);
                outcome
            });
            assert!(first.is_err());
            assert!(drain(6).is_err());
            assert!(live.upgrade().is_some(), "still in flight after {expected:?}");
            drop(drain(7).expect("fence reached").expect("retained presenter"));
            assert!(live.upgrade().is_none(), "released at completion");
        }
    }

    #[test]
    fn removed_device_never_retires_even_after_a_wake() {
        let slot = Mutex::new(Some(42));
        let result = take_drained(&slot, |_| {
            let mut reads = [4, u64::MAX].into_iter();
            let outcome = wait_for_lists(5, &mut None, || reads.next().unwrap(), |_| Some(WaitSlice::Signaled));
            assert_eq!(outcome, Drained::DeviceRemoved);
            outcome
        });
        assert_eq!(result, Err(()));
        assert_eq!(*held(&slot), Some(42));
        assert_eq!(wait_for_lists(0, &mut None, || u64::MAX, |_| unreachable!()), Drained::DeviceRemoved);
        assert_eq!(wait_for_lists(5, &mut None, || 6, |_| unreachable!()), Drained::Reached);
    }

    #[test]
    fn completion_is_rechecked_after_wait_and_before_retrying() {
        for result in [WaitSlice::Signaled, WaitSlice::TimedOut] {
            let mut reads = [2, 3].into_iter();
            let mut deferred = Some((2, Drained::TimedOut));
            assert_eq!(wait_for_lists(3, &mut deferred, || reads.next().unwrap(), |_| Some(result)), Drained::Reached);
            assert_eq!(deferred, None);
        }
    }
}

/// Told when [`Presenting::waiting`] gains a picture.
static WAITING: Condvar = Condvar::new();

/// Auto-reset Win32 event handle stored as `usize`, signalled when a new present arrives
/// so [`pacer`] wakes immediately from fence-event waits too.
fn pacer_wake_event() -> Option<HANDLE> {
    static WAKE: OnceLock<Option<usize>> = OnceLock::new();
    (*WAKE.get_or_init(|| {
        // SAFETY: plain auto-reset event creation.
        unsafe { CreateEventW(None, false, false, None) }
            .ok()
            .map(|h| h.0 as usize)
    }))
    .map(|raw| HANDLE(raw as *mut c_void))
}

fn wake_pacer() {
    if let Some(wake) = pacer_wake_event() {
        // SAFETY: live Win32 event handle created by `pacer_wake_event`.
        unsafe {
            let _ = SetEvent(wake);
        }
    }
    WAITING.notify_one();
}

impl Drop for Presenting {
    fn drop(&mut self) {
        disable_midframe();
        // Never close a handle the fence may still signal.
        // SAFETY: the presenting side owns the fence until drop.
        if !self.event.is_invalid() && fence_reached(unsafe { self.fence.GetCompletedValue() }, self.sent) {
            // SAFETY: `self.event` is owned by `Presenting` and unused after drop.
            unsafe {
                let _ = CloseHandle(self.event);
            }
        }
    }
}

/// What frame generation's presenting side could not be made without, and
/// the error that said so.
#[derive(Debug, PartialEq)]
enum NotMade<E> {
    /// The fence its pictures signal.
    Fence(E),
    /// The event a wait for its pictures sleeps on.
    Event(E),
}

impl<E: std::fmt::Display> std::fmt::Display for NotMade<E> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            NotMade::Fence(e) => write!(f, "no fence for its pictures: {e}"),
            NotMade::Event(e) => write!(f, "no event to wait for its pictures on: {e}"),
        }
    }
}

/// The fence, then the event (made only once there is a fence), or the
/// first of them that could not be made.
fn fence_and_event<F, V, E>(
    fence: Result<F, E>,
    event: impl FnOnce() -> Result<V, E>,
) -> Result<(F, V), NotMade<E>> {
    let fence = fence.map_err(NotMade::Fence)?;
    let event = event().map_err(NotMade::Event)?;
    Ok((fence, event))
}

/// A give-up names the object that could not be made, and the event is not
/// made without a fence.
#[cfg(test)]
#[test]
fn the_presenting_side_names_what_it_could_not_make() {
    let not_asked = || -> Result<(), u32> { panic!("the event is made without a fence") };
    assert_eq!(
        fence_and_event(Err::<(), u32>(1), not_asked),
        Err(NotMade::Fence(1))
    );
    assert_eq!(
        fence_and_event(Ok::<_, u32>('f'), || Err::<(), _>(2)),
        Err(NotMade::Event(2))
    );
    assert_eq!(
        fence_and_event(Ok::<_, u32>('f'), || Ok::<_, u32>('e')),
        Ok(('f', 'e'))
    );
}

impl Presenting {
    /// The presenting side, or what it could not be made without.
    fn new(
        host: &Host,
        swap_chain: &IDXGISwapChain3,
        window: ([u32; 2], DXGI_FORMAT),
    ) -> Result<Presenting, NotMade<windows::core::Error>> {
        let (fence, event) = fence_and_event(
            // SAFETY: plain object creation.
            unsafe {
                host.device
                    .CreateFence::<ID3D12Fence>(0, D3D12_FENCE_FLAG_NONE)
            },
            // SAFETY: plain auto-reset event creation.
            || unsafe { CreateEventW(None, false, false, None) },
        )?;
        Ok(Presenting {
            swap_chain: swap_chain.clone(),
            window,
            fence,
            sent: 0,
            event,
            deferred: None,
            lists: Vec::new(),
            pictures: None,
            proxy_ui: None,
            feature: None,
            refused: None,
            retiring: Vec::new(),
            waiting: VecDeque::new(),
            last: None,
            #[cfg(feature = "diagnostics")]
            last_generated_shown: None,
            #[cfg(feature = "diagnostics")]
            generated_gap_reported: false,
            #[cfg(feature = "diagnostics")]
            long_interval_reported: false,
            interval: Duration::from_micros(33_333),
            earlier: None,
            anew: true,
            step: Duration::from_micros(33_333),
            failures: 0,
            anchor: None,
            mid: Midframe::new(),
            meter: ShownMeter::new(),
            showing: None,
        })
    }

    /// With the card's time summed (`crate::cardzones::times`): every list
    /// of ours that has run lands its marks, in the order the lists ran.
    /// (A list landed already lands nothing.)
    fn land(&mut self) {
        if !crate::cardzones::times() {
            return;
        }
        // SAFETY: our fence.
        let finished = unsafe { self.fence.GetCompletedValue() };
        if fence_device_removed(finished) {
            return;
        }
        for place in ran_in_order(self.lists.iter().map(|l| l.sent), finished) {
            let own = &mut self.lists[place];
            let end = own.zones.landed();
            if let (Some(end), Some(shown)) = (end, own.shown.take()) {
                self.meter.on_card(shown, end);
            }
        }
    }

    /// Records with `record` into a list of ours whose last run has
    /// finished (a new one if none has), runs it on the graphics queue and
    /// signals our fence behind it. False if there was no list or it did
    /// not run. The card's time in the list goes under `name` up to where
    /// `record` marks another (`crate::cardzones::OwnerLanded::mark`).
    /// Only a complete display list returns `Finish` from `record`; manual
    /// generation preparation returns `Start`, and pacer lists return `None`.
    fn run<'a, 'frame: 'a>(
        &mut self,
        host: &Host,
        name: &'static str,
        record: impl FnOnce(&ID3D12GraphicsCommandList, &crate::cardzones::OwnerLanded) -> Option<crate::reflex::FrameWork<'a, 'frame>>,
    ) -> bool {
        // SAFETY: our fence.
        let finished = unsafe { self.fence.GetCompletedValue() };
        if fence_device_removed(finished) {
            // Neither the retired objects nor an allocator can be reused.
            return false;
        }
        self.retiring.retain(|(value, _)| *value > finished);
        // (Behind the fence's reading: the list taken below has landed.)
        self.land();
        let index = match self.lists.iter().position(|l| l.sent <= finished) {
            Some(i) => i,
            None => {
                // SAFETY: plain object creation.
                let made = unsafe {
                    (|| -> windows::core::Result<OwnList> {
                        let allocator: ID3D12CommandAllocator = host.device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)?;
                        let list: ID3D12GraphicsCommandList =
                            host.device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None)?;
                        list.Close()?;
                        Ok(OwnList {
                            allocator,
                            list,
                            sent: 0,
                            zones: Default::default(),
                            shown: None,
                        })
                    })()
                };
                match made {
                    Ok(list) => {
                        self.lists.push(list);
                        self.lists.len() - 1
                    }
                    Err(e) => {
                        tracing::warn!(error = %e, "frame generation: no host list");
                        return false;
                    }
                }
            }
        };
        let own = &mut self.lists[index];
        own.shown = self.showing.take();
        // SAFETY: the list's last run has finished; `record` records into
        // an open list; the list is closed before it runs.
        let ran = unsafe {
            (|| -> windows::core::Result<()> {
                own.allocator.Reset()?;
                own.list.Reset(&own.allocator, None)?;
                own.zones.begin(&own.list, name);
                let reflex = record(&own.list, &own.zones);
                own.zones.close(host, &own.list);
                own.list.Close()?;
                host.run_own(&own.list, &self.fence, self.sent + 1, reflex)
            })()
        };
        match ran {
            Ok(()) => {
                self.sent += 1;
                own.sent = self.sent;
                true
            }
            Err(e) => {
                own.zones.not_sent();
                tracing::warn!(error = %e, "frame generation: a list of ours did not run");
                false
            }
        }
    }

    /// Keeps `thing` until the list of ours run last has finished.
    fn retire(&mut self, thing: Box<dyn std::any::Any + Send>) {
        self.retiring.push((self.sent, thing));
    }

    /// Shows one of our pictures: put into the swap chain's buffer on a
    /// list of ours, with the planes over it, then presented. Returns `true`
    /// when `Present()` ran.
    fn show(&mut self, host: &Host, shown: Shown, mut reflex: Option<&mut Presentation<'_>>) -> bool {
        let generated = matches!(&shown, Shown::Generated(_));
        let Some(pictures) = self.pictures.clone() else {
            return false;
        };
        let source = match shown {
            Shown::Kept => &pictures.kept,
            Shown::Generated(i) => &pictures.generated[i],
        };
        // SAFETY: our swap chain.
        let back = unsafe {
            let index = self.swap_chain.GetCurrentBackBufferIndex();
            self.swap_chain.GetBuffer::<ID3D12Resource>(index)
        };
        let Ok(back) = back else { return false };
        let (size, format) = self.window;
        // Copied where it has the window's size, drawn stretched where not.
        let whole = [pictures.made_for.0, pictures.made_for.1] == size
            && !crate::planes::exposure_active()
            && crate::planes::aspect_viewport(size).is_none();
        // The layer's panel over the picture, if one shows: its buffer.
        let mut panel = None;
        self.showing = Some(shown);
        let display = reflex.as_deref_mut().map(crate::reflex::FrameWork::Finish);
        let ran = self.run(host, CARD_SHOWN, |list, _| {
            let mut state = D3D12_RESOURCE_STATE_PRESENT;
            let to = |state: &mut D3D12_RESOURCE_STATES, next: D3D12_RESOURCE_STATES| {
                if *state != next {
                    // SAFETY: an open list of ours and the swap chain's
                    // current buffer, in the state the list left it in.
                    unsafe { list.ResourceBarrier(&[transition(&back, *state, next)]) };
                    *state = next;
                }
            };
            // SAFETY: an open list of ours, the swap chain's current buffer
            // and textures of ours in their states of rest.
            unsafe {
                if whole {
                    to(&mut state, D3D12_RESOURCE_STATE_COPY_DEST);
                    list.CopyResource(&back, source);
                }
                if !whole || !pictures.over.is_empty() {
                    to(&mut state, D3D12_RESOURCE_STATE_RENDER_TARGET);
                    if !whole {
                        crate::planes::record(host, list, &back, size, format, source, DXGI_FORMAT(pictures.made_for.2), false);
                    }
                    for (plane, viewed) in &pictures.over {
                        crate::planes::record(host, list, &back, size, format, plane, *viewed, true);
                    }
                }
                if crate::overlay::shown() {
                    to(&mut state, D3D12_RESOURCE_STATE_COPY_DEST);
                    panel = crate::overlay::record(host, list, &back, format, size[0], size[1]);
                }
                to(&mut state, D3D12_RESOURCE_STATE_PRESENT);
            }
            display
        });
        if let Some(panel) = panel {
            // Until that list has run (or at once, if it did not).
            self.retire(Box::new(panel));
        }
        if ran {
            self.present(host, generated, reflex);
            // The first generated picture is counted when the card has made it
            // (`ShownMeter::anchored`), where the pacer waits for that.
            if !(shown == Shown::Generated(0) && pace_from_made()) {
                self.meter.shown(shown, 0, Instant::now());
            }
        }
        ran
    }

    fn proxy_ui_for(&mut self, size: [u32; 2], format: DXGI_FORMAT) -> Option<ID3D12Resource> {
        if let Some((tex, s, f)) = self.proxy_ui.as_ref() && *s == size && *f == format.0 {
            return Some(tex.clone());
        }
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D, Width: u64::from(size[0]), Height: size[1],
            DepthOrArraySize: 1, MipLevels: 1, Format: format,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, ..Default::default()
        };
        let tex = texture(&desc, PROXY_UI_REST)?;
        if let Some((old, _, _)) = self.proxy_ui.replace((tex.clone(), size, format.0)) {
            self.retire(Box::new(old));
        }
        Some(tex)
    }

    /// Presents `Shown::Kept` through AMD's proxy swap chain, compositing separate
    /// overlay planes (+ F9/F10 overlay) via `RegisterUiResource` when enabled.
    ///
    /// Returns [`ProxyShow::Failed`] without calling `Present()` whenever no
    /// presentation ran (`pictures` missing, `GetBuffer` failure, command-list
    /// `run` failure, blended `show()` failure) or when recording an overlay
    /// plane into `ui_tex` fails, so the caller disables the proxy and lets the
    /// host's manual composition path present the complete frame.
    fn show_proxy(&mut self, host: &Host, proxy: &mut crate::fsrfg::Proxy, reflex: &mut Presentation<'_>) -> ProxyShow {
        let Some(pictures) = self.pictures.clone() else { return ProxyShow::Failed };
        let (size, format) = self.window;
        let whole = [pictures.made_for.0, pictures.made_for.1] == size
            && !crate::planes::exposure_active()
            && crate::planes::aspect_viewport(size).is_none();
        // Sample once so `register_separate_ui` and `run_separate` agree for this frame.
        let overlay_shown = crate::overlay::shown();
        struct LiveProxyShow<'a, 'frame> {
            presenting: &'a mut Presenting,
            reflex: &'a mut Presentation<'frame>,
            host: &'a Host,
            proxy: &'a mut crate::fsrfg::Proxy,
            pictures: Arc<Pictures>,
            size: [u32; 2],
            format: DXGI_FORMAT,
            whole: bool,
            overlay_shown: bool,
            ui_tex: Option<ID3D12Resource>,
        }
        impl ProxyShowOps for LiveProxyShow<'_, '_> {
            type BackBuffer = ID3D12Resource;

            fn has_pictures(&self) -> bool {
                true
            }

            fn register_separate_ui(&mut self) -> bool {
                let ui_tex = use_separate_proxy_ui(
                    !self.pictures.over.is_empty(),
                    self.overlay_shown,
                    crate::fsrfg::proxy_ui_enabled(),
                    self.whole,
                )
                .then(|| self.presenting.proxy_ui_for(self.size, self.format))
                .flatten()
                .filter(|t| self.proxy.register_ui(Some(t)));
                self.ui_tex = ui_tex;
                self.ui_tex.is_some()
            }

            fn clear_ui(&mut self) {
                self.proxy.register_ui(None);
            }

            fn show_blended(&mut self) -> bool {
                self.presenting.show(self.host, Shown::Kept, Some(self.reflex))
            }

            fn get_buffer(&mut self) -> Option<ID3D12Resource> {
                // SAFETY: our proxy swap chain (`GetBuffer` initializes replacement back buffers).
                unsafe {
                    let idx = self.presenting.swap_chain.GetCurrentBackBufferIndex();
                    self.presenting.swap_chain.GetBuffer::<ID3D12Resource>(idx).ok()
                }
            }

            fn run_separate(&mut self, back: ID3D12Resource) -> Option<bool> {
                let ui_tex = self.ui_tex.as_ref()?.clone();
                let (size, format) = (self.size, self.format);
                let overlay_shown = self.overlay_shown;
                let mut panel = None;
                let mut drew_ui = false;
                let reflex = &mut *self.reflex;
                let host = self.host;
                let pictures = &self.pictures;
                let ran = self.presenting.run(host, CARD_SHOWN, |list, _| unsafe {
                    // SAFETY: open host list, live textures in their documented resting states.
                    list.ResourceBarrier(&[
                        transition(&back, D3D12_RESOURCE_STATE_PRESENT, D3D12_RESOURCE_STATE_COPY_DEST),
                        transition(&ui_tex, PROXY_UI_REST, D3D12_RESOURCE_STATE_RENDER_TARGET),
                    ]);
                    list.CopyResource(&back, &pictures.kept);
                    list.ResourceBarrier(&[transition(
                        &back,
                        D3D12_RESOURCE_STATE_COPY_DEST,
                        D3D12_RESOURCE_STATE_PRESENT,
                    )]);
                    let mut ui_state = D3D12_RESOURCE_STATE_RENDER_TARGET;
                    let display = record_proxy_ui(
                        reflex,
                        &pictures.over,
                        overlay_shown,
                        || {
                            let rtv = host.rtv(0, Some(&ui_tex), None);
                            // SAFETY: open host list; `ui_tex` is in `RENDER_TARGET` with `ALLOW_RENDER_TARGET`.
                            list.ClearRenderTargetView(rtv, &[0.0, 0.0, 0.0, 0.0], None);
                        },
                        |i, (plane, viewed)| {
                            crate::planes::record(host, list, &ui_tex, size, format, plane, *viewed, i > 0)
                        },
                        || {
                            // SAFETY: open host list; `ui_tex` is in `ui_state` (`RENDER_TARGET`).
                            list.ResourceBarrier(&[transition(&ui_tex, ui_state, D3D12_RESOURCE_STATE_COPY_DEST)]);
                            ui_state = D3D12_RESOURCE_STATE_COPY_DEST;
                            panel = crate::overlay::record(host, list, &ui_tex, format, size[0], size[1]);
                        },
                    );
                    drew_ui = display.is_some();
                    list.ResourceBarrier(&[transition(&ui_tex, ui_state, PROXY_UI_REST)]);
                    display.map(crate::reflex::FrameWork::Finish)
                });
                if let Some(panel) = panel {
                    self.presenting.retire(Box::new(panel));
                }
                ran.then_some(drew_ui)
            }

            fn present(&mut self) {
                self.presenting.present(self.host, false, Some(self.reflex));
            }
        }
        drive_proxy_show(&mut LiveProxyShow {
            presenting: self,
            reflex,
            host,
            proxy,
            pictures,
            size,
            format,
            whole,
            overlay_shown,
            ui_tex: None,
        })
    }

    fn present(
        &mut self,
        host: &Host,
        #[cfg_attr(not(feature = "diagnostics"), allow(unused_variables))] generated: bool,
        reflex: Option<&mut Presentation<'_>>,
    ) {
        let _zone = larp_tracy::zone!("frame generation: swap chain Present");
        // Serialize Present against concurrent GRAPHICS queue submissions
        // (`Host::graphics_queue_lock`) to avoid driver-internal queue races
        // (`nvwgf2umx.dll` crash #4785 / #2568).
        if crate::host::presented(host.present_swap_chain(&self.swap_chain, reflex)) {
            PRESENTED.fetch_add(1, Relaxed);
            #[cfg(feature = "diagnostics")]
            if generated {
                self.last_generated_shown = Some(Instant::now());
                self.generated_gap_reported = false;
            }
        }
    }

    /// Stops waiting for the first generated picture to be made, if the pacer
    /// still does ([`Self::anchor`]): that picture was presented with the
    /// title's and is counted as shown now ([`ShownMeter`]; [`Self::show`]
    /// leaves it to the anchor). The anchor is `Some` exactly while that
    /// picture is not counted yet; the pacer, which saw the wait end, counts
    /// it itself ([`ShownMeter::anchored`]).
    fn let_go_of_anchor(&mut self) {
        let_go_of(&mut self.anchor, &mut self.meter, Instant::now());
    }

    /// The title's next frame is here: of what still waits, the generated
    /// pictures are let go and the title's own picture is shown now.
    fn catch_up(&mut self, host: &Host) {
        disarm_midframe_injection();
        self.let_go_of_anchor();
        let waiting = std::mem::take(&mut self.waiting);
        for (_, shown) in waiting {
            match shown {
                Shown::Generated(_) => {
                    DROPPED.fetch_add(1, Relaxed);
                }
                Shown::Kept => {
                    LATE.fetch_add(1, Relaxed);
                    self.show(host, Shown::Kept, None);
                }
            }
        }
    }

    /// Only a completed fence permits releasing what our lists name.
    fn wait(&mut self) -> Drained {
        let outcome = wait_for_lists(
            self.sent,
            &mut self.deferred,
            // SAFETY: the caller owns the presenting side throughout the wait.
            || unsafe { self.fence.GetCompletedValue() },
            |ms| {
                // SAFETY: our live auto-reset event stays with the fence even
                // if the registration outlives this bounded wait.
                unsafe {
                    ResetEvent(self.event).ok()?;
                    self.fence.SetEventOnCompletion(self.sent, self.event).ok()?;
                    Some(WaitSlice::from_win32(WaitForSingleObject(self.event, ms)))
                }
            },
        );
        if outcome != Drained::Reached {
            static ONCE: Once = Once::new();
            ONCE.call_once(|| {
                tracing::warn!(?outcome, target = self.sent,
                    "frame generation: could not drain the GPU within 2 s, keeping its resources for retry (said once)");
            });
        }
        outcome
    }

    /// Our pictures for a frame of this size and format, with `count`
    /// generated ones, and our copies for the planes `over` it.
    fn pictures_for(&mut self, size: [u32; 2], format: DXGI_FORMAT, count: usize, over: &[Over]) -> Option<Arc<Pictures>> {
        let key = (size[0], size[1], format.0);
        let (over_descs, over_for): (Vec<_>, Vec<_>) = over.iter().map(|plane| describe(&plane.0.texture)).unzip();
        if let Some(p) =
            self.pictures.as_ref().filter(|p| p.made_for == key && p.generated.len() == count && p.over_for == over_for)
        {
            return Some(p.clone());
        }
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: u64::from(size[0]),
            Height: size[1],
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: format,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            ..Default::default()
        };
        let kept = texture(&desc, PICTURE_REST)?;
        let generated = (0..count).map(|_| texture(&desc, PICTURE_REST)).collect::<Option<Vec<_>>>()?;
        // As the title's, less what only its own use needs: a copy is
        // written by copies and read by the draw.
        let over = over_descs
            .into_iter()
            .zip(over)
            .map(|(mut desc, plane)| {
                desc.Alignment = 0;
                desc.Flags = D3D12_RESOURCE_FLAG_NONE;
                Some((texture(&desc, OVER_REST)?, plane.1))
            })
            .collect::<Option<Vec<_>>>()?;
        let made = Arc::new(Pictures { kept, generated, over, made_for: key, over_for });
        if let Some(old) = self.pictures.replace(made.clone()) {
            self.retire(Box::new(old));
        }
        Some(made)
    }
}

/// Outcome of [`Presenting::show_proxy`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ProxyShow {
    /// Proxy `Present()` ran; `ui_separate` tells whether separate overlay
    /// planes were composited via `RegisterUiResource` (`true`) or blended
    /// onto the back buffer (`false`).
    Presented { ui_separate: bool },
    /// No `Present()` ran (missing `pictures`, `GetBuffer` failure, command
    /// list `run` failure, blended `show()` failure, or failed overlay plane
    /// recording); caller must disable the proxy and fall back to manual
    /// presentation so the title frame and overlays are not dropped.
    Failed,
}

trait ProxyShowOps {
    type BackBuffer;
    fn has_pictures(&self) -> bool;
    fn register_separate_ui(&mut self) -> bool;
    fn clear_ui(&mut self);
    fn show_blended(&mut self) -> bool;
    fn get_buffer(&mut self) -> Option<Self::BackBuffer>;
    /// Records and submits the copy + separate UI passes. Returns `None` if the
    /// command list did not run, `Some(false)` if an overlay plane failed to
    /// record, or `Some(true)` if all overlay planes recorded cleanly.
    fn run_separate(&mut self, back: Self::BackBuffer) -> Option<bool>;
    fn present(&mut self);
}

// A partial UI list still runs to restore resource states. Only a complete
// one may end submission, since otherwise the host sends its own copy.
fn record_proxy_planes<'a, 'frame, T>(
    frame: &'a mut Presentation<'frame>,
    planes: &[T],
    mut record: impl FnMut(usize, &T) -> bool,
) -> Option<&'a mut Presentation<'frame>> {
    planes.iter().enumerate().all(|(i, plane)| record(i, plane)).then_some(frame)
}

/// Whether AMD's separate proxy UI surface (`RegisterUiResource`) should be
/// used for this frame: enabled whenever the scene copies directly to the
/// swap chain (`whole`), `LARP_FSR_PROXY_UI` is on, and either the title
/// supplied separate HUD planes (`has_over_planes`) or the layer's own
/// overlay (`overlay_shown`) is active.
fn use_separate_proxy_ui(
    has_over_planes: bool,
    overlay_shown: bool,
    proxy_ui_enabled: bool,
    whole: bool,
) -> bool {
    (has_over_planes || overlay_shown) && proxy_ui_enabled && whole
}

/// Populates the separate proxy UI target (`ui_tex`, in `RENDER_TARGET`):
/// draws every title overlay plane (plane 0 overwrites the full target) or,
/// when `planes` is empty, clears the reused target to transparent black so
/// prior frames' HUD/overlay pixels do not linger; then records the layer's
/// own overlay when `overlay_shown` is true.
fn record_proxy_ui<'a, 'frame, T>(
    frame: &'a mut Presentation<'frame>,
    planes: &[T],
    overlay_shown: bool,
    clear_ui: impl FnOnce(),
    record_plane: impl FnMut(usize, &T) -> bool,
    record_overlay: impl FnOnce(),
) -> Option<&'a mut Presentation<'frame>> {
    let display = if planes.is_empty() {
        clear_ui();
        Some(frame)
    } else {
        record_proxy_planes(frame, planes, record_plane)
    };
    if display.is_some() && overlay_shown {
        record_overlay();
    }
    display
}

fn drive_proxy_show<O: ProxyShowOps>(ops: &mut O) -> ProxyShow {
    if !ops.has_pictures() {
        return ProxyShow::Failed;
    }
    if !ops.register_separate_ui() {
        ops.clear_ui();
        return if ops.show_blended() {
            ProxyShow::Presented { ui_separate: false }
        } else {
            ProxyShow::Failed
        };
    }
    let Some(back) = ops.get_buffer() else {
        ops.clear_ui();
        return ProxyShow::Failed;
    };
    match ops.run_separate(back) {
        Some(true) => {
            ops.present();
            ProxyShow::Presented { ui_separate: true }
        }
        Some(false) | None => {
            // Pre-present `run` failure or failed overlay plane recording:
            // never call `present()` with a UI-less frame; unregister UI and
            // let the caller disable the proxy and fall back to manual
            // composition.
            ops.clear_ui();
            ProxyShow::Failed
        }
    }
}

/// Applies the caller's post-[`Presenting::show_proxy`] contract: returns
/// `true` only when the proxy presented the frame, or runs `on_failed` and
/// returns `false` so the host presents manually.
fn finish_proxy_show<S>(
    outcome: ProxyShow,
    state: &mut S,
    on_presented: impl FnOnce(&mut S, bool),
    on_failed: impl FnOnce(&mut S),
) -> bool {
    match outcome {
        ProxyShow::Presented { ui_separate } => {
            on_presented(state, ui_separate);
            true
        }
        ProxyShow::Failed => {
            on_failed(state);
            false
        }
    }
}

/// Makes the feature `made` names (NGX's on `list`).
fn make_feature(list: &ID3D12GraphicsCommandList, made: Made) -> Option<Feature> {
    let _zone = larp_tracy::zone!("frame generation: make the feature");
    let (picture, render) = (made.picture, made.render);
    // (What the feature takes of the card is in no pool of the account:
    // the system's figures around its making say it.)
    let memory = |when| {
        if let Some(host) = crate::host::host() {
            host.log_video_memory(when);
        }
    };
    memory("right before the frame generation feature is made");
    let of = match made.generator {
        Generator::Dlss => make_ngx(list, picture, render).map(Of::Ngx),
        generator @ (Generator::Fsr | Generator::Ditto) => match crate::fsrfg::Context::make(
            generator.library(),
            [picture.0, picture.1],
            DXGI_FORMAT(picture.2),
            render,
            made.flags,
        ) {
            Ok(context) => Some(Of::Fsr(context)),
            Err(why) => {
                tracing::error!(
                    picture = format_args!("{}x{} format {}", picture.0, picture.1, picture.2),
                    render = format_args!("{}x{}", render[0], render[1]),
                    flags = format_args!("{:#x}", made.flags),
                    "{} frame generation: {why}; the title's frames are presented as they are",
                    generator.name()
                );
                None
            }
        },
        Generator::Mvfg => match crate::mvfg::Context::make([picture.0, picture.1], DXGI_FORMAT(picture.2), render) {
            Ok(context) => Some(Of::Mvfg(context)),
            Err(why) => {
                tracing::error!(
                    picture = format_args!("{}x{} format {}", picture.0, picture.1, picture.2),
                    render = format_args!("{}x{}", render[0], render[1]),
                    "MVFG frame generation: {why}; the title's frames are presented as they are"
                );
                None
            }
        },
    };
    memory("right after the frame generation feature is made");
    let of = of?;
    FEATURES[made.generator.index()].fetch_add(1, Relaxed);
    match &of {
        Of::Ngx(_) => tracing::info!(
            picture = format_args!("{}x{} format {}", picture.0, picture.1, picture.2),
            render = format_args!("{}x{}", render[0], render[1]),
            generated_each = generated_each(),
            "DLSS frame generation: feature made"
        ),
        Of::Fsr(context) => {
            if made.generator == Generator::Fsr {
                *held(&FSR_RUNS) = Some(context.provider.clone());
            }
            tracing::info!(
                picture = format_args!("{}x{} format {}", picture.0, picture.1, picture.2),
                render = format_args!("{}x{}", render[0], render[1]),
                flags = format_args!("{:#x}", made.flags),
                version = %context.provider,
                card_memory_mb = context.memory / (1 << 20),
                "{} frame generation: context made",
                made.generator.name()
            );
        }
        // MVFG can allocate depth on its first generation. Report its memory after recording.
        Of::Mvfg(_) => {}
    }
    Some(Feature { of, made_for: made })
}

/// Makes NGX's feature on `list` for pictures of `picture` and inputs of
/// `render`.
fn make_ngx(list: &ID3D12GraphicsCommandList, picture: (u32, u32, i32), render: [u32; 2]) -> Option<NgxFeature> {
    let ngx = crate::dlss::ngx()?;
    let _held = crate::dlss::lock();
    let mut params = std::ptr::null_mut();
    // SAFETY: the export; it writes the map's pointer.
    let result = unsafe { (ngx.allocate)(&mut params) };
    if !succeeded(result) || params.is_null() {
        tracing::error!(result = %result_text(result), "DLSS frame generation: no parameter map");
        return None;
    }
    let map = Map { params, layout: ngx.layout };
    map.set_u32(c"CreationNodeMask", 1);
    map.set_u32(c"VisibilityNodeMask", 1);
    map.set_u32(c"Width", picture.0);
    map.set_u32(c"Height", picture.1);
    map.set_u32(c"DLSSG.BackbufferFormat", picture.2 as u32);
    map.set_u32(c"DLSSG.InternalWidth", render[0]);
    map.set_u32(c"DLSSG.InternalHeight", render[1]);
    map.set_u32(c"DLSSG.DynamicResolution", 0);
    crate::mfg::try_unlock_loaded_providers();
    let mut handle = std::ptr::null_mut();
    // SAFETY: an open list of ours, a map of the core's and its out pointer.
    let result = unsafe { (ngx.create)(list.as_raw(), NGX_FEATURE_FRAME_GENERATION, params, &mut handle) };
    crate::mfg::try_unlock_loaded_providers();
    if !succeeded(result) || handle.is_null() {
        // SAFETY: a map from `allocate`.
        unsafe { (ngx.destroy)(params) };
        tracing::error!(
            result = %result_text(result),
            picture = format_args!("{}x{} format {}", picture.0, picture.1, picture.2),
            render = format_args!("{}x{}", render[0], render[1]),
            "DLSS frame generation: the feature could not be made; the title's frames are presented as they are"
        );
        if refused_at_any_size(result) {
            give_up(
                Generator::Dlss,
                format_args!("NGX would not make the feature ({})", result_text(result)),
                || {
                    to_try(
                        Generator::Dlss,
                        crate::dlss::model_folder().is_some(),
                        dlssg_version,
                    )
                },
            );
        }
        return None;
    }
    Some(NgxFeature { handle: handle as usize, params: params as usize })
}

/// Whether NGX's `result` for making the frame generation feature says this
/// system cannot run it at any size or format (`FeatureNotSupported`,
/// `FeatureNotFound`): then it is given up for the run, where other refusals
/// are kept for the pictures they were for, as other ones may be made.
fn refused_at_any_size(result: u32) -> bool {
    matches!(result, 0xBAD0_0001 | 0xBAD0_0004)
}

/// What one of NGX's evaluations is told, besides its index.
struct Evaluation<'a> {
    feature: &'a NgxFeature,
    pictures: &'a Pictures,
    inputs: &'a Inputs,
    view: &'a View,
    clip_to_earlier: [[f32; 4]; 4],
    earlier_to_clip: [[f32; 4]; 4],
    reset: bool,
    count: u32,
    /// The colour without the interface (`crate::hudless`), read as
    /// `DLSSG.HUDLess`; none: the input stays empty.
    hudless: Option<&'a ID3D12Resource>,
}

/// Evaluates NGX's generated frame `index` (from 1) on `list`; the result
/// code.
fn evaluate(list: &ID3D12GraphicsCommandList, e: &Evaluation, index: u32) -> u32 {
    let Some(ngx) = crate::dlss::ngx() else { return 0xBAD0_0000 };
    let map = Map { params: e.feature.params as *mut Params, layout: ngx.layout };
    let (inputs, view) = (e.inputs, e.view);
    let to_clip = single(&view.to_clip);
    let from_clip = single(&view.from_clip);
    let identity = single(&[[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]]);
    let [right, up, forward, at] = view.axes();
    let (width, height) = (inputs.render[0].max(1) as f32, inputs.render[1].max(1) as f32);
    let scale = |v: f32| if v == 0.0 { 1.0 } else { v };
    let _held = crate::dlss::lock();
    map.set_resource(c"DLSSG.Backbuffer", e.pictures.kept.as_raw());
    map.set_resource(c"DLSSG.MVecs", inputs.copies.vectors.as_raw());
    map.set_resource(c"DLSSG.Depth", inputs.copies.depth.as_raw());
    map.set_resource(
        c"DLSSG.HUDLess",
        e.hudless.map_or(std::ptr::null_mut(), |t| t.as_raw() as *mut c_void),
    );
    map.set_resource(c"DLSSG.UI", std::ptr::null_mut());
    map.set_resource(c"DLSSG.UIAlpha", std::ptr::null_mut());
    map.set_resource(c"DLSSG.BidirectionalDistortionField", std::ptr::null_mut());
    map.set_resource(c"DLSSG.OutputInterpolated", e.pictures.generated[index as usize - 1].as_raw());
    map.set_resource(c"DLSSG.OutputReal", std::ptr::null_mut());
    map.set_resource(c"DLSSG.OutputDisableInterpolation", std::ptr::null_mut());
    map.set_u32(c"DLSSG.MultiFrameCount", e.count);
    map.set_u32(c"DLSSG.MultiFrameIndex", index);
    map.set_pointer(c"DLSSG.CameraViewToClip", to_clip.as_ptr().cast());
    map.set_pointer(c"DLSSG.ClipToCameraView", from_clip.as_ptr().cast());
    map.set_pointer(c"DLSSG.ClipToLensClip", identity.as_ptr().cast());
    map.set_pointer(c"DLSSG.ClipToPrevClip", e.clip_to_earlier.as_ptr().cast());
    map.set_pointer(c"DLSSG.PrevClipToClip", e.earlier_to_clip.as_ptr().cast());
    // The upscaler's jitter is in render pixels; in clip space as the title
    // gives it to its shaders: twice it, with y down, over the size.
    map.set_f32(c"DLSSG.JitterOffsetX", 2.0 * inputs.jitter[0] / width);
    map.set_f32(c"DLSSG.JitterOffsetY", -2.0 * inputs.jitter[1] / height);
    map.set_f32(c"DLSSG.MvecScaleX", scale(inputs.vectors_scale[0]));
    map.set_f32(c"DLSSG.MvecScaleY", scale(inputs.vectors_scale[1]));
    map.set_f32(c"DLSSG.CameraPinholeOffsetX", 0.0);
    map.set_f32(c"DLSSG.CameraPinholeOffsetY", 0.0);
    for (names, v) in [
        ([c"DLSSG.CameraPosX", c"DLSSG.CameraPosY", c"DLSSG.CameraPosZ"], at),
        ([c"DLSSG.CameraUpX", c"DLSSG.CameraUpY", c"DLSSG.CameraUpZ"], up),
        ([c"DLSSG.CameraRightX", c"DLSSG.CameraRightY", c"DLSSG.CameraRightZ"], right),
        ([c"DLSSG.CameraFwdX", c"DLSSG.CameraFwdY", c"DLSSG.CameraFwdZ"], forward),
    ] {
        for (name, value) in names.into_iter().zip(v) {
            map.set_f32(name, value);
        }
    }
    map.set_f32(c"DLSSG.CameraNear", view.near);
    map.set_f32(c"DLSSG.CameraFar", view.far);
    map.set_f32(c"DLSSG.CameraFOV", view.fov);
    map.set_f32(c"DLSSG.CameraAspectRatio", view.aspect);
    map.set_u32(
        c"DLSSG.ColorBuffersHDR",
        u32::from(color_buffers_hdr(DXGI_FORMAT(e.pictures.made_for.2), crate::hdr::hdr_active())),
    );
    map.set_u32(c"DLSSG.DepthInverted", u32::from(inputs.depth_inverted));
    map.set_u32(c"DLSSG.CameraMotionIncluded", 1);
    map.set_u32(c"DLSSG.Reset", u32::from(e.reset && index == 1));
    map.set_u32(c"DLSSG.NotRenderingGameFrames", 0);
    map.set_u32(c"DLSSG.OrthoProjection", 0);
    map.set_u32(c"DLSSG.MvecDilated", 0);
    map.set_u32(c"DLSSG.MvecJittered", u32::from(inputs.vectors_jittered));
    map.set_u32(c"DLSSG.MenuDetectionEnabled", 0);
    // The title's textures may be larger than the part a frame uses.
    for (base, size, used) in [
        ([c"DLSSG.MVecsSubrectBaseX", c"DLSSG.MVecsSubrectBaseY"], [c"DLSSG.MVecsSubrectWidth", c"DLSSG.MVecsSubrectHeight"], inputs.vectors_size),
        ([c"DLSSG.DepthSubrectBaseX", c"DLSSG.DepthSubrectBaseY"], [c"DLSSG.DepthSubrectWidth", c"DLSSG.DepthSubrectHeight"], inputs.render),
    ] {
        map.set_u32(base[0], 0);
        map.set_u32(base[1], 0);
        map.set_u32(size[0], used[0]);
        map.set_u32(size[1], used[1]);
    }
    // SAFETY: an open list of ours, a live feature and its map; the
    // matrices the map points to live until the call returns.
    unsafe { (ngx.evaluate)(list.as_raw(), e.feature.handle as *const c_void, map.params, std::ptr::null()) }
}

/// Whether NGX's `DLSSG.ColorBuffersHDR` flag should be set for color
/// buffers in `format`.
///
/// Half-float (`R16G16B16A16_FLOAT`) swap-chain pictures are scRGB HDR
/// unconditionally. Ten-bit (`R10G10B10A2_UNORM`) pictures carry HDR10
/// (PQ / BT.2020) only while the swap chain is presenting HDR10
/// (`hdr10_active`); otherwise they are 10-bit SDR.
fn color_buffers_hdr(format: DXGI_FORMAT, hdr10_active: bool) -> bool {
    match format {
        DXGI_FORMAT_R16G16B16A16_FLOAT => true,
        DXGI_FORMAT_R10G10B10A2_UNORM => hdr10_active,
        _ => false,
    }
}

/// Why a generation failed where NGX's evaluation returned the failure
/// `result`.
fn evaluation_failure(result: u32) -> String {
    format!("an evaluation returned {}", result_text(result))
}

#[cfg(test)]
#[test]
fn a_failed_evaluation_names_its_result() {
    assert!(
        evaluation_failure(0xBAD0_0005)
            .starts_with("an evaluation returned 0xbad00005 (InvalidParameter: ")
    );
}

#[cfg(test)]
#[test]
fn color_buffers_hdr_tracks_scrgb_and_active_hdr10() {
    use windows::Win32::Graphics::Dxgi::Common::{
        DXGI_FORMAT_B8G8R8A8_UNORM, DXGI_FORMAT_R10G10B10A2_TYPELESS, DXGI_FORMAT_R16G16B16A16_TYPELESS,
        DXGI_FORMAT_UNKNOWN,
    };
    let cases = [
        // scRGB half-float is always HDR regardless of the HDR10 PQ swap-chain flag.
        (DXGI_FORMAT_R16G16B16A16_FLOAT, false, 1u32),
        (DXGI_FORMAT_R16G16B16A16_FLOAT, true, 1),
        // 10-bit UNORM is HDR10 only when the swap chain is actively presenting PQ / BT.2020.
        (DXGI_FORMAT_R10G10B10A2_UNORM, true, 1),
        (DXGI_FORMAT_R10G10B10A2_UNORM, false, 0),
        // 8-bit SDR and non-swapchain/typeless formats are never flagged as HDR, even if hdr10_active is true.
        (DXGI_FORMAT_R8G8B8A8_UNORM, false, 0),
        (DXGI_FORMAT_R8G8B8A8_UNORM, true, 0),
        (DXGI_FORMAT_B8G8R8A8_UNORM, false, 0),
        (DXGI_FORMAT_B8G8R8A8_UNORM, true, 0),
        (DXGI_FORMAT_R10G10B10A2_TYPELESS, false, 0),
        (DXGI_FORMAT_R10G10B10A2_TYPELESS, true, 0),
        (DXGI_FORMAT_R16G16B16A16_TYPELESS, false, 0),
        (DXGI_FORMAT_R16G16B16A16_TYPELESS, true, 0),
        (DXGI_FORMAT_UNKNOWN, false, 0),
        (DXGI_FORMAT_UNKNOWN, true, 0),
    ];
    for (format, hdr10_active, expected) in cases {
        let actual = u32::from(color_buffers_hdr(format, hdr10_active));
        assert_eq!(
            actual, expected,
            "DLSSG.ColorBuffersHDR mismatch for format {:?} with hdr10_active={hdr10_active}",
            format
        );
    }
}

/// A plane the title lays over its picture (a title texture's host copy)
/// and the format it is read in.
pub(crate) type Over<'a> = (&'a crate::resource::HostTexture, DXGI_FORMAT);

/// `generator` goes off at the title's next present ([`switch`]) and stays
/// off: what failed would fail again.
///
/// `to_try` gives what the player can do about it, if anything; it is asked
/// only where this is the call that gives the generator up.
fn give_up(
    generator: Generator,
    why: std::fmt::Arguments,
    to_try: impl FnOnce() -> Option<String>,
) {
    let why = why.to_string();
    if GAVE_UP[generator.index()].set(why.clone()).is_ok() {
        let named = ASKED_GENERATOR.load(Relaxed) != 0;
        tracing::error!(
            "{}",
            give_up_line(generator, &why, named, to_try().as_deref())
        );
    }
}

/// The line that says `generator` is given up for the run: why, what
/// follows (`named`: a generator was asked for by name, so no other takes
/// over) and, on a line of its own, what to try.
fn give_up_line(generator: Generator, why: &str, named: bool, to_try: Option<&str>) -> String {
    let after = if named {
        "the title's frames are presented as they are"
    } else {
        "the other generator takes over where it can"
    };
    let to_try = to_try.map_or(String::new(), |what| format!("\n  to try: {what}"));
    format!(
        "{} frame generation is off for the rest of the run: {why}; {after}{to_try}",
        generator.name()
    )
}

/// Whether a generator is given up for the run, now that `failures` of its
/// generations failed in a row.
fn gives_up(failures: u32) -> bool {
    failures >= FAILURES_TO_GIVE_UP
}

/// Why a generator is given up after failures in a row, the last of them
/// for `why`.
fn failures_in_a_row(why: &str) -> String {
    format!("{FAILURES_TO_GIVE_UP} generations failed in a row, the last: {why}")
}

/// What a player can try once `generator` is given up after failed
/// generations: for DLSS, whose failures are NGX's refusals, another model
/// or another generator. `folder_named` is as for [`models_place`];
/// `dlssg_version` gives what is said of the model's version
/// ([`dlssg_version`]), and is asked only for DLSS.
fn to_try(
    generator: Generator,
    folder_named: bool,
    dlssg_version: impl FnOnce() -> String,
) -> Option<String> {
    (generator == Generator::Dlss).then(|| {
        format!(
            "another version of nvngx_dlssg.dll in {} ({}), or another generator: \
             LARP_FRAME_GENERATOR=fsr, mvfg or ditto, or the layer's menu (with none named, FSR takes over where it \
             can)",
            models_place(folder_named),
            dlssg_version()
        )
    })
}

#[cfg(test)]
mod give_up_tests {
    use super::{
        FAILURES_TO_GIVE_UP, Generator, failures_in_a_row, give_up_line, gives_up,
        refused_at_any_size, result_text, to_try,
    };

    #[test]
    fn dlss_is_given_up_only_where_ngx_refuses_the_feature_at_any_size() {
        for (result, name) in [
            (0xBAD0_0001, "FeatureNotSupported"),
            (0xBAD0_0004, "FeatureNotFound"),
        ] {
            assert!(refused_at_any_size(result), "{name}");
            assert!(
                result_text(result).contains(&format!("({name}: ")),
                "{name}"
            );
        }
        // A success, and refusals of a picture's size, format or memory.
        for result in [0x1, 0xBAD0_0000, 0xBAD0_0005, 0xBAD0_000D, 0xBAD0_000E] {
            assert!(!refused_at_any_size(result), "{}", result_text(result));
        }
    }

    #[test]
    fn a_generator_is_given_up_at_the_eighth_failure_in_a_row() {
        assert_eq!(FAILURES_TO_GIVE_UP, 8);
        assert!((0..8).all(|failures| !gives_up(failures)));
        assert!(gives_up(8) && gives_up(9));
    }

    #[test]
    fn the_reason_names_the_count_and_the_last_failure() {
        let why =
            failures_in_a_row("an evaluation returned 0xbad00005 (InvalidParameter: a parameter)");
        assert_eq!(
            why,
            "8 generations failed in a row, the last: an evaluation returned 0xbad00005 (InvalidParameter: a parameter)"
        );
    }

    #[test]
    fn what_to_try_is_said_for_dlss_with_the_models_version_and_the_other_generators() {
        let said = to_try(Generator::Dlss, true, || {
            "the nvngx_dlssg.dll loaded is version 310.2.1.0".to_owned()
        })
        .expect("advice");
        assert!(
            said.starts_with(
                "another version of nvngx_dlssg.dll in the model folder LARP_DLSS_PATH (the nvngx_dlssg.dll loaded \
                 is version 310.2.1.0), or another generator"
            ),
            "{said}"
        );
        assert!(
            said.contains("with none named, FSR takes over where it can"),
            "{said}"
        );
        assert!(
            said.contains("LARP_FRAME_GENERATOR=fsr, mvfg or ditto"),
            "{said}"
        );
    }

    #[test]
    fn without_a_model_folder_what_to_try_names_the_programs_own() {
        let said = to_try(Generator::Dlss, false, || {
            "its version is not known".to_owned()
        })
        .expect("advice");
        assert!(
            said.starts_with(
                "another version of nvngx_dlssg.dll in larp.exe's folder, as LARP_DLSS_PATH names no model folder (its \
                 version is not known), or another generator"
            ),
            "{said}"
        );
    }

    #[test]
    fn nothing_to_try_is_said_for_the_other_generators_and_no_file_is_read() {
        for generator in [Generator::Fsr, Generator::Mvfg, Generator::Ditto] {
            assert_eq!(
                to_try(generator, true, || panic!("the version was asked for")),
                None,
                "{generator:?}"
            );
        }
    }

    #[test]
    fn the_line_says_the_generator_why_and_what_follows() {
        assert_eq!(
            give_up_line(Generator::Fsr, "no fence", false, None),
            "FSR frame generation is off for the rest of the run: no fence; the other generator takes over where it can"
        );
        assert_eq!(
            give_up_line(Generator::Dlss, "no fence", true, None),
            "DLSS frame generation is off for the rest of the run: no fence; the title's frames are presented as they are"
        );
    }

    #[test]
    fn what_to_try_is_on_a_second_indented_line() {
        let line = give_up_line(
            Generator::Dlss,
            "8 failed, the last: 0xbad00005",
            true,
            Some("another model"),
        );
        let lines: Vec<&str> = line.lines().collect();
        assert_eq!(lines.len(), 2, "{line}");
        assert!(
            lines[0].contains("0xbad00005") && lines[0].ends_with("presented as they are"),
            "{line}"
        );
        assert_eq!(lines[1], "  to try: another model");
    }
}

/// Inputs gathered so far are let go: no present takes them.
fn forget_inputs() {
    {
        let mut pending = held(&PENDING);
        pending.clear();
        PENDING_ANY.store(false, Relaxed);
    }
    *held(&SUBMITTED) = None;
    let sets = {
        let mut pool = held(&COPIES);
        COPY_OWNED.store(false, Relaxed);
        pool.forget()
    };
    for (copies, release) in sets {
        let_go_copies(copies, release);
    }
}

/// Takes up `wanted`, the generator and count asked for, at this present
/// of the title's. Keep the pacer excluded from the mode change through
/// catch-up of the previous pictures. None means present the frame plainly.
fn switch(
    host: &Host,
    swap_chain: &IDXGISwapChain3,
    window: ([u32; 2], DXGI_FORMAT),
    (generator, wanted): (Generator, u32),
) -> Option<MutexGuard<'static, Option<Presenting>>> {
    let current = generated_each();
    if wanted == 0 || current == 0 {
        if current != 0 {
            disable_midframe();
        }
        // While off the slot can still own a previous generation, including
        // lists that used the proxy's context. Poll it even on re-enable.
        let drained = take_drained(&PRESENTING, |p| {
            if current != 0 {
                p.catch_up(host);
            }
            p.wait()
        });
        if current != 0 {
            forget_inputs();
            disable_midframe();
            GENERATED_EACH.store(0, Relaxed);
            RUNNING.store(0, Relaxed);
            tracing::info!("frame generation: off; the title's frames are presented as they are");
        }
        if let Some(mut p) = drained.ok()? {
            p.land();
        }
        if wanted == 0 {
            return None;
        }
    }
    let mut presenting = held(&PRESENTING);
    if wanted == current && running() == Some(generator) {
        return Some(presenting);
    }
    match presenting.as_mut() {
        Some(p) => {
            p.anew = true;
            p.earlier = None;
            p.failures = 0;
            disable_midframe();
            p.mid.reset_for_mode_switch();
        }
        None => {
            // Of frames before it was on, and maybe of one long before.
            forget_inputs();
            disable_midframe();
            let made = match Presenting::new(host, swap_chain, window) {
                Ok(made) => made,
                Err(why) => {
                    give_up(generator, format_args!("{why}"), || None);
                    return None;
                }
            };
            *presenting = Some(made);
            static PACER: Once = Once::new();
            PACER.call_once(|| {
                let _ = std::thread::Builder::new().name("larp-frame-pacer".into()).spawn(pacer);
            });
        }
    }
    GENERATED_EACH.store(wanted, Relaxed);
    RUNNING.store(generator.index() as u32 + 1, Relaxed);
    tracing::info!(
        generated_each = wanted,
        "{} frame generation: on, {wanted} generated to each frame of the title ({}x)",
        generator.name(),
        wanted + 1
    );
    Some(presenting)
}

/// The title presents `shown` (a title texture's host copy of `size`)
/// with the planes `over` it, in a window of `window`; `format` is the
/// swap chain's, which fits `shown`. True: its picture is shown by us,
/// after the frames generated before it. False: the caller presents it as
/// it always did (`plain`: it has to, the frame is read back at once), and
/// nothing of ours waits to be shown.
pub(crate) fn present(
    host: &Host,
    swap_chain: &IDXGISwapChain3,
    shown: &crate::resource::HostTexture,
    over: &[Over],
    size: [u32; 2],
    window: [u32; 2],
    format: DXGI_FORMAT,
    plain: bool,
    mut proxy: Option<&mut crate::fsrfg::Proxy>,
    reflex: &mut Presentation<'_>,
) -> bool {
    // The frame's colour without the interface: this present's texture joins the
    // ring of textures the title presents, and the first copy submitted for it
    // since its last present, if any, is it (`crate::hudless`). Consumed
    // here whether or not this frame is generated: a copy of an earlier
    // frame's composite is never taken for a later one's.
    let hudless = crate::hudless::presented(&shown.texture);
    let target = wanted();
    if target.1 == 0 && let Some(proxy) = proxy.as_deref_mut() {
        proxy.disable(swap_chain.as_raw());
    }
    let _zone = larp_tracy::zone!("frame generation: present");
    let Some(mut presenting) = switch(host, swap_chain, (window, format), target) else {
        return false;
    };
    let (generator, each) = target;
    let Some(p) = presenting.as_mut() else {
        disable_midframe();
        return false;
    };
    if p.swap_chain != *swap_chain {
        p.swap_chain = swap_chain.clone();
    }
    // (A frame that steps aside below records no list of ours.)
    p.land();
    // What still waits is shown in the window as it was when it was made.
    p.catch_up(host);
    p.window = (window, format);
    TITLE_FRAMES.fetch_add(1, Relaxed);
    let now = Instant::now();
    if let Some(last) = p.last.replace(now) {
        p.step = now.duration_since(last);
        #[cfg(feature = "diagnostics")]
        if p.step <= Duration::from_millis(100) {
            p.long_interval_reported = false;
        }
        // Half the last step and half the one before: one long frame does
        // not double the next frame's steps.
        let step = clamp_step(p.step);
        p.interval = (p.interval + step) / 2;
    }
    let inputs = held(&SUBMITTED).take();
    // Why this frame is presented as it is, if it is.
    let aside = |p: &mut Presenting, counter: &AtomicU64| {
        disable_midframe();
        counter.fetch_add(1, Relaxed);
        p.anew = true;
        p.earlier = None;
        false
    };
    if plain {
        return aside(p, &STEPPED_ASIDE);
    }
    let Some(inputs) = inputs else { return aside(p, &NO_INPUTS) };
    if generator == Generator::Mvfg && !input_sizes_fit(inputs.render, inputs.vectors_size, inputs.copies.made_for) {
        return aside(p, &NO_INPUTS);
    }
    let Some(view) = inputs.camera.as_ref().and_then(|camera| View::of(camera, &inputs)) else {
        static SAID: AtomicBool = AtomicBool::new(false);
        if !SAID.swap(true, Relaxed) {
            tracing::warn!(
                camera = ?inputs.camera,
                planes = ?inputs.planes,
                fov = inputs.fov,
                "frame generation: the title's viewport record is not the camera of its upscaler dispatch (no \
                 record, axes not of length one and at right angles, or other planes or field of view); such frames \
                 are presented as they are (said once; counted)"
            );
        }
        return aside(p, &NO_CAMERA);
    };
    {
        static SAID: AtomicBool = AtomicBool::new(false);
        if !SAID.swap(true, Relaxed) {
            tracing::debug!(
                camera = ?inputs.camera,
                render = format_args!("{}x{}", inputs.render[0], inputs.render[1]),
                motion_vectors = format_args!("{}x{} scale {} {}", inputs.vectors_size[0], inputs.vectors_size[1], inputs.vectors_scale[0], inputs.vectors_scale[1]),
                jitter = format_args!("{} {}", inputs.jitter[0], inputs.jitter[1]),
                depth_inverted = inputs.depth_inverted,
                picture = format_args!("{}x{} format {}", size[0], size[1], format.0),
                window = format_args!("{}x{}", window[0], window[1]),
                planes_over = over.len(),
                "frame generation: the first frame with inputs"
            );
        }
    }
    let failed = &FAILED[generator.index()];
    let use_proxy = proxy.is_some()
        && generator == Generator::Fsr
        && each == 1
        && format == DXGI_FORMAT_R8G8B8A8_UNORM
        && window == size
        && !crate::planes::exposure_active()
        && crate::planes::aspect_viewport(window).is_none();
    if let Some(proxy) = proxy.as_deref_mut().filter(|_| !use_proxy) {
        if generator == Generator::Fsr {
            static LOGGED_FALLBACK: AtomicBool = AtomicBool::new(false);
            if !LOGGED_FALLBACK.swap(true, Relaxed) {
                tracing::info!(
                    window = format_args!("{}x{}", window[0], window[1]),
                    size = format_args!("{}x{}", size[0], size[1]),
                    format = format.0,
                    over_planes = over.len(),
                    "FSR proxy: using manual pacer for this frame state (said once)"
                );
            }
        }
        proxy.disable(p.swap_chain.as_raw());
    }
    let picture = (size[0], size[1], format.0);
    let wanted = Made {
        generator,
        picture,
        render: generator.input_size(inputs.render, inputs.vectors_size),
        flags: match generator {
            Generator::Dlss | Generator::Mvfg => 0,
            Generator::Fsr | Generator::Ditto => {
                crate::fsrfg::flags(inputs.depth_inverted, inputs.vectors_jittered, inputs.vectors_at_output, format)
            }
        },
    };
    if p.refused == Some(wanted) {
        return aside(p, failed);
    }
    let generated_count = if use_proxy { 0 } else { each as usize };
    let Some(pictures) = p.pictures_for(size, format, generated_count, over) else {
        give_up(
            generator,
            format_args!("no textures for the generated frames"),
            || None,
        );
        return aside(p, failed);
    };
    let reset = p.anew || inputs.reset || p.earlier.is_none();
    let earlier = p.earlier.unwrap_or(view);
    let mut feature = if use_proxy { None } else { p.feature.clone().filter(|f| f.made_for == wanted) };
    let mut made = None;
    // Why the generation failed, if it did.
    let mut failure: Option<String> = None;
    let mut eval_invalid_param = false;
    let swap_chain = p.swap_chain.as_raw();
    let frame_ms = p.step.as_secs_f32() * 1000.0;
    #[cfg(feature = "diagnostics")]
    if let Some(gap) = p
        .last_generated_shown
        .map(|last| now.saturating_duration_since(last))
        && gap > Duration::from_millis(100)
        && !p.generated_gap_reported
    {
        tracing::info!(
            shown_gap_ms = gap.as_secs_f32() * 1000.0,
            frame_ms,
            reset,
            anew = p.anew,
            inputs_reset = inputs.reset,
            has_earlier = p.earlier.is_some(),
            "frame generation: first dispatch after a gap in shown generated pictures"
        );
        p.generated_gap_reported = true;
    }
    #[cfg(feature = "diagnostics")]
    if p.step > Duration::from_millis(100) && !p.long_interval_reported {
        tracing::info!(
            frame_ms,
            reset,
            anew = p.anew,
            inputs_reset = inputs.reset,
            has_earlier = p.earlier.is_some(),
            "frame generation: long present interval before generation"
        );
        p.long_interval_reported = true;
    }
    let p = if let Some(proxy) = proxy.as_deref_mut().filter(|_| use_proxy)
        && proxy.needs_generator(size, inputs.render, format, wanted.flags)
    {
        // catch_up emptied the pacer. As for resize, keep the presenter
        // private until the wait and any proxy callback drain are over.
        disable_midframe();
        let mut owner = presenting.take().expect("presenting side in use");
        drop(presenting);
        let result = proxy.ensure_generator(size, inputs.render, format, wanted.flags, swap_chain, owner.wait());
        presenting = held(&PRESENTING);
        let p = presenting.insert(owner);
        match result {
            Ok(Some((provider, memory))) => {
                FEATURES[generator.index()].fetch_add(1, Relaxed);
                *held(&FSR_RUNS) = Some(provider.clone());
                tracing::info!(
                    picture = format_args!("{}x{} format {}", size[0], size[1], format.0),
                    render = format_args!("{}x{}", inputs.render[0], inputs.render[1]),
                    flags = format_args!("{:#x}", wanted.flags), version = %provider,
                    card_memory_mb = memory / (1 << 20), "FSR frame generation (proxy): context made"
                );
            }
            Ok(None) => return aside(p, failed),
            Err(why) => {
                tracing::error!(
                    picture = format_args!("{}x{} format {}", size[0], size[1], format.0),
                    render = format_args!("{}x{}", inputs.render[0], inputs.render[1]),
                    flags = format_args!("{:#x}", wanted.flags),
                    "FSR frame generation (proxy): {why}; the title's frames are presented as they are"
                );
                p.refused = Some(wanted);
                return aside(p, failed);
            }
        }
        p
    } else {
        p
    };
    // The colour without the interface is only wanted where the interface is no
    // plane of the present ([`crate::hudless`]).
    let hudless = if over.is_empty() && !use_proxy { hudless } else { None };
    let mut replaced_history = None;
    let ran = p.run(host, CARD_KEPT, |list, zones| {
        if !use_proxy && feature.is_none() {
            made = Some(make_feature(list, wanted).map(Arc::new));
            feature = made.clone().flatten();
        }
        // SAFETY: an open list of ours; the title's textures, read where
        // the layouts they have hold a copy's read or bracketed to where
        // one does (`crate::barriers::bracket`); our pictures and copies in
        // their states of rest, which they are left in.
        unsafe {
            let (mut read, mut unread) = crate::barriers::bracket(shown, crate::barriers::ACCESS_COPY_SOURCE);
            for plane in over {
                let (there, from) = crate::barriers::bracket(plane.0, crate::barriers::ACCESS_COPY_SOURCE);
                read.extend(there);
                unread.extend(from);
            }
            crate::barriers::record_textures(list, &read);
            list.ResourceBarrier(&[transition(&pictures.kept, PICTURE_REST, D3D12_RESOURCE_STATE_COPY_DEST)]);
            list.CopyResource(&pictures.kept, &shown.texture);
            for ((ours, _), plane) in pictures.over.iter().zip(over) {
                list.ResourceBarrier(&[transition(ours, OVER_REST, D3D12_RESOURCE_STATE_COPY_DEST)]);
                list.CopyResource(ours, &plane.0.texture);
                list.ResourceBarrier(&[transition(ours, D3D12_RESOURCE_STATE_COPY_DEST, OVER_REST)]);
            }
            crate::barriers::record_textures(list, &unread);
            if let Some(proxy) = proxy.as_deref_mut().filter(|_| use_proxy) {
                list.ResourceBarrier(&[transition(&pictures.kept, D3D12_RESOURCE_STATE_COPY_DEST, PICTURE_REST)]);
                zones.mark(list, Generator::Fsr.card_name());
                let [right, up, forward, position] = view.axes();
                let frame = crate::fsrfg::Frame {
                    swap_chain, depth: &inputs.copies.depth, vectors: &inputs.copies.vectors,
                    picture: &pictures.kept, output: None, size, format, render: inputs.render,
                    jitter: inputs.jitter, vectors_scale: inputs.vectors_scale, planes: inputs.planes,
                    fov: inputs.fov, frame_ms, reset, position, up, right, forward, hudless: None,
                };
                failure = proxy.prepare(list, &frame, wanted.flags).err();
                return Some(crate::reflex::FrameWork::Start(reflex));
            }
            list.ResourceBarrier(&[transition(
                &pictures.kept,
                D3D12_RESOURCE_STATE_COPY_DEST,
                D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
            )]);
            if let Some(feature) = &feature {
                let to_write: Vec<_> = pictures
                    .generated
                    .iter()
                    .map(|g| transition(g, PICTURE_REST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS))
                    .collect();
                list.ResourceBarrier(&to_write);
                // The colour without the interface, read by the evaluation
                // (ours, a copy's destination at rest).
                if let Some(hudless) = &hudless {
                    list.ResourceBarrier(&[transition(
                        hudless,
                        D3D12_RESOURCE_STATE_COPY_DEST,
                        D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                    )]);
                }
                zones.mark(list, feature.made_for.generator.card_name());
                match &feature.of {
                    Of::Ngx(ngx) => {
                        let evaluation = Evaluation {
                            feature: ngx,
                            pictures: &pictures,
                            inputs: &inputs,
                            view: &view,
                            clip_to_earlier: single(&view.clip_to_clip_of(&earlier)),
                            earlier_to_clip: single(&earlier.clip_to_clip_of(&view)),
                            reset,
                            count: each,
                            hudless: hudless.as_ref(),
                        };
                        for index in 1..=each {
                            let result = evaluate(list, &evaluation, index);
                            if !succeeded(result) {
                                eval_invalid_param = result == NGX_INVALID_PARAMETER;
                                failure = Some(evaluation_failure(result));
                                break;
                            }
                        }
                    }
                    Of::Fsr(context) => {
                        // DittoSR's generation ignores the picture without the
                        // interface its configuration names, and moves all it is
                        // given: it is given that picture, and the interface is
                        // put back over its frame, unmoved ([`crate::mvfg::interface`]).
                        let bare = hudless.as_ref().filter(|h| {
                            context.library() == crate::ffx::Library::Ditto && crate::mvfg::interface_ready() && {
                                let (a, b) = (h.GetDesc(), pictures.kept.GetDesc());
                                (a.Width, a.Height, a.Format) == (b.Width, b.Height, b.Format)
                            }
                        });
                        let [right, up, forward, position] = view.axes();
                        let frame = crate::fsrfg::Frame {
                            swap_chain,
                            depth: &inputs.copies.depth,
                            vectors: &inputs.copies.vectors,
                            picture: bare.unwrap_or(&pictures.kept),
                            output: Some(&pictures.generated[0]),
                            size,
                            format,
                            render: inputs.render,
                            jitter: inputs.jitter,
                            vectors_scale: inputs.vectors_scale,
                            planes: inputs.planes,
                            fov: inputs.fov,
                            frame_ms,
                            reset,
                            position,
                            up,
                            right,
                            forward,
                            hudless: hudless.as_ref(),
                        };
                        failure = context.generate(list, &frame).err();
                        if let (None, Some(bare)) = (&failure, bare) {
                            let generated = &pictures.generated[..1];
                            if let Err(why) = crate::mvfg::interface(list, &pictures.kept, bare, generated, size, format) {
                                static SAID: AtomicBool = AtomicBool::new(false);
                                if !SAID.swap(true, Relaxed) {
                                    tracing::warn!("DittoSR frame generation: the interface not put back ({why})");
                                }
                            }
                        }
                    }
                    Of::Mvfg(context) => {
                        let frame = crate::mvfg::Frame {
                            depth: &inputs.copies.depth,
                            vectors: &inputs.copies.vectors,
                            picture: &pictures.kept,
                            outputs: &pictures.generated,
                            size,
                            format,
                            render: feature.made_for.render,
                            depth_size: inputs.render,
                            vectors_scale: inputs.vectors_scale,
                            planes: inputs.planes,
                            depth_inverted: inputs.depth_inverted,
                            reset,
                        };
                        match context.generate(list, &frame) {
                            Ok(old) => replaced_history = old,
                            Err(why) => failure = Some(why),
                        }
                    }
                }
                let to_show: Vec<_> = pictures
                    .generated
                    .iter()
                    .map(|g| transition(g, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, PICTURE_REST))
                    .collect();
                list.ResourceBarrier(&to_show);
                if let Some(hudless) = &hudless {
                    list.ResourceBarrier(&[transition(
                        hudless,
                        D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                        D3D12_RESOURCE_STATE_COPY_DEST,
                    )]);
                }
            }
            list.ResourceBarrier(&[transition(&pictures.kept, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, PICTURE_REST)]);
        }
        Some(crate::reflex::FrameWork::Start(reflex))
    });
    // What the list names, until it has run.
    p.retire(Box::new((pictures.clone(), inputs.copies.clone(), feature.clone(), hudless.clone())));
    // Earlier lists can still name these even though the same MVFG context now owns new copies.
    if let Some(old) = replaced_history {
        p.retire(Box::new(old));
    }
    match made {
        Some(Some(new)) => {
            if let Of::Mvfg(context) = &new.of {
                let [w, h] = new.made_for.render;
                tracing::info!(
                    picture = format_args!("{}x{} format {}", picture.0, picture.1, picture.2),
                    render = format_args!("{w}x{h}"),
                    card_memory_mb = context.memory() / (1 << 20),
                    generated_each = generated_each(),
                    "MVFG frame generation: context made"
                );
            }
            if let Some(old) = p.feature.replace(new) {
                p.retire(Box::new(old));
            }
        }
        Some(None) => p.refused = Some(wanted),
        None => {}
    }
    if !ran {
        if let Some(proxy) = proxy.as_deref_mut() {
            proxy.disable(swap_chain);
        }
        // Nothing of ours ran: the caller's copy shows the frame.
        give_up(
            generator,
            format_args!("a list of ours did not run"),
            || None,
        );
        return aside(p, failed);
    }
    if (!use_proxy && feature.is_none()) || failure.is_some() {
        disable_midframe();
        if let Some(proxy) = proxy.as_deref_mut() {
            proxy.disable(swap_chain);
        }
        failed.fetch_add(1, Relaxed);
        if let Some(why) = failure {
            if eval_invalid_param {
                warn_if_dlss_version_mismatch();
            }
            static SAID: [AtomicBool; 4] = [const { AtomicBool::new(false) }; 4];
            if !SAID[generator.index()].swap(true, Relaxed) {
                tracing::error!(
                    "{} frame generation: {why}; the frame is presented as it is (said once; counted)",
                    generator.name()
                );
            }
            p.failures += 1;
            if gives_up(p.failures) {
                give_up(
                    generator,
                    format_args!("{}", failures_in_a_row(&why)),
                    || {
                        to_try(
                            generator,
                            crate::dlss::model_folder().is_some(),
                            dlssg_version,
                        )
                    },
                );
            }
        }
        // The title's picture is in ours: shown from there, once.
        p.anew = true;
        p.earlier = None;
        p.show(host, Shown::Kept, Some(reflex));
        return true;
    }
    if let Some(proxy) = proxy.as_deref_mut().filter(|_| use_proxy) {
        disable_midframe();
        let outcome = p.show_proxy(host, proxy, reflex);
        return finish_proxy_show(
            outcome,
            p,
            |p, ui_separate| {
                p.failures = 0;
                p.anew = false;
                p.earlier = Some(view);
                RESETS.fetch_add(u64::from(reset), Relaxed);
                crate::host::frames_generated();
                log_fsr_status(true, over.len(), ui_separate, &p.swap_chain);
            },
            |p| {
                proxy.disable(swap_chain);
                static SAID: AtomicBool = AtomicBool::new(false);
                if !SAID.swap(true, Relaxed) {
                    tracing::warn!(
                        "FSR frame generation (proxy): present failed; disabling proxy and falling back to manual presentation (said once; counted)"
                    );
                }
                p.failures += 1;
                if gives_up(p.failures) {
                    give_up(
                        generator,
                        format_args!("{}", failures_in_a_row("proxy present failed")),
                        || {
                            to_try(
                                generator,
                                crate::dlss::model_folder().is_some(),
                                dlssg_version,
                            )
                        },
                    );
                }
                aside(p, failed);
            },
        );
    }
    p.failures = 0;
    p.anew = false;
    p.earlier = Some(view);
    RESETS.fetch_add(u64::from(reset), Relaxed);
    GENERATED[generator.index()].fetch_add(u64::from(each), Relaxed);
    crate::host::frames_generated();
    // The first generated frame now; the others and the title's own at
    // even steps of its frame time.
    let before = p.sent;
    p.show(host, Shown::Generated(0), Some(reflex));
    // On the queue from here; `now`, the title's present, is a generation's
    // preparation earlier and stays the start of the pictures' times.
    let sent = Instant::now();
    if midframe_on(host) {
        let arm = p.sent > before && each == 1;
        if arm {
            p.mid.push_observe(p.sent, sent, true, false);
        }
        midframe_finish_frame(&MIDFRAME, &mut p.mid, each, arm);
    }
    if generator == Generator::Fsr {
        log_fsr_status(false, over.len(), false, &p.swap_chain);
    }
    // The steps start when the card has made that picture (`pacer`), if
    // one was presented.
    p.let_go_of_anchor();
    p.anchor = (pace_from_made() && p.sent > before).then_some(Anchor { value: p.sent, since: now, sent });
    let step = p.interval / (each + 1);
    for k in 1..each {
        p.waiting.push_back((now + step * k, Shown::Generated(k as usize)));
    }
    p.waiting.push_back((now + step * each, Shown::Kept));
    drop(presenting);
    wake_pacer();
    true
}

/// The swap chain's buffers are about to be made again: nothing of ours
/// waits to be shown, and no list of ours that names a buffer still runs.
/// On timeout keep the chain and retry on the next title present.
pub(crate) fn before_resize() -> Option<()> {
    let Ok(drained) = take_for_resize() else {
        let _ = for_streamline(false);
        return None;
    };
    *held(&PRESENTING) = drained;
    Some(())
}

/// Drain the pacer, then let the host disable any proxy while its UI
/// resources are still alive. DXGI needs the last flip-chain reference
/// released before another chain can be created on the same window. On
/// timeout keep the presenter and its proxy intact for another attempt.
pub(crate) fn before_swap_chain_recreate(disable_proxy: impl FnOnce()) -> Option<()> {
    let Ok(old) = take_for_resize() else {
        let _ = for_streamline(false);
        return None;
    };
    // Otherwise switch's unchanged-settings fast path skips reattachment.
    GENERATED_EACH.store(0, Relaxed);
    RUNNING.store(0, Relaxed);
    disable_proxy();
    if old.is_some() {
        forget_inputs();
    }
    drop(old);
    Some(())
}

/// The host serializes title presents with resize and retirement. Taking
/// the slot stops the pacer and midframe submissions while we wait without
/// holding PRESENTING. A timeout restores the old state for either path.
fn take_for_resize() -> Result<Option<Presenting>, ()> {
    disable_midframe();
    let mut drained = take_drained(&PRESENTING, |p| {
        disable_midframe();
        p.mid.observe.clear();
        DROPPED.fetch_add(p.waiting.len() as u64, Relaxed);
        p.waiting.clear();
        p.let_go_of_anchor();
        p.anew = true;
        p.earlier = None;
        p.wait()
    })?;
    if let Some(p) = &mut drained {
        p.land();
    }
    Ok(drained)
}

#[cfg(test)]
pub(crate) mod recreate_test {
    use super::*;

    fn test_inputs(host: &Host, width: u32, height: u32, reset: bool) -> Inputs {
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: u64::from(width),
            Height: height,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: DXGI_FORMAT_R8G8B8A8_UNORM,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Flags: D3D12_RESOURCE_FLAG_NONE,
            ..Default::default()
        };
        let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
        let make = || -> ID3D12Resource {
            let mut out: Option<ID3D12Resource> = None;
            // SAFETY: plain test texture allocation on a live device.
            unsafe {
                host.device
                    .CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, INPUT_REST, None, &mut out)
            }
            .expect("test input texture");
            out.expect("test input resource")
        };
        let key = (u64::from(width), height, DXGI_FORMAT_R8G8B8A8_UNORM.0);
        Inputs {
            copies: Arc::new(InputCopies { depth: make(), vectors: make(), made_for: [key, key] }),
            slot: 0,
            render: [width, height],
            vectors_size: [width, height],
            vectors_scale: [1.0, 1.0],
            jitter: [0.0, 0.0],
            reset,
            planes: [0.1, 1000.0],
            fov: 1.0,
            depth_inverted: true,
            vectors_jittered: false,
            vectors_at_output: false,
            camera: Some(Camera {
                matrix: [
                    [1.0, 0.0, 0.0, 0.0],
                    [0.0, 1.0, 0.0, 0.0],
                    [0.0, 0.0, 1.0, 0.0],
                    [0.0, 0.0, 0.0, 1.0],
                ],
                near: 0.1,
                far: 1000.0,
                fov_degrees: 60.0,
                aspect: 16.0 / 9.0,
            }),
        }
    }

    pub(crate) fn seed_timeout_probe(host: &Host, pending_key: usize) -> ID3D12Fence {
        let fence = {
            let mut slot = held(&PRESENTING);
            let p = slot.as_mut().expect("installed presenting side");
            p.sent = 7;
            p.anew = false;
            p.earlier = View::of_dispatch(
                test_inputs(host, 1280, 720, false).camera.as_ref().unwrap(),
                [1000.0, 0.1],
                60.0f32.to_radians(),
                true,
            );
            // SAFETY: this test owns the only producer of the live fence.
            unsafe { p.fence.Signal(6) }.expect("hold fence at 6/7");
            p.fence.clone()
        };
        *held(&SUBMITTED) = Some(test_inputs(host, 1280, 720, false));
        {
            let mut pending = held(&PENDING);
            pending.clear();
            pending.push((pending_key, test_inputs(host, 1600, 720, false)));
            PENDING_ANY.store(true, Relaxed);
        }
        *held(&SL_EARLIER) = Some(None);
        fence
    }

    pub(crate) fn probe_state(pending_key: usize) -> (bool, bool, bool, bool, bool, bool) {
        let (presenting_alive, anew, earlier_none) = {
            let slot = held(&PRESENTING);
            match slot.as_ref() {
                Some(p) => (true, p.anew, p.earlier.is_none()),
                None => (false, false, false),
            }
        };
        let submitted_none = held(&SUBMITTED).is_none();
        let pending_preserved = held(&PENDING).iter().any(|(k, _)| *k == pending_key);
        let sl_earlier_none = held(&SL_EARLIER).is_none();
        (presenting_alive, anew, earlier_none, submitted_none, pending_preserved, sl_earlier_none)
    }

    pub(crate) fn clear_probe() {
        forget_inputs();
        *held(&SL_EARLIER) = None;
        let old = held(&PRESENTING).take();
        drop(old);
        GENERATED_EACH.store(0, Relaxed);
        RUNNING.store(0, Relaxed);
    }

    /// Install a real presenting side without starting the pacer, so only
    /// the thread dropping it can own PRESENTING when the probe runs.
    pub(crate) fn hold(host: &Host, chain: &IDXGISwapChain3, window: ([u32; 2], DXGI_FORMAT)) {
        struct CheckUnlocked;
        impl Drop for CheckUnlocked {
            fn drop(&mut self) {
                assert!(PRESENTING.try_lock().is_ok_and(|slot| slot.is_none()), "drop outside PRESENTING");
            }
        }
        let mut p = Presenting::new(host, chain, window).expect("frame-generation fence and event");
        p.retire(Box::new(CheckUnlocked));
        let mut slot = held(&PRESENTING);
        assert!(slot.is_none());
        *slot = Some(p);
        GENERATED_EACH.store(1, Relaxed);
        RUNNING.store(Generator::Mvfg.index() as u32 + 1, Relaxed);
    }

    /// Only this test can signal the fence. A timed-out retirement must
    /// keep the old resources and settings until it does so.
    pub(crate) fn check_timeout() {
        let fence = {
            let mut slot = held(&PRESENTING);
            let p = slot.as_mut().expect("installed presenting side");
            p.sent = 1;
            p.fence.clone()
        };
        assert!(before_swap_chain_recreate(|| panic!("proxy disabled before drain")).is_none());
        assert!(held(&PRESENTING).is_some());
        assert_eq!(generated_each(), 1);
        assert_eq!(running(), Some(Generator::Mvfg));
        // SAFETY: this test owns the only producer of the live fence.
        unsafe { fence.Signal(1) }.expect("release simulated submission");
    }

    /// Exercise the same generator and count on the next title present.
    pub(crate) fn reattach(host: &Host, chain: &IDXGISwapChain3, window: ([u32; 2], DXGI_FORMAT)) {
        assert!(held(&PRESENTING).is_none());
        assert_eq!(generated_each(), 0);
        assert_eq!(running(), None);
        let slot = switch(host, chain, window, (Generator::Mvfg, 1)).expect("frame generation enabled");
        assert_eq!(generated_each(), 1);
        let p = slot.as_ref().expect("presenting side rebuilt");
        assert_eq!(&p.swap_chain, chain);
        assert_eq!(p.window, window);
    }
}

/// Whether the steps between shown pictures start when the card has made
/// the first generated one (`LARP_FG_PACE_MADE`, on unless an off word turns
/// it off) or at the title's present, as before.
fn pace_from_made() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| pace_from_made_value(std::env::var_os("LARP_FG_PACE_MADE").as_deref()))
}

/// [`pace_from_made`] of a value already read.
fn pace_from_made_value(value: Option<&std::ffi::OsStr>) -> bool {
    larp_core::switch::asked_in("LARP_FG_PACE_MADE", value).unwrap_or(true)
}

#[cfg(test)]
#[test]
fn pacing_from_the_made_picture_is_on_until_an_off_word_turns_it_off() {
    let on = |value: Option<&str>| pace_from_made_value(value.map(std::ffi::OsStr::new));
    assert!(on(None), "unset");
    assert!(on(Some("")), "empty keeps the default");
    assert!(on(Some("sometimes")), "no switch word keeps the default");
    assert!(on(Some("1")));
    for off in ["0", "0 ", "off", "False", "no", "\"0\""] {
        assert!(!on(Some(off)), "{off:?} turns it off");
    }
}

/// Whole-millisecond timeout for the event-driven pacer wait, capped at 250 ms.
/// Returns `None` for sub-millisecond remainders (< 1 ms) so we never force a
/// >= 1 ms blocking kernel wait that overshoots the quarter-frame deadline.
fn pacer_wait_ms(remaining: Duration) -> Option<u32> {
    let ms = remaining.as_millis();
    if ms == 0 {
        None
    } else {
        Some(ms.min(250) as u32)
    }
}

/// [`Presenting::let_go_of_anchor`] on its parts: the picture an `anchor`
/// waits for is counted once, as shown `now`; none without an anchor.
fn let_go_of(anchor: &mut Option<Anchor>, meter: &mut ShownMeter, now: Instant) {
    if anchor.take().is_some() {
        meter.shown(Shown::Generated(0), 0, now);
    }
}

/// How [`pacer`] waits, `took` into a wait for the first generated picture
/// capped at `most`.
#[derive(Debug, PartialEq, Eq)]
enum AnchorWait {
    /// On the fence's event `fence` and the wake event `wake`, at most `ms`
    /// milliseconds (on the condvar if the fence cannot be armed).
    Event {
        ms: u32,
        fence: HANDLE,
        wake: HANDLE,
    },
    /// On the fence by polling, until `most` (under a millisecond is left),
    /// and on the wake event `wake`.
    Spin { wake: HANDLE },
    /// On the condvar ([`anchor_poll`]; Windows rounds its timeout up to a
    /// whole millisecond).
    Poll,
}

/// [`AnchorWait`] for a wait `took` into its cap `most`: on the `events`
/// (the fence's and the wake event, where both were made) while the cap is
/// ahead and the midframe pacer times no completions (`observing`), polling
/// the fence for a last fraction of a millisecond, and on the condvar
/// otherwise.
fn anchor_wait(
    took: Duration,
    most: Duration,
    observing: bool,
    events: Option<(HANDLE, HANDLE)>,
) -> AnchorWait {
    let Some((fence, wake)) = events.filter(|_| took < most && !observing) else {
        return AnchorWait::Poll;
    };
    match pacer_wait_ms(most - took) {
        Some(ms) => AnchorWait::Event { ms, fence, wake },
        None => AnchorWait::Spin { wake },
    }
}

/// How long [`pacer`] sleeps before it looks at the first generated picture
/// again when no fence event can wake it: the time left under `most`, at
/// most half a millisecond, and half a millisecond once `most` has passed
/// (a wait armed for the midframe pacer goes on past it).
fn anchor_poll(most: Duration, took: Duration) -> Duration {
    let half_ms = Duration::from_micros(500);
    match most.checked_sub(took) {
        Some(left) if !left.is_zero() => left.min(half_ms),
        _ => half_ms,
    }
}

/// Clamps a measured title frame step before smoothing into `Presenting::interval`.
fn clamp_step(step: Duration) -> Duration {
    step.clamp(Duration::from_millis(4), Duration::from_millis(160))
}

/// Maximum fence-wait / schedule-shift budget for `pacer()`'s anchor.
///
/// `present()` queues `Shown::Kept` at `interval * each / (each + 1)` after the
/// title's present, and `pacer()` adds the anchor shift to every waiting entry.
/// Capping the shift at `interval / (each + 1)` minus a small margin keeps
/// `Kept` strictly ahead of the next title present at 2x, 3x, and 4x.
fn anchor_wait_cap(interval: Duration, each: u32) -> Duration {
    let slot = interval / (each.max(1) + 1);
    let margin = Duration::from_millis(1).min(slot / 4);
    slot.saturating_sub(margin)
}

/// Safety fallback deadline for midframe-paced `Kept(N)` once `Gen(N)` completes
/// on the GPU at `since + took` (`took >= step / 2`).
///
/// While GPU-bound, `graphics_submitted()` normally injects `Kept(N)` earlier at
/// the 50% command-list mark of frame N+1. If the CPU stalls before reaching that
/// mark, holding `Kept(N)` past `Gen_completed + step` (`since + took + step`)
/// cannot improve pacing and only leaves the GPU idle until the stall clears.
fn midframe_safety_deadline(since: Instant, took: Duration, step: Duration) -> Instant {
    since + took + step
}

/// With the midframe target armed, where the pictures that wait go once the
/// first generated one is made, `took` after the title's present and
/// `queued` after it was sent ([`queue_time`]). True: a shallow queue, and
/// the caller disarms the target.
fn armed_deadlines(
    waiting: &mut VecDeque<(Instant, Shown)>,
    since: Instant,
    took: Duration,
    queued: Duration,
    step: Duration,
) -> bool {
    if queued < step / 2 {
        // Shallow GPU queue (CPU-bound / capped / menu): let the CPU timer pace it.
        for (at, _) in waiting.iter_mut() {
            *at += took;
        }
        true
    } else {
        // Deep GPU queue (GPU-bound): keep midframe injection armed so
        // `graphics_submitted` inserts `Kept` at the 50% GPU-work mark;
        // bound the fallback timer to `Gen_completed + step` so a CPU
        // hitch before the 50% mark never leaves the GPU sitting idle.
        let safety = midframe_safety_deadline(since, took, step);
        for (at, _) in waiting.iter_mut() {
            *at = safety;
        }
        false
    }
}

/// What frame generation showed ([`Presenting::show`]), for a line every 5 s (release builds
/// too): how even the pictures reach the screen with frame generation on, which the title's
/// present times (the host's line) do not say. Kept in [`Presenting`], under the lock both
/// showing paths already hold: no lock of its own.
struct ShownMeter {
    since: Instant,
    last: Option<Instant>,
    /// Microseconds from the picture shown before, ending on a generated picture / on the
    /// title's own. Kept apart: short steps into one kind and long into the other are the
    /// uneven pacing players see (#1479, #607), which one list of all steps hides.
    into_generated: Vec<u32>,
    into_kept: Vec<u32>,
    skipped: u64,
    /// Microseconds from the title's present until the card had made the first generated
    /// picture ([`pacer`]'s anchor), and how many waits for it ended at the cap instead.
    made_after: Vec<u32>,
    capped: u32,
    /// With the card's time summed (`LARP_CARD_TIMES`): where each picture
    /// put into the window ended on the card's clock, and whether it was a
    /// generated one ([`Presenting::land`]). The steps between them are how
    /// evenly the pictures reached the window on the card, which the times
    /// on our side above guess at only (a wait at the cap counts its
    /// picture as shown at the cap).
    on_card: Vec<(u64, bool)>,
}

impl ShownMeter {
    const EVERY: Duration = Duration::from_secs(5);

    fn new() -> Self {
        ShownMeter {
            since: Instant::now(),
            last: None,
            into_generated: Vec::new(),
            into_kept: Vec::new(),
            skipped: 0,
            made_after: Vec::new(),
            capped: 0,
            on_card: Vec::new(),
        }
    }

    /// The list that put `shown` into the window ended at `end` on the
    /// card's clock (the graphics queue's).
    fn on_card(&mut self, shown: Shown, end: u64) {
        self.on_card.push((end, matches!(shown, Shown::Generated(_))));
    }

    /// The steps between the pictures put into the window, on the card's
    /// clock at `hz`: their median, 95th percentile, median into a generated
    /// one and into the title's, and how many were under a quarter of the
    /// average step (two pictures reaching the window almost together; the
    /// median would hide them when every other step is one). None with fewer
    /// than two.
    fn on_card_summary(&mut self, hz: u64) -> Option<String> {
        if self.on_card.len() < 2 || hz == 0 {
            return None;
        }
        let us = |ticks: u64| (u128::from(ticks) * 1_000_000 / u128::from(hz)).min(u128::from(u32::MAX)) as u32;
        let (mut all, mut into_gen, mut into_kept) = (Vec::new(), Vec::new(), Vec::new());
        for pair in self.on_card.windows(2) {
            let ((before, _), (end, generated)) = (pair[0], pair[1]);
            let step = us(end.saturating_sub(before));
            all.push(step);
            if generated { into_gen.push(step) } else { into_kept.push(step) }
        }
        let average = all.iter().map(|&u| f64::from(u)).sum::<f64>() / all.len() as f64;
        let short = all.iter().filter(|&&u| f64::from(u) < average / 4.0).count();
        let median = percentile(&mut all, 0.5);
        Some(format!(
            "; on the card's clock, {} pictures into the window: between them median {median:.1} ms, 95th percentile {:.1}, \
             median into a generated one {:.1} ms, into the title's {:.1} ms, {short} of {} steps under a quarter of the average",
            self.on_card.len(),
            percentile(&mut all, 0.95),
            percentile(&mut into_gen, 0.5),
            percentile(&mut into_kept, 0.5),
            all.len()
        ))
    }

    /// [`pacer`]'s wait for the first generated picture, from the title's present at `since`,
    /// ended after `took`: made, or at the cap. That picture's Present call was made at the
    /// title's present, but it can reach the screen only once made: it is counted as shown
    /// then (at the cap, when the wait gave up), not at its call. Taken at its call instead,
    /// it looks shown right after the title's picture before it, and the title's picture
    /// long after it, however evenly the screen shows them.
    fn anchored(&mut self, made: bool, since: Instant, took: Duration) {
        if made {
            self.made_after.push(took.as_micros().min(u128::from(u32::MAX)) as u32);
        } else {
            self.capped += 1;
        }
        self.shown(Shown::Generated(0), 0, since + took);
    }

    /// One picture shown at `now`, after `skipped` that were late and left out.
    fn shown(&mut self, shown: Shown, skipped: u64, now: Instant) {
        self.skipped += skipped;
        if let Some(before) = self.last.replace(now) {
            // A made time can fall before a late picture counted at its call: no panic, 0.
            let us = now.saturating_duration_since(before).as_micros().min(u128::from(u32::MAX)) as u32;
            match shown {
                Shown::Generated(_) => self.into_generated.push(us),
                Shown::Kept => self.into_kept.push(us),
            }
        }
        if now.duration_since(self.since) >= Self::EVERY {
            if let Some(line) = self.summary(now.duration_since(self.since)) {
                tracing::info!("{line}");
            }
            self.since = now;
            self.into_generated.clear();
            self.into_kept.clear();
            self.skipped = 0;
            self.made_after.clear();
            self.capped = 0;
            // The last one is the first step's start in the next line.
            let last = self.on_card.last().copied();
            self.on_card.clear();
            self.on_card.extend(last);
        }
    }

    /// The line for what was counted over `over`; none when nothing generated was shown.
    fn summary(&mut self, over: Duration) -> Option<String> {
        if self.into_generated.is_empty() {
            return None;
        }
        let (g, k) = (self.into_generated.len(), self.into_kept.len());
        let shown = (g + k) as f64 / over.as_secs_f64().max(1e-3);
        let gen_median = percentile(&mut self.into_generated, 0.5);
        let kept_median = percentile(&mut self.into_kept, 0.5);
        let mut all: Vec<u32> = self.into_generated.iter().chain(&self.into_kept).copied().collect();
        let (median, p95, p99, longest) =
            (percentile(&mut all, 0.5), percentile(&mut all, 0.95), percentile(&mut all, 0.99), percentile(&mut all, 1.0));
        let waits = self.made_after.len() as u32 + self.capped;
        let made = if waits == 0 {
            String::new()
        } else if self.made_after.is_empty() {
            // No wait completed within the cap, so there is no completion to
            // median: reporting the empty percentile's 0 would read as the
            // fastest window instead of the most capped one.
            format!(
                "; no first generated picture was made within the cap: {} of {waits} waits for it ended at the cap, \
                 so there is no completion median",
                self.capped
            )
        } else {
            format!(
                "; the first generated picture made {:.1} ms after the title's present (median of {} completed waits), {} of {waits} waits for it \
                 ended at the cap",
                percentile(&mut self.made_after, 0.5),
                self.made_after.len(),
                self.capped
            )
        };
        let hz = crate::host::host_if_initialized()
            .and_then(|h| h.queue_clock(crate::queues::GRAPHICS))
            .map_or(0, |(_, hz)| hz);
        let card = self.on_card_summary(hz).unwrap_or_default();
        Some(format!(
            "frame generation shown: {shown:.1} pictures/s ({g} generated, {k} the title's, {} late and left out); \
             between shown pictures median {median:.1} ms, 95th percentile {p95:.1}, 99th {p99:.1}, longest {longest:.1}; \
             median into a generated one {gen_median:.1} ms, into the title's {kept_median:.1} ms{made}{card}",
            self.skipped
        ))
    }
}

/// The `share` (0..=1) percentile of `v` in ms, in O(n) (`select_nth_unstable`, no sort);
/// reorders `v`. 0 for none.
fn percentile(v: &mut [u32], share: f64) -> f64 {
    if v.is_empty() {
        return 0.0;
    }
    let at = ((v.len() - 1) as f64 * share.clamp(0.0, 1.0)).round() as usize;
    f64::from(*v.select_nth_unstable(at).1) / 1e3
}

#[cfg(test)]
#[test]
fn the_card_clock_steps_tell_even_pictures_from_pairs() {
    // 1 MHz card clock: ticks are microseconds.
    let even = |meter: &mut ShownMeter| {
        for i in 0..8u64 {
            meter.on_card(if i % 2 == 0 { Shown::Generated(0) } else { Shown::Kept }, i * 16_000);
        }
    };
    let mut meter = ShownMeter::new();
    even(&mut meter);
    let line = meter.on_card_summary(1_000_000).unwrap();
    assert!(line.contains("median 16.0 ms"), "{line}");
    assert!(line.contains("0 of 7 steps under a quarter of the average"), "{line}");

    // The title's picture 2 ms after the generated one, then 30 ms to the next.
    let mut meter = ShownMeter::new();
    let mut t = 0;
    for i in 0..8u64 {
        let (shown, step) = if i % 2 == 0 { (Shown::Generated(0), 2_000) } else { (Shown::Kept, 30_000) };
        meter.on_card(shown, t);
        t += step;
    }
    let line = meter.on_card_summary(1_000_000).unwrap();
    assert!(line.contains("median into a generated one 30.0 ms, into the title's 2.0 ms"), "{line}");
    assert!(line.contains("4 of 7 steps under a quarter of the average"), "{line}");

    // Fewer than two pictures, or no clock: nothing to say.
    let mut meter = ShownMeter::new();
    meter.on_card(Shown::Kept, 5);
    assert!(meter.on_card_summary(1_000_000).is_none());
    assert!(meter.on_card_summary(0).is_none());
}

#[cfg(test)]
#[test]
fn a_picture_let_go_of_is_counted_once() {
    let t = Instant::now();
    let mut meter = ShownMeter::new();
    meter.shown(Shown::Kept, 0, t);
    let mut anchor = Some(Anchor { value: 1, since: t, sent: t });
    let_go_of(&mut anchor, &mut meter, t + Duration::from_millis(5));
    assert_eq!((anchor, meter.into_generated.len()), (None, 1));
    // No anchor: nothing to count.
    let_go_of(&mut anchor, &mut meter, t + Duration::from_millis(9));
    assert_eq!(meter.into_generated.len(), 1);
}

#[cfg(test)]
#[test]
fn the_anchor_wait_is_on_the_events_only_while_the_cap_is_ahead_and_nothing_is_timed() {
    let ms = Duration::from_millis;
    let us = Duration::from_micros;
    let (fence, wake) = (HANDLE(1 as *mut c_void), HANDLE(2 as *mut c_void));
    let events = Some((fence, wake));
    assert_eq!(
        anchor_wait(ms(1), ms(10), false, events),
        AnchorWait::Event { ms: 9, fence, wake }
    );
    assert_eq!(
        anchor_wait(us(9_500), ms(10), false, events),
        AnchorWait::Spin { wake }
    );
    // Past the cap (a midframe-armed wait), while the midframe pacer times
    // completions, or without events: the condvar.
    assert_eq!(anchor_wait(ms(10), ms(10), false, events), AnchorWait::Poll);
    assert_eq!(anchor_wait(ms(12), ms(10), false, events), AnchorWait::Poll);
    assert_eq!(anchor_wait(ms(1), ms(10), true, events), AnchorWait::Poll);
    assert_eq!(anchor_wait(ms(1), ms(10), false, None), AnchorWait::Poll);
}

#[cfg(test)]
#[test]
fn the_anchor_poll_never_underflows_or_spins() {
    let ms = Duration::from_millis;
    let us = Duration::from_micros;
    assert_eq!(anchor_poll(ms(10), ms(1)), us(500));
    assert_eq!(anchor_poll(ms(10), us(9_800)), us(200));
    // At and past the cap (a midframe-armed wait): a real sleep, no panic.
    assert_eq!(anchor_poll(ms(10), ms(10)), us(500));
    assert_eq!(anchor_poll(ms(10), ms(12)), us(500));
}

#[cfg(test)]
#[test]
fn shown_meter_tells_uneven_pacing_from_even() {
    let t = Instant::now();
    let ms = |n: u64| Duration::from_millis(n);
    // Even 2x at 40 fps shown: 12.5 ms each way.
    let mut even = ShownMeter::new();
    even.since = t;
    let mut at = t;
    for i in 0..40 {
        at += Duration::from_micros(12_500);
        even.shown(if i % 2 == 0 { Shown::Generated(0) } else { Shown::Kept }, 0, at);
    }
    let line = even.summary(ms(500)).unwrap();
    assert!(line.contains("median into a generated one 12.5 ms, into the title's 12.5 ms"), "{line}");
    // The #1479 pattern: the generated picture 2 ms after the title's, then 23 ms to the next.
    let mut uneven = ShownMeter::new();
    uneven.since = t;
    let mut at = t;
    for _ in 0..20 {
        at += ms(23);
        uneven.shown(Shown::Kept, 0, at);
        at += ms(2);
        uneven.shown(Shown::Generated(0), 0, at);
    }
    let line = uneven.summary(ms(500)).unwrap();
    assert!(line.contains("median into a generated one 2.0 ms, into the title's 23.0 ms"), "{line}");
    // What this machine showed (FSR 2x, title frames 30 ms apart): the generated picture's
    // Present call right at the title's present, 1 ms after the title's picture before it, but
    // made 14 ms later. Counted when made, the steps are 15 and 15 ms, not 1 and 29.
    let mut made = ShownMeter::new();
    made.since = t;
    let mut present = t;
    for _ in 0..20 {
        made.anchored(true, present, ms(14));
        made.shown(Shown::Kept, 0, present + ms(29));
        present += ms(30);
    }
    let line = made.summary(ms(600)).unwrap();
    assert!(line.contains("median into a generated one 15.0 ms, into the title's 15.0 ms"), "{line}");
    assert!(line.contains("made 14.0 ms after the title's present (median of 20 completed waits), 0 of 20 waits"), "{line}");
    // Every wait ended at the cap: no completed wait behind a median, so the
    // line says there is none instead of reporting 0.0 ms for it.
    let mut all_capped = ShownMeter::new();
    all_capped.since = t;
    let mut at = t;
    all_capped.shown(Shown::Kept, 0, at);
    for _ in 0..2 {
        all_capped.anchored(false, at, ms(24));
        at += ms(50);
        all_capped.shown(Shown::Kept, 0, at);
    }
    let line = all_capped.summary(ms(100)).unwrap();
    assert!(line.contains("no completion median"), "{line}");
    assert!(line.contains("2 of 2 waits for it ended at the cap"), "{line}");
    assert!(!line.contains("made 0.0 ms"), "{line}");
    // One completion behind the median, one wait at the cap: the line names both counts.
    let mut mixed = ShownMeter::new();
    mixed.since = t;
    mixed.shown(Shown::Kept, 0, t);
    mixed.anchored(true, t, ms(14));
    mixed.anchored(false, t + ms(50), ms(24));
    mixed.shown(Shown::Kept, 0, t + ms(100));
    let line = mixed.summary(ms(100)).unwrap();
    assert!(line.contains("made 14.0 ms after the title's present (median of 1 completed waits), 1 of 2 waits"), "{line}");
    // Nothing generated: no line.
    let mut off = ShownMeter::new();
    off.shown(Shown::Kept, 0, t + ms(16));
    off.shown(Shown::Kept, 0, t + ms(33));
    assert!(off.summary(ms(33)).is_none());
    // Percentiles without sorting.
    let mut v = vec![5000, 1000, 3000, 2000, 4000];
    assert_eq!(percentile(&mut v, 0.0), 1.0);
    assert_eq!(percentile(&mut v, 0.5), 3.0);
    assert_eq!(percentile(&mut v, 1.0), 5.0);
}

/// A deep GPU queue can keep the midframe pacer waiting past the ordinary
/// cap. Give it at least four title frames and 250 ms to observe completion,
/// then let the existing safety timer schedule the kept picture.
fn anchor_wait_limit(interval: Duration, most: Duration, mid_armed: bool) -> Duration {
    if mid_armed {
        interval.saturating_mul(4).max(most).max(Duration::from_millis(250))
    } else {
        most
    }
}

/// The thread that shows the pictures that wait, each at its time.
fn pacer() {
    crate::host::frame_thread();
    let Some(host) = crate::host::host() else { return };
    // SAFETY: per-thread auto-reset event for fence completion waits.
    let fence_event = unsafe { CreateEventW(None, false, false, None) }.ok();
    let wake_event = pacer_wake_event();
    let mut presenting = held(&PRESENTING);
    loop {
        if let Some(p) = presenting.as_mut() {
            p.land();
            if midframe_on(host) {
                let step = p.interval / (generated_each().max(1) + 1);
                p.mid.drain_completed(&p.fence, step);
            }
        }
        // The first generated picture not yet made: once the card has made
        // it, the pictures that wait move by the time that took, so that
        // each follows the one before by a whole step. Waits via GPU fence
        // completion event (falling back to 500 us wait only if unavailable);
        // without an armed midframe target, wait and shift by at most `anchor_wait_cap`
        // (`interval / (each + 1) - margin`), so the title's own picture
        // (`Kept`, queued at `interval * each / (each + 1)`) always stays
        // strictly ahead of its next present across 2x, 3x, and 4x.
        // From 4x up, `anchor_deadlines` keeps `Kept` at its own time
        // and fits the generated pictures before it.
        if let Some(p) = presenting.as_mut()
            && let Some(anchor) = p.anchor
        {
            let Anchor { value, since, .. } = anchor;
            // SAFETY: our fence.
            let made = fence_reached(unsafe { p.fence.GetCompletedValue() }, value);
            let took = since.elapsed();
            // The queue's depth, from when the picture was sent; `took`,
            // from the title's present, moves the pictures' times.
            let queued = queue_time(took, &anchor);
            let each = (p.waiting.len() as u32).max(generated_each()).max(1);
            let most = anchor_wait_cap(p.interval, each);
            let mid_armed = midframe_on(host) && midframe_state().is_armed();
            let wait_limit = anchor_wait_limit(p.interval, most, mid_armed);
            if made || took >= wait_limit {
                p.anchor = None;
                p.meter.anchored(made, since, took);
                let step = p.interval / (each + 1);
                if midframe_on(host) && each == 1 {
                    p.mid.note_queue_depth(queued, step);
                }
                if mid_armed {
                    if !made {
                        tracing::warn!(
                            fence = value,
                            waited = ?took,
                            "frame generation: timed out waiting for the first generated picture",
                        );
                    }
                    if armed_deadlines(&mut p.waiting, since, took, queued, step) {
                        disarm_midframe_injection();
                    }
                } else {
                    anchor_deadlines(&mut p.waiting, since, took.min(most));
                }
            } else {
                // Not on the events while the midframe pacer times completions
                // it observes (`Midframe::drain_completed`, at the top of this
                // loop): it looks at every condvar timeout then.
                let observing = midframe_on(host) && !p.mid.observe.is_empty();
                match anchor_wait(took, most, observing, fence_event.zip(wake_event)) {
                    AnchorWait::Event {
                        ms: wait_ms,
                        fence: fe,
                        wake: we,
                    } => {
                        let fence = p.fence.clone();
                        // SAFETY: live fence and event handles; reset any stale signal and drop lock before blocking.
                        let armed = unsafe {
                            let _ = ResetEvent(fe);
                            fence.SetEventOnCompletion(value, fe)
                        }
                        .is_ok();
                        if armed {
                            drop(presenting);
                            let handles = [fe, we];
                            // SAFETY: valid event handles with finite wait.
                            unsafe { WaitForMultipleObjects(&handles, false, wait_ms) };
                            presenting = held(&PRESENTING);
                        } else {
                            presenting = WAITING
                                .wait_timeout(presenting, anchor_poll(most, took))
                                .unwrap_or_else(|e| e.into_inner())
                                .0;
                        }
                    }
                    AnchorWait::Spin { wake: we } => {
                        // Sub-millisecond remainder (< 1 ms): avoid forcing a >= 1 ms blocking wait
                        // past `most`; poll with a zero-timeout wake check + bounded cooperative yield.
                        let fence = p.fence.clone();
                        let deadline = since + most;
                        drop(presenting);
                        while Instant::now() < deadline {
                            // SAFETY: our fence and live wake event handle; 0 ms timeout never blocks.
                            if unsafe { fence.GetCompletedValue() } >= value
                                || unsafe { WaitForSingleObject(we, 0) } == WAIT_OBJECT_0
                            {
                                break;
                            }
                            std::thread::yield_now();
                        }
                        presenting = held(&PRESENTING);
                    }
                    AnchorWait::Poll => {
                        presenting = WAITING
                            .wait_timeout(presenting, anchor_poll(most, took))
                            .unwrap_or_else(|e| e.into_inner())
                            .0;
                    }
                }
                continue;
            }
        }
        let due = presenting.as_ref().and_then(|p| p.waiting.front().map(|(at, _)| *at));
        let observing = midframe_on(host) && presenting.as_ref().is_some_and(|p| !p.mid.observe.is_empty());
        presenting = match due {
            None if observing => WAITING
                .wait_timeout(presenting, Duration::from_micros(500))
                .unwrap_or_else(|e| e.into_inner())
                .0,
            None => WAITING.wait(presenting).unwrap_or_else(|e| e.into_inner()),
            Some(at) => {
                let now = Instant::now();
                if at > now {
                    let wait = if observing {
                        (at - now).min(Duration::from_micros(500))
                    } else {
                        at - now
                    };
                    WAITING.wait_timeout(presenting, wait).unwrap_or_else(|e| e.into_inner()).0
                } else {
                    if let Some(p) = presenting.as_mut()
                        && let Some((shown, skipped)) = take_due(&mut p.waiting, now)
                    {
                        if skipped != 0 { DROPPED.fetch_add(skipped, Relaxed); }
                        let _zone = larp_tracy::zone!("frame generation: show a waiting picture");
                        let before = p.sent;
                        p.meter.skipped += skipped;
                        p.show(host, shown, None);
                        if midframe_on(host) {
                            disarm_midframe_injection();
                            if p.sent > before && generated_each() == 1 && matches!(shown, Shown::Kept) {
                                p.mid.push_observe(p.sent, Instant::now(), false, false);
                            }
                        }
                    }
                    presenting
                }
            }
        };
    }
}

/// Logs a 10 s FSR frame-generation heartbeat without clearing `diagnostics` counters.
fn log_fsr_status(proxy: bool, over_planes: usize, ui_separate: bool, swap_chain: &IDXGISwapChain3) {
    // `(at, proxy, title, generated, presented, dxgi_presents, late, dropped, no_inputs, no_camera, failed)`.
    static LAST: Mutex<Option<(Instant, bool, [u64; 8], Option<u32>)>> = Mutex::new(None);
    let mut slot = held(&LAST);
    let now = Instant::now();
    if slot.as_ref().is_some_and(|s| s.1 == proxy && now.duration_since(s.0) < Duration::from_secs(10)) {
        return;
    }
    let idx = Generator::Fsr.index();
    let (proxy_gen, proxy_fail) = crate::fsrfg::proxy_stats();
    let cur = [
        TITLE_FRAMES.load(Relaxed),
        if proxy { proxy_gen } else { GENERATED[idx].load(Relaxed) },
        PRESENTED.load(Relaxed),
        LATE.load(Relaxed),
        DROPPED.load(Relaxed),
        NO_INPUTS.load(Relaxed),
        NO_CAMERA.load(Relaxed),
        FAILED[idx].load(Relaxed).saturating_add(proxy_fail),
    ];
    // SAFETY: live swap chain under the presenter lock.
    let dxgi = unsafe { swap_chain.GetLastPresentCount() }.ok();
    if let Some((t0, was_proxy, prev, prev_dxgi)) = slot.replace((now, proxy, cur, dxgi))
        && was_proxy == proxy
    {
        let secs = now.duration_since(t0).as_secs_f64();
        if secs <= 0.5 {
            return;
        }
        let d = |i: usize| cur[i].saturating_sub(prev[i]);
        let pres_d = match (proxy, dxgi, prev_dxgi) {
            (true, Some(c), Some(p)) if c.wrapping_sub(p) <= i32::MAX as u32 => u64::from(c.wrapping_sub(p)),
            _ => d(2),
        };
        tracing::info!(
            mode = if proxy { "proxy" } else { "pacer" }, over_planes, ui_separate,
            title_fps = format_args!("{:.1}", d(0) as f64 / secs),
            generated_fps = format_args!("{:.1}", d(1) as f64 / secs),
            presented_fps = format_args!("{:.1}", pres_d as f64 / secs),
            late = d(3), dropped = d(4), no_inputs = d(5), no_camera = d(6), failed = d(7),
            "FSR frame generation: running"
        );
    }
}

/// The report's line (diagnostics builds): what was counted since the last;
/// none for a stretch it was off all through.
#[cfg(feature = "diagnostics")]
pub(crate) fn report(frames: f64) {
    static LAST: Mutex<Option<Instant>> = Mutex::new(None);
    let seconds = held(&LAST).replace(Instant::now()).map_or(0.0, |last| last.elapsed().as_secs_f64());
    if generated_each() == 0 && TITLE_FRAMES.load(Relaxed) == 0 {
        return;
    }
    let take = |v: &AtomicU64| v.swap(0, Relaxed) as f64;
    let per_second = |v: f64| if seconds > 0.0 { v / seconds } else { 0.0 };
    let [dlss, fsr, mvfg, ditto] = Generator::ALL.map(|g| g.index());
    for (name, index) in [("MVFG", mvfg), ("DittoSR", ditto)] {
        tracing::debug!(
            "  frame generation by {name}: per second {:.1} frames generated; per frame of the title {:.2} failed; \
             since the start {} contexts made",
            per_second(take(&GENERATED[index])),
            take(&FAILED[index]) / frames,
            FEATURES[index].load(Relaxed),
        );
    }
    let (presented, title) = (take(&PRESENTED), take(&TITLE_FRAMES));
    tracing::debug!(
        "  frame generation {}: per second {:.1} frames generated by DLSS and {:.1} by FSR, {:.1} presented by \
         it, {:.1} of the title's frames; per frame of the title {:.2} input copies, {:.2} presented as they are \
         for no submitted dispatch, {:.2} for no camera, {:.2} read back at once, {:.2} failed with DLSS and \
         {:.2} with FSR (generation, feature or list), {:.2} resets, {:.2} of its own pictures shown late (the \
         next frame was there), {:.2} generated pictures let go; {} inputs of lists never submitted, {} left \
         without a free set of input copies, {} with too many lists waiting for frame generation; since the \
         start {} DLSS features and {} FSR contexts made, {} input copy pairs",
        match (running(), generated_each()) {
            (Some(generator), n) if n != 0 => format!("{} {}x", generator.name(), n + 1),
            _ => "off".to_owned(),
        },
        per_second(take(&GENERATED[dlss])),
        per_second(take(&GENERATED[fsr])),
        per_second(presented),
        per_second(title),
        take(&COPIED) / frames,
        take(&NO_INPUTS) / frames,
        take(&NO_CAMERA) / frames,
        take(&STEPPED_ASIDE) / frames,
        take(&FAILED[dlss]) / frames,
        take(&FAILED[fsr]) / frames,
        take(&RESETS) / frames,
        take(&LATE) / frames,
        take(&DROPPED) / frames,
        UNSUBMITTED.swap(0, Relaxed),
        NO_COPY_SET.swap(0, Relaxed),
        WAITS_FULL.swap(0, Relaxed),
        FEATURES[dlss].load(Relaxed),
        FEATURES[fsr].load(Relaxed),
        COPIES_MADE.load(Relaxed),
    );
}


/// The frames asked to be generated to each of the title's (0 off, up to
/// five), as asked, whether or not a generator can make them: Streamline's
/// frame generation (`crate::slfg`) says itself what the card gives, and
/// the swap chain's back buffers count frame generation that is asked for.
pub(crate) fn asked_count() -> u32 {
    asked()
}

/// A frame's inputs for Streamline's frame generation: the copies of its
/// depth and motion vectors and what its constants are made of.
pub(crate) struct ForStreamline {
    pub depth: ID3D12Resource,
    pub vectors: ID3D12Resource,
    pub render: [u32; 2],
    pub vectors_size: [u32; 2],
    projection: StreamlineProjection,
    /// The title's camera of the frame and of the frame before it, when the
    /// viewport record is the camera of the dispatch (#3838).
    camera: Option<StreamlineCamera>,
    jitter: [f32; 2],
    vectors_scale: [f32; 2],
    reset: bool,
    depth_inverted: bool,
    vectors_jittered: bool,
    /// Held until a later present (the copies the tags name).
    pub keep: Box<dyn std::any::Any + Send>,
}

/// The title's camera of a frame given to Streamline, and of the frame given
/// before it (`None`: none was, or that one had no camera).
#[derive(Clone, Copy)]
struct StreamlineCamera {
    view: View,
    earlier: Option<View>,
}

/// The camera of the last frame given to Streamline: `None` when the present
/// before had no usable frame, `Some(None)` when its frame had no camera.
static SL_EARLIER: Mutex<Option<Option<View>>> = Mutex::new(None);

/// `LARP_SLFG_NO_CAMERA=1`: Streamline's frame generation is given identity
/// clip-to-clip transforms and a camera at the origin, as from #590 to
/// v1.3.0-rc.1, whatever the title's camera is.
fn streamline_without_camera() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = larp_core::switch::on("LARP_SLFG_NO_CAMERA");
        if on {
            tracing::info!("Streamline: the title's camera is not given to frame generation (LARP_SLFG_NO_CAMERA)");
        }
        on
    })
}

/// The camera to give Streamline for a frame whose view is `now`, after a
/// frame whose camera was `previous` (see [`SL_EARLIER`]); and whether the
/// history must start anew: the first frame, or a change between the title's
/// camera and none.
fn streamline_camera(previous: Option<Option<View>>, now: Option<View>) -> (Option<StreamlineCamera>, bool) {
    let anew = previous.map(|earlier| earlier.is_some()) != Some(now.is_some());
    (now.map(|view| StreamlineCamera { view, earlier: previous.flatten() }), anew)
}

/// The camera part of Streamline's constants: the projection and its
/// inverse, the two clip-to-clip transforms, the camera in the world, and
/// near, far, field of view and aspect.
struct StreamlineCameraConstants {
    to_clip: [[f32; 4]; 4],
    from_clip: [[f32; 4]; 4],
    clip_to_prev_clip: [[f32; 4]; 4],
    prev_clip_to_clip: [[f32; 4]; 4],
    /// Right, up, forward and position.
    axes: [[f32; 3]; 4],
    near: f32,
    far: f32,
    fov: f32,
    aspect: f32,
}

const IDENTITY: [[f32; 4]; 4] = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]];

impl StreamlineCameraConstants {
    /// With the title's camera: its projection and place in the world, and
    /// the transforms between its clip space and the earlier frame's, as
    /// larp's own DLSS frame generation gives NGX (`evaluate`). The title's
    /// vectors include the camera's motion; DLSS-G still reprojects depth
    /// with these, and with identities here every moving camera made what
    /// stands still on screen (a driven car) flicker (#3838). Without a
    /// camera, or without an earlier one: the dispatch's projection and
    /// identities.
    fn of(camera: Option<&StreamlineCamera>, projection: &StreamlineProjection) -> Self {
        let fallback = Self {
            to_clip: projection.to_clip,
            from_clip: projection.from_clip,
            clip_to_prev_clip: IDENTITY,
            prev_clip_to_clip: IDENTITY,
            axes: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, 0.0]],
            near: projection.near,
            far: projection.far,
            fov: projection.fov,
            aspect: projection.aspect,
        };
        let Some(camera) = camera else { return fallback };
        let view = &camera.view;
        let earlier = camera.earlier.as_ref().unwrap_or(view);
        let with_camera = Self {
            to_clip: single(&view.to_clip),
            from_clip: single(&view.from_clip),
            clip_to_prev_clip: single(&view.clip_to_clip_of(earlier)),
            prev_clip_to_clip: single(&earlier.clip_to_clip_of(view)),
            axes: view.axes(),
            near: view.near,
            far: view.far,
            fov: view.fov,
            aspect: view.aspect,
        };
        let finite = [with_camera.to_clip, with_camera.from_clip, with_camera.clip_to_prev_clip, with_camera.prev_clip_to_clip]
            .iter()
            .flatten()
            .flatten()
            .chain(with_camera.axes.iter().flatten())
            .all(|v| v.is_finite());
        if finite { with_camera } else { fallback }
    }
}

struct StreamlineProjection {
    to_clip: [[f32; 4]; 4],
    from_clip: [[f32; 4]; 4],
    near: f32,
    far: f32,
    fov: f32,
    aspect: f32,
}

impl StreamlineProjection {
    fn new(planes: [f32; 2], fov: f32, render: [u32; 2], depth_inverted: bool) -> Option<Self> {
        // The title can list the two planes in reverse order. Keep the
        // far-plane constant finite when the projection extends to infinity.
        let near = planes[0].min(planes[1]);
        let far = planes[0].max(planes[1]);
        if planes.iter().any(|plane| plane.is_nan())
            || !(0.0 < near && near < far.min(FAR_LIMIT) && 0.01 < fov && fov < 3.1)
            || render.contains(&0)
        {
            return None;
        }
        // Left-handed perspective in Streamline's row-vector layout.
        // Keep intermediate calculations in f64 for close or large planes.
        let aspect = f64::from(render[0]) / f64::from(render[1]);
        let y = 1.0 / (f64::from(fov) * 0.5).tan();
        let x = y / aspect;
        let (n, f) = (f64::from(near), f64::from(far));
        let (a, b) = match (far >= FAR_LIMIT, depth_inverted) {
            (false, false) => (f / (f - n), -n * f / (f - n)),
            (false, true) => (-n / (f - n), n * f / (f - n)),
            (true, false) => (1.0, -n),
            (true, true) => (0.0, n),
        };
        let to_clip = single(&[[x, 0.0, 0.0, 0.0], [0.0, y, 0.0, 0.0], [0.0, 0.0, a, 1.0], [0.0, 0.0, b, 0.0]]);
        let from_clip = single(&[[1.0 / x, 0.0, 0.0, 0.0], [0.0, 1.0 / y, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0 / b], [0.0, 0.0, 1.0, -a / b]]);
        if !to_clip.iter().chain(&from_clip).flatten().all(|v| v.is_finite()) {
            return None;
        }
        Some(Self { to_clip, from_clip, near, far: far.min(FAR_LIMIT), fov, aspect: aspect as f32 })
    }
}

#[cfg(test)]
#[test]
fn streamline_projection_maps_depth_and_inverts_clip_space() {
    let near = 0.2;
    for far in [900.0, f32::INFINITY, f32::MAX] {
        for inverted in [false, true] {
            let planes = if inverted { [far, near] } else { [near, far] };
            let projection = StreamlineProjection::new(planes, 1.0, [2560, 1080], inverted).unwrap();
            let m = projection.to_clip;
            let depth = |z: f32| m[2][2] + m[3][2] / z;
            let near_depth = if inverted { 1.0 } else { 0.0 };
            assert!((depth(near) - near_depth).abs() < 1e-6);
            assert!((depth(far) - (1.0 - near_depth)).abs() < 1e-6);
            assert!((m[1][1] / m[0][0] - 2560.0 / 1080.0).abs() < 1e-6);
            assert!(projection.far.is_finite());

            let to_double = |m: [[f32; 4]; 4]| m.map(|row| row.map(f64::from));
            let round_trip = mul(&to_double(m), &to_double(projection.from_clip));
            for (i, row) in round_trip.iter().enumerate() {
                for (j, value) in row.iter().enumerate() {
                    assert!((value - f64::from(i == j)).abs() < 1e-6);
                }
            }
        }
    }
}

#[cfg(test)]
#[test]
fn streamline_projection_rejects_invalid_inputs() {
    for planes in [[f32::NAN, 20.0], [1.0, f32::NAN], [1.0, 1.0], [0.0, 20.0], [f32::INFINITY; 2]] {
        assert!(StreamlineProjection::new(planes, 1.0, [1280, 720], true).is_none());
    }
    assert!(StreamlineProjection::new([1.0, 20.0], f32::INFINITY, [1280, 720], true).is_none());
    assert!(StreamlineProjection::new([1.0, 20.0], 1.0, [0, 720], true).is_none());
}

/// Why a submitted frame is not given to Streamline ([`for_streamline`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum StreamlineRejected {
    /// The render or motion-vector size is 0 or beyond our copy of the texture.
    Size = 0,
    /// A jitter or motion-vector scale that is not finite.
    NotFinite = 1,
    /// Planes or a field of view no projection is made of.
    Projection = 2,
}

impl StreamlineRejected {
    fn name(self) -> &'static str {
        match self {
            Self::Size => "the render or motion-vector size is 0 or beyond the depth or motion-vector copy",
            Self::NotFinite => "a jitter or motion-vector scale is not finite",
            Self::Projection => "no projection from the dispatch's planes and field of view",
        }
    }
}

/// The checks of [`for_streamline`], in their original order.
fn streamline_rejection(
    render: [u32; 2],
    vectors_size: [u32; 2],
    made_for: [(u64, u32, i32); 2],
    mut scales: impl Iterator<Item = f32>,
    planes: [f32; 2],
    fov: f32,
    depth_inverted: bool,
) -> Result<StreamlineProjection, StreamlineRejected> {
    if !input_sizes_fit(render, vectors_size, made_for) {
        return Err(StreamlineRejected::Size);
    }
    if !scales.all(f32::is_finite) {
        return Err(StreamlineRejected::NotFinite);
    }
    StreamlineProjection::new(planes, fov, render, depth_inverted)
        .ok_or(StreamlineRejected::Projection)
}

#[cfg(test)]
#[test]
fn streamline_rejections_are_named_in_check_order() {
    let copies = [(1920, 1080, 0), (1920, 1080, 0)];
    let ok = |s: [f32; 4]| s.into_iter();
    let rejection = |render, vectors, scales: [f32; 4], planes| {
        streamline_rejection(render, vectors, copies, ok(scales), planes, 1.0, true).err()
    };
    let fine = [0.25, -0.25, 1.0, 1.0];
    assert_eq!(rejection([1920, 1080], [1920, 1080], fine, [0.1, 1000.0]), None);
    assert_eq!(
        rejection([0, 1080], [1920, 1080], fine, [0.1, 1000.0]),
        Some(StreamlineRejected::Size)
    );
    assert_eq!(
        rejection([1920, 1080], [1920, 1200], fine, [0.1, 1000.0]),
        Some(StreamlineRejected::Size)
    );
    assert_eq!(
        rejection([2560, 1440], [1920, 1080], fine, [0.1, 1000.0]),
        Some(StreamlineRejected::Size)
    );
    assert_eq!(
        rejection([1920, 1080], [1920, 1080], [f32::NAN, 0.0, 1.0, 1.0], [0.1, 1000.0]),
        Some(StreamlineRejected::NotFinite)
    );
    assert_eq!(
        rejection([1920, 1080], [1920, 1080], fine, [0.0, 1000.0]),
        Some(StreamlineRejected::Projection)
    );
    // A size problem is named before a non-finite scale, as in the original checks.
    assert_eq!(
        rejection([0, 0], [1920, 1080], [f32::NAN; 4], [0.1, 1000.0]),
        Some(StreamlineRejected::Size)
    );
}

/// The inputs of the frame last submitted, taken (each frame's once), for
/// Streamline's frame generation. Consume the frame even with generation off.
pub(crate) fn for_streamline(enabled: bool) -> Option<ForStreamline> {
    let inputs = {
        let mut pool = held(&COPIES);
        let mut submitted = held(&SUBMITTED);
        take_submitted_for_present(&mut pool, &mut submitted, enabled, |inputs| inputs.slot)
    };
    finish_streamline_frame(inputs, &SL_EARLIER, streamline_frame)
}

/// Discards the submission queued for a skipped present and resets camera
/// history on both the native presenting side and Streamline, preserving
/// unsubmitted recordings in `PENDING` and any timed-out presenting side.
pub(crate) fn discard_skipped_present() {
    discard_skipped_present_with(
        &PRESENTING,
        |p| {
            p.anew = true;
            p.earlier = None;
        },
        for_streamline,
    );
}

pub(super) fn discard_skipped_present_with<P, F>(
    presenting: &Mutex<Option<P>>,
    reset_presenting: impl FnOnce(&mut P),
    take_streamline: impl FnOnce(bool) -> Option<F>,
) {
    if let Some(p) = held(presenting).as_mut() {
        reset_presenting(p);
    }
    let _ = take_streamline(false);
}

#[cfg(test)]
#[test]
fn skipped_present_discard_resets_histories_preserving_pending_and_presenter() {
    #[derive(Debug, PartialEq, Eq)]
    struct NativeState {
        id: u32,
        anew: bool,
        earlier: Option<u32>,
    }
    let presenting = Mutex::new(Some(NativeState { id: 7, anew: false, earlier: Some(19) }));
    let submitted = Mutex::new(Some([101u32, 102]));
    let earlier = Mutex::new(Some([19u32, 19]));
    let mut pending = vec![(21usize, [201u32, 202])];

    discard_skipped_present_with(
        &presenting,
        |p| {
            p.anew = true;
            p.earlier = None;
        },
        |enabled| {
            take_streamline_frame(enabled, &submitted, &earlier, |ids| {
                *earlier.lock().unwrap() = Some(ids);
                Some(ids)
            })
        },
    );

    // Timed-out/preserved presenter and pending recordings survive; skipped 101/102 and camera history are cleared.
    assert_eq!(*presenting.lock().unwrap(), Some(NativeState { id: 7, anew: true, earlier: None }));
    assert_eq!(*submitted.lock().unwrap(), None);
    assert_eq!(*earlier.lock().unwrap(), None);
    assert_eq!(pending, vec![(21, [201, 202])]);

    // Empty retry / cancellation without a new dispatch never sees 101/102.
    let empty_next = take_streamline_frame(true, &submitted, &earlier, |ids| Some(ids));
    assert_eq!(empty_next, None);

    // Fresh 201/202 control from the preserved pending recording delivers 201/202 cleanly.
    *submitted.lock().unwrap() = take_pending(&mut pending, 21);
    let fresh = take_streamline_frame(true, &submitted, &earlier, |ids| {
        *earlier.lock().unwrap() = Some(ids);
        Some(ids)
    });
    assert_eq!(fresh, Some([201, 202]));
    assert!(pending.is_empty());
}

/// Take this present's submission once, even if it cannot be tagged.
#[cfg(test)]
pub(super) fn take_streamline_frame<I, C, F>(
    enabled: bool,
    submitted: &Mutex<Option<I>>,
    earlier: &Mutex<Option<C>>,
    make_frame: impl FnOnce(I) -> Option<F>,
) -> Option<F> {
    let inputs = held(submitted).take();
    finish_streamline_frame(inputs.filter(|_| enabled), earlier, make_frame)
}

fn finish_streamline_frame<I, C, F>(
    inputs: Option<I>,
    earlier: &Mutex<Option<C>>,
    make_frame: impl FnOnce(I) -> Option<F>,
) -> Option<F> {
    let frame = inputs.and_then(make_frame);
    if frame.is_none() {
        // No frame given: the next one has no earlier camera.
        *held(earlier) = None;
    }
    frame
}

/// Hands `submitted`'s inputs over to `pool.presenting` while both locks are
/// held (`COPIES` before `SUBMITTED`), so a concurrent [`input_copies`] never
/// sees the slot free between taking `SUBMITTED` and marking `presenting`.
/// Consumes `submitted` even when `!enabled`.
fn take_submitted_for_present<C, T>(
    pool: &mut CopyPool<C>,
    submitted: &mut Option<T>,
    enabled: bool,
    slot_of: impl FnOnce(&T) -> usize,
) -> Option<T> {
    let inputs = submitted.take()?;
    if !enabled {
        return None;
    }
    pool.give_to_present(slot_of(&inputs));
    Some(inputs)
}

fn streamline_frame(inputs: Inputs) -> Option<ForStreamline> {
    let projection = match streamline_rejection(
        inputs.render,
        inputs.vectors_size,
        inputs.copies.made_for,
        inputs.jitter.iter().chain(&inputs.vectors_scale).copied(),
        inputs.planes,
        inputs.fov,
        inputs.depth_inverted,
    ) {
        Ok(projection) => projection,
        Err(why) => {
            // A frame not given to Streamline leaves frame generation off, and nothing
            // else in play.log says why (#3280).
            // Each reason is counted; log the first and every 1000th occurrence.
            static REJECTED: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
            let count = REJECTED[why as usize].fetch_add(1, Relaxed) + 1;
            if count % 1000 == 1 {
                tracing::warn!(
                    count,
                    render = ?inputs.render,
                    motion_vectors = ?inputs.vectors_size,
                    copies = ?inputs.copies.made_for.map(|(w, h, _)| [w, u64::from(h)]),
                    jitter = ?inputs.jitter,
                    vectors_scale = ?inputs.vectors_scale,
                    planes = ?inputs.planes,
                    fov = inputs.fov,
                    "Streamline: a frame not given to frame generation: {}",
                    why.name()
                );
            }
            if why == StreamlineRejected::Projection {
                NO_CAMERA.fetch_add(1, Relaxed);
            }
            held(&COPIES).cancel_present();
            return None;
        }
    };
    let view = if streamline_without_camera() { None } else { inputs.camera.as_ref().and_then(|camera| View::of(camera, &inputs)) };
    let (camera, anew) = streamline_camera(held(&SL_EARLIER).replace(view), view);
    TITLE_FRAMES.fetch_add(1, Relaxed);
    // `inputs.slot` stays reserved in `COPIES.presenting` until after the
    // present (`finish_streamline_present`).
    Some(ForStreamline {
        depth: inputs.copies.depth.clone(),
        vectors: inputs.copies.vectors.clone(),
        render: inputs.render,
        vectors_size: inputs.vectors_size,
        projection,
        camera,
        jitter: inputs.jitter,
        vectors_scale: inputs.vectors_scale,
        reset: inputs.reset || anew,
        depth_inverted: inputs.depth_inverted,
        vectors_jittered: inputs.vectors_jittered,
        keep: Box::new(inputs.copies.clone()),
    })
}

impl ForStreamline {
    /// Whether the frame's constants are of the title's camera (else of the
    /// dispatch's projection alone, with identity clip-to-clip transforms).
    pub(crate) fn has_camera(&self) -> bool {
        self.camera.is_some()
    }

    /// Streamline's common constants of the frame. The title's vectors
    /// include the camera's motion (`camera_motion_included`); the camera
    /// itself is the title's when there is one ([`StreamlineCameraConstants::of`]).
    pub(crate) fn constants(&self, reset_history: bool) -> crate::slfg::abi::Constants {
        use crate::slfg::abi;
        let scale = |v: f32| if v == 0.0 { 1.0 } else { v };
        let camera = StreamlineCameraConstants::of(self.camera.as_ref(), &self.projection);
        let [right, up, forward, at] = camera.axes;
        abi::Constants {
            base: abi::BaseStructure::new(abi::CONSTANTS, 2),
            camera_view_to_clip: camera.to_clip,
            clip_to_camera_view: camera.from_clip,
            clip_to_lens_clip: IDENTITY,
            clip_to_prev_clip: camera.clip_to_prev_clip,
            prev_clip_to_clip: camera.prev_clip_to_clip,
            jitter_offset: self.jitter,
            mvec_scale: [0, 1].map(|i| scale(self.vectors_scale[i]) / self.vectors_size[i] as f32),
            camera_pinhole_offset: [0.0, 0.0],
            camera_pos: at,
            camera_up: up,
            camera_right: right,
            camera_fwd: forward,
            camera_near: camera.near,
            camera_far: camera.far,
            camera_fov: camera.fov,
            camera_aspect_ratio: camera.aspect,
            motion_vectors_invalid_value: 0.0,
            depth_inverted: abi::boolean(self.depth_inverted),
            camera_motion_included: abi::TRUE,
            motion_vectors_3d: abi::FALSE,
            reset: abi::boolean(self.reset || reset_history),
            orthographic_projection: abi::FALSE,
            motion_vectors_dilated: abi::FALSE,
            motion_vectors_jittered: abi::boolean(self.vectors_jittered),
            min_relative_linear_depth_object_separation: 40.0,
        }
    }
}

#[cfg(test)]
mod pacer_wait_tests {
    use super::*;

    #[test]
    fn sub_ms_remainder_does_not_round_up_to_one_ms() {
        assert_eq!(pacer_wait_ms(Duration::ZERO), None);
        assert_eq!(pacer_wait_ms(Duration::from_micros(1)), None);
        assert_eq!(pacer_wait_ms(Duration::from_micros(999)), None);
        assert_eq!(pacer_wait_ms(Duration::from_millis(1)), Some(1));
        assert_eq!(pacer_wait_ms(Duration::from_micros(15_900)), Some(15));
        assert_eq!(pacer_wait_ms(Duration::from_millis(500)), Some(250));
    }
}

#[cfg(test)]
mod view_camera_tests {
    use super::{Camera, FAR_LIMIT, M4, View, mul};

    const NEAR: f32 = 0.2;
    const FAR: f32 = 900.0;
    const FOV_DEGREES: f32 = 60.0;
    const ASPECT: f32 = 16.0 / 9.0;
    const AT: [f32; 3] = [10.0, 2.0, -5.0];

    fn camera() -> Camera {
        Camera {
            matrix: [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [AT[0], AT[1], AT[2], 1.0]],
            near: NEAR,
            far: FAR,
            fov_degrees: FOV_DEGREES,
            aspect: ASPECT,
        }
    }

    fn depth(view: &View, ahead: f32) -> f64 {
        let p = [f64::from(AT[0]), f64::from(AT[1]), f64::from(AT[2] - ahead), 1.0];
        let through = |m: &M4, v: [f64; 4]| [0, 1, 2, 3].map(|j| (0..4).map(|k| v[k] * m[k][j]).sum::<f64>());
        let clip = through(&view.to_clip, through(&view.from_world, p));
        clip[2] / clip[3]
    }

    #[test]
    fn a_field_of_view_no_projection_has_names_no_camera() {
        let seen = |fov: f32| View::of_dispatch(&camera(), [FAR, NEAR], fov, true).is_some();
        assert!(seen(FOV_DEGREES.to_radians()), "positive control");
        for fov in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 0.0, -FOV_DEGREES.to_radians(), std::f32::consts::PI, 7.0] {
            assert!(!seen(fov), "{fov}");
        }
    }

    /// The record's two planes lie within the match's thousandth of each
    /// other, so that a plane that is no number, which `min` and `max` pass
    /// over, would leave the other one to match both.
    #[test]
    fn a_plane_that_is_no_distance_names_no_camera() {
        let thin = Camera { near: 1.0, far: 1.0005, ..camera() };
        let seen = |planes: [f32; 2]| View::of_dispatch(&thin, planes, FOV_DEGREES.to_radians(), true).is_some();
        assert!(seen([1.0005, 1.0]), "positive control");
        for bad in [f32::NAN, f32::NEG_INFINITY, f32::INFINITY, 0.0, -0.0, -1.0] {
            assert!(!seen([bad, 1.0]) && !seen([1.0, bad]), "{bad}");
        }
        assert!(!seen([f32::NAN; 2]) && !seen([f32::INFINITY; 2]));
    }

    /// A far plane at infinity is close to no finite one: it matches only a
    /// record that has it there too, whose projection then has none. By
    /// hand, a point at distance z has depth near / z with inverted depth,
    /// 1 - near / z without.
    #[test]
    fn an_infinite_far_plane_matches_only_an_infinite_one() {
        let fov = FOV_DEGREES.to_radians();
        let endless = Camera { far: f32::INFINITY, ..camera() };
        for far in [f32::INFINITY, f32::MAX] {
            assert!(View::of_dispatch(&camera(), [far, NEAR], fov, true).is_none(), "the record's is at {FAR}");
            assert!(View::of_dispatch(&endless, [far, 2.0 * NEAR], fov, true).is_none(), "another near plane");
            assert!(View::of_dispatch(&endless, [far, NEAR], 2.0 * fov, true).is_none(), "another field of view");
            for inverted in [true, false] {
                let planes = if inverted { [far, NEAR] } else { [NEAR, far] };
                let view = View::of_dispatch(&endless, planes, fov, inverted).expect("the dispatch's camera");
                assert!(view.to_clip.iter().chain(&view.from_world).flatten().all(|v| v.is_finite()));
                for ahead in [NEAR, 2.0 * NEAR, 1e3] {
                    let share = f64::from(NEAR) / f64::from(ahead);
                    let want = if inverted { share } else { 1.0 - share };
                    assert!((depth(&view, ahead) - want).abs() < 1e-4, "at {ahead}: {} for {want}", depth(&view, ahead));
                }
            }
        }
        assert!(View::of_dispatch(&endless, [FAR, NEAR], fov, true).is_none(), "the dispatch's is at {FAR}");
        // What is handed on as the far distance stays a number, and the two
        // projections undo each other.
        let view = View::of_dispatch(&endless, [f32::INFINITY, NEAR], fov, true).expect("the dispatch's camera");
        assert_eq!(view.far, FAR_LIMIT);
        for (i, row) in mul(&view.to_clip, &view.from_clip).iter().enumerate() {
            for (j, v) in row.iter().enumerate() {
                assert!((v - f64::from(i == j)).abs() < 1e-9, "{i} {j}: {v}");
            }
        }
    }
}

#[cfg(test)]
mod dispatch_view_tests {
    use super::{Camera, DispatchView};

    const NEAR: f32 = 0.2;
    const FAR: f32 = 900.0;
    const FOV_DEGREES: f32 = 60.0;
    const ASPECT: f32 = 16.0 / 9.0;
    const AT: [f32; 3] = [10.0, 2.0, -5.0];

    /// A camera at [`AT`] with the world's axes (right x, up y, back z).
    fn camera() -> Camera {
        Camera {
            matrix: [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [AT[0], AT[1], AT[2], 1.0]],
            near: NEAR,
            far: FAR,
            fov_degrees: FOV_DEGREES,
            aspect: ASPECT,
        }
    }

    /// The depth a point of the world `ahead` in front of the camera lands
    /// at: the row vector times the world-to-view, then view-to-clip, divided.
    fn depth(view: &DispatchView, ahead: f32) -> f64 {
        let p = [f64::from(AT[0]), f64::from(AT[1]), f64::from(AT[2] - ahead), 1.0];
        let through = |m: &[[f32; 4]; 4], v: [f64; 4]| [0, 1, 2, 3].map(|j| (0..4).map(|k| v[k] * f64::from(m[k][j])).sum::<f64>());
        let clip = through(&view.view_to_clip, through(&view.world_to_view, p));
        clip[2] / clip[3]
    }

    /// The vertical scale is one over the tangent of half the field of view
    /// (60 degrees: 1 / tan 30 = 1.732, not 1 / tan 60 = 0.577), and with
    /// the dispatch's planes swapped for an inverted depth the near plane
    /// is at depth 1 and the far one at 0; the same camera with its planes
    /// in order and depth not inverted is the control, near at 0, far at 1.
    #[test]
    fn dispatch_view_uses_half_fov_and_handles_swapped_inverted_planes() {
        let fov = FOV_DEGREES.to_radians();
        let view = DispatchView::of_dispatch(&camera(), [FAR, NEAR], fov, true).expect("the dispatch's camera");
        let half = (f64::from(FOV_DEGREES) / 2.0).to_radians();
        assert!((f64::from(view.scale[1]) - 1.0 / half.tan()).abs() < 1e-5, "vertical scale {}", view.scale[1]);
        assert!((f64::from(view.scale[1]) - 1.0 / (2.0 * half).tan()).abs() > 1.0, "not the whole field of view");
        let horizontal = 1.0 / (half.tan() * f64::from(ASPECT));
        assert!((f64::from(view.scale[0]) - horizontal).abs() < 1e-5, "horizontal scale {}", view.scale[0]);
        assert_eq!((view.right, view.up, view.back), ([1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]));
        assert!((depth(&view, NEAR) - 1.0).abs() < 1e-4, "near at {}", depth(&view, NEAR));
        assert!(depth(&view, FAR).abs() < 1e-4, "far at {}", depth(&view, FAR));

        let control = DispatchView::of_dispatch(&camera(), [NEAR, FAR], fov, false).expect("the dispatch's camera");
        assert!(depth(&control, NEAR).abs() < 1e-4, "near at {}", depth(&control, NEAR));
        assert!((depth(&control, FAR) - 1.0).abs() < 1e-4, "far at {}", depth(&control, FAR));

        // Yawed 90 degrees about +Y (right = -Z, up = +Y, back = +X, forward = -X):
        // a transposed rotation would flip right/back and invert world-to-view.
        let yawed_cam = Camera {
            matrix: [
                [0.0, 0.0, -1.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [1.0, 0.0, 0.0, 0.0],
                [AT[0], AT[1], AT[2], 1.0],
            ],
            near: NEAR,
            far: FAR,
            fov_degrees: FOV_DEGREES,
            aspect: ASPECT,
        };
        let yawed = DispatchView::of_dispatch(&yawed_cam, [FAR, NEAR], fov, true).expect("yawed camera");
        assert_eq!((yawed.right, yawed.up, yawed.back), ([0.0, 0.0, -1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]));
        let through = |m: &[[f32; 4]; 4], v: [f64; 4]| [0, 1, 2, 3].map(|j| (0..4).map(|k| v[k] * f64::from(m[k][j])).sum::<f64>());
        // Point NEAR units ahead along forward (-back = -X) lands at view (0, 0, -NEAR) -> depth 1.
        let ahead_near = [f64::from(AT[0] - NEAR), f64::from(AT[1]), f64::from(AT[2]), 1.0];
        let v_near = through(&yawed.world_to_view, ahead_near);
        assert!(v_near[0].abs() < 1e-4 && v_near[1].abs() < 1e-4 && (v_near[2] + f64::from(NEAR)).abs() < 1e-4, "view {v_near:?}");
        let c_near = through(&yawed.view_to_clip, v_near);
        assert!((c_near[2] / c_near[3] - 1.0).abs() < 1e-4, "yawed near depth {}", c_near[2] / c_near[3]);

        // Not the dispatch's camera: another field of view, or other planes.
        assert!(DispatchView::of_dispatch(&camera(), [FAR, NEAR], 2.0 * fov, true).is_none());
        assert!(DispatchView::of_dispatch(&camera(), [FAR, 2.0 * NEAR], fov, true).is_none());
    }
}

#[cfg(test)]
mod streamline_camera_tests {
    use super::{Camera, IDENTITY, StreamlineCameraConstants, StreamlineProjection, View, streamline_camera};

    const NEAR: f32 = 0.2;
    const FAR: f32 = 900.0;
    const FOV_DEGREES: f32 = 60.0;

    /// A camera at `at`, turned by `yaw` radians about its up axis; the
    /// dispatch's depth inverted (its two planes swapped), as the title's.
    fn view(at: [f32; 3], yaw: f32) -> View {
        let (s, c) = yaw.sin_cos();
        let camera = Camera {
            matrix: [[c, 0.0, -s, 0.0], [0.0, 1.0, 0.0, 0.0], [s, 0.0, c, 0.0], [at[0], at[1], at[2], 1.0]],
            near: NEAR,
            far: FAR,
            fov_degrees: FOV_DEGREES,
            aspect: 16.0 / 9.0,
        };
        View::of_dispatch(&camera, [FAR, NEAR], FOV_DEGREES.to_radians(), true).expect("a camera")
    }

    fn projection() -> StreamlineProjection {
        StreamlineProjection::new([FAR, NEAR], FOV_DEGREES.to_radians(), [1280, 720], true).unwrap()
    }

    /// A point of the world in a view's clip space, divided.
    fn seen(view: &View, point: [f64; 3]) -> [f64; 3] {
        let p = [point[0], point[1], point[2], 1.0];
        let through = |m: &[[f64; 4]; 4], v: [f64; 4]| [0, 1, 2, 3].map(|j| (0..4).map(|k| v[k] * m[k][j]).sum::<f64>());
        let clip = through(&view.to_clip, through(&view.from_world, p));
        [clip[0] / clip[3], clip[1] / clip[3], clip[2] / clip[3]]
    }

    fn through(m: &[[f32; 4]; 4], v: [f64; 3]) -> [f64; 3] {
        let p = [v[0], v[1], v[2], 1.0];
        let out = [0, 1, 2, 3].map(|j| (0..4).map(|k| p[k] * f64::from(m[k][j])).sum::<f64>());
        [out[0] / out[3], out[1] / out[3], out[2] / out[3]]
    }

    #[test]
    fn a_moving_camera_gives_streamline_the_transform_between_its_two_frames() {
        // #3838: a point at rest in the world, seen by a camera that moved
        // and turned between two frames.
        let (earlier, now) = (view([10.0, 2.0, 5.0], 0.10), view([10.6, 2.0, 4.1], 0.14));
        let (camera, anew) = streamline_camera(Some(Some(earlier)), Some(now));
        assert!(!anew);
        let constants = StreamlineCameraConstants::of(camera.as_ref(), &projection());
        assert_ne!(constants.clip_to_prev_clip, IDENTITY);
        let point = [12.0, 3.0, -20.0];
        let (was, is) = (seen(&earlier, point), seen(&now, point));
        assert!(is[0].abs() < 1.0 && is[1].abs() < 1.0 && (0.0..1.0).contains(&is[2]), "the point is in view: {is:?}");
        assert!((was[0] - is[0]).abs() > 0.01, "the point moved on screen");
        for (got, want) in through(&constants.clip_to_prev_clip, is).into_iter().zip(was) {
            assert!((got - want).abs() < 1e-3, "clip to earlier clip: {got} for {want}");
        }
        for (got, want) in through(&constants.prev_clip_to_clip, was).into_iter().zip(is) {
            assert!((got - want).abs() < 1e-3, "earlier clip to clip: {got} for {want}");
        }
        // The camera in the world, looking down its negative third axis.
        let [right, up, forward, at] = constants.axes;
        assert_eq!(at, [10.6, 2.0, 4.1]);
        assert_eq!(up, [0.0, 1.0, 0.0]);
        assert!((right[0] - 0.14f32.cos()).abs() < 1e-6 && (forward[2] + 0.14f32.cos()).abs() < 1e-6);
        assert_eq!(constants.to_clip[2][3], -1.0);
        assert_eq!((constants.near, constants.far), (NEAR, FAR));
    }

    #[test]
    fn a_camera_at_rest_gives_streamline_identities() {
        let now = view([1.0, 2.0, 3.0], 0.5);
        let (camera, anew) = streamline_camera(Some(Some(now)), Some(now));
        assert!(!anew);
        let constants = StreamlineCameraConstants::of(camera.as_ref(), &projection());
        for (row, identity) in constants.clip_to_prev_clip.iter().zip(IDENTITY) {
            for (got, want) in row.iter().zip(identity) {
                assert!((got - want).abs() < 1e-4, "{:?}", constants.clip_to_prev_clip);
            }
        }
    }

    #[test]
    fn streamline_history_starts_anew_when_the_camera_comes_or_goes() {
        let now = view([0.0, 0.0, 0.0], 0.0);
        // The first frame after none: no earlier camera, identities, anew.
        let (camera, anew) = streamline_camera(None, Some(now));
        assert!(anew && camera.is_some_and(|c| c.earlier.is_none()));
        let constants = StreamlineCameraConstants::of(camera.as_ref(), &projection());
        assert_eq!(constants.clip_to_prev_clip, IDENTITY);
        assert_eq!(constants.prev_clip_to_clip, IDENTITY);
        // The camera comes, and goes.
        let (camera, anew) = streamline_camera(Some(None), Some(now));
        assert!(anew && camera.is_some_and(|c| c.earlier.is_none()));
        let (camera, anew) = streamline_camera(Some(Some(now)), None);
        assert!(anew && camera.is_none());
        // No camera on either frame: as before, nothing anew.
        let (camera, anew) = streamline_camera(Some(None), None);
        assert!(!anew && camera.is_none());
    }

    #[test]
    fn streamline_without_a_camera_gets_the_dispatch_projection_and_identities() {
        let projection = projection();
        let constants = StreamlineCameraConstants::of(None, &projection);
        assert_eq!(constants.clip_to_prev_clip, IDENTITY);
        assert_eq!(constants.prev_clip_to_clip, IDENTITY);
        assert_eq!(constants.to_clip, projection.to_clip);
        assert_eq!(constants.from_clip, projection.from_clip);
        assert_eq!(constants.axes, [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, 0.0]]);
    }
}

#[cfg(test)]
mod pacing_tests {
    use super::{Duration, Instant, anchor_wait_cap, clamp_step, midframe_safety_deadline};

    #[test]
    fn clamp_step_bounds_low_fps_and_spikes() {
        assert_eq!(clamp_step(Duration::from_millis(1)), Duration::from_millis(4));
        assert_eq!(clamp_step(Duration::from_micros(33_333)), Duration::from_micros(33_333));
        assert_eq!(clamp_step(Duration::from_micros(66_667)), Duration::from_micros(66_667));
        assert_eq!(clamp_step(Duration::from_millis(120)), Duration::from_millis(120));
        assert_eq!(clamp_step(Duration::from_millis(250)), Duration::from_millis(160));
    }

    #[test]
    fn anchor_wait_cap_keeps_kept_before_next_present() {
        // 15 FPS (~66.7 ms), 30 FPS (~33.3 ms), 60 FPS (~16.7 ms), and clamped 160 ms.
        for interval in [
            Duration::from_micros(16_667),
            Duration::from_micros(33_333),
            Duration::from_micros(66_667),
            Duration::from_millis(160),
        ] {
            for each in 1..=3 {
                let step = interval / (each + 1);
                let cap = anchor_wait_cap(interval, each);
                let kept_at = step * each + cap;
                assert!(
                    kept_at < interval,
                    "each={each} interval={interval:?}: kept_at={kept_at:?} must stay < interval"
                );
                assert!(cap > Duration::ZERO, "each={each} interval={interval:?}: cap must be positive");
            }
        }
        // Verify concrete 2x caps at 15 FPS and 30 FPS (slot - 1 ms margin).
        assert_eq!(anchor_wait_cap(Duration::from_millis(66), 1), Duration::from_millis(32));
        assert_eq!(anchor_wait_cap(Duration::from_millis(34), 1), Duration::from_millis(16));
        // At 4x (each=3), cap stays below 1/4 interval so 4x never overflows the next present.
        assert_eq!(anchor_wait_cap(Duration::from_millis(64), 3), Duration::from_millis(15));
    }

    #[test]
    fn midframe_safety_deadline_matches_gen_completed_plus_step() {
        let since = Instant::now();
        let interval = Duration::from_millis(30);
        let step = interval / 2; // 15 ms
        // Borderline CPU/GPU case: Gen(N) finishes after 10 ms (took >= step/2).
        // Safety deadline must be Gen_completed + step (25 ms), not 1.5 * interval (45 ms).
        let took = Duration::from_millis(10);
        let deadline = midframe_safety_deadline(since, took, step);
        assert_eq!(deadline.duration_since(since), Duration::from_millis(25));
        assert!(deadline < since + interval.mul_f32(1.5));
    }
}

#[cfg(test)]
mod card_time_tests {
    use super::{CARD_KEPT, CARD_SHOWN, Generator, ran_in_order};

    /// The card's time is summed by a mark's name: two kinds of work under
    /// one name are one row, and a name changed changes the rows a report
    /// is read by.
    #[test]
    fn each_generator_and_each_list_of_ours_has_a_card_name_of_its_own() {
        let mut names: Vec<&str> = Generator::ALL.iter().map(|g| g.card_name()).collect();
        names.extend([CARD_KEPT, CARD_SHOWN]);
        let wanted = [
            "layer: DLSS frame generation",
            "layer: FSR frame generation",
            "layer: MVFG frame generation",
            "layer: DittoSR frame generation",
            "layer: frame generation's copies of the title's picture",
            "layer: frame generation's pictures into the window",
        ];
        assert_eq!(names, wanted);
    }

    /// The profiler's row takes zones in the order the card ran them.
    #[test]
    fn lists_that_have_run_land_in_the_order_they_ran() {
        // By place: run fifth, never run, run third, still to run, run fourth.
        let sent = [5, 0, 3, 7, 4];
        assert_eq!(ran_in_order(sent.into_iter(), 6), [2, 4, 0]);
        assert_eq!(ran_in_order(sent.into_iter(), 7), [2, 4, 0, 3]);
        assert_eq!(ran_in_order(sent.into_iter(), 2), [0usize; 0]);
    }
}

#[cfg(test)]
mod midframe_tests {
    use super::{
        Acquire, Anchor, AtomicU64, Crossing, Duration, Instant, MIDFRAME_COUNTING,
        MIDFRAME_GEN_MASK, MIDFRAME_MAX_COUNT, Midframe, MidframePacked, MidframeState, MidframeWord,
        OBSERVE_STALE, Relaxed, Shown, VecDeque, anchor_deadlines, anchor_wait_cap, anchor_wait_limit,
        armed_deadlines, crossing, disable_midframe_word, disarm_midframe_injection_word, midframe_decide,
        midframe_default, midframe_finish_frame, midframe_record_lists, midframe_record_lists_after_load,
        next_midframe_gen, queue_time,
    };

    impl MidframeWord for loom::sync::atomic::AtomicU64 {
        fn load_acquire(&self) -> u64 {
            self.load(loom::sync::atomic::Ordering::Acquire)
        }

        fn fetch_update_acqrel_acquire(&self, f: impl FnMut(u64) -> Option<u64>) -> Result<u64, u64> {
            self.fetch_update(
                loom::sync::atomic::Ordering::AcqRel,
                loom::sync::atomic::Ordering::Acquire,
                f,
            )
        }

        fn compare_exchange_acqrel_acquire(&self, current: u64, new: u64) -> Result<u64, u64> {
            self.compare_exchange(
                current,
                new,
                loom::sync::atomic::Ordering::AcqRel,
                loom::sync::atomic::Ordering::Acquire,
            )
        }
    }

    #[test]
    fn midframe_converges_when_kept_too_late_or_too_early() {
        let mut mid = Midframe::new();
        let mut t = Instant::now();
        mid.record_gpu_completion(t, true, false);
        // Simulate Kept consistently finishing too late (20 ms after Gen, 5 ms before next Gen).
        for _ in 0..10 {
            t += Duration::from_millis(20);
            mid.record_gpu_completion(t, false, true);
            t += Duration::from_millis(5);
            mid.record_gpu_completion(t, true, false);
        }
        assert!(mid.split_frac < 0.35, "split_frac should move earlier when Kept lands late: {}", mid.split_frac);
        assert!(mid.split_frac >= 0.10, "split_frac must stay clamped >= 0.10");

        // Now simulate Kept consistently finishing too early (4 ms after Gen, 21 ms before next Gen).
        let before = mid.split_frac;
        for _ in 0..40 {
            t += Duration::from_millis(4);
            mid.record_gpu_completion(t, false, true);
            t += Duration::from_millis(21);
            mid.record_gpu_completion(t, true, false);
        }
        assert!(mid.split_frac > before + 0.30, "split_frac should move later when Kept lands early: {}", mid.split_frac);
        assert!(mid.split_frac <= 0.90, "split_frac must stay clamped <= 0.90");
    }

    #[test]
    fn midframe_ignores_timer_frames_for_split_adjustment() {
        let mut mid = Midframe::new();
        let mut t = Instant::now();
        mid.record_gpu_completion(t, true, false);
        for _ in 0..10 {
            t += Duration::from_millis(22);
            mid.record_gpu_completion(t, false, false);
            t += Duration::from_millis(3);
            mid.record_gpu_completion(t, true, false);
        }
        assert_eq!(mid.split_frac, 0.50, "non-injected timer frames must not alter split_frac");
    }

    #[test]
    fn midframe_arms_only_for_2x_with_enough_lists() {
        let mut mid = Midframe::new();
        assert_eq!(mid.arm_for_next_frame(2, 1), 0, "tiny frames should not arm midframe");
        assert_eq!(mid.arm_for_next_frame(200, 2), 0, "3x+ should stay on the existing pacer");
        let target = mid.arm_for_next_frame(200, 1);
        assert!(target > 0 && target <= 200, "2x with enough lists should arm within frame bounds: {target}");
    }

    // A graphics queue family's `queueCount` is at least 1 (Vulkan's
    // `VkQueueFamilyProperties`).
    #[test]
    fn midframe_default_is_on_with_one_graphics_queue() {
        assert!(
            midframe_default(Some(1)),
            "one graphics queue: the pictures share it with the title's work"
        );
    }

    // The pictures share host queue GRAPHICS with the title's work however
    // many queues the family has (NVIDIA under Proton: 16).
    #[test]
    fn midframe_default_is_on_with_several_graphics_queues() {
        for count in [2, 16] {
            assert!(
                midframe_default(Some(count)),
                "{count} graphics queues: the pictures still share one with the title's work"
            );
        }
    }

    #[test]
    fn midframe_default_is_off_when_the_count_is_not_known() {
        assert!(
            !midframe_default(None),
            "unknown count (a native D3D12 driver): pacing stays off"
        );
    }

    #[test]
    fn midframe_switch_wins_over_the_queue_count_both_ways() {
        for count in [Some(1), Some(16), None] {
            assert!(
                midframe_decide(Some(true), count),
                "LARP_FG_MIDFRAME=1 with {count:?}: on"
            );
            assert!(
                !midframe_decide(Some(false), count),
                "LARP_FG_MIDFRAME=0 with {count:?}: off"
            );
        }
        assert!(
            midframe_decide(None, Some(1)),
            "unset with one queue: the default, on"
        );
        assert!(
            midframe_decide(None, Some(16)),
            "unset with 16 queues: the default, on"
        );
        assert!(
            !midframe_decide(None, None),
            "unset with the count unknown: the default, off"
        );
    }

    #[test]
    fn midframe_anchor_wait_limit_bounds_midframe_and_preserves_plain_cap() {
        let interval = Duration::from_millis(33);
        let most = anchor_wait_cap(interval, 1);
        assert_eq!(anchor_wait_limit(interval, most, false), most);

        let limit = anchor_wait_limit(interval, most, true);
        assert_eq!(limit, Duration::from_millis(250));
        assert!(limit > most);

        assert_eq!(
            anchor_wait_limit(Duration::from_millis(100), Duration::from_millis(45), true),
            Duration::from_millis(400)
        );

        let large_most = Duration::from_millis(500);
        assert_eq!(anchor_wait_limit(interval, large_most, true), large_most);
    }

    // A 32 ms title frame at 2x (16 ms step): the card made the generated
    // picture 1 ms after it was sent, and the batch that crosses the target
    // comes at 2 ms, before the pacer has looked. The title's picture must
    // not follow the generated one by 2 ms.
    #[test]
    fn midframe_crossing_before_the_pacer_looks_leaves_a_shallow_queue_alone() {
        let step = Duration::from_millis(16);
        let ms = Duration::from_millis;
        assert_eq!(crossing(Some((true, ms(2))), step), Crossing::Shallow);
        // Not made yet, 2 ms in: a shallow queue's picture may be made the
        // next moment, a deep one's not for half a step. Nothing is shown.
        assert_eq!(crossing(Some((false, ms(2))), step), Crossing::Wait);
        // Half a step gone: deep, as the pacer has it.
        assert_eq!(crossing(Some((false, ms(8))), step), Crossing::Inject);
        assert_eq!(crossing(Some((true, ms(9))), step), Crossing::Inject);
        // The pacer looked first and left the target armed: deep.
        assert_eq!(crossing(None, step), Crossing::Inject);
    }

    // A 32 ms title frame at 2x (16 ms step) whose generated picture took
    // 6.5 ms to prepare: sent 6.5 ms after the title's present, made by an
    // idle card 1 ms later. More than half a step has passed since the
    // present when either thread looks, but the queue is shallow, and the
    // title's picture must follow the generated one by a step whichever
    // looks first: not by 2 ms.
    #[test]
    fn midframe_preparation_time_is_not_queue_time_whichever_thread_looks_first() {
        let us = Duration::from_micros;
        let step = us(16_000);
        let present = Instant::now();
        let anchor = Anchor { value: 7, since: present, sent: present + us(6_500) };
        let made_at = us(7_500);
        let kept = |waiting: &VecDeque<(Instant, Shown)>| waiting.back().unwrap().0.duration_since(present);
        let waits = || VecDeque::from([(present + step, Shown::Kept)]);

        // The batch first: it crosses the target 8.5 ms after the present,
        // 2 ms after the picture was sent. Shallow: it takes nothing.
        let crossed = present + us(8_500);
        let since_sent = crossed.duration_since(anchor.sent);
        assert_eq!(since_sent, us(2_000));
        assert_eq!(crossing(Some((true, since_sent)), step), Crossing::Shallow);
        // The control, the time counted from the present as before: deep,
        // the title's picture 2 ms behind the generated one.
        assert_eq!(crossing(Some((true, crossed.duration_since(present))), step), Crossing::Inject);
        // The pacer then looks at 9.5 ms with the target disarmed.
        let mut waiting = waits();
        let took = us(9_500);
        anchor_deadlines(&mut waiting, present, took.min(anchor_wait_cap(step * 2, 1)));
        assert_eq!(kept(&waiting), us(25_500));
        assert!(kept(&waiting) >= made_at + step);

        // The pacer first, at 7.5 ms, with the target armed: 1 ms on the
        // queue, shallow, and its own timer shows the title's picture.
        let mut waiting = waits();
        let took = made_at;
        let queued = queue_time(took, &anchor);
        assert_eq!(queued, us(1_000));
        assert!(armed_deadlines(&mut waiting, present, took, queued, step), "shallow: disarmed");
        assert_eq!(kept(&waiting), us(23_500));
        assert!(kept(&waiting) >= made_at + step);
        let mut mid = Midframe::new();
        mid.note_queue_depth(queued, step);
        assert_eq!(mid.target_for_present(100), 0, "and the next frame starts disarmed");

        // The observation the pacer drains carries the same time.
        let mut mid = Midframe::new();
        mid.push_observe(anchor.value, anchor.sent, true, false);
        mid.drain_completed_at(anchor.value, present + made_at, step);
        assert_eq!(mid.target_for_present(100), 0);
    }

    // The same preparation in front of a busy card: the picture is made
    // 10 ms after it was sent. Deep in both orders, as before.
    #[test]
    fn midframe_a_deep_queue_stays_deep_behind_a_preparation() {
        let us = Duration::from_micros;
        let step = us(16_000);
        let present = Instant::now();
        let anchor = Anchor { value: 7, since: present, sent: present + us(6_500) };

        // The batch crosses 8 ms after the picture was sent, not made yet.
        assert_eq!(crossing(Some((false, us(8_000))), step), Crossing::Inject);
        // Early in that wait it leaves the picture alone.
        assert_eq!(crossing(Some((false, us(2_000))), step), Crossing::Wait);

        // The pacer sees it made 16.5 ms after the present, 10 ms on the queue.
        let took = us(16_500);
        let queued = queue_time(took, &anchor);
        assert_eq!(queued, us(10_000));
        let mut waiting = VecDeque::from([(present + step, Shown::Kept)]);
        assert!(!armed_deadlines(&mut waiting, present, took, queued, step), "deep: stays armed");
        assert_eq!(waiting.back().unwrap().0.duration_since(present), took + step);
        let mut mid = Midframe::new();
        mid.note_queue_depth(queued, step);
        assert_eq!(mid.target_for_present(100), 100);

        // A picture sent with no preparation: both times are the same.
        let at_once = Anchor { value: 8, since: present, sent: present };
        assert_eq!(queue_time(us(3_000), &at_once), us(3_000));
        // A clock read out of order never underflows.
        let odd = Anchor { value: 9, since: present + us(5), sent: present };
        assert_eq!(queue_time(us(3_000), &odd), us(3_000));
        assert_eq!(queue_time(us(1_000), &anchor), Duration::ZERO);
    }

    // A fence that stalls: what the card has not completed in a second is
    // let go unrecorded, so the pacer does not go on looking for it every
    // 500 us, and a completion behind it is still taken.
    #[test]
    fn midframe_lets_go_of_a_sample_the_card_never_completes() {
        let ms = Duration::from_millis;
        let step = ms(16);
        let t0 = Instant::now();
        let mut mid = Midframe::new();
        mid.push_observe(10, t0, true, false);
        mid.push_observe(11, t0 + ms(8), false, true);

        // Not completed and young: both stay.
        mid.drain_completed_at(9, t0 + OBSERVE_STALE - ms(1), step);
        assert_eq!(mid.observe.len(), 2);
        // The first is a second old: let go. The second is 8 ms younger.
        mid.drain_completed_at(9, t0 + OBSERVE_STALE, step);
        assert_eq!(mid.observe.len(), 1);
        assert!(mid.last_gpu_gen.is_none(), "not recorded as a completion");
        assert!(!mid.shallow_queue, "and no judgement of the queue from it");
        mid.drain_completed_at(9, t0 + OBSERVE_STALE + ms(8), step);
        assert!(mid.observe.is_empty());
        assert!(mid.last_gpu_kept.is_none());

        // A stale one in front of a completed one: the completed is recorded.
        mid.push_observe(12, t0, true, false);
        mid.push_observe(13, t0 + OBSERVE_STALE, false, false);
        let now = t0 + OBSERVE_STALE + ms(5);
        mid.drain_completed_at(11, now, step);
        assert_eq!(mid.observe.len(), 1, "12 let go, 13 not completed yet");
        mid.drain_completed_at(13, now + ms(1), step);
        assert!(mid.observe.is_empty());
        assert_eq!(mid.last_gpu_kept, Some(now + ms(1)));
    }

    #[test]
    fn midframe_disarms_on_shallow_queue_and_rearms_when_deep() {
        let mut mid = Midframe::new();
        let target = mid.arm_for_next_frame(200, 1);
        assert!(target > 0);
        // Initially not marked shallow -> present() arms the target.
        assert_eq!(mid.target_for_present(target), target);

        // Shallow GPU queue (e.g. 30 FPS cap: Gen finishes in 3.5 ms < step/2 = 8.3 ms):
        // suppress MIDFRAME_TARGET so graphics_submitted() cannot hijack Kept early.
        let step = Duration::from_micros(16_667);
        mid.note_queue_depth(Duration::from_micros(3_500), step);
        assert_eq!(mid.target_for_present(target), 0);

        // Deep GPU queue (GPU-bound: Gen takes 12 ms >= step/2): re-arm for next present.
        mid.note_queue_depth(Duration::from_millis(12), step);
        assert_eq!(mid.target_for_present(target), target);

        // `drain_completed_at` also clears `shallow_queue` when GPU depth recovers
        // (e.g. when `LARP_FG_PACE_MADE=0` leaves `p.anchor` unset), and `reset_for_mode_switch`
        // clears stale observations across `2x <-> 3x+` transitions.
        let t0 = Instant::now();
        mid.push_observe(10, t0, true, false);
        mid.drain_completed_at(10, t0 + Duration::from_millis(2), step);
        assert_eq!(mid.target_for_present(target), 0);

        mid.push_observe(11, t0 + Duration::from_millis(20), true, false);
        mid.drain_completed_at(11, t0 + Duration::from_millis(32), step);
        assert_eq!(mid.target_for_present(target), target);

        mid.push_observe(12, t0 + Duration::from_millis(40), true, false);
        mid.note_queue_depth(Duration::from_millis(1), step);
        mid.reset_for_mode_switch();
        assert!(mid.observe.is_empty());
        assert_eq!(mid.target_for_present(target), target);
    }

    #[test]
    fn midframe_disabled_submissions_do_not_accumulate_or_corrupt_initial_ema() {
        let word = AtomicU64::new(MidframePacked::new(0, MidframeState::Disabled, 0).encode());
        let mut mid = Midframe::new();

        for _ in 0..50 {
            for _ in 0..4 {
                assert_eq!(midframe_record_lists(&word, 50), None);
            }
        }
        assert_eq!(
            MidframePacked::decode(word.load(Relaxed)).lists,
            0,
            "MIDFRAME lists must stay 0 while manual 2x FG splitting is disabled"
        );

        let frame1 = midframe_finish_frame(&word, &mut mid, 1, true);
        assert_eq!(frame1, MidframeState::Counting);
        assert_eq!(
            mid.prev_lists, 0.0,
            "initial EMA on enable must not absorb frames submitted while disabled"
        );
        assert_eq!(MidframePacked::decode(word.load(Relaxed)).lists, 0);

        for _ in 0..4 {
            assert_eq!(midframe_record_lists(&word, 50), None);
        }
        assert_eq!(MidframePacked::decode(word.load(Relaxed)).lists, 200);

        let frame2 = midframe_finish_frame(&word, &mut mid, 1, true);
        assert_eq!(mid.prev_lists, 200.0);
        assert_eq!(frame2, MidframeState::Armed(100));
    }

    #[test]
    fn midframe_counts_full_frame_after_injection_and_on_shallow_queue() {
        let word = AtomicU64::new(MidframePacked::new(0, MidframeState::Armed(100), 0).encode());
        let mut mid = Midframe::new();
        assert_eq!(mid.arm_for_next_frame(200, 1), 100);

        assert_eq!(midframe_record_lists(&word, 40), None);
        assert_eq!(midframe_record_lists(&word, 40), None);
        let (total, epoch) = midframe_record_lists(&word, 40).expect("should hit armed target at 120");
        assert_eq!(total, 120);

        assert!(disarm_midframe_injection_word(&word, Some(epoch)));
        let after_disarm = MidframePacked::decode(word.load(Acquire));
        assert_eq!(after_disarm.state, MidframeState::Counting);
        assert!(!after_disarm.state.is_armed());

        assert_eq!(midframe_record_lists(&word, 80), None);
        assert_eq!(
            MidframePacked::decode(word.load(Relaxed)).lists,
            200,
            "tail submissions after midframe injection must still count toward the frame total"
        );

        let next = midframe_finish_frame(&word, &mut mid, 1, true);
        assert_eq!(mid.prev_lists, 200.0);
        assert_eq!(next, MidframeState::Armed(100));

        mid.note_queue_depth(Duration::from_millis(1), Duration::from_millis(16));
        let shallow = midframe_finish_frame(&word, &mut mid, 1, true);
        assert_eq!(shallow, MidframeState::Counting);
        assert!(!shallow.is_armed());

        assert_eq!(midframe_record_lists(&word, 160), None);
        assert_eq!(MidframePacked::decode(word.load(Relaxed)).lists, 160);

        mid.note_queue_depth(Duration::from_millis(12), Duration::from_millis(16));
        let rearmed = midframe_finish_frame(&word, &mut mid, 1, true);
        assert!((mid.prev_lists - 194.0).abs() < 1e-9);
        assert_eq!(rearmed, MidframeState::Armed(97));
    }

    #[test]
    fn midframe_disable_and_reenable_cycles_reset_cleanly_without_stale_counts() {
        let word = AtomicU64::new(MidframePacked::new(0, MidframeState::Disabled, 0).encode());
        let mut mid = Midframe::new();

        // Disabled -> disarm stays Disabled (never turns into Counting).
        assert!(!disarm_midframe_injection_word(&word, None));
        assert_eq!(MidframePacked::decode(word.load(Acquire)).state, MidframeState::Disabled);

        // Enable -> Frame 1 (bootstrap) -> Frame 2 (200 lists -> armed at 100).
        assert_eq!(midframe_finish_frame(&word, &mut mid, 1, true), MidframeState::Counting);
        assert_eq!(midframe_record_lists(&word, 200), None);
        assert_eq!(
            midframe_finish_frame(&word, &mut mid, 1, true),
            MidframeState::Armed(100)
        );

        // 3x FG (each == 2) disables counting and clears residual counts.
        assert_eq!(midframe_finish_frame(&word, &mut mid, 2, true), MidframeState::Disabled);
        assert_eq!(midframe_record_lists(&word, 200), None);
        assert_eq!(MidframePacked::decode(word.load(Relaxed)).lists, 0);

        // Explicit disable + 30 disabled frames + synthetic Disabled residual count.
        disable_midframe_word(&word);
        for _ in 0..30 {
            assert_eq!(midframe_record_lists(&word, 200), None);
        }
        assert_eq!(MidframePacked::decode(word.load(Relaxed)).lists, 0);
        let disabled_epoch = MidframePacked::decode(word.load(Relaxed)).epoch;
        word.store(
            MidframePacked::new(disabled_epoch, MidframeState::Disabled, 37).encode(),
            Relaxed,
        );

        // Re-enable with a fresh Midframe: Frame 1 must discard any residual while Disabled.
        let mut fresh_mid = Midframe::new();
        let reenable_frame1 = midframe_finish_frame(&word, &mut fresh_mid, 1, true);
        assert_eq!(reenable_frame1, MidframeState::Counting);
        assert_eq!(fresh_mid.prev_lists, 0.0);
        assert_eq!(MidframePacked::decode(word.load(Relaxed)).lists, 0);

        // Frame 2 measures 120 lists cleanly.
        assert_eq!(midframe_record_lists(&word, 120), None);
        let reenable_frame2 = midframe_finish_frame(&word, &mut fresh_mid, 1, true);
        assert_eq!(fresh_mid.prev_lists, 120.0);
        assert_eq!(reenable_frame2, MidframeState::Armed(60));
    }

    #[test]
    fn midframe_state_round_trip_and_bounds() {
        for state in [
            MidframeState::Disabled,
            MidframeState::Counting,
            MidframeState::Armed(1),
            MidframeState::Armed(100),
            MidframeState::Armed(MIDFRAME_COUNTING - 1),
        ] {
            assert_eq!(MidframeState::decode_raw(state.encode_raw()), state);
        }
        for (epoch, lists) in [(0, 0), (1, 17), (MIDFRAME_GEN_MASK, MIDFRAME_MAX_COUNT)] {
            let packed = MidframePacked::new(epoch, MidframeState::Armed(123), lists);
            assert_eq!(MidframePacked::decode(packed.encode()), packed);
        }
        assert_eq!(next_midframe_gen(MIDFRAME_GEN_MASK), 0);
        assert_eq!(MidframeState::for_present(0), MidframeState::Counting);
        assert_eq!(MidframeState::for_present(1), MidframeState::Armed(1));
        assert_eq!(
            MidframeState::for_present(usize::MAX),
            MidframeState::Armed(MIDFRAME_COUNTING - 1)
        );
        assert!(!MidframeState::Disabled.is_armed());
        assert!(!MidframeState::Counting.is_armed());
        assert!(MidframeState::Armed(1).is_armed());
    }

    #[test]
    fn midframe_active_disarmed_frame_keeps_counting_next_frame_sample() {
        let word = AtomicU64::new(MidframePacked::new(0, MidframeState::Armed(100), 0).encode());
        let mut mid = Midframe::new();
        assert_eq!(mid.arm_for_next_frame(200, 1), 100);

        let (total, epoch) = midframe_record_lists(&word, 120).expect("crosses Armed(100)");
        assert_eq!(total, 120);
        assert!(disarm_midframe_injection_word(&word, Some(epoch)));
        assert_eq!(midframe_record_lists(&word, 80), None);
        assert_eq!(MidframePacked::decode(word.load(Relaxed)).lists, 200);

        // `each == 1 && !arm` (e.g., `p.sent <= before` in `present()`) must keep
        // counting rather than transitioning to Disabled.
        let disarmed = midframe_finish_frame(&word, &mut mid, 1, false);
        assert_eq!(disarmed, MidframeState::Counting);
        assert_eq!(MidframePacked::decode(word.load(Acquire)).state, MidframeState::Counting);
        assert!(!disarmed.is_armed());
        assert_eq!(mid.prev_lists, 200.0);
        assert_eq!(MidframePacked::decode(word.load(Relaxed)).lists, 0);

        // Next frame accumulates cleanly without injecting and feeds the EMA.
        assert_eq!(midframe_record_lists(&word, 80), None);
        assert_eq!(midframe_record_lists(&word, 80), None);
        assert_eq!(MidframePacked::decode(word.load(Relaxed)).lists, 160);

        let rearmed = midframe_finish_frame(&word, &mut mid, 1, true);
        assert!((mid.prev_lists - 194.0).abs() < 1e-9);
        assert_eq!(rearmed, MidframeState::Armed(97));

        // Transitioning from Disabled on an active-but-disarmed frame (`each == 1 && !arm`)
        // must discard any residual count and still leave state in Counting for the next frame.
        disable_midframe_word(&word);
        let disabled_epoch = MidframePacked::decode(word.load(Relaxed)).epoch;
        word.store(
            MidframePacked::new(disabled_epoch, MidframeState::Disabled, 37).encode(),
            Relaxed,
        );
        let mut fresh_mid = Midframe::new();
        let boot_disarmed = midframe_finish_frame(&word, &mut fresh_mid, 1, false);
        assert_eq!(boot_disarmed, MidframeState::Counting);
        assert_eq!(fresh_mid.prev_lists, 0.0);
        assert_eq!(MidframePacked::decode(word.load(Relaxed)).lists, 0);

        assert_eq!(midframe_record_lists(&word, 120), None);
        let boot_next = midframe_finish_frame(&word, &mut fresh_mid, 1, true);
        assert_eq!(fresh_mid.prev_lists, 120.0);
        assert_eq!(boot_next, MidframeState::Armed(60));

        // Negative control: 3x+ FG (`each != 1 && !arm`) still transitions to Disabled.
        let multi_fg = midframe_finish_frame(&word, &mut fresh_mid, 2, false);
        assert_eq!(multi_fg, MidframeState::Disabled);
        assert_eq!(midframe_record_lists(&word, 50), None);
        assert_eq!(MidframePacked::decode(word.load(Relaxed)).lists, 0);
    }

    #[test]
    fn paused_submitter_after_disable_rollover_and_reenable_cannot_contaminate_next_frame() {
        let word = AtomicU64::new(MidframePacked::new(0, MidframeState::Armed(10), 0).encode());
        let initial_armed = MidframePacked::decode(word.load(Acquire));
        assert_eq!(initial_armed.state, MidframeState::Armed(10));

        // Paused submitter is suspended right after `load_acquire()`. Presenter disables,
        // rolls over, and re-enables into Counting.
        disable_midframe_word(&word);
        let mut mid = Midframe::new();
        let reenabled = midframe_finish_frame(&word, &mut mid, 1, true);
        assert_eq!(reenabled, MidframeState::Counting);
        assert_eq!(mid.prev_lists, 0.0);

        // Resuming the paused old-frame submitter must reject on generation mismatch.
        assert_eq!(midframe_record_lists_after_load(&word, initial_armed, 37), None);
        assert_eq!(MidframePacked::decode(word.load(Relaxed)).lists, 0);

        // Finishing the new frame must observe prev_lists == 0.0 (never 37.0).
        let after_counting = midframe_finish_frame(&word, &mut mid, 1, true);
        assert_eq!(after_counting, MidframeState::Counting);
        assert_eq!(mid.prev_lists, 0.0);

        // Same pause across re-enable into Armed(20): stale snapshot cannot inject or disarm.
        assert_eq!(midframe_record_lists(&word, 40), None);
        let armed_next = midframe_finish_frame(&word, &mut mid, 1, true);
        assert_eq!(armed_next, MidframeState::Armed(20));
        assert!(!disarm_midframe_injection_word(&word, Some(initial_armed.epoch)));
        assert_eq!(
            MidframePacked::decode(word.load(Acquire)).state,
            MidframeState::Armed(20),
            "stale trigger generation must not disarm a newer frame"
        );
        assert_eq!(midframe_record_lists_after_load(&word, initial_armed, 37), None);
        assert_eq!(MidframePacked::decode(word.load(Relaxed)).lists, 0);
    }

    #[test]
    fn loom_disable_then_finish_preserves_disabled_and_discards_residual() {
        let saw_disarm = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let saw_disarm_model = std::sync::Arc::clone(&saw_disarm);

        loom::model(move || {
            use loom::sync::{Arc, atomic::AtomicU64 as LoomAtomicU64};
            use loom::thread;

            let word = Arc::new(LoomAtomicU64::new(
                MidframePacked::new(0, MidframeState::Armed(10), 0).encode(),
            ));

            let submit_word = Arc::clone(&word);
            let saw_disarm_thread = std::sync::Arc::clone(&saw_disarm_model);
            let submitter = thread::spawn(move || {
                let initial = MidframePacked::decode(submit_word.load_acquire());
                if let Some((_, epoch)) =
                    midframe_record_lists_after_load(&*submit_word, initial, 37)
                {
                    saw_disarm_thread.store(true, std::sync::atomic::Ordering::Relaxed);
                    let _ = disarm_midframe_injection_word(&*submit_word, Some(epoch));
                }
                initial.state
            });

            disable_midframe_word(&*word);
            assert_eq!(
                MidframePacked::decode(word.load_acquire()).state,
                MidframeState::Disabled,
                "Disabled must never be overwritten by a racing disarm"
            );

            let mut mid = Midframe::new();
            let next = midframe_finish_frame(&*word, &mut mid, 1, true);
            assert_eq!(next, MidframeState::Counting);
            assert_eq!(
                mid.prev_lists, 0.0,
                "no count from a Disabled stretch may reach prev_lists"
            );

            let observed = submitter.join().expect("submitter");
            let end = MidframePacked::decode(word.load_acquire());
            assert_eq!(end.state, MidframeState::Counting);
            if observed == MidframeState::Counting {
                assert_eq!(end.lists, 37);
            } else {
                assert_eq!(end.lists, 0);
            }
        });

        assert!(saw_disarm.load(Relaxed), "loom model must exercise the disarm race");
    }

    #[test]
    fn loom_residual_count_after_disable_is_discarded_on_reenable() {
        let saw_before_disable = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let saw_rejected = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let saw_before_model = std::sync::Arc::clone(&saw_before_disable);
        let saw_rejected_model = std::sync::Arc::clone(&saw_rejected);

        loom::model(move || {
            use loom::sync::{Arc, atomic::AtomicU64 as LoomAtomicU64};
            use loom::thread;

            let word = Arc::new(LoomAtomicU64::new(
                MidframePacked::new(0, MidframeState::Armed(10), 0).encode(),
            ));

            let submit_word = Arc::clone(&word);
            let saw_before_thread = std::sync::Arc::clone(&saw_before_model);
            let saw_rejected_thread = std::sync::Arc::clone(&saw_rejected_model);
            let submitter = thread::spawn(move || {
                if let Some((_, epoch)) = midframe_record_lists(&*submit_word, 37) {
                    saw_before_thread.store(true, std::sync::atomic::Ordering::Relaxed);
                    let _ = disarm_midframe_injection_word(&*submit_word, Some(epoch));
                } else {
                    saw_rejected_thread.store(true, std::sync::atomic::Ordering::Relaxed);
                }
            });

            disable_midframe_word(&*word);
            submitter.join().expect("submitter");

            let disabled_word = MidframePacked::decode(word.load_acquire());
            assert_eq!(
                disabled_word.state,
                MidframeState::Disabled,
                "Disabled must hold after concurrent submit/disarm"
            );
            assert_eq!(
                disabled_word.lists, 0,
                "disable must atomically clear list counts with zero residual"
            );

            // Subsequent submissions while Disabled do not change lists.
            assert_eq!(midframe_record_lists(&*word, 200), None);
            assert_eq!(MidframePacked::decode(word.load_acquire()).lists, 0);

            // Re-enable transitions cleanly to Counting with prev_lists == 0.0.
            let mut fresh_mid = Midframe::new();
            let frame1 = midframe_finish_frame(&*word, &mut fresh_mid, 1, true);
            assert_eq!(frame1, MidframeState::Counting);
            assert_eq!(fresh_mid.prev_lists, 0.0);
            assert_eq!(MidframePacked::decode(word.load_acquire()).lists, 0);

            assert_eq!(midframe_record_lists(&*word, 120), None);
            let frame2 = midframe_finish_frame(&*word, &mut fresh_mid, 1, true);
            assert_eq!(fresh_mid.prev_lists, 120.0);
            assert_eq!(frame2, MidframeState::Armed(60));
        });

        assert!(saw_before_disable.load(Relaxed), "loom must explore submit-before-disable");
        assert!(saw_rejected.load(Relaxed), "loom must explore submit-after-disable");
    }

    #[test]
    fn loom_reenable_publishes_cleared_lists_before_arming() {
        let saw_disabled = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let saw_armed = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let saw_disabled_model = std::sync::Arc::clone(&saw_disabled);
        let saw_armed_model = std::sync::Arc::clone(&saw_armed);

        loom::model(move || {
            use loom::sync::{Arc, atomic::AtomicU64 as LoomAtomicU64};
            use loom::thread;

            let word = Arc::new(LoomAtomicU64::new(
                MidframePacked::new(0, MidframeState::Disabled, 99).encode(),
            ));

            let submit_word = Arc::clone(&word);
            let submitter = thread::spawn(move || midframe_record_lists(&*submit_word, 37));

            let mut mid = Midframe::new();
            assert_eq!(mid.arm_for_next_frame(200, 1), 100);
            let next = midframe_finish_frame(&*word, &mut mid, 1, true);
            assert_eq!(next, MidframeState::Armed(100));
            assert_eq!(mid.prev_lists, 200.0);

            let recorded = submitter.join().expect("submitter");
            assert_eq!(
                recorded, None,
                "generation-packed finish must publish lists=0 before Armed(100) so 99+37 never crosses target"
            );
            match MidframePacked::decode(word.load_acquire()).lists {
                0 => saw_disabled_model.store(true, std::sync::atomic::Ordering::Relaxed),
                37 => saw_armed_model.store(true, std::sync::atomic::Ordering::Relaxed),
                other => panic!("unexpected list count after re-enable: {other}"),
            }
        });

        assert!(saw_disabled.load(Relaxed), "loom model must explore Disabled load");
        assert!(saw_armed.load(Relaxed), "loom model must explore Armed load");
    }

    #[test]
    fn loom_paused_submitter_across_disable_rollover_reenable_cannot_contaminate_next_frame() {
        let saw_pause_across_reenable =
            std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let saw_pause_model = std::sync::Arc::clone(&saw_pause_across_reenable);

        loom::model(move || {
            use loom::sync::{Arc, atomic::AtomicU64 as LoomAtomicU64};
            use loom::thread;

            let word = Arc::new(LoomAtomicU64::new(
                MidframePacked::new(0, MidframeState::Armed(10), 0).encode(),
            ));

            let initial = MidframePacked::decode(word.load_acquire());
            assert_eq!(initial.state, MidframeState::Armed(10));

            let submit_word = Arc::clone(&word);
            let saw_pause_thread = std::sync::Arc::clone(&saw_pause_model);
            let submitter = thread::spawn(move || {
                let res = midframe_record_lists_after_load(&*submit_word, initial, 37);
                if let Some((_, g)) = res {
                    let _ = disarm_midframe_injection_word(&*submit_word, Some(g));
                }
                let after = MidframePacked::decode(submit_word.load_acquire());
                if res.is_none() && after.state == MidframeState::Counting {
                    saw_pause_thread.store(true, std::sync::atomic::Ordering::Relaxed);
                }
            });

            // Presenter disables, rolls over, and re-enables into active Counting.
            disable_midframe_word(&*word);
            let mut mid = Midframe::new();
            let reenabled = midframe_finish_frame(&*word, &mut mid, 1, true);
            assert_eq!(reenabled, MidframeState::Counting);
            assert_eq!(mid.prev_lists, 0.0);

            submitter.join().expect("submitter");
            let post_join = MidframePacked::decode(word.load_acquire());
            assert_eq!(post_join.state, MidframeState::Counting);
            assert_eq!(
                post_join.lists, 0,
                "paused submitter resuming after disable + rollover + re-enable must not add 37 to the new frame"
            );

            let follow_up = midframe_finish_frame(&*word, &mut mid, 1, true);
            assert_eq!(follow_up, MidframeState::Counting);
            assert_eq!(
                mid.prev_lists, 0.0,
                "next frame after disable + rollover + re-enable must preserve prev_lists == 0.0"
            );
        });

        assert!(
            saw_pause_across_reenable.load(Relaxed),
            "loom model must explore pausing after Armed(10) load until after disable + rollover + re-enable"
        );
    }
}

#[cfg(test)]
mod proxy_show_tests {
    use super::{ProxyShow, ProxyShowOps, drive_proxy_show, finish_proxy_show};

    struct FakeOps {
        has_pictures: bool,
        separate_ui_ok: bool,
        blended_ok: bool,
        back_buffer_ok: bool,
        run_result: Option<bool>,
        ui_cleared: usize,
        blended_called: usize,
        presented: usize,
    }

    impl FakeOps {
        fn new() -> Self {
            Self {
                has_pictures: true,
                separate_ui_ok: true,
                blended_ok: true,
                back_buffer_ok: true,
                run_result: Some(true),
                ui_cleared: 0,
                blended_called: 0,
                presented: 0,
            }
        }
    }

    impl ProxyShowOps for FakeOps {
        type BackBuffer = ();
        fn has_pictures(&self) -> bool { self.has_pictures }
        fn register_separate_ui(&mut self) -> bool { self.separate_ui_ok }
        fn clear_ui(&mut self) { self.ui_cleared += 1; }
        fn show_blended(&mut self) -> bool {
            self.blended_called += 1;
            self.blended_ok
        }
        fn get_buffer(&mut self) -> Option<()> { self.back_buffer_ok.then_some(()) }
        fn run_separate(&mut self, (): ()) -> Option<bool> { self.run_result }
        fn present(&mut self) { self.presented += 1; }
    }

    fn run_with_caller(ops: &mut FakeOps) -> (ProxyShow, bool, Option<bool>, bool) {
        let outcome = drive_proxy_show(ops);
        let mut state: (Option<bool>, bool) = (None, false);
        let handled = finish_proxy_show(
            outcome,
            &mut state,
            |s, ui_sep| s.0 = Some(ui_sep),
            |s| s.1 = true,
        );
        (outcome, handled, state.0, state.1)
    }

    #[test]
    fn separate_ui_success_presents_and_reports_ui_separate_true() {
        let mut ops = FakeOps::new();
        let (outcome, handled, ui_sep, fell_back) = run_with_caller(&mut ops);
        assert_eq!(outcome, ProxyShow::Presented { ui_separate: true });
        assert!(handled);
        assert_eq!(ui_sep, Some(true));
        assert!(!fell_back);
        assert_eq!((ops.presented, ops.ui_cleared, ops.blended_called), (1, 0, 0));
    }

    #[test]
    fn missing_pictures_fails_and_falls_back() {
        let mut ops = FakeOps::new();
        ops.has_pictures = false;
        let (outcome, handled, ui_sep, fell_back) = run_with_caller(&mut ops);
        assert_eq!(outcome, ProxyShow::Failed);
        assert!(!handled);
        assert_eq!(ui_sep, None);
        assert!(fell_back);
        assert_eq!(ops.presented, 0);
    }

    #[test]
    fn blended_fallback_distinguishes_presented_from_failed() {
        let mut ok_ops = FakeOps::new();
        ok_ops.separate_ui_ok = false;
        let (outcome, handled, ui_sep, fell_back) = run_with_caller(&mut ok_ops);
        assert_eq!(outcome, ProxyShow::Presented { ui_separate: false });
        assert!(handled);
        assert_eq!(ui_sep, Some(false));
        assert!(!fell_back);
        assert_eq!((ok_ops.ui_cleared, ok_ops.blended_called), (1, 1));

        let mut fail_ops = FakeOps::new();
        fail_ops.separate_ui_ok = false;
        fail_ops.blended_ok = false;
        let (outcome, handled, ui_sep, fell_back) = run_with_caller(&mut fail_ops);
        assert_eq!(outcome, ProxyShow::Failed);
        assert!(!handled);
        assert_eq!(ui_sep, None);
        assert!(fell_back);
        assert_eq!((fail_ops.ui_cleared, fail_ops.blended_called), (1, 1));
    }

    #[test]
    fn get_buffer_failure_clears_ui_skips_present_and_falls_back() {
        let mut ops = FakeOps::new();
        ops.back_buffer_ok = false;
        let (outcome, handled, ui_sep, fell_back) = run_with_caller(&mut ops);
        assert_eq!(outcome, ProxyShow::Failed);
        assert!(!handled);
        assert_eq!(ui_sep, None);
        assert!(fell_back);
        assert_eq!((ops.ui_cleared, ops.presented, ops.blended_called), (1, 0, 0));
    }

    #[test]
    fn run_failure_clears_ui_skips_present_and_falls_back() {
        let mut ops = FakeOps::new();
        ops.run_result = None;
        let (outcome, handled, ui_sep, fell_back) = run_with_caller(&mut ops);
        assert_eq!(outcome, ProxyShow::Failed);
        assert!(!handled);
        assert_eq!(ui_sep, None);
        assert!(fell_back);
        assert_eq!((ops.ui_cleared, ops.presented, ops.blended_called), (1, 0, 0));
    }

    #[test]
    fn reflex_proxy_overlay_failure_ends_submission_at_host_copy() {
        use crate::reflex::{before_fence, testing::with_frame};
        for complete in [false, true] {
            let total = with_frame(|frame, ends| {
                let mut ops = FakeOps::new();
                // Preparation signals first. The proxy list runs even if the second plane failed.
                before_fence(Ok::<_, ()>(()), None, |()| Ok(())).unwrap();
                let display = super::record_proxy_planes(frame, &[true, complete], |_, &ok| ok);
                ops.run_result = Some(display.is_some());
                before_fence(Ok::<_, ()>(()), display, |()| {
                    assert_eq!(ends.get(), usize::from(complete), "at proxy wait");
                    Ok(())
                })
                .unwrap();
                let (_, handled, _, fell_back) = run_with_caller(&mut ops);
                assert_eq!((handled, fell_back), (complete, !complete));
                if fell_back {
                    before_fence(Ok::<_, ()>(()), Some(frame), |()| {
                        assert_eq!(ends.get(), 1, "at host copy wait");
                        Ok(())
                    })
                    .unwrap();
                }
            });
            assert_eq!(total, 1);
        }
    }

    #[test]
    fn failed_overlay_plane_does_not_present_ui_less_frame_and_falls_back() {
        let mut ops = FakeOps::new();
        ops.run_result = Some(false);
        let (outcome, handled, ui_sep, fell_back) = run_with_caller(&mut ops);
        assert_eq!(outcome, ProxyShow::Failed);
        assert!(!handled);
        assert_eq!(ui_sep, None);
        assert!(fell_back);
        assert_eq!((ops.ui_cleared, ops.presented, ops.blended_called), (1, 0, 0));
    }

    #[test]
    fn separate_proxy_ui_matrix_preserves_overlay_when_hud_planes_empty() {
        use crate::reflex::{before_fence, testing::with_frame};

        // Full (has_over_planes x overlay_shown) matrix across predicate,
        // drive_proxy_show, and record_proxy_ui.
        let cases = [
            // (has_over_planes, overlay_shown, want_separate, want_cleared, want_planes, want_overlay)
            (false, false, false, 0, 0, 0),
            (false, true, true, 1, 0, 1),
            (true, false, true, 0, 1, 0),
            (true, true, true, 0, 1, 1),
        ];

        for (has_over_planes, overlay_shown, want_separate, want_cleared, want_planes, want_overlay) in cases {
            assert_eq!(
                super::use_separate_proxy_ui(has_over_planes, overlay_shown, true, true),
                want_separate,
                "predicate mismatch for has_over_planes={has_over_planes}, overlay_shown={overlay_shown}"
            );

            // Negative controls: LARP_FSR_PROXY_UI=0 or !whole never uses separate proxy UI.
            assert!(
                !super::use_separate_proxy_ui(has_over_planes, overlay_shown, false, true),
                "proxy_ui_enabled=false must disable separate UI for ({has_over_planes}, {overlay_shown})"
            );
            assert!(
                !super::use_separate_proxy_ui(has_over_planes, overlay_shown, true, false),
                "whole=false must disable separate UI for ({has_over_planes}, {overlay_shown})"
            );

            let mut ops = FakeOps::new();
            ops.separate_ui_ok = want_separate;
            let outcome = drive_proxy_show(&mut ops);
            assert_eq!(
                outcome,
                ProxyShow::Presented { ui_separate: want_separate },
                "outcome mismatch for ({has_over_planes}, {overlay_shown})"
            );
            if want_separate {
                assert_eq!((ops.ui_cleared, ops.blended_called, ops.presented), (0, 0, 1));
                let planes: &[bool] = if has_over_planes { &[true] } else { &[] };
                let mut target_cleared = 0usize;
                let mut planes_drawn = 0usize;
                let mut overlay_recorded = 0usize;
                let total = with_frame(|frame, ends| {
                    let display = super::record_proxy_ui(
                        frame,
                        planes,
                        overlay_shown,
                        || target_cleared += 1,
                        |_, &ok| {
                            planes_drawn += 1;
                            ok
                        },
                        || overlay_recorded += 1,
                    );
                    assert!(display.is_some(), "record_proxy_ui failed for ({has_over_planes}, {overlay_shown})");
                    before_fence(Ok::<_, ()>(()), display, |()| {
                        assert_eq!(ends.get(), 1, "Reflex end missing for ({has_over_planes}, {overlay_shown})");
                        Ok(())
                    })
                    .unwrap();
                });
                assert_eq!(total, 1);
                assert_eq!(
                    (target_cleared, planes_drawn, overlay_recorded),
                    (want_cleared, want_planes, want_overlay),
                    "record_proxy_ui counts mismatch for ({has_over_planes}, {overlay_shown})"
                );
            } else {
                assert_eq!((ops.ui_cleared, ops.blended_called, ops.presented), (1, 1, 0));
            }
        }
    }

    #[test]
    fn record_proxy_ui_skips_overlay_when_title_plane_fails() {
        use crate::reflex::{before_fence, testing::with_frame};

        let mut target_cleared = 0usize;
        let mut overlay_recorded = 0usize;
        let total = with_frame(|frame, ends| {
            let display = super::record_proxy_ui(
                frame,
                &[true, false],
                true,
                || target_cleared += 1,
                |_, &ok| ok,
                || overlay_recorded += 1,
            );
            assert!(display.is_none());
            before_fence(Ok::<_, ()>(()), display, |()| {
                assert_eq!(ends.get(), 0, "failed plane must not finish Reflex frame");
                Ok(())
            })
            .unwrap();
        });
        assert_eq!(total, 0);
        assert_eq!((target_cleared, overlay_recorded), (0, 0));
    }
}
