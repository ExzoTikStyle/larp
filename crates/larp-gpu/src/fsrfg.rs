//! AMD FSR frame generation: the second of [`crate::dlssfg`]'s two
//! generators, through AMD's runtime ([`crate::ffx`]), which runs the newest
//! version the card has (FSR 4's frame generation on the cards that have
//! it, else FSR 3.1's frame interpolation). It generates one frame to each
//! of the title's.
//!
//! On native Windows AMD GPUs with SDR output (`DXGI_FORMAT_R8G8B8A8_UNORM`,
//! without Streamline), opting in with `LARP_FSR_PROXY=1` (default-off on
//! `main` pending cross-generation RDNA 2 / RDNA 4 soak reports; always off on
//! non-AMD GPUs and Wine/Proton) enables AMD's FidelityFX DX12 proxy swap chain
//! (`frame-interpolation-swap-chain`), which runs the generation callback and
//! paces rendered and generated frames using its own presentation queue and GPU
//! timestamps. When proxy mode is active, separate overlay planes are
//! registered via `RegisterUiResource` (`LARP_FSR_PROXY_UI`, default-on unless
//! `0`/`off`/`false`) so optical flow sees the HUD-less scene and AMD's proxy
//! composites the premultiplied-alpha UI onto both generated and real frames.
//!
//! Otherwise (by default, on non-AMD/Wine, HDR output, exposure/aspect scaling,
//! window size mismatch, or DittoSR), it falls back to manual driving
//! (`frame-interpolation-api.md`, "Dispatch frame generation"):
//! the configuration and preparation name
//! `FFX_FRAMEGENERATION_FLAG_NO_SWAPCHAIN_CONTEXT_NOTIFY` (the generation has
//! no flags), and [`crate::dlssfg`]'s pacer shows the pictures.
//!
//! A frame of the title's is given to it by three calls, in the order FSR 4
//! requires (`frame-interpolation-ml.md`, "Call order"), all recorded at the
//! title's present on [`crate::dlssfg`]'s list, on the graphics queue
//! (no asynchronous work): the configuration; the preparation, with the
//! frame's depth, motion vectors, jitter and camera, as the title gives
//! them to its own FidelityFX upscaler; and the generation, with the
//! title's picture in and the frame before it out. The three name one
//! frame number, one more than the last frame's: any other step, or a
//! reset, starts the generation anew.
//!
//! The context is not thread-safe (`frame-interpolation-api.md`, "Thread
//! safety"): it is made, used and destroyed under [`crate::dlssfg`]'s lock
//! of its presenting side.
//!
//! DittoSR's frame generation is the same three calls on its runtime
//! ([`ffx::Library::Ditto`]), which makes a context of its own (no
//! swap chain) and answers its preparation and generation with its warp.
//! It takes FSR 3.1's preparation (`ffxDispatchDescFrameGenerationPrepare`),
//! not FSR 4's second one: the first's fields are the start of the second's,
//! so the same description is passed with the first's type, and the camera's
//! axes after them are not read.

use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};

use windows::Win32::Foundation::HWND;
use windows::Win32::Graphics::Direct3D12::{ID3D12CommandQueue, ID3D12GraphicsCommandList, ID3D12Resource};
use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT, DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_FORMAT_R16G16B16A16_FLOAT};
use windows::Win32::Graphics::Dxgi::{DXGI_SWAP_CHAIN_DESC1, IDXGIFactory2, IDXGISwapChain3, IDXGISwapChain4};
use windows::core::Interface;

use crate::ffx::{self, Header, OK, Resource};

/// The effect's name in log lines, and the variable that pins its provider
/// version ([`ffx::resolve_version_override`]).
const LABEL: &str = "FSR frame generation";
const VERSION_VAR: &str = "LARP_FSR_FG_VERSION";

/// `FfxApiCreateContextFramegenerationFlags`.
const MOTION_VECTORS_AT_OUTPUT: u32 = 1 << 1;
const MOTION_VECTORS_JITTERED: u32 = 1 << 2;
const DEPTH_INVERTED: u32 = 1 << 3;
const HIGH_DYNAMIC_RANGE: u32 = 1 << 5;

/// `FFX_FRAMEGENERATION_FLAG_NO_SWAPCHAIN_CONTEXT_NOTIFY`.
const NO_SWAP_CHAIN: u32 = 1 << 3;

/// `FFX_API_*_DESC_TYPE_FRAMEGENERATIONSWAPCHAIN_*_DX12` (`ffx_api_framegeneration_dx12.h`).
const REGISTER_UI_RESOURCE: u64 = 0x0003_0002;
const CREATE_SWAP_CHAIN: u64 = 0x0003_0006;
const WAIT_FOR_PRESENTS: u64 = 0x0003_0007;
const SWAP_CHAIN_VERSION: u64 = 0x0003_000B;

/// `FfxApiUiCompositionFlags`: premultiplied alpha (`planes.rs` uses `ONE`, `INV_SRC_ALPHA`)
/// and synchronous internal copy inside `Present()` so our UI surface stays safe to reuse.
const UI_PREMUL_ALPHA: u32 = 1 << 0;
const UI_DOUBLE_BUFFER: u32 = 1 << 1;

/// `FFX_FRAMEGENERATION_SWAPCHAIN_DX12_VERSION` (4.0.0): packed `u32` header
/// ABI version telling the runtime which C struct layout these descriptors
/// match (`ffxCreateContextDescFrameGenerationSwapChainVersionDX12`,
/// `SWAP_CHAIN_VERSION`).
///
/// Just like [`HEADERS_VERSION`] (4.0.2) in [`Context::make`] pairs with FSR
/// frame-generation provider 3.1.6/3.1.7 on RDNA 2/3, this constant identifies
/// our compile-time header layout — **not** the runtime provider `versionId`.
/// Provider selection uses a separate chained [`ffx::OverrideVersion`]
/// (`FFX_API_DESC_TYPE_OVERRIDE_VERSION = 5`) carrying the opaque `u64` ID
/// returned by [`ffx::versions`].
const SWAP_CHAIN_HEADERS_VERSION: u32 = 4 << 22;

/// `ffxConfigureDescFrameGenerationSwapChainRegisterUiResourceDX12`.
#[repr(C)]
struct RegisterUiDesc {
    header: Header,
    ui_resource: Resource,
    flags: u32,
}

/// `ffxCreateContextDescFrameGenerationSwapChainForHwndDX12`.
#[repr(C)]
struct SwapChainDesc {
    header: Header,
    output: *mut *mut c_void,
    hwnd: HWND,
    desc: *const DXGI_SWAP_CHAIN_DESC1,
    fullscreen_desc: *const c_void,
    factory: *mut c_void,
    queue: *mut c_void,
}

/// `FFX_FRAMEGENERATION_VERSION`: the headers these descriptions are from
/// (4.0.2).
const HEADERS_VERSION: u32 = (4 << 22) | 2;

/// `FfxApiBackbufferTransferFunction`.
const TRANSFER_SRGB: u32 = 0;
const TRANSFER_SCRGB: u32 = 2;

/// `ffxCreateContextDescFrameGeneration`.
#[repr(C)]
struct CreateDesc {
    header: Header,
    flags: u32,
    display: [u32; 2],
    max_render: [u32; 2],
    format: u32,
}

/// `ffxCreateContextDescFrameGenerationVersion`.
#[repr(C)]
struct CreateVersion {
    header: Header,
    version: u32,
}

/// `ffxConfigureDescFrameGeneration`.
#[repr(C)]
struct Configure {
    header: Header,
    swap_chain: *mut c_void,
    present_callback: *const c_void,
    present_callback_context: *mut c_void,
    generation_callback: *const c_void,
    generation_callback_context: *mut c_void,
    enabled: bool,
    allow_async: bool,
    hudless: Resource,
    flags: u32,
    only_generated: bool,
    rect: [i32; 4],
    frame: u64,
}

/// `ffxDispatchDescFrameGenerationPrepareV2`.
#[repr(C)]
struct Prepare {
    header: Header,
    frame: u64,
    flags: u32,
    list: *mut c_void,
    render: [u32; 2],
    jitter: [f32; 2],
    vectors_scale: [f32; 2],
    frame_ms: f32,
    reset: bool,
    near: f32,
    far: f32,
    fov: f32,
    meters: f32,
    depth: Resource,
    vectors: Resource,
    position: [f32; 3],
    up: [f32; 3],
    right: [f32; 3],
    forward: [f32; 3],
}

/// `ffxDispatchDescFrameGeneration`.
#[repr(C)]
struct Generate {
    header: Header,
    list: *mut c_void,
    picture: Resource,
    outputs: [Resource; 4],
    count: u32,
    reset: bool,
    transfer: u32,
    luminance: [f32; 2],
    rect: [i32; 4],
    frame: u64,
}

/// `FfxApiEffectMemoryUsage` and `ffxQueryDescFrameGenerationGetGPUMemoryUsage`.
#[repr(C)]
#[derive(Default)]
struct MemoryUsage {
    total: u64,
    aliasable: u64,
}

#[repr(C)]
struct MemoryQuery {
    header: Header,
    usage: *mut MemoryUsage,
}

// The headers' layouts on x64.
const _: () = {
    assert!(std::mem::size_of::<Resource>() == 48);
    assert!(std::mem::size_of::<CreateDesc>() == 40);
    assert!(std::mem::size_of::<Configure>() == 144);
    assert!(std::mem::size_of::<Prepare>() == 232);
    assert!(std::mem::size_of::<Generate>() == 312);
    assert!(std::mem::size_of::<SwapChainDesc>() == 64);
    assert!(std::mem::size_of::<RegisterUiDesc>() == 72);
    assert!(std::mem::size_of::<CreateVersion>() == 24);
    assert!(std::mem::size_of::<ffx::OverrideVersion>() == 24);
};

/// The context's creation flags for these inputs and pictures; a context
/// is made again when they change.
pub(crate) fn flags(depth_inverted: bool, vectors_jittered: bool, vectors_at_output: bool, picture: DXGI_FORMAT) -> u32 {
    let mut flags = 0;
    for (on, flag) in [
        (depth_inverted, DEPTH_INVERTED),
        (vectors_jittered, MOTION_VECTORS_JITTERED),
        (vectors_at_output, MOTION_VECTORS_AT_OUTPUT),
        (hdr(picture), HIGH_DYNAMIC_RANGE),
    ] {
        if on {
            flags |= flag;
        }
    }
    flags
}

/// The swap chain's colour space is left at DXGI's default, which for a
/// half-float picture is linear scRGB: the one picture format of ours that
/// is high dynamic range.
fn hdr(picture: DXGI_FORMAT) -> bool {
    picture == DXGI_FORMAT_R16G16B16A16_FLOAT
}

/// A frame generation context of the runtime's.
pub(crate) struct Context {
    /// The runtime that made it.
    library: ffx::Library,
    handle: ffx::Context,
    /// The number of the next frame given to it.
    next: AtomicU64,
    /// The version the runtime runs for it, as it names it.
    pub(crate) provider: String,
    /// The card memory it took, in bytes (0: not said).
    pub(crate) memory: u64,
}

// SAFETY: the runtime's handle, used under [`crate::dlssfg`]'s lock.
unsafe impl Send for Context {}
// SAFETY: as above.
unsafe impl Sync for Context {}

impl Drop for Context {
    fn drop(&mut self) {
        let Some(api) = ffx::api(self.library) else { return };
        // Every list of ours that named the context has run (as for NGX's
        // feature, `crate::dlssfg`). The SDK's shutdown configures the
        // context off first to flush its replacement swap chain's work,
        // which there is none of here.
        // SAFETY: a context the runtime made.
        let result = unsafe { (api.destroy)(&mut self.handle, std::ptr::null()) };
        if result != OK {
            tracing::warn!(result, generator = self.library.name(), "frame generation: the context could not be destroyed");
        }
    }
}

/// The frame's depth and motion vectors as the preparation names them. They
/// are our copies, of the host textures' own formats, and the title's
/// description of them is not at hand: a typeless one is named by the view
/// its slot reads ([`ffx::resolve_typeless_format`]).
fn inputs(depth: &ID3D12Resource, vectors: &ID3D12Resource) -> [Resource; 2] {
    [(depth, ffx::Slot::Depth), (vectors, ffx::Slot::MotionVectors)]
        .map(|(texture, slot)| ffx::resource_with_format(texture, ffx::STATE_COMPUTE_READ, 0, slot))
}

/// A picture in `state`, by the swap chain's `format` where its texture is
/// typeless.
fn picture(texture: &ID3D12Resource, state: u32, format: DXGI_FORMAT) -> Resource {
    ffx::resource_with_format(texture, state, ffx::surface_format(format), ffx::Slot::Color)
}

/// What one generation is given.
pub(crate) struct Frame<'a> {
    /// The swap chain the pictures are shown on.
    pub swap_chain: *mut c_void,
    /// Our copies of the frame's depth and motion vectors, in the state of
    /// a shader's read outside the pixel stage.
    pub depth: &'a ID3D12Resource,
    pub vectors: &'a ID3D12Resource,
    /// The title's picture, in the same state; and the generated one's
    /// texture, in the state of unordered access (unused on the proxy path,
    /// where FidelityFX supplies its own swap-chain output inside `Present()`).
    /// Each is left as it was.
    pub picture: &'a ID3D12Resource,
    pub output: Option<&'a ID3D12Resource>,
    pub size: [u32; 2],
    pub format: DXGI_FORMAT,
    pub render: [u32; 2],
    /// As the title gives them to its upscaler: jitter in render pixels,
    /// the motion vectors' scale to pixels, the two plane distances in its
    /// order and the vertical field of view in radians.
    pub jitter: [f32; 2],
    pub vectors_scale: [f32; 2],
    pub planes: [f32; 2],
    pub fov: f32,
    pub frame_ms: f32,
    pub reset: bool,
    /// The camera in the world: its position and its unit axes.
    pub position: [f32; 3],
    pub up: [f32; 3],
    pub right: [f32; 3],
    pub forward: [f32; 3],
    /// The colour without the interface (`crate::hudless`), read by the
    /// configuration; none: the input stays empty.
    pub hudless: Option<&'a ID3D12Resource>,
}

impl Context {
    /// The runtime that made it.
    pub(crate) fn library(&self) -> ffx::Library {
        self.library
    }

    /// A context for pictures of `size` and `format`, from inputs of
    /// `render` at most, with creation `flags` ([`flags`]).
    pub(crate) fn make(
        library: ffx::Library,
        size: [u32; 2],
        format: DXGI_FORMAT,
        render: [u32; 2],
        flags: u32,
    ) -> Result<Context, String> {
        let api = ffx::api(library).ok_or("no FidelityFX runtime")?;
        let mut backend = ffx::backend().ok_or("no host device")?;
        let mut version =
            CreateVersion { header: Header { kind: ffx::CREATE_FRAMEGENERATION_VERSION, next: &mut backend.header }, version: HEADERS_VERSION };
        let mut desc = CreateDesc {
            header: Header { kind: ffx::CREATE_FRAMEGENERATION, next: &mut version.header },
            flags,
            display: size,
            max_render: render,
            format: ffx::surface_format(format),
        };
        let offered = if library == ffx::Library::Amd {
            ffx::versions(library, ffx::CREATE_FRAMEGENERATION)
        } else {
            Vec::new()
        };
        let requested = std::env::var(VERSION_VAR).ok();
        let pinned = ffx::resolve_version_override(LABEL, VERSION_VAR, library, requested.as_deref(), &offered);
        let mut handle = ffx::create_context_with_fallback(LABEL, VERSION_VAR, library, pinned.as_ref(), &offered, |override_id| {
            let mut ov = override_id.map(|id| ffx::OverrideVersion {
                header: Header::new(ffx::OVERRIDE_VERSION),
                version: id,
            });
            backend.header.next = ov.as_mut().map_or(std::ptr::null_mut(), |o| &mut o.header);
            let mut h: ffx::Context = std::ptr::null_mut();
            // SAFETY: a chain of descriptions that live until the call returns;
            // no allocation callbacks.
            let result = unsafe { (api.create)(&mut h, &mut desc.header, std::ptr::null()) };
            backend.header.next = std::ptr::null_mut();
            if result != OK || h.is_null() {
                Err(format!("the context could not be made (FidelityFX {result})"))
            } else {
                Ok(h)
            }
        })?;
        // (DittoSR's own context answers no version query.)
        let provider = ffx::provider(library, &mut handle).unwrap_or_else(|| match library {
            ffx::Library::Amd => "?".to_owned(),
            ffx::Library::Ditto => "DittoSR".to_owned(),
        });
        let mut usage = MemoryUsage::default();
        let mut query = MemoryQuery { header: Header::new(ffx::QUERY_FRAMEGENERATION_GPU_MEMORY_USAGE), usage: &mut usage };
        // SAFETY: a context the runtime made; it writes the usage.
        let memory = if unsafe { (api.query)(&mut handle, &mut query.header) } == OK { usage.total } else { 0 };
        Ok(Context { library, handle, next: AtomicU64::new(0), provider, memory })
    }

    fn prepare(&self, list: &ID3D12GraphicsCommandList, f: &Frame, proxy: bool) -> Result<u64, String> {
        let api = ffx::api(self.library).ok_or("no FidelityFX runtime")?;
        let frame = self.next.fetch_add(1, Relaxed);
        let rect = [0, 0, f.size[0] as i32, f.size[1] as i32];
        let mut handle = self.handle;
        let flags = if proxy { 0 } else { NO_SWAP_CHAIN };
        // On the proxy path, `proxy_generate` executes later inside `Present()`,
        // after the command list has already transitioned any single-plane
        // `hudless` copy back to `COPY_DEST`; keep `hudless` empty there to
        // preserve D3D12 resource-state validity (separate overlay planes use
        // `Proxy::register_ui` with `UI_DOUBLE_BUFFER`).
        let hudless = if proxy {
            Resource::NONE
        } else {
            f.hudless.map_or(Resource::NONE, |t| picture(t, ffx::STATE_COMPUTE_READ, f.format))
        };
        let configure = Configure {
            header: Header::new(ffx::CONFIGURE_FRAMEGENERATION), swap_chain: f.swap_chain,
            present_callback: std::ptr::null(), present_callback_context: std::ptr::null_mut(),
            generation_callback: if proxy { proxy_generate as *const c_void } else { std::ptr::null() },
            generation_callback_context: if proxy { self.handle } else { std::ptr::null_mut() },
            enabled: true, allow_async: false, hudless, flags, only_generated: false, rect, frame,
        };
        // SAFETY: a context the runtime made and a description that lives
        // until the call returns.
        let result = unsafe { (api.configure)(&mut handle, &configure.header) };
        if result != OK {
            return Err(format!("configuring returned FidelityFX {result}"));
        }
        let (frame_ms, odd_frame_ms) = ffx::sanitize_frame_ms(f.frame_ms);
        let (vectors_scale, odd_scale) = ffx::sanitize_motion_scale(f.vectors_scale);
        let (jitter, odd_jitter) = ffx::sanitize_jitter(f.jitter);
        // ([`flags`] never says the far plane is infinite.)
        let ([near, far], odd_planes) = ffx::sanitize_camera_planes(f.planes, ffx::FarPlane::Finite);
        let (fov, odd_fov) = ffx::sanitize_fov(f.fov);
        if odd_frame_ms || odd_scale || odd_jitter || odd_planes || odd_fov {
            static SAID: AtomicBool = AtomicBool::new(false);
            if !SAID.swap(true, Relaxed) {
                tracing::warn!(
                    frame_ms = f.frame_ms,
                    jitter = ?f.jitter,
                    vectors_scale = ?f.vectors_scale,
                    planes = ?f.planes,
                    fov = f.fov,
                    "FSR frame generation: a frame time, jitter, motion vector scale, plane distance or field of view was not finite or out of range; defaults used in its place (said once)"
                );
            }
        }
        let [depth, vectors] = inputs(f.depth, f.vectors);
        let prepare = Prepare {
            header: Header::new(match self.library {
                ffx::Library::Amd => ffx::DISPATCH_FRAMEGENERATION_PREPARE_V2,
                ffx::Library::Ditto => ffx::DISPATCH_FRAMEGENERATION_PREPARE,
            }),
            frame, flags, list: list.as_raw(), render: f.render, jitter, vectors_scale,
            frame_ms, reset: f.reset, near, far, fov, meters: 0.0,
            depth, vectors,
            position: f.position, up: f.up, right: f.right, forward: f.forward,
        };
        // SAFETY: as above; an open list of ours and live textures.
        let result = unsafe { (api.dispatch)(&mut handle, &prepare.header) };
        if result != OK {
            return Err(format!("the preparation returned FidelityFX {result}"));
        }
        Ok(frame)
    }

    /// Records the generation of the frame before `f`'s picture on `list`;
    /// Err: the call that failed and its code.
    pub(crate) fn generate(&self, list: &ID3D12GraphicsCommandList, f: &Frame) -> Result<(), String> {
        let output = f.output.ok_or("no output texture for manual frame generation")?;
        let frame = self.prepare(list, f, false)?;
        let api = ffx::api(self.library).ok_or("no FidelityFX runtime")?;
        let rect = [0, 0, f.size[0] as i32, f.size[1] as i32];
        let mut handle = self.handle;
        let mut outputs = [Resource::NONE; 4];
        outputs[0] = picture(output, ffx::STATE_UNORDERED_ACCESS, f.format);
        let hdr = hdr(f.format);
        let generate = Generate {
            header: Header::new(ffx::DISPATCH_FRAMEGENERATION),
            list: list.as_raw(),
            picture: picture(f.picture, ffx::STATE_COMPUTE_READ, f.format),
            outputs,
            count: 1,
            reset: f.reset,
            // scRGB's 1.0 is 80 nits: a range of 0 to 80 leaves its values
            // as they are in the runtime's linear colour.
            transfer: if hdr { TRANSFER_SCRGB } else { TRANSFER_SRGB },
            luminance: if hdr { [0.0, 80.0] } else { [0.0, 0.0] },
            rect,
            frame,
        };
        // SAFETY: as above.
        let result = unsafe { (api.dispatch)(&mut handle, &generate.header) };
        if result != OK {
            return Err(format!("the generation returned FidelityFX {result}"));
        }
        Ok(())
    }
}

/// Frames generated and failed inside AMD's FidelityFX swap-chain callback.
static PROXY_GENERATED: AtomicU64 = AtomicU64::new(0);
static PROXY_FAILED: AtomicU64 = AtomicU64::new(0);

/// Cumulative `(generated, failed)` callback counts of [`Proxy`].
pub(crate) fn proxy_stats() -> (u64, u64) {
    (PROXY_GENERATED.load(Relaxed), PROXY_FAILED.load(Relaxed))
}

/// Called by FidelityFX's proxy swap chain during presentation.
/// The proxy owns `desc`; `Proxy::disable` and `Proxy::drop` drain the proxy
/// before the generator context `user` is destroyed.
unsafe extern "C" fn proxy_generate(desc: *mut Header, user: *mut c_void) -> u32 {
    let mut handle = user;
    let Some(api) = ffx::api(ffx::Library::Amd) else {
        PROXY_FAILED.fetch_add(1, Relaxed);
        return ffx::ERROR;
    };
    // SAFETY: `user` is a live AMD FG context handle and `desc` is owned by the runtime for this call.
    let result = unsafe { (api.dispatch)(&mut handle, desc) };
    if result == OK {
        PROXY_GENERATED.fetch_add(1, Relaxed);
    } else {
        PROXY_FAILED.fetch_add(1, Relaxed);
        static WARNED: std::sync::Once = std::sync::Once::new();
        WARNED.call_once(|| tracing::warn!(result, "FSR proxy: generation callback returned error (said once)"));
    }
    static FIRST: std::sync::Once = std::sync::Once::new();
    FIRST.call_once(|| tracing::info!(result, "FSR proxy: first generation callback completed"));
    result
}

/// Resolves `LARP_FSR_PROXY`: strictly gated to native Windows AMD GPUs
/// (`is_amd && !on_wine`) and **opt-in** (`default off`) until RDNA 2 and
/// RDNA 4 soak reports join the existing RDNA 3 soak. Accepts `1`/`on`/`true`/`yes`
/// on native Windows AMD; non-AMD GPUs and Wine/Proton always stay on the manual
/// pacer.
fn parse_proxy_setting(setting: Option<&str>, is_amd: bool, on_wine: bool) -> bool {
    if !is_amd || on_wine {
        return false;
    }
    matches!(
        setting.map(|v| v.trim().to_ascii_lowercase()).as_deref(),
        Some("1" | "on" | "true" | "yes")
    )
}

fn proxy_enabled(is_amd: bool, on_wine: bool) -> bool {
    static SETTING: std::sync::OnceLock<Option<String>> = std::sync::OnceLock::new();
    let setting = SETTING.get_or_init(|| std::env::var("LARP_FSR_PROXY").ok());
    parse_proxy_setting(setting.as_deref(), is_amd, on_wine)
}

/// Whether `LARP_FSR_PROXY_UI` uses AMD's separate UI composition pass when the
/// title presents separate overlay planes (on unless `0`/`off`/`false`/`no`).
pub(crate) fn proxy_ui_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("LARP_FSR_PROXY_UI")
            .ok()
            .is_none_or(|v| !matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no"))
    })
}

/// Picks a DX12 swap-chain provider `(version_id, name)` from `offered`
/// (`4.x` on RDNA 4, else newest — e.g. `3.1.7` on RDNA 2/3).
fn pick_swap_chain_version(offered: &[(u64, String)]) -> Option<(u64, &str)> {
    offered
        .iter()
        .find(|(_, n)| n.starts_with("4."))
        .or_else(|| offered.first())
        .map(|(id, name)| (*id, name.as_str()))
}

/// Builds the two FidelityFX version descriptors chained onto `SwapChainDesc`:
/// - `CreateVersion` (`SWAP_CHAIN_VERSION`): always carries the compile-time
///   header ABI constant [`SWAP_CHAIN_HEADERS_VERSION`] (`4.0.0`), never the
///   opaque 64-bit provider ID.
/// - [`ffx::OverrideVersion`] (`OVERRIDE_VERSION`): passes the exact `u64`
///   provider ID selected by [`pick_swap_chain_version`] so the loader creates
///   that provider (`4.x` on RDNA 4, `3.1.7` on earlier GPUs).
fn swap_chain_version_descs(offered: &[(u64, String)]) -> Option<(CreateVersion, ffx::OverrideVersion, &str)> {
    let (picked_id, picked_name) = pick_swap_chain_version(offered)?;
    let header_version = CreateVersion { header: Header::new(SWAP_CHAIN_VERSION), version: SWAP_CHAIN_HEADERS_VERSION };
    let override_version = ffx::OverrideVersion { header: Header::new(ffx::OVERRIDE_VERSION), version: picked_id };
    Some((header_version, override_version, picked_name))
}

#[derive(PartialEq, Eq)]
struct ProxyKey {
    size: [u32; 2],
    render: [u32; 2],
    format: DXGI_FORMAT,
    flags: u32,
}

/// Recording PREPARE_V2 may only borrow the matching context. Replacing
/// one requires a completed drain before recording begins.
fn matching_generator<T>(generator: &Option<(ProxyKey, T)>, key: ProxyKey) -> Option<&T> {
    generator.as_ref().filter(|(current, _)| *current == key).map(|(_, context)| context)
}

/// AMD FidelityFX DX12 frame-interpolation proxy swap chain wrapper.
///
/// Must be dropped BEFORE the associated [`IDXGISwapChain3`] inside `Presenter`,
/// and `handle` is drained & destroyed in [`Drop`] BEFORE `generator` drops.
pub(crate) struct Proxy {
    handle: ffx::Context,
    swap_chain: *mut c_void,
    generator: Option<(ProxyKey, Context)>,
    armed: bool,
    ui_registered: bool,
}

// SAFETY: accessed only under the host presenter lock; callbacks are drained
// via `WAIT_FOR_PRESENTS` before replacement or destruction.
unsafe impl Send for Proxy {}

impl Proxy {
    pub(crate) fn create(
        is_amd: bool,
        factory: &IDXGIFactory2,
        queue: &ID3D12CommandQueue,
        hwnd: HWND,
        desc: &DXGI_SWAP_CHAIN_DESC1,
    ) -> Option<(IDXGISwapChain3, Self)> {
        if !proxy_enabled(is_amd, crate::host::on_wine())
            || crate::slfg::ready()
            || desc.Format != DXGI_FORMAT_R8G8B8A8_UNORM
        {
            return None;
        }
        let api = ffx::api(ffx::Library::Amd)?;
        let offered = ffx::versions(ffx::Library::Amd, CREATE_SWAP_CHAIN);
        let (mut version, mut override_version, picked_name) = match swap_chain_version_descs(&offered) {
            Some(found) => found,
            None => {
                tracing::info!("FSR proxy: FidelityFX runtime offers no DX12 swap-chain provider; using manual pacer");
                return None;
            }
        };
        version.header.next = &mut override_version.header;
        let mut output = std::ptr::null_mut();
        let mut request = SwapChainDesc {
            header: Header { kind: CREATE_SWAP_CHAIN, next: &mut version.header },
            output: &mut output, hwnd, desc, fullscreen_desc: std::ptr::null(),
            factory: factory.as_raw(), queue: queue.as_raw(),
        };
        let mut proxy = Self { handle: std::ptr::null_mut(), swap_chain: std::ptr::null_mut(), generator: None, armed: false, ui_registered: false };
        // SAFETY: `request` and its linked descriptors remain live across creation.
        let result = unsafe { (api.create)(&mut proxy.handle, &mut request.header, std::ptr::null()) };
        if result != OK || output.is_null() || proxy.handle.is_null() {
            tracing::warn!(result, picked = picked_name, "FSR proxy: could not create swap chain; falling back to manual pacer");
            return None;
        }
        // SAFETY: FidelityFX returns an owned COM reference to `IDXGISwapChain4`.
        let raw_chain = unsafe { IDXGISwapChain4::from_raw(output) };
        let Ok(chain) = raw_chain.cast::<IDXGISwapChain3>() else {
            drop(proxy);
            drop(raw_chain);
            return None;
        };
        proxy.swap_chain = chain.as_raw();
        let running = ffx::provider(ffx::Library::Amd, &mut proxy.handle).unwrap_or_else(|| picked_name.to_owned());
        let names: Vec<&str> = offered.iter().map(|(_, n)| n.as_str()).collect();
        tracing::info!(
            provider = %running,
            picked = picked_name,
            offered = ?names,
            "FSR proxy: AMD FidelityFX swap chain enabled (opt-in via LARP_FSR_PROXY=1; unset or 0 for manual pacer)"
        );
        Some((chain, proxy))
    }

    pub(crate) fn needs_generator(&self, size: [u32; 2], render: [u32; 2], format: DXGI_FORMAT, flags: u32) -> bool {
        let key = ProxyKey { size, render, format, flags };
        matching_generator(&self.generator, key).is_none()
    }

    /// Make the requested generator after draining the previous PREPARE_V2
    /// lists. None means defer this frame and retry with the old owner intact.
    pub(crate) fn ensure_generator(
        &mut self,
        size: [u32; 2],
        render: [u32; 2],
        format: DXGI_FORMAT,
        flags: u32,
        swap_chain: *mut c_void,
        drained: crate::slfg::Drained,
    ) -> Result<Option<(String, u64)>, String> {
        if drained != crate::slfg::Drained::Reached {
            return Ok(None);
        }
        let key = ProxyKey { size, render, format, flags };
        self.disable(swap_chain);
        let context = Context::make(ffx::Library::Amd, size, format, render, flags)?;
        let info = (context.provider.clone(), context.memory);
        self.generator = Some((key, context));
        Ok(Some(info))
    }

    pub(crate) fn prepare(
        &mut self,
        list: &ID3D12GraphicsCommandList,
        f: &Frame,
        flags: u32,
    ) -> Result<(), String> {
        let key = ProxyKey { size: f.size, render: f.render, format: f.format, flags };
        let context = matching_generator(&self.generator, key)
            .ok_or_else(|| "no matching frame generation context for preparation".to_owned())?;
        self.swap_chain = f.swap_chain;
        // `Context::prepare` configures the swap-chain callback before dispatching
        // preparation; mark armed first so a dispatch failure after configure still
        // detaches the callback and drains via `disable`.
        self.armed = true;
        if let Err(err) = context.prepare(list, f, true) {
            self.disable(f.swap_chain);
            return Err(err);
        }
        Ok(())
    }

    pub(crate) fn is_armed(&self) -> bool {
        self.armed
    }

    /// Registers (or clears) a backbuffer-sized premultiplied-alpha UI surface
    /// in `NON_PIXEL_SHADER_RESOURCE | PIXEL_SHADER_RESOURCE`
    /// (`STATE_PIXEL_COMPUTE_READ`, `UI_PREMUL_ALPHA | UI_DOUBLE_BUFFER`).
    pub(crate) fn register_ui(&mut self, ui: Option<&ID3D12Resource>) -> bool {
        if ui.is_none() && !self.ui_registered {
            return true;
        }
        let Some(api) = ffx::api(ffx::Library::Amd).filter(|_| !self.handle.is_null()) else {
            self.ui_registered = false;
            return ui.is_none();
        };
        let (ui_resource, flags) = match ui {
            Some(tex) => (ffx::resource(tex, ffx::STATE_PIXEL_COMPUTE_READ), UI_PREMUL_ALPHA | UI_DOUBLE_BUFFER),
            None => (Resource::NONE, 0),
        };
        let desc = RegisterUiDesc { header: Header::new(REGISTER_UI_RESOURCE), ui_resource, flags };
        // SAFETY: live proxy context; `UI_DOUBLE_BUFFER` copies `ui_resource` inside `Present()`.
        let result = unsafe { (api.configure)(&mut self.handle, &desc.header) };
        if result == OK {
            self.ui_registered = ui.is_some();
            if ui.is_some() {
                static ONCE: std::sync::Once = std::sync::Once::new();
                ONCE.call_once(|| {
                    tracing::info!("FSR proxy: separate premultiplied UI composition active (LARP_FSR_PROXY_UI=0 to blend on backbuffer)");
                });
            }
            true
        } else {
            if ui.is_some() {
                static WARNED: std::sync::Once = std::sync::Once::new();
                WARNED.call_once(|| {
                    tracing::warn!(result, "FSR proxy: RegisterUiResource failed; blending UI onto backbuffer (said once)");
                });
            } else {
                static UNREG_WARNED: std::sync::Once = std::sync::Once::new();
                UNREG_WARNED.call_once(|| {
                    tracing::warn!(result, "FSR proxy: RegisterUiResource(None) failed; retaining registered state for retry (said once)");
                });
            }
            false
        }
    }

    pub(crate) fn disable(&mut self, swap_chain: *mut c_void) {
        self.register_ui(None);
        if !self.armed {
            return;
        }
        let Some(api) = ffx::api(ffx::Library::Amd) else {
            self.armed = false;
            return;
        };
        if let Some((_, generator)) = self.generator.as_ref()
            && !swap_chain.is_null()
        {
            let config = Configure {
                header: Header::new(ffx::CONFIGURE_FRAMEGENERATION), swap_chain,
                present_callback: std::ptr::null(), present_callback_context: std::ptr::null_mut(),
                generation_callback: std::ptr::null(), generation_callback_context: std::ptr::null_mut(),
                enabled: false, allow_async: false, hudless: Resource::NONE, flags: 0,
                only_generated: false, rect: [0; 4], frame: generator.next.fetch_add(1, Relaxed),
            };
            let mut gen_handle = generator.handle;
            // SAFETY: live generator context and proxy swap chain; detaches callback first.
            unsafe { (api.configure)(&mut gen_handle, &config.header) };
        }
        if !self.handle.is_null() {
            // SAFETY: drains any pending interpolated presentation on the proxy thread.
            unsafe { (api.dispatch)(&mut self.handle, &mut Header::new(WAIT_FOR_PRESENTS)) };
        }
        self.armed = false;
    }
}

impl Drop for Proxy {
    fn drop(&mut self) {
        self.disable(self.swap_chain);
        if let Some(api) = ffx::api(ffx::Library::Amd).filter(|_| !self.handle.is_null()) {
            // Drain and destroy the proxy swap-chain context BEFORE `self.generator` drops.
            // SAFETY: `self.handle` is a live swap-chain context; callbacks were detached above.
            unsafe {
                (api.dispatch)(&mut self.handle, &mut Header::new(WAIT_FOR_PRESENTS));
                (api.destroy)(&mut self.handle, std::ptr::null());
            }
            self.handle = std::ptr::null_mut();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn incomplete_prepare_drain_defers_replacement_before_touching_the_proxy() {
        use crate::slfg::Drained;

        // With no native handles, disabling still clears both registrations.
        // A deferred change must leave even that first step to the caller.
        let mut proxy = Proxy {
            handle: std::ptr::null_mut(),
            swap_chain: std::ptr::null_mut(),
            generator: None,
            armed: true,
            ui_registered: true,
        };
        for outcome in [Drained::TimedOut, Drained::Failed, Drained::DeviceRemoved] {
            let result = proxy.ensure_generator(
                [1920, 1080], [1280, 720], DXGI_FORMAT_R16G16B16A16_FLOAT, 0, std::ptr::null_mut(), outcome,
            );
            assert_eq!(result, Ok(None), "{outcome:?}");
            assert!(proxy.armed && proxy.ui_registered);
        }
        proxy.disable(std::ptr::null_mut());
        assert!(!proxy.armed && !proxy.ui_registered);
    }

    #[test]
    fn preparation_can_only_borrow_the_matching_generator() {
        let key = |flags| ProxyKey {
            size: [1920, 1080], render: [1280, 720], format: DXGI_FORMAT_R16G16B16A16_FLOAT, flags,
        };
        let generator = Some((key(1), 42));
        assert_eq!(matching_generator(&generator, key(2)), None);
        assert_eq!(matching_generator(&generator, key(1)), Some(&42));
        assert_eq!(matching_generator::<u32>(&None, key(1)), None);
    }

    /// A 64x64 texture of `format` on the machine's device, else on the
    /// software one; none where there is neither.
    fn texture(format: DXGI_FORMAT, flags: windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_FLAGS) -> Option<ID3D12Resource> {
        use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
        use windows::Win32::Graphics::Direct3D12::*;
        use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;
        use windows::Win32::Graphics::Dxgi::{CreateDXGIFactory1, IDXGIAdapter, IDXGIFactory4};
        let mut device: Option<ID3D12Device> = None;
        // SAFETY: plain creation, into an out pointer of ours.
        if unsafe { D3D12CreateDevice(None, D3D_FEATURE_LEVEL_11_0, &mut device) }.is_err() {
            // SAFETY: plain queries and creation, as above.
            unsafe {
                let warp: IDXGIAdapter = CreateDXGIFactory1::<IDXGIFactory4>().ok()?.EnumWarpAdapter().ok()?;
                D3D12CreateDevice(&warp, D3D_FEATURE_LEVEL_11_0, &mut device).ok()?;
            }
        }
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: 64,
            Height: 64,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: format,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Flags: flags,
            ..Default::default()
        };
        let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
        let mut made: Option<ID3D12Resource> = None;
        // SAFETY: a live device and a description that outlives the call.
        unsafe { device?.CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COMMON, None, &mut made) }
            .unwrap_or_else(|e| panic!("a texture of {format:?}: {e}"));
        made
    }

    /// The frame's copies are typeless where the title's host textures are,
    /// and reach the preparation under the format their slot is read in.
    #[test]
    fn typeless_inputs_reach_the_preparation_typed() {
        use windows::Win32::Graphics::Direct3D12::{D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL as DEPTH_STENCIL, D3D12_RESOURCE_FLAG_NONE as NONE};
        use windows::Win32::Graphics::Dxgi::Common::*;
        // `FfxApiSurfaceFormat` (ffx_api_types.h): R16G16B16A16_FLOAT 4,
        // R32G32_FLOAT 6, R32_UINT 8, R16G16_FLOAT 18, R16_UNORM 23,
        // R32_FLOAT 28.
        for (depth, want_depth, vectors, want_vectors) in [
            (DXGI_FORMAT_R32_TYPELESS, 28, DXGI_FORMAT_R16G16_TYPELESS, 18),
            (DXGI_FORMAT_R32G8X24_TYPELESS, 28, DXGI_FORMAT_R16G16B16A16_TYPELESS, 4),
            (DXGI_FORMAT_R24G8_TYPELESS, 8, DXGI_FORMAT_R32G32_TYPELESS, 6),
            (DXGI_FORMAT_R16_TYPELESS, 23, DXGI_FORMAT_R16G16_FLOAT, 18),
            (DXGI_FORMAT_D32_FLOAT, 28, DXGI_FORMAT_R16G16B16A16_FLOAT, 4),
        ] {
            let (Some(d), Some(v)) = (texture(depth, DEPTH_STENCIL), texture(vectors, NONE)) else {
                eprintln!("skipped: no D3D12 device, not even the software one");
                return;
            };
            let got = inputs(&d, &v);
            assert_eq!(got.map(|r| r.description.format), [want_depth, want_vectors], "{depth:?} and {vectors:?}");
            assert_eq!(got.map(|r| r.resource), [d.as_raw(), v.as_raw()]);
            assert_eq!(got.map(|r| r.state), [ffx::STATE_COMPUTE_READ; 2]);
        }
    }

    /// A typeless picture is named by the swap chain's format, a typed one
    /// keeps its own.
    #[test]
    fn a_typeless_picture_takes_the_swap_chains_format() {
        use windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_FLAG_NONE as NONE;
        use windows::Win32::Graphics::Dxgi::Common::*;
        // R16G16B16A16_FLOAT 4, R8G8B8A8_UNORM 10, R10G10B10A2_UNORM 17.
        for (made, shown, want) in [
            (DXGI_FORMAT_R8G8B8A8_TYPELESS, DXGI_FORMAT_R8G8B8A8_UNORM, 10),
            (DXGI_FORMAT_R10G10B10A2_TYPELESS, DXGI_FORMAT_R10G10B10A2_UNORM, 17),
            (DXGI_FORMAT_R16G16B16A16_FLOAT, DXGI_FORMAT_R8G8B8A8_UNORM, 4),
        ] {
            let Some(t) = texture(made, NONE) else {
                eprintln!("skipped: no D3D12 device, not even the software one");
                return;
            };
            assert_eq!(picture(&t, ffx::STATE_COMPUTE_READ, shown).description.format, want, "{made:?} shown as {shown:?}");
        }
    }

    #[test]
    fn pick_swap_chain_version_prefers_4_x_and_falls_back_to_newest() {
        let both = vec![(1, "4.0.1".to_owned()), (2, "4.0.0".to_owned()), (3, "3.1.7".to_owned())];
        assert_eq!(pick_swap_chain_version(&both), Some((1, "4.0.1")));
        let future = vec![(50, "4.1.0".to_owned()), (2, "4.0.0".to_owned())];
        assert_eq!(pick_swap_chain_version(&future), Some((50, "4.1.0")));
        let rdna4_reordered = vec![(3, "3.1.7".to_owned()), (2, "4.0.0".to_owned())];
        assert_eq!(pick_swap_chain_version(&rdna4_reordered), Some((2, "4.0.0")));
        let rdna3 = vec![(9, "3.1.7".to_owned()), (10, "3.1.6".to_owned())];
        assert_eq!(pick_swap_chain_version(&rdna3), Some((9, "3.1.7")));
        assert_eq!(pick_swap_chain_version(&[]), None);
    }

    #[test]
    fn swap_chain_version_descs_requests_3_1_7_provider_id_with_header_abi_intact() {
        let rdna2_or_3 = vec![(0x0003_0001_0007, "3.1.7".to_owned()), (0x0003_0001_0006, "3.1.6".to_owned())];
        let (header_ver, override_ver, name) = swap_chain_version_descs(&rdna2_or_3).expect("3.1.7 selected");
        assert_eq!(name, "3.1.7");
        // CreateVersion carries the compile-time header struct ABI (`4.0.0`), never the truncated provider ID.
        assert_eq!(header_ver.header.kind, SWAP_CHAIN_VERSION);
        assert_eq!(header_ver.version, SWAP_CHAIN_HEADERS_VERSION);
        // ffxOverrideVersion carries the full opaque 64-bit provider versionId from QUERY_GET_VERSIONS.
        assert_eq!(override_ver.header.kind, ffx::OVERRIDE_VERSION);
        assert_eq!(override_ver.version, 0x0003_0001_0007);

        let rdna4 = vec![(0x0003_0001_0007, "3.1.7".to_owned()), (0x0004_0000_0000, "4.0.0".to_owned())];
        let (header_ver, override_ver, name) = swap_chain_version_descs(&rdna4).expect("4.0.0 selected");
        assert_eq!(name, "4.0.0");
        assert_eq!(header_ver.version, SWAP_CHAIN_HEADERS_VERSION);
        assert_eq!(override_ver.version, 0x0004_0000_0000);

        assert!(swap_chain_version_descs(&[]).is_none());
    }

    #[test]
    fn proxy_setting_is_opt_in_and_native_amd_only() {
        // Default off everywhere pending RDNA 2 / RDNA 4 soak coverage.
        assert!(!parse_proxy_setting(None, true, false));
        assert!(!parse_proxy_setting(None, false, false));
        assert!(!parse_proxy_setting(None, true, true));
        assert!(!parse_proxy_setting(None, false, true));
        for off in ["", "   ", "0", " 0 ", "off", "OFF", "false", "no", "maybe"] {
            assert!(!parse_proxy_setting(Some(off), true, false), "off={off:?}");
        }
        // Opt-in enables only on native Windows AMD (`is_amd && !on_wine`).
        for on in ["1", " 1 ", "on", "ON", "true", "yes"] {
            assert!(parse_proxy_setting(Some(on), true, false), "on={on:?}");
            assert!(!parse_proxy_setting(Some(on), false, false), "non-amd={on:?}");
            assert!(!parse_proxy_setting(Some(on), true, true), "wine-amd={on:?}");
            assert!(!parse_proxy_setting(Some(on), false, true), "wine-other={on:?}");
        }
    }
}
