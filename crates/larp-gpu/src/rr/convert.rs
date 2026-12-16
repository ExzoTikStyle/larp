//! The guides DLSS Ray Reconstruction reads, made from the title's G-buffer
//! by one compute pass of ours ahead of the upscaler's dispatch, in the
//! title's list ([`record`]) or in one that runs just ahead of it
//! ([`Prelude`]): diffuse albedo, specular albedo, and the world-space normal
//! with the roughness in its alpha, three RGBA16F textures at the render
//! size. A prelude whose targets cannot be read at its submission writes the
//! guides' defaults instead ([`CLEAR_ONLY`]): the evaluation behind it reads
//! them whatever became of the targets, and guides just made hold nothing.
//!
//! No specular hit distance (the title's G-buffer has none shown to be
//! one) and no current-frame colour bias mask.
//!
//! The pass's root signature, pipeline and descriptor heap are made once,
//! at the first pass; a failure is said once and every later frame goes
//! without guides ([`super::Fallback::Conversion`]). Its views live in a
//! ring of [`RING`] slots of one shader-visible heap: a slot is taken only
//! when no list still holds it, and with every slot held the frame goes
//! without guides ([`super::Fallback::RingFull`]); the ring never grows.
//! The guides rest in the common layout, which holds the upscaler's read,
//! and are taken to the unordered access layout and back around the pass.
//!
//! The guides are made only while the card has room for them and something
//! besides ([`admit`]), and go even on skipped frames when it runs out
//! ([`check_pressure`]). They are made with no lock
//! held, so what lets them go meanwhile also refuses the ones being made
//! ([`GuidesState`]).

use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::sync::{Arc, Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::core::Interface;

use super::Fallback;
use crate::barriers::{
    ACCESS_UNORDERED_ACCESS, Global, LAYOUT_COMMON, ReadBracket, Texture, WHOLE,
};
use crate::host::HostList;
use crate::resource::HostTexture;

/// The pass: three reads of the title's targets (albedo, normals with
/// gloss, specular), three writes of the guides.
const SOURCE: &str = r#"
cbuffer Constants : register(b0)
{
    uint width;
    uint height;
    float nov;
    uint has_camera;
    float3 right;
    float scale_x;
    float3 up;
    float scale_y;
    float3 back;
    uint flags;
};

static const uint DECODE_SRGB = 1;
static const uint CLEAR_ONLY = 2;

Texture2D<float4> albedo_in : register(t0);
Texture2D<float4> normals_rough_in : register(t1);
Texture2D<float4> specular_in : register(t2);
RWTexture2D<float4> albedo_out : register(u0);
RWTexture2D<float4> specular_out : register(u1);
RWTexture2D<float4> normals_out : register(u2);

// The inverse of the sRGB transfer function (IEC 61966-2-1), as an sRGB
// view's read applies it.
float3 srgb_to_linear(float3 c)
{
    return c <= 0.04045 ? c / 12.92 : pow(max(c + 0.055, 0.0) / 1.055, 2.4);
}

// The normal's 24 bits from three UNORM bytes (green lowest), X in the
// low 12 bits and Y in the high 12, each mapped to [-1, 1], then the
// octahedron's lower half folded back.
float3 oct24(float3 gba)
{
    uint3 b = (uint3)round(saturate(gba) * 255.0);
    uint p = b.x | (b.y << 8) | (b.z << 16);
    float2 e = float2(p & 0xfff, (p >> 12) & 0xfff) / 2047.5 - 1.0;
    float3 n = float3(e, 1.0 - abs(e.x) - abs(e.y));
    if (n.z < 0.0)
    {
        n.xy = (1.0 - abs(n.yx)) * float2(n.x >= 0.0 ? 1.0 : -1.0, n.y >= 0.0 ? 1.0 : -1.0);
    }
    float length_squared = dot(n, n);
    return length_squared > 1e-12 ? n * rsqrt(length_squared) : float3(0.0, 0.0, 1.0);
}

// NVIDIA's DLSS-RR integration guide, appendix "Specular Albedo
// Calculation" [Ray Tracing Gems, chapter 32]. One change: the guide takes
// abs(NoV) alone; the saturate keeps a unit dot product that rounds past 1
// inside the range the fit was made over.
float3 EnvBRDFApprox2(float3 SpecularColor, float alpha, float NoV)
{
    NoV = saturate(abs(NoV));
    float4 X;
    X.x = 1.f;
    X.y = NoV;
    X.z = NoV * NoV;
    X.w = NoV * X.z;
    float4 Y;
    Y.x = 1.f;
    Y.y = alpha;
    Y.z = alpha * alpha;
    Y.w = alpha * Y.z;
    float2x2 M1 = float2x2(0.99044f, -1.28514f, 1.29678f, -0.755907f);
    float3x3 M2 = float3x3(1.f, 2.92338f, 59.4188f, 20.3225f, -27.0302f, 222.592f, 121.563f, 626.13f, 316.627f);
    float2x2 M3 = float2x2(0.0365463f, 3.32707, 9.0632f, -9.04756);
    float3x3 M4 = float3x3(1.f, 3.59685f, -1.36772f, 9.04401f, -16.3174f, 9.22949f, 5.56589f, 19.7886f, -20.2123f);
    float bias = dot(mul(M1, X.xy), Y.xy) * rcp(dot(mul(M2, X.xyw), Y.xyw));
    float scale = dot(mul(M3, X.xy), Y.xy) * rcp(dot(mul(M4, X.xzw), Y.xyw));
    // This is a hack for specular reflectance of 0
    bias *= saturate(SpecularColor.g * 50.0);
    return mad(SpecularColor, max(0, scale), max(0, bias));
}

// The guides' defaults, for a pixel with no surface.
void write_defaults(uint2 at)
{
    albedo_out[at] = float4(0.5, 0.5, 0.5, 1.0);
    specular_out[at] = float4(0.0, 0.0, 0.0, 1.0);
    normals_out[at] = float4(0.0, 0.0, 0.0, 0.0);
}

[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= width || id.y >= height)
    {
        return;
    }
    // Ahead of every read: the views of the targets are null then.
    if ((flags & CLEAR_ONLY) != 0)
    {
        write_defaults(id.xy);
        return;
    }
    int3 at = int3(id.xy, 0);
    float4 albedo = albedo_in.Load(at);
    float4 normal_texel = normals_rough_in.Load(at);
    float4 specular = specular_in.Load(at);
    // Sky, or a pixel the pass never wrote.
    if (!any(normal_texel) && !any(albedo) && !any(specular))
    {
        write_defaults(id.xy);
        return;
    }
    float3 n = oct24(normal_texel.gba);
    float roughness = 1.0 - normal_texel.r;
    float n_dot_v = nov;
    if (has_camera != 0)
    {
        float2 ndc = float2(((float)id.x + 0.5) / width * 2.0 - 1.0, 1.0 - ((float)id.y + 0.5) / height * 2.0);
        float3 ray = normalize(ndc.x / scale_x * right + ndc.y / scale_y * up - back);
        n_dot_v = dot(n, -ray);
    }
    float3 x2 = specular.rgb * specular.rgb;
    float3 f0 = x2 * (2.0 - x2);
    albedo_out[id.xy] = float4((flags & DECODE_SRGB) != 0 ? srgb_to_linear(albedo.rgb) : albedo.rgb, 1.0);
    specular_out[id.xy] = float4(EnvBRDFApprox2(f0, roughness * roughness, n_dot_v), 1.0);
    normals_out[id.xy] = float4(n, roughness);
}
"#;

/// Pixels to a group along each side (the shader's `numthreads`).
const GROUP: u32 = 8;

/// The guides, in the order of the shader's writes (u0, u1, u2) and of
/// their names.
const GUIDES: [&str; 3] = ["Diffuse Albedo", "Specular Albedo", "Normals Roughness"];
/// The guides' format and its bytes a pixel.
const GUIDE_FORMAT: DXGI_FORMAT = DXGI_FORMAT_R16G16B16A16_FLOAT;
const GUIDE_BYTES: u64 = 8;

/// Views a pass writes: three reads, then three writes.
const VIEWS: usize = 6;
/// Slots of views in the ring: passes whose lists may be in flight at once.
const RING: usize = 8;

/// The cosine between the normal and the view where the camera is not
/// known: looking straight at the surface.
const NOV_WITHOUT_CAMERA: f32 = 1.0;

/// The shader's `flags`. The albedo read is still sRGB-encoded: decode it.
const DECODE_SRGB: u32 = 1;
/// The shader's `flags`. Write the guides' defaults and read nothing.
const CLEAR_ONLY: u32 = 2;

/// The shader's constants (`cbuffer Constants`), in its packing: each
/// `float3` starts a 16-byte register and the scalar after it fills it.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
struct Constants {
    width: u32,
    height: u32,
    nov: f32,
    has_camera: u32,
    right: [f32; 3],
    scale_x: f32,
    up: [f32; 3],
    scale_y: f32,
    back: [f32; 3],
    flags: u32,
}

/// The constants' 32-bit values.
const CONSTANTS: u32 = (size_of::<Constants>() / 4) as u32;
const _: () = assert!(CONSTANTS == 16);
const _: () = assert!(std::mem::offset_of!(Constants, right) == 16);
const _: () = assert!(std::mem::offset_of!(Constants, scale_x) == 28);
const _: () = assert!(std::mem::offset_of!(Constants, up) == 32);
const _: () = assert!(std::mem::offset_of!(Constants, scale_y) == 44);
const _: () = assert!(std::mem::offset_of!(Constants, back) == 48);
const _: () = assert!(std::mem::offset_of!(Constants, flags) == 60);

/// The camera of the frame, for each pixel's view ray: its right, up and
/// back axes in world space and the projection's scale of x and y.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Camera {
    pub(super) right: [f32; 3],
    pub(super) up: [f32; 3],
    pub(super) back: [f32; 3],
    pub(super) scale: [f32; 2],
}

impl Camera {
    /// The camera of the upscaler's dispatch.
    pub(super) fn of(view: &crate::dlssfg::DispatchView) -> Camera {
        Camera {
            right: view.right,
            up: view.up,
            back: view.back,
            scale: view.scale,
        }
    }
}

/// The constants for a pass over `render` pixels, with the camera if it is
/// known, whose albedo is read sRGB-encoded (`decode_srgb`) or linear.
fn constants(render: [u32; 2], camera: Option<Camera>, decode_srgb: bool) -> Constants {
    let c = camera.unwrap_or(Camera {
        right: [0.0; 3],
        up: [0.0; 3],
        back: [0.0; 3],
        scale: [1.0; 2],
    });
    Constants {
        width: render[0],
        height: render[1],
        nov: NOV_WITHOUT_CAMERA,
        has_camera: u32::from(camera.is_some()),
        right: c.right,
        scale_x: c.scale[0],
        up: c.up,
        scale_y: c.scale[1],
        back: c.back,
        flags: if decode_srgb { DECODE_SRGB } else { 0 },
    }
}

/// The constants for a pass over `render` pixels that writes the guides'
/// defaults.
fn clear_constants(render: [u32; 2]) -> Constants {
    Constants {
        flags: CLEAR_ONLY,
        ..constants(render, None, false)
    }
}

/// The title's targets a pass reads.
const READS: usize = super::gbuffer::READ;

/// The title's targets of one pass (albedo, normals with gloss, specular) as
/// the conversion reads them.
#[derive(Clone)]
pub(super) struct Reads {
    pub(super) textures: [Arc<HostTexture>; READS],
    /// The view each is read through ([`read_view`]).
    pub(super) views: [D3D12_SHADER_RESOURCE_VIEW_DESC; READS],
    /// The albedo's view gives its sRGB-encoded values as they are: the
    /// conversion decodes them.
    pub(super) decode_srgb: bool,
}

/// The barriers ahead of and behind the pass for the host textures it reads
/// that are in a layout no compute shader reads, each texture once: two of
/// the title's targets may stand for one.
#[derive(Default)]
pub(super) struct Brackets([Option<(usize, [Texture; 2])>; READS]);

impl Brackets {
    /// The barriers that take `texture` from `layout` to the read and back.
    pub(super) fn add(&mut self, texture: &HostTexture, layout: u32) -> Result<(), Fallback> {
        let pair =
            crate::barriers::bracket_compute_read(texture, layout).ok_or(Fallback::Layout)?;
        self.add_pair(texture.texture.as_raw() as usize, pair);
        Ok(())
    }

    /// The barriers `pair` for the host texture at `host`, unless it has its
    /// own already: a second transition would name a layout it left.
    fn add_pair(&mut self, host: usize, pair: [Texture; 2]) {
        if self.0.iter().flatten().any(|&(h, _)| h == host) {
            return;
        }
        if let Some(free) = self.0.iter_mut().find(|slot| slot.is_none()) {
            *free = Some((host, pair));
        }
    }

    /// Those ahead of the pass (0) or behind it (1).
    fn side(&self, side: usize) -> impl Iterator<Item = Texture> + '_ {
        self.0.iter().flatten().map(move |(_, pair)| pair[side])
    }
}

/// What a pass converts ([`record`], [`ahead`]).
pub(super) struct Pass<'a> {
    pub(super) render: [u32; 2],
    /// The frame it is recorded in, for how long a failed making of the
    /// guides is not tried again.
    pub(super) frame: u64,
    pub(super) reads: &'a Reads,
    /// The dispatch's camera, if it is known.
    pub(super) camera: Option<Camera>,
}

/// The texels' bytes of the three guides for `width` x `height` pixels: None
/// for an empty size, one past the host's largest 2D texture, or one whose
/// bytes overflow.
fn guide_bytes([width, height]: [u32; 2]) -> Option<u64> {
    let side = 1..=D3D12_REQ_TEXTURE2D_U_OR_V_DIMENSION;
    if !side.contains(&width) || !side.contains(&height) {
        return None;
    }
    u64::from(width)
        .checked_mul(u64::from(height))?
        .checked_mul(GUIDE_BYTES)?
        .checked_mul(GUIDES.len() as u64)
}

/// The card's bytes the guides take, where the device says `each` for one
/// of them: the texels' `bytes` in whole placements for a device that gives
/// no size (all ones, or 0).
fn placed_bytes(each: u64, bytes: u64) -> u64 {
    if each == 0 || each == u64::MAX {
        let placement = u64::from(D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT) * GUIDES.len() as u64;
        return bytes.div_ceil(placement).saturating_mul(placement);
    }
    each.saturating_mul(GUIDES.len() as u64)
}

/// One guide of `render` pixels.
fn guide_desc([width, height]: [u32; 2]) -> D3D12_RESOURCE_DESC {
    D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Alignment: 0,
        Width: u64::from(width),
        Height: height,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: GUIDE_FORMAT,
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
        Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
    }
}

/// With less than this free on the card besides the guides, none are made:
/// what the title streams in the next seconds goes first.
const ROOM_TO_MAKE: u64 = 512 << 20;
/// With less than this free the guides there are go.
const ROOM_TO_KEEP: u64 = 256 << 20;
/// Frames until guides that could not be made are tried again.
const RETRY_AFTER: u64 = 120;

fn under_pressure(headroom: Option<u64>) -> bool {
    headroom.is_some_and(|room| room < ROOM_TO_KEEP)
}

/// The ring's slots, each free while no list holds its token: the state
/// [`RingState::acquire`] takes a slot from, testable without a device.
struct RingState {
    tokens: [Arc<()>; RING],
    cursor: usize,
}

impl RingState {
    fn new() -> Self {
        RingState {
            tokens: std::array::from_fn(|_| Arc::new(())),
            cursor: 0,
        }
    }

    /// The first free slot from the cursor on, and its token, which keeps
    /// it taken until dropped; None when every slot is taken.
    fn acquire(&mut self) -> Option<(usize, Arc<()>)> {
        // Only this method clones a token, under the ring's lock: a count
        // of one cannot rise behind the check.
        let idx = (0..RING)
            .map(|k| (self.cursor + k) % RING)
            .find(|&i| Arc::strong_count(&self.tokens[i]) == 1)?;
        // Acquire: pairs with Arc::drop's Release decrement on the thread that
        // reset the last list using this slot.
        std::sync::atomic::fence(std::sync::atomic::Ordering::Acquire);
        self.cursor = (idx + 1) % RING;
        Some((idx, Arc::clone(&self.tokens[idx])))
    }
}

/// The guides (`T`) of a render size, as far as there are any.
enum GuideSlot<T> {
    Empty,
    /// One caller makes them now, with no lock held; `bytes`: what they take.
    Allocating {
        size: [u32; 2],
        bytes: u64,
    },
    Ready {
        size: [u32; 2],
        textures: T,
    },
    /// Their making failed in frame `at`; `low`: the card had no room for
    /// them since.
    Failed {
        size: [u32; 2],
        at: u64,
        low: bool,
    },
}

/// The guides kept, and how often they were let go. Guides made while they
/// were let go are not kept: who makes them reads `generation` before and
/// finds another one behind ([`GuidesState::begin`], [`GuidesState::finish`]).
///
/// What a method gives back holds textures, whose last release is a host
/// call: the caller drops it once it has left the state's lock.
struct GuidesState<T> {
    generation: u64,
    slot: GuideSlot<T>,
}

/// What [`GuidesState::begin`] found.
enum Begun<T> {
    /// The guides there are.
    Kept(T),
    /// None: the caller makes them, for `generation`, and says how it went
    /// ([`GuidesState::finish`]). `old`: what they take the place of.
    Make { generation: u64, old: GuideSlot<T> },
}

impl<T: Clone> GuidesState<T> {
    const fn new() -> Self {
        GuidesState {
            generation: 0,
            slot: GuideSlot::Empty,
        }
    }

    /// Lets go of what there is and of what is being made.
    fn release(&mut self) -> GuideSlot<T> {
        self.generation = self.generation.wrapping_add(1);
        std::mem::replace(&mut self.slot, GuideSlot::Empty)
    }

    fn ready(&self, render: [u32; 2]) -> bool {
        matches!(&self.slot, GuideSlot::Ready { size, .. } if *size == render)
    }

    /// Whether a pass of `frame` at `render` pixels has guides here or may
    /// make them, where they take `bytes` and `headroom` bytes of the card
    /// are free (`None`: not known, which is no sign of a full card). Guides
    /// the card has no room for any more are let go, made or being made.
    ///
    /// Refused for want of room ([`Fallback::Budget`]), it is asked anew at
    /// the next frame. A making that failed is tried again after
    /// [`RETRY_AFTER`] frames, once the card has room after it had none, or
    /// at another size. One that is under way is another caller's.
    fn admitted(
        &mut self,
        render: [u32; 2],
        bytes: u64,
        headroom: Option<u64>,
        frame: u64,
    ) -> (Result<(), Fallback>, GuideSlot<T>) {
        let room = headroom.is_none_or(|room| room >= bytes.saturating_add(ROOM_TO_MAKE));
        match &mut self.slot {
            GuideSlot::Ready { size, .. } if *size == render => {
                if under_pressure(headroom) {
                    (Err(Fallback::Budget), self.release())
                } else {
                    (Ok(()), GuideSlot::Empty)
                }
            }
            // What they take may not be off the card's free bytes yet.
            GuideSlot::Allocating { bytes, .. } => {
                if headroom.is_some_and(|room| room < bytes.saturating_add(ROOM_TO_KEEP)) {
                    (Err(Fallback::Budget), self.release())
                } else {
                    (Err(Fallback::Conversion), GuideSlot::Empty)
                }
            }
            GuideSlot::Failed { size, at, low } if *size == render => {
                *low |= !room;
                if !room {
                    (Err(Fallback::Budget), GuideSlot::Empty)
                } else if *low || frame.abs_diff(*at) >= RETRY_AFTER {
                    (Ok(()), std::mem::replace(&mut self.slot, GuideSlot::Empty))
                } else {
                    (Err(Fallback::Conversion), GuideSlot::Empty)
                }
            }
            // Those of another size are of no more use either way.
            _ if room => (Ok(()), std::mem::replace(&mut self.slot, GuideSlot::Empty)),
            _ => (Err(Fallback::Budget), self.release()),
        }
    }

    /// A pass at `render` pixels that was let through asks for its guides:
    /// those there are, or word to make them, which take `bytes`. `active`:
    /// ray reconstruction runs, read under the state's lock.
    fn begin(&mut self, active: bool, render: [u32; 2], bytes: u64) -> Result<Begun<T>, Fallback> {
        if !active {
            return Err(Fallback::Stopped);
        }
        match &self.slot {
            GuideSlot::Ready { size, textures } if *size == render => {
                Ok(Begun::Kept(textures.clone()))
            }
            GuideSlot::Allocating { .. } => Err(Fallback::Conversion),
            _ => Ok(Begun::Make {
                generation: self.generation,
                old: std::mem::replace(
                    &mut self.slot,
                    GuideSlot::Allocating {
                        size: render,
                        bytes,
                    },
                ),
            }),
        }
    }

    /// The caller told to make guides ([`Begun::Make`]) made them (`made`),
    /// or could not: they are kept, or that it failed, unless they were let
    /// go or turned off meanwhile. The caller has them back then to drop, in
    /// the answer's other half.
    fn finish(
        &mut self,
        active: bool,
        generation: u64,
        render: [u32; 2],
        frame: u64,
        made: Option<T>,
    ) -> (Result<T, Fallback>, Option<T>) {
        let reserved = self.generation == generation
            && matches!(self.slot, GuideSlot::Allocating { size, .. } if size == render);
        if !reserved {
            return (Err(Fallback::Stopped), made);
        }
        if !active {
            self.slot = GuideSlot::Empty;
            return (Err(Fallback::Stopped), made);
        }
        match made {
            Some(textures) => {
                self.slot = GuideSlot::Ready {
                    size: render,
                    textures: textures.clone(),
                };
                (Ok(textures), None)
            }
            None => {
                self.slot = GuideSlot::Failed {
                    size: render,
                    at: frame,
                    low: false,
                };
                (Err(Fallback::Conversion), None)
            }
        }
    }
}

/// The three guides for one render size together with an immutable
/// 6-descriptor shader-visible heap (three null SRVs + three UAVs of these
/// guides) populated once at creation. `CLEAR_ONLY` binds this heap directly
/// without acquiring or mutating any slot of the shared conversion ring.
struct GuideSet {
    clear_heap: ID3D12DescriptorHeap,
    clear_gpu: u64,
    textures: [ID3D12Resource; 3],
}

static GUIDES_KEPT: Mutex<GuidesState<Arc<GuideSet>>> = Mutex::new(GuidesState::new());

fn kept() -> std::sync::MutexGuard<'static, GuidesState<Arc<GuideSet>>> {
    GUIDES_KEPT.lock().unwrap_or_else(|e| e.into_inner())
}

/// What the pass records with, made once.
struct Made {
    root: ID3D12RootSignature,
    pipeline: ID3D12PipelineState,
    heap: ID3D12DescriptorHeap,
    cpu: usize,
    gpu: u64,
    step: u32,
    ring: Mutex<RingState>,
}

// SAFETY: D3D12 objects are free-threaded; the rest is behind its locks.
unsafe impl Send for Made {}
// SAFETY: as above.
unsafe impl Sync for Made {}

/// A slot of the ring's views, taken until this is dropped.
pub(crate) struct Slot {
    index: usize,
    _token: Arc<()>,
}

static MADE: OnceLock<Result<Made, String>> = OnceLock::new();

fn made(device: &ID3D12Device) -> Result<&'static Made, Fallback> {
    let made = MADE.get_or_init(|| {
        let made = Made::new(device);
        if let Err(e) = &made {
            tracing::warn!(
                "ray reconstruction: its guides' pass could not be made, so frames go without it this run: {e} (said once)"
            );
        }
        made
    });
    made.as_ref().map_err(|_| Fallback::Conversion)
}

impl Made {
    fn new(device: &ID3D12Device) -> Result<Made, String> {
        let kind = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
        let range = |kind, at| D3D12_DESCRIPTOR_RANGE {
            RangeType: kind,
            NumDescriptors: 3,
            BaseShaderRegister: 0,
            RegisterSpace: 0,
            OffsetInDescriptorsFromTableStart: at,
        };
        // t0-t2, then u0-u2.
        let ranges = [
            range(D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 0),
            range(D3D12_DESCRIPTOR_RANGE_TYPE_UAV, 3),
        ];
        let params = [
            crate::host::root_param_constants(0, CONSTANTS),
            D3D12_ROOT_PARAMETER {
                ParameterType: D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
                Anonymous: D3D12_ROOT_PARAMETER_0 {
                    DescriptorTable: D3D12_ROOT_DESCRIPTOR_TABLE {
                        NumDescriptorRanges: ranges.len() as u32,
                        pDescriptorRanges: ranges.as_ptr(),
                    },
                },
                ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
            },
        ];
        let desc = D3D12_ROOT_SIGNATURE_DESC {
            NumParameters: params.len() as u32,
            pParameters: params.as_ptr(),
            NumStaticSamplers: 0,
            pStaticSamplers: std::ptr::null(),
            Flags: D3D12_ROOT_SIGNATURE_FLAG_NONE,
        };
        let code = crate::host::compile(
            SOURCE,
            windows::core::s!("main"),
            windows::core::s!("cs_5_1"),
        )
        .map_err(|e| format!("its shader did not compile ({e})"))?;
        // SAFETY: the description points at the live parameters and ranges;
        // the blob's bytes are used before it is dropped; the pipeline's
        // description points at the live code and root signature through
        // the call; plain heap creation and queries.
        unsafe {
            let mut blob: Option<windows::Win32::Graphics::Direct3D::ID3DBlob> = None;
            D3D12SerializeRootSignature(&desc, D3D_ROOT_SIGNATURE_VERSION_1, &mut blob, None)
                .map_err(|e| format!("its root signature ({e})"))?;
            let blob = blob.ok_or("its root signature (no blob)")?;
            let bytes = std::slice::from_raw_parts(
                blob.GetBufferPointer().cast::<u8>(),
                blob.GetBufferSize(),
            );
            let root: ID3D12RootSignature = device
                .CreateRootSignature(0, bytes)
                .map_err(|e| format!("its root signature ({e})"))?;
            let pipeline: ID3D12PipelineState = device
                .CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                    pRootSignature: std::mem::transmute_copy(&root),
                    CS: D3D12_SHADER_BYTECODE {
                        pShaderBytecode: code.as_ptr().cast(),
                        BytecodeLength: code.len(),
                    },
                    ..Default::default()
                })
                .map_err(|e| format!("its pipeline ({e})"))?;
            let heap: ID3D12DescriptorHeap = device
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: kind,
                    NumDescriptors: (RING * VIEWS) as u32,
                    Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                    NodeMask: 0,
                })
                .map_err(|e| format!("its descriptor heap ({e})"))?;
            crate::host::name(&heap, || "Ray Reconstruction guide views".to_owned());
            Ok(Made {
                cpu: heap.GetCPUDescriptorHandleForHeapStart().ptr,
                gpu: heap.GetGPUDescriptorHandleForHeapStart().ptr,
                step: device.GetDescriptorHandleIncrementSize(kind),
                heap,
                root,
                pipeline,
                ring: Mutex::new(RingState::new()),
            })
        }
    }
}

/// The guides for `render`: those kept if they have its size, else new ones,
/// for a pass [`admit`] let through. The old ones are let go first; a list
/// that used them keeps them alive until it has run (it was given them,
/// [`reserve`]).
fn guides(
    device: &ID3D12Device,
    render: [u32; 2],
    frame: u64,
) -> Result<Arc<GuideSet>, Fallback> {
    let bytes = guide_bytes(render).ok_or(Fallback::Conversion)?;
    let begun = kept().begin(super::active(), render, bytes)?;
    let (generation, old) = match begun {
        Begun::Kept(textures) => return Ok(textures),
        Begun::Make { generation, old } => (generation, old),
    };
    drop(old);
    // Made with no lock held: creation is a host call.
    let made = make_guides(device, render);
    let (guides, unwanted) = kept().finish(super::active(), generation, render, frame, made);
    drop(unwanted);
    guides
}

/// Releases the cache even when this frame cannot use guides. Below the
/// keep threshold no new set can fit either, so skip device queries.
pub(super) fn check_pressure(headroom: Option<u64>) -> Result<(), Fallback> {
    if under_pressure(headroom) {
        release_targets();
        return Err(Fallback::Budget);
    }
    Ok(())
}

/// Whether a pass of `frame` at `render` pixels can have its guides, with
/// `headroom` bytes of the card free if that is known: the pass itself is
/// made, and its guides are there or may be made
/// ([`GuidesState::admitted`]). Guides the card has no room for any more are
/// let go here. Records nothing.
pub(super) fn admit(render: [u32; 2], headroom: Option<u64>, frame: u64) -> Result<(), Fallback> {
    let texels = guide_bytes(render).ok_or(Fallback::Conversion)?;
    let host = crate::host::host().ok_or(Fallback::Conversion)?;
    made(&host.device)?;
    let ready = kept().ready(render);
    // Asked only where guides are to be made, and with no lock held.
    let each = if ready {
        0
    } else {
        // SAFETY: a plain query on a live device.
        unsafe {
            host.device
                .GetResourceAllocationInfo(0, &[guide_desc(render)])
        }
        .SizeInBytes
    };
    let (verdict, old) = kept().admitted(render, placed_bytes(each, texels), headroom, frame);
    drop(old);
    verdict
}

/// The UAV description shared by every guide write descriptor.
fn guide_uav_desc() -> D3D12_UNORDERED_ACCESS_VIEW_DESC {
    D3D12_UNORDERED_ACCESS_VIEW_DESC {
        Format: GUIDE_FORMAT,
        ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
        Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
            Texture2D: D3D12_TEX2D_UAV {
                MipSlice: 0,
                PlaneSlice: 0,
            },
        },
    }
}

/// Three guides of `render` pixels in the common layout plus their immutable
/// `CLEAR_ONLY` descriptor heap, or None (said once).
fn make_guides(device: &ID3D12Device, render: [u32; 2]) -> Option<Arc<GuideSet>> {
    let [width, height] = render;
    let desc = guide_desc(render);
    let heap = D3D12_HEAP_PROPERTIES {
        Type: D3D12_HEAP_TYPE_DEFAULT,
        ..Default::default()
    };
    let mut made = Vec::with_capacity(GUIDES.len());
    for label in GUIDES {
        let mut texture: Option<ID3D12Resource> = None;
        // SAFETY: plain creation of a texture; the common state is the
        // common layout.
        let result = unsafe {
            device.CreateCommittedResource(
                &heap,
                D3D12_HEAP_FLAG_NONE,
                &desc,
                D3D12_RESOURCE_STATE_COMMON,
                None,
                &mut texture,
            )
        };
        let texture = match (result, texture) {
            (Ok(()), Some(t)) => t,
            (result, _) => {
                static SAID: AtomicBool = AtomicBool::new(false);
                if !SAID.swap(true, Relaxed) {
                    tracing::warn!(
                        guide = label,
                        width,
                        height,
                        "ray reconstruction: a guide could not be made, tried again in {RETRY_AFTER} frames: \
                         {result:?} (said once)"
                    );
                }
                return None;
            }
        };
        crate::hostmem::committed(crate::hostmem::Pool::RayReconstruction, &heap, &texture);
        crate::residency::set_resource(device, &texture, crate::residency::Priority::Critical);
        crate::host::name(&texture, || {
            format!("Ray Reconstruction {label} {width}x{height}")
        });
        made.push(texture);
    }
    let textures: [ID3D12Resource; 3] = made.try_into().ok()?;
    let kind = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
    // SAFETY: plain shader-visible descriptor heap creation on a live device.
    let clear_heap: ID3D12DescriptorHeap = match unsafe {
        device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
            Type: kind,
            NumDescriptors: VIEWS as u32,
            Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
            NodeMask: 0,
        })
    } {
        Ok(heap) => heap,
        Err(e) => {
            static SAID: AtomicBool = AtomicBool::new(false);
            if !SAID.swap(true, Relaxed) {
                tracing::warn!(
                    width,
                    height,
                    "ray reconstruction: clear descriptor heap could not be made, tried again in {RETRY_AFTER} frames: \
                     {e:?} (said once)"
                );
            }
            return None;
        }
    };
    crate::host::name(&clear_heap, || {
        format!("Ray Reconstruction clear views {width}x{height}")
    });
    let write = guide_uav_desc();
    let null = null_view();
    // SAFETY: `clear_heap` is newly created and not yet bound on any command
    // list; `textures` are live 2D RGBA16F UAV-capable resources kept co-owned
    // inside `GuideSet` for the full lifetime of `clear_heap`; null SRV views
    // specify an explicit format and 2D dimension.
    let clear_gpu = unsafe {
        let base = clear_heap.GetCPUDescriptorHandleForHeapStart().ptr;
        let step = device.GetDescriptorHandleIncrementSize(kind) as usize;
        for i in 0..READS {
            let at = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: base + i * step };
            device.CreateShaderResourceView(None::<&ID3D12Resource>, Some(&null), at);
        }
        for (i, guide) in textures.iter().enumerate() {
            let at = D3D12_CPU_DESCRIPTOR_HANDLE {
                ptr: base + (READS + i) * step,
            };
            device.CreateUnorderedAccessView(guide, None::<&ID3D12Resource>, Some(&write), at);
        }
        clear_heap.GetGPUDescriptorHandleForHeapStart().ptr
    };
    tracing::info!(
        size = format_args!("{width}x{height}"),
        mib = guide_bytes(render).unwrap_or(0) >> 20,
        "ray reconstruction: guides made for the render size"
    );
    Some(Arc::new(GuideSet {
        clear_heap,
        clear_gpu,
        textures,
    }))
}

/// Lets the kept guides go, forgets that their making failed, and refuses
/// the ones being made: lists that used them keep them alive until they have
/// run.
pub(super) fn release_targets() {
    let old = kept().release();
    drop(old);
}

/// How often the guides were let go.
#[cfg(test)]
pub(super) fn generation() -> u64 {
    kept().generation
}

/// The view description of one of the title's targets, the host texture
/// `resource`: a plain 2D texture of `render` pixels, its first level read
/// in `format`, which the texture takes
/// (`crate::resource::HeldTexture::allows_srv_format`). Err where it is no
/// such texture.
pub(super) fn read_view(
    resource: &ID3D12Resource,
    format: u32,
    render: [u32; 2],
) -> Result<D3D12_SHADER_RESOURCE_VIEW_DESC, Fallback> {
    // SAFETY: a live resource.
    let desc = unsafe { resource.GetDesc() };
    let plain = desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D
        && desc.DepthOrArraySize == 1
        && desc.SampleDesc.Count == 1
        && (desc.Width, desc.Height) == (u64::from(render[0]), render[1]);
    if !plain {
        return Err(Fallback::Conversion);
    }
    Ok(D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: DXGI_FORMAT(format as i32),
        ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
            Texture2D: D3D12_TEX2D_SRV {
                MostDetailedMip: 0,
                MipLevels: 1,
                ..Default::default()
            },
        },
    })
}

/// The view written for a target that is not read: of no texture, so neither
/// the shader nor the debug layer ever looks at the target behind it.
fn null_view() -> D3D12_SHADER_RESOURCE_VIEW_DESC {
    D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: DXGI_FORMAT_R8G8B8A8_UNORM,
        ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
            Texture2D: D3D12_TEX2D_SRV {
                MostDetailedMip: 0,
                MipLevels: 1,
                ..Default::default()
            },
        },
    }
}

impl Made {
    /// A slot of the ring no list holds.
    fn slot(&self) -> Result<Slot, Fallback> {
        self.ring
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .acquire()
            .map(|(index, token)| Slot {
                index,
                _token: token,
            })
            .ok_or(Fallback::RingFull)
    }

    /// Writes into `slot` the views of a pass that reads `reads` and writes
    /// `guides`: the slot's table.
    ///
    /// # Safety
    /// No list recorded with the slot's table is still to run or running.
    unsafe fn write_views(
        &self,
        device: &ID3D12Device,
        slot: &Slot,
        reads: &Reads,
        guides: &[ID3D12Resource; 3],
    ) -> D3D12_GPU_DESCRIPTOR_HANDLE {
        let first = slot.index * VIEWS;
        let cpu = |at: usize| D3D12_CPU_DESCRIPTOR_HANDLE {
            ptr: self.cpu + (first + at) * self.step as usize,
        };
        let write = guide_uav_desc();
        const READ_BY: [&str; READS] = [
            "as ray reconstruction's view of the title's albedo target",
            "as ray reconstruction's view of the title's normal target",
            "as ray reconstruction's view of the title's specular target",
        ];
        const WRITE_BY: [&str; 3] = [
            "as ray reconstruction's view of its diffuse albedo guide",
            "as ray reconstruction's view of its specular albedo guide",
            "as ray reconstruction's view of its normals and roughness guide",
        ];
        // SAFETY: the slot's own descriptors of our heap, which the card does
        // not read now, by the caller; the title's targets and our guides,
        // live through the call.
        unsafe {
            for (i, by) in READ_BY.into_iter().enumerate() {
                let texture = &reads.textures[i].texture;
                device.CreateShaderResourceView(Some(texture), Some(&reads.views[i]), cpu(i));
                crate::shows::wrote(cpu(i), Some(texture), by);
            }
            for ((i, guide), by) in guides.iter().enumerate().zip(WRITE_BY) {
                let at = cpu(READS + i);
                device.CreateUnorderedAccessView(guide, None::<&ID3D12Resource>, Some(&write), at);
                crate::shows::wrote(at, Some(guide), by);
            }
        }
        D3D12_GPU_DESCRIPTOR_HANDLE {
            ptr: self.gpu + (first as u64) * u64::from(self.step),
        }
    }
}

/// Acquires one slot from the shared conversion descriptor ring, for tests
/// that deliberately exhaust all [`RING`] slots.
#[cfg(test)]
pub(super) fn acquire_ring_slot_for_test() -> Result<Slot, Fallback> {
    let device = &crate::host::host().ok_or(Fallback::Conversion)?.device;
    made(device)?.slot()
}

/// What a pass needs whatever it reads: its guides (with their immutable
/// `CLEAR_ONLY` descriptor heap) and a ring slot for source-conversion views.
struct Reserved {
    device: &'static ID3D12Device,
    made: &'static Made,
    guides: Arc<GuideSet>,
    slot: Slot,
    render: [u32; 2],
    camera: Option<Camera>,
}

/// Reserves what `pass` needs for `list`, which holds the guides and our
/// heaps from here on until it is reset, after it has run. Err: the list
/// holds nothing new.
fn reserve(list: &HostList, pass: &Pass<'_>) -> Result<Reserved, Fallback> {
    let device = &crate::host::host().ok_or(Fallback::Conversion)?.device;
    let made = made(device)?;
    let guides = guides(device, pass.render, pass.frame)?;
    let slot = made.slot()?;
    for guide in &guides.textures {
        list.keep(guide);
    }
    list.keep(&guides.clear_heap);
    list.keep(&made.heap);
    Ok(Reserved {
        device,
        made,
        guides,
        slot,
        render: pass.render,
        camera: pass.camera,
    })
}

impl Reserved {
    /// Records the pass into `list`, with its barriers through `barrier`: the
    /// title's targets of `source` that are in a layout no compute shader reads
    /// (its brackets) to one it does, and the guides to the one it writes, in
    /// one call; behind the pass each back to the layout it came from. The
    /// targets with no barrier of their own are ordered by the global one of
    /// the call. Without a `source` the pass writes the guides' defaults using
    /// `self.guides.clear_heap` (immutable, zero descriptor-ring slots needed):
    /// the guides' barriers are its only ones, and it reads no target.
    ///
    /// # Safety
    /// `list` is open. For `Some(source)`, no other list recorded with
    /// `self.slot` is still to run or running, and the slot, the guides and
    /// the title's targets live until `list` has run; each target is then in
    /// the layout its bracket takes it from, or with none in one that holds a
    /// compute shader's read. For `None`, `self.guides` (its textures and
    /// `clear_heap`) live until `list` has run.
    unsafe fn record(
        &self,
        list: &ID3D12GraphicsCommandList,
        source: Option<(&Reads, &Brackets)>,
        barrier: impl Fn(Option<&Global>, &[Texture]),
    ) {
        let pairs = self
            .guides
            .textures
            .each_ref()
            .map(|t| crate::barriers::around(t, WHOLE, LAYOUT_COMMON, ACCESS_UNORDERED_ACCESS));
        let side = |side: usize| -> Vec<Texture> {
            source
                .iter()
                .flat_map(|(_, brackets)| brackets.side(side))
                .chain(pairs.iter().map(|pair| pair[side]))
                .collect()
        };
        let (there, back) = (side(0), side(1));
        let globals = source.map(|_| crate::barriers::global_compute_read());
        let [before, after] = [0, 1].map(|i| globals.as_ref().map(|g| &g[i]));
        let constants = match source {
            Some((reads, _)) => constants(self.render, self.camera, reads.decode_srgb),
            None => clear_constants(self.render),
        };
        let [width, height] = self.render;
        // SAFETY: an open list and live textures/heaps by the caller; our
        // conversion heap, root signature and pipeline live as long as the
        // process; `clear_heap` is immutable and co-owned with `self.guides`;
        // constants match the root signature's count.
        unsafe {
            let (heap, table) = match source {
                Some((reads, _)) => (
                    self.made.heap.clone(),
                    self.made
                        .write_views(self.device, &self.slot, reads, &self.guides.textures),
                ),
                None => (
                    self.guides.clear_heap.clone(),
                    D3D12_GPU_DESCRIPTOR_HANDLE {
                        ptr: self.guides.clear_gpu,
                    },
                ),
            };
            list.SetDescriptorHeaps(&[Some(heap)]);
            list.SetComputeRootSignature(&self.made.root);
            list.SetPipelineState(&self.made.pipeline);
            list.SetComputeRoot32BitConstants(0, CONSTANTS, (&raw const constants).cast(), 0);
            list.SetComputeRootDescriptorTable(1, table);
            barrier(before, &there);
            list.Dispatch(width.div_ceil(GROUP), height.div_ceil(GROUP), 1);
            barrier(after, &back);
        }
    }
}

/// The name of the pass on the card's clock (`crate::cardzones`).
pub(crate) const ZONE: &str = "layer: Ray Reconstruction guides";

/// Records `pass` into `list`: the guides from the title's targets, those of
/// them the list has in another layout moved by `brackets`. The title's
/// state is set again by its next draw or dispatch. Ok: the guides, in the
/// common layout once the list has run to here. Err: nothing was recorded.
pub(super) fn record(
    list: &HostList,
    state: &mut crate::draw::State,
    pass: &Pass<'_>,
    brackets: &Brackets,
) -> Result<[ID3D12Resource; 3], Fallback> {
    let reserved = reserve(list, pass)?;
    crate::cardzones::own(list, ZONE);
    #[cfg(feature = "diagnostics")]
    list.note_op(|| "Ray Reconstruction guides (ours): the title's G-buffer converted".to_owned());
    // SAFETY: the list is open; the slot was free and is this pass's alone.
    // The list keeps the guides, the slot (below) and the title's targets,
    // whose layouts `brackets` has by the list's own barriers and draws
    // (`super::place`).
    unsafe {
        reserved.record(
            &list.list,
            Some((pass.reads, brackets)),
            |global, textures| crate::barriers::record_global(list, global, textures),
        );
    }
    state.after_foreign(list);
    let Reserved { guides, slot, .. } = reserved;
    let textures = guides.textures.clone();
    list.hold(Box::new((guides, slot)));
    Ok(textures)
}

/// A pass left to the submission of the list it was prepared for
/// (`super::Place::Prelude`): it runs in a list of the layer's just ahead of
/// that one, each time that one runs, with barriers from the layouts the
/// lists submitted before it left the title's targets in. Which targets it
/// reads is known only then ([`super::settle`]), so its views are written
/// then too.
pub(crate) struct Prelude {
    reserved: Reserved,
    /// The frame the dispatch was recorded in.
    pub(super) frame: u64,
    /// The pass that was the latest submitted at the recording, and its
    /// targets.
    pub(super) picked: super::gbuffer::Bound,
    pub(super) reads: Reads,
    /// Per-RR-feature history invalidation token marked when this prelude
    /// cannot read a G-buffer at submission and writes neutral defaults.
    pub(crate) history: super::HistoryToken,
    /// Sorted host-texture keys (`Arc::as_ptr`) that the dispatch list had
    /// already written or transitioned on subresource 0 before the RR
    /// evaluation was recorded ([`HostList::rr_interfered_before_now`]).
    /// Checked during submission-time reconciliation ([`super::settle`]) so a
    /// replacement pass (`Latest::Another`) cannot bypass local-write or
    /// local-transition exclusion.
    interfered_before_eval: Vec<usize>,
}

/// What a [`Prelude`] reads, at its submission.
pub(crate) struct Source {
    reads: Reads,
    brackets: Brackets,
    /// By host copy, each once, and whether the pass moves it to another
    /// layout and back.
    pub(crate) textures: Vec<(usize, bool)>,
}

impl Source {
    /// How a pass reads `reads` behind every list submitted so far. Err: one
    /// of them is in a layout it cannot be read from, or in none (a list
    /// submitted since the dispatch's recording gave its memory away).
    pub(super) fn of(reads: Reads) -> Result<Source, Fallback> {
        let mut brackets = Brackets::default();
        let mut textures: Vec<(usize, bool)> = Vec::with_capacity(READS);
        for texture in &reads.textures {
            let key = Arc::as_ptr(texture) as usize;
            if textures.iter().any(|&(k, _)| k == key) {
                continue;
            }
            if !crate::barriers::takes_compute_read(texture) {
                return Err(Fallback::Layout);
            }
            let layout = texture.layout_of(0).ok_or(Fallback::Layout)?;
            let moved =
                match crate::barriers::classify_compute_read(layout).ok_or(Fallback::Layout)? {
                    ReadBracket::AlreadyReadable => false,
                    ReadBracket::Transition { .. } => {
                        brackets.add(texture, layout)?;
                        true
                    }
                };
            textures.push((key, moved));
        }
        Ok(Source {
            reads,
            brackets,
            textures,
        })
    }

    /// The host textures it reads.
    pub(super) fn held(&self) -> &[Arc<HostTexture>; READS] {
        &self.reads.textures
    }
}

/// Leaves `pass`, which reads the targets of `picked`, to the submission of
/// `list`. Err: the list holds nothing new.
pub(super) fn ahead(
    list: &HostList,
    pass: &Pass<'_>,
    picked: super::gbuffer::Bound,
    history: super::HistoryToken,
) -> Result<Prelude, Fallback> {
    let reserved = reserve(list, pass)?;
    Ok(Prelude {
        reserved,
        frame: pass.frame,
        picked,
        reads: pass.reads.clone(),
        history,
        interfered_before_eval: list.rr_interfered_before_now(),
    })
}

impl Prelude {
    /// Whether the dispatch list had already written or transitioned
    /// subresource 0 of `texture` before recording its RR evaluation.
    pub(super) fn interfered_before_eval(&self, texture: &Arc<HostTexture>) -> bool {
        let key = Arc::as_ptr(texture) as usize;
        self.interfered_before_eval.binary_search(&key).is_ok()
    }
    /// The guides, in the common layout once the pass has run.
    pub(super) fn guides(&self) -> [ID3D12Resource; 3] {
        self.reserved.guides.textures.clone()
    }

    /// The size of the dispatch's render, and of its guides.
    pub(super) fn render(&self) -> [u32; 2] {
        self.reserved.render
    }

    /// Records the pass into `list`, a list of the layer's own: it converts
    /// `source` through this prelude's own reserved ring slot, or without a
    /// source writes the guides' neutral defaults through the guides'
    /// immutable `clear_heap` (zero ring slots needed).
    ///
    /// # Safety
    /// `list` is open and runs right behind the lists `source` was worked out
    /// behind ([`Source::of`]), ahead of the list the pass was prepared for,
    /// which is not reset before that and holds the targets of `source`. No
    /// other list recorded with this prelude's reserved slot is still to run
    /// or running while `source` is `Some`.
    pub(crate) unsafe fn record(
        &self,
        list: &ID3D12GraphicsCommandList7,
        source: Option<&Source>,
    ) {
        // SAFETY: as the caller promises; the list the pass was prepared for
        // keeps the guides, their clear heap, and this pass with its slot.
        unsafe {
            self.reserved.record(
                list,
                source.map(|s| (&s.reads, &s.brackets)),
                |global, textures| crate::barriers::record_global_on(list, global, textures),
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The shader's arithmetic, line for line, for the cases below: the
    /// GPU's run of it is not part of these tests.
    mod model {
        pub(super) fn oct24(gba: [u8; 3]) -> [f32; 3] {
            let p = u32::from(gba[0]) | (u32::from(gba[1]) << 8) | (u32::from(gba[2]) << 16);
            let e = [
                (p & 0xfff) as f32 / 2047.5 - 1.0,
                ((p >> 12) & 0xfff) as f32 / 2047.5 - 1.0,
            ];
            let mut n = [e[0], e[1], 1.0 - e[0].abs() - e[1].abs()];
            if n[2] < 0.0 {
                let sign = |v: f32| if v >= 0.0 { 1.0 } else { -1.0 };
                n = [
                    (1.0 - n[1].abs()) * sign(n[0]),
                    (1.0 - n[0].abs()) * sign(n[1]),
                    n[2],
                ];
            }
            let l = n[0] * n[0] + n[1] * n[1] + n[2] * n[2];
            if l > 1e-12 {
                n.map(|v| v / l.sqrt())
            } else {
                [0.0, 0.0, 1.0]
            }
        }

        /// `EnvBRDFApprox2` for one channel of `f0` (its green: the bias's
        /// hack reads green).
        pub(super) fn env_brdf(f0: f32, alpha: f32, nov: f32) -> f32 {
            let nov = nov.abs().clamp(0.0, 1.0);
            let x = [1.0, nov, nov * nov, nov * nov * nov];
            let y = [1.0, alpha, alpha * alpha, alpha * alpha * alpha];
            let m1 = [[0.99044, -1.28514], [1.29678, -0.755907]];
            let m2 = [
                [1.0, 2.92338, 59.4188],
                [20.3225, -27.0302, 222.592],
                [121.563, 626.13, 316.627],
            ];
            let m3 = [[0.0365463, 3.32707], [9.0632, -9.04756]];
            let m4 = [
                [1.0, 3.59685, -1.36772],
                [9.04401, -16.3174, 9.22949],
                [5.56589, 19.7886, -20.2123],
            ];
            let mul2 = |m: [[f32; 2]; 2], v: [f32; 2]| {
                [
                    m[0][0] * v[0] + m[0][1] * v[1],
                    m[1][0] * v[0] + m[1][1] * v[1],
                ]
            };
            let mul3 =
                |m: [[f32; 3]; 3], v: [f32; 3]| m.map(|r| r[0] * v[0] + r[1] * v[1] + r[2] * v[2]);
            let dot2 = |a: [f32; 2], b: [f32; 2]| a[0] * b[0] + a[1] * b[1];
            let dot3 = |a: [f32; 3], b: [f32; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
            let mut bias = dot2(mul2(m1, [x[0], x[1]]), [y[0], y[1]])
                / dot3(mul3(m2, [x[0], x[1], x[3]]), [y[0], y[1], y[3]]);
            let scale = dot2(mul2(m3, [x[0], x[1]]), [y[0], y[1]])
                / dot3(mul3(m4, [x[0], x[2], x[3]]), [y[0], y[1], y[3]]);
            bias *= (f0 * 50.0).clamp(0.0, 1.0);
            f0 * scale.max(0.0) + bias.max(0.0)
        }
    }

    fn near(a: [f32; 3], b: [f32; 3]) -> bool {
        a.iter().zip(b).all(|(x, y)| (x - y).abs() < 1e-3)
    }

    #[test]
    fn convert_hlsl_compiles_under_fxc() {
        let code = crate::host::compile(
            SOURCE,
            windows::core::s!("main"),
            windows::core::s!("cs_5_1"),
        );
        let code = code.unwrap_or_else(|e| panic!("the guides' pass does not compile: {e}"));
        assert!(!code.is_empty());
    }

    #[test]
    fn oct24_extracts_x_from_low_12_bits_and_y_from_high_12_bits() {
        // The shader reads the bits so.
        assert!(SOURCE.contains("uint p = b.x | (b.y << 8) | (b.z << 16);"));
        assert!(SOURCE.contains("float2(p & 0xfff, (p >> 12) & 0xfff) / 2047.5 - 1.0"));
        // Low 12 bits 0xfff (+1), high 12 bits 0x800 (just above 0): +X.
        // Bytes, green lowest: 0x800fff.
        let x = model::oct24([0xff, 0x0f, 0x80]);
        assert!(near(x, [1.0, 0.0, 0.0]), "{x:?}");
        // The halves swapped (0xfff800): +Y, so neither half is read twice.
        let y = model::oct24([0x00, 0xf8, 0xff]);
        assert!(near(y, [0.0, 1.0, 0.0]), "{y:?}");
        // Both halves at the middle (2047 and 2048 of 4095): the +Z pole.
        let z = model::oct24([0xff, 0x07, 0x80]);
        assert!(near(z, [0.0, 0.0, 1.0]), "{z:?}");
    }

    #[test]
    fn specular_nov_clamps_after_absolute_value_for_back_facing_normals() {
        assert!(SOURCE.contains("NoV = saturate(abs(NoV));"));
        assert!(
            SOURCE.contains("n_dot_v = dot(n, -ray);"),
            "not clamped before the fit"
        );
        assert!(!SOURCE.contains("saturate(dot(n, -ray))"));
        let (f0, alpha) = (0.04, 0.25);
        assert_eq!(
            model::env_brdf(f0, alpha, -0.6),
            model::env_brdf(f0, alpha, 0.6),
            "back facing reads as front"
        );
        assert_eq!(
            model::env_brdf(f0, alpha, 1.0001),
            model::env_brdf(f0, alpha, 1.0),
            "past 1 reads as 1"
        );
        assert_ne!(
            model::env_brdf(f0, alpha, 0.2),
            model::env_brdf(f0, alpha, 0.9),
            "positive control: NoV matters"
        );
        // By hand from the guide's matrices, smooth (alpha 0) and head on
        // (NoV 1): bias (0.99044 - 1.28514) / 63.34218 < 0, so 0; scale
        // 3.3636163 / 3.22913 = 1.041647.
        assert!((model::env_brdf(0.04, 0.0, 1.0) - 0.04 * 1.041647).abs() < 1e-5);
    }

    #[test]
    fn ring_slot_is_reused_only_after_its_list_releases_it() {
        let mut ring = RingState::new();
        let mut held: Vec<_> = (0..RING)
            .map(|_| ring.acquire().expect("a free slot"))
            .collect();
        assert_eq!(
            held.iter().map(|(i, _)| *i).collect::<Vec<_>>(),
            (0..RING).collect::<Vec<_>>()
        );
        assert!(ring.acquire().is_none(), "every slot held");
        let (freed, token) = held.remove(3);
        drop(token); // its list was reset
        let (reused, _reused_token) = ring.acquire().expect("the freed slot");
        assert_eq!(reused, freed);
        assert!(ring.acquire().is_none(), "the freed slot is held again");
    }

    #[test]
    fn ring_exhaustion_is_reported_not_grown() {
        let mut ring = RingState::new();
        let held: Vec<_> = (0..RING)
            .map(|_| ring.acquire().expect("a free slot"))
            .collect();
        for _ in 0..3 {
            assert!(ring.acquire().is_none());
        }
        assert_eq!(ring.tokens.len(), RING);
        drop(held);
        assert!(ring.acquire().is_some(), "free again once the lists let go");
    }

    #[test]
    fn guide_sizes_reject_zero_and_overflow() {
        // RGBA16F: 8 bytes a pixel, three guides.
        assert_eq!(guide_bytes([1920, 1080]), Some(1920 * 1080 * 8 * 3));
        assert_eq!(guide_bytes([0, 1080]), None);
        assert_eq!(guide_bytes([1920, 0]), None);
        assert_eq!(guide_bytes([u32::MAX, u32::MAX]), None);
        // D3D12's largest 2D texture side is 16384.
        assert!(guide_bytes([16384, 16384]).is_some());
        assert_eq!(guide_bytes([16385, 1]), None);
    }

    #[test]
    fn guides_take_what_the_device_says_or_whole_placements() {
        assert_eq!(
            placed_bytes(10 << 20, 1),
            30 << 20,
            "three of what the device says"
        );
        // No size said: the texels' bytes in 64 KiB placements, one a guide.
        for none in [0, u64::MAX] {
            assert_eq!(placed_bytes(none, 1), 3 * 65536);
            assert_eq!(placed_bytes(none, 3 * 65536), 3 * 65536);
            assert_eq!(placed_bytes(none, 3 * 65536 + 1), 6 * 65536);
        }
        assert_eq!(placed_bytes(u64::MAX - 1, 1), u64::MAX, "no overflow");
    }

    const SIZE: [u32; 2] = [2560, 1440];
    const MIB: u64 = 1 << 20;
    /// What the guides take in the cases below.
    const TAKE: u64 = 90 * MIB;

    type State = GuidesState<&'static str>;

    fn holding(slot: GuideSlot<&'static str>) -> State {
        GuidesState {
            generation: 7,
            slot,
        }
    }

    fn ready(size: [u32; 2]) -> State {
        holding(GuideSlot::Ready {
            size,
            textures: "guides",
        })
    }

    fn empty<T>(slot: &GuideSlot<T>) -> bool {
        matches!(slot, GuideSlot::Empty)
    }

    fn check_skipped_frame(kind: u32, why: Fallback) {
        use crate::host::pix_test_support::mock_host_list;
        use crate::resource::copyback_tests::resource_interface;

        let alone = crate::rr::Alone::new();
        alone.active();
        let (list, _log) = mock_host_list();
        if why == Fallback::Stale {
            crate::rr::gbuffer::submit_for_test(SIZE, 5);
        }

        let heap = Box::into_raw(crate::descriptor::test_view_heap());
        crate::object::add_ref(heap.cast());
        let guides = Arc::new(GuideSet {
            // SAFETY: the boxed test heap owns one reference above. Only its
            // IUnknown release runs, which takes back the box on the last drop.
            clear_heap: unsafe { ID3D12DescriptorHeap::from_raw(heap.cast()) },
            clear_gpu: 0,
            textures: std::array::from_fn(|_| resource_interface()),
        });
        let live = Arc::downgrade(&guides);
        let (prior, _prior_log) = mock_host_list();
        prior.hold(Box::new(Arc::clone(&guides)));
        kept().slot = GuideSlot::Ready {
            size: SIZE,
            textures: guides,
        };
        for (room, keep) in [
            (None, true),
            (Some(256 * MIB), true),
            (Some(256 * MIB - 1), false),
        ] {
            let result = crate::rr::preflight(&list, Some(kind), SIZE, 8, room);
            assert_eq!(result.err(), Some(why), "headroom {room:?}");
            assert_eq!(kept().ready(SIZE), keep, "{why:?}, headroom {room:?}");
        }
        assert_eq!(live.strong_count(), 1, "held by the prior list");
        drop(prior);
        assert!(live.upgrade().is_none(), "no cache reference left");
    }

    #[test]
    fn skipped_frame_releases_guides_under_pressure_without_a_gbuffer() {
        check_skipped_frame(0, Fallback::NoGbuffer);
    }

    #[test]
    fn skipped_frame_releases_guides_under_pressure_with_a_stale_gbuffer() {
        check_skipped_frame(0, Fallback::Stale);
    }

    #[test]
    fn skipped_frame_releases_guides_under_pressure_on_a_compute_queue() {
        check_skipped_frame(2, Fallback::Queue);
    }

    /// The caller at `SIZE` is told to make guides: for what generation.
    fn told_to_make(state: &mut State) -> u64 {
        match state.begin(true, SIZE, TAKE) {
            Ok(Begun::Make { generation, .. }) => generation,
            Ok(Begun::Kept(_)) => panic!("there were guides"),
            Err(why) => panic!("refused: {why:?}"),
        }
    }

    #[test]
    fn guides_are_made_only_with_room_to_spare_and_asked_for_again_each_frame() {
        let ask =
            |state: &mut State, headroom, frame| state.admitted(SIZE, TAKE, headroom, frame).0;
        let mut state = State::new();
        assert_eq!(ask(&mut state, Some(TAKE + 512 * MIB), 1), Ok(()));
        assert_eq!(
            ask(&mut state, Some(TAKE + 512 * MIB - 1), 2),
            Err(Fallback::Budget)
        );
        assert_eq!(ask(&mut state, Some(0), 3), Err(Fallback::Budget));
        // Nothing is remembered of it: the next frame with room has them.
        assert!(empty(&state.slot));
        assert_eq!(ask(&mut state, Some(TAKE + 512 * MIB), 4), Ok(()));
        assert_eq!(
            ask(&mut state, None, 5),
            Ok(()),
            "not known is no full card"
        );
    }

    #[test]
    fn guides_go_when_the_card_runs_out() {
        let ask = |headroom| {
            let mut state = ready(SIZE);
            let (verdict, old) = state.admitted(SIZE, TAKE, headroom, 1);
            (verdict, !empty(&state.slot), !empty(&old), state.generation)
        };
        assert_eq!(ask(Some(256 * MIB)), (Ok(()), true, false, 7));
        assert_eq!(ask(None), (Ok(()), true, false, 7), "not known");
        assert_eq!(
            ask(Some(256 * MIB - 1)),
            (Err(Fallback::Budget), false, true, 8),
            "given to the caller to drop"
        );
        // Another size's go whether the new ones may be made or not.
        for (headroom, verdict) in [
            (Some(TAKE + 512 * MIB), Ok(())),
            (Some(256 * MIB), Err(Fallback::Budget)),
        ] {
            let mut state = ready([1920, 1080]);
            let (said, old) = state.admitted(SIZE, TAKE, headroom, 1);
            assert_eq!(
                (said, empty(&state.slot), empty(&old)),
                (verdict, true, false),
                "{headroom:?}"
            );
        }
    }

    #[test]
    fn a_failed_making_is_tried_again_after_a_while_or_with_new_room() {
        let enough = Some(TAKE + 512 * MIB);
        let failed = || {
            holding(GuideSlot::Failed {
                size: SIZE,
                at: 100,
                low: false,
            })
        };
        let ask =
            |state: &mut State, headroom, frame| state.admitted(SIZE, TAKE, headroom, frame).0;
        for headroom in [enough, None] {
            let mut state = failed();
            for frame in [100, 101, 219] {
                assert_eq!(
                    ask(&mut state, headroom, frame),
                    Err(Fallback::Conversion),
                    "frame {frame}"
                );
            }
            assert_eq!(ask(&mut state, headroom, 220), Ok(()), "120 frames on");
        }
        // The card filled up and has room again: at once.
        let mut state = failed();
        assert_eq!(ask(&mut state, Some(0), 101), Err(Fallback::Budget));
        assert_eq!(ask(&mut state, enough, 102), Ok(()));
        // Another size: at once.
        assert_eq!(failed().admitted([1920, 1080], TAKE, enough, 101).0, Ok(()));
    }

    #[test]
    fn guides_made_are_kept_for_the_next_pass_and_a_failure_is_remembered() {
        let mut state = ready([1920, 1080]);
        let Ok(Begun::Make { generation, old }) = state.begin(true, SIZE, TAKE) else {
            panic!("guides of another size");
        };
        assert!(!empty(&old), "given to the caller to drop");
        let (made, unwanted) = state.finish(true, generation, SIZE, 5, Some("new"));
        assert_eq!((made, unwanted), (Ok("new"), None));
        assert!(matches!(
            state.begin(true, SIZE, TAKE),
            Ok(Begun::Kept("new"))
        ));

        let mut state = State::new();
        let generation = told_to_make(&mut state);
        let (made, unwanted) = state.finish(true, generation, SIZE, 5, None);
        assert_eq!((made, unwanted), (Err(Fallback::Conversion), None));
        assert!(matches!(
            state.slot,
            GuideSlot::Failed {
                size: SIZE,
                at: 5,
                low: false
            }
        ));
    }

    #[test]
    fn guides_let_go_while_they_are_made_are_not_kept() {
        for made in [Some("late"), None] {
            let mut state = State::new();
            let generation = told_to_make(&mut state);
            state.release();
            assert_eq!(
                state.finish(true, generation, SIZE, 5, made),
                (Err(Fallback::Stopped), made),
                "given to the caller to drop"
            );
            assert!(empty(&state.slot));
            // Nor do they take the place of those made since.
            let generation_since = told_to_make(&mut state);
            assert_eq!(
                state.finish(true, generation, SIZE, 5, made).0,
                Err(Fallback::Stopped)
            );
            let (since, _) = state.finish(true, generation_since, SIZE, 5, Some("since"));
            assert_eq!(since, Ok("since"));
        }
    }

    #[test]
    fn guides_turned_off_while_they_are_made_are_not_kept() {
        let mut state = State::new();
        let generation = told_to_make(&mut state);
        assert_eq!(
            state.finish(false, generation, SIZE, 5, Some("late")),
            (Err(Fallback::Stopped), Some("late"))
        );
        assert!(empty(&state.slot), "no making is left under way");
        assert!(matches!(
            state.begin(false, SIZE, TAKE),
            Err(Fallback::Stopped)
        ));
        assert!(empty(&state.slot));
        told_to_make(&mut state);
    }

    #[test]
    fn guides_the_card_has_no_room_for_while_they_are_made_are_not_kept() {
        let mut state = State::new();
        let generation = told_to_make(&mut state);
        // Room for them and what is kept free besides: they go on.
        for headroom in [None, Some(TAKE + 256 * MIB)] {
            let (verdict, _) = state.admitted(SIZE, TAKE, headroom, 6);
            assert_eq!(verdict, Err(Fallback::Conversion), "{headroom:?}");
        }
        assert_eq!(state.generation, generation);
        let (verdict, _) = state.admitted(SIZE, TAKE, Some(TAKE + 256 * MIB - 1), 6);
        assert_eq!(verdict, Err(Fallback::Budget));
        assert_eq!(
            state.finish(true, generation, SIZE, 5, Some("late")),
            (Err(Fallback::Stopped), Some("late"))
        );
        assert!(empty(&state.slot));
    }

    #[test]
    fn two_passes_without_guides_make_one_set() {
        let mut state = State::new();
        let generation = told_to_make(&mut state);
        for render in [SIZE, [1920, 1080]] {
            assert!(matches!(
                state.begin(true, render, TAKE),
                Err(Fallback::Conversion)
            ));
            let (verdict, _) = state.admitted(render, TAKE, None, 5);
            assert_eq!(verdict, Err(Fallback::Conversion));
        }
        // The first one's are kept, for both from then on.
        let (made, _) = state.finish(true, generation, SIZE, 5, Some("one"));
        assert_eq!(made, Ok("one"));
        assert!(matches!(
            state.begin(true, SIZE, TAKE),
            Ok(Begun::Kept("one"))
        ));
    }

    /// Barriers of no texture, told apart by the layout they come from.
    fn pair(layout: u32) -> [Texture; 2] {
        crate::barriers::compute_read_raw(std::ptr::null_mut(), WHOLE, layout)
            .expect("a readable layout")
    }

    #[test]
    fn a_host_texture_is_moved_once_however_many_targets_it_stands_for() {
        // Layouts: render target 2, unordered access 3, shader resource 6.
        let froms = |b: &Brackets| b.side(0).map(|t| t.layout).collect::<Vec<_>>();
        let backs = |b: &Brackets| b.side(1).map(|t| t.layout).collect::<Vec<_>>();
        let mut apart = Brackets::default();
        for (host, layout) in [(1, 2), (2, 3), (3, 6)] {
            apart.add_pair(host, pair(layout));
        }
        assert_eq!(froms(&apart), [[2, 6], [3, 6], [6, 6]]);
        assert_eq!(
            backs(&apart),
            [[6, 2], [6, 3], [6, 6]],
            "each back where it was"
        );
        let mut shared = Brackets::default();
        for (host, layout) in [(1, 2), (2, 3), (1, 2)] {
            shared.add_pair(host, pair(layout));
        }
        assert_eq!(froms(&shared), [[2, 6], [3, 6]]);
        assert_eq!(backs(&shared), [[6, 2], [6, 3]]);
        let mut one = Brackets::default();
        for _ in 0..3 {
            one.add_pair(7, pair(2));
        }
        assert_eq!((froms(&one), backs(&one)), (vec![[2, 6]], vec![[6, 2]]));
    }

    #[test]
    fn an_encoded_albedo_is_decoded_as_an_srgb_view_decodes_it() {
        assert!(
            SOURCE.contains(
                "return c <= 0.04045 ? c / 12.92 : pow(max(c + 0.055, 0.0) / 1.055, 2.4);"
            )
        );
        assert!(
            SOURCE.contains("(flags & DECODE_SRGB) != 0 ? srgb_to_linear(albedo.rgb) : albedo.rgb")
        );
        assert_eq!(constants([1, 1], None, true).flags, 1);
        assert_eq!(constants([1, 1], None, false).flags, 0);
    }

    #[test]
    fn a_pass_that_clears_is_told_so_by_a_bit_of_its_own_and_reads_nothing() {
        // The shader's bits are the constants'.
        for (name, bit) in [("DECODE_SRGB", DECODE_SRGB), ("CLEAR_ONLY", CLEAR_ONLY)] {
            assert_eq!(bit.count_ones(), 1, "{name}");
            let line = format!("static const uint {name} = {bit};");
            assert!(SOURCE.contains(&line), "{line}");
        }
        assert_eq!(DECODE_SRGB & CLEAR_ONLY, 0);
        let c = clear_constants([1920, 1080]);
        assert_eq!(
            (c.width, c.height, c.has_camera, c.flags),
            (1920, 1080, 0, 2)
        );
        for decode_srgb in [false, true] {
            assert_eq!(constants([1, 1], None, decode_srgb).flags & CLEAR_ONLY, 0);
        }
        // Left before the first read.
        let body = &SOURCE[SOURCE.find("void main(").expect("the entry")..];
        let leaves = body.find("(flags & CLEAR_ONLY) != 0").expect("the check");
        assert!(leaves < body.find(".Load(").expect("a read"));
    }

    #[test]
    fn constants_packs_camera_basis_and_scales_when_present() {
        let camera = Camera {
            right: [1.0, 2.0, 3.0],
            up: [4.0, 5.0, 6.0],
            back: [7.0, 8.0, 9.0],
            scale: [1.5, 2.5],
        };
        let c = constants([1920, 1080], Some(camera), false);
        assert_eq!(
            c,
            Constants {
                width: 1920,
                height: 1080,
                nov: NOV_WITHOUT_CAMERA,
                has_camera: 1,
                right: [1.0, 2.0, 3.0],
                scale_x: 1.5,
                up: [4.0, 5.0, 6.0],
                scale_y: 2.5,
                back: [7.0, 8.0, 9.0],
                flags: 0,
            }
        );
        let none = constants([640, 360], None, false);
        assert_eq!(
            (none.width, none.height, none.has_camera, none.nov),
            (640, 360, 0, NOV_WITHOUT_CAMERA)
        );
        assert_eq!(
            (none.right, none.up, none.back),
            ([0.0; 3], [0.0; 3], [0.0; 3])
        );
    }
}
