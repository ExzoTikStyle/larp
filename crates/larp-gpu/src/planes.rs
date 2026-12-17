//! The display planes of a present, drawn into the window's back buffer.
//!
//! The title hands the display one or two planes with each present
//! (`frame_end`): its back buffer, and, where its video settings ask for a
//! user interface of its own size (its Series S preset does), a second
//! back buffer that its HUD phase draws the whole interface into: start
//! screen, menus, map, HUD (`pass_rphase_hud_postfx_q`; with one plane it
//! draws the interface into a target of its own and lays that over its
//! back buffer itself). Each plane covers the whole screen (the placement
//! it passes is the constant 0, 0, 1, 1) whatever its size, and the
//! console's display lays them over each other.
//!
//! Here the window's back buffer is the screen: every plane is drawn over
//! all of it, stretched if it is of another size, the base plane as it is
//! and each other one, in the order the title gives them, blended over what
//! is there by its alpha. The blend takes the plane's colours as already
//! weighted by its alpha (one, one minus alpha): that is what blending
//! interface elements into a cleared target leaves in it.
//!
//! The base is the first plane, except under an HDR output mode with two
//! planes: there `frame_end` gives the interface first (sRGB, 8 bits) and
//! the scene second (HDR10 colour space, 10 bits), and the scene is the
//! base, the interface blended over it (`queue::base_plane`).
//!
//! Not read in the title: the blend its own one-plane path uses for the
//! same picture.

use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Mutex, OnceLock};

use windows::Win32::Foundation::RECT;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;

const SOURCE: &str = r#"
Texture2D<float4> plane : register(t0);
SamplerState stretch : register(s0);
cbuffer Params : register(b0) {
    float exposure_mul;
    float paper_white_nits;
    uint flags;
    float bar_u_scale;
    float bar_v_scale;
};
struct Corner {
    float4 at : SV_Position;
    float2 uv : TEXCOORD0;
};
Corner corner(uint i : SV_VertexID) {
    Corner c;
    c.uv = float2(float(i & 1), float(i >> 1)) * 2.0;
    c.at = float4(c.uv.x * 2.0 - 1.0, 1.0 - c.uv.y * 2.0, 0.0, 1.0);
    return c;
}
float3 pq_to_linear(float3 pq) {
    float3 p = pow(max(pq, 0.0), 1.0 / 78.84375);
    float3 num = max(p - 0.8359375, 0.0);
    float3 den = max(18.8515625 - 18.6875 * p, 1e-6);
    return pow(num / den, 1.0 / 0.1593017578125) * 10000.0;
}
float3 linear_to_pq(float3 nits) {
    float3 y = saturate(nits / 10000.0);
    float3 p = pow(y, 0.1593017578125);
    return pow((0.8359375 + 18.8515625 * p) / (1.0 + 18.6875 * p), 78.84375);
}
float bar_edge_alpha(float2 first_uv, float2 second_uv) {
    float4 e0 = plane.SampleLevel(stretch, first_uv, 0);
    float4 e1 = plane.SampleLevel(stretch, second_uv, 0);
    float a = min(e0.a, e1.a);
    float m = max(max(e0.r, max(e0.g, e0.b)), max(e1.r, max(e1.g, e1.b)));
    return (a >= 0.90 && m <= 0.03) ? a : -1.0;
}
float4 texel(Corner c) : SV_Target {
    // bar_u_scale != 0: a 16:9 interface plane over a wider native output
    // (21:9, 32:9), drawn over the whole width with its 16:9 area in the
    // middle: past it only the rows that are opaque black at both of the
    // plane's left and right edges (a cinematic's bars) go on, so the bars
    // span the output (issue #1266).
    // bar_v_scale != 0: over a taller native output (16:10, 4:3), the whole
    // 16:9 plane fits the full width centred vertically so no HUD edges are
    // cropped: above and below it only the columns that are opaque black at
    // both of the plane's top and bottom edges go on, so letterbox bars reach
    // the output edges. In both directions an edge that is black on one side
    // only is discarded, so a dark HUD element at one edge cannot paint a
    // streak across the strip.
    float2 uv = c.uv;
    if (bar_u_scale != 0.0) {
        uv.x = (uv.x - 0.5) * bar_u_scale + 0.5;
    }
    if (bar_v_scale != 0.0) {
        uv.y = (uv.y - 0.5) * bar_v_scale + 0.5;
    }
    float4 col = plane.Sample(stretch, saturate(uv));
    if (uv.x < 0.0 || uv.x > 1.0) {
        float a = bar_edge_alpha(float2(0.0, saturate(uv.y)), float2(1.0, saturate(uv.y)));
        if (a < 0.0) {
            discard;
        }
        col = float4(0.0, 0.0, 0.0, a);
    }
    if (uv.y < 0.0 || uv.y > 1.0) {
        float a = bar_edge_alpha(float2(saturate(uv.x), 0.0), float2(saturate(uv.x), 1.0));
        if (a < 0.0) {
            discard;
        }
        col = float4(0.0, 0.0, 0.0, a);
    }
    // flags & 2: SDR UI plane over HDR10 PQ back buffer
    if ((flags & 2u) != 0u) {
        // The UI stores premultiplied RGB. Convert the straight colour,
        // then weight it in PQ for the ONE / INV_SRC_ALPHA blend.
        float3 straight = saturate(col.rgb / max(col.a, 1e-6));
        float3 lin709 = pow(straight, 2.2);
        float3 lin2020 = float3(
            0.6274039 * lin709.r + 0.3292830 * lin709.g + 0.0433131 * lin709.b,
            0.0690973 * lin709.r + 0.9195404 * lin709.g + 0.0113623 * lin709.b,
            0.0163914 * lin709.r + 0.0880133 * lin709.g + 0.8955953 * lin709.b
        );
        col.rgb = linear_to_pq(lin2020 * paper_white_nits) * col.a;
        return col;
    }
    if (exposure_mul != 1.0) {
        if ((flags & 1u) != 0u) {
            col.rgb = linear_to_pq(pq_to_linear(col.rgb) * exposure_mul);
        } else {
            float3 lin = pow(max(col.rgb, 0.0), 2.2) * exposure_mul;
            col.rgb = pow(saturate(lin), 1.0 / 2.2);
        }
    }
    return col;
}
"#;

/// Live exposure offset in EV (`LARP_EXPOSURE`, -2.0 to +2.0, 0.0 = off), stored as f32 bits.
static EXPOSURE_EV: AtomicU32 = AtomicU32::new(0);

/// Sets the live exposure offset in EV (clamped to `-2.0..=2.0`, 0.0 = off).
pub fn ask_exposure(ev: f64) {
    let clamped = if ev.is_finite() { (ev as f32).clamp(-2.0, 2.0) } else { 0.0 };
    EXPOSURE_EV.store(clamped.to_bits(), Ordering::Relaxed);
}

/// Current exposure offset in EV.
pub fn exposure_ev() -> f32 {
    f32::from_bits(EXPOSURE_EV.load(Ordering::Relaxed))
}

/// Whether a non-zero exposure offset is currently active.
pub(crate) fn exposure_active() -> bool {
    exposure_ev().abs() > 1e-4
}

/// Status string for the F10 settings menu.
pub fn exposure_status() -> String {
    let ev = exposure_ev();
    if ev.abs() <= 1e-4 {
        String::new()
    } else {
        let sign_ev = format!("{ev:+.2}");
        let mul = format!("{:.2}", ev.exp2());
        larp_core::i18n::format("status.exposure_active", &[&sign_ev, &mul])
    }
}

/// Views of planes, in a heap of ours used as a ring: a view lasts until
/// its list has run, and a present records one for each plane it draws.
const VIEWS: u32 = 64;

/// Number of 32-bit root constants in `cbuffer Params` (exposure, paper white, flags, u/v scales).
const ROOT_CONSTANTS: usize = 5;

/// What the planes are drawn with: the heap of their views, the root
/// signature, and a pipeline for each back buffer format, blending or not
/// (`None`: the host refused).
struct Pass {
    views: ID3D12DescriptorHeap,
    cpu: usize,
    gpu: u64,
    step: u32,
    next: AtomicU32,
    root: ID3D12RootSignature,
    made: Mutex<Vec<(i32, bool, Option<ID3D12PipelineState>)>>,
}

// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for Pass {}
// SAFETY: as above.
unsafe impl Sync for Pass {}

fn pass(device: &ID3D12Device) -> Option<&'static Pass> {
    static PASS: OnceLock<Option<Pass>> = OnceLock::new();
    PASS.get_or_init(|| match Pass::new(device) {
        Ok(pass) => Some(pass),
        Err(e) => {
            tracing::warn!(error = %e, "present planes: nothing to draw them with, only the first is shown, if it has the window's size");
            None
        }
    })
    .as_ref()
}

impl Pass {
    fn new(device: &ID3D12Device) -> windows::core::Result<Pass> {
        let kind = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
        let range = D3D12_DESCRIPTOR_RANGE {
            RangeType: D3D12_DESCRIPTOR_RANGE_TYPE_SRV,
            NumDescriptors: 1,
            BaseShaderRegister: 0,
            RegisterSpace: 0,
            OffsetInDescriptorsFromTableStart: D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND,
        };
        let params = [
            D3D12_ROOT_PARAMETER {
                ParameterType: D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
                Anonymous: D3D12_ROOT_PARAMETER_0 {
                    DescriptorTable: D3D12_ROOT_DESCRIPTOR_TABLE { NumDescriptorRanges: 1, pDescriptorRanges: &range },
                },
                ShaderVisibility: D3D12_SHADER_VISIBILITY_PIXEL,
            },
            D3D12_ROOT_PARAMETER {
                ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
                Anonymous: D3D12_ROOT_PARAMETER_0 {
                    Constants: D3D12_ROOT_CONSTANTS {
                        ShaderRegister: 0,
                        RegisterSpace: 0,
                        Num32BitValues: ROOT_CONSTANTS as u32,
                    },
                },
                ShaderVisibility: D3D12_SHADER_VISIBILITY_PIXEL,
            },
        ];
        let sampler = D3D12_STATIC_SAMPLER_DESC {
            Filter: D3D12_FILTER_MIN_MAG_MIP_LINEAR,
            AddressU: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
            AddressV: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
            AddressW: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
            ComparisonFunc: D3D12_COMPARISON_FUNC_NEVER,
            MaxLOD: f32::MAX,
            ShaderRegister: 0,
            RegisterSpace: 0,
            ShaderVisibility: D3D12_SHADER_VISIBILITY_PIXEL,
            ..Default::default()
        };
        let desc = D3D12_ROOT_SIGNATURE_DESC {
            NumParameters: params.len() as u32,
            pParameters: params.as_ptr(),
            NumStaticSamplers: 1,
            pStaticSamplers: &sampler,
            Flags: D3D12_ROOT_SIGNATURE_FLAG_NONE,
        };
        // SAFETY: the description points at the live parameter, range and
        // sampler; the blob's bytes are used before it is dropped; plain
        // heap creation and queries.
        unsafe {
            let mut blob: Option<windows::Win32::Graphics::Direct3D::ID3DBlob> = None;
            D3D12SerializeRootSignature(&desc, D3D_ROOT_SIGNATURE_VERSION_1, &mut blob, None)?;
            let blob = blob.ok_or_else(windows::core::Error::empty)?;
            let bytes = std::slice::from_raw_parts(blob.GetBufferPointer().cast::<u8>(), blob.GetBufferSize());
            let root: ID3D12RootSignature = device.CreateRootSignature(0, bytes)?;
            let views: ID3D12DescriptorHeap = device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: kind,
                NumDescriptors: VIEWS,
                Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                NodeMask: 0,
            })?;
            Ok(Pass {
                cpu: views.GetCPUDescriptorHandleForHeapStart().ptr,
                gpu: views.GetGPUDescriptorHandleForHeapStart().ptr,
                step: device.GetDescriptorHandleIncrementSize(kind),
                views,
                next: AtomicU32::new(0),
                root,
                made: Mutex::default(),
            })
        }
    }

    /// The pipeline that draws into a target of `format`, blending over it
    /// (`blend`) or not.
    fn pipeline(&self, device: &ID3D12Device, format: DXGI_FORMAT, blend: bool) -> Option<ID3D12PipelineState> {
        let mut made = self.made.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((_, _, pipeline)) = made.iter().find(|m| (m.0, m.1) == (format.0, blend)) {
            return pipeline.clone();
        }
        let pipeline = match self.make(device, format, blend) {
            Ok(pipeline) => Some(pipeline),
            Err(e) => {
                tracing::warn!(error = %e, format = format.0, blend, "present planes: no pipeline to draw one, it is not shown");
                None
            }
        };
        made.push((format.0, blend, pipeline.clone()));
        pipeline
    }

    fn make(&self, device: &ID3D12Device, format: DXGI_FORMAT, blend: bool) -> windows::core::Result<ID3D12PipelineState> {
        use windows::core::s;
        let vs = crate::host::compile(SOURCE, s!("corner"), s!("vs_5_1"))?;
        let ps = crate::host::compile(SOURCE, s!("texel"), s!("ps_5_1"))?;
        let code = |bytes: &[u8]| D3D12_SHADER_BYTECODE { pShaderBytecode: bytes.as_ptr().cast(), BytecodeLength: bytes.len() };
        let mut blending = D3D12_BLEND_DESC::default();
        blending.RenderTarget[0] = D3D12_RENDER_TARGET_BLEND_DESC {
            BlendEnable: blend.into(),
            SrcBlend: D3D12_BLEND_ONE,
            DestBlend: D3D12_BLEND_INV_SRC_ALPHA,
            BlendOp: D3D12_BLEND_OP_ADD,
            SrcBlendAlpha: D3D12_BLEND_ONE,
            DestBlendAlpha: D3D12_BLEND_INV_SRC_ALPHA,
            BlendOpAlpha: D3D12_BLEND_OP_ADD,
            LogicOp: D3D12_LOGIC_OP_NOOP,
            RenderTargetWriteMask: D3D12_COLOR_WRITE_ENABLE_ALL.0 as u8,
            ..Default::default()
        };
        let mut targets = [DXGI_FORMAT_UNKNOWN; 8];
        targets[0] = format;
        // SAFETY: the description points at live data through the call.
        unsafe {
            let desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&self.root),
                VS: code(&vs[..]),
                PS: code(&ps[..]),
                BlendState: blending,
                SampleMask: u32::MAX,
                RasterizerState: D3D12_RASTERIZER_DESC {
                    FillMode: D3D12_FILL_MODE_SOLID,
                    CullMode: D3D12_CULL_MODE_NONE,
                    DepthClipEnable: true.into(),
                    ..Default::default()
                },
                PrimitiveTopologyType: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
                NumRenderTargets: 1,
                RTVFormats: targets,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                ..Default::default()
            };
            device.CreateGraphicsPipelineState(&desc)
        }
    }
}

/// Records into `list`, a list of the layer's own, the draw of `plane`
/// over all of `back`: `back` a render target of `size` and `format`,
/// `plane` readable by pixel shaders and viewed as `viewed`; blended over
/// what `back` holds (`blend`) or in place of it. The draw sets the list's
/// descriptor heap, root signature, pipeline, target, viewport, scissor
/// and topology and puts none of them back. False if nothing was drawn.
/// Computes an aspect-preserving viewport inside `buf` (`[buf_w, buf_h]`) for a window
/// client size `win` (`[win_w, win_h]`) so DWM's stretch onto 16:10 (`1920x1200`),
/// 21:9 (`3440x1440`), or 32:9 (`5120x1440`) monitors produces unstretched square pixels
/// with black letterbox/pillarbox bars (Issue #22). Returns `None` when the aspect ratio
/// already matches within 1% (all 16:9 monitors) or when `LARP_STRETCH=1` is set.
fn aspect_viewport_for(buf: [u32; 2], win: [u32; 2]) -> Option<D3D12_VIEWPORT> {
    if buf[0] == 0 || buf[1] == 0 || win[0] == 0 || win[1] == 0 {
        return None;
    }
    let buf_ar = buf[0] as f32 / buf[1] as f32;
    let win_ar = win[0] as f32 / win[1] as f32;
    if (win_ar - buf_ar).abs() / buf_ar < 0.01 {
        return None;
    }
    let (bw, bh) = (buf[0] as f32, buf[1] as f32);
    let (x, y, w, h) = if win_ar < buf_ar {
        // Taller monitor (e.g. 1920x1200 16:10): letterbox top & bottom.
        let h = bh * (win_ar / buf_ar);
        (0.0, (bh - h) * 0.5, bw, h)
    } else {
        // Wider monitor (e.g. 3440x1440 21:9, 5120x1440 32:9): pillarbox left & right.
        let w = bw * (buf_ar / win_ar);
        ((bw - w) * 0.5, 0.0, w, bh)
    };
    Some(D3D12_VIEWPORT {
        TopLeftX: x,
        TopLeftY: y,
        Width: w,
        Height: h,
        MinDepth: 0.0,
        MaxDepth: 1.0,
    })
}

fn stretch() -> bool {
    static STRETCH: OnceLock<bool> = OnceLock::new();
    *STRETCH.get_or_init(|| larp_core::switch::on("LARP_STRETCH"))
}

/// Where a picture of size `buf` shows in a window of client size `client`, as
/// `[left, top, width, height]` shares of it: all of it, or what the bars of
/// [`aspect_viewport`] leave.
pub fn picture_area(client: [u32; 2], buf: (u32, u32)) -> [f32; 4] {
    picture_area_for(client, buf, stretch())
}

fn picture_area_for(client: [u32; 2], buf: (u32, u32), stretch: bool) -> [f32; 4] {
    let (bw, bh) = (buf.0 as f32, buf.1 as f32);
    match (!stretch).then(|| aspect_viewport_for([buf.0, buf.1], client)).flatten() {
        Some(v) => [v.TopLeftX / bw, v.TopLeftY / bh, v.Width / bw, v.Height / bh],
        None => [0.0, 0.0, 1.0, 1.0],
    }
}

/// Where the title's interface shows in that window with a native `output`:
/// the picture and, in it, the centred 16:9 when the title lays its interface
/// out on a 16:9 `stage`.
pub fn interface_area(client: [u32; 2], output: (u32, u32), stage: (u32, u32)) -> [f32; 4] {
    interface_area_for(client, output, stage, stretch())
}

fn interface_area_for(client: [u32; 2], output: (u32, u32), stage: (u32, u32), stretch: bool) -> [f32; 4] {
    let mut area = picture_area_for(client, output, stretch);
    if output.1 == 0 || u64::from(stage.0) * 9 != u64::from(stage.1) * 16 {
        return area;
    }
    // The 16:9 interface's width over the output's: under 1 on ultrawide
    // (bars beside it), over 1 on 16:10 (bars above and below).
    let share = output.1 as f32 * 16.0 / 9.0 / output.0 as f32;
    if share < 1.0 {
        area[0] += area[2] * (1.0 - share) * 0.5;
        area[2] *= share;
    } else if share > 1.0 {
        area[1] += area[3] * (1.0 - 1.0 / share) * 0.5;
        area[3] /= share;
    }
    area
}

pub(crate) fn aspect_viewport(buf: [u32; 2]) -> Option<D3D12_VIEWPORT> {
    if stretch() {
        return None;
    }
    let win = crate::host::shown_client_size()?;
    aspect_viewport_for(buf, win)
}

/// For a 16:9 interface plane (`plane`, its size) blended over a native
/// output of `size`: the `[u, v]` factors the pass's shader maps the plane's
/// texture coordinates with.
///
/// On a wider output (21:9, 32:9, 32:10), `u > 1` (`v == 0`): the 16:9
/// interface stays centred horizontally and only its opaque black rows (a
/// cinematic's bars) go on to the sides (issue #1266).
///
/// On a taller output (16:10, 4:3), `v > 1` (`u == 0`): the whole 16:9
/// interface fits the full width centred vertically so no HUD edges are
/// cropped, and only columns opaque black at both top and bottom edges extend to the output's
/// top and bottom edges.
///
/// Returns `[0.0, 0.0]` (the plane over the whole target) for a 16:9 output,
/// a plane that is not 16:9, or an empty size.
fn interface_scales(size: [u32; 2], plane: [u64; 2]) -> [f32; 2] {
    if size[0] == 0
        || size[1] == 0
        || plane[1] == 0
        || u128::from(plane[0]) * 9 != u128::from(plane[1]) * 16
    {
        return [0.0; 2];
    }
    let (wide, tall) = (u64::from(size[0]) * 9, u64::from(size[1]) * 16);
    if wide > tall {
        [size[0] as f32 / (size[1] as f32 * 16.0 / 9.0), 0.0]
    } else if wide < tall {
        [0.0, size[1] as f32 / (size[0] as f32 * 9.0 / 16.0)]
    } else {
        [0.0; 2]
    }
}

/// Whether the interface plane is mapped with [`interface_scales`]: a
/// blended (interface) plane, no HUD layout of the user's, and the back
/// buffer at the native output size larp chose (`LARP_RESOLUTION`), with stretch disabled.
fn maps_interface(
    blend: bool,
    hud_layout: bool,
    native: Option<(u32, u32)>,
    size: [u32; 2],
    stretch: bool,
) -> bool {
    !stretch && blend && !hud_layout && native == Some((size[0], size[1]))
}

pub(crate) fn record(
    host: &crate::host::Host,
    list: &ID3D12GraphicsCommandList,
    back: &ID3D12Resource,
    size: [u32; 2],
    format: DXGI_FORMAT,
    plane: &ID3D12Resource,
    viewed: DXGI_FORMAT,
    blend: bool,
) -> bool {
    let Some(pass) = pass(&host.device) else { return false };
    let Some(pipeline) = pass.pipeline(&host.device, format, blend) else { return false };
    let slot = pass.next.fetch_add(1, Ordering::Relaxed) % VIEWS;
    let view = D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: viewed,
        ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
            Texture2D: D3D12_TEX2D_SRV { MostDetailedMip: 0, MipLevels: 1, ..Default::default() },
        },
    };
    let cpu = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: pass.cpu + (slot * pass.step) as usize };
    let gpu = D3D12_GPU_DESCRIPTOR_HANDLE { ptr: pass.gpu + u64::from(slot * pass.step) };
    let target = host.rtv(0, Some(back), None);
    // SAFETY: an open list; a slot of our heap; live resources and objects
    // (the pass's own live as long as the process).
    unsafe {
        host.device.CreateShaderResourceView(plane, Some(&view), cpu);
        crate::shows::wrote(cpu, Some(plane), "as a pass's view of a plane");
        list.SetDescriptorHeaps(&[Some(pass.views.clone())]);
        list.SetGraphicsRootSignature(&pass.root);
        list.SetPipelineState(&pipeline);
        list.SetGraphicsRootDescriptorTable(0, gpu);
        let hdr = crate::hdr::hdr_active();
        let exposure_mul = if blend { 1.0f32 } else { exposure_ev().exp2() };
        let paper_white = crate::hdr::paper_white();
        let flags: u32 = if hdr && blend {
            2
        } else if hdr {
            1
        } else {
            0
        };
        let window_viewport = aspect_viewport(size);
        let vp = window_viewport.unwrap_or(D3D12_VIEWPORT {
            TopLeftX: 0.0,
            TopLeftY: 0.0,
            Width: size[0] as f32,
            Height: size[1] as f32,
            MinDepth: 0.0,
            MaxDepth: 1.0,
        });
        let mut scales = [0.0f32; 2];
        if maps_interface(
            blend,
            crate::hud_layout::active(),
            larp_core::NATIVE_OUTPUT.get().copied(),
            size,
            stretch(),
        ) {
            let source = plane.GetDesc();
            scales = interface_scales(size, [source.Width, u64::from(source.Height)]);
        }
        let constants: [u32; ROOT_CONSTANTS] = [
            exposure_mul.to_bits(),
            paper_white.to_bits(),
            flags,
            scales[0].to_bits(),
            scales[1].to_bits(),
        ];
        list.SetGraphicsRoot32BitConstants(1, constants.len() as u32, constants.as_ptr().cast(), 0);
        if !blend && window_viewport.is_some() {
            list.ClearRenderTargetView(target, &[0.0, 0.0, 0.0, 1.0], None);
        }
        list.OMSetRenderTargets(1, Some(&target), false, None);
        list.RSSetViewports(&[vp]);
        list.RSSetScissorRects(&[RECT { left: 0, top: 0, right: size[0] as i32, bottom: size[1] as i32 }]);
        list.IASetPrimitiveTopology(windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY(4));
        list.DrawInstanced(3, 1, 0, 0);
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plane_shaders_compile() {
        use windows::core::s;
        crate::host::compile(SOURCE, s!("corner"), s!("vs_5_1")).expect("plane vertex shader");
        crate::host::compile(SOURCE, s!("texel"), s!("ps_5_1")).expect("plane pixel shader");
    }

    #[test]
    fn hdr_ui_weights_pq_by_coverage() {
        // Neutral colours survive the gamut conversion unchanged. ST 2084
        // encodes 150 nits as 0.549302 and 150 * 0.5^2.2 nits as 0.400554.
        let channel = |sample: f64, alpha: f64| {
            let straight = (sample / alpha.max(1e-6)).clamp(0.0, 1.0);
            let p = (150.0 * straight.powf(2.2) / 10000.0).powf(0.1593017578125);
            alpha * ((0.8359375 + 18.8515625 * p) / (1.0 + 18.6875 * p)).powf(78.84375)
        };
        for a in [0.0, 0.2, 0.5, 1.0] {
            assert!((channel(a, a) - a * 0.549302).abs() < 1e-6, "white at {a}");
            assert!((channel(0.5 * a, a) - a * 0.400554).abs() < 1e-6, "grey at {a}");
        }
        assert_eq!(channel(1.0, 0.0), 0.0);
        assert!(channel(1e-8, 1e-8) < 1e-8);
        assert_eq!(channel(0.3, 0.2), channel(0.2, 0.2));

        // Pin both sides of the nonlinear transform in the actual shader.
        assert!(SOURCE.contains("float3 straight = saturate(col.rgb / max(col.a, 1e-6));"));
        assert!(SOURCE.contains("float3 lin709 = pow(straight, 2.2);"));
        assert!(SOURCE.contains("col.rgb = linear_to_pq(lin2020 * paper_white_nits) * col.a;"));
    }

    fn near(a: [f32; 4], b: [f32; 4]) -> bool {
        a.iter().zip(b).all(|(a, b)| (a - b).abs() < 1e-5)
    }

    #[test]
    fn the_interface_area_of_a_native_output() {
        let centred = (3840, 2160);
        // 32:9 and 21:9, a 16:9 stage: the middle 2560 of 5120 and of 3440.
        assert!(near(interface_area_for([5120, 1440], (5120, 1440), centred, false), [0.25, 0.0, 0.5, 1.0]));
        assert!(near(
            interface_area_for([3440, 1440], (3440, 1440), centred, false),
            [440.0 / 3440.0, 0.0, 2560.0 / 3440.0, 1.0]
        ));
        // Screen edges: the stage has the output's aspect.
        assert!(near(interface_area_for([5120, 1440], (5120, 1440), (7680, 2160), false), [0.0, 0.0, 1.0, 1.0]));
        assert!(near(interface_area_for([3440, 1440], (3440, 1440), (5160, 2160), false), [0.0, 0.0, 1.0, 1.0]));
        // 16:10: bars above and below.
        assert!(near(interface_area_for([1920, 1200], (1920, 1200), centred, false), [0.0, 0.05, 1.0, 0.9]));
        // 16:9 is the whole window.
        assert!(near(interface_area_for([2560, 1440], (2560, 1440), centred, false), [0.0, 0.0, 1.0, 1.0]));
        // A 21:9 picture with bars in a 32:9 window.
        assert!(near(interface_area_for([5120, 1440], (3440, 1440), centred, false), [0.25, 0.0, 0.5, 1.0]));
    }

    #[test]
    fn the_picture_area_leaves_out_the_bars() {
        let buf = (3840, 2160);
        assert!(near(picture_area_for([5120, 1440], buf, false), [0.25, 0.0, 0.5, 1.0]));
        assert!(near(picture_area_for([1920, 1200], buf, false), [0.0, 0.05, 1.0, 0.9]));
        assert!(near(picture_area_for([5120, 1440], buf, true), [0.0, 0.0, 1.0, 1.0]));
    }

    #[test]
    fn interface_scales_fit_taller_outputs_whole_and_widen_ultrawide() {
        // 32:9, 21:9, and 32:10 native outputs: the 16:9 plane is centred horizontally.
        assert_eq!(interface_scales([5120, 1440], [3840, 2160]), [2.0, 0.0]);
        let [u, v] = interface_scales([3440, 1440], [3840, 2160]);
        assert!((u - 3440.0 / 2560.0).abs() < 1e-6 && v == 0.0);
        let [u, v] = interface_scales([3840, 1200], [3840, 2160]);
        assert!((u - 1.8).abs() < 1e-6 && v == 0.0);
        // 16:9 outputs keep the plane over the whole target.
        for size in [[1920, 1080], [2560, 1440], [3840, 2160]] {
            assert_eq!(interface_scales(size, [3840, 2160]), [0.0; 2], "{size:?}");
        }
        // 16:10 outputs fit the whole 16:9 plane across the full width centred vertically.
        for size in [[1280, 800], [1920, 1200], [2560, 1600]] {
            for plane in [[3840, 2160], [1920, 1080]] {
                let [u, v] = interface_scales(size, plane);
                assert!(u == 0.0 && (v - 10.0 / 9.0).abs() < 1e-5, "{size:?} plane={plane:?}");
            }
        }
        // 4:3 outputs also fit full-width without cropping horizontal HUD edges.
        for size in [[1024, 768], [1600, 1200]] {
            let [u, v] = interface_scales(size, [3840, 2160]);
            assert!(u == 0.0 && (v - 4.0 / 3.0).abs() < 1e-5, "{size:?}");
        }
        // A plane that is not 16:9, an empty size, or overflow-prone sizes are left alone.
        assert_eq!(interface_scales([5120, 1440], [5120, 1440]), [0.0; 2]);
        assert_eq!(interface_scales([1920, 1200], [1920, 1200]), [0.0; 2]);
        assert_eq!(interface_scales([5120, 1440], [0, 0]), [0.0; 2]);
        assert_eq!(interface_scales([0, 0], [3840, 2160]), [0.0; 2]);
        assert_eq!(interface_scales([1920, 1200], [3840, 0]), [0.0; 2]);
        assert_eq!(interface_scales([1920, 1200], [u64::MAX, 1]), [0.0; 2]);
    }

    #[test]
    fn interface_scales_match_interface_area_without_cropping_hud_edges() {
        let screen_rect = |size: [u32; 2]| -> ([f32; 2], [f32; 4]) {
            let scales = interface_scales(size, [3840, 2160]);
            let [u, v] = scales;
            let w = if u > 0.0 { 1.0 / u } else { 1.0 };
            let h = if v > 0.0 { 1.0 / v } else { 1.0 };
            (scales, [(1.0 - w) * 0.5, (1.0 - h) * 0.5, w, h])
        };
        for size in [
            [1280, 800],
            [1920, 1200],
            [2560, 1600],
            [1920, 1080],
            [2560, 1440],
            [3840, 2160],
            [3440, 1440],
            [5120, 1440],
            [1024, 768],
            [1600, 1200],
        ] {
            let ([u, v], rect) = screen_rect(size);
            assert!(u == 0.0 || u > 1.0, "horizontal HUD crop on {size:?}: u={u}");
            assert!(v == 0.0 || v > 1.0, "vertical HUD crop on {size:?}: v={v}");
            assert!(!(u != 0.0 && v != 0.0), "both axes scaled on {size:?}: [{u}, {v}]");
            let expected = interface_area_for(size, (size[0], size[1]), (3840, 2160), false);
            assert!(near(rect, expected), "{size:?}: rect={rect:?} expected={expected:?}");
            let drawn_ar = (rect[2] * size[0] as f32) / (rect[3] * size[1] as f32);
            assert!((drawn_ar - 16.0 / 9.0).abs() < 1e-5, "{size:?}: drawn_ar={drawn_ar}");
        }
        for size in [[1280, 800], [1920, 1200], [2560, 1600]] {
            let (_, rect) = screen_rect(size);
            assert!(near(rect, [0.0, 0.05, 1.0, 0.9]), "{size:?}: rect={rect:?}");
        }
    }

    #[test]
    fn maps_interface_only_for_the_blended_plane_at_the_native_output() {
        let native = Some((5120, 1440));
        assert!(maps_interface(true, false, native, [5120, 1440], false));
        assert!(!maps_interface(true, false, native, [5120, 1440], true));
        // the scene plane, a HUD layout of the user's, no native output, or
        // a back buffer of another size (a resize in flight) is left alone
        assert!(!maps_interface(false, false, native, [5120, 1440], false));
        assert!(!maps_interface(true, true, native, [5120, 1440], false));
        assert!(!maps_interface(true, false, None, [5120, 1440], false));
        assert!(!maps_interface(true, false, native, [3440, 1440], false));
    }

    #[test]
    fn maps_interface_covers_native_16_10_outputs() {
        for (w, h) in [(1280, 800), (1920, 1200), (2560, 1600)] {
            let native = Some((w, h));
            assert!(maps_interface(true, false, native, [w, h], false));
            assert!(!maps_interface(true, false, native, [w, h], true));
            assert!(!maps_interface(false, false, native, [w, h], false));
            assert!(!maps_interface(true, true, native, [w, h], false));
            assert!(!maps_interface(true, false, None, [w, h], false));
            assert!(!maps_interface(true, false, native, [w + 1, h], false));
        }
    }

    #[test]
    fn aspect_viewport_matches_16_9_and_letterboxes_16_10_and_21_9() {
        assert!(aspect_viewport_for([3840, 2160], [1920, 1080]).is_none());
        assert!(aspect_viewport_for([3840, 2160], [2560, 1440]).is_none());
        // 1920x1200 (16:10): letterboxed vertically so displayed image is 1920x1080
        let vp = aspect_viewport_for([3840, 2160], [1920, 1200]).unwrap();
        assert_eq!(vp.TopLeftX, 0.0);
        assert!((vp.Height - 1944.0).abs() < 0.5);
        assert!((vp.TopLeftY - 108.0).abs() < 0.5);
        // 3440x1440 (21:9): pillarboxed horizontally so displayed image is 2560x1440
        let uw = aspect_viewport_for([3840, 2160], [3440, 1440]).unwrap();
        assert_eq!(uw.TopLeftY, 0.0);
        assert!((uw.Width - 2857.67).abs() < 1.0);
    }

    #[test]
    fn aspect_viewport_fills_a_native_32_10_window() {
        assert!(aspect_viewport_for([3840, 1200], [3840, 1200]).is_none());
    }

    #[test]
    fn aspect_viewport_preserves_16_9_16_10_ultrawide_and_4_3_invariants() {
        for size in [
            [1280, 800],
            [1920, 1200],
            [2560, 1600],
            [1920, 1080],
            [2560, 1440],
            [3840, 2160],
            [3440, 1440],
            [5120, 1440],
            [1024, 768],
            [1600, 1200],
        ] {
            assert!(aspect_viewport_for(size, size).is_none(), "matching {size:?}");
        }
        for win in [[1920, 1080], [2560, 1440], [3840, 2160]] {
            assert!(aspect_viewport_for([3840, 2160], win).is_none(), "16:9 {win:?}");
        }
        for win in [[1280, 800], [1920, 1200], [2560, 1600]] {
            let vp = aspect_viewport_for([3840, 2160], win).unwrap();
            assert_eq!(vp.TopLeftX, 0.0, "{win:?}");
            assert!((vp.TopLeftY - 108.0).abs() < 0.5, "{win:?}");
            assert!((vp.Height - 1944.0).abs() < 0.5, "{win:?}");
        }
        let uw21 = aspect_viewport_for([3840, 2160], [3440, 1440]).unwrap();
        assert_eq!(uw21.TopLeftY, 0.0);
        assert!((uw21.Width - 2857.67).abs() < 1.0);
        let uw32 = aspect_viewport_for([3840, 2160], [5120, 1440]).unwrap();
        assert_eq!(uw32.TopLeftY, 0.0);
        assert!((uw32.TopLeftX - 960.0).abs() < 0.5);
        assert!((uw32.Width - 1920.0).abs() < 0.5);
        for win in [[1024, 768], [1600, 1200]] {
            let vp = aspect_viewport_for([3840, 2160], win).unwrap();
            assert_eq!(vp.TopLeftX, 0.0, "{win:?}");
            assert!((vp.TopLeftY - 270.0).abs() < 0.5, "{win:?}");
            assert!((vp.Height - 1620.0).abs() < 0.5, "{win:?}");
        }
    }

    #[test]
    fn interface_plane_shaders_compile() {
        use windows::core::s;
        crate::host::compile(SOURCE, s!("corner"), s!("vs_5_1")).expect("plane vertex shader");
        crate::host::compile(SOURCE, s!("texel"), s!("ps_5_1")).expect("plane pixel shader");
    }

    fn bare_d3d12_device() -> Option<ID3D12Device> {
        use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
        use windows::Win32::Graphics::Dxgi::{
            CreateDXGIFactory2, DXGI_CREATE_FACTORY_FLAGS, IDXGIAdapter1, IDXGIFactory4,
        };

        let mut device: Option<ID3D12Device> = None;
        // SAFETY: `None` selects the default adapter and `&mut device` is a
        // valid stack out-pointer for the newly created COM interface.
        if unsafe { D3D12CreateDevice(None, D3D_FEATURE_LEVEL_12_0, &mut device) }.is_ok()
            && let Some(device) = device
        {
            return Some(device);
        }
        let mut warp: Option<ID3D12Device> = None;
        // SAFETY: valid DXGI flags and stack out-pointers; `adapter` stays
        // live through `D3D12CreateDevice`.
        unsafe {
            let factory: IDXGIFactory4 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)).ok()?;
            let adapter: IDXGIAdapter1 = factory.EnumWarpAdapter().ok()?;
            D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_12_0, &mut warp).ok()?;
        }
        warp
    }

    fn render_interface_plane(
        device: &ID3D12Device,
        src_size: [u32; 2],
        src_pixels: &[[u8; 4]],
        rt_size: [u32; 2],
        bg: [u8; 4],
    ) -> Vec<[u8; 4]> {
        use windows::Win32::Foundation::{CloseHandle, WAIT_OBJECT_0};
        use windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY;
        use windows::Win32::System::Threading::{CreateEventW, WaitForSingleObject};
        use windows::core::Interface;

        assert_eq!(src_pixels.len(), (src_size[0] * src_size[1]) as usize);
        let scales = interface_scales(rt_size, [u64::from(src_size[0]), u64::from(src_size[1])]);
        let pass = Pass::new(device).expect("create planes Pass");
        let pipeline = pass
            .pipeline(device, DXGI_FORMAT_R8G8B8A8_UNORM, true)
            .expect("compile planes pipeline");

        let make_resource = |heap_type, desc: D3D12_RESOURCE_DESC, state| -> ID3D12Resource {
            let heap = D3D12_HEAP_PROPERTIES {
                Type: heap_type,
                CreationNodeMask: 1,
                VisibleNodeMask: 1,
                ..Default::default()
            };
            let mut out = None;
            // SAFETY: valid heap/resource descriptors and stack out-pointer.
            unsafe {
                device
                    .CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, state, None, &mut out)
                    .expect("CreateCommittedResource");
            }
            out.expect("created resource")
        };
        let tex_desc = |w, h, flags| D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: u64::from(w),
            Height: h,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: DXGI_FORMAT_R8G8B8A8_UNORM,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
            Flags: flags,
            ..Default::default()
        };
        let buf_desc = |bytes| D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: bytes,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: D3D12_RESOURCE_FLAG_NONE,
            ..Default::default()
        };

        let src_pitch = (src_size[0] * 4).next_multiple_of(D3D12_TEXTURE_DATA_PITCH_ALIGNMENT);
        let rt_pitch = (rt_size[0] * 4).next_multiple_of(D3D12_TEXTURE_DATA_PITCH_ALIGNMENT);
        let src_tex = make_resource(
            D3D12_HEAP_TYPE_DEFAULT,
            tex_desc(src_size[0], src_size[1], D3D12_RESOURCE_FLAG_NONE),
            D3D12_RESOURCE_STATE_COPY_DEST,
        );
        let upload = make_resource(
            D3D12_HEAP_TYPE_UPLOAD,
            buf_desc(u64::from(src_pitch) * u64::from(src_size[1])),
            D3D12_RESOURCE_STATE_GENERIC_READ,
        );
        let rt = make_resource(
            D3D12_HEAP_TYPE_DEFAULT,
            tex_desc(rt_size[0], rt_size[1], D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET),
            D3D12_RESOURCE_STATE_RENDER_TARGET,
        );
        let readback = make_resource(
            D3D12_HEAP_TYPE_READBACK,
            buf_desc(u64::from(rt_pitch) * u64::from(rt_size[1])),
            D3D12_RESOURCE_STATE_COPY_DEST,
        );

        // SAFETY: `upload` is sized for `src_pitch * src_size[1]` bytes and
        // stays unmapped before GPU copy commands run.
        unsafe {
            let mut ptr = std::ptr::null_mut();
            upload
                .Map(0, Some(&D3D12_RANGE { Begin: 0, End: 0 }), Some(&mut ptr))
                .expect("map upload buffer");
            for y in 0..src_size[1] as usize {
                let src_row = src_pixels[y * src_size[0] as usize..(y + 1) * src_size[0] as usize]
                    .as_ptr()
                    .cast::<u8>();
                let dst_row = ptr.cast::<u8>().add(y * src_pitch as usize);
                std::ptr::copy_nonoverlapping(src_row, dst_row, src_size[0] as usize * 4);
            }
            upload.Unmap(0, None);
        }

        // SAFETY: all COM objects, heaps, views, and buffers remain live in
        // this stack frame until the fence wait completes before readback.
        unsafe {
            let rtv_heap: ID3D12DescriptorHeap = device
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
                    NumDescriptors: 1,
                    Flags: D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
                    NodeMask: 0,
                })
                .expect("create RTV heap");
            let rtv_handle = rtv_heap.GetCPUDescriptorHandleForHeapStart();
            device.CreateRenderTargetView(&rt, None, rtv_handle);

            let srv = D3D12_SHADER_RESOURCE_VIEW_DESC {
                Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
                Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                    Texture2D: D3D12_TEX2D_SRV { MostDetailedMip: 0, MipLevels: 1, ..Default::default() },
                },
            };
            device.CreateShaderResourceView(
                &src_tex,
                Some(&srv),
                D3D12_CPU_DESCRIPTOR_HANDLE { ptr: pass.cpu },
            );

            let queue: ID3D12CommandQueue = device
                .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                    Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                    ..Default::default()
                })
                .expect("CreateCommandQueue");
            let alloc: ID3D12CommandAllocator = device
                .CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)
                .expect("CreateCommandAllocator");
            let list: ID3D12GraphicsCommandList = device
                .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None)
                .expect("CreateCommandList");

            let placed = |resource: &ID3D12Resource, w, h, pitch| D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(resource),
                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                    PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                        Offset: 0,
                        Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                            Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                            Width: w,
                            Height: h,
                            Depth: 1,
                            RowPitch: pitch,
                        },
                    },
                },
            };
            let subresource = |resource: &ID3D12Resource| D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(resource),
                Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
            };

            let copy_dst_tex = subresource(&src_tex);
            let copy_src_buf = placed(&upload, src_size[0], src_size[1], src_pitch);
            list.CopyTextureRegion(&copy_dst_tex, 0, 0, 0, &copy_src_buf, None);
            list.ResourceBarrier(&[crate::host::transition(
                &src_tex,
                D3D12_RESOURCE_STATE_COPY_DEST,
                D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
            )]);

            let bg_f32 = [
                bg[0] as f32 / 255.0,
                bg[1] as f32 / 255.0,
                bg[2] as f32 / 255.0,
                bg[3] as f32 / 255.0,
            ];
            list.ClearRenderTargetView(rtv_handle, &bg_f32, None);
            list.SetDescriptorHeaps(&[Some(pass.views.clone())]);
            list.SetGraphicsRootSignature(&pass.root);
            list.SetPipelineState(&pipeline);
            list.SetGraphicsRootDescriptorTable(0, D3D12_GPU_DESCRIPTOR_HANDLE { ptr: pass.gpu });
            let constants: [u32; ROOT_CONSTANTS] = [
                1.0f32.to_bits(),
                200.0f32.to_bits(),
                0u32,
                scales[0].to_bits(),
                scales[1].to_bits(),
            ];
            list.SetGraphicsRoot32BitConstants(1, constants.len() as u32, constants.as_ptr().cast(), 0);
            list.OMSetRenderTargets(1, Some(&rtv_handle), false, None);
            list.RSSetViewports(&[D3D12_VIEWPORT {
                TopLeftX: 0.0,
                TopLeftY: 0.0,
                Width: rt_size[0] as f32,
                Height: rt_size[1] as f32,
                MinDepth: 0.0,
                MaxDepth: 1.0,
            }]);
            list.RSSetScissorRects(&[RECT {
                left: 0,
                top: 0,
                right: rt_size[0] as i32,
                bottom: rt_size[1] as i32,
            }]);
            list.IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY(4));
            list.DrawInstanced(3, 1, 0, 0);

            list.ResourceBarrier(&[crate::host::transition(
                &rt,
                D3D12_RESOURCE_STATE_RENDER_TARGET,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            )]);
            let copy_dst_buf = placed(&readback, rt_size[0], rt_size[1], rt_pitch);
            let copy_src_tex = subresource(&rt);
            list.CopyTextureRegion(&copy_dst_buf, 0, 0, 0, &copy_src_tex, None);
            list.Close().expect("Close command list");

            queue.ExecuteCommandLists(&[Some(list.cast().expect("ID3D12CommandList"))]);
            let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("CreateFence");
            let event = CreateEventW(None, false, false, None).expect("CreateEventW");
            queue.Signal(&fence, 1).expect("Signal");
            let registered = fence.SetEventOnCompletion(1, event);
            let waited = registered.map(|()| WaitForSingleObject(event, 10_000));
            CloseHandle(event).expect("CloseHandle");
            assert_eq!(waited.expect("SetEventOnCompletion"), WAIT_OBJECT_0, "planes GPU test fence wait");
            device.GetDeviceRemovedReason().expect("D3D12 device removed");

            let mut rb_ptr = std::ptr::null_mut();
            readback
                .Map(
                    0,
                    Some(&D3D12_RANGE { Begin: 0, End: (rt_pitch * rt_size[1]) as usize }),
                    Some(&mut rb_ptr),
                )
                .expect("map readback buffer");
            let mut out = vec![[0u8; 4]; (rt_size[0] * rt_size[1]) as usize];
            for y in 0..rt_size[1] as usize {
                let src_row = rb_ptr.cast::<u8>().add(y * rt_pitch as usize);
                let dst_row = out[y * rt_size[0] as usize..(y + 1) * rt_size[0] as usize]
                    .as_mut_ptr()
                    .cast::<u8>();
                std::ptr::copy_nonoverlapping(src_row, dst_row, rt_size[0] as usize * 4);
            }
            readback.Unmap(0, Some(&D3D12_RANGE { Begin: 0, End: 0 }));
            out
        }
    }

    #[test]
    fn both_edges_rule_enforced_for_top_bottom_and_side_bars() {
        let Some(device) = bare_d3d12_device() else {
            eprintln!("no D3D12 device: skipped");
            return;
        };
        let bg = [40u8, 120, 200, 255];
        let assert_near_pixel = |actual: [u8; 4], expected: [u8; 4], label: &str| {
            for (c, (a, e)) in actual.into_iter().zip(expected).enumerate() {
                assert!(
                    a.abs_diff(e) <= 1,
                    "{label}: channel {c} actual={actual:?} expected={expected:?}"
                );
            }
        };

        // Part A: 16:10 vertical extension (src 64x36 -> rt 64x40, scales = [0, 10/9]).
        let mut src_16_10 = vec![[0u8, 0, 0, 0]; 64 * 36];
        let set_16_10 = |buf: &mut [[u8; 4]], x_range: std::ops::Range<usize>, y: usize, px: [u8; 4]| {
            for x in x_range {
                buf[y * 64 + x] = px;
            }
        };
        // Band 0 (x=0..8): both opaque black, bottom alpha = 235 (~0.922 >= 0.90).
        set_16_10(&mut src_16_10, 0..8, 0, [0, 0, 0, 255]);
        set_16_10(&mut src_16_10, 0..8, 35, [0, 0, 0, 235]);
        // Band 1 (x=8..16): dark opaque top HUD only -> must discard, not streak.
        set_16_10(&mut src_16_10, 8..16, 0, [0, 0, 0, 255]);
        set_16_10(&mut src_16_10, 8..16, 35, [0, 0, 0, 0]);
        // Band 2 (x=16..24): dark opaque bottom HUD only -> must discard.
        set_16_10(&mut src_16_10, 16..24, 0, [0, 0, 0, 0]);
        set_16_10(&mut src_16_10, 16..24, 35, [0, 0, 0, 255]);
        // Band 3 (x=24..32): bottom non-black (40/255 > 0.03) -> must discard.
        set_16_10(&mut src_16_10, 24..32, 0, [0, 0, 0, 255]);
        set_16_10(&mut src_16_10, 24..32, 35, [40, 40, 40, 255]);
        // Band 4 (x=32..40): bottom alpha below threshold (220/255 < 0.90) -> must discard.
        set_16_10(&mut src_16_10, 32..40, 0, [0, 0, 0, 255]);
        set_16_10(&mut src_16_10, 32..40, 35, [0, 0, 0, 220]);
        // Band 5 (x=40..48): both near-black (5/255 <= 0.03) -> must emit pure black float4(0,0,0,1).
        set_16_10(&mut src_16_10, 40..48, 0, [5, 5, 5, 255]);
        set_16_10(&mut src_16_10, 40..48, 35, [5, 5, 5, 255]);
        // Band 6 (x=48..56): interior HUD content only, transparent edges.
        for y in 16..21 {
            set_16_10(&mut src_16_10, 48..56, y, [255, 0, 0, 255]);
        }

        let out_16_10 = render_interface_plane(&device, [64, 36], &src_16_10, [64, 40], bg);
        let px_16_10 = |x: usize, y: usize| out_16_10[y * 64 + x];

        // Band 0 uses min_a = 235/255 on both top (y=0) and bottom (y=39) strips.
        for y in [0usize, 39] {
            let p = px_16_10(4, y);
            assert_near_pixel(p, [3, 9, 16, 255], &format!("16:10 band 0 (4, {y})"));
            assert!(p[2] >= 14, "expected min_a blend at (4, {y}), got {p:?}");
        }
        // Bands 1..=4 discard into background on both strips.
        for (band, x) in [(1, 12usize), (2, 20), (3, 28), (4, 36)] {
            for y in [0usize, 39] {
                assert_eq!(px_16_10(x, y), bg, "16:10 band {band} ({x}, {y})");
            }
        }
        // Band 5 emits pure black instead of sampled [5, 5, 5, 255].
        for y in [0usize, 39] {
            assert_eq!(px_16_10(44, y), [0, 0, 0, 255], "16:10 band 5 (44, {y})");
        }
        // Band 6 preserves interior 16:9 HUD while discarding top/bottom strips.
        assert_eq!(px_16_10(52, 20), [255, 0, 0, 255], "16:10 band 6 interior");
        assert_eq!(px_16_10(52, 0), bg, "16:10 band 6 top strip");
        assert_eq!(px_16_10(52, 39), bg, "16:10 band 6 bottom strip");

        // Part B: 32:9 horizontal parity (src 32x18 -> rt 64x18, scales = [2.0, 0]).
        let mut src_32_9 = vec![[0u8, 0, 0, 0]; 32 * 18];
        for y in 0..6 {
            src_32_9[y * 32] = [0, 0, 0, 255];
            src_32_9[y * 32 + 31] = [0, 0, 0, 235];
        }
        for y in 6..12 {
            src_32_9[y * 32] = [0, 0, 0, 255];
            src_32_9[y * 32 + 31] = [0, 0, 0, 0];
        }
        for y in 12..18 {
            src_32_9[y * 32] = [0, 0, 0, 0];
            src_32_9[y * 32 + 31] = [0, 0, 0, 255];
        }

        let out_32_9 = render_interface_plane(&device, [32, 18], &src_32_9, [64, 18], bg);
        let px_32_9 = |x: usize, y: usize| out_32_9[y * 64 + x];

        for x in [4usize, 59] {
            let p = px_32_9(x, 3);
            assert_near_pixel(p, [3, 9, 16, 255], &format!("32:9 band 0 ({x}, 3)"));
            assert!(p[2] >= 14, "expected min_a blend at ({x}, 3), got {p:?}");
            assert_eq!(px_32_9(x, 9), bg, "32:9 band 1 ({x}, 9)");
            assert_eq!(px_32_9(x, 15), bg, "32:9 band 2 ({x}, 15)");
        }
    }
}
