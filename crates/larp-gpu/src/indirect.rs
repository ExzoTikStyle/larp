//! Indirect execution's arguments, bounded before the GPU reads them. The
//! title's own compute passes write most of them; a pass we drop or
//! translate wrongly leaves whatever the memory held, and a draw of four
//! billion vertices or a dispatch past the host's limits runs until the
//! host resets the display driver. So active records are copied and clamped
//! on the GPU into a device-local scratch buffer, just before execution, by a
//! compute shader of ours (HLSL compiled by the system's compiler; a 5.1
//! shader with its root signature inside), leaving the title's argument and
//! count buffers untouched.
//!
//! Each clamp of a recording writes a place of the list's scratch buffer
//! of its own (`HostList::indirect_slot`), which stays in the common state
//! as the host copies do: what orders the record's write before the
//! clamp's read is the title's barrier to execute-indirect, widened to the
//! clamp's compute read (`crate::barriers` `Read::widen`), and the clamp's
//! write before the fetch one global barrier after it
//! (`crate::barriers::Wait::ClampAfter`). The budget's words are touched
//! by atomics only (in the source below), between clamps unordered. The
//! executions that read the scratch record no barrier of their own.
//!
//! When a count buffer is given, threads at or past `min(max, count)` return
//! immediately without charging the list's budget or reading uninitialized
//! tail slots. Each list has a budget (2^27 vertex instances or threads,
//! groups counted as 64 threads, mesh groups as 128): active records past it
//! run empty, saturating without 32-bit wraparound so a list of thousands of
//! garbage records cannot run for seconds either.
//!
//! A draw record of 2^23 or more vertices or indices an instance, and a
//! mesh record over 65,535 groups, is a slot the title has not filled (it
//! leaves all ones there): such a record runs empty and charges nothing.
//!
//! shortcut: the bounds (below 2^23 vertices an instance, 2^26 vertex
//! instances, 65,535 groups per dimension and 2^20 per dispatch,
//! one-dimensional mesh dispatches, the budget) cut legitimate work beyond them; raise them if
//! the title needs more.

use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
use windows::Win32::Graphics::Direct3D::ID3DBlob;
use windows::Win32::Graphics::Direct3D12::*;
use windows::core::s;

use crate::host::{HostList, host};

// Written for both compilers `D3DCompile` may be: Microsoft's and, under
// Wine, vkd3d-shader's, which lacks `ByteAddressBuffer`/`RWByteAddressBuffer`
// methods, `[allow_uav_condition]`, and embedded `[RootSignature(...)]`.
// Root SRVs/UAVs take structured word buffers identically.
const SOURCE: &str = r#"
cbuffer Record : register(b0) {
    uint kind;
    uint stride;
    uint records;
    uint args_offset;
    // Bit 0: a count buffer bounds the records. Bit 2: one dispatch,
    // written as SPLIT records of at most 65,535 groups in x each. Bit 3:
    // the check below.
    uint has_count;
    // (In the check: the program's tag.)
    uint count_offset;
};
StructuredBuffer<uint> src_args : register(t0);
StructuredBuffer<uint> count_buf : register(t1);
RWStructuredBuffer<uint> dst_args : register(u0);
// The list's work so far (vertex instances, threads): past the budget,
// records run empty.
RWStructuredBuffer<uint> budget : register(u1);
static const uint BUDGET = 1u << 27;
// The vertices or indices an instance from which a draw record runs empty.
static const uint MOST_DRAW = 1u << 23;
// Groups of one dispatch; more run empty.
static const uint GROUPS = 1u << 20;
// Each group charges the budget once: the costs of its records go here,
// one thread charges their sum, saturating as each record would in lane
// order, and every thread then reads whether its own record fitted. A
// compare and swap per record, 64 threads racing for one word, cost a
// round for each record, and in memory the CPU maps (where the
// budget was) every atomic crosses the bus on a card of its own.
groupshared uint costs[64];
groupshared uint fits[64];
groupshared uint group_all_fit;
groupshared uint largest_asked;
groupshared uint all_asked;
groupshared uint changed_count;
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID, uint gi : SV_GroupIndex) {
    uint eff_count = records;
    // Bit 3: the check of one dispatch record executed as made (one group,
    // diagnostics): budget word 7 counts a record that asks more than
    // 65,535 groups in a dimension, word 8 takes the largest x, word 9 the
    // tag of a program whose record did. No record is active then: nothing
    // else is charged or written.
    if ((has_count & 8u) != 0) {
        if (id.x == 0) {
            uint at = args_offset / 4u;
            uint3 given = uint3(src_args[at], src_args[at + 1u], src_args[at + 2u]);
            uint was;
            if (max(given.x, max(given.y, given.z)) > 65535u) {
                InterlockedAdd(budget[7], 1u, was);
                InterlockedMax(budget[9], count_offset, was);
            }
            InterlockedMax(budget[8], given.x, was);
        }
        eff_count = 0;
    }
    bool split = (has_count & 4u) != 0;
    if ((has_count & 1u) != 0) {
        eff_count = min(eff_count, count_buf[count_offset / 4u]);
    }
    // Threads past the records take part in the group's charge (cost 0)
    // and store nothing.
    bool active = id.x < eff_count;
    uint stride_words = stride / 4u;
    uint src_at = (args_offset / 4u) + id.x * stride_words;
    uint dst_at = id.x * stride_words;
    uint rkind = kind;
    uint cost = 0;
    uint asked = 0;
    uint2 draw_counts = uint2(0, 0);
    uint3 groups = uint3(0, 0, 0);
    uint3 orig = uint3(0, 0, 0);
    if (gi == 0) {
        largest_asked = 0;
        all_asked = 0;
        changed_count = 0;
        group_all_fit = 0;
    }
    if (active && rkind <= 1) {
        // Draws: vertex or index count, then instances.
        uint2 want = uint2(src_args[src_at], src_args[src_at + 1u]);
        orig = uint3(want.x, want.y, 0u);
        // A record of MOST_DRAW vertices or indices an instance, or more, is
        // no draw of the title's (a slot it has not filled): it runs empty
        // and charges nothing (a window checker found 90 records of 2^24
        // vertices in one list).
        if (want.x >= MOST_DRAW) {
            want = uint2(0, 0);
        }
        uint count = want.x;
        uint instances = min(want.y, (1u << 26) / max(count, 1u));
        cost = count * instances;
        draw_counts = uint2(count, instances);
    } else if (active && rkind == 2) {
        uint3 given = uint3(src_args[src_at], src_args[src_at + 1u], src_args[src_at + 2u]);
        orig = given;
        uint3 g = min(given, uint3(65535u, 65535u, 65535u));
        // In parts: one dimension, and not the garbage of an argument
        // nothing wrote.
        if (split && g.y <= 1u && g.z <= 1u && given.x <= SPLIT * 65535u) {
            g.x = given.x;
        }
        // x * y fits 32 bits; the whole count may not.
        if (g.z != 0 && g.x * g.y > GROUPS / g.z) {
            g = uint3(0, 0, 0);
        }
        cost = g.x * g.y * g.z * 64u;
        groups = g;
    } else if (active) {
        // Mesh dispatches: the console's are one-dimensional.
        uint3 g = uint3(src_args[src_at], src_args[src_at + 1u], src_args[src_at + 2u]);
        orig = g;
        // A record over the most a dispatch runs is a slot the title has
        // not filled (all ones): empty, and not counted as asked either.
        // As 65,535 groups, its meshlets would read through the garbage
        // beside it, past every buffer.
        if (g.x > 65535u) {
            g = uint3(0, 0, 0);
        }
        asked = g.x;
        g = uint3(g.x, min(g.y, 1u), min(g.z, 1u));
        cost = g.x * g.y * g.z * 128u;
        groups = g;
    }
    costs[gi] = cost;
    GroupMemoryBarrierWithGroupSync();
    if (active && rkind > 2 && asked != 0) {
        // Diagnostics, in the budget buffer's next words (below): the
        // largest group count a mesh record asked for, and the groups
        // asked in all.
        uint was;
        InterlockedMax(largest_asked, asked, was);
        InterlockedAdd(all_asked, min(asked, 1u << 24), was);
    }
    // The group's own records: none for a group past a count buffer's
    // count (an execution may ask for thousands and count a few), which
    // touches the budget not at all, as its threads did not before.
    uint first = id.x - gi;
    uint n = eff_count > first ? min(64u, eff_count - first) : 0u;
    if (gi == 0 && n > 0) {
        // Pre-sum the group's cost once, breaking immediately with sticky
        // `BUDGET + 1u` on overflow so `BUDGET - total_cost` can never
        // underflow or wrap 32-bit unsigned arithmetic. When the whole group
        // fits, the CAS retries in O(1) and skips the per-record `fits[]`
        // pass; otherwise we fall back to the exact lane-order saturating walk.
        uint total_cost = 0;
        for (uint j = 0; j < n; j++) {
            uint c = costs[j];
            if (c > BUDGET - total_cost) {
                total_cost = BUDGET + 1u;
                break;
            }
            total_cost += c;
        }
        if (total_cost == 0) {
            group_all_fit = 1u;
        } else {
            uint before;
            InterlockedOr(budget[0], 0, before);
            bool all_fit = false;
            while (before < BUDGET) {
                uint next;
                if (total_cost <= BUDGET - before) {
                    next = before + total_cost;
                    all_fit = true;
                } else {
                    all_fit = false;
                    next = before;
                    for (uint j = 0; j < n; j++) {
                        uint c = costs[j];
                        if (c > 0 && next < BUDGET) {
                            next = (BUDGET - next <= c) ? BUDGET : (next + c);
                        }
                    }
                }
                if (next == before) break;
                uint prev;
                InterlockedCompareExchange(budget[0], before, next, prev);
                if (prev == before) break;
                before = prev;
            }
            if (all_fit && before < BUDGET) {
                group_all_fit = 1u;
            } else {
                uint at = before;
                for (uint k = 0; k < n; k++) {
                    uint c = costs[k];
                    uint fit = 1;
                    if (c > 0) {
                        fit = (at < BUDGET && BUDGET - at >= c) ? 1u : 0u;
                        at = (at >= BUDGET || BUDGET - at <= c) ? BUDGET : (at + c);
                    }
                    fits[k] = fit;
                }
            }
        }
    }
    GroupMemoryBarrierWithGroupSync();
    bool over = active && group_all_fit == 0u && fits[gi] == 0u;
    if (active) {
        // Diagnostics, budget words 5 and 6: aggregate changed records in
        // group-shared memory instead of issuing per-thread global atomics,
        // reusing the cached original words instead of re-reading src_args.
        bool changed;
        if (rkind <= 1) {
            uint2 out2 = over ? uint2(0, 0) : draw_counts;
            changed = out2.x != orig.x || out2.y != orig.y;
        } else {
            uint3 out3 = over ? uint3(0, 0, 0) : groups;
            changed = out3.x != orig.x || out3.y != orig.y || out3.z != orig.z;
        }
        if (changed) {
            uint was;
            InterlockedAdd(changed_count, 1u, was);
        }
    }
    GroupMemoryBarrierWithGroupSync();
    if (gi == 0 && n > 0) {
        uint was;
        if (rkind > 2 && all_asked != 0) {
            InterlockedMax(budget[1], largest_asked, was);
            InterlockedAdd(budget[2], all_asked, was);
        }
        InterlockedAdd(budget[6], n, was);
        if (changed_count != 0) {
            InterlockedAdd(budget[5], changed_count, was);
        }
    }
    if (!active) {
        return;
    }
    if (rkind <= 1) {
        if (over) {
            draw_counts = uint2(0, 0);
        }
        dst_args[dst_at] = draw_counts.x;
        dst_args[dst_at + 1u] = draw_counts.y;
        for (uint off = 2u; off < stride_words; off += 1u) {
            dst_args[dst_at + off] = src_args[src_at + off];
        }
    } else {
        if (over) {
            groups = uint3(0, 0, 0);
        }
        if (split) {
            for (uint part = 0; part < SPLIT; part++) {
                uint before = part * 65535u;
                uint x = groups.x > before ? min(groups.x - before, 65535u) : 0u;
                dst_args[dst_at + part * 3u] = x;
                dst_args[dst_at + part * 3u + 1u] = groups.y;
                dst_args[dst_at + part * 3u + 2u] = groups.z;
            }
            return;
        }
        dst_args[dst_at] = groups.x;
        dst_args[dst_at + 1u] = groups.y;
        dst_args[dst_at + 2u] = groups.z;
        for (uint off = 3u; off < stride_words; off += 1u) {
            dst_args[dst_at + off] = src_args[src_at + off];
        }
    }
}
"#;

struct Clamp {
    root: ID3D12RootSignature,
    pso: ID3D12PipelineState,
}

// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for Clamp {}
// SAFETY: as above.
unsafe impl Sync for Clamp {}

fn clamp() -> Option<&'static Clamp> {
    static CLAMP: std::sync::OnceLock<Option<Clamp>> = std::sync::OnceLock::new();
    CLAMP
        .get_or_init(|| match make() {
            Ok(c) => Some(c),
            Err(e) => {
                tracing::warn!(error = %e, "no argument clamp: indirect execution dropped");
                None
            }
        })
        .as_ref()
}

/// The clamp's pipeline: one of our own that any run can make, for what
/// the host says of itself in a pipeline's cached blob
/// (`crate::pipeline::blobs`).
pub(crate) fn own_pipeline() -> Option<&'static ID3D12PipelineState> {
    clamp().map(|c| &c.pso)
}

fn make() -> windows::core::Result<Clamp> {
    let device = &host().ok_or_else(windows::core::Error::empty)?.device;
    make_for(device)
}

fn make_for(device: &ID3D12Device) -> windows::core::Result<Clamp> {
    make_from(device, &split_mode().source())
}

/// The clamp compiled from `source`.
fn make_from(device: &ID3D12Device, source: &str) -> windows::core::Result<Clamp> {
    let mut code: Option<ID3DBlob> = None;
    let mut errors: Option<ID3DBlob> = None;
    // SAFETY: the source and names live through the call; out pointers ours.
    let compiled = unsafe {
        D3DCompile(
            source.as_ptr().cast(),
            source.len(),
            s!("clamp"),
            None,
            None,
            s!("main"),
            s!("cs_5_1"),
            0,
            0,
            &mut code,
            Some(&mut errors),
        )
    };
    if let Err(e) = compiled {
        if let Some(errors) = errors {
            // SAFETY: the blob's own bytes.
            let text = unsafe {
                std::slice::from_raw_parts(
                    errors.GetBufferPointer().cast::<u8>(),
                    errors.GetBufferSize(),
                )
            };
            tracing::warn!("argument clamp: its shader did not compile: {}", String::from_utf8_lossy(text));
        }
        return Err(e);
    }
    let code = code.ok_or_else(windows::core::Error::empty)?;
    let root = root_signature(device)?;
    // SAFETY: the blob's own bytes.
    unsafe {
        let bytes =
            std::slice::from_raw_parts(code.GetBufferPointer().cast::<u8>(), code.GetBufferSize());
        let pso = device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
            pRootSignature: std::mem::transmute_copy(&root),
            CS: D3D12_SHADER_BYTECODE {
                pShaderBytecode: bytes.as_ptr().cast(),
                BytecodeLength: bytes.len(),
            },
            ..Default::default()
        })?;
        Ok(Clamp { root, pso })
    }
}

/// Constants b0 (six words), SRVs t0..t1, and UAVs u0..u1.
fn root_signature(device: &ID3D12Device) -> windows::core::Result<ID3D12RootSignature> {
    crate::host::root_signature_from_params(
        device,
        &[
            crate::host::root_param_constants(0, 6),
            crate::host::root_param_descriptor(D3D12_ROOT_PARAMETER_TYPE_SRV, 0),
            crate::host::root_param_descriptor(D3D12_ROOT_PARAMETER_TYPE_SRV, 1),
            crate::host::root_param_descriptor(D3D12_ROOT_PARAMETER_TYPE_UAV, 0),
            crate::host::root_param_descriptor(D3D12_ROOT_PARAMETER_TYPE_UAV, 1),
        ],
    )
}

/// Minimum record byte stride for a supported PC indirect argument `kind`.
fn min_stride(kind: u32) -> Option<u32> {
    match kind {
        0 => Some(16),
        1 => Some(20),
        2 | 10 => Some(12),
        _ => None,
    }
}

/// Validates record alignment and returns the scratch byte size `stride * records`.
fn validate_layout(
    (kind, stride, records): (u32, u32, u32),
    src_offset: u64,
    count_offset: Option<u64>,
) -> Option<u64> {
    let min = min_stride(kind)?;
    if stride < min || !stride.is_multiple_of(4) || !src_offset.is_multiple_of(4) {
        return None;
    }
    if count_offset.is_some_and(|off| !off.is_multiple_of(4)) {
        return None;
    }
    let bytes = u64::from(stride).checked_mul(u64::from(records))?;
    (bytes <= u64::from(u32::MAX)).then_some(bytes)
}

/// The most groups in one dispatch dimension.
pub(crate) const PART: u32 = D3D12_CS_DISPATCH_MAX_THREAD_GROUPS_PER_DIMENSION;
/// The stride of the clamped dispatch records.
pub(crate) const PART_BYTES: u64 = size_of::<D3D12_DISPATCH_ARGUMENTS>() as u64;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SplitMode {
    Wine,
    Native,
    Extended,
}

// Four records cover the offered grids. Six are opt-in for testing
// larger workloads until a supported grid actually needs them.
const PARTS_SETTING: &str = "LARP_INDIRECT_PARTS";

// The clamp is compiled once. Its limit, the scratch range and the
// ExecuteIndirect loop must use the same choice for the entire process.
fn split_mode() -> SplitMode {
    static MODE: std::sync::OnceLock<SplitMode> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| {
        SplitMode::select(crate::host::on_wine(), std::env::var_os(PARTS_SETTING).as_deref())
    })
}

impl SplitMode {
    fn select(on_wine: bool, value: Option<&std::ffi::OsStr>) -> Self {
        if on_wine {
            Self::Wine
        } else if larp_core::switch::word_in(PARTS_SETTING, value, &["4", "6"]) == Some("6") {
            Self::Extended
        } else {
            Self::Native
        }
    }

    fn capacity(self) -> u32 {
        match self {
            Self::Wine | Self::Native => 4,
            Self::Extended => 6,
        }
    }

    fn bytes(self) -> u64 {
        u64::from(self.capacity()) * PART_BYTES
    }

    fn source(self) -> String {
        format!("static const uint SPLIT = {};\n{SOURCE}", self.capacity())
    }
}

/// Records, in `list`, the non-destructive clamp of the record at `src` of
/// one dispatch that a program with a group base runs
/// (`larp_shader::emit::USER_GROUP_BASE`), one of [`OVER`], into a
/// device-local scratch buffer ([`record_clamp_at`]). The records follow each
/// other in the scratch buffer, of which the first has the first [`PART`]
/// groups in x and the next the ones after (empty if there are none). The
/// console runs 115,200 groups in one dispatch (the title's final
/// gather of indirect light: 8 for each 16x16 tile of 2560x1440); clamped
/// to what the host runs, the tiles at the bottom of the screen kept what
/// they showed before. The scratch buffer, and where in it the records are.
pub(crate) fn bound_split(
    list: &HostList,
    src: (&ID3D12Resource, u64),
    plan: SplitPlan,
) -> Option<(ID3D12Resource, u64)> {
    let spec = (2, PART_BYTES as u32, 1);
    validate_layout(spec, src.1, None)?;
    let (c, budget) = (clamp()?, list.budget()?);
    let (dst, at) = list.indirect_slot(plan.mode.bytes())?;
    clamp_into_at(list, c, (&dst, at), budget, src, None, spec, IN_PARTS).then_some((dst, at))
}

/// Bits of the clamp's `has_count`.
const IN_PARTS: u32 = 4;
/// The check of a record executed as made ([`record_check`]).
#[cfg(feature = "diagnostics")]
const CHECK: u32 = 8;

/// Why an indirect dispatch of a program with a group base is executed as
/// the title made it, not in parts ([`bounded`]): what keeps its record at
/// or below [`PART`] groups in x, or that nothing read
/// says it can pass them.
#[cfg(feature = "diagnostics")]
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Bound {
    /// The CPU writes the count and caps it: the batch cull's blocks
    /// (at most 17 and 1,024).
    Cpu = 0,
    /// The writer adds a fixed amount once per group of a dispatch of its
    /// own (the classified gathers, at most 9,180 at 2160p; the
    /// reconstruction, 1,170 at 1080p; the water simulation, 1,024).
    Writer = 1,
    /// The writer adds once per 16x16 tile of the screen.
    Screen = 2,
    /// No bound is read for it, and nothing read says its record can pass
    /// the limit (it is not one of [`OVER`]); a diagnostics build checks
    /// every such record ([`record_check`]).
    Unread = 3,
}

#[derive(Clone, Copy)]
enum Grid {
    Tile8,
    FinalGather,
    Content,
}

/// Programs that can exceed [`PART`] groups in x, sorted by hash.
const OVER: &[(&str, Grid)] = &[
    ("0ea6fac38d096770", Grid::Content),     // DenoiseShadowMaskLDSPacked
    ("1f1fbd86759b3da2", Grid::Tile8),       // ProjDecalReduceClassification_Scalarized
    ("2dc364df5d3278b8", Grid::FinalGather), // FinalGather_0_1_1_0
    ("34992f2b65a789a5", Grid::Tile8),       // TemporalResolve1_Alpha
    ("559d9f0184e15fe3", Grid::Content),     // TraceShadowRays_Checkerboard
    ("71883e40620a567a", Grid::Tile8),       // TemporalResolve2_Opaque_FrameStatistics
    ("940c2635dc1312f4", Grid::FinalGather), // FinalGather_1_1_1_0
    ("b96880482a17f632", Grid::Tile8),       // ProjDecalReduceClassification_Vectorized
    ("c4183d3cbee28e8e", Grid::Tile8),       // ProjDecalResolve_Vectorized
    ("cad2edef5ecea3ba", Grid::Tile8),       // Transmission
    ("e4a9f58e3acfcf7b", Grid::Tile8),       // ProjDecalResolve_Scalarized
];

/// The clamp's capacity and the prefix executed without a count buffer.
#[derive(Clone, Copy)]
pub(crate) struct SplitPlan {
    mode: SplitMode,
    unconditional: u32,
}

/// None for a program executed as made. Even a one-record prefix keeps
/// the clamp. Output can be smaller than the scene (see `output_mode::resolve`),
/// so the GPU decides the tail.
pub(crate) fn split_plan(hash: &str, output: (u32, u32)) -> Option<SplitPlan> {
    split_mode().plan(hash, output)
}

impl SplitMode {
    fn plan(self, hash: &str, (width, height): (u32, u32)) -> Option<SplitPlan> {
        let i = OVER.binary_search_by_key(&hash, |&(h, _)| h).ok()?;
        let mut plan = SplitPlan { mode: self, unconditional: self.capacity() };
        // vkd3d-proton has to emulate count-buffered dispatches. Keep the
        // plain dispatches there and for grids we cannot estimate.
        if self == Self::Wine || !(1..=5120).contains(&width) || !(1..=2160).contains(&height) {
            return Some(plan);
        }
        let groups = match OVER[i].1 {
            Grid::Content => return Some(plan),
            Grid::Tile8 => width.div_ceil(8) * height.div_ceil(8),
            Grid::FinalGather => width.div_ceil(16) * height.div_ceil(16) * 8,
        };
        plan.unconditional = groups.div_ceil(PART).min(self.capacity());
        Some(plan)
    }
}

/// One dispatch in the scratch buffer and its first group in the original grid.
struct SplitRecord {
    base: u32,
    at: u64,
    count_at: Option<u64>,
}

/// Beyond the expected grid, use the clamped X word itself as the command
/// count. ExecuteIndirect runs min(1, X) commands, so even a resize between
/// recording and execution can never suppress a nonempty part.
fn split_records(at: u64, plan: SplitPlan) -> impl Iterator<Item = SplitRecord> {
    (0..plan.mode.capacity()).map(move |part| {
        let at = at + u64::from(part) * PART_BYTES;
        SplitRecord { base: part * PART, at, count_at: (part >= plan.unconditional).then_some(at) }
    })
}

/// Dispatches the clamped parts and restores the group base to zero.
///
/// # Safety
/// The list must be open with a compute pipeline whose group base is at
/// `(param, dword)`. The dispatch signature and the records from `bound_split`
/// with the same plan must outlive execution.
pub(crate) unsafe fn execute_split(
    list: &HostList,
    signature: &ID3D12CommandSignature,
    (buffer, at): (&ID3D12Resource, u64),
    (param, dword): (u32, u32),
    plan: SplitPlan,
) {
    // SAFETY: the caller supplies the live pipeline and scratch range. Each
    // count, when present, is the first word of the same dispatch record.
    unsafe {
        for part in split_records(at, plan) {
            list.list.SetComputeRoot32BitConstant(param, part.base, dword);
            let count = part.count_at.map(|_| buffer);
            list.list.ExecuteIndirect(signature, 1, buffer, part.at, count, part.count_at.unwrap_or(0));
        }
        list.list.SetComputeRoot32BitConstant(param, 0, dword);
    }
}

/// The programs whose record's bound is read ([`Bound`]), by hash, in
/// order.
#[cfg(feature = "diagnostics")]
const BOUNDED: &[(&str, Bound)] = &[
    ("0184869d6e47e5fa", Bound::Writer), // Gather_Classified_8
    ("037ba4fa5aecbf89", Bound::Writer), // Gather_Classified_15
    ("06796b9a23b4a7b1", Bound::Writer), // GatherRaymarchedLocalLightsClassified13
    ("0a4eca09cad151c0", Bound::Writer), // Gather_Classified_31
    ("0d6e8ac93ccea91b", Bound::Writer), // GatherRaymarchedLocalLightsClassified6
    ("13f18b271bfdaca6", Bound::Writer), // GatherRaymarchedLocalLightsClassified28
    ("1ac5f63486c4698b", Bound::Writer), // GatherRaymarchedLocalLightsClassified30
    ("20ab5ea44cad8dca", Bound::Writer), // GatherRaymarchedLocalLightsClassified3
    ("26cf79a814c4a7c8", Bound::Writer), // Gather_Classified_25
    ("2854b7f2e22168ed", Bound::Screen), // NearPlaneTileClassificationSingleRender_UseEarlyOut
    ("2862e80ae0bfbd1f", Bound::Writer), // Gather_Classified_5
    ("2d1a812e23c2b70f", Bound::Writer), // GatherRaymarchedLocalLightsClassified11
    ("2dc1a06791036e46", Bound::Writer), // GatherRaymarchedLocalLightsClassified8
    ("374e035a642e7955", Bound::Screen), // NearPlaneTileClassificationSingleRender_BoundsCheck_UseEarlyOut
    ("38c735dff962d023", Bound::Writer), // Sweep
    ("3b471c122be79b3e", Bound::Cpu), // BatchCullMeshlets
    ("481d8caa494c661c", Bound::Writer), // Gather_Classified_22
    ("4a88a9732b2f30c4", Bound::Writer), // GatherRaymarchedLocalLightsClassified10
    ("4c97c2ac777ebc3c", Bound::Writer), // GatherRaymarchedLocalLightsClassified5
    ("4c9cd93d98b9347f", Bound::Writer), // GatherRaymarchedLocalLightsClassified15
    ("4fed4bf6248dbea2", Bound::Writer), // GatherRaymarchedLocalLightsClassified29
    ("542917a7b1af4dcd", Bound::Writer), // GatherRaymarchedLocalLightsClassified21
    ("5b919f378a79b1a1", Bound::Writer), // GatherRaymarchedLocalLightsClassified19
    ("5d31643ffcd84085", Bound::Writer), // Gather_Classified_27
    ("5d6ccbb896943e8f", Bound::Screen), // NearPlaneTileClassificationSingleRender
    ("5e197ce95da2d6ad", Bound::Writer), // GatherRaymarchedLocalLightsClassified22
    ("63381c3250b287fa", Bound::Screen), // SpatialFilter_Std
    ("6697dff15287e544", Bound::Writer), // GatherRaymarchedLocalLightsClassified16
    ("6f47c21364591991", Bound::Screen), // NearPlaneTileClassificationSingleRender_BoundsCheck
    ("7398df71d31fc190", Bound::Writer), // GatherRaymarchedLocalLightsClassified4
    ("756fa3f4e4b4e935", Bound::Writer), // Gather_Classified_29
    ("764ca63daec9c616", Bound::Cpu), // BatchCullMeshlets_ParaboloidShadows
    ("776d835da5ffa646", Bound::Writer), // Gather_Classified_18
    ("782e8e19cfa21ce1", Bound::Writer), // GatherRaymarchedLocalLightsClassified12
    ("7a071f906f98311b", Bound::Writer), // GatherRaymarchedLocalLightsClassified20
    ("7c1419b5888b6d38", Bound::Writer), // Gather_Classified_4
    ("7cd148448c6f5f5e", Bound::Screen), // ClearTileSingleRender
    ("84eafa50504bc9ef", Bound::Writer), // Gather_Classified_16
    ("85f8e9aba7fde2a6", Bound::Writer), // Gather_Classified_20
    ("87df99711607dd60", Bound::Writer), // Gather_Classified_19
    ("8a7b68076089f7a8", Bound::Writer), // Gather_Classified_17
    ("8bbcbda6008eaa37", Bound::Writer), // Gather_Classified_2
    ("8d0899ce5fcf72a7", Bound::Writer), // GatherRaymarchedLocalLightsClassified9
    ("90f66a7ce8cd6085", Bound::Writer), // Gather_Classified_7
    ("9146291b38ea9ce1", Bound::Cpu), // BatchCullInitArgs
    ("915ed81ea580a276", Bound::Writer), // Gather_Classified_3
    ("919bafe017d59512", Bound::Writer), // Gather_Classified_11
    ("95233550c259a69e", Bound::Writer), // GatherRaymarchedLocalLightsClassified31
    ("962a7cfc5520cf4f", Bound::Writer), // GatherRaymarchedLocalLightsClassified7
    ("982f3cccd5c04294", Bound::Writer), // ReconstructRaymarchClassifiedNoAlpha
    ("9c15f00bc28065f6", Bound::Writer), // GatherRaymarchedLocalLightsClassified0
    ("9c6637ef8c1f1d96", Bound::Writer), // Gather_Classified_13
    ("a76402b7158613cf", Bound::Writer), // Gather_Classified_23
    ("a9983f75e1e974a1", Bound::Writer), // GatherRaymarchedLocalLightsClassified14
    ("aa1b3f9d32f16240", Bound::Screen), // FillTileSingleRender
    ("ab8bd5a9904baf76", Bound::Writer), // GatherRaymarchedLocalLightsClassified2
    ("b3077d23eaff71b8", Bound::Writer), // Gather_Classified_14
    ("b461734931c923ed", Bound::Writer), // GatherRaymarchedLocalLightsClassified18
    ("b4939788e50c1ed7", Bound::Writer), // Gather_Classified_12
    ("b90ad53ea8b086b0", Bound::Writer), // GatherRaymarchedLocalLightsClassified26
    ("bba90b2f0ff2eada", Bound::Writer), // Gather_Classified_9
    ("bc6ca78d5425c179", Bound::Writer), // Gather_Classified_1
    ("c33149466b5352ed", Bound::Writer), // Gather_Classified_28
    ("c5c4a7e31b5aa399", Bound::Writer), // GatherRaymarchedLocalLightsClassified27
    ("c7feccae4e01e454", Bound::Writer), // Gather_Classified_0
    ("ce30cb330ef34306", Bound::Writer), // Gather_Classified_10
    ("d1934235b4c1a802", Bound::Writer), // GatherRaymarchedLocalLightsClassified17
    ("d6328cc01ebc6026", Bound::Screen), // FillTileSingleRender_BoundsCheck
    ("d650520811a54b13", Bound::Screen), // ClearTileSingleRender_BoundsCheck
    ("d9978c76c746d809", Bound::Writer), // ReconstructRaymarchClassifiedFull
    ("dafaedf3b3cf3c09", Bound::Writer), // GatherRaymarchedLocalLightsClassified1
    ("db18772fff8e2c62", Bound::Writer), // Gather_Classified_21
    ("dd1a1a8167ae636e", Bound::Writer), // Gather_Classified_24
    ("df3aef23e6df0b24", Bound::Writer), // Gather_Classified_6
    ("e1efefa86dc88889", Bound::Writer), // ComputeTimestep
    ("e5008781a83e9e6d", Bound::Writer), // Gather_Classified_26
    ("e510f34f4e2abadb", Bound::Writer), // GatherRaymarchedLocalLightsClassified23
    ("e71c92f2a86c8760", Bound::Writer), // GatherRaymarchedLocalLightsClassified24
    ("e8dae012dd07a9ba", Bound::Cpu), // BatchCullMeshlets_ParaboloidShadows_Prev
    ("ede59e0c382bd4d9", Bound::Writer), // Gather_Classified_30
    ("fb251bdc3c450bd3", Bound::Writer), // GatherRaymarchedLocalLightsClassified25
    ("fc5e66f8f873d3bb", Bound::Cpu), // BatchCullMeshlets_Prev
    ("ff6fdf23ce0b9048", Bound::Screen), // SpatialFilter
];

/// Why a program outside [`OVER`] is executed as made.
#[cfg(feature = "diagnostics")]
pub(crate) fn bounded(hash: &str) -> Bound {
    BOUNDED.binary_search_by(|(h, _)| (*h).cmp(hash)).map_or(Bound::Unread, |i| BOUNDED[i].1)
}

/// Diagnostics: in `list`, before the execution of the record at `src` of a
/// program [`bounded`] exempts, one group of the clamp's pipeline that reads
/// the record and notes in the list's budget words whether a dimension
/// passes [`PART`] (word 7) and the largest x (word 8). It writes no record
/// and charges no budget: no barrier after it. The title's barrier that
/// orders the clamp's read of a record (`crate::barriers` `Read::widen`)
/// orders it. Replaces the list's compute root signature and pipeline
/// (callers bind theirs after). False, with nothing recorded, if the
/// record or the clamp is not there.
#[cfg(feature = "diagnostics")]
pub(crate) fn record_check(list: &HostList, (src, src_offset): (&ID3D12Resource, u64), tag: u32) -> bool {
    let Some(bytes) = validate_layout((2, 12, 1), src_offset, None) else { return false };
    let (Some(c), Some(budget)) = (clamp(), list.budget()) else { return false };
    // SAFETY: a live D3D12 buffer resource.
    let base = unsafe { src.GetGPUVirtualAddress() };
    let (src_gpu, args_offset) = match src_offset.checked_add(bytes).filter(|&end| end <= u64::from(u32::MAX)) {
        Some(_) => (base, src_offset as u32),
        None => (base + src_offset, 0),
    };
    if !src_gpu.is_multiple_of(4) || !budget.is_multiple_of(4) {
        return false;
    }
    list.note_op(|| "check (ours, the group counts of a record executed as made by its count's bound)".to_owned());
    let constants = [2u32, 12, 1, args_offset, CHECK, tag];
    // SAFETY: an open list; our root signature and pipeline; the record's
    // buffer and the list's budget words, live. Nothing is written but the
    // budget's words 7 and 8, by atomics.
    unsafe {
        let l = &list.list;
        l.SetComputeRootSignature(&c.root);
        l.SetPipelineState(&c.pso);
        l.SetComputeRootUnorderedAccessView(4, budget);
        l.SetComputeRoot32BitConstants(0, 6, constants.as_ptr().cast(), 0);
        l.SetComputeRootShaderResourceView(1, src_gpu);
        l.SetComputeRootShaderResourceView(2, src_gpu);
        // Not written in the check mode.
        l.SetComputeRootUnorderedAccessView(3, budget);
        l.Dispatch(1, 1, 1);
    }
    true
}

/// Diagnostics, from the budget words of a list's last run (word 7: exempt
/// records that asked more than [`PART`] groups in a dimension; word 8: the
/// largest x one asked; word 9: the tag of a program one of them was of,
/// its hash's first eight digits), since the last report.
#[cfg(feature = "diagnostics")]
pub(crate) static EXEMPT_ASKED: [std::sync::atomic::AtomicU64; 3] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// The clamp into `list`'s scratch buffer `dst` from `at` bytes on, a place
/// no earlier clamp of the recording wrote (`HostList::indirect_slot`):
/// the scratch stays common, nothing orders the clamp's write after earlier
/// work (the title's barrier, widened, orders the record it reads), and one
/// global barrier orders it before the fetch.
#[allow(clippy::too_many_arguments)]
fn clamp_into_at(
    list: &HostList,
    c: &Clamp,
    (dst, at): (&ID3D12Resource, u64),
    budget: u64,
    src: (&ID3D12Resource, u64),
    count: Option<(&ID3D12Resource, u64)>,
    spec: (u32, u32, u32),
    how: u32,
) -> bool {
    let recorded = record_clamp_at(c, &list.list, (dst, at), budget, src, count, spec, how);
    if recorded {
        crate::barriers::wait(list, crate::barriers::Wait::ClampAfter);
    }
    recorded
}

/// Records the clamp, the records written from `dst_at` bytes into `dst`,
/// with no barrier and no transition ([`record_passes`]). `how`:
/// [`IN_PARTS`], one dispatch in parts ([`bound_split`]); 0, not. False,
/// with nothing recorded, if the layout or the addresses do not fit the
/// clamp.
#[allow(clippy::too_many_arguments)]
fn record_clamp_at(
    c: &Clamp,
    l: &ID3D12GraphicsCommandList,
    (dst, dst_at): (&ID3D12Resource, u64),
    budget: u64,
    (src, src_offset): (&ID3D12Resource, u64),
    count: Option<(&ID3D12Resource, u64)>,
    (kind, stride, records): (u32, u32, u32),
    how: u32,
) -> bool {
    let Some(bytes) = validate_layout(
        (kind, stride, records),
        src_offset,
        count.map(|(_, off)| off),
    ) else {
        return false;
    };
    // SAFETY: live D3D12 buffer resources.
    let (src_base, dst_gpu) = unsafe { (src.GetGPUVirtualAddress(), dst.GetGPUVirtualAddress() + dst_at) };
    if !src_base.is_multiple_of(4) || !dst_gpu.is_multiple_of(4) || !budget.is_multiple_of(4) {
        return false;
    }
    let (src_gpu, args_offset) = match src_offset
        .checked_add(bytes)
        .filter(|&end| end <= u64::from(u32::MAX))
    {
        Some(_) => (src_base, src_offset as u32),
        None => {
            let Some(rebased) = src_base.checked_add(src_offset) else {
                return false;
            };
            (rebased, 0)
        }
    };
    let (count_gpu, has_count, count_offset) = match count {
        Some((buf, off)) => {
            // SAFETY: a live D3D12 buffer resource.
            let base = unsafe { buf.GetGPUVirtualAddress() };
            if !base.is_multiple_of(4) {
                return false;
            }
            match off.checked_add(4).filter(|&end| end <= u64::from(u32::MAX)) {
                Some(_) => (base, 1u32, off as u32),
                None => {
                    let Some(rebased) = base.checked_add(off) else {
                        return false;
                    };
                    (rebased, 1u32, 0u32)
                }
            }
        }
        None => (src_gpu, 0u32, 0u32),
    };
    let constants = [kind, stride, records, args_offset, has_count | how, count_offset];
    record_passes(c, l, budget, &[(src_gpu, count_gpu, dst_gpu, constants, records)]);
    true
}

/// One pass of the clamp: the source, count (or table) and destination
/// GPU addresses, its constants, and its records.
type Pass = (u64, u64, u64, [u32; 6], u32);

/// Records `passes` into `l`, the passes alone (the caller orders them,
/// [`clamp_into_at`]).
fn record_passes(c: &Clamp, l: &ID3D12GraphicsCommandList, budget: u64, passes: &[Pass]) {
    // Diagnostics: counted.
    #[cfg(feature = "diagnostics")]
    crate::copystat::add(crate::copystat::C::IndirectBounded, 1);
    // SAFETY: an open list; our root signature and pipeline; live source,
    // count, scratch destination, and budget buffers. `src` and `count` stay
    // in `COMMON` / `GENERIC_READ` via implicit buffer promotion, and the
    // scratch destination stays `COMMON`, as the host copies do.
    unsafe {
        let mut bound = false;
        for &(src_gpu, count_gpu, dst_gpu, constants, records) in passes {
            if records == 0 {
                continue;
            }
            if !bound {
                l.SetComputeRootSignature(&c.root);
                l.SetPipelineState(&c.pso);
                l.SetComputeRootUnorderedAccessView(4, budget);
                bound = true;
            }
            l.SetComputeRoot32BitConstants(0, 6, constants.as_ptr().cast(), 0);
            l.SetComputeRootShaderResourceView(1, src_gpu);
            l.SetComputeRootShaderResourceView(2, count_gpu);
            l.SetComputeRootUnorderedAccessView(3, dst_gpu);
            l.Dispatch(records.div_ceil(64), 1, 1);
        }
    }
}

#[cfg(test)]
mod clamp_shader_tests {
    use windows::Win32::Foundation::CloseHandle;
    use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
    use windows::Win32::Graphics::Direct3D::{D3D_FEATURE_LEVEL_12_0, ID3DBlob};
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;
    use windows::Win32::System::Threading::{CreateEventW, INFINITE, WaitForSingleObject};
    use windows::core::{Interface, PCSTR, s};

    use super::{IN_PARTS, SOURCE, SplitMode, make_for, record_clamp_at};

    #[test]
    fn clamp_shader_compiles_and_uses_group_aggregated_atomics() {
        assert!(SOURCE.contains("InterlockedAdd(budget[6], n, was)"));
        assert!(SOURCE.contains("InterlockedAdd(budget[5], changed_count, was)"));
        assert!(!SOURCE.contains("InterlockedAdd(budget[6], 1u"));
        assert!(!SOURCE.contains("InterlockedAdd(budget[5], 1u"));
        assert!(SOURCE.contains("if (c > BUDGET - total_cost) {\n                total_cost = BUDGET + 1u;\n                break;\n            }"));

        for mode in [SplitMode::Native, SplitMode::Extended] {
            compile_clamp(&mode.source());
        }
    }

    fn compile_clamp(source: &str) {
        let mut code: Option<ID3DBlob> = None;
        let mut errors: Option<ID3DBlob> = None;
        // SAFETY: the source and entry/target literals live for the call.
        let res = unsafe {
            D3DCompile(
                source.as_ptr().cast(),
                source.len(),
                PCSTR::null(),
                None,
                None,
                s!("main"),
                s!("cs_5_1"),
                0,
                0,
                &mut code,
                Some(&mut errors),
            )
        };
        assert!(res.is_ok(), "indirect clamp shader failed to compile: {res:?}");
        let blob = code.expect("compiled DXBC blob");
        // SAFETY: valid COM blob returned by D3DCompile.
        assert!(unsafe { blob.GetBufferSize() } > 0);
    }

    #[test]
    #[ignore = "requires a D3D12 device"]
    fn clamp_shader_executes_bit_exact_on_hardware() {
        let mut device: Option<ID3D12Device> = None;
        // SAFETY: plain device creation on the default adapter.
        unsafe { D3D12CreateDevice(None, D3D_FEATURE_LEVEL_12_0, &mut device) }
            .expect("D3D12CreateDevice failed");
        let device = device.expect("D3D12 device");
        let clamp = make_for(&device).expect("compile clamp pipeline");

        // Helper for a mapped shared UAV buffer (CPU write-back + GPU read/write).
        let make_shared = |bytes: u64| -> (ID3D12Resource, *mut u32) {
            let heap = D3D12_HEAP_PROPERTIES {
                Type: D3D12_HEAP_TYPE_CUSTOM,
                CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_WRITE_BACK,
                MemoryPoolPreference: D3D12_MEMORY_POOL_L0,
                ..Default::default()
            };
            let desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                Width: bytes,
                Height: 1,
                DepthOrArraySize: 1,
                MipLevels: 1,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                ..Default::default()
            };
            let mut buf: Option<ID3D12Resource> = None;
            let mut ptr = std::ptr::null_mut();
            // SAFETY: plain creation and mapping of a CPU-accessible UAV buffer.
            unsafe {
                device
                    .CreateCommittedResource(
                        &heap,
                        D3D12_HEAP_FLAG_NONE,
                        &desc,
                        D3D12_RESOURCE_STATE_COMMON,
                        None,
                        &mut buf,
                    )
                    .expect("CreateCommittedResource failed");
                let b = buf.unwrap();
                b.Map(0, None, Some(&mut ptr)).expect("Map failed");
                std::ptr::write_bytes(ptr.cast::<u8>(), 0, bytes as usize);
                (b, ptr.cast::<u32>())
            }
        };

        // 1. Multi-group draw clamping fast path (70 records across 2 groups: 69 valid + 1 sentinel).
        let (src, src_p) = make_shared(4096);
        let (dst, dst_p) = make_shared(4096);
        let (budget, budget_p) = make_shared(256);
        // SAFETY: writing within the 4096-byte mapped src buffer (70 * 16 = 1120 bytes).
        unsafe {
            for i in 0..70u32 {
                let base = (i * 4) as usize;
                if i == 5 {
                    // Unfilled sentinel slot (>= 2^23) -> clamped to (0, 0), changed = true.
                    *src_p.add(base) = 1 << 24;
                    *src_p.add(base + 1) = 1;
                } else {
                    *src_p.add(base) = 100;
                    *src_p.add(base + 1) = 3;
                }
                *src_p.add(base + 2) = 7;
                *src_p.add(base + 3) = 11;
            }
        }

        // 1b. Single-group budget saturation slow path (deterministic lane order).
        let (ov_src, ov_src_p) = make_shared(256);
        let (ov_dst, ov_dst_p) = make_shared(256);
        let (ov_budget, ov_budget_p) = make_shared(256);
        // SAFETY: writing 4 draw records (64 bytes) and pre-seeding budget[0].
        unsafe {
            for i in 0..4u32 {
                let base = (i * 4) as usize;
                *ov_src_p.add(base) = if i == 3 { 0 } else { 500 };
                *ov_src_p.add(base + 1) = if i == 3 { 0 } else { 2 }; // cost = 1000 each
                *ov_src_p.add(base + 2) = i;
                *ov_src_p.add(base + 3) = i + 10;
            }
            // Room for 2,500 -> records 0 & 1 fit (2,000), record 2 overflows (1,000 > 500),
            // record 3 has cost 0 so still passes unchanged.
            *ov_budget_p.add(0) = (1u32 << 27) - 2_500;
        }

        // 2. Test compute split (IN_PARTS) for 115,200 groups in x.
        let (split_src, split_src_p) = make_shared(256);
        let (split_dst, split_dst_p) = make_shared(256);
        let (split_budget, split_budget_p) = make_shared(256);
        // SAFETY: writing 3 dwords into 256-byte buffer.
        unsafe {
            *split_src_p.add(0) = 115_200;
            *split_src_p.add(1) = 1;
            *split_src_p.add(2) = 1;
        }

        // 3. Test mesh indirect (rkind = 10) with 3 records: 2 valid (10, 50) + 1 invalid (0xFFFF_FFFF).
        let (mesh_src, mesh_src_p) = make_shared(256);
        let (mesh_dst, mesh_dst_p) = make_shared(256);
        let (mesh_budget, mesh_budget_p) = make_shared(256);
        // SAFETY: writing 9 dwords into 256-byte buffer.
        unsafe {
            *mesh_src_p.add(0) = 10;
            *mesh_src_p.add(1) = 1;
            *mesh_src_p.add(2) = 1;
            *mesh_src_p.add(3) = 50;
            *mesh_src_p.add(4) = 1;
            *mesh_src_p.add(5) = 1;
            *mesh_src_p.add(6) = u32::MAX;
            *mesh_src_p.add(7) = 1;
            *mesh_src_p.add(8) = 1;
        }

        // 4. Upper-bound saturation stress test: 64 active draw records each at the
        // max per-record draw cost (vertex_count = 1, instance_count = 1 << 26 -> cost = 2^26).
        // Combined with the source invariant check above, verifies that only the first 2
        // records (2 * 2^26 == BUDGET == 2^27) pass and records 2..64 are clamped to 0.
        let (wrap_src, wrap_src_p) = make_shared(4096);
        let (wrap_dst, wrap_dst_p) = make_shared(4096);
        let (wrap_budget, wrap_budget_p) = make_shared(256);
        // SAFETY: writing 64 * 16 = 1024 bytes into 4096-byte buffer.
        unsafe {
            for i in 0..64u32 {
                let base = (i * 4) as usize;
                *wrap_src_p.add(base) = 1;
                *wrap_src_p.add(base + 1) = 1u32 << 26;
                *wrap_src_p.add(base + 2) = i;
                *wrap_src_p.add(base + 3) = i + 1;
            }
        }

        // SAFETY: plain D3D12 command queue/list execution and fence sync.
        unsafe {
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

            assert!(record_clamp_at(
                &clamp,
                &list,
                (&dst, 0),
                budget.GetGPUVirtualAddress(),
                (&src, 0),
                None,
                (0, 16, 70),
                0,
            ));
            assert!(record_clamp_at(
                &clamp,
                &list,
                (&ov_dst, 0),
                ov_budget.GetGPUVirtualAddress(),
                (&ov_src, 0),
                None,
                (0, 16, 4),
                0,
            ));
            assert!(record_clamp_at(
                &clamp,
                &list,
                (&split_dst, 0),
                split_budget.GetGPUVirtualAddress(),
                (&split_src, 0),
                None,
                (2, 12, 1),
                IN_PARTS,
            ));
            assert!(record_clamp_at(
                &clamp,
                &list,
                (&mesh_dst, 0),
                mesh_budget.GetGPUVirtualAddress(),
                (&mesh_src, 0),
                None,
                (10, 12, 3),
                0,
            ));
            assert!(record_clamp_at(
                &clamp,
                &list,
                (&wrap_dst, 0),
                wrap_budget.GetGPUVirtualAddress(),
                (&wrap_src, 0),
                None,
                (0, 16, 64),
                0,
            ));

            list.Close().expect("Close");
            queue.ExecuteCommandLists(&[Some(list.cast().unwrap())]);
            let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("CreateFence");
            let event = CreateEventW(None, false, false, None).expect("CreateEventW");
            queue.Signal(&fence, 1).expect("Signal");
            fence.SetEventOnCompletion(1, event).expect("SetEventOnCompletion");
            WaitForSingleObject(event, INFINITE);
            let _ = CloseHandle(event);

            // Verify Case 1 (70 draws across 2 groups: record 5 sentinel -> 0, all 69 valid preserved).
            assert_eq!((*dst_p.add(0), *dst_p.add(1), *dst_p.add(2), *dst_p.add(3)), (100, 3, 7, 11));
            assert_eq!((*dst_p.add(5 * 4), *dst_p.add(5 * 4 + 1)), (0, 0));
            assert_eq!((*dst_p.add(69 * 4), *dst_p.add(69 * 4 + 1)), (100, 3));
            assert_eq!(*budget_p.add(0), 69 * 300);
            assert_eq!(*budget_p.add(1), 0, "non-mesh dispatch must not touch largest_asked");
            assert_eq!(*budget_p.add(2), 0, "non-mesh dispatch must not touch all_asked");
            assert_eq!(*budget_p.add(5), 1, "only sentinel draw changed");
            assert_eq!(*budget_p.add(6), 70, "all 70 draw records counted");

            // Verify Case 1b (budget saturation slow path).
            assert_eq!((*ov_dst_p.add(0), *ov_dst_p.add(1)), (500, 2));
            assert_eq!((*ov_dst_p.add(4), *ov_dst_p.add(5)), (500, 2));
            assert_eq!((*ov_dst_p.add(8), *ov_dst_p.add(9)), (0, 0));
            assert_eq!((*ov_dst_p.add(12), *ov_dst_p.add(13)), (0, 0));
            assert_eq!(*ov_budget_p.add(0), 1u32 << 27, "budget should saturate cleanly");
            assert_eq!(*ov_budget_p.add(5), 1, "only record 2 overflowed");
            assert_eq!(*ov_budget_p.add(6), 4, "all 4 records counted");

            // Verify Case 2 (compute split: 65535 + 49665 = 115200).
            assert_eq!((*split_dst_p.add(0), *split_dst_p.add(1), *split_dst_p.add(2)), (65_535, 1, 1));
            assert_eq!((*split_dst_p.add(3), *split_dst_p.add(4), *split_dst_p.add(5)), (49_665, 1, 1));
            assert_eq!(*split_budget_p.add(0), 115_200 * 64);
            assert_eq!(*split_budget_p.add(5), 0);
            assert_eq!(*split_budget_p.add(6), 1);

            // Verify Case 3 (mesh: 10 + 50 valid, u32::MAX clamped to 0).
            assert_eq!((*mesh_dst_p.add(0), *mesh_dst_p.add(1), *mesh_dst_p.add(2)), (10, 1, 1));
            assert_eq!((*mesh_dst_p.add(3), *mesh_dst_p.add(4), *mesh_dst_p.add(5)), (50, 1, 1));
            assert_eq!((*mesh_dst_p.add(6), *mesh_dst_p.add(7), *mesh_dst_p.add(8)), (0, 0, 0));
            assert_eq!(*mesh_budget_p.add(0), 60 * 128);
            assert_eq!(*mesh_budget_p.add(1), 50, "largest_asked = 50");
            assert_eq!(*mesh_budget_p.add(2), 60, "all_asked = 10 + 50");
            assert_eq!(*mesh_budget_p.add(5), 1, "1 mesh sentinel record changed");
            assert_eq!(*mesh_budget_p.add(6), 3, "all 3 mesh records counted");

            // Verify Case 4 (64 * 2^26 upper-bound saturation stress test: only records 0 and 1 fit).
            for i in 0..64usize {
                let expected = if i < 2 { (1, 1u32 << 26) } else { (0, 0) };
                assert_eq!(
                    (*wrap_dst_p.add(i * 4), *wrap_dst_p.add(i * 4 + 1)),
                    expected,
                    "record {i} mismatch in 64x2^26 upper-bound saturation test"
                );
            }
            assert_eq!(*wrap_budget_p.add(0), 1u32 << 27, "budget must saturate at BUDGET");
            assert_eq!(*wrap_budget_p.add(5), 62, "records 2..64 (62 records) must be clamped");
            assert_eq!(*wrap_budget_p.add(6), 64, "all 64 records counted");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_dispatches_record_four_calls() {
        for on_wine in [false, true] {
            let mode = SplitMode::select(on_wine, None);
            assert_eq!(mode.bytes(), 48);
            for &(hash, _) in OVER {
                for size in [(1920, 1080), (3840, 2160), (4096, 2160), (5120, 1440), (5120, 2160), (0, 0)] {
                    let plan = mode.plan(hash, size).unwrap();
                    assert_eq!(split_records(48, plan).count(), 4, "{hash} {size:?} wine={on_wine}");
                }
            }
        }
    }

    #[test]
    fn four_parts_hold_the_final_gather_at_supported_sizes() {
        let mode = SplitMode::select(false, None);
        for (width, height) in [(2560u32, 1440u32), (2960, 1664), (3840, 2160), (3440, 1440), (5120, 1440)] {
            let groups = width.div_ceil(16) * height.div_ceil(16) * 8;
            assert!(groups <= mode.capacity() * PART, "{width}x{height}: {groups} groups");
        }
        assert_eq!(mode.capacity() * PART, 262_140);
        assert_eq!(parts(mode, 262_141), [65_535, 0, 0, 0]);
    }

    #[test]
    fn only_a_native_opt_in_records_six_calls() {
        for value in ["", "4", "1", "on", "5", "6x"] {
            assert_eq!(SplitMode::select(false, Some(value.as_ref())), SplitMode::Native);
        }
        let mode = SplitMode::select(false, Some(" 6 ".as_ref()));
        let plan = mode.plan("940c2635dc1312f4", (1920, 1080)).unwrap();
        assert_eq!(mode.bytes(), 72);
        assert_eq!(split_records(0, plan).count(), 6);
        assert_eq!(plan.unconditional, 1);
        assert_eq!(mode.capacity() * PART, 393_210);
        assert_eq!(parts(mode, 345_600), [65_535, 65_535, 65_535, 65_535, 65_535, 17_925]);
    }

    #[test]
    fn screen_dispatches_count_only_the_tail() {
        let mode = SplitMode::Native;
        for (size, tiles, gather) in [
            ((1920, 1080), 1, 1),
            ((2560, 1440), 1, 2),
            ((3840, 2160), 2, 4),
            ((5120, 1440), 2, 4),
            ((4096, 2160), 3, 4),
            ((7680, 4320), 4, 4),
            ((5121, 1080), 4, 4),
            ((1920, 2161), 4, 4),
            ((0, 0), 4, 4),
            ((0, 1080), 4, 4),
            ((1920, 0), 4, 4),
            ((u32::MAX, u32::MAX), 4, 4),
            ((u32::MAX, 1), 4, 4),
            ((1, u32::MAX), 4, 4),
        ] {
            for hash in ["2dc364df5d3278b8", "940c2635dc1312f4"] {
                assert_eq!(mode.plan(hash, size).unwrap().unconditional, gather, "{hash} {size:?}");
            }
            for hash in [
                "1f1fbd86759b3da2", "34992f2b65a789a5", "71883e40620a567a", "b96880482a17f632",
                "c4183d3cbee28e8e", "cad2edef5ecea3ba", "e4a9f58e3acfcf7b",
            ] {
                assert_eq!(mode.plan(hash, size).unwrap().unconditional, tiles, "{hash} {size:?}");
            }
        }
        // The partial last column brings each grid up to 65,536 groups.
        assert_eq!(mode.plan("34992f2b65a789a5", (2041, 2048)).unwrap().unconditional, 2);
        assert_eq!(mode.plan("2dc364df5d3278b8", (2033, 1024)).unwrap().unconditional, 2);
    }

    #[test]
    fn content_keeps_the_full_clamp_and_exempt_programs_stay_exempt() {
        assert!(OVER.windows(2).all(|pair| pair[0].0 < pair[1].0));
        for mode in [SplitMode::Native, SplitMode::Extended, SplitMode::Wine] {
            for hash in ["0ea6fac38d096770", "559d9f0184e15fe3"] {
                let plan = mode.plan(hash, (1920, 1080)).unwrap();
                assert!(split_records(0, plan).all(|r| r.count_at.is_none()));
            }
            assert!(mode.plan("3b471c122be79b3e", (1920, 1080)).is_none());
            assert!(mode.plan("unknown", (1920, 1080)).is_none());
        }
    }

    #[test]
    fn wine_runs_four_parts_without_a_count_buffer_even_with_opt_in() {
        for value in [None, Some("6".as_ref())] {
            let mode = SplitMode::select(true, value);
            let plan = mode.plan("940c2635dc1312f4", (1920, 1080)).unwrap();
            let mut records = split_records(48, plan);
            for _ in 0..4 {
                assert_eq!(records.next().unwrap().count_at, None);
            }
            assert!(records.next().is_none());
        }
    }

    #[test]
    fn a_smaller_output_never_suppresses_nonempty_parts() {
        for (mode, given, expected_commands) in [
            (SplitMode::Native, 65_280, 1),
            (SplitMode::Native, 65_536, 2),
            (SplitMode::Native, 259_200, 4),
            (SplitMode::Native, 262_140, 4),
            (SplitMode::Extended, 262_140, 4),
            (SplitMode::Extended, 262_141, 5),
            (SplitMode::Extended, 345_600, 6),
        ] {
            let plan = mode.plan("940c2635dc1312f4", (1920, 1080)).unwrap();
            let mut commands = 0;
            let mut groups = 0;
            for (record, x) in split_records(72, plan).zip(parts(mode, given)) {
                assert_eq!(record.at, 72 + u64::from(record.base / 65_535) * 12);
                assert_eq!(record.count_at, (record.base != 0).then_some(record.at));
                let count = if record.count_at.is_some() { x.min(1) } else { 1 };
                if count != 0 {
                    assert_eq!(record.base, groups);
                    commands += count;
                    groups += x;
                }
            }
            assert_eq!((commands, groups), (expected_commands, given));
        }
    }

    /// The groups in x of the records the clamp writes in parts for a
    /// dispatch of `given` groups (one in y and z), as `SOURCE` makes
    /// them: the request whole while the parts hold it, its first
    /// [`PART`] groups over that.
    fn parts(mode: SplitMode, given: u32) -> Vec<u32> {
        let x = if given <= mode.capacity() * PART { given } else { PART };
        (0..mode.capacity()).map(|part| x.saturating_sub(part * PART).min(PART)).collect()
    }

    #[test]
    fn shader_splits_as_the_host_executes() {
        for (mode, capacity) in [(SplitMode::Wine, 4), (SplitMode::Native, 4), (SplitMode::Extended, 6)] {
            let source = mode.source();
            assert!(source.contains(&format!("static const uint SPLIT = {capacity};")));
            assert!(source.contains(&format!("given.x <= SPLIT * {PART}u")));
            assert!(source.contains(&format!("min(groups.x - before, {PART}u)")));
            assert_eq!(validate_layout((2, PART_BYTES as u32, capacity), 0, None), Some(mode.bytes()));
        }
    }

    #[test]
    fn every_group_runs_once_while_the_parts_hold_the_dispatch() {
        for mode in [SplitMode::Native, SplitMode::Extended] {
            let limit = mode.capacity() * PART;
            for given in [0, 1, PART, PART + 1, 131_070, 131_071, 153_920, 259_200, limit] {
                let parts = parts(mode, given);
                assert_eq!(parts.iter().sum::<u32>(), given);
                assert!(parts.iter().all(|&x| x <= PART));
                assert!(parts.windows(2).all(|pair| pair[1] == 0 || pair[0] == PART), "{given}: {parts:?}");
            }
            // Over what the parts hold, the first runs alone.
            let parts = parts(mode, limit + 1);
            assert_eq!((parts[0], parts[1..].iter().sum::<u32>()), (PART, 0));
        }
    }

    // One thread per group. Each part reports groups, nonempty dispatches
    // and the actual root constant seen by its first group.
    const COUNT_GROUPS: &str = r#"
cbuffer Grid : register(b0) { uint base; uint slots; };
RWStructuredBuffer<uint> counts : register(u0);
[numthreads(1, 1, 1)]
void main(uint3 group : SV_GroupID) {
    uint part = base / 65535u;
    if (part >= slots) return;
    uint was;
    InterlockedAdd(counts[3 * part], 1u, was);
    if (group.x == 0) {
        InterlockedAdd(counts[3 * part + 1], 1u, was);
        InterlockedOr(counts[3 * part + 2], base, was);
    }
}
"#;

    /// Run the clamp and its consumer on one list, then read back both
    /// the records and what the dispatches actually executed.
    fn check_split<const N: usize>(host: &crate::host::Host, counter: &Clamp, given: u32, plan: SplitPlan) {
        use crate::hostmem::Pool;

        let bytes = plan.mode.bytes();
        assert_eq!(size_of::<[[u32; 3]; N]>() as u64, bytes);
        let (src, data) = host.upload_buffer(Pool::Upload, PART_BYTES).expect("upload buffer");
        // SAFETY: the upload buffer is mapped and holds one record.
        unsafe { data.cast::<[u32; 3]>().write_unaligned([given, 1, 1]) };
        let clamp = host.new_list().unwrap();
        // Exercise nonzero offsets for both the argument and the count.
        clamp.indirect_slot(bytes).expect("reserve the first slot");
        let (dst, at) = bound_split(&clamp, (&src, 0), plan).expect("the clamp was recorded");
        assert_ne!(at, 0);
        let signature = crate::draw::split_signature().expect("dispatch signature");
        // A fresh committed UAV starts zeroed, with three words per part.
        let counts = host.uav_buffer(Pool::Bind, bytes).expect("group counters");
        // SAFETY: the counter uses the clamp's root layout (b0 and u0).
        // The list is open and all resources live through synchronous execution.
        unsafe {
            clamp.list.SetComputeRootSignature(&counter.root);
            clamp.list.SetPipelineState(&counter.pso);
            clamp.list.SetComputeRoot32BitConstant(0, plan.mode.capacity(), 1);
            clamp.list.SetComputeRootUnorderedAccessView(3, counts.GetGPUVirtualAddress());
            execute_split(&clamp, &signature, (&dst, at), (0, 0), plan);
        }
        clamp.close();
        host.execute(&[&clamp]);

        let back = host.read_back_buffer(Pool::ReadBack, 2 * bytes).expect("split readback");
        let copy = host.new_list().unwrap();
        // SAFETY: both sources are back in COMMON after execution. Each
        // live range fits its half of the readback buffer.
        unsafe {
            copy.list.CopyBufferRegion(&back, 0, &dst, at, bytes);
            copy.list.CopyBufferRegion(&back, bytes, &counts, 0, bytes);
        }
        copy.close();
        host.execute(&[&copy]);
        // SAFETY: both copies completed and each half holds N records as checked above.
        let [records, observed] = unsafe {
            let mut mapped = std::ptr::null_mut();
            back.Map(0, None, Some(&mut mapped)).unwrap();
            let result = mapped.cast::<[[[u32; 3]; N]; 2]>().read_unaligned();
            back.Unmap(0, None);
            result
        };
        clamp.release();
        copy.release();

        let expected = parts(plan.mode, given);
        assert_eq!(expected, records.map(|r| r[0]), "{given} groups: {records:?}");
        assert!(records.iter().all(|r| r[1..] == [1, 1]), "{given} groups: {records:?}");
        for (part, groups) in expected.into_iter().enumerate() {
            let want = if groups == 0 { [0; 3] } else { [groups, 1, part as u32 * 65_535] };
            assert_eq!(observed[part], want, "{given} groups, part {part}");
        }
        let total = observed.iter().map(|r| r[0]).sum::<u32>();
        assert_eq!(total, if given > plan.mode.capacity() * PART { PART } else { given });
        eprintln!("ExecuteIndirect: {given} requested, {total} groups, [groups, dispatches, base] {observed:?}");
    }

    /// Host::execute drains the info queue, so capture validation messages
    /// as they arrive, in this test's own process.
    fn check_on_card() {
        use std::sync::atomic::{AtomicI32, Ordering::Relaxed};
        use windows::core::{Interface, PCSTR};

        static FIRST: AtomicI32 = AtomicI32::new(-1);
        // SAFETY: the callback only touches a static atomic and cannot unwind.
        unsafe extern "system" fn message(
            _: D3D12_MESSAGE_CATEGORY,
            severity: D3D12_MESSAGE_SEVERITY,
            id: D3D12_MESSAGE_ID,
            _: PCSTR,
            _: *mut std::ffi::c_void,
        ) {
            if severity.0 <= D3D12_MESSAGE_SEVERITY_WARNING.0 {
                let _ = FIRST.compare_exchange(-1, id.0, Relaxed, Relaxed);
            }
        }

        let Some(host) = crate::host::host() else {
            eprintln!("skipped: no host GPU here");
            return;
        };
        eprintln!("D3D12 adapter: {}", crate::host::wait_test_support::adapter_name(host));
        let queue = host.device.cast::<ID3D12InfoQueue1>().ok();
        let mut cookie = 0;
        if let Some(q) = &queue {
            // SAFETY: no context is dereferenced and the callback has static lifetime.
            unsafe {
                q.RegisterMessageCallback(
                    Some(message), D3D12_MESSAGE_CALLBACK_FLAG_NONE, std::ptr::null_mut(), &mut cookie,
                )
            }.expect("register D3D12 validation callback");
        } else {
            eprintln!("D3D12 Debug Layer callback unavailable");
        }
        let counter = make_from(&host.device, COUNT_GROUPS).expect("group counting pipeline");
        let plan = split_plan("940c2635dc1312f4", (1920, 1080)).unwrap();
        if !crate::host::on_wine() {
            assert_eq!(plan.unconditional, 1);
        }
        let limit = plan.mode.capacity() * PART;
        for given in [100, 65_535 + 17, 131_070, 131_071, 153_920, 259_200, 262_141, 345_600, limit, limit + 1] {
            match plan.mode {
                SplitMode::Wine | SplitMode::Native => check_split::<4>(host, &counter, given, plan),
                SplitMode::Extended => check_split::<6>(host, &counter, given, plan),
            }
        }
        if let Some(q) = queue {
            // SAFETY: the cookie was registered on this live info queue above.
            unsafe { q.UnregisterMessageCallback(cookie) }.unwrap();
            assert_eq!(FIRST.load(Relaxed), -1, "first D3D12 warning or error ID");
            eprintln!("D3D12 Debug Layer: 0 warnings/errors");
        }
    }

    #[test]
    #[ignore = "requires D3D12: the card runs the clamp and split ExecuteIndirect"]
    fn the_card_writes_and_executes_every_group_in_one_part() {
        crate::host::alone_in_process::alone(
            module_path!(),
            "the_card_writes_and_executes_every_group_in_one_part",
            &[("LARP_D3D12_DEBUG", "1")],
            check_on_card,
        );
    }
}
