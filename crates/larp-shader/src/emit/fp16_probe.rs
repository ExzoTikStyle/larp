//! Asks a D3D12 device whether its native 16-bit float operations are the console's.
//!
//! `OPTIONS4.Native16BitShaderOpsSupported` only says that `half` code runs. DXIL leaves open
//! how `fptrunc` rounds (software adapters cut the low bits off), and whether `FMad` rounds
//! once. The console rounds to nearest even, denormals included, and fuses. So the device runs
//! the operations the lowering emits (`lower/fp16.rs`) on [`CASES`], and only an answer right
//! in every bit lets [`super::set_host_native16`] turn the lowering on.

use std::time::{Duration, Instant};

use windows::Win32::Graphics::Direct3D::ID3DBlob;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_UNKNOWN, DXGI_SAMPLE_DESC};
use windows::core::{Error, Interface};

use super::bitcode::{Attr, Bin, Cast, Term, V, pred};
use super::shader::{ROOT_CBV_SPACE, Shader};

/// The root slot of the records (SRV) and of the results (UAV).
const SLOT: u8 = 0;
/// Threads in a group: one record each.
const GROUP: u32 = 64;
/// Dwords a record: an f32, then three f16 in the low halves.
const IN: usize = 4;
/// Dwords of results a record: see [`expected`].
const OUT: usize = 8;
/// How long the device may take. The work is a few microseconds; a device that is lost, or one
/// another process keeps busy this long, is taken as one that gives a wrong answer.
const PATIENCE: Duration = Duration::from_secs(2);

/// An f32 for `fptrunc`, and `a`, `b`, `c` for the operations on f16.
type Record = [u32; IN];

/// The questions. Every record asks all operations of its values.
#[rustfmt::skip]
const CASES: &[Record] = &[
    // FMad: `a * b` is half a unit in the last place of `c` and a little more or less, too
    // little for an f32 sum to hold. Fused, the little decides. Rounded to f32 first, or with
    // the product rounded to f16 first, it is a tie and goes to the even neighbour.
    [0x3F80_1000, 0x3C01, 0x0FFE, 0x3C01], // a tie to even (down), fused: stays 0x3C01
    [0x3F80_3000, 0x3C6A, 0x0F40, 0x3C00], // a tie to even (up), fused: up to 0x3C01
    [0xBF80_1000, 0xBC01, 0x0FFE, 0xBC01], // the same, negative
    [0xBF80_3000, 0xBC6A, 0x0F40, 0xBC00],
    [0x3F80_1001, 0x3C01, 0x37FE, 0x6401], // just over a tie; a larger exponent
    [0x3F80_0FFF, 0x3C6A, 0x3740, 0x6400], // just under one
    [0x3300_0000, 0x0C01, 0x07FE, 0x0001], // 2^-25, a tie to +0; a denormal fused sum
    [0x3300_0001, 0x0C6A, 0x0740, 0x0002], // just over it: the smallest denormal
    // FMad keeps a product f16 cannot hold: past its range, under it, and under a difference.
    [0x477F_EF80, 0x5C00, 0x5C00, 0xFBFF], // 65519.5: the largest half
    [0x477F_F000, 0x3C01, 0x3BFE, 0xBC00], // 65520: infinity
    [0xC77F_F000, 0x0400, 0x1000, 0x0001], // -65520
    // Denormals, in and out.
    [0x3380_0000, 0x0001, 0x3C00, 0x0001], // 2^-24
    [0x33C0_0000, 0x03FF, 0x0001, 0x8001], // 1.5 * 2^-24: up to 2
    [0xB340_0000, 0x0001, 0x0003, 0x0200], // -0.75 * 2^-24; denormal sums and differences
    [0x3420_0000, 0x03FF, 0x3C00, 0x0001], // 2.5 * 2^-24: down to 2
    [0xB3C0_0000, 0x83FF, 0x3800, 0x0400],
    [0x387F_E000, 0x0401, 0x3800, 0x8001], // a denormal tie to even just under the normals
    [0x387F_F000, 0x0400, 0x3BFF, 0x0000], // up into the normals
    [0x3880_0000, 0x0401, 0x3BFF, 0x8000], // 2^-14, the smallest normal
    // Zeros and their signs.
    [0x0000_0000, 0x0000, 0x8000, 0x0000],
    [0x8000_0000, 0x8000, 0x8000, 0x8000],
    [0x0000_0001, 0x8000, 0x0000, 0x8000], // an f32 denormal; -0 - +0
    [0x8000_0001, 0x8000, 0x3C00, 0x8000],
    [0xB300_0000, 0x3C00, 0xBC00, 0x3C00], // a tie to -0; 1 - 1 is +0
    // Infinities and NaN.
    [0x7F80_0000, 0x7C00, 0x3C00, 0x3C00],
    [0xFF80_0000, 0xFC00, 0x7C00, 0x7C00],
    [0x7FC0_0000, 0x7E00, 0x3C00, 0x4000],
    [0xFFC0_4000, 0x3C00, 0x7E00, 0x4000],
    [0x7FC0_1234, 0x7E01, 0xFE02, 0x3C00], // both a and b NaN (compares and min/max)
    [0x7F7F_FFFF, 0x7C00, 0x0000, 0x3C00],
    [0x477F_E000, 0x7BFF, 0x7BFF, 0xFC00],
    // Rounding to whole numbers, and what a clamp leaves.
    [0x3F7F_FFFF, 0x3E00, 0x4100, 0xBE00],
    [0x3C00_3000, 0xC100, 0x3800, 0x4000],
    [0x4248_1000, 0xB800, 0x3E00, 0x3555],
    [0xC248_3000, 0x3BFF, 0x3C01, 0xBC00],
];

/// An f16's distance from 0 in units of 2^-48, which every product of two halves is a whole
/// number of.
fn units(h: u16) -> i128 {
    let (e, m) = (h >> 10 & 0x1F, i128::from(h & 0x3FF));
    let m = (if e == 0 { m } else { m | 0x400 }) << (e.max(1) + 23);
    if h & 0x8000 != 0 { -m } else { m }
}

/// `v` units of 2^-48 rounded once to the nearest f16, a tie to the even one. The sign of a
/// zero is `negative`'s.
fn nearest(v: i128, negative: bool) -> u16 {
    if v == 0 {
        return if negative { 0x8000 } else { 0 };
    }
    let a = v.unsigned_abs();
    // The last place: 2^-24 (24 units) for the denormals and the first binade.
    let shift = (a.ilog2().saturating_sub(10)).max(24);
    let (q, rest, half) = (a >> shift, a & ((1 << shift) - 1), 1u128 << (shift - 1));
    let q = q + u128::from(rest > half || rest == half && q & 1 == 1);
    // A carry out of the mantissa moves to the next exponent by itself.
    let bits = (u128::from(shift - 24) << 10) + q;
    bits.min(0x7C00) as u16 | if v < 0 { 0x8000 } else { 0 }
}

const NAN: u16 = 0x7E00;

pub(super) fn is_nan(h: u16) -> bool {
    h & 0x7FFF > 0x7C00
}

/// The f32 `x` as an f16, rounded to nearest even: any NaN as [`NAN`].
fn narrowed(x: u32) -> u16 {
    let (sign, a) = ((x >> 16) as u16 & 0x8000, x & 0x7FFF_FFFF);
    if a > 0x7F80_0000 {
        return NAN;
    }
    // Past 65520, half a unit over the largest half.
    if a >= 0x477F_F000 {
        return sign | 0x7C00;
    }
    let (e, m) = (a >> 23, i128::from(a & 0x7F_FFFF | 0x80_0000));
    // Less than 2^-25 (a zero or an f32 denormal too) is nearer to 0 than to 2^-24.
    if e < 102 {
        return sign;
    }
    let v = m << (e - 102);
    nearest(if sign != 0 { -v } else { v }, sign != 0)
}

/// `a * b + c` rounded once: any NaN as [`NAN`].
pub(super) fn fused(a: u16, b: u16, c: u16) -> u16 {
    let inf = |h: u16| h & 0x7FFF == 0x7C00;
    let sign = (a ^ b) & 0x8000;
    if is_nan(a) || is_nan(b) || is_nan(c) {
        return NAN;
    }
    if inf(a) || inf(b) {
        let zero = (a & 0x7FFF).min(b & 0x7FFF) == 0;
        return if zero || inf(c) && c & 0x8000 != sign { NAN } else { sign | 0x7C00 };
    }
    if inf(c) {
        return c;
    }
    // Every half is a whole number of 2^-24, so this keeps all of both.
    let sum = (units(a) >> 24) * (units(b) >> 24) + units(c);
    nearest(sum, sign != 0 && c & 0x8000 != 0)
}

fn widened(h: u16) -> f32 {
    match h & 0x7FFF {
        0x7C00.. => f32::from_bits(u32::from(h & 0x8000) << 16 | 0x7F80_0000 | u32::from(h & 0x3FF) << 13),
        0 => f32::from_bits(u32::from(h) << 16),
        _ => units(h) as f32 / (1u64 << 48) as f32,
    }
}

/// What the results are called, two halves a dword: see [`expected`].
const NAMES: [[&str; 2]; OUT] = [
    ["fptrunc", "a * b + c fused"],
    ["a + b", "a - b"],
    ["a * b", "a * b + c in two steps"],
    ["max(a, b)", "min(a, b)"],
    ["floor(a)", "ceil(a)"],
    ["trunc(a)", "round(a)"],
    ["saturate(a)", "the compares of a and b"],
    ["fpext(a), low half", "fpext(a), high half"],
];

/// Every `fcmp` predicate the lowering emits on `half` (`lower.rs`).
const COMPARE_PREDS: [u8; 13] = [
    pred::OLT,
    pred::OEQ,
    pred::OLE,
    pred::OGT,
    pred::OGE,
    pred::ORD,
    pred::UNO,
    pred::ULT,
    pred::UEQ,
    pred::ULE,
    pred::UGT,
    pred::UNE,
    pred::UGE,
];

/// Expected bitmask of [`COMPARE_PREDS`] for `(fa, fb)`.
fn expected_compares(fa: f32, fb: f32) -> u16 {
    let u = fa.is_nan() || fb.is_nan();
    let results = [
        !u && fa < fb,
        !u && fa == fb,
        !u && fa <= fb,
        !u && fa > fb,
        !u && fa >= fb,
        !u,
        u,
        u || fa < fb,
        u || fa == fb,
        u || fa <= fb,
        u || fa > fb,
        u || fa != fb,
        u || fa >= fb,
    ];
    results
        .into_iter()
        .enumerate()
        .fold(0u16, |acc, (bit, yes)| acc | (u16::from(yes) << bit))
}

/// The results of `r`, in [`NAMES`]' order; `None`: any answer will do.
fn expected(r: &Record) -> [[Option<u16>; 2]; OUT] {
    let [x, a, b, c] = *r;
    let [a, b, c] = [a as u16, b as u16, c as u16];
    let (fa, fb) = (widened(a), widened(b));
    let product = fused(a, b, (a ^ b) & 0x8000);
    let whole = |f: fn(f32) -> f32| Some(narrowed(f(fa).to_bits()));
    // Of two zeros DXIL names neither the larger: the lowering asks for neither.
    let zeros = (a | b) & 0x7FFF == 0;
    let pick = |f: fn(f32, f32) -> f32| (!zeros).then(|| narrowed(f(fa, fb).to_bits()));
    let saturated = narrowed(fa.max(0.0).min(1.0).to_bits()) & 0x7FFF;
    let compares = expected_compares(fa, fb);
    let wide = fa.to_bits();
    let wide = (!is_nan(a)).then_some(wide);
    [
        [Some(narrowed(x)), Some(fused(a, b, c))],
        [Some(fused(a, 0x3C00, b)), Some(fused(a, 0x3C00, b ^ 0x8000))],
        [Some(product), Some(fused(product, 0x3C00, c))],
        [pick(f32::max), pick(f32::min)],
        [whole(f32::floor), whole(f32::ceil)],
        [whole(f32::trunc), whole(f32::round_ties_even)],
        [Some(saturated), Some(compares)],
        [wide.map(|w| w as u16), wide.map(|w| (w >> 16) as u16)],
    ]
}

/// The first result of `got` that is not what the console's arithmetic gives for `records`.
fn wrong(records: &[Record], got: &[u32]) -> Option<String> {
    for (r, got) in records.iter().zip(got.chunks_exact(OUT)) {
        for ((names, want), got) in NAMES.iter().zip(expected(r)).zip(got) {
            for (k, (name, want)) in names.iter().zip(want).enumerate() {
                let got = (got >> (16 * k)) as u16;
                let Some(want) = want else { continue };
                let right = if name.starts_with("fpext") || !is_nan(want) { got == want } else { is_nan(got) };
                if !right {
                    let [x, a, b, c] = r;
                    return Some(format!(
                        "{name} gave {got:#06x}, not {want:#06x} (x {x:#010x}, a {a:#06x}, b {b:#06x}, c {c:#06x})"
                    ));
                }
            }
        }
    }
    None
}

/// The compute shader: thread `i` does every operation on record `i`. The values come from
/// memory, so that the GPU does the work and not the driver's compiler.
fn shader() -> Vec<u8> {
    let mut s = Shader::new(false);
    s.threads = Some([GROUP, 1, 1]);
    let e = s.entry;
    let (input, output) = (s.root_srv_handle(SLOT), s.root_uav_handle(SLOT));
    let (i32t, f32t, i16t, f16t) = (s.t.i32, s.t.f32, s.m.int(16), s.m.half());
    let zero = s.m.i32(0);
    let i = s.op(e, "threadId.i32", Attr::ReadNone, i32t, 93, &[zero]);
    let stride = s.m.i32(4 * IN as u32);
    let at = s.m.bin(e, Bin::Mul, i, stride);
    let words = s.raw_buffer_load_i32(e, input, at, 15, 4, true);
    let x = s.m.extract(e, words, 0);
    let x = s.m.cast(e, Cast::Bitcast, x, f32t);
    let [a, b, c] = [1, 2, 3].map(|k| {
        let w = s.m.extract(e, words, k);
        let w = s.m.cast(e, Cast::Trunc, w, i16t);
        s.m.cast(e, Cast::Bitcast, w, f16t)
    });
    let call = |s: &mut Shader, name: &str, op: u32, args: &[V]| s.op(e, name, Attr::ReadNone, f16t, op, args);

    let narrowed = s.m.cast(e, Cast::FpTrunc, x, f16t);
    let fused = call(&mut s, "tertiary.f16", 46, &[a, b, c]);
    let sum = s.m.bin(e, Bin::Add, a, b);
    let difference = s.m.bin(e, Bin::Sub, a, b);
    let product = s.m.bin(e, Bin::Mul, a, b);
    let steps = s.m.bin(e, Bin::Add, product, c);
    let larger = call(&mut s, "binary.f16", 35, &[a, b]);
    let smaller = call(&mut s, "binary.f16", 36, &[a, b]);
    let [round, floor, ceil, trunc, saturate] =
        [26, 27, 28, 29, 7].map(|op| call(&mut s, "unary.f16", op, &[a]));
    let mut compares = zero;
    for (bit, p) in COMPARE_PREDS.into_iter().enumerate() {
        let yes = s.m.cmp(e, p, a, b);
        let yes = s.m.cast(e, Cast::ZExt, yes, i32t);
        let by = s.m.i32(bit as u32);
        let yes = s.m.bin(e, Bin::Shl, yes, by);
        compares = s.m.bin(e, Bin::Or, compares, yes);
    }
    let wide = s.m.cast(e, Cast::FpExt, a, f32t);
    let wide = s.m.cast(e, Cast::Bitcast, wide, i32t);

    let word = |s: &mut Shader, h: V| {
        let bits = s.m.cast(e, Cast::Bitcast, h, i16t);
        s.m.cast(e, Cast::ZExt, bits, i32t)
    };
    let k16 = s.m.i32(16);
    let mut out = Vec::with_capacity(OUT);
    for [lo, hi] in [
        [narrowed, fused],
        [sum, difference],
        [product, steps],
        [larger, smaller],
        [floor, ceil],
        [trunc, round],
    ] {
        let (lo, hi) = (word(&mut s, lo), word(&mut s, hi));
        let hi = s.m.bin(e, Bin::Shl, hi, k16);
        out.push(s.m.bin(e, Bin::Or, lo, hi));
    }
    // (a saturated -0 may keep its sign, as in 32 bits)
    let saturate = word(&mut s, saturate);
    let magnitude = s.m.i32(0x7FFF);
    let saturate = s.m.bin(e, Bin::And, saturate, magnitude);
    let compares = s.m.bin(e, Bin::Shl, compares, k16);
    out.push(s.m.bin(e, Bin::Or, saturate, compares));
    out.push(wide);

    let (void, undef) = (s.t.void, s.m.undef(i32t));
    let (mask, align) = (s.m.i8(15), s.m.i32(4));
    let stride = s.m.i32(4 * OUT as u32);
    let at = s.m.bin(e, Bin::Mul, i, stride);
    for (k, four) in out.chunks_exact(4).enumerate() {
        let off = s.m.i32(16 * k as u32);
        let at = s.m.bin(e, Bin::Add, at, off);
        let args = [output, at, undef, four[0], four[1], four[2], four[3], mask, align];
        s.op(e, "rawBufferStore.i32", Attr::NoUnwind, void, 140, &args);
    }
    s.m.terminate(e, Term::Ret);
    s.finish()
}

/// Whether native 16-bit float operations on `device`, which must report them, give the
/// console's results. `Err` says what it got wrong, or why it could not be asked. The work goes
/// to `queue`, which nothing else may be using, or to one made for it: a driver can take 10 ms
/// to make and release a queue, and well under 1 ms for the rest.
pub fn check(device: &ID3D12Device, queue: Option<&ID3D12CommandQueue>) -> Result<(), String> {
    let got = run(device, queue, &shader(), CASES.as_flattened(), OUT * CASES.len(), (CASES.len() as u32).div_ceil(GROUP))?;
    wrong(CASES, &got).map_or(Ok(()), Err)
}

fn buffer(
    device: &ID3D12Device,
    bytes: usize,
    heap: D3D12_HEAP_TYPE,
    state: D3D12_RESOURCE_STATES,
) -> windows::core::Result<ID3D12Resource> {
    let heap = D3D12_HEAP_PROPERTIES { Type: heap, ..Default::default() };
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: bytes as u64,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: DXGI_FORMAT_UNKNOWN,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: if heap.Type == D3D12_HEAP_TYPE_DEFAULT {
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS
        } else {
            D3D12_RESOURCE_FLAG_NONE
        },
        ..Default::default()
    };
    let mut made = None;
    // SAFETY: the descriptions and the out pointer are live locals.
    unsafe { device.CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, state, None, &mut made)? };
    made.ok_or_else(Error::empty)
}

/// Runs the compute shader `code` in `groups` thread groups on `queue` of `device` (`None`: one
/// of its own), and waits: `input` is behind the raw root SRV of [`SLOT`], and `out` dwords are
/// read back from its root UAV.
fn run(
    device: &ID3D12Device,
    queue: Option<&ID3D12CommandQueue>,
    code: &[u8],
    input: &[u32],
    out: usize,
    groups: u32,
) -> Result<Vec<u32>, String> {
    let root = root_signature(device).map_err(|e| format!("no root signature: {e}"))?;
    let err = |e: Error| e.to_string();
    let desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
        // SAFETY: a borrowed pointer, which the description never releases.
        pRootSignature: unsafe { std::mem::transmute_copy(&root) },
        CS: D3D12_SHADER_BYTECODE { pShaderBytecode: code.as_ptr().cast(), BytecodeLength: code.len() },
        ..Default::default()
    };
    // SAFETY: `desc` points at the live `root` and `code`.
    let pso: ID3D12PipelineState =
        unsafe { device.CreateComputePipelineState(&desc) }.map_err(|e| format!("no pipeline: {e}"))?;
    // Every thread of the last group reads a record, and a root view has no bounds: the records
    // past `input` are zeros.
    let records = size_of_val(input).next_multiple_of(4 * IN * GROUP as usize);
    let upload =
        buffer(device, records, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ).map_err(err)?;
    // The dispatch writes a whole group's results.
    let bytes = (4 * out).next_multiple_of(4 * OUT * GROUP as usize);
    let results = buffer(device, bytes, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON).map_err(err)?;
    let back = buffer(device, bytes, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST).map_err(err)?;
    // SAFETY: plain D3D12 calls with a live description.
    let queue = match queue {
        Some(queue) => queue.clone(),
        None => unsafe {
            device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                Type: D3D12_COMMAND_LIST_TYPE_COMPUTE,
                ..Default::default()
            })
        }
        .map_err(err)?,
    };
    // SAFETY: a plain getter.
    let kind = unsafe { queue.GetDesc() }.Type;
    // SAFETY: plain D3D12 calls on live objects. The mapping of `upload` spans `input`, whose
    // bytes it takes. The list names only objects that live until `finished` returns, or
    // for good where it fails.
    let (allocator, list, fence) = unsafe {
        let mut p = std::ptr::null_mut();
        upload.Map(0, None, Some(&mut p)).map_err(err)?;
        std::ptr::copy_nonoverlapping(input.as_ptr(), p.cast::<u32>(), input.len());
        upload.Unmap(0, None);
        let allocator: ID3D12CommandAllocator = device.CreateCommandAllocator(kind).map_err(err)?;
        let list: ID3D12GraphicsCommandList = device.CreateCommandList(0, kind, &allocator, &pso).map_err(err)?;
        list.SetComputeRootSignature(&root);
        list.SetComputeRootShaderResourceView(0, upload.GetGPUVirtualAddress());
        list.SetComputeRootUnorderedAccessView(1, results.GetGPUVirtualAddress());
        list.Dispatch(groups, 1, 1);
        // (from the state a buffer in COMMON is promoted to by the dispatch)
        list.ResourceBarrier(&[D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
            Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
            Anonymous: D3D12_RESOURCE_BARRIER_0 {
                Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                    pResource: std::mem::transmute_copy(&results),
                    Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                    StateBefore: D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                    StateAfter: D3D12_RESOURCE_STATE_COPY_SOURCE,
                }),
            },
        }]);
        list.CopyBufferRegion(&back, 0, &results, 0, bytes as u64);
        list.Close().map_err(err)?;
        let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).map_err(err)?;
        queue.ExecuteCommandLists(&[Some(list.cast().map_err(err)?)]);
        (allocator, list, fence)
    };
    if let Err(why) = finished(device, &queue, &fence) {
        // The GPU may still use them: never released, once in a process's life.
        std::mem::forget((root, pso, upload, results, back, queue, allocator, list, fence));
        return Err(why);
    }
    // SAFETY: the GPU is done with `back`, and the mapping spans its `bytes`, at least `out`
    // dwords, all written by the copy.
    unsafe {
        let mut p = std::ptr::null_mut();
        back.Map(0, None, Some(&mut p)).map_err(err)?;
        let got = std::slice::from_raw_parts(p.cast::<u32>(), out).to_vec();
        back.Unmap(0, Some(&D3D12_RANGE::default()));
        Ok(got)
    }
}

/// Waits until `queue` has done what it was given, at most [`PATIENCE`].
fn finished(device: &ID3D12Device, queue: &ID3D12CommandQueue, fence: &ID3D12Fence) -> Result<(), String> {
    // SAFETY: plain D3D12 calls on live objects.
    unsafe { queue.Signal(fence, 1) }.map_err(|e| e.to_string())?;
    let start = Instant::now();
    loop {
        // SAFETY: as above. A removed device reads `u64::MAX` here.
        match unsafe { fence.GetCompletedValue() } {
            0 => {}
            u64::MAX => {
                // SAFETY: as above.
                let why = unsafe { device.GetDeviceRemovedReason() }.map_or_else(|e| e.to_string(), |()| String::new());
                return Err(format!("the device was removed: {why}"));
            }
            _ => return Ok(()),
        }
        if start.elapsed() > PATIENCE {
            return Err(format!("no answer in {} s", PATIENCE.as_secs()));
        }
        // Usually done in well under a millisecond, so without giving up the time slice first.
        if start.elapsed() < Duration::from_millis(1) {
            std::thread::yield_now();
        } else {
            std::thread::sleep(Duration::from_millis(1));
        }
    }
}

fn root_signature(device: &ID3D12Device) -> windows::core::Result<ID3D12RootSignature> {
    let params = [D3D12_ROOT_PARAMETER_TYPE_SRV, D3D12_ROOT_PARAMETER_TYPE_UAV].map(|kind| D3D12_ROOT_PARAMETER {
        ParameterType: kind,
        Anonymous: D3D12_ROOT_PARAMETER_0 {
            Descriptor: D3D12_ROOT_DESCRIPTOR { ShaderRegister: u32::from(SLOT), RegisterSpace: ROOT_CBV_SPACE },
        },
        ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
    });
    let desc = D3D12_ROOT_SIGNATURE_DESC {
        NumParameters: params.len() as u32,
        pParameters: params.as_ptr(),
        ..Default::default()
    };
    let mut blob: Option<ID3DBlob> = None;
    // SAFETY: `desc` points at the live `params`; the blob's bytes are read while it lives.
    unsafe {
        D3D12SerializeRootSignature(&desc, D3D_ROOT_SIGNATURE_VERSION_1, &mut blob, None)?;
        let blob = blob.ok_or_else(Error::empty)?;
        let bytes = std::slice::from_raw_parts(blob.GetBufferPointer().cast::<u8>(), blob.GetBufferSize());
        device.CreateRootSignature(0, bytes)
    }
}

#[cfg(all(test, windows))]
pub(super) mod tests {
    use super::super::host::{GPU_TEST_LOCK, Host};
    use super::super::lower::f16_bits_rne_model;
    use super::*;

    /// [`fused`] another way: the f64 sum with what it lost kept in its last bit (rounding to
    /// odd), which a second rounding to f16 cannot get wrong.
    fn fused_by_f64(a: u16, b: u16, c: u16) -> u16 {
        let [a, b, c] = [a, b, c].map(|h| f64::from(widened(h)));
        let p = a * b;
        let s = p + c;
        if !s.is_finite() {
            return narrowed((s as f32).to_bits());
        }
        let t = s - p;
        let lost = (p - (s - t)) + (c - t);
        let s = if lost != 0.0 && s.to_bits() & 1 == 0 {
            f64::from_bits(if (lost > 0.0) == (s > 0.0) { s.to_bits() + 1 } else { s.to_bits() - 1 })
        } else {
            s
        };
        let place = (s.abs().log2().floor() - 10.0).max(-24.0).exp2();
        let r = (s / place).round_ties_even() * place;
        // `r` is an f16, or past the largest.
        narrowed((r as f32).to_bits())
    }

    /// Halves that are often an edge: zeros, denormals, the limits, infinities, NaN.
    struct Random(u64);

    impl Random {
        fn next(&mut self) -> u32 {
            self.0 = self.0.wrapping_mul(0x5851_F42D_4C95_7F2D).wrapping_add(0x1405_7B7E_F767_814F);
            (self.0 >> 32) as u32
        }

        fn half(&mut self) -> u16 {
            let (r, kind) = (self.next(), self.next() % 16);
            let sign = (r >> 16) as u16 & 0x8000;
            sign | match kind {
                0 => 0,
                1 => 0x7C00,
                2 => r as u16 & 0x3FF,
                3 => 0x7BFF - (r as u16 & 3),
                4 => 0x400 + (r as u16 & 3),
                5 => 0x7C00 | r as u16 & 0x3FF,
                _ => r as u16 & 0x7FFF,
            }
        }

        /// A `b` and a `c` for `a`, where `a * b` is as near half a last place of `c` as it
        /// gets without always being it: there a second rounding shows.
        fn near_tie(&mut self, a: u16) -> (u16, u16) {
            let place = (self.next() % 26) as i32 - 24;
            let b = narrowed(((f32::from(place as i8) - 1.0).exp2() / widened(a)).to_bits());
            let sign = (self.next() as u16 & 1) << 15;
            // (the halves with last place 2^place start at 2^(place + 10))
            (b ^ sign, ((place + 25) as u16) << 10 | (self.next() as u16 & 0x83FF))
        }
    }

    /// `n` records: `a` goes over every half in turn, `x` is near a tie of `fptrunc`.
    pub(in crate::emit) fn records(seed: u64, n: u32) -> Vec<Record> {
        let mut r = Random(seed);
        (0..n)
            .map(|i| {
                let a = i as u16;
                // (which of them by the high bits too, so that every `a` gets both)
                let (b, c) = if (i ^ i >> 16) & 1 == 0 { r.near_tie(a) } else { (r.half(), r.half()) };
                let x = match r.next() % 4 {
                    0 => r.next(),
                    k => widened(r.half()).to_bits().wrapping_add(0x1000 * (k & 1)).wrapping_add(r.next() % 3).wrapping_sub(1),
                };
                [x, a.into(), b.into(), c.into()]
            })
            .collect()
    }

    /// What a device that answers as `expected` would return.
    fn answers(records: &[Record], mut change: impl FnMut(&Record, &mut [[u16; 2]; OUT])) -> Vec<u32> {
        records
            .iter()
            .flat_map(|r| {
                let mut got = expected(r).map(|pair| pair.map(|h| h.unwrap_or(0)));
                change(r, &mut got);
                got.map(|[lo, hi]| u32::from(lo) | u32::from(hi) << 16)
            })
            .collect()
    }

    #[test]
    fn references_agree_with_other_ways_to_round() {
        let mut by_f32 = 0;
        for r in records(1, 1 << 18) {
            let [x, a, b, c] = r;
            let [a, b, c] = [a as u16, b as u16, c as u16];
            let (want, got) = (f16_bits_rne_model(x, false) as u16, narrowed(x));
            assert!(got == want || is_nan(got) && is_nan(want), "{x:#010x}: {got:#06x}, {want:#06x}");
            let (want, got) = (fused_by_f64(a, b, c), fused(a, b, c));
            assert_eq!(got, want, "{a:#06x} * {b:#06x} + {c:#06x}");
            if !is_nan(a) {
                assert_eq!(narrowed(widened(a).to_bits()), a);
            }
            let [a, b, c] = [a, b, c].map(widened);
            by_f32 += u32::from(!is_nan(want) && narrowed(a.mul_add(b, c).to_bits()) != want);
        }
        eprintln!("{by_f32} of 2^18 records tell a second rounding");
        assert!(by_f32 > 10_000, "{by_f32}");
    }

    #[test]
    fn every_wrong_arithmetic_fails_the_check() {
        let halves = |r: &Record| [r[1] as u16, r[2] as u16, r[3] as u16];
        let verdict = |change: &dyn Fn(&Record, &mut [[u16; 2]; OUT])| wrong(CASES, &answers(CASES, change));
        assert_eq!(verdict(&|_, _| ()), None);
        // An f32 multiply-add and a second rounding.
        assert!(verdict(&|r, got| {
            let [a, b, c] = halves(r).map(widened);
            got[0][1] = narrowed(a.mul_add(b, c).to_bits());
        })
        .unwrap()
        .contains("fused"));
        // A multiply and an add, each rounded.
        assert!(verdict(&|_, got| got[0][1] = got[2][1]).unwrap().contains("fused"));
        // `fptrunc` toward zero, and with its denormals or ties lost.
        assert!(verdict(&|r, got| {
            let exact = widened(got[0][0]);
            let x = f32::from_bits(r[0]);
            if exact.abs() > x.abs() {
                got[0][0] -= 1;
            }
        })
        .unwrap()
        .contains("fptrunc"));
        assert!(verdict(&|_, got| {
            if got[0][0] & 0x7C00 == 0 {
                got[0][0] &= 0x8000;
            }
        })
        .unwrap()
        .contains("fptrunc"));
        // Every one of the 13 compare predicates fails the check if flipped.
        for bit in 0..COMPARE_PREDS.len() {
            let mask = 1u16 << bit;
            assert!(
                verdict(&|_, got| got[6][1] ^= mask)
                    .unwrap()
                    .contains("compares"),
                "compare bit {bit} undetected"
            );
        }
        // The two-NaN case exercises unordered compares and NaN min/max.
        assert!(
            CASES.iter().any(|r| is_nan(r[1] as u16) && is_nan(r[2] as u16)),
            "CASES must include a record where both a and b are NaN"
        );
        // Any operation whose denormal results are zeros, or whose zeros have no sign.
        for (k, half) in [(0, 1), (1, 0), (1, 1), (2, 0)] {
            assert!(
                verdict(&|_, got| {
                    if got[k][half] & 0x7C00 == 0 {
                        got[k][half] &= 0x8000;
                    }
                })
                .is_some(),
                "{} without denormals",
                NAMES[k][half]
            );
            assert!(
                verdict(&|_, got| {
                    if got[k][half] == 0x8000 {
                        got[k][half] = 0;
                    }
                })
                .is_some(),
                "{} without -0",
                NAMES[k][half]
            );
        }
    }

    /// The devices of this machine that report 16-bit operations, with their names.
    fn devices() -> Vec<(&'static str, ID3D12Device)> {
        use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
        use windows::Win32::Graphics::Dxgi::{CreateDXGIFactory2, DXGI_CREATE_FACTORY_FLAGS, IDXGIFactory4};
        let warp = || -> Result<ID3D12Device, String> {
            let err = |e: Error| e.to_string();
            let mut device = None;
            // SAFETY: plain calls with a live out pointer.
            unsafe {
                let factory: IDXGIFactory4 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)).map_err(err)?;
                let adapter = Host::warp_adapter(&factory)?;
                D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_12_0, &mut device).map_err(err)?;
            }
            device.ok_or_else(|| "no device".to_owned())
        };
        let mut found = Vec::new();
        for (name, device) in [("hardware", Host::new().map(|h| h.device)), ("WARP", warp())] {
            let device = match device {
                Ok(device) => device,
                Err(why) => {
                    eprintln!("{name}: no device ({why}); skipped");
                    continue;
                }
            };
            let mut o4 = D3D12_FEATURE_DATA_D3D12_OPTIONS4::default();
            // SAFETY: a plain query into a struct of its size.
            let asked = unsafe {
                device.CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS4, (&raw mut o4).cast(), size_of_val(&o4) as u32)
            };
            if asked.is_ok() && o4.Native16BitShaderOpsSupported.as_bool() {
                found.push((name, device));
            } else {
                eprintln!("{name}: no native 16-bit operations; skipped");
            }
        }
        found
    }

    #[test]
    fn a_device_that_passes_is_right_on_other_values_too() {
        let _one = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        for (name, device) in devices() {
            // SAFETY: a plain call with a live description.
            let queue: ID3D12CommandQueue = unsafe { device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default()) }.unwrap();
            for again in 0..3 {
                let start = Instant::now();
                let verdict = check(&device, Some(&queue));
                eprintln!("{name}, run {again}: {verdict:?} in {:.2} ms", start.elapsed().as_secs_f64() * 1e3);
            }
            let records = records(2, 1 << 16);
            let got =
                run(&device, None, &shader(), records.as_flattened(), OUT * records.len(), records.len() as u32 / GROUP)
                    .unwrap_or_else(|e| panic!("{name}: {e}"));
            let other = wrong(&records, &got);
            eprintln!("{name}, 65536 other records: {other:?}");
            if check(&device, None).is_ok() {
                assert_eq!(other, None, "{name} passes the check");
            }
        }
    }

    /// Thread `i` gives `fptrunc` of the f32 bits `base + 2i` and `base + 2i + 1`, two halves a
    /// dword; `base` is the first dword of the input.
    fn sweep_shader() -> Vec<u8> {
        let mut s = Shader::new(false);
        s.threads = Some([GROUP, 1, 1]);
        let e = s.entry;
        let (input, output) = (s.root_srv_handle(SLOT), s.root_uav_handle(SLOT));
        let (i32t, f32t, i16t, f16t) = (s.t.i32, s.t.f32, s.m.int(16), s.m.half());
        let [zero, one, two, k16] = [0, 1, 2, 16].map(|k| s.m.i32(k));
        let i = s.op(e, "threadId.i32", Attr::ReadNone, i32t, 93, &[zero]);
        let base = s.raw_buffer_load_i32(e, input, zero, 1, 4, true);
        let base = s.m.extract(e, base, 0);
        let x = s.m.bin(e, Bin::Shl, i, one);
        let x = s.m.bin(e, Bin::Add, base, x);
        let next = s.m.bin(e, Bin::Add, x, one);
        let [lo, hi] = [x, next].map(|x| {
            let x = s.m.cast(e, Cast::Bitcast, x, f32t);
            let h = s.m.cast(e, Cast::FpTrunc, x, f16t);
            let h = s.m.cast(e, Cast::Bitcast, h, i16t);
            s.m.cast(e, Cast::ZExt, h, i32t)
        });
        let hi = s.m.bin(e, Bin::Shl, hi, k16);
        let word = s.m.bin(e, Bin::Or, lo, hi);
        let at = s.m.bin(e, Bin::Shl, i, two);
        let (void, undef) = (s.t.void, s.m.undef(i32t));
        let (mask, align) = (s.m.i8(1), s.m.i32(4));
        let args = [output, at, undef, word, undef, undef, undef, mask, align];
        s.op(e, "rawBufferStore.i32", Attr::NoUnwind, void, 140, &args);
        s.m.terminate(e, Term::Ret);
        s.finish()
    }

    #[test]
    #[ignore = "all 2^32 floats and 2^26 multiply-adds on the GPU: a minute or more"]
    fn a_device_that_passes_is_right_on_every_float() {
        let _one = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let cores = std::thread::available_parallelism().map_or(4, |n| n.get());
        for (name, device) in devices() {
            if let Err(why) = check(&device, None) {
                eprintln!("{name}: fails the check ({why}); skipped");
                continue;
            }
            for round in 0..64 {
                let records = records(3 + round, 1 << 20);
                let groups = records.len() as u32 / GROUP;
                let got = run(&device, None, &shader(), records.as_flattened(), OUT * records.len(), groups).unwrap();
                assert_eq!(wrong(&records, &got), None, "{name}, round {round}");
            }
            eprintln!("{name}: 2^26 records, every result right");

            let code = sweep_shader();
            const THREADS: u32 = 1 << 21;
            // [floats, wrong ones, NaN inputs, those not NaN after, those with other bits than
            // the integer code gives]
            let mut sum = [0u64; 5];
            for chunk in 0..1u32 << 10 {
                let base = chunk << 22;
                let got = run(&device, None, &code, &[base], THREADS as usize, THREADS / GROUP).unwrap();
                let part = got.len().div_ceil(cores);
                let counts = std::thread::scope(|s| {
                    let parts: Vec<_> = got
                        .chunks(part)
                        .enumerate()
                        .map(|(p, words)| {
                            s.spawn(move || {
                                let mut n = [0u64; 5];
                                for (k, word) in words.iter().enumerate() {
                                    for half in 0..2 {
                                        let x = base + 2 * (p * part + k) as u32 + half;
                                        let got = (word >> (16 * half)) as u16;
                                        let want = f16_bits_rne_model(x, false) as u16;
                                        n[0] += 1;
                                        if x & 0x7FFF_FFFF > 0x7F80_0000 {
                                            n[2] += 1;
                                            n[3] += u64::from(!is_nan(got));
                                            n[4] += u64::from(got != want);
                                        } else {
                                            n[1] += u64::from(got != want);
                                        }
                                    }
                                }
                                n
                            })
                        })
                        .collect();
                    parts.into_iter().map(|p| p.join().unwrap()).collect::<Vec<_>>()
                });
                for n in counts {
                    for (sum, n) in sum.iter_mut().zip(n) {
                        *sum += n;
                    }
                }
            }
            eprintln!(
                "{name}: {} floats, {} wrong; {} NaN, {} of them no NaN after, {} with other bits than the integer code",
                sum[0], sum[1], sum[2], sum[3], sum[4]
            );
            assert_eq!(sum[0], 1 << 32);
            assert_eq!((sum[1], sum[3]), (0, 0), "{name}");
        }
    }
}
