//! DXIL emission (decision 0003, step 3): a console vertex, pixel, compute
//! or mesh shader as a PC DXIL container (SM 6.6) that host D3D12 accepts.
//! Compute shaders keep the console's thread-group size; one that depends
//! on the lane layout (cross-lane operations) declares the console's wave
//! size (`WaveSize`), so the host device must support it.
//!
//! What the host binds for a translated shader ([`HostShader`]):
//!
//! * **User data** at `b0, space 0` (32-bit root constants or a constant
//!   buffer, per stage): dword `index` holds a root parameter's value, as
//!   [`UserData`] lists. A root-constant dword is the constant. A view
//!   table (CBV/SRV/UAV) is the byte offset of its list in
//!   `t<`[`SLOT_TABLES`]`>` times 8 (below); a sampler table is the byte
//!   offset of its first descriptor in its heap, the descriptor index times
//!   16 (the console's descriptor size). The code adds offsets in the
//!   console's units (32 bytes a view descriptor, 16 a sampler). The heap
//!   bases of dynamic resources are 0 and not listed.
//! * **Descriptors** through SM 6.6 `ResourceDescriptorHeap[]` and
//!   `SamplerDescriptorHeap[]`. The root signature needs
//!   `CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED` and `SAMPLER_HEAP_DIRECTLY_INDEXED`.
//!   - A view descriptor loaded through a root parameter of type `Table` is
//!     the view at the heap slot the host wrote in dword (address / 32) of
//!     the raw buffer `t<`[`SLOT_TABLES`]`>` in [`ROOT_CBV_SPACE`] (listed
//!     in [`HostShader::root_srvs`]): the stage's lists of host view slots,
//!     one per view table.
//!   - A table's constant view is no descriptor of its own: the dword of
//!     its list says where its constants lie, in the raw view of the title
//!     memory the card reads in place ([`heap_view_slot`], by offset:
//!     [`CONSTANTS_IN_HEAP`]) or at the start of a raw view the host made
//!     for them, and the scalar loads of the console code read raw bytes
//!     there.
//!   - A sampler descriptor through a table, and any descriptor through the
//!     heap itself (root types `ResourceHeap`, `SamplerHeap`: an index the
//!     program computes), is at the index the console address gives: the
//!     host heaps keep the title's order for the title's own slots. A
//!     computed view index is clamped to [`view_title_limit`], the null
//!     slot that ends the title's slots in the host heap.
//! * **Immediate samplers** as static samplers `s<n>, space 0`, `n` the
//!   position in [`HostShader::samplers`] (the console sampler words) and
//!   [`HostShader::static_samplers`] (the same decoded into a D3D12 static
//!   sampler description). Comparison sampling: an
//!   immediate sampler it uses has a comparison filter there (bit 0x80);
//!   a heap sampler it uses must be a comparison sampler on the host.
//! * **Root CBVs and root SRVs** (raw buffers) as root descriptors
//!   `b<i>` / `t<i>` in [`ROOT_CBV_SPACE`], `i` the title's root parameter
//!   index ([`HostShader::root_cbvs`], [`HostShader::root_srvs`]); the
//!   address the title sets is the buffer's.
//! * **Vertex fetch**. The title's mesh and
//!   vertex programs fetch vertices themselves with typed-format loads
//!   (`tbuffer_load_format_*`): the format (8_8_8_8 unorm, 16_16 snorm,
//!   2_10_10_10 unorm, 8_8_8_8 and 16_16_16_16 uint...) is in the
//!   instruction, so the translation reads raw bytes and converts them
//!   itself. Their descriptors are built around a root SRV (stride 1, no
//!   record limit): the host binds the root SRV `t<slot>` above with the
//!   address the title sets, nothing more. The vertex index, the stride
//!   and the attribute offset are the shader's own arithmetic on data in
//!   that buffer (per-stream headers), not descriptor fields.
//! * **Buffer views in the heap** are declared by how the shader reads
//!   them: raw (ByteAddressBuffer) for dword loads and stores, atomics and
//!   typed-format loads without an index; structured with the used-resource
//!   entry's stride when indexed; typed with four 32-bit float channels for
//!   `buffer_load_format_*` and `buffer_store_format_*`. The host's view at
//!   that index must be of that kind and start at the console descriptor's
//!   base address (raw: `R32_TYPELESS` with the raw flag), whatever kind the
//!   title's view description says. Typed-format loads from heap
//!   descriptors (1,024 world compute programs, ray-tracing material
//!   resolves) read raw views this way.
//!
//! * **Texture atomics** use a scalar integer UAV. The host binds R32_UINT
//!   for 32-bit operations and R32G32_UINT for 64-bit operations. The latter
//!   require SM 6.6 atomic support on typed and descriptor-heap resources.
//!
//! Entry points: [`translate`] (container bytes as the title passes them
//! at pipeline creation → [`HostShader`]), [`emit`] (the same with the
//! earlier stages already run). The root constants of each stage must
//! cover [`HostShader::user_data_dwords`]. Stability: these types and the
//! binding scheme are what pipeline creation builds on; changes are
//! announced.
//! * **Signatures** as the console container has them (same semantics,
//!   registers and masks), so the input layout and stage linking are the
//!   title's; pixel outputs are plain 32-bit values.
//! * **Mesh shaders** ([`HwStage::Ms`], `ms_6_6`): user data and
//!   descriptors as above (the root constants visible to the mesh stage);
//!   the pipeline is a mesh pipeline (pipeline-state stream, no input
//!   layout) with the title's pixel shader. The thread group is the
//!   console's in lanes (`[numthreads]` in the DXIL), the vertex and
//!   primitive maxima its own, triangles only, no wave size required. The
//!   console numbers groups in x only: the draw path passes the title's
//!   count as `DispatchMesh(x, 1, 1)`. Per-primitive outputs (`PSG1`) are
//!   the console's, without `SV_PrimitiveID` and `SV_CullPrimitive` (the
//!   console never exports them).
//! * **Rectangle lists** ([`rect_list_gs`], `gs_6_6`): the console draws a
//!   rectangle from three vertices; the host has no such topology. A
//!   pipeline the title makes for rectangles (topology type 19) gets a
//!   geometry shader of ours between the translated vertex and pixel
//!   shaders and draws triangle lists with the title's own vertex counts.
//!   It binds nothing.

mod alike;
mod bitcode;
/// Typed buffer accesses run on the host GPU (normalized codes, d16 data).
#[cfg(test)]
mod buffer_tests;
#[cfg(test)]
mod lower_tests;
/// Wave64 programs on a 64-lane host where not every lane runs: translated; the 16-bit sum
/// also run on a 64-lane GPU (Windows).
#[cfg(test)]
mod partial_wave_tests;
pub(crate) mod by_hash;
pub use by_hash::{CodeKey, ProgramFacts, code_key, rules_for};

/// First 8 bytes (big-endian) of `c`'s BLAKE3 digest.
pub fn container_hash(c: &Container<'_>) -> u64 {
    by_hash::hash(c)
}

/// Rules digest excluding [`by_hash::CODE`], computable without decompressing `XBCH`.
pub fn static_rules_for(c: &Container<'_>, hash: u64) -> [u8; 32] {
    by_hash::static_rules_for(c, hash)
}

/// Full [`rules_for`] digest given a known [`CodeKey`] and the program's [`ProgramFacts`].
pub fn rules_for_with_code(c: &Container<'_>, hash: u64, code: Option<CodeKey>, facts: ProgramFacts) -> [u8; 32] {
    by_hash::rules_for_with_code(c, hash, code, facts)
}

/// Extracts `(code_key, ProgramFacts)` of the native program in `c`, matching [`rules_for`].
pub fn program_code_and_facts(c: &Container<'_>) -> (Option<CodeKey>, ProgramFacts) {
    by_hash::program_code_and_facts(c)
}

/// Whether `code` matches any entry in `by_hash::CODE` (on either wave width).
pub fn has_code_rule(code: Option<CodeKey>) -> bool {
    by_hash::has_code_rule(code)
}
pub mod sites;
mod container;
mod bary_gs;
mod counted;
#[cfg(any(feature = "host", all(test, windows)))]
pub mod fp16_probe;
#[cfg(any(feature = "host", all(test, windows)))]
pub mod host;
mod lower;
mod made;
mod own_bits;
mod rect;
mod sampler;
mod shader;
#[cfg(all(test, windows))]
mod tail_tests;
mod threading;
pub mod validator;
mod wave;

use crate::dxbc::{Container, FourCC};
use crate::native::{HwStage, NativeProgram, RootType};
use crate::{ShaderError, io, ir, resource, structure};
use larp_core::wine::on_wine;

pub use sampler::StaticSampler;
pub use bary_gs::{barycentric_gs, reads_emulated_barycentrics};
pub use lower::{
    EMULATED_BARYCENTRICS, INTEL_COMMITTED_GUARD, INTEL_TABLE_ATOMICS, INTEL_LDS_WAVE_FENCE, EMULATED_CORNER, barycentrics_emulated, bvh_fences_enabled,
    coherent_views_enabled, heap_first_lane_enabled, host_float_bits, host_nvidia,
    host_is_intel, host_uses_wave32, intel_forms, ps_keep_waterfall_enabled, set_emulate_barycentrics, set_host_amd, set_host_intel,
    set_host_max_wave, host_native16, set_host_native16,
    set_host_nvidia, set_ps_keep_waterfall_default, table_atomics, lds_wave_fence_on,
};
pub use rect::rect_list_gs;
pub use shader::{
    BYTES_IN_HEAP, BYTES_PLACE, CONSTANTS_IN_HEAP, CONSTANTS_REACH, MEMORY_FAULTS, MEMORY_PAGES, ROOT_CBV_SPACE, SAMPLER_SPACE, SLOT_FAULTS, SLOT_MEMORY, SHIFT_STRUCTURE, SLOT_SHIFTS, SLOT_STRIDES,
    SLOT_STRIDES_COUNT, SLOT_TABLES, USER_DATA_SPACE, USER_GROUP_BASE, USER_MEMORY_BASE, USER_QUAD_MASK, USER_ZERO,
    USER_VIEW_ADDRESS, USER_VIEW_BIAS, VIEW_INTEGER, VIEW_SIGNED, VIEW_STRIDE_BITS, heap_view_slot, set_single_return, set_view_heap_limit, set_view_title_limit, single_return, view_heap_limit, view_title_limit,
};
pub use shader::{LOOP_REPORT_ENTRIES, loop_report_read, loop_report_slot};

/// The loop limit without an override: 2^20.
pub const DEFAULT_LOOP_LIMIT: u32 = lower::LOOP_LIMIT;

/// The iteration count after which a translated loop is left, per lane and
/// per entry into the loop: [`DEFAULT_LOOP_LIMIT`].
///
/// With the `diagnostics` feature, `LARP_SHADER_LOOP_LIMIT` (decimal or
/// `0x` hex, at least 1) sets it instead. A loop that hits the limit in
/// every lane of a full-screen pass still runs for seconds (2^20 times a
/// 4K screen is about 10^13 iterations); a much lower limit shows whether
/// such loops are what makes a frame slow. The value is part of the
/// translation, so the shader cache must key on it (`larp-gpu`'s does).
pub fn loop_limit() -> u32 {
    static LIMIT: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *LIMIT.get_or_init(|| {
        if cfg!(feature = "diagnostics") {
            parse_loop_limit(std::env::var("LARP_SHADER_LOOP_LIMIT").ok().as_deref())
        } else {
            lower::LOOP_LIMIT
        }
    })
}

/// Whether a lane stopped by the iteration limit ([`loop_limit`]) says so:
/// with the `diagnostics` feature and `LARP_LOOP_REPORT` on,
/// the back edge that stops it stores the program's hash and the loop
/// header's console offset into the host's report buffer
/// ([`loop_report_slot`], `shader::Shader::report_loop`), and the host says
/// each loop once (`larp-gpu`'s `loopreport`). So one run names every
/// program whose loop ends at the limit and not by its own test: a
/// translation that does not end (a value two host waves do not share), or
/// a count read from data the host has not got. The store changes the
/// translation, so the switch is part of the shader cache's key
/// ([`crate::SWITCHES`]); a pixel program with it writes a view, which the
/// card may run without early depth tests.
pub fn loop_report() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| cfg!(feature = "diagnostics") && larp_core::switch::on("LARP_LOOP_REPORT"))
}

/// Whether the translator switches made for AMD's Windows driver alone are on by default
/// on native Windows: `LARP_LOOP_EXIT` and `LARP_JOIN_EDGES` (every vendor),
/// `LARP_HEAP_FIRST_LANE` and `LARP_NO_LIVE_QUADS` (AMD cards). Off: they change the
/// translation for every card they reach, and AMD's Windows defaults belong
/// with that driver's own measurements. Each switch still turns on when asked for (`1`,
/// `all`). Under Wine they are off by default either way. `larp-gpu`'s compiler guard
/// (`LARP_COMPILER_GUARD`) and its AMD worker cap follow it too, and so do these
/// switches' rows in `docs/environment-variables.md`.
pub const WINDOWS_AMD_DEFAULTS: bool = false;

/// A translator switch that is on by default on Windows where [`WINDOWS_AMD_DEFAULTS`] says
/// so, and off under Wine (vkd3d-proton): an on word (`1`) turns it on, an off word (`0`)
/// off, and anything else (or unset) leaves the default, as [`larp_core::switch::asked`]
/// reads them.
fn windows_switch(name: &str) -> bool {
    windows_switch_for(name, std::env::var_os(name).as_deref(), on_wine())
}

/// [`windows_switch`] of a value already read, under Wine or not; `name` is
/// only for the warning.
fn windows_switch_for(name: &str, value: Option<&std::ffi::OsStr>, on_wine: bool) -> bool {
    larp_core::switch::asked_in(name, value).unwrap_or(WINDOWS_AMD_DEFAULTS && !on_wine)
}

/// `LARP_LOOP_EXIT`: a loop whose back edge is a block of its own (a latch reached from one
/// branch whose other side leaves the loop) meets its iteration limit ([`loop_limit`]) in that
/// branch and leaves through the loop's own exit, as a loop whose branch goes straight back
/// already does, instead of returning from the program at the latch. That return inside each
/// loop made AMD's compiler keep the values of the whole program live through its loops
/// (CS_Gather_Classified_19: 256 VGPRs and spills, 144 without). A lane stopped by the limit
/// then goes on after the loop (a pixel lane is no longer discarded there). Off unless an on word (`1`)
/// ([`WINDOWS_AMD_DEFAULTS`]: it was made for AMD's Windows driver). Part of the
/// translation: the shader cache keys on it
/// ([`crate::SWITCHES`], and its value as this host takes it). Ported from cool_fox 6becc5fc2.
pub fn loop_exit() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| windows_switch("LARP_LOOP_EXIT"))
}

/// `LARP_JOIN_EDGES`: empty edge blocks are left out of the module
/// ([`bitcode::Module::skip_empty_edges`]), so that a loop whose exits all lead to one join
/// has one exit block, as DXC's code has, not one empty block per exit, which the AMD
/// compiler joined behind per-lane flags (CS 8cb27ccf 144 -> 72 VGPRs, 57724872 96 -> 45).
/// Exact: no instruction moves. Off unless an on word (`1`) ([`WINDOWS_AMD_DEFAULTS`]: it was made for
/// AMD's Windows driver). Part of the
/// translation: the shader cache keys on it ([`crate::SWITCHES`], and its value as this host
/// takes it). Ported from cool_fox 1e316adbe.
pub fn join_edges() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| windows_switch("LARP_JOIN_EDGES"))
}

/// The clean-up passes that run over a translated program before it is
/// written (`bitcode::opt`): a set of that module's pass bits. Every pass
/// is exact, so the switch is for telling a translator fault from a
/// clean-up fault, and for measuring what the clean-up is worth.
/// `LARP_SHADER_OPT`:
/// - unset: the established passes (`127`); handle hoisting is opt-in.
/// - `0`: none (the module as the lowering made it).
/// - a number (decimal or `0x` hex): those passes; 1 dead code, 2 constants
///   and identities, 4 one instruction for one value, 8 what a branch taken
///   says about its condition, 16 one read for one place within a block,
///   32 a first-lane read of two host waves without the round that asks
///   which half has a lane (where every lane has one).
///   64 one read for one place of a buffer the program cannot change,
///   over the blocks above it.
///   128 a heap handle of a uniform index, and what its index is made
///   from, made once in a block above the loops and branches that use it
///   (opt-in; `255` enables it with every established pass).
///   256 loop-invariant instructions computed once, before their loop
///   (opt-in; default `127` keeps it off, `383` enables it with the
///   established passes).
///   512 backward guarded-demand simplification (opt-in; default `127`
///   keeps it off, `639` enables it with the established passes, `1023`
///   enables all passes above).
///   1024 16-bit float code in SM 6.2 `half` where the host device passed
///   the check at start ([`host_native16`]; opt-in: `1151` enables it with
///   the established passes).
///   2048 fold small pure diamonds to selects, 4096 sink cheap scalar
///   operations to their uses (both opt-in). `8191` requests all passes,
///   `7167` all except native FP16.
///
/// Part of the translation: the shader cache keys on it (`larp-gpu`'s
/// does).
pub fn shader_opt() -> u32 {
    #[cfg(test)]
    if let Some(mask) = TEST_SHADER_OPT.with(std::cell::Cell::get) {
        return mask;
    }
    static PASSES: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *PASSES.get_or_init(|| parse_shader_opt(std::env::var("LARP_SHADER_OPT").ok().as_deref()))
}

/// Whether same-block SRV widening and mesh fence pruning run. Both
/// require LOADS and default to off unless `LARP_SHADER_D2` enables them.
/// The shader cache and warm manifest use this effective value.
pub fn shader_d2() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    shader_opt() & bitcode::opt::LOADS != 0
        && *ENABLED.get_or_init(|| larp_core::switch::asked("LARP_SHADER_D2").unwrap_or(false))
}

/// Whether [`shader_opt`] has the native 16-bit float pass (bit 1024).
pub fn native_f16_asked() -> bool {
    shader_opt() & bitcode::opt::NATIVE_F16 != 0
}

/// Whether translations use native `half` code: asked for, and the host
/// device gives the console's results with it.
pub fn native_f16() -> bool {
    native_f16_asked() && host_native16()
}

#[cfg(test)]
thread_local! {
    static TEST_SHADER_OPT: std::cell::Cell<Option<u32>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
pub(crate) fn with_shader_opt<R>(mask: u32, f: impl FnOnce() -> R) -> R {
    struct Reset(Option<u32>);
    impl Drop for Reset {
        fn drop(&mut self) {
            TEST_SHADER_OPT.with(|c| c.set(self.0));
        }
    }
    let prev = TEST_SHADER_OPT.with(|c| c.replace(Some(mask)));
    let _guard = Reset(prev);
    f()
}

/// Whether mesh primitive exports strip edge flags from their vertex indices.
/// Only the literal `LARP_MESH_EDGE_FLAGS=1` enables this translation
/// setting, through the shared exact-word reader: it trims the surrounding
/// whitespace cmd keeps before `&&` (so a padded `1` still enables), an
/// explicit off word (`0`, `off`, ...) is a quiet off, and any other
/// non-empty value warns and reads as off. Part of the translation: the
/// shader cache keys
/// on its value as read.
pub fn mesh_edge_flags() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| larp_core::switch::exact_on("LARP_MESH_EDGE_FLAGS", "1"))
}

/// Whether pixel-shader discard calls are deferred to a unified exit block.
/// This is an opt-in workaround for an AMD RDNA 2 DXIL compiler miscompile;
/// it leaves translations unchanged unless `LARP_DEFER_DISCARDS` is on
/// ([`larp_core::switch::on`]). Part of the translation: the shader cache
/// keys on its value as read.
pub fn defer_pixel_discards() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| larp_core::switch::on("LARP_DEFER_DISCARDS"))
}

/// The digits of a `LARP_SHADER_OPT` / `LARP_SHADER_LOOP_LIMIT` value and
/// their radix: the `0x` prefix is case-insensitive, and a leading `+`
/// may precede it (decimal parsing already accepts a leading `+`).
fn shader_number_digits(value: Option<&str>) -> Option<(&str, u32)> {
    let v = value?.trim();
    let unsigned = v.strip_prefix('+').unwrap_or(v);
    if let Some(hex) = unsigned
        .strip_prefix("0x")
        .or_else(|| unsigned.strip_prefix("0X"))
    {
        Some((hex, 16))
    } else {
        Some((unsigned, 10))
    }
}

/// A `LARP_SHADER_OPT` / `LARP_SHADER_LOOP_LIMIT` number, saturating at
/// `u128::MAX` so a value past `u32::MAX` (or past `u128::MAX`) reaches
/// the caller's clamp instead of failing to parse and reading as the
/// fallback. Malformed values (empty, negative, non-digit) are `None`.
fn parse_shader_number(value: Option<&str>) -> Option<u128> {
    let (digits, radix) = shader_number_digits(value)?;
    if digits.is_empty() {
        return None;
    }
    let radix128 = u128::from(radix);
    let mut acc: u128 = 0;
    for c in digits.chars() {
        let d = c.to_digit(radix)?;
        acc = acc.saturating_mul(radix128).saturating_add(u128::from(d));
    }
    Some(acc)
}

/// `LARP_SHADER_OPT`'s value; the established passes when it is unset or
/// unreadable. Handle hoisting remains opt-in pending isolated runtime A/B.
/// The bitmask is folded in `u32` (wrapping), so a bitmask past `u32::MAX`
/// keeps its low pass bits -- the documented contract in
/// `docs/environment-variables.md` -- instead of falling back to the
/// established passes, at any width (a past-`u128::MAX` value truncates
/// the same way, rather than saturating to all-ones).
fn parse_shader_opt(value: Option<&str>) -> u32 {
    let Some((digits, radix)) = shader_number_digits(value) else {
        return bitcode::opt::DEFAULT;
    };
    if digits.is_empty() {
        return bitcode::opt::DEFAULT;
    }
    let mut low: u32 = 0;
    for c in digits.chars() {
        let Some(d) = c.to_digit(radix) else {
            return bitcode::opt::DEFAULT;
        };
        low = low.wrapping_mul(radix).wrapping_add(d);
    }
    low & bitcode::opt::ALL
}

/// `LARP_SHADER_LOOP_LIMIT`'s value; the default when it is unset,
/// unreadable or 0. A value past `u32::MAX` clamps to `u32::MAX`, like
/// that valid huge value, instead of reading as the default; the
/// saturating parse above makes that hold past `u128::MAX` too.
fn parse_loop_limit(value: Option<&str>) -> u32 {
    match parse_shader_number(value) {
        Some(n) if n > 0 => n.min(u128::from(u32::MAX)) as u32,
        _ => lower::LOOP_LIMIT,
    }
}

#[cfg(test)]
mod shader_env_tests {
    use super::bitcode::opt::{ALL, DEFAULT};
    use super::{DEFAULT_LOOP_LIMIT, parse_loop_limit, parse_shader_opt};

    #[test]
    fn shader_opt_accepts_uppercase_hex_and_a_leading_plus() {
        for value in ["16", "+16", "0x10", "0X10", "+0x10", "+0X10"] {
            assert_eq!(parse_shader_opt(Some(value)), 16, "{value:?}");
        }
        assert_eq!(parse_shader_opt(Some("0X1F")), 0x1F);
    }

    #[test]
    fn shader_opt_overflow_masks_instead_of_the_fallback() {
        // `2^32`: the low pass bits are clear, so the mask is 0 -- not the
        // fallback a failed `u32` parse used to read as.
        assert_eq!(parse_shader_opt(Some("4294967296")), 0);
        assert_eq!(parse_shader_opt(Some("4294967312")), 16);
        assert_eq!(parse_shader_opt(Some("0x100000010")), 16);
        assert_eq!(parse_shader_opt(Some("4294967295")), ALL);
        assert_eq!(parse_shader_opt(None), DEFAULT);
        assert_eq!(parse_shader_opt(Some("junk")), DEFAULT);
        // Past `u128::MAX` (`2^128`): the low 32 bits are still the low
        // pass bits, so truncation is the same at this width -- not the
        // fallback, and not a saturating all-ones mask.
        assert_eq!(
            parse_shader_opt(Some("340282366920938463463374607431768211456")),
            0
        );
        assert_eq!(
            parse_shader_opt(Some("340282366920938463463374607431768211472")),
            16
        );
        let hex_over_u128 = format!("0x1{}", "0".repeat(32));
        assert_eq!(parse_shader_opt(Some(&hex_over_u128)), 0);
    }

    #[test]
    fn loop_limit_accepts_uppercase_hex_and_clamps_overflow_to_u32_max() {
        for value in ["16", "+16", "0x10", "0X10", "+0x10", "+0X10"] {
            assert_eq!(parse_loop_limit(Some(value)), 16, "{value:?}");
        }
        assert_eq!(parse_loop_limit(Some("+0X1F")), 0x1F);
        assert_eq!(parse_loop_limit(Some("4294967295")), u32::MAX);
        assert_eq!(parse_loop_limit(Some("4294967296")), u32::MAX);
        assert_eq!(parse_loop_limit(Some("0x100000000")), u32::MAX);
        // Past `u128::MAX` (`2^128`): saturates, then clamps like any
        // other too-large value, instead of reading as the default.
        assert_eq!(
            parse_loop_limit(Some("340282366920938463463374607431768211456")),
            u32::MAX
        );
        let hex_over_u128 = format!("0x1{}", "0".repeat(32));
        assert_eq!(parse_loop_limit(Some(&hex_over_u128)), u32::MAX);
        assert_eq!(parse_loop_limit(Some("0")), DEFAULT_LOOP_LIMIT);
        assert_eq!(parse_loop_limit(None), DEFAULT_LOOP_LIMIT);
        assert_eq!(parse_loop_limit(Some("junk")), DEFAULT_LOOP_LIMIT);
    }
}

/// The digest D3D12 checks in a DXBC container's header (bytes 4..20): the
/// hash of the container's bytes from 20 on, as translations carry it
/// (`container::hash`). For containers made elsewhere (shader replacement).
pub fn container_digest(container: &[u8]) -> [u8; 16] {
    container::hash(container.get(20..).unwrap_or_default())
}

/// A translated shader and what the host binds for it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HostShader {
    pub stage: HwStage,
    /// The DXIL container, hashed as D3D12 expects.
    pub dxil: Vec<u8>,
    /// The user-data dwords the shader reads.
    pub user_data: Vec<UserData>,
    /// Immediate samplers: the four sampler words of `s<n>`.
    pub samplers: Vec<[u32; 4]>,
    /// The same samplers decoded, `s<n>` at position n: the static sampler
    /// descriptions the host's root signature declares.
    pub static_samplers: Vec<StaticSampler>,
    /// Root CBVs the shader reads: root parameter indices, each bound as
    /// `b<index>` in [`ROOT_CBV_SPACE`].
    pub root_cbvs: Vec<u8>,
    /// Root SRVs (raw buffers) the shader reads: `t<index>` in
    /// [`ROOT_CBV_SPACE`].
    pub root_srvs: Vec<u8>,
    /// Root UAVs (raw buffers) the shader reads or writes: `u<index>` in
    /// [`ROOT_CBV_SPACE`].
    pub root_uavs: Vec<u8>,
    /// Heap descriptors that can be selected from root state at bind time.
    pub root_indexed_views: Vec<crate::resource::RootIndexedView>,
    /// Table descriptors (root parameter, dword in the table), in order,
    /// whose buffer the shader moves sixteen bits a channel through as
    /// unsigned integers, through an unsigned handle: every access through
    /// the place is a d16
    /// typed access (`buffer_load_format_d16_*`, `buffer_store_format_d16_*`)
    /// or a format load whose result the code reads only as halves, and the
    /// program picks nothing from that table at run time. On the console
    /// those 16 bits move as they are through a 16-bit integer view (the
    /// title's `R16G16B16A16_UINT` and `R16_UINT` buffers) and a 16-bit
    /// float one alike; an unsigned view carries them unchanged, and the
    /// host shows a 16-bit float or signed buffer view at these places as
    /// the unsigned format of the same layout.
    pub half_views: Vec<(u8, u32)>,
    /// The accesses lowered so, for the log.
    pub half_accesses: u32,
    /// A console wave64 compute program run as two host waves of 32 that meet at a group
    /// barrier around its LDS accesses (`lower::Lower::split_lds`): the meetings made, and
    /// those left out where no LDS write can lie since the halves last met
    /// (`lower::lds_left_out`). Zero for every other program.
    pub lds_meetings: [u32; 2],
    /// The tables' constant views the program reads, each one it loads from
    /// a fixed place in a table ([`SLOT_TABLES`]): root parameter, dword of
    /// the view in its table, the end of the bytes it reads there at
    /// offsets fixed in its code, and the number of its reads at offsets
    /// the code computes. For the host's diagnostics: the reads past a
    /// view's size.
    pub constant_reads: Vec<(u8, u32, u32, u32)>,
    /// The table entries (root parameter, entry) whose dword the program
    /// takes as a view's heap slot alone: it reads the view's descriptor as
    /// numbers (its size), reads or writes the view through a handle that
    /// is no raw shader view's, or (for the programs
    /// `by_hash::BOUNDED_SCALAR_READS` names) needs its bounds for a scalar
    /// buffer read at an offset the code computes. With
    /// [`EVERY_ENTRY`] for the entry: any entry of the table (it reaches
    /// the table for such a use at a place its code does not fix). At
    /// every other entry the host may name a buffer view's bytes where they
    /// lie in place of a view ([`BYTES_IN_HEAP`]): the program makes only
    /// raw handles of it, which take the dword either way, or none.
    pub slot_views: Vec<(u8, u32)>,
}

/// The entry of [`HostShader::slot_views`] that stands for every entry of
/// its table.
pub const EVERY_ENTRY: u32 = u32::MAX;

impl HostShader {
    /// Size of the user-data buffer the shader declares, in dwords (a
    /// multiple of 4; 0 when it reads none). Root constants must cover it.
    pub fn user_data_dwords(&self) -> u32 {
        let n = self
            .user_data
            .iter()
            .map(|u| u.index + 1)
            .max()
            .unwrap_or(0);
        n.next_multiple_of(4)
    }
}

/// One dword of user data and the root parameter that fills it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct UserData {
    /// Dword in the user-data buffer (the console's user-data index).
    pub index: u32,
    /// Root parameter index in the title's root signature.
    pub slot: u8,
    /// `Constants` or `Table` (see the module notes for the value).
    pub root: RootType,
    /// Dword within the parameter.
    pub dword: u32,
}

/// Translates the vertex, pixel, compute or mesh program of a console
/// shader container.
pub fn translate(container: &[u8]) -> Result<HostShader, ShaderError> {
    let _zone = larp_tracy::zone!("shader: translate");
    let c = Container::parse(container)?;
    let hash = by_hash::hash(&c);
    let native = translated_program(&c)?;
    translate_native(&c, hash, &native, false, false).map(|(shader, _)| shader)
}

/// [`translate`] using an already-parsed [`Container`], precomputed container
/// BLAKE3 hash (`container_hash`), and already-decoded [`NativeProgram`] so the
/// caller's cold path avoids re-parsing DXBC, re-hashing, and re-inflating `XBCH`.
/// When `with_diag` is true, also returns `(live_quad_kills, lane_reads)` from
/// the built IR without re-inflating or re-building IR.
pub fn translate_native(
    c: &Container<'_>,
    hash: u64,
    native: &NativeProgram,
    quad_masked: bool,
    with_diag: bool,
) -> Result<(HostShader, Option<(u32, [u32; 3])>), ShaderError> {
    let run = || {
        let p = crate::spill::build(native)?;
        let diag = with_diag.then(|| {
            let kills = if native.stage == HwStage::Ps {
                live_quad_kills_of(&p) as u32
            } else {
                0
            };
            let reads = lower::lane_reads(&p, native.stage, native.wave64).map(|n| n as u32);
            (kills, reads)
        });
        // Host ray queries in place of listed structure walks ([`sites`]); as before if that
        // form does not translate.
        let shader = if let Some(q) = sites::substituted_hashed(hash, native, &p) {
            match translate_built_hashed(c, hash, native, &q) {
                Ok(shader) => shader,
                Err(e) => {
                    sites::note(hash, &format!("translated with its walks: {e}"));
                    translate_built_hashed(c, hash, native, &p)?
                }
            }
        } else {
            translate_built_hashed(c, hash, native, &p)?
        };
        Ok((shader, diag))
    };
    let attempt = || if quad_masked { lower::with_quad_mask(run) } else { run() };
    let first = attempt();
    // RDNA can retry an unsupported wave64 form without unpacking the container again.
    if matches!(first, Err(ShaderError::Unsupported { .. }))
        && lower::host_runs_wave64()
        && !host_uses_wave32()
        && let Ok(shader) = lower::with_forced_wave32(attempt)
    {
        return Ok(shader);
    }
    first
}

/// [`translate`] of a pixel program's container, as the variant that takes the
/// quad sample mask: the program begins by killing every pixel whose bit of the
/// [`USER_QUAD_MASK`] dword is clear, and is depth-tested after it runs
/// (`lower::with_quad_mask`). Programs of other stages translate as by [`translate`].
pub fn translate_quad_masked(container: &[u8]) -> Result<HostShader, ShaderError> {
    lower::with_quad_mask(|| translate(container))
}

/// The pixel stage of the quad mask variant of a pipeline that has none (depth or
/// stencil only): it reads the position the first stage writes (`first`, its
/// translation's container, at the same row of its signature), kills the pixels
/// whose bit of the [`USER_QUAD_MASK`] dword is clear and writes no target.
pub fn quad_mask_ps(first: &[u8]) -> Result<HostShader, ShaderError> {
    let c = Container::parse(first)?;
    let outputs = match c.part(FourCC::OSG1) {
        Some(part) => signature(part.data)?,
        None => Vec::new(),
    };
    let mut position = outputs
        .into_iter()
        .find(|e| e.kind == 3)
        .ok_or(ShaderError::Malformed("a first stage that writes no position"))?;
    position.interp = 4;
    position.usage = 0;
    let mut s = shader::Shader::new(true);
    s.inputs = vec![position];
    let b = s.entry;
    let h = s.user_data_handle();
    s.user_data = 1;
    let row = s.m.i32(0);
    let r = s.op(b, "cbufferLoadLegacy.i32", bitcode::Attr::ReadOnly, s.t.cbuf_ret, 59, &[h, row]);
    let mask = s.m.extract(b, r, 0);
    s.kill_by_quad_mask(b, 0, mask);
    s.m.terminate(b, bitcode::Term::Ret);
    Ok(HostShader {
        stage: HwStage::Ps,
        dxil: s.finish(),
        user_data: vec![UserData { index: 0, slot: 0, root: RootType::Other(USER_QUAD_MASK), dword: 0 }],
        samplers: Vec::new(),
        static_samplers: Vec::new(),
        root_cbvs: Vec::new(),
        root_srvs: Vec::new(),
        root_uavs: Vec::new(),
        root_indexed_views: Vec::new(),
        half_views: Vec::new(),
        half_accesses: 0,
        constant_reads: Vec::new(),
        slot_views: Vec::new(),
        lds_meetings: [0; 2],
    })
}

/// The program of `c` that [`translate`] translates: its vertex, pixel, compute or mesh
/// program.
fn translated_program(c: &Container) -> Result<NativeProgram, ShaderError> {
    let dxil = c
        .part(FourCC::DXIL)
        .ok_or(ShaderError::Malformed("no DXIL part"))?;
    crate::native_programs(dxil.data)?
        .into_iter()
        .find(|p| {
            matches!(
                p.stage,
                HwStage::Vs | HwStage::Ps | HwStage::Cs | HwStage::Ms
            )
        })
        .ok_or(ShaderError::Unsupported {
            offset: 0,
            what: "a container without a vertex, pixel, compute or mesh program",
        })
}

/// Whether [`translate`] of `container` can differ between builds with and without the
/// `diagnostics` feature: in a diagnostics build, for a program with a site with a candidate body
/// in [`sites`]' table, which such a build counts ([`sites::counted`], for no other program).
/// The translation reads the feature nowhere else but in [`loop_limit`], whose value is a setting
/// of its own. The shader cache keys on it.
pub fn differs_by_diagnostics(container: &[u8]) -> bool {
    sites::counted() && Container::parse(container).is_ok_and(|c| differs_by_diagnostics_hash(by_hash::hash(&c)))
}

/// [`differs_by_diagnostics`] using an already-computed container hash.
pub fn differs_by_diagnostics_hash(hash: u64) -> bool {
    sites::counted() && sites::has_bodies(hash)
}

/// What `LARP_NO_LIVE_QUADS` says of the pixel programs whose killed lanes go on with their
/// quad ([`structure::live_quad_sources`]): which of them are translated with those lanes
/// leaving at the kill instead ([`structure::without_live_quads`]).
///
/// On AMD cards under Windows (RX 6800 XT, RX 6950 XT, RX 6600 and RX 9070 XT in the reports;
/// driver 32.0.21045.29003) a pixel program in the first form removed the device seconds
/// into the world (0x887A0006, a page fault at an address inside no allocation): its kill
/// reads the live bit of the four lanes of the quad (`isHelperLane`, four `QuadReadLaneAt`),
/// and the lanes of a quad without a live lane leave there (`discard`, `ret`). Several
/// programs of that form each did it alone, and with every one in the other form the world
/// ran on (#353: Dyll-Dot found the form and wrote the switch; #430: 88 minutes on the
/// RX 6950 XT). Why the driver faults on it is not known.
///
/// On Intel Arc cards under Windows (a B580 in the report, #2246) Intel's compiler
/// (`igc-default64.dll`) read a null pointer in `CreatePipelineState` of mesh and pixel
/// pipelines, and the process ended while the pipelines were made; with every program in the
/// other form (`LARP_NO_LIVE_QUADS=all`, set by hand) all 22,867 pipelines were made. So an
/// Intel host under Windows takes them by default as an AMD one does.
///
/// The other form is the one a program falls back to when the first does not translate:
/// a killed lane is no quad partner past the kill, so derivatives at the edge of an
/// alpha-tested surface can differ.
#[derive(Debug, Clone, PartialEq, Eq)]
enum NoLiveQuads {
    /// Not set, or not readable: every such program on an AMD host under Windows where
    /// [`WINDOWS_AMD_DEFAULTS`] says so and on an Intel host under Windows, none on another
    /// (nor under Wine, [`live_quads_host`]).
    ByHost,
    /// `0`, `off`, `none`, `false`, `no`.
    None,
    /// `1`, `on`, `all`, `true`, `yes`, also as one entry of a list (`all,<hash>`).
    All,
    /// A list of program hashes (16 hex digits each, `0x` before them allowed, by commas), in order.
    Named(Vec<u64>),
}

/// Whether `word` names every program for `LARP_NO_LIVE_QUADS`: `all` or an on word
/// ([`larp_core::switch::on_off`]), case and spaces aside.
fn names_all(word: &str) -> bool {
    word.trim().eq_ignore_ascii_case("all") || larp_core::switch::on_off(word) == Some(true)
}

/// Whether `word` names no program for `LARP_NO_LIVE_QUADS`: `none` or an off word.
fn names_none(word: &str) -> bool {
    word.trim().eq_ignore_ascii_case("none") || larp_core::switch::on_off(word) == Some(false)
}

#[cfg(test)]
fn parse_no_live_quads(value: Option<&str>) -> NoLiveQuads {
    read_no_live_quads(value).0
}

/// [`NoLiveQuads`] of a `LARP_NO_LIVE_QUADS` value, and the entries of a list that are no
/// program hash and no word for every program, as written (for the log, [`no_live_quads_unread`]).
fn read_no_live_quads(value: Option<&str>) -> (NoLiveQuads, Vec<String>) {
    let v = value.map(str::trim).unwrap_or_default();
    if v.is_empty() {
        return (NoLiveQuads::ByHost, Vec::new());
    }
    if names_none(v) {
        return (NoLiveQuads::None, Vec::new());
    }
    if names_all(v) {
        return (NoLiveQuads::All, Vec::new());
    }
    let hash = |h: &str| {
        let digits = h.strip_prefix("0x").or_else(|| h.strip_prefix("0X")).unwrap_or(h);
        (digits.len() == 16).then(|| u64::from_str_radix(digits, 16).ok()).flatten()
    };
    let (mut named, mut unread, mut all) = (Vec::new(), Vec::new(), false);
    for entry in v.split(',').map(str::trim).filter(|h| !h.is_empty()) {
        if names_all(entry) {
            all = true;
        } else if let Some(h) = hash(entry) {
            named.push(h);
        } else {
            unread.push(entry.to_owned());
        }
    }
    let asked = if all {
        // Every program: the hashes beside it name some of them.
        NoLiveQuads::All
    } else if named.is_empty() || !unread.is_empty() {
        // An entry that is no hash: as not set, so an AMD host keeps its default.
        NoLiveQuads::ByHost
    } else {
        named.sort_unstable();
        named.dedup();
        NoLiveQuads::Named(named)
    };
    (asked, unread)
}

impl NoLiveQuads {
    /// Whether the pixel program `hash` is translated with its killed lanes leaving at the kill.
    /// `host`: whether the host is one [`NoLiveQuads::ByHost`] takes programs on
    /// ([`live_quads_host`]).
    fn takes(&self, host: bool, hash: u64) -> bool {
        match self {
            NoLiveQuads::ByHost => host,
            NoLiveQuads::None => false,
            NoLiveQuads::All => true,
            NoLiveQuads::Named(named) => named.binary_search(&hash).is_ok(),
        }
    }

    /// What the translation cache keys: nothing when no program is taken, so the keys of
    /// the hosts and runs it changes nothing for stay as they were.
    fn key(&self, host: bool) -> Option<String> {
        match self {
            NoLiveQuads::ByHost => host.then(|| "all".to_owned()),
            NoLiveQuads::None => None,
            NoLiveQuads::All => Some("all".to_owned()),
            NoLiveQuads::Named(named) => {
                Some(named.iter().map(|h| format!("{h:016x}")).collect::<Vec<_>>().join(","))
            }
        }
    }
}

fn no_live_quads_read() -> &'static (NoLiveQuads, Vec<String>) {
    static ASKED: std::sync::OnceLock<(NoLiveQuads, Vec<String>)> = std::sync::OnceLock::new();
    ASKED.get_or_init(|| read_no_live_quads(std::env::var("LARP_NO_LIVE_QUADS").ok().as_deref()))
}

fn no_live_quads() -> &'static NoLiveQuads {
    &no_live_quads_read().0
}

/// The entries of `LARP_NO_LIVE_QUADS` that were not read (no program hash, no word for every
/// program), as written: for the log, which this crate does not write.
pub fn no_live_quads_unread() -> &'static [String] {
    &no_live_quads_read().1
}

/// `LARP_NO_LIVE_QUADS` as it comes out on this host ([`NoLiveQuads`]), for the translation
/// cache's key and the log: `all`, a list of hashes, or nothing. The host's vendor is read
/// at each call (`set_host_amd` and `set_host_intel`, when the host device is made), not kept.
pub fn no_live_quads_key() -> Option<String> {
    no_live_quads().key(live_quads_host())
}

/// The host [`NoLiveQuads::ByHost`] takes programs on: an AMD or an Intel card, under Windows
/// only. The device losses it avoids were AMD's Windows driver's (`amdxc64`) and the compiler
/// crash Intel's (`igc-default64`, #2246); under Wine the programs go to vkd3d-proton and
/// RADV/ACO or ANV, which run the first form, and the other form there gives the quad partners
/// of killed lanes undefined derivatives (rainbow glass and lamps on an RX 9070 XT under
/// Proton). As `LARP_LOOP_EXIT` and `LARP_JOIN_EDGES`, measured on Windows only.
fn live_quads_host() -> bool {
    live_quads_host_for(lower::host_is_amd(), lower::host_is_intel(), on_wine())
}

/// [`live_quads_host`] of a host: whether its card is AMD's, whether Intel's, whether the
/// process runs under Wine. AMD's only where [`WINDOWS_AMD_DEFAULTS`] says so; another
/// vendor's host (NVIDIA) is never one.
fn live_quads_host_for(amd: bool, intel: bool, wine: bool) -> bool {
    ((WINDOWS_AMD_DEFAULTS && amd) || intel) && !wine
}

/// [`translate`] with every pixel program's killed lanes leaving at the kill, whatever
/// `LARP_NO_LIVE_QUADS` says: the form [`NoLiveQuads`] picks, for tools and tests.
pub fn translate_leaving_at_kills(container: &[u8]) -> Result<HostShader, ShaderError> {
    let c = Container::parse(container)?;
    let native = translated_program(&c)?;
    let p = crate::spill::build(&native)?;
    FELL_BACK.with(|f| f.set(None));
    structure::without_live_quads(|| translate_structured(&c, by_hash::hash(&c), &native, &p))
}

/// [`translate`] of the program built. A pixel program whose killed lanes go on with their
/// quad ([`structure::live_quad_sources`]) and does not translate so is translated with them
/// leaving at the kill ([`structure::without_live_quads`]), as before they went on.
fn translate_built_hashed(
    c: &Container,
    hash: u64,
    native: &NativeProgram,
    p: &ir::Program,
) -> Result<HostShader, ShaderError> {
    FELL_BACK.with(|f| f.set(None));
    if native.stage != HwStage::Ps {
        // Whole-quad mode is a pixel program's: no other stage has a kill that goes on.
        return structure::without_live_quads(|| translate_structured(c, hash, native, p));
    }
    if no_live_quads().takes(live_quads_host(), hash) && !structure::live_quad_sources(p).is_empty() {
        return structure::without_live_quads(|| translate_structured(c, hash, native, p));
    }
    match translate_structured(c, hash, native, p) {
        Err(e) if !structure::live_quad_sources(p).is_empty() => {
            FELL_BACK.with(|f| f.set(Some(e)));
            structure::without_live_quads(|| translate_structured(c, hash, native, p))
        }
        r => r,
    }
}

thread_local! {
    /// Why the last [`translate_built_hashed`] on this thread left its killed lanes leaving at the
    /// kill, if it did ([`live_quads_fell_back`]).
    static FELL_BACK: std::cell::Cell<Option<ShaderError>> = const { std::cell::Cell::new(None) };
}

/// Whether the last translation on this thread fell back to killed lanes leaving at the kill,
/// with the error of the attempt that had them go on; taken once.
pub fn live_quads_fell_back() -> Option<ShaderError> {
    FELL_BACK.take()
}

/// The kills of the last emission on this thread ([`emit`]) whose branch a lane takes by its
/// quad ([`structure::live_quad_sources`]): those where a quad with no live lane leaves, and
/// those where every lane goes on (the kill sits where a quad's lanes may be apart).
pub fn live_quads_lowered() -> [u32; 2] {
    lower::take_live_quads()
}

/// The kills of `container`'s pixel program whose killed lanes go on with their quad
/// ([`structure::live_quad_sources`]): mask operations whose result an `s_wqm` reads and whose
/// SCC a branch reads. Zero for any other program, and for one that does not build.
pub fn live_quad_kills(container: &[u8]) -> usize {
    let Ok(c) = Container::parse(container) else { return 0 };
    let Ok(native) = translated_program(&c) else { return 0 };
    if native.stage != HwStage::Ps {
        return 0;
    }
    let Ok(p) = crate::spill::build(&native) else { return 0 };
    live_quad_kills_of(&p)
}

fn live_quad_kills_of(p: &ir::Program) -> usize {
    let sources = structure::live_quad_sources(p);
    let read: std::collections::HashSet<_> = p
        .blocks
        .iter()
        .flat_map(|b| &b.insts)
        .filter(|i| i.name().starts_with("s_cbranch_scc"))
        .filter_map(|i| i.read(ir::Reg::Scc))
        .collect();
    p.blocks
        .iter()
        .flat_map(|b| &b.insts)
        .filter(|i| i.write(ir::Reg::Scc).is_some_and(|s| read.contains(&s)))
        .filter(|i| i.writes.iter().any(|&(r, v)| matches!(r, ir::Reg::S(_)) && sources.contains(&v)))
        .count()
}

/// The instructions of `container`'s program that read other lanes as the console's lanes:
/// [pixel reads within a quad, compute samples with implicit derivatives, `ds_bpermute_b32` in a
/// compute wave of 64] ([`lower::lane_reads`]). Zeros for a program that does not build.
pub fn lane_reads(container: &[u8]) -> [usize; 3] {
    let Ok(c) = Container::parse(container) else { return [0; 3] };
    let Ok(native) = translated_program(&c) else { return [0; 3] };
    let Ok(p) = crate::spill::build(&native) else { return [0; 3] };
    lower::lane_reads(&p, native.stage, native.wave64)
}

/// [`translate_built_hashed`] of one structurisation.
fn translate_structured(
    c: &Container,
    hash: u64,
    native: &NativeProgram,
    p: &ir::Program,
) -> Result<HostShader, ShaderError> {
    // Structurisation first: tracing per-lane descriptors needs it (its
    // failure is reported after the earlier stages').
    let st = structure::structure(p);
    let res = resource::track(p, &native.layout, native.stage, st.as_ref().ok())?;
    let io = io::raise(p, native)?;
    let st = st?;
    emit_hashed(c, hash, native, p, &st, &io, &res)
}

/// Emits a program whose earlier stages already ran.
pub fn emit(
    c: &Container,
    native: &NativeProgram,
    p: &ir::Program,
    st: &structure::Structured,
    io: &io::Io,
    res: &resource::Resources,
) -> Result<HostShader, ShaderError> {
    emit_hashed(c, by_hash::hash(c), native, p, st, io, res)
}

fn emit_hashed(
    c: &Container,
    hash: u64,
    native: &NativeProgram,
    p: &ir::Program,
    st: &structure::Structured,
    io: &io::Io,
    res: &resource::Resources,
) -> Result<HostShader, ShaderError> {
    let _zone = larp_tracy::zone!("shader: emit");
    ir::with_gone(by_hash::stripped_gone_of(hash), || {
        let rewritten = (native.stage == HwStage::Cs)
            .then(|| ir::reconverge_entry_barrier(p))
            .flatten()
            .and_then(|program| {
                // Splitting a scalar assignment and its use at the barrier hides
                // the original join. Test the same EXEC wave-wide on both sides
                // of the meeting, which every thread reaches unconditionally.
                let structured = if lower::escaping_execz_branches(p, st).contains(&0) {
                    let ir::Exit::Branch { taken: meeting, .. } = program.blocks[0].exit else { return None };
                    structure::structure_wide(&program, &[0, meeting].into_iter().collect()).ok()?
                } else {
                    structure::structure(&program).ok()?
                };
                let tracked = resource::track(&program, &native.layout, native.stage, Some(&structured)).ok()?;
                let raised = io::raise(&program, native).ok()?;
                Some((program, structured, raised, tracked))
            });
        let (p, st, io, res) = match rewritten.as_ref() {
            Some((program, structured, raised, tracked)) => (program, structured, raised, tracked),
            None => (p, st, io, res),
        };
        match emit_forms(c, hash, native, p, st, io, res) {
            // A descriptor only measured: once more with eight-dword loads taken for 2D
            // images ([`lower::with_measured_descriptors`]).
            Err(ShaderError::Unsupported { what, .. }) if what == lower::ONLY_DATA => {
                lower::with_measured_descriptors(|| emit_forms(c, hash, native, p, st, io, res))
            }
            r => r,
        }
    })
}

/// [`emit`]: the forms tried.
fn emit_forms(
    c: &Container,
    hash: u64,
    native: &NativeProgram,
    p: &ir::Program,
    st: &structure::Structured,
    io: &io::Io,
    res: &resource::Resources,
) -> Result<HostShader, ShaderError> {
    // (what an earlier program's lowering on this thread left behind)
    lower::take_needs();
    lower::take_live_quads();
    lower::take_loop_barriers();
    // the rules of this one program, for every form of it tried below
    let _rules = by_hash::enter(by_hash::rules(c));
    let _hash = by_hash::enter_hash(hash);
    // and its lowering details by its own hash ([`by_hash::Lowering`])
    let _lowering = by_hash::enter_lowering(by_hash::lowering_of(hash));
    let mark = LOOP_BARRIER_FORMS.with_borrow(Vec::len);
    let atomic_mark = SPLIT_LDS_ATOMIC_FORMS.with_borrow(Vec::len);
    let chosen = forms(c, hash, native, p, st, io, res);
    // A group of one console wave runs as the console runs it, with two console lanes to a host
    // thread ([`lane_pairs`]), when the form chosen kept group barriers in a loop each lane
    // leaves on its own ([`LOOP_BARRIER_FORMS`]), or multiple returning LDS counter atomics across
    // split host waves ([`SPLIT_LDS_ATOMIC_FORMS`]). A form that was tried and dropped does not
    // count.
    // CS_Tiling_Generate_Opaque (2cc4c197ee29e291) has such a form, and the form it keeps has
    // no such loop.
    let kept_loop = matches!(&chosen, Ok(shader)
        if LOOP_BARRIER_FORMS.with_borrow(|forms| forms[mark..].contains(&shader.dxil)));
    let kept_atomics = matches!(&chosen, Ok(shader)
        if SPLIT_LDS_ATOMIC_FORMS.with_borrow(|forms| forms[atomic_mark..].contains(&shader.dxil)));
    let one_wave = one_console_wave(native);
    let paired = ((kept_loop || kept_atomics) && one_wave)
        .then(|| lane_pairs(c, hash, native, p));
    LOOP_BARRIER_FORMS.with_borrow_mut(|forms| forms.truncate(mark));
    SPLIT_LDS_ATOMIC_FORMS.with_borrow_mut(|forms| forms.truncate(atomic_mark));
    if !one_wave {
        return chosen;
    }
    if kept_loop {
        paired_or_refused(chosen, paired, hash, lower::host_max_wave_is_32())
    } else if kept_atomics {
        paired_or_fallback(chosen, paired, hash, lower::host_max_wave_is_32())
    } else {
        chosen
    }
}

/// What [`emit_forms`] returns for `chosen` when `split_lds_atomics` triggered `lane_pairs`.
/// A split-LDS form with multiple returning counters is unsafe on a 32-lane host if pairing is
/// refused, so refuse that shader instead of silently emitting the known-racy form. Preserve
/// [`lower::ONLY_DATA`] so [`emit_hashed`] can retry once with measured descriptors.
fn paired_or_fallback(
    chosen: Result<HostShader, ShaderError>,
    paired: Option<Result<(HostShader, Option<u32>), ShaderError>>,
    hash: u64,
    host_wave32: bool,
) -> Result<HostShader, ShaderError> {
    let data_refusal = paired.as_ref().and_then(lane_pair_data_refusal);
    let why = match paired {
        None if !host_wave32 => return chosen,
        None => "lane-pair translation was not attempted".to_owned(),
        Some(Ok((shader, wave))) if wave != Some(64) => return Ok(shader),
        Some(_) if !host_wave32 => return chosen,
        Some(Ok(_)) => "the paired form asks for 64-lane waves".to_owned(),
        Some(Err(error)) => error.to_string(),
    };
    settled(
        Err(ShaderError::Unsupported {
            offset: 0,
            what: kept_text(format!(
                "program {hash:016x}: a group of one console wave with multiple returning LDS counter atomics across split host waves; lane pairs refused: {why}"
            )),
        }),
        data_refusal,
    )
}

/// What [`emit_forms`] returns for the form it chose (`chosen`), given `paired`: the program as lane
/// pairs ([`lane_pairs`]), tried only when the chosen form runs a group of one console wave as
/// two host waves of 32 lanes with group barriers in a loop each lane leaves on its own. Without
/// it, the chosen form. With it, the paired form, or, where the pairing is refused, an
/// [`ShaderError::Unsupported`] naming the program (`hash`, [`by_hash::hash`]) and both
/// causes: the chosen form's two host waves pass those barriers a different number of times,
/// and can wait for each other for good. A paired form that asks for 64-lane waves counts as a
/// refusal: it is no single 32-lane host wave. Where the host itself runs waves of 32
/// (`host_wave32`, [`lower::host_max_wave_is_32`]) that is the whole rule. On a host of 64-lane
/// waves, which retries a program that fails at 64 lanes with the forms for 32, a pairing that
/// succeeds still gives the paired form, and a refusal falls back to the chosen form rather
/// than failing the retry.
fn paired_or_refused(
    chosen: Result<HostShader, ShaderError>,
    paired: Option<Result<(HostShader, Option<u32>), ShaderError>>,
    hash: u64,
    host_wave32: bool,
) -> Result<HostShader, ShaderError> {
    // emit_hashed retries ONLY_DATA with measured descriptors. Preserve the lane-pair
    // refusal and its original offset instead of wrapping it in the generic barrier refusal.
    let data_refusal = paired.as_ref().and_then(lane_pair_data_refusal);
    let why = match paired {
        None => return chosen,
        Some(Ok((shader, wave))) if wave != Some(64) => return Ok(shader),
        // A 64-lane host falls back to the original 32-lane form when pairing is refused.
        Some(_) if !host_wave32 => return chosen,
        Some(Ok(_)) => "the paired form asks for 64-lane waves".to_owned(),
        Some(Err(ShaderError::Unsupported { what, .. })) => what.to_owned(),
        Some(Err(e)) => e.to_string(),
    };
    settled(
        Err(ShaderError::Unsupported {
            offset: 0,
            what: kept_text(format!(
                "program {hash:016x}: a group barrier in a loop each lane leaves on its own, in a group of one \
                 console wave run as two 32-lane host waves; lane pairs refused: {why}"
            )),
        }),
        data_refusal,
    )
}

/// `text` as the `&'static str` a [`ShaderError`] holds: each distinct text is allocated once
/// and kept for the life of the process (one per program [`paired_or_refused`] refuses).
fn kept_text(text: String) -> &'static str {
    static KEPT: std::sync::Mutex<std::collections::BTreeSet<&'static str>> =
        std::sync::Mutex::new(std::collections::BTreeSet::new());
    let mut kept = KEPT
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if let Some(&known) = kept.get(text.as_str()) {
        return known;
    }
    let new: &'static str = Box::leak(text.into_boxed_str());
    kept.insert(new);
    new
}

/// Whether `native` is a compute program whose thread group is one console wave of 64 lanes:
/// what [`emit_forms`] may take as lane pairs once it has lowered the program. Its translation
/// then depends on `bitcode/pairs.rs` too, which [`by_hash::rules_for`] keys for such a program
/// with a loop.
pub(super) fn one_console_wave(native: &NativeProgram) -> bool {
    native.wave64
        && matches!(native.io,
            crate::native::StageIo::Cs(cs) if cs.threads.iter().product::<u32>() == 64)
}

thread_local! {
    /// The DXIL of each form that [`emit_program`] lowered on this thread with group barriers
    /// kept in a loop each lane leaves on its own ([`lower::take_loop_barriers`]). [`emit_forms`]
    /// looks for the form it chose here.
    static LOOP_BARRIER_FORMS: std::cell::RefCell<Vec<Vec<u8>>> =
        const { std::cell::RefCell::new(Vec::new()) };
    /// The DXIL of each form that [`emit_program`] lowered on this thread with multiple
    /// returning LDS counter atomics across split host waves.
    static SPLIT_LDS_ATOMIC_FORMS: std::cell::RefCell<Vec<Vec<u8>>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

/// [`emit_forms`] under the program's rules: each form in its turn.
fn forms(
    c: &Container,
    hash: u64,
    native: &NativeProgram,
    p: &ir::Program,
    st: &structure::Structured,
    io: &io::Io,
    res: &resource::Resources,
) -> Result<HostShader, ShaderError> {
    if let crate::native::StageIo::Cs(compute) = native.io {
        let mut wide = lower::escaping_execz_branches(p, st);
        wide.extend(st.wide.iter().copied());
        if !wide.is_empty() {
            if compute.threads.iter().product::<u32>() > (if native.wave64 { 64 } else { 32 })
                && lower::unsafe_scalar_widening(p, &wide)
            {
                return Err(ShaderError::Unsupported { offset: 0, what: "a wave-wide EXECZ branch can bypass a group barrier" });
            }
            if native.wave64 && host_uses_wave32() && compute.threads.iter().product::<u32>() > 64
                && wide.iter().any(|&block| block != 0)
                && lower::branch_regions(st, true).is_none_or(|regions| regions.iter().any(|(_, region)| wide.iter().any(|&block| region[block]))) {
                return Err(ShaderError::Unsupported { offset: 0, what: "a split-wave scalar vote without group convergence" });
            }
            let exact = structure::structure_wide(p, &wide)?;
            let tracked = resource::track(p, &native.layout, native.stage, Some(&exact))?;
            #[cfg(test)]
            WIDENED.set(wide.len());
            return emit_program(c, hash, native, p, &exact, io, &tracked).map(|(shader, _)| shader);
        }
    }
    // A program named in [`by_hash`]: each host wave as a wave of its own, where its wave-wide
    // values are the allocation idiom's ([`lower::wave_local`]), before the form that has the
    // two host waves exchange them.
    if by_hash::rule_of(hash) == Some(by_hash::Rule::LocalWaves)
        && native.stage == HwStage::Cs
        && native.wave64
        && host_uses_wave32()
        && lower::wave_local(p, st).is_ok()
    {
        let local = lower::with_local_waves(|| emit_program(c, hash, native, p, st, io, res));
        if matches!(&local, Ok((_, wave)) if *wave != Some(64)) {
            return local.map(|(shader, _)| shader);
        }
    }
    lower::take_needs();
    let original = emit_program(c, hash, native, p, st, io, res);
    let original_needs = lower::take_needs();
    // A console wave64 compute program on a host that runs the console's waves (64 lanes,
    // AMD) refused where not every lane runs: once more without its early-outs, then
    // without its skips, as the 32-lane forms below do. Only for programs that do not
    // translate otherwise; every other program's translation stays as it was.
    if !host_uses_wave32()
        && native.stage == HwStage::Cs
        && native.wave64
        && matches!(&original, Err(ShaderError::Unsupported { what, .. }) if lower::needs_every_lane(what))
    {
        for form in [ir::without_early_outs(p), ir::without_skips(p, false), ir::without_skips(p, true)] {
            let Some(p) = form else { continue };
            let Ok(st) = structure::structure(&p) else { continue };
            let Ok(io) = io::raise(&p, native) else { continue };
            let Ok(res) = resource::track(&p, &native.layout, native.stage, Some(&st)) else { continue };
            let again = emit_program(c, hash, native, &p, &st, &io, &res);
            if again.is_ok() {
                return again.map(|(shader, _)| shader);
            }
        }
    }
    if native.stage == HwStage::Cs
        && matches!(&original, Err(ShaderError::Unsupported { what, .. }) if *what == lower::IEEE_WAVE)
    {
        // A host lane cannot have its own MODE bit. Start from the original program and
        // widen all its lane branches, including those choosing an SGPR written to MODE.
        let wide: Vec<_> = lower::ieee_lane_branches(st).collect();
        if !wide.is_empty() && wide.iter().all(|&b| st.wave_any[b].is_some()) {
            let (shader, wave) = widen_with(c, hash, native, p, false, wide, Some((st, io, res)))?;
            if !(native.wave64 && host_uses_wave32() && wave == Some(64)) {
                return Ok(shader);
            }
        }
        return original.map(|(shader, _)| shader);
    }
    // A console wave64 compute program on a host of 32-lane waves that
    // still needs 64 lanes, or whose cross-lane code sits where not every
    // lane runs: once more with its early-outs left out
    // ([`ir::without_early_outs`]), which is what usually keeps the whole
    // body from being a block every lane runs.
    let stuck = match &original {
        Ok((_, wave)) => *wave == Some(64),
        Err(ShaderError::Unsupported { what, .. }) => lower::needs_every_lane(what),
        Err(_) => false,
    };
    // (a mask with lanes elsewhere is only helped by the exact forms: not by each half-wave
    // on its own)
    let exact_only = matches!(&original, Err(ShaderError::Unsupported { what, .. }) if *what == lower::MASK_ELSEWHERE);
    // A lane-pair refusal that names a descriptor only measured (`lower::ONLY_DATA`): [`emit_hashed`]
    // retries on that refusal alone, so it must reach the program's final result rather than be
    // dropped here when the paired form does not take the program at 32 lanes.
    let mut paired_err: Option<(usize, &'static str)> = None;
    if stuck && native.stage == HwStage::Cs && native.wave64 && host_uses_wave32() {
        let done = |r: &Result<(HostShader, Option<u32>), ShaderError>| matches!(r, Ok((_, wave)) if *wave != Some(64));
        // A program named in [`by_hash`]: as the console runs it, two console lanes to a
        // host thread ([`lane_pairs`]).
        if by_hash::rule_of(hash) == Some(by_hash::Rule::LanePairs) {
            let paired = lane_pairs(c, hash, native, p);
            if done(&paired) {
                return paired.map(|(shader, _)| shader);
            }
            paired_err = lane_pair_data_refusal(&paired);
        }
        // Each host wave as a wave of its own (`lower::with_local_waves`),
        // for programs still stopped where not every lane runs. Where the
        // wave operations are the allocation idiom ([`lower::wave_local`])
        // that is exact. Other programs are taken the same way last of all,
        // each half-wave giving its own results (approximate: a tile-wide
        // result becomes two half-tile ones).
        let idiom = |p: &ir::Program, st: &structure::Structured| match lower::wave_local(p, st) {
            Ok(()) => true,
            Err(_) => false,
        };
        // The program in two other forms: without its early-outs, and
        // without any branch that only skips code no lane is left for.
        let form = |p: Option<ir::Program>| {
            p.and_then(|p| {
                let st = structure::structure(&p).ok()?;
                let io = io::raise(&p, native).ok()?;
                let res = resource::track(&p, &native.layout, native.stage, Some(&st)).ok()?;
                Some((p, st, io, res))
            })
        };
        // A program named in [`by_hash`]: as the console runs it. No skip is left out (a
        // lane the console keeps out of a region stays out of it), the per-lane branches
        // around its cross-lane code are the whole wave's ([`widen`]), and the two host
        // waves exchange there.
        if by_hash::rule_of(hash) == Some(by_hash::Rule::WaveWide) {
            let again = widen(c, hash, native, p, false, Some((st, io, res)));
            if done(&again) {
                return again.map(|(shader, _)| shader);
            }
        }
        // A program named in [`by_hash`]: as the console runs it. No skip is left out (a
        // lane the console keeps out of a region stays out of it), the per-lane branches
        // around its cross-lane code are the whole wave's ([`widen`]), the two host waves
        // exchange there, and first-lane reads of values made of scalars need no exchange
        // ([`lower::with_made`]).
        if by_hash::rule_of(hash) == Some(by_hash::Rule::WaveWideMade) {
            let again = lower::with_made(|| widen(c, hash, native, p, false, Some((st, io, res))));
            if done(&again) {
                return again.map(|(shader, _)| shader);
            }
        }
        // (each made where it is first tried: a program the first form takes never makes the
        // second; `form` reads nothing the lowering of the first changes)
        let mut forms = [None, None];
        for (n, f) in forms.iter_mut().enumerate() {
            *f = form(if n == 0 { ir::without_early_outs(p) } else { ir::without_skips(p, false) });
            if let Some((p, st, io, res)) = f {
                let again = emit_program(c, hash, native, p, st, io, res);
                if done(&again) {
                    return again.map(|(shader, _)| shader);
                }
            }
        }
        // The form with every skip left out that the code after it cannot see
        // ([`ir::without_skips`]): made where it is first tried (below), taken again last.
        let mut deep = None;
        // exact first: each host wave on its own where that is exact (the idiom, every
        // form; no barriers), then the other exact forms; then approximate
        for exact in [true, false] {
            if !exact {
                // Before anything approximate, the exact forms that cost group barriers.
                // Every skip left out that the code after it cannot see
                // ([`ir::without_skips`], `deep`): most of the body is then code every
                // lane runs, where the two host waves can exchange.
                let deep = deep.get_or_insert_with(|| form(ir::without_skips(p, true)));
                if let Some((p, st, io, res)) = &*deep {
                    let again = emit_program(c, hash, native, p, st, io, res);
                    if done(&again) {
                        return again.map(|(shader, _)| shader);
                    }
                }
                // A program named in [`by_hash`]: as the console runs it. The branches around
                // its wave-wide values are taken by the whole console wave ([`widen`], on the
                // program as it is: no skip is left out, so a wave with no lane left for a
                // region stays out of it as on the console), and the two host waves exchange
                // those values there.
                if by_hash::rule_of(hash) == Some(by_hash::Rule::ConsoleBranches) {
                    let again = lower::with_console_branches(|| widen(c, hash, native, p, true, None));
                    if done(&again) {
                        return again.map(|(shader, _)| shader);
                    }
                }
            }
            if exact_only {
                continue;
            }
            // The program as it is before its other forms: a host wave on
            // its own may leave at an early-out as the console's wave does,
            // so nothing is gained by leaving the early-outs out, and
            // without them the lanes and groups the console drops after a
            // few loads walk every loop on whatever their records hold
            // (CS_Prop_BatchCull and CS_Tree_BatchCull: counts and offsets
            // read from the heap, in loops nested three deep).
            if idiom(p, st) == exact {
                let local = lower::with_local_waves(|| emit_program(c, hash, native, p, st, io, res));
                if done(&local) {
                    return local.map(|(shader, _)| shader);
                }
            }
            for f in &forms {
                if let Some((p, st, io, res)) = f
                    && idiom(p, st) == exact
                {
                    let local = lower::with_local_waves(|| emit_program(c, hash, native, p, st, io, res));
                    if done(&local) {
                        return local.map(|(shader, _)| shader);
                    }
                }
            }
        }
        if !exact_only {
            // Last: every mask and lane read per host wave.
            for (p, st, io, res) in forms.iter().flatten() {
                let local = lower::with_local_waves_any(|| emit_program(c, hash, native, p, st, io, res));
                if done(&local) {
                    return local.map(|(shader, _)| shader);
                }
            }
            let local = lower::with_local_waves_any(|| emit_program(c, hash, native, p, st, io, res));
            if done(&local) {
                return local.map(|(shader, _)| shader);
            }
        }
        // Last of all: the per-lane branches around the places still stopped taken as the
        // console takes them, by the whole wave at once ([`widen`]), at two group barriers per
        // such branch, for a program every other form left at 64 lanes. It comes after every
        // other form because it puts group barriers inside branches and loops, and four runs
        // lost the card in a submission of two programs that had just moved to it
        // (`ptfx_CS_lightAtlas_Sprite` and `_Trail`); those programs are taken by an earlier
        // form and never get here. A program left at 64 lanes is refused by a host of 32-lane
        // waves (its pipeline fails, E_INVALIDARG on an RTX 5070), so it never runs either
        // way. On an RTX 5070 this brings `CS_Tiling_Generate_Opaque` and `CS_Visibility` to
        // 32 lanes.
        let deep = deep.get_or_insert_with(|| form(ir::without_skips(p, true)));
        let bases = [
            deep.as_ref().map(|f| &f.0),
            forms[1].as_ref().map(|f| &f.0),
            forms[0].as_ref().map(|f| &f.0),
            Some(p),
        ];
        if let Some(base) = bases.into_iter().flatten().next() {
            let first = std::ptr::eq(base, p).then_some((st, io, res));
            let again = widen(c, hash, native, base, false, first);
            if done(&again) {
                return again.map(|(shader, _)| shader);
            }
        }
        // Still at 64 lanes: the host refuses the pipeline (E_INVALIDARG) and the program
        // never runs. Once more without the cautious half of the stall guard of
        // `ir::without_skips` (a skip kept in front of any region that reads lanes and has a
        // loop; one in front of a loop that provably never ends for an empty wave stays): with
        // it CS_CalcRasterClassificationListCounts (eae3498e6553afa8) and its two variants
        // (67353810417f6c19, 4e9b58cc637d9272) keep the skip in front of the thread-0 prefix sum
        // over the group's waves (0xfb8 in eae3...), whose two loops are bounded by scalar
        // counters and end on any wave, and an RTX 4070 refused all three.
        if matches!(&original, Ok((_, Some(64)))) {
            if ir::stall_guard_off() {
                ir::note_still_wide();
            } else {
                let (again, wide) =
                    ir::without_stall_guard(|| emit_forms(c, hash, native, p, st, io, res));
                if again.is_ok() && !wide {
                    return again;
                }
            }
        }
    }
    // SCC of a mask operation joined with a scalar test behind a per-lane skip (the 32-lane
    // trace programs), or a scalar descriptor joined there (`lower::Lower::split_join`): right
    // once the wave takes that skip together ([`widen_seeded`]; the lowering has named the
    // skipped blocks).
    let mut deferred_split_joins = false;
    let original = match original {
        Err(ShaderError::Unsupported { offset, what })
            if native.stage == HwStage::Cs && what == lower::LANE_MASK =>
        {
            let again = widen_seeded(
                c,
                hash,
                native,
                p,
                st,
                io,
                res,
                Err(ShaderError::Unsupported { offset, what }),
                &original_needs,
            );
            match again {
                Ok(_) => again,
                Err(ShaderError::Unsupported { what: w, .. })
                    if w != lower::LANE_MASK && !threading::constant_edges(p, st).is_empty() =>
                {
                    deferred_split_joins = true;
                    again
                }
                // (a descriptor joined after a per-lane skip: each lane's own, non-uniform,
                // rather than no translation)
                Err(_) => lower::with_split_joins(|| emit_program(c, hash, native, p, st, io, res)),
            }
        }
        other => other,
    };
    let original = original.map(|(shader, _)| shader);
    // Retry unsupported programs only. Threading can separate an unknown
    // register value from its apparent use on a mutually exclusive path.
    if !matches!(original, Err(ShaderError::Unsupported { .. })) {
        return settled(original, paired_err);
    }
    let edges = threading::constant_edges(p, st);
    if edges.is_empty() {
        return settled(original, paired_err);
    }
    let threaded = (|| -> Result<HostShader, ShaderError> {
        let tp = ir::thread_edges(p, &edges)?;
        let tst = structure::structure(&tp)?;
        let tio = io::raise(&tp, native)?;
        let tres = resource::track(&tp, &native.layout, native.stage, Some(&tst))?;
        lower::take_needs();
        let attempt = emit_program(c, hash, native, &tp, &tst, &tio, &tres);
        let tneeds = lower::take_needs();
        let out = match attempt {
            // (a descriptor joined after a per-lane skip, as above: widened where possible in a
            // compute program, else each lane's own rather than no translation)
            Err(ShaderError::Unsupported { offset, what }) if what == lower::LANE_MASK => {
                if native.stage == HwStage::Cs {
                    widen_seeded(
                        c,
                        hash,
                        native,
                        &tp,
                        &tst,
                        &tio,
                        &tres,
                        Err(ShaderError::Unsupported { offset, what }),
                        &tneeds,
                    )
                    .or_else(|_| {
                        lower::with_split_joins(|| emit_program(c, hash, native, &tp, &tst, &tio, &tres))
                    })
                } else {
                    lower::with_split_joins(|| emit_program(c, hash, native, &tp, &tst, &tio, &tres))
                }
            }
            r => r,
        };
        out.map(|(shader, _)| shader)
    })();
    if threaded.is_err() && deferred_split_joins {
        return settled(
            lower::with_split_joins(|| emit_program(c, hash, native, p, st, io, res))
                .map(|(shader, _)| shader),
            paired_err,
        );
    }
    settled(threaded, paired_err)
}

#[cfg(test)]
thread_local! {
    /// How many branches the last [`widen`] on this thread took wave-wide, for tests.
    pub(super) static WIDENED: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    /// How many widened `emit_program` iterations the last [`widen`] on this thread ran, for tests.
    pub(super) static WIDEN_PASSES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// The refusal text of [`BARRIER_IN_WIDE`].
const BARRIER_IN_WIDE_WHAT: &str =
    "a group barrier in a wave-wide branch in a thread group of several console waves";

/// What [`widen`] stops with for a group barrier in a widened branch's region in a thread group
/// of several console waves.
const BARRIER_IN_WIDE: ShaderError = ShaderError::Unsupported {
    offset: 0,
    what: BARRIER_IN_WIDE_WHAT,
};

/// Whether a group barrier (`s_barrier`) is in a widened branch's region or its loop header
/// reached again from that region. With an indirect exit, any group barrier is considered guarded.
fn barrier_in_wide(
    p: &ir::Program,
    st: &structure::Structured,
    wide: &std::collections::HashSet<usize>,
) -> bool {
    let barrier = |blk: &ir::Block| blk.insts.iter().any(|i| i.name() == "s_barrier");
    if wide.is_empty() || !p.blocks.iter().any(barrier) {
        return false;
    }
    let Some(regions) = lower::branch_regions(st, true) else {
        return true;
    };
    let can_reach = |starts: &[usize], target: usize| -> bool {
        let mut seen = vec![false; st.exits.len()];
        let mut stack = Vec::new();
        for &from in starts {
            match st.exits.get(from) {
                Some(&structure::LaneExit::Jump(t)) => stack.push(t),
                Some(&structure::LaneExit::Branch { taken, not_taken, .. }) => {
                    stack.push(taken);
                    stack.push(not_taken);
                }
                Some(&structure::LaneExit::Indirect) => return true,
                _ => {}
            }
        }
        while let Some(u) = stack.pop() {
            if u == target {
                return true;
            }
            if u >= seen.len() {
                return true;
            }
            if seen[u] {
                continue;
            }
            seen[u] = true;
            match st.exits[u] {
                structure::LaneExit::Jump(t) => stack.push(t),
                structure::LaneExit::Branch { taken, not_taken, .. } => {
                    stack.push(taken);
                    stack.push(not_taken);
                }
                structure::LaneExit::Indirect => return true,
                _ => {}
            }
        }
        false
    };
    regions.into_iter().filter(|(b, _)| wide.contains(b)).any(|(d, region)| {
        region
            .iter()
            .enumerate()
            .any(|(blk, &inside)| inside && p.blocks.get(blk).is_some_and(barrier))
            || (p.blocks.get(d).is_some_and(barrier)
                && (region.get(d).copied().unwrap_or(true) || {
                    let starts: Vec<usize> = (0..st.exits.len())
                        .filter(|&b| b == d || region.get(b).copied().unwrap_or(true))
                        .collect();
                    can_reach(&starts, d)
                }))
    })
}

/// `p` (a console wave64 compute program on a host of 32-lane waves) with the per-lane
/// branches around its cross-lane code taken wave-wide ([`structure::structure_wide`]): the
/// lowering names the blocks where the two host waves must meet and could not
/// (`lower::take_needs`), the branches whose regions hold them are widened, and so on until
/// it translates or a branch cannot be widened. Only where a thread group is one console
/// wave: with several, the waves of a group would decide differently and a barrier inside
/// such a branch would wait for threads that never come.
///
/// A program whose console waves are the host's (the first arm of [`widen_with`]) is taken
/// wave-wide in a group of several waves too: each wave then takes a widened branch on its
/// own, as the console's waves do, and nothing has the waves meet. That holds only while no
/// group barrier (`s_barrier`) stands in a widened branch's region or a loop header it can
/// reach again. A wave that skips the region or exits the loop could leave the others waiting.
/// Widening then stops with [`BARRIER_IN_WIDE`] and `emit_forms` tries the program's other forms.
///
/// `per_lane_resources`: the resources are tracked on the per-lane form of the program
/// instead of the widened one. A waterfall loop is proven on what a lane knows where it
/// enters the loop ([`resource::track`]); inside a widened branch a lane knows nothing of
/// its own EXEC bit, the proof fails, and the loop's first-lane read would be exchanged
/// between the host waves inside a loop each lane leaves on its own. The loop is the same
/// console code either way: a lane in EXEC is served on the pass that reads its own value,
/// and a lane outside EXEC (which the per-lane form does not bring there) has every
/// instruction of the loop masked off and leaves after one pass.
fn widen_can_run(native: &NativeProgram) -> Result<(), ShaderError> {
    const NOT: ShaderError = ShaderError::Unsupported {
        offset: 0,
        what: "wave-wide branches in a thread group of several console waves",
    };
    match native.io {
        // (a program whose waves are the host's meets no one: no barrier, any group)
        crate::native::StageIo::Cs(_) if !(native.wave64 && host_uses_wave32()) => Ok(()),
        crate::native::StageIo::Cs(cs) if cs.threads.iter().product::<u32>() == 64 => Ok(()),
        _ => Err(NOT),
    }
}

/// [`widen`] seeded from an already-run per-lane attempt `(st, io, res)` that left `initial_needs`:
/// skips re-running the un-widened `wide = {}` iteration and reuses `io`.
#[allow(clippy::too_many_arguments)]
fn widen_seeded(
    c: &Container,
    hash: u64,
    native: &NativeProgram,
    p: &ir::Program,
    st: &structure::Structured,
    io: &io::Io,
    res: &resource::Resources,
    initial: Result<(HostShader, Option<u32>), ShaderError>,
    initial_needs: &[usize],
) -> Result<(HostShader, Option<u32>), ShaderError> {
    widen_can_run(native)?;
    if initial_needs.is_empty() {
        #[cfg(test)]
        {
            WIDENED.set(0);
            WIDEN_PASSES.set(0);
        }
        return initial;
    }
    let wide: std::collections::HashSet<usize> = lower::branches_around_of(p, st, res, initial_needs)
        .unwrap_or_default()
        .into_iter()
        .collect();
    if wide.is_empty() {
        #[cfg(test)]
        {
            WIDENED.set(0);
            WIDEN_PASSES.set(0);
        }
        return initial;
    }
    widen_loop(c, hash, native, p, io, None, None, wide)
}

/// `first`: the caller's structure, IO and resources of `p` (`structure(p)`, no branch wide),
/// taken for the first round (and `io` reused across all rounds) rather than made again.
fn widen(
    c: &Container,
    hash: u64,
    native: &NativeProgram,
    p: &ir::Program,
    per_lane_resources: bool,
    first: Option<(&structure::Structured, &io::Io, &resource::Resources)>,
) -> Result<(HostShader, Option<u32>), ShaderError> {
    widen_with(c, hash, native, p, per_lane_resources, Vec::new(), first)
}

/// [`widen`], with the branches of `initial_wide` wide from the first round on (stopping with
/// [`BARRIER_IN_WIDE`] on the first round too when one holds a group barrier in a group of
/// several console waves). `first`: the caller's structure, IO and resources of `p`
/// (`structure(p)`, no branch wide), taken for the first round when it has none wide rather
/// than made again.
fn widen_with(
    c: &Container,
    hash: u64,
    native: &NativeProgram,
    p: &ir::Program,
    per_lane_resources: bool,
    initial_wide: Vec<usize>,
    first: Option<(&structure::Structured, &io::Io, &resource::Resources)>,
) -> Result<(HostShader, Option<u32>), ShaderError> {
    widen_can_run(native)?;
    let made_io;
    let io = match first {
        Some((_, io, _)) => io,
        None => {
            made_io = io::raise(p, native)?;
            &made_io
        }
    };
    let per_lane = if per_lane_resources {
        let st = structure::structure(p)?;
        Some(resource::track(p, &native.layout, native.stage, Some(&st))?)
    } else {
        None
    };
    let first = first
        .filter(|_| !per_lane_resources && initial_wide.is_empty())
        .map(|(st, _, res)| (st, res));
    widen_loop(
        c,
        hash,
        native,
        p,
        io,
        per_lane.as_ref(),
        first,
        initial_wide.into_iter().collect(),
    )
}

fn widen_loop(
    c: &Container,
    hash: u64,
    native: &NativeProgram,
    p: &ir::Program,
    io: &io::Io,
    per_lane: Option<&resource::Resources>,
    mut first: Option<(&structure::Structured, &resource::Resources)>,
    mut wide: std::collections::HashSet<usize>,
) -> Result<(HostShader, Option<u32>), ShaderError> {
    let several_waves = match native.io {
        crate::native::StageIo::Cs(cs) => {
            cs.threads.iter().product::<u32>() > if native.wave64 { 64 } else { 32 }
        }
        _ => false,
    };
    #[cfg(test)]
    let mut passes = 0usize;
    loop {
        #[cfg(test)]
        {
            passes += 1;
        }
        let (made_st, tracked);
        let (st, res) = match first.take() {
            Some(f) => f,
            None => {
                made_st = structure::structure_wide(p, &wide)?;
                let res = match per_lane {
                    Some(res) => res,
                    None => {
                        tracked = resource::track(p, &native.layout, native.stage, Some(&made_st))?;
                        &tracked
                    }
                };
                (&made_st, res)
            }
        };
        if several_waves && barrier_in_wide(p, st, &wide) {
            #[cfg(test)]
            {
                WIDENED.set(0);
                WIDEN_PASSES.set(passes);
            }
            return Err(BARRIER_IN_WIDE);
        }
        lower::take_needs();
        let r = emit_program(c, hash, native, p, st, io, res);
        let needs = lower::take_needs();
        // (or translated for 64-lane waves still: shared memory read and written where not
        // every lane runs, whose blocks the lowering names too)
        let stuck = !needs.is_empty()
            && (matches!(&r, Err(ShaderError::Unsupported { what, .. })
                if lower::needs_every_lane(what) || *what == lower::LANE_MASK)
                || matches!(&r, Ok((_, Some(64)))));
        if !stuck {
            // The console-wave form ([`lower::with_made`]) gives every thread the console
            // wave's scalars only if none written where some lanes run is read where the
            // others run too (a thread that skipped the writer would hold another value):
            // refused otherwise.
            if lower::made_on() && r.is_ok() {
                let escapes = lower::scalar_escapes(p, st);
                if escapes.is_none_or(|e| !e.is_empty()) {
                    return Err(ShaderError::Unsupported {
                        offset: 0,
                        what: "a scalar written where some lanes run, read where the others run",
                    });
                }
            }
            #[cfg(test)]
            {
                WIDENED.set(wide.len());
                WIDEN_PASSES.set(passes);
            }
            return r;
        }
        let more: Vec<usize> = lower::branches_around_of(p, st, res, &needs)
            .unwrap_or_default()
            .into_iter()
            .filter(|b| !wide.contains(b))
            .collect();
        if more.is_empty() {
            #[cfg(test)]
            {
                WIDENED.set(wide.len());
                WIDEN_PASSES.set(passes);
            }
            return r;
        }
        wide.extend(more);
    }
}

/// The bits of a corner's vertex index in a mesh primitive export. The hardware's export
/// gives each corner ten bits: a 9-bit index and above it the corner's edge flag (bits 9,
/// 19 and 29), which is no part of the index. `LARP_MESH_EDGE_FLAGS=1` reads it so;
/// without it all ten bits are taken as the index, and a primitive with an edge flag set
/// names a vertex past the declared count and is culled.
fn corner_index_mask() -> u32 {
    if mesh_edge_flags() {
        0x1FF
    } else {
        0x3FF
    }
}

/// A console wave64 compute program for a host of 32-lane waves, exact and without a group
/// barrier in its body: the program as the console runs it, each host thread running two
/// console lanes.
///
/// Every branch on a lane mask is taken by the whole wave ([`structure::structure_wide`]
/// with all of them), so the lanes of a wave stay together from the first instruction to the
/// last as on the console, EXEC is a guard on each vector instruction, and a scalar register
/// holds the wave's one value. Lowered as for a host of 64-lane waves, that is the console's
/// program lane for lane. [`lower::with_lane_pairs`] then gives each host thread lanes `n` and
/// `n + 32` of a console wave: a host wave of 32 holds all 64, and a ballot, a reduction, a
/// first-lane read is the console wave's without anything crossing between host waves.
///
/// For a thread group of whole console waves that uses no group memory (the console waves of
/// a group then share nothing; each is a host wave of the group's `threads / 2` host
/// threads), or a group of one console wave that does: it is the one host wave, so each
/// lane of a pair reads and writes its own addresses of the group memory in the console's
/// order, and a group barrier, which all its threads reach together, is kept.
fn lane_pairs(
    c: &Container,
    hash: u64,
    native: &NativeProgram,
    p: &ir::Program,
) -> Result<(HostShader, Option<u32>), ShaderError> {
    let per_lane = structure::structure(p)?;
    let wide: std::collections::HashSet<usize> =
        (0..p.blocks.len()).filter(|&b| per_lane.wave_any.get(b).copied().flatten().is_some()).collect();
    let st = structure::structure_wide(p, &wide)?;
    let io = io::raise(p, native)?;
    let res = resource::track(p, &native.layout, native.stage, Some(&st))?;
    lower::take_needs();
    let r = lower::with_lane_pairs(|| emit_program(c, hash, native, p, &st, &io, &res));
    lower::take_needs();
    r
}

/// The refusal [`lane_pairs`] gives when it is the one [`emit_hashed`] retries: a descriptor read
/// only as data ([`lower::ONLY_DATA`]), with the place it was refused at. Every other refusal names
/// nothing the retry acts on, and a success refuses nothing, so both give none and the later forms
/// keep their own refusals.
fn lane_pair_data_refusal(
    paired: &Result<(HostShader, Option<u32>), ShaderError>,
) -> Option<(usize, &'static str)> {
    match paired {
        Err(ShaderError::Unsupported { offset, what }) if *what == lower::ONLY_DATA => {
            Some((*offset, *what))
        }
        _ => None,
    }
}

/// The program's final result with a lane-pair [`lower::ONLY_DATA`] refusal preferred over any
/// other refusal, at the place that refusal was given: [`emit_hashed`] retries that refusal alone
/// with [`lower::with_measured_descriptors`], and `MEASURED` is set only there, so dropping it here
/// would leave the retry never taken. A success and a refusal with no such lane-pair refusal pass
/// through as they are.
fn settled(
    r: Result<HostShader, ShaderError>,
    paired_err: Option<(usize, &'static str)>,
) -> Result<HostShader, ShaderError> {
    match (r, paired_err) {
        (Err(ShaderError::Unsupported { .. }), Some((offset, what))) => {
            Err(ShaderError::Unsupported { offset, what })
        }
        (r, _) => r,
    }
}

/// The translated program, and the wave size it requires of the host.
fn emit_program(
    c: &Container,
    hash: u64,
    native: &NativeProgram,
    p: &ir::Program,
    st: &structure::Structured,
    io: &io::Io,
    res: &resource::Resources,
) -> Result<(HostShader, Option<u32>), ShaderError> {
    let sig = |fourcc| -> Result<Vec<container::SigElement>, ShaderError> {
        match c.part(fourcc) {
            Some(part) => signature(part.data),
            None => Ok(Vec::new()),
        }
    };
    let pixel = native.stage == HwStage::Ps;
    let mut inputs = sig(FourCC::ISG1)?;
    let mut outputs = sig(FourCC::OSG1)?;
    // Interpolation as the console container's PSV0 declares it, falling back
    // to DXC's defaults when no PSV0 is present; pixel inputs that are read
    // also get the mode their barycentrics say.
    let psv_modes = c
        .part(FourCC::PSV0)
        .and_then(|p| psv_interps(p.data, pixel));
    let interpolated = if pixel { &mut inputs } else { &mut outputs };
    for e in interpolated {
        let from_psv = psv_modes.as_ref().and_then(|m| {
            let key = match e.row {
                Some(r) => (true, r, e.col, 0),
                None => (false, 0, 0, e.kind),
            };
            m.get(&key).copied().filter(|&mode| mode != 0)
        });
        e.interp = from_psv.unwrap_or(match (e.kind, e.comp) {
            (3, _) => 4,
            // Constant, as DXC declares it (the AMD compiler crashed on a
            // front face without a mode).
            (13, _) => 1,
            // Until a read says which mode (`lower`).
            (28, _) => 2,
            (0 | 6 | 7, 9) => 2,
            (0, _) => 1,
            _ => 0,
        });
    }
    // With a conservative depth output (SV_DepthLessEqual, GreaterEqual) DXIL
    // wants the position centroid (or per sample), as DXC declares it then.
    if pixel && outputs.iter().any(|e| matches!(e.kind, 18 | 19)) {
        for e in inputs.iter_mut().filter(|e| e.kind == 3) {
            if !matches!(e.interp, 5 | 7) {
                e.interp = 5;
            }
        }
    }
    // Per-primitive outputs are constant. The console never exports a
    // primitive id or cull flag a mesh shader writes (it culls with the
    // primitive export), so those rows are left out.
    let mut prims = sig(FourCC::PSG1)?;
    prims.retain(|e| !matches!(e.kind, 10 | 30));
    for e in &mut prims {
        e.interp = 1;
    }
    // A mesh group's id arrives multiplied by max(threads, vertices,
    // primitives) (the code divides by that); the thread count is in PSV0
    // from runtime info version 2 on.
    // shortcut: older containers fall back to the group's lane count, right
    // when the HLSL group fills its waves (the title's do).
    let mesh_stride = match &native.io {
        crate::native::StageIo::Ms(ms) => {
            let psv = c.part(FourCC::PSV0).map(|p| p.data);
            let threads = psv
                .filter(|d| crate::dxbc::u32_at(d, 0).is_ok_and(|n| n >= 48))
                .and_then(|d| crate::dxbc::u32_at(d, 4 + 36).ok());
            threads.map_or(ms.threads, |t| {
                t.max(ms.max_vertices).max(ms.max_primitives)
            })
        }
        _ => 0,
    };
    let parts = lower::Parts {
        native,
        p,
        st,
        io,
        res,
        inputs,
        outputs,
        prims,
        mesh_stride,
    };
    let lowered =
        lower::with_idle_lds_reads(by_hash::idle_lds_reads_of(hash), || lower::lower(&parts));
    // Taken before the `?`, so a lowering that fails does not leave it set for the next one.
    let loop_barriers = lower::take_loop_barriers();
    let l = lowered?;
    // Track each hazard only for the form ultimately selected by emit_forms.
    if loop_barriers {
        LOOP_BARRIER_FORMS.with_borrow_mut(|forms| forms.push(l.dxil.clone()));
    }
    if l.split_lds_atomics {
        SPLIT_LDS_ATOMIC_FORMS.with_borrow_mut(|forms| forms.push(l.dxil.clone()));
    }
    let wave_size = l.wave_size;
    let shader = HostShader {
        stage: native.stage,
        dxil: l.dxil,
        user_data: l.user_data,
        static_samplers: l
            .samplers
            .iter()
            .enumerate()
            .map(|(n, &w)| {
                let mut s = StaticSampler::from_words(w);
                if l.cmp_samplers >> n & 1 != 0 {
                    s.filter |= 0x80;
                }
                s
            })
            .collect(),
        samplers: l.samplers,
        root_cbvs: l.root_cbvs,
        root_srvs: l.root_srvs,
        root_uavs: l.root_uavs,
        root_indexed_views: res.root_indexed_views.clone(),
        half_views: l.half_views,
        half_accesses: l.half_accesses,
        lds_meetings: l.lds_meetings,
        constant_reads: l.constant_reads,
        slot_views: l.slot_views,
    };
    Ok((shader, wave_size))
}

/// Per-element interpolation modes from a console container's `PSV0` part,
/// keyed by `(allocated, row, col, unallocated_kind)`.
fn psv_interps(
    d: &[u8],
    inputs: bool,
) -> Option<std::collections::HashMap<(bool, u32, u8, u8), u8>> {
    use crate::dxbc::u32_at;
    let info_sz = u32_at(d, 0).ok()? as usize;
    if info_sz < 36 || 4 + info_sz > d.len() {
        return None;
    }
    let in_el = usize::from(*d.get(4 + 28)?);
    let out_el = usize::from(*d.get(4 + 29)?);
    let mut pos = 4 + info_sz;
    let res_cnt = u32_at(d, pos).ok()? as usize;
    pos += 4;
    if res_cnt > 0 {
        let res_sz = u32_at(d, pos).ok()? as usize;
        pos = pos.checked_add(4)?.checked_add(res_cnt.checked_mul(res_sz)?)?;
    }
    let str_len = u32_at(d, pos).ok()? as usize;
    pos = pos.checked_add(4)?.checked_add(str_len)?;
    let idx_cnt = u32_at(d, pos).ok()? as usize;
    pos = pos.checked_add(4)?.checked_add(idx_cnt.checked_mul(4)?)?;
    if pos >= d.len() {
        return Some(std::collections::HashMap::new());
    }
    let el_sz = u32_at(d, pos).ok()? as usize;
    pos += 4;
    if el_sz < 14 {
        return None;
    }
    let (start, count) = if inputs { (0, in_el) } else { (in_el, out_el) };
    let end = start.checked_add(count)?;
    if pos.checked_add(end.checked_mul(el_sz)?)? > d.len() {
        return None;
    }
    let mut out = std::collections::HashMap::with_capacity(count);
    for k in start..end {
        let e = &d[pos + k * el_sz..pos + (k + 1) * el_sz];
        let alloc = e[10] >> 6 & 1 != 0;
        let key = if alloc {
            (true, u32::from(e[9]), (e[10] >> 4) & 3, 0)
        } else {
            (false, 0, 0, e[11])
        };
        out.insert(key, e[13]);
    }
    Some(out)
}

/// The rows of an `ISG1`/`OSG1` part.
fn signature(part: &[u8]) -> Result<Vec<container::SigElement>, ShaderError> {
    use crate::dxbc::u32_at;
    let count = u32_at(part, 0)? as usize;
    let base = u32_at(part, 4)? as usize;
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let at = base + 32 * i;
        let name_at = u32_at(part, at + 4)? as usize;
        let name = part
            .get(name_at..)
            .and_then(|s| s.split(|&b| b == 0).next())
            .ok_or(ShaderError::Malformed("signature name out of bounds"))?;
        let mask = *part
            .get(at + 24)
            .ok_or(ShaderError::Malformed("truncated"))?;
        if u32_at(part, at + 28)? != 0 {
            return Err(ShaderError::Unsupported {
                offset: 0,
                what: "a minimum-precision signature element",
            });
        }
        if u32_at(part, at)? != 0 {
            return Err(ShaderError::Unsupported {
                offset: 0,
                what: "a signature element of another stream",
            });
        }
        let kind = match u32_at(part, at + 12)? {
            0 => 0,
            1 => 3,
            2 => 6,
            3 => 7,
            4 => 4,
            5 => 5,
            6 => 1,
            7 => 10,
            8 => 2,
            9 => 13,
            10 => 12,
            64 => 16,
            65 => 17,
            66 => 14,
            67 => 19,
            68 => 18,
            69 => 20,
            70 => 15,
            23 => 28, // barycentrics
            25 => 30, // cull primitive
            _ => {
                return Err(ShaderError::Unsupported {
                    offset: 0,
                    what: "a system value in the signature",
                });
            }
        };
        // 16-bit elements are declared 32-bit; reading or writing one
        // converts (16-bit values travel packed on the console).
        let raw = u32_at(part, at + 16)?;
        let comp = match (kind, raw) {
            // DXIL declares the front face a uint (the validator insists).
            (13, _) => 5,
            (_, 1 | 4) => 5,
            (_, 2 | 5) => 4,
            (_, 3 | 6) => 9,
            (_, c) => {
                return Err(ShaderError::Unsupported {
                    offset: 0,
                    what: match c {
                        0 => "a signature element of unknown type",
                        _ => "a 64-bit signature element",
                    },
                });
            }
        };
        let register = u32_at(part, at + 20)?;
        out.push(container::SigElement {
            name: String::from_utf8_lossy(name).into_owned(),
            index: u32_at(part, at + 8)?,
            kind,
            comp,
            interp: 0,
            row: (register != u32::MAX).then_some(register),
            col: mask.trailing_zeros().min(3) as u8,
            cols: mask.count_ones().max(1) as u8,
            usage: 0,
            half: (4..=6).contains(&raw),
        });
    }
    Ok(out)
}

#[cfg(test)]
mod windows_amd_default_tests {
    /// [`super::windows_switch_for`] of a value given as text.
    fn windows_switch_for(value: Option<&str>, on_wine: bool) -> bool {
        super::windows_switch_for("A_SWITCH", value.map(std::ffi::OsStr::new), on_wine)
    }

    /// The translator switches take `larp_core::switch`'s words: an on word
    /// turns one on; an off word, an empty or another value leaves it off
    /// (this build's default).
    #[test]
    fn translator_switches_read_the_switch_words() {
        for on in ["1", "on", "true", "yes", " ON ", "Yes", "1\r\n"] {
            assert!(windows_switch_for(Some(on), false), "{on:?}");
        }
        for value in ["0", "off", "False", " no ", "", "  ", "2", "maybe"] {
            assert!(!windows_switch_for(Some(value), false), "{value:?}");
        }
    }

    /// AMD's native-Windows translator defaults are off: an unset switch
    /// stays off off Wine, no host takes `LARP_NO_LIVE_QUADS` by default, and
    /// `LARP_HEAP_FIRST_LANE` is off on an AMD card under Windows.
    #[test]
    fn amd_windows_defaults_are_off() {
        // Native Windows (not Wine), an AMD card, nothing set: off.
        assert!(!windows_switch_for(None, false));
        assert!(!windows_switch_for(Some(" "), false));
        assert!(!super::live_quads_host_for(true, false, false));
        assert!(!super::lower::heap_first_lane_default(true, false, None));
        // Asked for, each still turns on; `0` stays off.
        assert!(windows_switch_for(Some("1"), false));
        assert!(windows_switch_for(Some(" 1 "), true));
        assert!(!windows_switch_for(Some("0"), false));
        assert!(super::lower::heap_first_lane_default(
            true,
            false,
            Some(true)
        ));
        // Under Wine, off by default as before.
        assert!(!windows_switch_for(None, true));
        assert!(!super::live_quads_host_for(true, false, true));
        assert!(!super::lower::heap_first_lane_default(true, true, None));
    }
}

#[cfg(test)]
mod no_live_quads_tests {
    use super::{NoLiveQuads, live_quads_host_for, parse_no_live_quads, read_no_live_quads};

    const A: u64 = 0xc10e_7d95_d826_6d2a;
    const B: u64 = 0x43fc_2af1_f709_20f1;

    #[test]
    fn unset_takes_every_program_on_an_amd_host_and_none_on_another() {
        for unset in [None, Some(""), Some("  ")] {
            let asked = parse_no_live_quads(unset);
            assert_eq!(asked, NoLiveQuads::ByHost);
            assert!(asked.takes(true, A));
            assert!(!asked.takes(false, A));
        }
    }

    #[test]
    fn off_takes_none_and_all_takes_every_program_whatever_the_host() {
        for off in ["0", "off", "none", " OFF ", "false", "No"] {
            let asked = parse_no_live_quads(Some(off));
            assert_eq!(asked, NoLiveQuads::None, "{off:?}");
            assert!(!asked.takes(true, A) && !asked.takes(false, A));
        }
        for all in ["1", "on", "all", "All", "true", " YES "] {
            let asked = parse_no_live_quads(Some(all));
            assert_eq!(asked, NoLiveQuads::All, "{all:?}");
            assert!(asked.takes(true, A) && asked.takes(false, A));
        }
    }

    #[test]
    fn a_list_takes_the_programs_it_names_only_on_any_host() {
        let asked = parse_no_live_quads(Some(" C10E7D95D8266D2A , 43fc2af1f70920f1,c10e7d95d8266d2a,"));
        assert_eq!(asked, NoLiveQuads::Named(vec![B, A]));
        for amd in [false, true] {
            assert!(asked.takes(amd, A) && asked.takes(amd, B));
            assert!(!asked.takes(amd, A + 1));
        }
    }

    #[test]
    fn a_value_that_is_no_list_of_hashes_is_as_unset() {
        for bad in ["maybe", "c10e7d95", "c10e7d95d8266d2a,xyz", "c10e7d95d8266d2a;43fc2af1f70920f1", ",", "0,c10e7d95d8266d2a"] {
            assert_eq!(parse_no_live_quads(Some(bad)), NoLiveQuads::ByHost, "{bad:?}");
        }
    }

    #[test]
    fn hashes_may_be_written_with_0x() {
        let asked = parse_no_live_quads(Some("0xc10e7d95d8266d2a, 0X43FC2AF1F70920F1"));
        assert_eq!(asked, NoLiveQuads::Named(vec![B, A]));
        assert_eq!(parse_no_live_quads(Some("0XC10E7D95D8266D2A")), NoLiveQuads::Named(vec![A]));
        // Still 16 digits after the prefix.
        assert_eq!(parse_no_live_quads(Some("0xc10e7d95")), NoLiveQuads::ByHost);
        assert_eq!(parse_no_live_quads(Some("0x0c10e7d95d8266d2a")), NoLiveQuads::ByHost);
    }

    #[test]
    fn all_in_a_list_takes_every_program() {
        for all in ["all,c10e7d95d8266d2a", "c10e7d95d8266d2a, ALL", "yes,0x43fc2af1f70920f1", "all,xyz"] {
            let asked = parse_no_live_quads(Some(all));
            assert_eq!(asked, NoLiveQuads::All, "{all:?}");
            assert!(asked.takes(false, A) && asked.takes(true, B));
        }
    }

    #[test]
    fn the_entries_not_read_are_named_as_written() {
        let read = |value: &str| read_no_live_quads(Some(value)).1;
        assert_eq!(read("c10e7d95d8266d2a, XYZ ,c10e7d95"), ["XYZ", "c10e7d95"]);
        assert_eq!(read("all,Junk"), ["Junk"]);
        assert_eq!(read("0,c10e7d95d8266d2a"), ["0"]);
        // A word, a list of hashes or nothing leaves nothing unread.
        for read_all in ["", "0", "true", "all,c10e7d95d8266d2a", "0xc10e7d95d8266d2a,", ","] {
            assert!(read(read_all).is_empty(), "{read_all:?}");
        }
        assert!(read_no_live_quads(None).1.is_empty());
    }

    /// The cache's key holds the switch only where it takes a program, and one spelling of
    /// each choice: a host or run it changes nothing for keeps the translations it has, and
    /// one it changes something for is never served the other form's.
    #[test]
    fn the_cache_key_differs_exactly_where_the_translations_do() {
        let key = |value: Option<&str>, amd: bool| parse_no_live_quads(value).key(amd);
        // As before the switch: another vendor's host with it unset or off, an AMD host with it off.
        assert_eq!(key(None, false), None);
        assert_eq!(key(Some("0"), false), None);
        assert_eq!(key(Some("0"), true), None);
        // An AMD host's default is `all`, and is keyed as `all` asked for is.
        assert_eq!(key(None, true).as_deref(), Some("all"));
        assert_eq!(key(Some("ALL"), false), key(None, true));
        assert_eq!(key(Some("1"), true), key(None, true));
        assert_eq!(key(Some("yes"), false), key(None, true));
        assert_eq!(key(Some("all,c10e7d95d8266d2a"), false), key(None, true));
        // A list is keyed by its programs, however it is written.
        let list = key(Some("c10e7d95d8266d2a,43fc2af1f70920f1"), true);
        assert_eq!(list.as_deref(), Some("43fc2af1f70920f1,c10e7d95d8266d2a"));
        assert_eq!(key(Some(" 43FC2AF1F70920F1 ,c10e7d95d8266d2a, 43fc2af1f70920f1"), false), list);
        assert_eq!(key(Some("0x43fc2af1f70920f1,0XC10E7D95D8266D2A"), false), list);
        assert_ne!(list, key(Some("all"), true));
        assert_ne!(key(Some("c10e7d95d8266d2a"), true), list);
        // What is keyed takes programs, and what is not keyed takes none.
        for value in [None, Some("0"), Some("all"), Some("c10e7d95d8266d2a"), Some("junk")] {
            for amd in [false, true] {
                let asked = parse_no_live_quads(value);
                let takes_some = asked.takes(amd, A) || asked.takes(amd, B);
                assert_eq!(asked.key(amd).is_some(), takes_some, "{value:?} amd={amd}");
            }
        }
    }

    /// The default by vendor: AMD and Intel cards under Windows take every such program, any
    /// other card (NVIDIA: neither flag set) and every card under Wine take none.
    #[test]
    fn the_default_takes_programs_on_amd_and_intel_under_windows_only() {
        // (amd, intel, wine, taken)
        let hosts = [
            (false, false, false, false), // NVIDIA or unknown, Windows
            (false, false, true, false),  // NVIDIA or unknown, Wine
            (true, false, false, super::WINDOWS_AMD_DEFAULTS), // AMD, Windows
            (true, false, true, false),   // AMD, Wine
            (false, true, false, true),   // Intel, Windows
            (false, true, true, false),   // Intel, Wine
        ];
        for (amd, intel, wine, taken) in hosts {
            let host = live_quads_host_for(amd, intel, wine);
            assert_eq!(host, taken, "amd={amd} intel={intel} wine={wine}");
            let unset = parse_no_live_quads(None);
            assert_eq!(unset, NoLiveQuads::ByHost);
            assert_eq!(unset.takes(host, A), taken, "amd={amd} intel={intel} wine={wine}");
            assert_eq!(unset.key(host).as_deref(), taken.then_some("all"), "amd={amd} intel={intel} wine={wine}");
        }
    }

    /// An explicit value wins over the Intel default, as over the AMD one.
    #[test]
    fn an_explicit_value_wins_on_an_intel_host() {
        let intel = live_quads_host_for(false, true, false);
        assert!(intel);
        for off in ["0", "off", "none", "false", "no"] {
            let asked = parse_no_live_quads(Some(off));
            assert!(!asked.takes(intel, A), "{off:?}");
            assert_eq!(asked.key(intel), None, "{off:?}");
        }
        let named = parse_no_live_quads(Some("c10e7d95d8266d2a"));
        assert!(named.takes(intel, A) && !named.takes(intel, B));
        assert_eq!(named.key(intel).as_deref(), Some("c10e7d95d8266d2a"));
        assert_eq!(parse_no_live_quads(Some("all")).key(intel).as_deref(), Some("all"));
    }

    /// What the translation cache is keyed with on a host that is not Intel's does not depend
    /// on the Intel flag's existence: for every value, an NVIDIA host's and an AMD host's key
    /// input is what it was when only AMD was asked (`amd && !wine`), and an Intel host's
    /// default is keyed as an AMD host's is (`all`), so the two share translations.
    #[test]
    fn the_key_of_a_host_that_is_not_intel_is_unchanged() {
        let before = |amd: bool, wine: bool| super::WINDOWS_AMD_DEFAULTS && amd && !wine;
        let values =
            [None, Some("0"), Some("1"), Some("all"), Some("c10e7d95d8266d2a"), Some("junk"), Some("all,junk")];
        for value in values {
            let asked = parse_no_live_quads(value);
            for amd in [false, true] {
                for wine in [false, true] {
                    let now = live_quads_host_for(amd, false, wine);
                    assert_eq!(now, before(amd, wine), "amd={amd} wine={wine}");
                    assert_eq!(asked.key(now), asked.key(before(amd, wine)), "{value:?} amd={amd} wine={wine}");
                    for hash in [A, B] {
                        assert_eq!(
                            asked.takes(now, hash),
                            asked.takes(before(amd, wine), hash),
                            "{value:?} amd={amd} wine={wine}"
                        );
                    }
                }
            }
        }
        // NVIDIA, Windows, unset: no key input at all, as before the switch existed.
        assert_eq!(parse_no_live_quads(None).key(live_quads_host_for(false, false, false)), None);
        // Intel's default is keyed `all`, as AMD's is where it is on.
        assert_eq!(parse_no_live_quads(None).key(live_quads_host_for(false, true, false)).as_deref(), Some("all"));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::native::{ComputeIo, ResourceType, RootParam, RootType, StageIo, UsedResource};

    /// Stale thread-local `NEEDS` left by an earlier lowering on the same worker thread must be
    /// cleared before the un-seeded `emit_program` call in `emit_forms`, so they cannot
    /// contaminate `original_needs` or trigger spurious widening on the next shader.
    #[test]
    fn stale_thread_local_needs_do_not_contaminate_next_shader() {
        const S_ENDPGM: u32 = 0xBF81_0000;
        const VCC_LO: u32 = 106;
        const EXEC_LO: u32 = 126;
        let s_mov_b32 = |sdst: u32, ssrc: u32| 0xBE80_0000 | sdst << 16 | 0x03 << 8 | ssrc;
        let s_load_dwordx4 =
            |sdst: u32, sbase: u32| [0x3D << 26 | 0x02 << 18 | sdst << 6 | (sbase >> 1), 125 << 25];
        let v_cmp_eq_v0 = |k: u32| 0x7C00_0000 | 0xC2 << 17 | (128 + k);
        let s_and_saveexec_vcc = |sdst: u32| 0xBE80_0000 | sdst << 16 | 0x3C << 8 | VCC_LO;
        let s_or_exec = |s: u32| 0x8000_0000 | 0x10 << 23 | EXEC_LO << 16 | s << 8 | EXEC_LO;
        let s_cbranch_execz = |skip: u32| 0xBF80_0000 | 8 << 16 | skip;
        let buffer_store_dword = |vdata: u32, srsrc: u32, byte_off: u32| {
            [
                0x38 << 26 | 0x1C << 18 | (byte_off & 0xFFF),
                0x80 << 24 | ((srsrc >> 2) & 0x1F) << 16 | vdata << 8,
            ]
        };

        let make_cs = |words: &[u32]| {
            let native = NativeProgram {
                stage: HwStage::Cs,
                wave64: false,
                vgprs: 8,
                layout: vec![
                    RootParam {
                        root: RootType::Constants,
                        table_offset_dwords: 0,
                        sgprs: 4,
                        base_register: 0,
                        user_data: 0,
                        slot: 0,
                    },
                    RootParam {
                        root: RootType::Table,
                        table_offset_dwords: 0,
                        sgprs: 1,
                        base_register: 0,
                        user_data: 4,
                        slot: 1,
                    },
                ],
                used: vec![UsedResource {
                    kind: ResourceType::Uav,
                    root: RootType::Table,
                    table_offset_dwords: 0,
                    lower_bound: 0,
                    stride: 0,
                    dwords: 4,
                    user_data: 4,
                    slot: 1,
                }],
                io: StageIo::Cs(ComputeIo {
                    rsrc2: 5 << 1,
                    threads: [32, 1, 1],
                }),
                code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
            };
            let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
            let st = structure::structure(&p).expect("structure");
            let res = resource::track(&p, &native.layout, native.stage, Some(&st))
                .expect("resource::track");
            let io = io::raise(&p, &native).expect("io::raise");
            (native, p, st, io, res)
        };

        let c = Container {
            digest: [0; 16],
            version: (0, 0),
            size: 0,
            parts: Vec::new(),
            raw: &[],
        };

        // 1. A 1-wave compute shader with TWO per-lane skips:
        //    - Skip 1 (block `unrelated_skip`): does NOT touch the descriptor (only `v2 = 1`).
        //    - Skip 2: loads the descriptor `s[8:11]`, so ONLY Skip 2 needs widening (`WIDENED == 1`).
        //    Seeding stale thread-local `NEEDS` with `unrelated_skip` before `emit(...)` must NOT
        //    contaminate `original_needs` (which would widen both skips and yield `WIDENED == 2`).
        let mut two_skip_words = vec![s_mov_b32(5, 0x80)];
        two_skip_words.extend_from_slice(&s_load_dwordx4(8, 4));
        two_skip_words.extend([
            // Skip 1 (unrelated to descriptor): if (v0 == 1) v2 = 1
            v_cmp_eq_v0(1),
            s_and_saveexec_vcc(21),
            s_cbranch_execz(1),
            0x7E00_0000 | 2 << 17 | 0x01 << 9 | 129, // v_mov_b32 v2, 1
            s_or_exec(21),
            // Skip 2 (descriptor join): if (v0 == 0) reload s[8:11]
            v_cmp_eq_v0(0),
            s_and_saveexec_vcc(20),
            s_cbranch_execz(2),
        ]);
        two_skip_words.extend_from_slice(&s_load_dwordx4(8, 4));
        two_skip_words.push(s_or_exec(20));
        two_skip_words.extend_from_slice(&buffer_store_dword(0, 8, 4));
        two_skip_words.push(S_ENDPGM);

        let (native, p, st, io, res) = make_cs(&two_skip_words);
        let unrelated_skip = (0..p.blocks.len())
            .find(|&b| p.blocks[b].insts.iter().any(|i| i.name() == "v_mov_b32"))
            .expect("unrelated skip block");
        let desc_skip = (0..p.blocks.len())
            .find(|&b| b != 0 && p.blocks[b].insts.iter().any(|i| i.name() == "s_load_dwordx4"))
            .expect("descriptor skip block");
        assert_ne!(unrelated_skip, desc_skip);

        // Control: if stale `unrelated_skip` WERE present in `initial_needs`, `widen_seeded`
        // widens BOTH branches (`WIDENED == 2`).
        WIDENED.set(0);
        let _ = widen_seeded(
            &c,
            by_hash::hash(&c),
            &native,
            &p,
            &st,
            &io,
            &res,
            Err(ShaderError::Unsupported { offset: 0, what: lower::LANE_MASK }),
            &[unrelated_skip, desc_skip],
        )
        .expect("widen_seeded control");
        assert_eq!(
            WIDENED.get(),
            2,
            "control: contaminated needs should widen both skips"
        );

        // With `emit(...)`, stale thread-local `NEEDS` (`unrelated_skip` + out-of-bounds `9999`)
        // are cleared before `emit_program`, so only `desc_skip` is widened (`WIDENED == 1`).
        WIDENED.set(0);
        WIDEN_PASSES.set(0);
        lower::push_need_for_test(unrelated_skip);
        lower::push_need_for_test(9999);
        let _ = emit(&c, &native, &p, &st, &io, &res).expect("emit with stale NEEDS");
        assert_eq!(
            WIDENED.get(),
            1,
            "stale thread-local NEEDS must not contaminate original_needs and widen unrelated skip"
        );
        assert_eq!(WIDEN_PASSES.get(), 1);
        assert!(lower::take_needs().is_empty(), "NEEDS must be drained");

        // 2. Clean uniform-join shader after seeding stale NEEDS succeeds with zero widening.
        let mut ok_words = vec![s_mov_b32(5, 0x80)];
        ok_words.extend_from_slice(&s_load_dwordx4(8, 4));
        ok_words.extend([
            v_cmp_eq_v0(0),
            s_and_saveexec_vcc(20),
            s_cbranch_execz(6),
            0xBF00_0000 | 0x06 << 16 | 128 << 8,
            0xBF80_0000 | 4 << 16 | 2,
        ]);
        ok_words.extend_from_slice(&s_load_dwordx4(8, 4));
        ok_words.extend_from_slice(&buffer_store_dword(0, 8, 4));
        ok_words.push(s_or_exec(20));
        ok_words.push(S_ENDPGM);
        let (native, p, st, io, res) = make_cs(&ok_words);
        WIDENED.set(0);
        WIDEN_PASSES.set(0);
        lower::push_need_for_test(unrelated_skip);
        lower::push_need_for_test(9999);
        let _ = emit(&c, &native, &p, &st, &io, &res).expect("clean shader must emit");
        assert_eq!(WIDENED.get(), 0);
        assert_eq!(WIDEN_PASSES.get(), 0);
        assert!(lower::take_needs().is_empty());
    }

    /// A minimal translated program: what these decisions weigh is which result the program
    /// carries, not what it holds.
    fn host_shader() -> HostShader {
        HostShader {
            stage: HwStage::Cs,
            dxil: Vec::new(),
            user_data: Vec::new(),
            samplers: Vec::new(),
            static_samplers: Vec::new(),
            root_cbvs: Vec::new(),
            root_srvs: Vec::new(),
            root_uavs: Vec::new(),
            root_indexed_views: Vec::new(),
            half_views: Vec::new(),
            half_accesses: 0,
            lds_meetings: [0; 2],
            constant_reads: Vec::new(),
            slot_views: Vec::new(),
        }
    }

    /// What the lane-pair capture keeps: a refusal naming a descriptor read only as data
    /// ([`lower::ONLY_DATA`]) -- the one refusal [`emit_hashed`] retries with
    /// [`lower::with_measured_descriptors`] -- at the place it was refused at. Every other
    /// refusal names nothing that retry acts on, and a success refuses nothing, so neither
    /// is kept.
    #[test]
    fn lane_pair_capture_keeps_only_data_at_its_place() {
        let data_refused = Err(ShaderError::Unsupported {
            offset: 0x2F,
            what: lower::ONLY_DATA,
        });
        assert_eq!(
            lane_pair_data_refusal(&data_refused),
            Some((0x2F, lower::ONLY_DATA)),
            "the data refusal is kept, at the place it was refused at",
        );
        // Another refusal names nothing the retry acts on.
        let other_refused = Err(ShaderError::Unsupported {
            offset: 0x18,
            what: lower::MASK_ELSEWHERE,
        });
        assert_eq!(
            lane_pair_data_refusal(&other_refused),
            None,
            "a refusal naming anything else is not kept",
        );
        // A success refuses nothing.
        let done = Ok((host_shader(), Some(32)));
        assert_eq!(lane_pair_data_refusal(&done), None, "a success refuses nothing");
    }

    /// The final form's own refusal, for the [`settled`] tests.
    fn own_refusal() -> Result<HostShader, ShaderError> {
        Err(ShaderError::Unsupported {
            offset: 0x18,
            what: lower::MASK_ELSEWHERE,
        })
    }

    /// The final result with the lane-pair refusal preferred: the [`lower::ONLY_DATA`]
    /// refusal stands in for the final form's own refusal -- [`emit_hashed`] retries it
    /// alone, and `MEASURED` is set only there -- at the place the lane-pair form was
    /// refused at. Everything else stands as it is.
    #[test]
    fn settled_prefers_the_lane_pair_data_refusal() {
        let paired = Some((0x2F, lower::ONLY_DATA));
        // The retry acts on the lane-pair refusal, so it is the one that stands.
        assert_eq!(
            settled(own_refusal(), paired),
            Err(ShaderError::Unsupported {
                offset: 0x2F,
                what: lower::ONLY_DATA,
            }),
            "the lane-pair data refusal stands, at its own place",
        );
        // With no lane-pair refusal, the final form's own refusal stands as it is.
        assert_eq!(
            settled(own_refusal(), None),
            own_refusal(),
            "with nothing to prefer, the final form's refusal stands",
        );
        // A success is never stood in for.
        assert_eq!(settled(Ok(host_shader()), paired), Ok(host_shader()), "a success stands");
        // The retry acts on an `Unsupported` refusal alone: any other result stands as it is.
        assert_eq!(
            settled(
                Err(ShaderError::Isa {
                    offset: 0x4,
                    reason: "bad isa",
                }),
                paired,
            ),
            Err(ShaderError::Isa {
                offset: 0x4,
                reason: "bad isa",
            }),
        );
    }

    #[test]
    fn paired_or_fallback_refuses_unsafe_split_lds_on_wave32() {
        let mut paired_shader = host_shader();
        paired_shader.dxil = vec![1, 2, 3];
        let mut chosen_shader = host_shader();
        chosen_shader.dxil = vec![4, 5, 6];
        let hash = 0x1234;

        assert_eq!(
            paired_or_fallback(
                Ok(chosen_shader.clone()),
                Some(Ok((paired_shader.clone(), Some(32)))),
                hash,
                true,
            ),
            Ok(paired_shader),
        );
        assert_eq!(
            paired_or_fallback(
                Ok(chosen_shader.clone()),
                Some(Err(ShaderError::Unsupported {
                    offset: 0x2F,
                    what: lower::ONLY_DATA,
                })),
                hash,
                true,
            ),
            Err(ShaderError::Unsupported {
                offset: 0x2F,
                what: lower::ONLY_DATA,
            }),
        );
        let refused = paired_or_fallback(
            Ok(chosen_shader.clone()),
            Some(Err(ShaderError::Unsupported {
                offset: 0x10,
                what: "quad op",
            })),
            hash,
            true,
        );
        assert!(matches!(
            refused,
            Err(ShaderError::Unsupported { offset: 0, what })
                if what.contains("multiple returning LDS counter atomics")
                    && what.contains("quad op is not supported")
        ), "unexpected refusal: {refused:?}");
        let wrong_wave = paired_or_fallback(
            Ok(chosen_shader.clone()),
            Some(Ok((host_shader(), Some(64)))),
            hash,
            true,
        );
        assert!(matches!(
            wrong_wave,
            Err(ShaderError::Unsupported { offset: 0, what })
                if what.contains("paired form asks for 64-lane waves")
        ));
        let not_attempted = paired_or_fallback(Ok(chosen_shader.clone()), None, hash, true);
        assert!(matches!(
            not_attempted,
            Err(ShaderError::Unsupported { offset: 0, what })
                if what.contains("lane-pair translation was not attempted")
        ));
        assert_eq!(
            paired_or_fallback(Ok(chosen_shader.clone()), None, hash, false),
            Ok(chosen_shader.clone()),
        );
        assert_eq!(
            paired_or_fallback(
                Ok(chosen_shader.clone()),
                Some(Err(ShaderError::Unsupported {
                    offset: 0x10,
                    what: "quad op",
                })),
                hash,
                false,
            ),
            Ok(chosen_shader.clone()),
        );
        assert_eq!(
            paired_or_fallback(
                Ok(chosen_shader.clone()),
                Some(Ok((host_shader(), Some(64)))),
                hash,
                false,
            ),
            Ok(chosen_shader),
        );
    }

    #[test]
    fn emit_forms_preserves_only_data_refusal_for_measured_retry() {
        let paired = Some(Err(ShaderError::Unsupported {
            offset: 0x2F,
            what: lower::ONLY_DATA,
        }));
        assert_eq!(
            paired_or_refused(Ok(host_shader()), paired, 0x1234, true),
            Err(ShaderError::Unsupported {
                offset: 0x2F,
                what: lower::ONLY_DATA,
            }),
            "emit_forms must preserve the paired form data-only refusal for emit_hashed measured retry",
        );
    }

    #[test]
    fn emit_forms_keeps_wave64_fallback_when_lane_pair_data_is_refused() {
        let paired = Some(Err(ShaderError::Unsupported {
            offset: 0x2F,
            what: lower::ONLY_DATA,
        }));
        let result = paired_or_refused(Ok(host_shader()), paired, 0x1234, false);
        assert!(matches!(result, Ok(shader) if shader.stage == HwStage::Cs));
    }
}

#[cfg(test)]
mod widen_tests {
    use super::{HostShader, ShaderError};
    use crate::native::{
        ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo,
        UsedResource,
    };
    use crate::{io, ir, resource, structure};

    const S_ENDPGM: u32 = 0xBF81_0000;
    const S_BARRIER: u32 = 0xBF8A_0000;
    const VCC_LO: u32 = 106;
    const EXEC_LO: u32 = 126;

    /// SOP1 `s_mov_b32 sdst, src0`.
    const fn s_mov_b32(sdst: u32, src0: u32) -> u32 {
        0xBE80_0000 | sdst << 16 | 0x03 << 8 | src0
    }

    /// SMEM `s_load_dwordx4 s[dst:dst+3], s[base:base+1], 0`.
    const fn s_load_dwordx4(dst: u32, base: u32) -> [u32; 2] {
        [0x3D << 26 | 0x02 << 18 | dst << 6 | (base >> 1), 125 << 25]
    }

    /// The per-lane skip around a mask operation whose SCC ("some lane is left") is read after
    /// the join, as the compiler writes it: `v_cmp_eq_u32 vcc, 0, v0` (lane 0), `s_and_saveexec`
    /// into `s[20..]` (its SCC, no lane, is what the skip brings), `s_cbranch_execz` over the
    /// region, in the region `s_and` of VCC and EXEC into `s[22..]` (its SCC: some lane), then
    /// `s_cselect_b32 s23, 1, 0` after the join, EXEC restored, and `v0 = s23`. `barrier`: an
    /// `s_barrier` in the region after the `s_and`.
    fn scc_after_skip(wave64: bool, barrier: bool) -> Vec<u32> {
        let (saveexec, and, or) = if wave64 {
            (0x24, 0x0F, 0x11)
        } else {
            (0x3C, 0x0E, 0x10)
        };
        let mut body = vec![
            // v_cmp_eq_u32 vcc, 0, v0
            0x7C00_0000 | 0xC2 << 17 | 128,
            // s_and_saveexec s20, vcc
            0xBE80_0000 | 20 << 16 | saveexec << 8 | VCC_LO,
            // s_cbranch_execz over the region
            0xBF80_0000 | 8 << 16 | (1 + u32::from(barrier)),
            // s_and s22, vcc, exec
            0x8000_0000 | and << 23 | 22 << 16 | EXEC_LO << 8 | VCC_LO,
        ];
        if barrier {
            body.push(S_BARRIER);
        }
        body.extend([
            // s_cselect_b32 s23, 1, 0
            0x8000_0000 | 0x0A << 23 | 23 << 16 | 128 << 8 | 129,
            // s_or exec, exec, s20
            0x8000_0000 | or << 23 | EXEC_LO << 16 | 20 << 8 | EXEC_LO,
            // v_mov_b32 v0, s23
            0x7E00_0000 | 0x001 << 9 | 23,
        ]);
        body
    }

    /// A loop that shrinks EXEC on each backedge, with a barrier in its header or at its exit.
    fn scc_in_loop(wave64: bool, barrier_in_header: bool) -> Vec<u32> {
        let mov = if wave64 { 0x04 } else { 0x03 };
        let and = if wave64 { 0x0F } else { 0x0E };
        let inner = scc_after_skip(wave64, false);
        let mut body = vec![
            // Save the original EXEC in s[24..].
            0xBE80_0000 | 24 << 16 | mov << 8 | EXEC_LO,
        ];
        let header = body.len();
        if barrier_in_header {
            body.push(S_BARRIER);
        }
        // s_cbranch_execz to the exit, past the inner skip, the EXEC update and the backedge.
        body.push(0xBF88_0000 | (inner.len() as u32 + 3));
        body.extend(inner);
        body.extend([
            // v_cmp_eq_u32 vcc, 1, v0; s_and exec, vcc, exec
            0x7C00_0000 | 0xC2 << 17 | 129,
            0x8000_0000 | and << 23 | EXEC_LO << 16 | EXEC_LO << 8 | VCC_LO,
        ]);
        // s_branch back to the header.
        let backedge = header as i32 - (body.len() as i32 + 1);
        body.push(0xBF82_0000 | u32::from(backedge as u16));
        // Restore the original EXEC at reconvergence.
        body.push(0xBE80_0000 | EXEC_LO << 16 | mov << 8 | 24);
        if !barrier_in_header {
            body.push(S_BARRIER);
        }
        body
    }

    struct Built {
        native: NativeProgram,
        p: ir::Program,
        st: structure::Structured,
        res: resource::Resources,
        io: io::Io,
    }

    fn empty_container() -> crate::dxbc::Container<'static> {
        crate::dxbc::Container {
            digest: [0; 16],
            version: (0, 0),
            size: 0,
            parts: Vec::new(),
            raw: &[],
        }
    }

    fn build_fixture(body: &[u32], threads: u32, wave64: bool) -> Built {
        let mut words = vec![s_mov_b32(5, 0x80)];
        words.extend_from_slice(&s_load_dwordx4(8, 4));
        words.extend_from_slice(body);
        // buffer_store_dword v0, off, s[8:11], 0
        words.extend([0x38 << 26 | 0x1C << 18, 0x80 << 24 | (8 >> 2) << 16]);
        words.push(S_ENDPGM);
        let native = NativeProgram {
            stage: HwStage::Cs,
            wave64,
            vgprs: 8,
            layout: vec![
                RootParam {
                    root: RootType::Constants,
                    table_offset_dwords: 0,
                    sgprs: 4,
                    base_register: 0,
                    user_data: 0,
                    slot: 0,
                },
                RootParam {
                    root: RootType::Table,
                    table_offset_dwords: 0,
                    sgprs: 1,
                    base_register: 0,
                    user_data: 4,
                    slot: 1,
                },
            ],
            used: vec![UsedResource {
                kind: ResourceType::Uav,
                root: RootType::Table,
                table_offset_dwords: 0,
                lower_bound: 0,
                stride: 0,
                dwords: 4,
                user_data: 4,
                slot: 1,
            }],
            io: StageIo::Cs(ComputeIo {
                rsrc2: 5 << 1,
                threads: [threads, 1, 1],
            }),
            code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        };
        let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
        let st = structure::structure(&p).expect("structure");
        let res = resource::track(&p, &native.layout, native.stage, Some(&st))
            .expect("resource::track");
        let io = io::raise(&p, &native).expect("io::raise");
        Built { native, p, st, res, io }
    }

    fn validate_dxil(dxil: &[u8]) {
        static LOGGED: std::sync::Once = std::sync::Once::new();
        static VALIDATED: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let default = super::validator::Validator::default_path();
        match super::validator::Validator::load(default.as_deref()) {
            Ok(mut v) => {
                let mut copy = dxil.to_vec();
                v.validate(&mut copy).expect("DXIL validation failed");
                let count = VALIDATED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
                LOGGED.call_once(|| {
                    eprintln!("widen_tests: dxil.dll validator loaded and active (check #{count})");
                });
            }
            Err(err) => {
                assert!(
                    !(cfg!(windows) && default.is_some()),
                    "dxil.dll exists at {default:?} but Validator::load failed: {err}",
                );
            }
        }
    }

    fn with_host_wave32<T>(host_wave32: bool, f: impl FnOnce() -> T) -> T {
        struct Restore(Option<bool>);
        impl Drop for Restore {
            fn drop(&mut self) {
                super::lower::TEST_HOST_WAVE32.set(self.0);
            }
        }
        let _restore = Restore(super::lower::TEST_HOST_WAVE32.replace(Some(host_wave32)));
        f()
    }

    /// Translates `body` in a group of `threads` as [`super::emit`] does, its retries included.
    fn emitted(body: &[u32], threads: u32, wave64: bool) -> Result<HostShader, ShaderError> {
        let b = build_fixture(body, threads, wave64);
        let c = empty_container();
        super::WIDENED.set(0);
        let shader = super::emit(&c, &b.native, &b.p, &b.st, &b.io, &b.res)?;
        validate_dxil(&shader.dxil);
        Ok(shader)
    }

    /// Calls [`super::widen`] directly (`initial_wide = []`).
    fn widened(body: &[u32], threads: u32, wave64: bool) -> Result<HostShader, ShaderError> {
        let b = build_fixture(body, threads, wave64);
        let c = empty_container();
        super::WIDENED.set(0);
        let (shader, _) =
            super::widen(&c, super::by_hash::hash(&c), &b.native, &b.p, false, Some((&b.st, &b.io, &b.res)))?;
        validate_dxil(&shader.dxil);
        Ok(shader)
    }

    /// Derives the initial widening set the same way as `emit_forms`.
    fn initial_wide(c: &crate::dxbc::Container<'_>, b: &Built) -> Vec<usize> {
        super::lower::take_needs();
        let initial = super::emit_program(c, super::by_hash::hash(c), &b.native, &b.p, &b.st, &b.io, &b.res);
        assert!(
            matches!(
                &initial,
                Err(ShaderError::Unsupported { what, .. }) if *what == super::lower::LANE_MASK
            ),
            "expected LANE_MASK before seeded widen, got {:?}",
            initial.map(|_| "translated"),
        );
        let initial_needs = super::lower::take_needs();
        assert!(!initial_needs.is_empty(), "LANE_MASK produced no initial_needs");
        let initial_wide =
            super::lower::branches_around_of(&b.p, &b.st, &b.res, &initial_needs)
                .unwrap_or_default();
        assert!(!initial_wide.is_empty(), "no branches around initial_needs");
        initial_wide
    }

    /// Calls [`super::widen_with`] directly with a seeded branch set.
    fn widened_seeded(body: &[u32], threads: u32, wave64: bool) -> Result<HostShader, ShaderError> {
        let b = build_fixture(body, threads, wave64);
        let c = empty_container();
        let initial_wide = initial_wide(&c, &b);
        super::WIDENED.set(0);
        let seed: std::collections::HashSet<usize> = initial_wide.into_iter().collect();
        let (shader, _) = super::widen_loop(&c, super::by_hash::hash(&c), &b.native, &b.p, &b.io, None, None, seed)?;
        validate_dxil(&shader.dxil);
        Ok(shader)
    }

    type Translate = fn(&[u32], u32, bool) -> Result<HostShader, ShaderError>;

    const ENTRY_POINTS: [(&str, Translate); 3] =
        [("emit", emitted), ("widen", widened), ("widen_with", widened_seeded)];

    /// The test program is the case the retry is for: SCC of a mask operation
    /// ([`structure::Structured::scc_some`]) joined behind the per-lane skip.
    #[test]
    fn the_test_program_joins_an_scc_of_a_mask_operation() {
        let body = scc_after_skip(false, false);
        let p = {
            let mut words = vec![s_mov_b32(5, 0x80)];
            words.extend_from_slice(&s_load_dwordx4(8, 4));
            words.extend_from_slice(&body);
            words.push(S_ENDPGM);
            words.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<u8>>()
        };
        let p = ir::build(&p, false, 8).expect("ir::build");
        let st = structure::structure(&p).expect("structure");
        assert!(!st.scc_some.is_empty(), "no SCC of a mask operation in the test program");
    }

    /// In a group of one console wave the retry takes the skip wave-wide and the program
    /// translates, a barrier in the region or not (the whole group is the wave, which enters or
    /// does not).
    #[test]
    fn an_scc_join_in_a_group_of_one_wave_is_taken_wave_wide() {
        for host_wave32 in [false, true] {
            with_host_wave32(host_wave32, || {
                for (threads, wave64) in [(32, false), (64, true)] {
                    for barrier in [false, true] {
                        let body = scc_after_skip(wave64, barrier);
                        for (entry, translate) in ENTRY_POINTS {
                            let result = translate(&body, threads, wave64);
                            assert_eq!(
                                super::WIDENED.get(),
                                1,
                                "host_wave32 {host_wave32}, {entry}, {threads} threads, wave64 {wave64}, barrier {barrier}",
                            );
                            assert!(
                                result.is_ok(),
                                "host_wave32 {host_wave32}, {entry}, {threads} threads, wave64 {wave64}, barrier {barrier}: {:?}",
                                result.err(),
                            );
                        }
                    }
                }
            });
        }
    }

    /// In a group of several console waves without a barrier in the region each wave takes the
    /// skip on its own, as on the console: still taken wave-wide, as before.
    #[test]
    fn an_scc_join_in_a_group_of_several_waves_without_a_barrier_is_taken_wave_wide() {
        for host_wave32 in [false, true] {
            with_host_wave32(host_wave32, || {
                for (threads, wave64) in [(64, false), (128, false), (128, true)] {
                    if super::host_uses_wave32() && wave64 {
                        continue;
                    }
                    let body = scc_after_skip(wave64, false);
                    for (entry, translate) in ENTRY_POINTS {
                        let result = translate(&body, threads, wave64);
                        assert_eq!(
                            super::WIDENED.get(),
                            1,
                            "host_wave32 {host_wave32}, {entry}, {threads} threads, wave64 {wave64}",
                        );
                        assert!(
                            result.is_ok(),
                            "host_wave32 {host_wave32}, {entry}, {threads} threads, wave64 {wave64}: {:?}",
                            result.err(),
                        );
                    }
                }
            });
        }
    }

    /// A barrier after the join, outside the region, in a group of several console waves: every
    /// wave reaches it whichever way it went, so the skip is still taken wave-wide.
    #[test]
    fn an_scc_join_before_a_group_barrier_in_several_waves_is_taken_wave_wide() {
        for host_wave32 in [false, true] {
            with_host_wave32(host_wave32, || {
                for (threads, wave64) in [(64, false), (128, false), (128, true)] {
                    if super::host_uses_wave32() && wave64 {
                        continue;
                    }
                    let mut body = scc_after_skip(wave64, false);
                    body.push(S_BARRIER);
                    for (entry, translate) in ENTRY_POINTS {
                        let result = translate(&body, threads, wave64);
                        assert_eq!(
                            super::WIDENED.get(),
                            1,
                            "host_wave32 {host_wave32}, {entry}, {threads} threads, wave64 {wave64}",
                        );
                        assert!(
                            result.is_ok(),
                            "host_wave32 {host_wave32}, {entry}, {threads} threads, wave64 {wave64}: {:?}",
                            result.err(),
                        );
                    }
                }
            });
        }
    }

    /// With an `s_barrier` in the region, in a group of several console waves: a wave with no
    /// lane in the region would not reach the barrier the others wait at. Not taken wave-wide
    /// (both [`super::widen`] and seeded [`super::widen_with`] stop with
    /// [`super::BARRIER_IN_WIDE`]); the per-lane form cannot read the SCC either, so the program
    /// is refused, not translated into a group barrier only some waves reach.
    #[test]
    fn an_scc_join_around_a_group_barrier_in_several_waves_is_refused_not_widened() {
        for host_wave32 in [false, true] {
            with_host_wave32(host_wave32, || {
                for (threads, wave64) in [(64, false), (128, false), (128, true)] {
                    let body = scc_after_skip(wave64, true);
                    let r = emitted(&body, threads, wave64);
                    match r {
                        Err(ShaderError::Unsupported { .. }) => {}
                        other => panic!(
                            "host_wave32 {host_wave32}, emit, {threads} threads, wave64 {wave64}: {:?}",
                            other.map(|_| "translated"),
                        ),
                    }
                    assert_eq!(
                        super::WIDENED.get(),
                        0,
                        "host_wave32 {host_wave32}, emit widened {threads} threads, wave64 {wave64}",
                    );

                    if !super::host_uses_wave32() || !wave64 {
                        for (entry, translate) in ENTRY_POINTS.into_iter().skip(1) {
                            let result = translate(&body, threads, wave64);
                            assert_eq!(
                                super::WIDENED.get(),
                                0,
                                "host_wave32 {host_wave32}, {entry} widened {threads} threads, wave64 {wave64}",
                            );
                            match result {
                                Err(ShaderError::Unsupported { offset: 0, what })
                                    if what == super::BARRIER_IN_WIDE_WHAT => {}
                                other => panic!(
                                    "host_wave32 {host_wave32}, {entry}, {threads} threads, wave64 {wave64}: expected BARRIER_IN_WIDE, got {:?}",
                                    other.map(|_| "translated"),
                                ),
                            }
                        }
                    }
                }
            });
        }
    }

    #[test]
    fn a_group_barrier_in_a_widened_loop_header_is_refused_in_several_waves() {
        for host_wave32 in [false, true] {
            with_host_wave32(host_wave32, || {
                for (wave_threads, wave64) in [(32, false), (64, true)] {
                    if host_wave32 && wave64 {
                        continue;
                    }
                    let body = scc_in_loop(wave64, true);
                    let threads = wave_threads * 2;
                    let b = build_fixture(&body, threads, wave64);
                    let header = b
                        .p
                        .blocks
                        .iter()
                        .position(|block| block.insts.iter().any(|inst| inst.name() == "s_barrier"))
                        .expect("loop header barrier");
                    let wide: std::collections::HashSet<_> =
                        initial_wide(&empty_container(), &b).into_iter().collect();
                    assert!(wide.contains(&header), "the loop header must be widened");
                    assert!(
                        super::barrier_in_wide(&b.p, &b.st, &wide),
                        "the backedge makes the header barrier conditional",
                    );

                    for (entry, translate) in ENTRY_POINTS {
                        let result = translate(&body, threads, wave64);
                        assert_eq!(super::WIDENED.get(), 0, "{entry} widened a loop header barrier");
                        assert!(
                            matches!(
                                &result,
                                Err(ShaderError::Unsupported { offset, what })
                                    if entry == "emit"
                                        || (*offset == 0 && *what == super::BARRIER_IN_WIDE_WHAT)
                            ),
                            "{entry}: expected barrier refusal, got {:?}",
                            result.map(|_| "translated"),
                        );
                    }

                    let after_loop = scc_in_loop(wave64, false);
                    for (body, threads) in [(&body, wave_threads), (&after_loop, threads)] {
                        for (entry, translate) in ENTRY_POINTS {
                            let result = translate(body, threads, wave64);
                            assert!(super::WIDENED.get() >= 1, "{entry} never widened the loop");
                            assert!(
                                result.is_ok(),
                                "{entry}, host_wave32 {host_wave32}, {threads} threads, wave64 {wave64}: {:?}",
                                result.err(),
                            );
                        }
                    }
                }
            });
        }
    }

    #[test]
    fn barrier_in_wide_fails_closed_on_indirect_exit_and_out_of_range_wide_index() {
        let body = scc_in_loop(false, true);
        let mut b = build_fixture(&body, 64, false);
        let mut wide = std::collections::HashSet::new();
        // Out-of-range block id in `wide` must not panic.
        wide.insert(b.p.blocks.len() + 99);
        assert!(!super::barrier_in_wide(&b.p, &b.st, &wide));

        // Indirect exit in structured metadata must fail closed (true) when a barrier exists.
        if let Some(exit) = b.st.exits.first_mut() {
            *exit = structure::LaneExit::Indirect;
        }
        wide.clear();
        wide.insert(0);
        assert!(super::barrier_in_wide(&b.p, &b.st, &wide));
    }

    #[test]
    fn barrier_in_wide_catches_backedge_through_post_dominator() {
        // CFG shape from review: d (barrier) -> body/q, body -> q, q -> d or exit.
        // q post-dominates d so branch_regions excludes q from d's region, yet q can
        // branch back to d on the next iteration.
        let body = scc_in_loop(false, true);
        let base = build_fixture(&body, 64, false);
        let barrier_block = base
            .p
            .blocks
            .iter()
            .find(|blk| blk.insts.iter().any(|i| i.name() == "s_barrier"))
            .expect("barrier block")
            .clone();
        let plain_block = base
            .p
            .blocks
            .iter()
            .find(|blk| !blk.insts.iter().any(|i| i.name() == "s_barrier"))
            .expect("plain block")
            .clone();

        let p = ir::Program {
            blocks: vec![barrier_block, plain_block.clone(), plain_block.clone(), plain_block],
            wave64: false,
            vgprs: base.p.vgprs,
            inputs: base.p.inputs.clone(),
        };
        let when = base
            .st
            .exits
            .iter()
            .find_map(|e| match e {
                structure::LaneExit::Branch { when, .. } => Some(when.clone()),
                _ => None,
            })
            .expect("branch condition");
        let mut st = base.st.clone();
        st.exits = vec![
            structure::LaneExit::Branch { when: when.clone(), taken: 1, not_taken: 2 },
            structure::LaneExit::Jump(2),
            structure::LaneExit::Branch { when, taken: 0, not_taken: 3 },
            structure::LaneExit::End,
        ];
        // Verify q=2 is indeed excluded from d=0's branch region.
        let regions = super::lower::branch_regions(&st, true).expect("structured regions");
        let (_, region0) = regions.iter().find(|(b, _)| *b == 0).expect("region for d=0");
        assert!(!region0[2], "post-dominator q=2 must be outside d=0's region");

        let wide: std::collections::HashSet<usize> = [0].into_iter().collect();
        assert!(
            super::barrier_in_wide(&p, &st, &wide),
            "backedge through post-dominator q=2 back to barrier header d=0 must be refused",
        );

        // Negative control: without the backedge from q=2 to d=0, d=0 runs once unconditionally.
        st.exits[2] = structure::LaneExit::Jump(3);
        assert!(
            !super::barrier_in_wide(&p, &st, &wide),
            "acyclic post-dominator q=2 -> exit must not refuse widening",
        );
    }
}

/// `LARP_LOOP_REPORT`'s words, in a build with the `diagnostics` feature
/// (without it the report is always off): `cargo test -p larp-shader
/// --features diagnostics`.
#[cfg(all(test, feature = "diagnostics"))]
mod loop_report_tests {
    /// Set in the process [`child`] starts, to what that process expects
    /// [`super::loop_report`] to say: `on` or `off`.
    const EXPECT: &str = "TEST_LOOP_REPORT_EXPECT";

    /// Starts this test binary again for this test, with `LARP_LOOP_REPORT`
    /// set to `value` (the switch is read once per process, so each value is
    /// tried in a process of its own), and returns what it printed if it
    /// did not pass.
    fn child(value: &str, expect: &str) -> Result<(), String> {
        let out = std::process::Command::new(std::env::current_exe().expect("this test binary"))
            .args([
                "--exact",
                "emit::loop_report_tests::loop_report_reads_its_words",
                "--test-threads=1",
            ])
            .env(EXPECT, expect)
            .env("LARP_LOOP_REPORT", value)
            .output()
            .expect("the test binary started again");
        let said = format!(
            "{}{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        // One test run: a name that matches none passes with 0.
        if out.status.success() && said.contains("1 passed;") {
            Ok(())
        } else {
            Err(said)
        }
    }

    /// `off`, `false`, `no`, an empty value and a `0` with whitespace
    /// around it leave the report off, as `0` does; they were read as on,
    /// as any value but the exact text `0` was. `1` and `on` turn it on.
    #[test]
    fn loop_report_reads_its_words() {
        match std::env::var(EXPECT).as_deref() {
            Ok("on") => assert!(super::loop_report()),
            Ok("off") => assert!(!super::loop_report()),
            Ok(other) => panic!("{EXPECT} is {other:?}"),
            Err(_) => {
                for value in ["0", " 0 ", "off", "false", "no", ""] {
                    child(value, "off")
                        .unwrap_or_else(|said| panic!("{value:?} did not read as off:\n{said}"));
                }
                for value in ["1", "on"] {
                    child(value, "on")
                        .unwrap_or_else(|said| panic!("{value:?} did not read as on:\n{said}"));
                }
            }
        }
    }
}
