//! The console's ray-tracing structure builder (`XboxBvhBuilder.dll`) at its API boundary:
//! the title's calls into it, hooked at the title's imports (`apps/larp` places them), and
//! the two title functions every block of structure memory comes from and goes back through
//! (`xmem_alloc_wc_256_or_break`, `xmem_free_bvh`), detoured beside them. The DLL's prebuild,
//! build, rehydrate and copy are not called while the host has ray tracing: the prebuild is
//! answered with the host device's sizes, so every size the title holds for a structure and
//! its scratch is the host's, and the other three with host structures alone (`crate::rt`).
//! The title's structure memory is then the layer's buffers on the card: each block the title
//! asks for is a host buffer and its card address ([`structure_block`]), and a free of one
//! releases it ([`structure_freed`]); the title's own allocator over its arena's block runs
//! unchanged, over a card address. Of the DLL only its constructor, its destructor and
//! `Set64BitMortonCodes` run. Without host ray tracing the prebuild is the DLL's own and the two
//! memory functions run as they were: the title then sizes, allocates and calls as on the
//! console, and the calls make nothing. The imports and the two detours are placed together
//! or not at all (`apps/larp` `bvh_builder`); without them nothing builds the title's
//! structures, and the builder's own programs never run (`crate::pipeline`, `of_builder`).

#[cfg(feature = "diagnostics")]
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

/// Set once the four are in place (see [`hooked`]).
static HOOKED: AtomicBool = AtomicBool::new(false);

/// The DLL's `GetRaytracingAccelerationStructurePrebuildInfo`, as the title's import was bound.
static CONSOLE_PREBUILD: AtomicUsize = AtomicUsize::new(0);

/// Whether the calls are hooked: only then are host structures built.
pub(crate) fn hooked() -> bool {
    HOOKED.load(Ordering::Relaxed)
}

/// Reads a `T` of title memory at `at` (any title address); None if it is
/// not readable.
fn read<T: Copy + Default>(at: u64) -> Option<T> {
    if at == 0 {
        return None;
    }
    let mut v = T::default();
    // SAFETY: `v` is plain data of that many bytes.
    let bytes = unsafe { std::slice::from_raw_parts_mut((&raw mut v).cast::<u8>(), size_of::<T>()) };
    crate::host::read_into(at as *const u8, bytes).then_some(v)
}

/// Decodes the first two header dwords `(d0, d1)` of a packed index buffer from a
/// contiguous 8-byte little-endian slice; `None` on a short slice.
fn decode_packed_header(bytes: &[u8]) -> Option<(u32, u32)> {
    let b: &[u8; 8] = bytes.get(..8)?.try_into().ok()?;
    let d0 = u32::from_le_bytes([b[0], b[1], b[2], b[3]]);
    let d1 = u32::from_le_bytes([b[4], b[5], b[6], b[7]]);
    Some((d0, d1))
}

/// The bytes of an index buffer in the console's packed format (DXGI
/// format 53 in a geometry description), at `ib`, as the builder's
/// triangle loaders read it (`ReloadTriangles.ll`, `LoadTriangles.ll`): a
/// 12-byte header whose first dword's low 17 bits count 16-byte block
/// records after it, then a dword per triangle (the second header dword
/// counts them), then 16-bit indices, which a block record places at up
/// to 2 × 0x1FFFF bytes and a triangle's dword up to 254 bytes further.
/// The end is taken from the block records (all of them read); 0 if the
/// header cannot be read. The bytes are read from the system copy of a
/// piece's address.
pub(crate) fn packed_indices(ib: u64) -> u64 {
    // A piece's address is not memory: its system copy is read
    // (`crate::pieces`).
    let ib = crate::pieces::readable(ib, 12, crate::pieces::Reader::PackedIndices);
    let Some(header) = read::<[u8; 8]>(ib) else {
        return 0;
    };
    let Some((d0, d1)) = decode_packed_header(&header) else {
        return 0;
    };
    let blocks = u64::from(d0 & 0x1FFFF);
    let mut records = vec![0u8; (blocks * 16) as usize];
    if records.is_empty() || crate::host::read_into((ib + 12) as *const u8, &mut records) {
        packed_indices_len(d0, d1, &records)
    } else {
        // The records could not be read: the furthest placement falls back
        // to the format's maximum.
        packed_indices_len(d0, d1, &[])
    }
}

/// The header and block-record arithmetic of [`packed_indices`], pure: the
/// length of a packed index buffer with header dwords `d0`, `d1` and its
/// block records read (empty where they could not be read, in which case —
/// with blocks or triangle dwords present — the furthest placement is the
/// format's maximum, keeping the old bound `DECODE` reads within; with
/// neither there are no records and nothing is placed furthest).
fn packed_indices_len(d0: u32, d1: u32, records: &[u8]) -> u64 {
    let blocks = u64::from(d0 & 0x1FFFF);
    let triangles = 12 + 16 * blocks;
    let indices = triangles + 4 * u64::from(d1);
    let mut furthest = 0u64;
    for r in records.chunks_exact(16) {
        let x = u32::from_le_bytes([r[0], r[1], r[2], r[3]]);
        let y = u32::from_le_bytes([r[4], r[5], r[6], r[7]]);
        furthest = furthest.max(u64::from(((x << 2) & 0x1_0000) | (y & 0xFFFF)));
    }
    if records.is_empty() && (blocks > 0 || d1 > 0) {
        furthest = 0x1FFFF;
    }
    indices + 2 * furthest + 256 + 4
}

/// The address a view of a ray-tracing structure names, for a shader that takes it as
/// numbers (`draw.rs` `host_word`) or for the host structure mapped there (`crate::rt`): a
/// shader resource view of dimension
/// `D3D12_SRV_DIMENSION_RAYTRACING_ACCELERATION_STRUCTURE` (11), no resource, its `Location`
/// in the description's dwords 4 and 5. Only with the builder's calls hooked: without them no
/// structure is built, and a program is given 0.
pub(crate) fn structure_view(view: &crate::descriptor::View) -> Option<u64> {
    if !hooked() {
        return None;
    }
    let crate::descriptor::View::Shader(_, Some(d)) = view else {
        return None;
    };
    if d[1] != 11 {
        return None;
    }
    let at = u64::from(d[4]) | u64::from(d[5]) << 32;
    (at != 0).then_some(at)
}

/// Writes the 24-byte prebuild answer to the title's `info` out-parameter
/// when it gave one; a null `info` writes nothing. Used for both the host
/// answer and the zero sizes answered on the unbound path, so a caller
/// reading `info` always gets a definite answer instead of whatever bytes
/// were already in its output.
fn write_info(info: *mut u8, sizes: [u64; 3]) {
    if !info.is_null() {
        // SAFETY: the title's out-parameter, 24 bytes it gave for the answer.
        unsafe { info.cast::<[u64; 3]>().write_unaligned(sizes) };
    }
}

/// In place of `XboxBvhBuilder::GetRaytracingAccelerationStructurePrebuildInfo(inputs,
/// stream, info)`: `info` (result, scratch and update scratch sizes, 24 bytes) is the host's
/// answer for the D3D12 inputs at `inputs` (`crate::rt`), or without host ray tracing the
/// DLL's own.
pub extern "system" fn prebuild(this: usize, inputs: *const u8, stream: *const u8, info: *mut u8) {
    let _zone = larp_tracy::zone!("ray tracing: the title asks a structure's sizes");
    match crate::rt::prebuild(inputs as u64, stream as u64) {
        Some(sizes) => write_info(info, sizes),
        None => {
            // The DLL's function as the title's import was bound (recorded by
            // `now_hooked` when the hooks went in, after the imports were
            // written), called as the title calls it. A call that reaches
            // this hook with nothing bound — only possible in the window
            // between detour placement and `now_hooked`, or after a partial
            // install — must not transmute a null address into a function
            // pointer: there is no console answer to fall back to, so the
            // hook just returns (with zero sizes written below).
            let addr = CONSOLE_PREBUILD.load(Ordering::Acquire);
            if addr == 0 {
                // The ABI returns no status: answer zero sizes (see
                // write_info) instead of leaving the caller's bytes.
                write_info(info, [0; 3]);
                return;
            }
            // SAFETY: `addr` is the bound import address `now_hooked` stored.
            let console: extern "system" fn(usize, *const u8, *const u8, *mut u8) =
                unsafe { std::mem::transmute(addr) };
            console(this, inputs, stream, info);
        }
    }
}

/// In place of `XboxBvhBuilder::BuildRaytracingAccelerationStructureBatched2X(
/// list, count, descs)`: the host structures alone.
pub extern "system" fn build(_this: usize, list: usize, count: u32, descs: *const u8) {
    let _zone = larp_tracy::zone!("ray tracing: the title builds structures");
    crate::rt::built(list, count, descs);
}

/// In place of `XboxBvhBuilder::RehydrateRaytracingAccelerationStructureBatched2X(
/// list, count, descs, cpu addresses of the sources)`: the host structures alone. The DLL's
/// call is an HRESULT (E_INVALIDARG for a source that is not dehydrated); the host
/// build does not read the source, and answers S_OK.
pub extern "system" fn rehydrate(_this: usize, list: usize, count: u32, descs: *const u8, cpu: *const u64) -> i32 {
    let _zone = larp_tracy::zone!("ray tracing: the title rehydrates structures");
    crate::rt::rehydrated(list, count, descs, cpu);
    0
}

/// In place of `XboxBvhBuilder::CopyRaytracingAccelerationStructure(list, destination,
/// source, mode)` (the title compacts with it): the host structures alone (a compaction
/// compacts the host's).
pub extern "system" fn copy(_this: usize, list: usize, dest: u64, source: u64, mode: u32) {
    let _zone = larp_tracy::zone!("ray tracing: the title copies a structure");
    crate::rt::copied(list, dest, source, mode);
}

/// In place of `xmem_alloc_wc_256_or_break(size)`: a block of structure memory of `size`
/// bytes, a host buffer's card address (`crate::rt::block`); the title's own function (`title`)
/// makes it without host ray tracing, or where no buffer could be made.
pub fn structure_block(size: u64, title: impl FnOnce(u64) -> u64) -> u64 {
    crate::rt::block(size, title)
}

/// In place of `xmem_free_bvh(memory)`: the title gives back the structure memory at `at`
/// (`crate::rt::freed`). True: the title's own function is to run as well (a range its arena
/// handed out goes back to the arena; memory the layer did not make goes where the title sends
/// it).
pub fn structure_freed(at: u64) -> bool {
    crate::rt::freed(at)
}

/// The hooks are in place (`apps/larp` detoured the two memory functions, then wrote the
/// title's imports); `console_prebuild` is what the prebuild's import was bound to, called when
/// the host has no ray tracing. Before this, the detoured memory functions run as they were.
pub fn now_hooked(console_prebuild: usize) {
    CONSOLE_PREBUILD.store(console_prebuild, Ordering::Release);
    HOOKED.store(true, Ordering::Release);
    tracing::info!(
        "ray-tracing structure builder: the title's calls into it are hooked (prebuild, build, rehydrate, copy), \
         and its structure memory's two functions (a block, a free); the host answers them while it has ray tracing"
    );
}

/// The title's global that holds its ray-tracing structure arena (`g_mem_bvh_arena_q`, an
/// allocator object or null), in the image (0: not known for this build).
static ARENA: AtomicUsize = AtomicUsize::new(0);

/// The title's allocation-failure counts of structure memory (`g_mem_bvh_alloc_fail_count_q`,
/// two qwords), in the image (0: not known for this build).
static FAILURES: AtomicUsize = AtomicUsize::new(0);

/// The addresses of the title's `g_mem_bvh_arena_q` and `g_mem_bvh_alloc_fail_count_q`.
pub fn arena_at(global: usize, failures: Option<usize>) {
    ARENA.store(global, Ordering::Release);
    FAILURES.store(failures.unwrap_or(0), Ordering::Release);
}

/// Vtable byte offsets of the title's structure arena allocator:
/// size entry (`+0x48`, `(this, address) -> u64`) and owns entry (`+0xC0`, `(this, address) -> u8`).
const VTABLE_SIZE_SLOT: u64 = 0x48;
const VTABLE_OWNS_SLOT: u64 = 0xC0;
const VTABLE_SPAN_BYTES: usize = (VTABLE_OWNS_SLOT - VTABLE_SIZE_SLOT) as usize + size_of::<u64>();
const _: () = assert!(VTABLE_SPAN_BYTES == 0x80);

/// Contiguous slice of the arena allocator's vtable from `+0x48` through `+0xC8`,
/// read in one call to obtain both `size` and `owns` entries together.
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct RawArenaVtable {
    size_fn: u64,
    _between: [u64; 14],
    owns_fn: u64,
}

const _: () = assert!(size_of::<RawArenaVtable>() == VTABLE_SPAN_BYTES);
const _: () = assert!(std::mem::offset_of!(RawArenaVtable, size_fn) == 0);
const _: () = assert!(
    std::mem::offset_of!(RawArenaVtable, owns_fn) == (VTABLE_OWNS_SLOT - VTABLE_SIZE_SLOT) as usize
);

/// Decodes `(size_fn, owns_fn)` from a contiguous vtable slice starting at `vtable + 0x48`;
/// `None` if the slice is shorter than `VTABLE_SPAN_BYTES`.
#[cfg(test)]
fn decode_arena_vtable(bytes: &[u8]) -> Option<(u64, u64)> {
    if bytes.len() < VTABLE_SPAN_BYTES {
        return None;
    }
    let owns_off = (VTABLE_OWNS_SLOT - VTABLE_SIZE_SLOT) as usize;
    let size_fn = u64::from_le_bytes(bytes[0..8].try_into().ok()?);
    let owns_fn = u64::from_le_bytes(bytes[owns_off..owns_off + 8].try_into().ok()?);
    Some((size_fn, owns_fn))
}

/// Reads the arena object and both vtable entries (`+0x48` size, `+0xC0` owns) from the
/// title global at `global`; `None` when the global, arena, or vtable pointer is null/unreadable.
fn arena_vtable_at(global: u64) -> Option<(u64, u64, u64)> {
    let arena = read::<u64>(global).filter(|&a| a != 0)?;
    let vtable = read::<u64>(arena).filter(|&v| v != 0)?;
    let (size_fn, owns_fn) = match vtable.checked_add(VTABLE_SIZE_SLOT).and_then(read::<RawArenaVtable>) {
        Some(raw) => (raw.size_fn, raw.owns_fn),
        None => (
            vtable.checked_add(VTABLE_SIZE_SLOT).and_then(read::<u64>).unwrap_or(0),
            vtable.checked_add(VTABLE_OWNS_SLOT).and_then(read::<u64>).unwrap_or(0),
        ),
    };
    Some((arena, size_fn, owns_fn))
}

/// Queries whether `at` lies in the arena's block and, if so, the size handed out at `at`
/// (0 if in the block but not handed out), reading `global` and the arena vtable once.
fn arena_place_at(global: u64, at: u64) -> Option<u64> {
    let (arena, size_fn, owns_fn) = arena_vtable_at(global)?;
    if owns_fn == 0 {
        return None;
    }
    // SAFETY: the title's allocator's owns entry (+0xC0), called as `xmem_free_bvh` calls it.
    let owns: extern "system" fn(u64, u64) -> u8 = unsafe { std::mem::transmute(owns_fn as usize) };
    if owns(arena, at) == 0 {
        return None;
    }
    if size_fn == 0 {
        return Some(0);
    }
    // SAFETY: the title's allocator's size entry (+0x48), called as the title calls it.
    let size: extern "system" fn(u64, u64) -> u64 = unsafe { std::mem::transmute(size_fn as usize) };
    Some(size(arena, at))
}

/// Whether `at` lies in the title's structure arena's block, and if so the size of the range
/// the arena handed out at `at` (on its 256 bytes, or 0 for an address in the arena's block
/// that it did not hand out); `None` when `at` is outside the arena or without an arena.
/// Takes a lock of the title's: call with no lock of the layer held.
pub(crate) fn arena_place(at: u64) -> Option<u64> {
    arena_place_at(ARENA.load(Ordering::Acquire) as u64, at)
}

/// Decodes the two contiguous allocation-failure qwords into their maximum; `None` on a short slice.
#[cfg(any(feature = "diagnostics", test))]
fn decode_alloc_failures(bytes: &[u8]) -> Option<u64> {
    let b: &[u8; 16] = bytes.get(..16)?.try_into().ok()?;
    let a = u64::from_le_bytes(b[0..8].try_into().ok()?);
    let c = u64::from_le_bytes(b[8..16].try_into().ok()?);
    Some(a.max(c))
}

/// The title's count of failed allocations of structure memory since its start (the larger of
/// its two qwords: `rt_scene_render_update` copies the one into the other at each update and
/// the allocators add to one); `None` where not known for this build.
#[cfg(feature = "diagnostics")]
pub(crate) fn alloc_failures() -> Option<u64> {
    let at = FAILURES.load(Ordering::Acquire) as u64;
    if at == 0 {
        return None;
    }
    decode_alloc_failures(&read::<[u8; 16]>(at)?)
}

/// Binds since the last report of each program that walks structures ([`walker_bound`]).
#[cfg(feature = "diagnostics")]
static WALKS: Mutex<Vec<(String, u64)>> = Mutex::new(Vec::new());

/// A compute program that reads title memory by address, or traces a host structure, is bound for a dispatch (diagnostics): one of the title's programs with a node
/// test, the only ones that do either (64 of them; [`WALKERS`] names the 13 read so far).
/// Counted by program for the report.
#[cfg(feature = "diagnostics")]
pub(crate) fn walker_bound(hash: &str) {
    let mut w = WALKS.lock().unwrap_or_else(|e| e.into_inner());
    match w.iter_mut().find(|e| e.0 == hash) {
        Some(e) => e.1 += 1,
        None => w.push((hash.to_owned(), 1)),
    }
}

/// The frame line (diagnostics).
#[cfg(feature = "diagnostics")]
pub(crate) fn report(frames: f64) {
    let mut walks = std::mem::take(&mut *WALKS.lock().unwrap_or_else(|e| e.into_inner()));
    if !walks.is_empty() {
        walks.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        let text: Vec<String> = walks
            .iter()
            .map(|(hash, n)| {
                let name = WALKERS.iter().find(|w| w.0 == hash).map_or("", |w| w.1);
                format!("{hash} {name} {:.2}", *n as f64 / frames)
            })
            .collect();
        tracing::debug!(
            "  programs that walk structures, binds for a dispatch per frame ({} programs): {}",
            walks.len(),
            text.join(", ")
        );
    }
    crate::memory::report(frames);
}

/// The title's programs that walk structures (`image_bvh*`): larp hash,
/// name.
#[cfg(feature = "diagnostics")]
const WALKERS: [(&str, &str); 13] = [
    ("0873f80dd84a3c5c", "RaytraceShadows_Mixed"),
    ("17829ac71aab4e8d", "RTDistantShadowTraceTemporalUpsample4X32_Tiled"),
    ("32ed072b9f845048", "LaserLightShadowRaytracing"),
    ("3592426e3e9142d8", "Primary_GatherVBuffer_WithFar"),
    ("36f04a4ed0ad1d9b", "GatherAlphaVBuffer_WithFar"),
    ("559d9f0184e15fe3", "TraceShadowRays_Checkerboard"),
    ("6d7fe7745ab9c6d8", "RaytraceVBuffer_RayBinning_ShaderBinning_Mixed_WithFar"),
    ("a1b20bc47e3c9597", "RTDistantShadowTrace32_Tiled"),
    ("afeea48bbb9913ad", "RTDistantShadowTraceLeakPlugTemporalUpsample4X32_Tiled"),
    ("b58eb3ca6ee46427", "IrradianceCache_GatherVBuffer_WithFar"),
    ("e8c962358d862e3f", "RTDistantShadowTraceLeakPlug32_Tiled"),
    ("f22a76fcb967ee59", "ScreenProbes_TraceRays_RayBinning_BVH_Mixed_ShaderBinning_WithFar"),
    ("f607780aa8e502d0", "IrradianceCache_ShadowTrace_WithFar"),
];

/// In the timing run (`LARP_GPU_TIMING`): the card's time of each program that walks
/// structures (diagnostics). `by`: the commands' time by what they ran (`copystat.rs`): count,
/// microseconds, the longest.
#[cfg(feature = "diagnostics")]
pub(crate) fn timing_line(by: &[(String, (u64, u64, u64))], frames: f64) {
    let hash_of = |what: &str| -> Option<String> {
        let at = what.find("[compute ")? + "[compute ".len();
        Some(what[at..].chars().take(16).collect())
    };
    let ms = |us: u64| us as f64 / 1e3 / frames;
    let mut walks: Vec<(&'static str, u64, u64, u64)> = Vec::new();
    for (what, (n, us, longest)) in by {
        let Some(hash) = hash_of(what) else { continue };
        if let Some((_, name)) = WALKERS.iter().find(|(h, _)| *h == hash) {
            match walks.iter_mut().find(|w| w.0 == *name) {
                Some(w) => (w.1, w.2, w.3) = (w.1 + n, w.2 + us, w.3.max(*longest)),
                None => walks.push((name, *n, *us, *longest)),
            }
        }
    }
    walks.sort_by_key(|w| std::cmp::Reverse(w.2));
    let walk_text: Vec<String> = walks
        .iter()
        .map(|(name, n, us, longest)| {
            format!("{name} {:.2} ms in {:.1} (longest {:.2} ms)", ms(*us), *n as f64 / frames, *longest as f64 / 1e3)
        })
        .collect();
    tracing::debug!(
        "  the card's time (timing run), ray tracing: the programs that walk structures {:.1} ms a frame: {}",
        ms(walks.iter().map(|w| w.2).sum()),
        if walk_text.is_empty() { "none".to_owned() } else { walk_text.join(", ") },
    );
}

#[cfg(test)]
mod tests {
    use super::{
        VTABLE_OWNS_SLOT, VTABLE_SIZE_SLOT, VTABLE_SPAN_BYTES, arena_place_at, arena_vtable_at,
        decode_alloc_failures, decode_arena_vtable, decode_packed_header, packed_indices_len, write_info,
    };

    /// A 16-byte block record: `x` and `y` as the loaders read them.
    fn record(x: u32, y: u32) -> [u8; 16] {
        let mut r = [0u8; 16];
        r[0..4].copy_from_slice(&x.to_le_bytes());
        r[4..8].copy_from_slice(&y.to_le_bytes());
        r
    }

    /// A packed index buffer the old 4096-record cap handled correctly: every
    /// record is inside the scanned window, so the length is unchanged by the
    /// full scan.
    #[test]
    fn packed_indices_len_preserved_within_old_cap() {
        let blocks = 100u32;
        let d1 = 50u32;
        let mut records = Vec::new();
        for i in 0..blocks {
            // Record 30 places its indices furthest, inside the old window.
            records.extend_from_slice(&record(0, if i == 30 { 0x1234 } else { 0 }));
        }
        // 12 header + 16*blocks triangles + 4*d1 indices + 2*furthest + 256 + 4.
        let expected = 12 + 16 * u64::from(blocks) + 4 * u64::from(d1) + 2 * 0x1234 + 256 + 4;
        assert_eq!(packed_indices_len(blocks, d1, &records), expected);
    }

    /// A packed index buffer larger than the old cap: the furthest placement
    /// sits in record 4500, past the first 4096 records the old scan read.
    /// Pre-fix the capped scan missed it and returned 120272, under-sizing the
    /// host copy; post-fix the full scan returns 251342.
    #[test]
    fn packed_indices_len_scans_past_4096_records() {
        let blocks = 5000u32;
        let d1 = 10000u32;
        let mut records = Vec::new();
        for i in 0..blocks {
            records.extend_from_slice(&record(0, if i == 4500 { 0xFFFF } else { 0 }));
        }
        let expected = 12 + 16 * u64::from(blocks) + 4 * u64::from(d1) + 2 * 0xFFFF + 256 + 4;
        assert_eq!(expected, 251342);
        assert_eq!(packed_indices_len(blocks, d1, &records), expected);
    }

    #[test]
    fn write_info_zeroes_all_three_words_on_the_unbound_path() {
        // The addr == 0 fallback answers zero sizes: a non-null info buffer
        // pre-filled with garbage must come back all-zero in every word.
        let mut buf = [0xFFu8; 24];
        write_info(buf.as_mut_ptr(), [0; 3]);
        assert_eq!(buf, [0u8; 24]);
    }

    #[test]
    fn prebuild_with_nothing_bound_zeroes_info() {
        // No host ray tracing in the test environment, so rt::prebuild
        // answers None and nothing was ever bound (CONSOLE_PREBUILD is 0):
        // the hook must zero the caller's 24-byte out-parameter instead of
        // transmuting a null address, and accept a null out-parameter.
        let mut buf = [0xAAu8; 24];
        super::prebuild(0, std::ptr::null(), std::ptr::null(), buf.as_mut_ptr());
        assert_eq!(buf, [0u8; 24]);
        super::prebuild(0, std::ptr::null(), std::ptr::null(), std::ptr::null_mut());
    }

    #[test]
    fn write_info_writes_sizes_and_tolerates_null() {
        let mut buf = [0u8; 24];
        write_info(buf.as_mut_ptr(), [7, 8, 9]);
        // SAFETY: buf is a live 24-byte buffer.
        let words = unsafe { buf.as_ptr().cast::<[u64; 3]>().read_unaligned() };
        assert_eq!(words, [7, 8, 9]);
        // Null info (the title gave no out-parameter) writes nothing.
        write_info(std::ptr::null_mut(), [0; 3]);
        write_info(std::ptr::null_mut(), [7, 8, 9]);
    }

    /// An empty buffer (no blocks and no triangle dwords): no records exist
    /// to read, so nothing is placed furthest. Before the fix the
    /// read-failed maximum sized ~256 KiB of nothing here; blocks (or
    /// triangle dwords) whose records could not be read still fall back to
    /// that maximum.
    #[test]
    fn packed_indices_len_of_an_empty_buffer_places_nothing_furthest() {
        assert_eq!(packed_indices_len(0, 0, &[]), 12 + 256 + 4);
        let expected = 12 + 16 + 2 * 0x1FFFF + 256 + 4;
        assert_eq!(packed_indices_len(1, 0, &[]), expected);
        // No blocks but triangle dwords present: `DECODE` would read a
        // block record past the shorter copy, so keep the old bound.
        let expected = 12 + 4 * 5 + 2 * 0x1FFFF + 256 + 4;
        assert_eq!(packed_indices_len(0, 5, &[]), expected);
    }

    #[test]
    fn decode_packed_header_matches_individual_dword_reads_and_rejects_short_slices() {
        let mut raw = [0u8; 12];
        raw[0..4].copy_from_slice(&0x1234_5678u32.to_le_bytes());
        raw[4..8].copy_from_slice(&0x9ABC_DEF0u32.to_le_bytes());
        raw[8..12].copy_from_slice(&0xDEAD_BEEFu32.to_le_bytes());

        // Independent legacy individual-field reads at +0 and +4.
        let legacy_d0 = u32::from_le_bytes(raw[0..4].try_into().unwrap());
        let legacy_d1 = u32::from_le_bytes(raw[4..8].try_into().unwrap());
        assert_eq!(decode_packed_header(&raw), Some((legacy_d0, legacy_d1)));
        assert_eq!(decode_packed_header(&raw[..8]), Some((0x1234_5678, 0x9ABC_DEF0)));

        for short in 0..8 {
            assert_eq!(decode_packed_header(&raw[..short]), None, "short len {short} must fail");
        }
    }

    #[test]
    fn decode_alloc_failures_matches_two_qword_reads_and_rejects_short_slices() {
        let mut raw = [0u8; 16];
        raw[0..8].copy_from_slice(&42u64.to_le_bytes());
        raw[8..16].copy_from_slice(&99u64.to_le_bytes());
        assert_eq!(decode_alloc_failures(&raw), Some(99));

        raw[0..8].copy_from_slice(&u64::MAX.to_le_bytes());
        raw[8..16].copy_from_slice(&1u64.to_le_bytes());
        assert_eq!(decode_alloc_failures(&raw), Some(u64::MAX));

        for short in 0..16 {
            assert_eq!(decode_alloc_failures(&raw[..short]), None, "short len {short} must fail");
        }
    }

    #[test]
    fn decode_arena_vtable_extracts_size_and_owns_slots_and_rejects_short_slices() {
        let mut vtable = [0u8; 0xD0];
        let size_addr = 0x0000_7FF6_1122_3344u64;
        let owns_addr = 0x0000_7FF6_5566_7788u64;
        let decoy = 0xDEAD_BEEF_CAFE_BABEu64;
        for off in (0..vtable.len()).step_by(8) {
            vtable[off..off + 8].copy_from_slice(&decoy.to_le_bytes());
        }
        vtable[VTABLE_SIZE_SLOT as usize..VTABLE_SIZE_SLOT as usize + 8].copy_from_slice(&size_addr.to_le_bytes());
        vtable[VTABLE_OWNS_SLOT as usize..VTABLE_OWNS_SLOT as usize + 8].copy_from_slice(&owns_addr.to_le_bytes());

        let slice = &vtable[VTABLE_SIZE_SLOT as usize..];
        assert_eq!(decode_arena_vtable(slice), Some((size_addr, owns_addr)));
        assert_eq!(decode_arena_vtable(&slice[..VTABLE_SPAN_BYTES]), Some((size_addr, owns_addr)));

        for short in [0, 8, VTABLE_SPAN_BYTES - 8, VTABLE_SPAN_BYTES - 1] {
            assert_eq!(decode_arena_vtable(&slice[..short]), None, "short vtable slice {short} must fail");
        }
    }

    #[test]
    fn arena_place_at_reads_vtable_once_and_matches_in_arena_plus_handed_out_contract() {
        #[repr(C)]
        struct FakeArena {
            vtable: *const [u64; 32],
            owned_base: u64,
            owned_end: u64,
            handed_size: u64,
            size_calls: std::sync::atomic::AtomicU32,
        }

        extern "system" fn fake_owns(this: u64, at: u64) -> u8 {
            // SAFETY: test-owned `FakeArena` passed as `this`.
            let arena = unsafe { &*(this as *const FakeArena) };
            u8::from(at >= arena.owned_base && at < arena.owned_end)
        }

        extern "system" fn fake_size(this: u64, _at: u64) -> u64 {
            // SAFETY: test-owned `FakeArena` passed as `this`.
            let arena = unsafe { &*(this as *const FakeArena) };
            arena.size_calls.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            arena.handed_size
        }

        let mut vtable = [0u64; 32];
        vtable[(VTABLE_SIZE_SLOT / 8) as usize] = fake_size as *const () as usize as u64;
        vtable[(VTABLE_OWNS_SLOT / 8) as usize] = fake_owns as *const () as usize as u64;

        let arena = FakeArena {
            vtable: &raw const vtable,
            owned_base: 0x1000_0000,
            owned_end: 0x2000_0000,
            handed_size: 4096,
            size_calls: std::sync::atomic::AtomicU32::new(0),
        };
        let global: u64 = &raw const arena as usize as u64;
        let global_addr = &raw const global as usize as u64;

        // Batched vtable read extracts exact arena pointer and both function pointers.
        assert_eq!(
            arena_vtable_at(global_addr),
            Some((global, fake_size as *const () as usize as u64, fake_owns as *const () as usize as u64))
        );

        // Outside arena -> None, and size_fn is never called.
        assert_eq!(arena_place_at(global_addr, 0x3000_0000), None);
        assert_eq!(arena.size_calls.load(std::sync::atomic::Ordering::Relaxed), 0);

        // Inside arena -> Some(handed_size).
        assert_eq!(arena_place_at(global_addr, 0x1000_0100), Some(4096));
        assert_eq!(arena.size_calls.load(std::sync::atomic::Ordering::Relaxed), 1);

        // Null size_fn while owns_fn returns true -> Some(0), preserving `in_arena && handed == 0`.
        let mut vtable_no_size = vtable;
        vtable_no_size[(VTABLE_SIZE_SLOT / 8) as usize] = 0;
        let arena_no_size = FakeArena {
            vtable: &raw const vtable_no_size,
            owned_base: 0x1000_0000,
            owned_end: 0x2000_0000,
            handed_size: 4096,
            size_calls: std::sync::atomic::AtomicU32::new(0),
        };
        let g_no_size: u64 = &raw const arena_no_size as usize as u64;
        assert_eq!(arena_place_at(&raw const g_no_size as usize as u64, 0x1000_0100), Some(0));

        // Null owns_fn -> None.
        let mut vtable_no_owns = vtable;
        vtable_no_owns[(VTABLE_OWNS_SLOT / 8) as usize] = 0;
        let arena_no_owns = FakeArena {
            vtable: &raw const vtable_no_owns,
            owned_base: 0x1000_0000,
            owned_end: 0x2000_0000,
            handed_size: 4096,
            size_calls: std::sync::atomic::AtomicU32::new(0),
        };
        let g_no_owns: u64 = &raw const arena_no_owns as usize as u64;
        assert_eq!(arena_place_at(&raw const g_no_owns as usize as u64, 0x1000_0100), None);

        // Null global or null arena pointer -> None.
        let null_arena: u64 = 0;
        assert_eq!(arena_place_at(0, 0x1000_0100), None);
        assert_eq!(arena_place_at(&raw const null_arena as usize as u64, 0x1000_0100), None);
    }
}
