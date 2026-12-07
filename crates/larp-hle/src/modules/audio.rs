//! The console's audio hardware (`AcpHal.dll`):
//!
//! * the APU heap: host memory with 32-bit device addresses;
//! * SHAPE context arrays allocated from it;
//! * the audio coprocessor's command and message queues, where every
//!   command completes at once and is acknowledged as the hardware would;
//! * the XMA decoder: enabled XMA contexts are decoded on a thread of ours
//!   into their output rings, like the hardware does.
//!
//! SHAPE's other units (rate conversion, EQ, filters, mixing through
//! flowgraphs) are not emulated, so voices that need them stay silent.
//! Mixed audio leaves through the host's WASAPI, which titles and
//! middleware reach through COM like on PC. fmod's console build sets up
//! the coprocessor inside `System_Create` and waits there for its first
//! command to be acknowledged; the title uses only XMA contexts.
#![allow(non_snake_case)]
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::alloc::Layout;
use std::collections::{BTreeMap, VecDeque};
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering};
use std::sync::{Mutex, MutexGuard, OnceLock, RwLock, RwLockReadGuard};
use std::time::Instant;

use super::xasync::{E_INVALIDARG, E_NOTIMPL};
use super::xgameruntime::{HRESULT, S_OK};
use crate::{HleModule, hle_export};

/// Measures how long `Sleep(1)` takes in diagnostics builds (1 ms vs 15.6 ms).
#[cfg(feature = "diagnostics")]
pub fn timing_probe() {
    if !tracing::enabled!(tracing::Level::TRACE) {
        return;
    }
    let _ = std::thread::Builder::new().name("larp timing probe".into()).spawn(|| {
        loop {
            std::thread::sleep(std::time::Duration::from_secs(1));
            let at = Instant::now();
            // SAFETY: plain wait.
            unsafe { windows_sys::Win32::System::Threading::Sleep(1) };
            let ms = at.elapsed().as_secs_f32() * 1000.0;
            tracing::trace!(ms, "Sleep(1): took");
        }
    });
}

const E_OUTOFMEMORY: HRESULT = 0x8007_000E_u32 as i32;
const ACP_E_ALREADY_ALLOCATED: HRESULT = 0x8AC8_0001_u32 as i32;
const ACP_E_NOT_ALLOCATED: HRESULT = 0x8AC8_0002_u32 as i32;
const ACP_E_NOT_CONNECTED: HRESULT = 0x8AC8_000A_u32 as i32;

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

// The APU heap.

struct Block {
    size: usize,
    apu: u32,
    layout: Layout,
    /// From the non-cached heap (`APU_ALLOC_NONCACHED`).
    non_cached: bool,
    /// Held in the process's working set (`LARP_AUDIO_LOCK`).
    locked: bool,
}

struct Heap {
    /// By host address.
    blocks: BTreeMap<usize, Block>,
    /// Host address by device address.
    by_apu: BTreeMap<u32, usize>,
    /// Free device address ranges, start to end, merged with neighbours.
    free: BTreeMap<u32, u32>,
    /// Set by `ApuCreateHeap` or the first allocation: the heap exists.
    created: bool,
    /// The cached and non-cached sizes `ApuCreateHeap` was given (or the
    /// 64 MiB / 1 MiB defaults for a heap made by the first allocation).
    sizes: [u32; 2],
}

static HEAP: Mutex<Heap> = Mutex::new(Heap {
    blocks: BTreeMap::new(),
    by_apu: BTreeMap::new(),
    free: BTreeMap::new(),
    created: false,
    sizes: [0; 2],
});

/// Device addresses start above 0, which means "none" to titles.
const APU_BASE: u32 = 0x0001_0000;

impl Heap {
    /// First fit in the free ranges.
    fn take(&mut self, size: u32, align: u32) -> Option<u32> {
        if self.free.is_empty() && !self.created {
            self.free.insert(APU_BASE, u32::MAX);
            self.sizes = [64 << 20, 1 << 20];
        }
        self.created = true;
        let (start, end, apu) = self.free.iter().find_map(|(&start, &end)| {
            let apu = start.checked_next_multiple_of(align)?;
            (apu.checked_add(size)? <= end).then_some((start, end, apu))
        })?;
        self.free.remove(&start);
        if start < apu {
            self.free.insert(start, apu);
        }
        if apu + size < end {
            self.free.insert(apu + size, end);
        }
        Some(apu)
    }

    fn give_back(&mut self, mut start: u32, mut end: u32) {
        if let Some((&before, &before_end)) = self.free.range(..start).next_back()
            && before_end == start
        {
            self.free.remove(&before);
            start = before;
        }
        if let Some(after_end) = self.free.remove(&end) {
            end = after_end;
        }
        self.free.insert(start, end);
    }
}

/// Why the APU heap could not give a block.
#[derive(Debug)]
enum HeapRefusal {
    /// No free device-address range fits the request.
    NoDeviceRange { size: usize, align: usize },
    /// The host allocator returned null for the block.
    HostAllocator { len_bytes: usize },
}

impl HeapRefusal {
    /// Reports the refusal. Called with no lock held: a host refusal is
    /// written to `crashes.log`, so its cause is on record if the title fails
    /// after it.
    fn report(&self) {
        match *self {
            Self::NoDeviceRange { size, align } => tracing::warn!(
                size,
                align,
                "no free APU device-address range fits the request"
            ),
            Self::HostAllocator { len_bytes } => tracing::warn!(
                len_bytes,
                "host allocator refused APU heap allocation"
            ),
        }
    }
}

/// Zeroed host memory and its device address.
fn heap_alloc(size: usize, align: usize, non_cached: bool) -> Result<(*mut u8, u32), HeapRefusal> {
    let mut heap = lock(&HEAP);
    let fit = Layout::from_size_align(size.max(1), align.max(16))
        .ok()
        .and_then(|layout| {
            let apu = heap.take(u32::try_from(layout.size()).ok()?, align as u32)?;
            Some((layout, apu))
        });
    let Some((layout, apu)) = fit else {
        return Err(HeapRefusal::NoDeviceRange { size, align });
    };
    // SAFETY: non-zero size.
    let ptr = unsafe { std::alloc::alloc_zeroed(layout) };
    if ptr.is_null() {
        heap.give_back(apu, apu + layout.size() as u32);
        return Err(HeapRefusal::HostAllocator {
            len_bytes: layout.size(),
        });
    }
    let locked = lock_audio_pages(ptr, layout.size());
    heap.blocks
        .insert(ptr as usize, Block { size, apu, layout, non_cached, locked });
    heap.by_apu.insert(apu, ptr as usize);
    // The big ones are named in the log: they are the title's audio memory
    // given out of our allocator, which the memory line counts as ours.
    if size >= 32 << 20 {
        tracing::info!(mb = size >> 20, at = ?ptr, "audio memory for the title from our allocator");
    }
    Ok((ptr, apu))
}

fn heap_free(ptr: *mut u8) {
    let mut heap = lock(&HEAP);
    let Some(block) = heap.blocks.remove(&(ptr as usize)) else {
        return;
    };
    heap.by_apu.remove(&block.apu);
    heap.give_back(block.apu, block.apu + block.layout.size() as u32);
    drop(heap);
    if block.locked {
        unlock_audio_pages(ptr, block.layout.size());
    }
    // SAFETY: allocated by `heap_alloc` with this layout.
    unsafe { std::alloc::dealloc(ptr, block.layout) };
}


/// An opt-in `LARP_*` switch: set (`1`, `on`, `true`) means on; unset, `0`,
/// `off` or `false` means off.
fn env_switch_on(name: &str) -> bool {
    match std::env::var(name) {
        Ok(v) => {
            let v = v.trim();
            !v.is_empty()
                && v != "0"
                && !v.eq_ignore_ascii_case("off")
                && !v.eq_ignore_ascii_case("false")
        }
        Err(_) => false,
    }
}

/// Whether a `LARP_*` switch, given as the environment would return it, is on.
#[cfg(test)]
fn env_switch_on_value(var: Option<&str>) -> bool {
    match var {
        Some(v) => {
            let v = v.trim();
            !v.is_empty()
                && v != "0"
                && !v.eq_ignore_ascii_case("off")
                && !v.eq_ignore_ascii_case("false")
        }
        None => false,
    }
}

/// Whether APU heap blocks stay in the process's working set
/// (`LARP_AUDIO_LOCK=1`: yes). The title's XMA input and rings live on this
/// heap; when a long session has paged most of larp's committed memory out,
/// a burst of new voices (a camera move) waits on those pages and the mixer
/// misses its deadline, which is heard as crackle. Locking the heap keeps
/// those pages resident. Off until asked; at most 1 GiB is locked.
fn audio_lock() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| env_switch_on("LARP_AUDIO_LOCK"))
}

/// Locked APU heap bytes so far (`LARP_AUDIO_LOCK`).
static AUDIO_LOCKED: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
const AUDIO_LOCK_CAP: usize = 1 << 30;

/// Holds a newly allocated APU heap block in the working set; false if the
/// switch is off, the cap is full, or Windows refused.
fn lock_audio_pages(ptr: *mut u8, size: usize) -> bool {
    if !audio_lock() || size == 0 {
        return false;
    }
    let held = AUDIO_LOCKED.load(std::sync::atomic::Ordering::Relaxed);
    if held.saturating_add(size) > AUDIO_LOCK_CAP {
        tracing::warn!(size, held, "audio heap block not locked: 1 GiB cap");
        return false;
    }
    #[cfg(windows)]
    {
        use windows_sys::Win32::System::Memory::VirtualLock;
        use windows_sys::Win32::System::Threading::{
            GetCurrentProcess, GetProcessWorkingSetSize, SetProcessWorkingSetSize,
        };
        // Grow the working-set quota so VirtualLock can keep these pages.
        let process = unsafe { GetCurrentProcess() };
        let (mut min, mut max) = (0usize, 0usize);
        // SAFETY: this process, and two outputs for its working-set quota.
        let got = unsafe { GetProcessWorkingSetSize(process, &mut min, &mut max) } != 0;
        if got {
            let need = size.saturating_mul(2).max(64 << 20);
            let min = min.saturating_add(need);
            let max = max.max(min).saturating_add(need);
            // SAFETY: this process; the sizes are the current quota plus the block.
            unsafe { SetProcessWorkingSetSize(process, min, max) };
        }
        // SAFETY: a heap block we just allocated, of `size` bytes.
        let ok = unsafe { VirtualLock(ptr.cast(), size) } != 0;
        if ok {
            AUDIO_LOCKED.fetch_add(size, std::sync::atomic::Ordering::Relaxed);
            if size >= 1 << 20 {
                tracing::info!(
                    mb = size >> 20,
                    "audio heap kept in the working set (LARP_AUDIO_LOCK)"
                );
            }
        } else {
            tracing::warn!(size, "VirtualLock of an audio heap block was refused");
        }
        ok
    }
    #[cfg(not(windows))]
    {
        let _ = ptr;
        false
    }
}

fn unlock_audio_pages(ptr: *mut u8, size: usize) {
    #[cfg(windows)]
    {
        use windows_sys::Win32::System::Memory::VirtualUnlock;
        // SAFETY: a block `lock_audio_pages` held with VirtualLock.
        unsafe { VirtualUnlock(ptr.cast(), size) };
        AUDIO_LOCKED.fetch_sub(size, std::sync::atomic::Ordering::Relaxed);
    }
    #[cfg(not(windows))]
    {
        let _ = (ptr, size);
    }
}

/// Sizes the heap once, before anything is allocated from it. The console
/// reserves both parts up front; we allocate per block, so the sizes only
/// decide whether the call is valid.
// shortcut: the cached and non-cached sizes are not enforced as limits;
// enforce them if a title relies on running out.
pub extern "system" fn ApuCreateHeap(cached: u32, non_cached: u32) -> HRESULT {
    const ALREADY_ALLOCATED: HRESULT = 0x8ACA_0001_u32 as i32;
    if cached == 0 {
        return E_INVALIDARG;
    }
    let non_cached = if non_cached == 0 { 1 << 20 } else { non_cached };
    let mut heap = lock(&HEAP);
    if heap.created {
        return ALREADY_ALLOCATED;
    }
    heap.created = true;
    heap.sizes = [cached, non_cached];
    heap.free.insert(APU_BASE, u32::MAX);
    S_OK
}

/// The host address of a device address, null outside the heap.
pub extern "system" fn ApuMapApuAddress(apu: u32) -> *mut c_void {
    heap_unmap(apu).map_or(std::ptr::null_mut(), |p| p.cast())
}

/// The device address of any byte of a heap block, 0 elsewhere.
fn heap_map(ptr: usize) -> u32 {
    let heap = lock(&HEAP);
    match heap.blocks.range(..=ptr).next_back() {
        Some((&start, block)) if ptr < start + block.size.max(1) => {
            block.apu + (ptr - start) as u32
        }
        _ => 0,
    }
}

/// The host address of a device address, if a heap block holds it.
fn heap_unmap(apu: u32) -> Option<*mut u8> {
    let heap = lock(&HEAP);
    let (&start, &host) = heap.by_apu.range(..=apu).next_back()?;
    let block = &heap.blocks[&host];
    (apu < start.saturating_add(block.size.max(1) as u32))
        .then(|| (host + (apu - start) as usize) as *mut u8)
}

fn heap_range_fits(size: usize, offset: usize, len: usize) -> bool {
    offset.checked_add(len).is_some_and(|end| end <= size)
}

/// `len` bytes of title memory at a device address, if one heap block holds
/// them all.
fn heap_bytes<'a>(apu: u32, len: usize) -> Option<&'a mut [u8]> {
    let heap = lock(&HEAP);
    let (&start, &host) = heap.by_apu.range(..=apu).next_back()?;
    let offset = (apu - start) as usize;
    heap_range_fits(heap.blocks[&host].size, offset, len)
        // SAFETY: inside a live heap block, which the title and the audio
        // hardware share like on the console.
        .then(|| unsafe { std::slice::from_raw_parts_mut((host + offset) as *mut u8, len) })
}

pub extern "system" fn ApuAlloc(
    out: *mut *mut c_void,
    apu: *mut u32,
    size: u32,
    align: u32,
    flags: u32,
) -> HRESULT {
    const CACHED: u32 = 1;
    const NON_CACHED: u32 = 2;
    if out.is_null()
        || size == 0
        || align < 4
        || !align.is_power_of_two()
        || !matches!(flags, CACHED | NON_CACHED)
    {
        return E_INVALIDARG;
    }
    let (ptr, address) = match heap_alloc(size as usize, align as usize, flags == NON_CACHED) {
        Ok(block) => block,
        Err(refusal) => {
            refusal.report();
            return E_OUTOFMEMORY;
        }
    };
    // SAFETY: checked non-null; optional out parameter checked below.
    unsafe {
        out.write(ptr.cast());
        if !apu.is_null() {
            apu.write(address);
        }
    }
    S_OK
}

/// `ApuHeapState`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ApuHeapState {
    pub bytes_free: u32,
    pub bytes_allocated: u32,
    pub bytes_lost: u32,
    pub largest_free_block: u32,
    pub allocations: u32,
}

/// `ApuHeapGetState(state out, APU_ALLOC_CACHED or _NONCACHED)`: what the
/// title allocated from that heap; free is what is left of the size it
/// created the heap with (or the 64 MiB / 1 MiB defaults if created by the
/// first allocation), lost what blocks were rounded up by.
// shortcut: blocks are separate host allocations, so the free space is one
// block, as large as all of it.
pub extern "system" fn ApuHeapGetState(state: *mut ApuHeapState, flags: u32) -> HRESULT {
    const NOT_ALLOCATED: HRESULT = 0x8ACA_0002_u32 as i32;
    let non_cached = match flags {
        1 => false,
        2 => true,
        _ => return E_INVALIDARG,
    };
    if state.is_null() {
        return E_INVALIDARG;
    }
    let heap = lock(&HEAP);
    if !heap.created {
        return NOT_ALLOCATED;
    }
    let mut s = ApuHeapState::default();
    let mut used = 0u64;
    for block in heap.blocks.values().filter(|b| b.non_cached == non_cached) {
        s.allocations += 1;
        s.bytes_allocated = s.bytes_allocated.saturating_add(block.size as u32);
        s.bytes_lost = s.bytes_lost.saturating_add((block.layout.size() - block.size) as u32);
        used += block.layout.size() as u64;
    }
    s.bytes_free = u64::from(heap.sizes[usize::from(non_cached)]).saturating_sub(used) as u32;
    s.largest_free_block = s.bytes_free;
    // SAFETY: checked non-null.
    unsafe { state.write(s) };
    S_OK
}

pub extern "system" fn ApuFree(ptr: *mut c_void) {
    heap_free(ptr.cast());
}

pub extern "system" fn ApuMapVirtualAddress(ptr: *const c_void) -> u32 {
    heap_map(ptr as usize)
}

pub extern "system" fn ApuIsVirtualAddressValid(ptr: *const c_void, align: u32) -> bool {
    let apu = heap_map(ptr as usize);
    apu != 0 && (align == 0 || apu.is_multiple_of(align))
}

// SHAPE context arrays.

/// Six counts (rate conversion, EQ/compression, filter/volume, DMA, XMA,
/// PCM), then the six arrays and their device addresses.
#[repr(C, packed)]
pub struct ShapeContexts {
    counts: [u32; 6],
    arrays: [*mut c_void; 6],
    apu: [u32; 6],
}

/// Bytes per context (`sizeof(SHAPE_*_CONTEXT)` in GDK headers:
/// SRC=32, EQ/Comp=160, Filt/Vol=32, DMA=16, XMA=64, PCM=32).
const CONTEXT_BYTES: [usize; 6] = [32, 160, 32, 16, 64, 32];

static CONTEXTS: Mutex<Option<[usize; 6]>> = Mutex::new(None);

pub extern "system" fn AcpHalAllocateShapeContexts(contexts: *mut ShapeContexts) -> HRESULT {
    if contexts.is_null() {
        return E_INVALIDARG;
    }
    let mut allocated = lock(&CONTEXTS);
    if allocated.is_some() {
        return ACP_E_ALREADY_ALLOCATED;
    }
    // SAFETY: the title passes its request; packed fields are copied out.
    let counts = unsafe { std::ptr::addr_of!((*contexts).counts).read_unaligned() };
    let mut arrays: [*mut c_void; 6] = [std::ptr::null_mut(); 6];
    let mut addresses = [0u32; 6];
    for i in 0..6 {
        if counts[i] == 0 {
            continue;
        }
        let (ptr, apu) = match heap_alloc(counts[i] as usize * CONTEXT_BYTES[i], 256, true) {
            Ok(block) => block,
            Err(refusal) => {
                arrays.iter().for_each(|&p| heap_free(p.cast()));
                drop(allocated);
                refusal.report();
                return E_OUTOFMEMORY;
            }
        };
        (arrays[i], addresses[i]) = (ptr.cast(), apu);
    }
    // SAFETY: as above.
    unsafe {
        std::ptr::addr_of_mut!((*contexts).arrays).write_unaligned(arrays);
        std::ptr::addr_of_mut!((*contexts).apu).write_unaligned(addresses);
    }
    *allocated = Some(arrays.map(|p| p as usize));
    let mut xma = XMA.write().unwrap_or_else(|e| e.into_inner());
    xma.array = arrays[4] as usize;
    xma.slots = (0..counts[4]).map(|_| Slot::default()).collect();
    S_OK
}

pub extern "system" fn AcpHalReleaseShapeContexts() -> HRESULT {
    match lock(&CONTEXTS).take() {
        Some(arrays) => {
            *XMA.write().unwrap_or_else(|e| e.into_inner()) = Xma::EMPTY;
            arrays.iter().for_each(|&p| heap_free(p as *mut u8));
            S_OK
        }
        None => ACP_E_NOT_ALLOCATED,
    }
}

// The XMA decoder.
//
// An XMA context (16 words in the shared context array) names up to two
// input buffers of 2 KiB packets, a ring of 256-byte output blocks the
// hardware fills with 16-bit PCM, and the read offset the title advances
// by command. Words and bit fields, as titles write them:
// 0: input 0 size in packets (0-11), loop count (12-19, 255 forever),
//    valid inputs (20-21), output size in blocks (22-26), write block
//    (27-31, hardware);
// 1: input 1 size (0-11), loop end subframe (12-13), loop start subframes
//    to skip (17-19), subframes to skip at the start (24-26), sample rate
//    (27-28: 24, 32, 44.1, 48 kHz), stereo (29), output writable (31);
// 2: read position in bits (0-25), error status (26-30), error (31);
// 3: loop start in bits (0-25); 4: loop end in bits (0-25), current input
//    (31); 5, 6: input addresses; 7: output address; 8: overlap buffer;
//    9: read block (0-4).
// Titles read back only the write block, "writable" and the read block,
// and take whatever lies between read and write.
//
// The overlap buffer (word 8) is how one voice's consecutive contexts go
// on from each other: the title copies it from one to the next. A context
// with one keeps what its decoder carries there when its input runs out
// (`Carry`, in a layout of ours: the title copies it as bytes), instead of
// flushing it into the output; a context enabled with one written so goes
// on from it, so the seam is not decoded from a cold state. Only inside
// the heap block holding the buffer.
// shortcut: a voice that ends on a context with an overlap buffer loses
// its last half frame (5 ms at 48 kHz), which the next context would have
// added to.

use larp_formats::xma;

const ENABLE_XMA: u32 = 5;
const ENABLE_XMAS: u32 = 6;
const DISABLE_XMA: u32 = 7;
const DISABLE_XMAS: u32 = 8;
const UPDATE_XMA_CONTEXT: u32 = 14;
const ADVANCE_XMA_READ: u32 = 18;
const UPDATE_XMA_READ_BUFFER: u32 = 19;
const UPDATE_ALL_CONTEXTS: u32 = 20;
const UPDATE_XMA_CONTEXTS: u32 = 27;

const BLOCK_BYTES: usize = 256;
const SAMPLES_PER_BLOCK: usize = BLOCK_BYTES / 2;
/// Error status: the input ran out (`SHAPE_XMA_ERROR_STATUS_READ_BUFFER_INVALID_VALIDBUFFER_CURRBUF_IS_0`).
const INPUT_INVALID: u32 = 4;
/// Error status: frame crosses boundary into an invalid read buffer (`SHAPE_XMA_ERROR_STATUS_FRAME_CROSSES_BOUNDARY_INTO_INVALID_READ_BUFFER_VALIDBUFFER_CURRBUF_IS_0`).
const CROSS_BOUNDARY_INVALID: u32 = 8;

/// The overlap buffer's layout: a tag, the channel count, a byte unused,
/// each of two channels' last block length, then half a frame per channel,
/// interleaved.
const CARRY_TAG: [u8; 4] = *b"VXO1";
const CARRY_HEADER: usize = 10;

fn carry_bytes(channels: usize) -> usize {
    CARRY_HEADER + xma::FRAME_SAMPLES / 2 * channels * 2
}

/// Keeps what `decoder` carries in the context's overlap buffer: whether
/// it was kept (there is a buffer, and its heap block holds all of it).
fn save_carry(context: ContextWords, decoder: &xma::Decoder) -> bool {
    let address = context.get(8);
    let channels = decoder.channels();
    if address == 0 {
        return false;
    }
    let Some(out) = heap_bytes(address, carry_bytes(channels)) else {
        return false;
    };
    let carry = decoder.carry();
    out[..4].copy_from_slice(&CARRY_TAG);
    out[4] = channels as u8;
    out[5] = 0;
    out[6..8].copy_from_slice(&carry.block_len[0].to_le_bytes());
    out[8..10].copy_from_slice(&carry.block_len[1].to_le_bytes());
    for (pair, s) in out[CARRY_HEADER..].as_chunks_mut::<2>().0.iter_mut().zip(&carry.samples) {
        pair.copy_from_slice(&s.to_le_bytes());
    }
    true
}

/// A decoder that goes on from what the context's overlap buffer holds, if
/// a context of the same channels kept it there; the tag is cleared, so a
/// buffer is gone on from once.
fn resume_carry(context: ContextWords, channels: usize, rate: u32) -> Option<xma::Decoder> {
    let address = context.get(8);
    if address == 0 {
        return None;
    }
    let bytes = heap_bytes(address, carry_bytes(channels))?;
    if bytes[..4] != CARRY_TAG || usize::from(bytes[4]) != channels {
        return None;
    }
    let carry = xma::Carry {
        block_len: [u16::from_le_bytes([bytes[6], bytes[7]]), u16::from_le_bytes([bytes[8], bytes[9]])],
        samples: bytes[CARRY_HEADER..].as_chunks::<2>().0.iter().map(|p| i16::from_le_bytes(*p)).collect(),
    };
    bytes[..4].fill(0);
    let mut decoder = xma::Decoder::new(channels, rate);
    decoder.resume(&carry).then_some(decoder)
}

struct Voice {
    decoder: Option<xma::Decoder>,
    pcm: VecDeque<i16>,
    /// Persistent scratch buffers reused across decoded frames and flushes.
    scratch: Vec<i16>,
    frame_buf: Vec<u8>,
    /// Samples per channel still to drop (start or loop subframe skips).
    skip: usize,
    ended: bool,
    trace: Trace,
}

const SLOT_INACTIVE: u8 = 0;
const SLOT_ACTIVE: u8 = 1;
const SLOT_DRAINED: u8 = 2;

/// What a voice did, for the debug log when it is disabled.
struct Trace {
    since: Instant,
    /// Samples per channel written to the ring.
    produced: usize,
    frames: u32,
    bad_frames: u32,
    /// The loudest sample written.
    peak: i16,
    /// Milliseconds after enabling when the input ran out.
    ended_ms: Option<u128>,
}

/// Counts read commands independently of the decoder's state.
#[derive(Clone, Copy, Default)]
struct Taken {
    blocks: usize,
    takes: u32,
    partial_takes: u32,
}

/// The mixer's read command must not wait for decoding: it only takes
/// `ring`, held only for live context snapshots and masked word updates.
/// All Rust accesses to shared context words use it; volatile alone does
/// not synchronize a read with the mixer's writes. Decoding uses a local
/// snapshot. A decoder pass takes `voice` for one block before moving to
/// the next context, so an empty voice gets a turn before another is filled.
/// When both locks are needed, take `voice` before `ring`.
/// Scheduling ported from the 67a25de source snapshot; decoder semantics,
/// overlap carry, input refill and ring-boundary fixes remain ours.
#[derive(Default)]
struct Slot {
    voice: Mutex<Option<Voice>>,
    ring: Mutex<Taken>,
    /// Lock-free state (`SLOT_INACTIVE` / `SLOT_ACTIVE` / `SLOT_DRAINED`) so
    /// `pump` and `voice_log` skip idle slots without locking `voice`.
    state: AtomicU8,
}

struct Xma {
    /// Host address of the context array.
    array: usize,
    /// One entry per context, with separate decoding and ring locks.
    slots: Vec<Slot>,
}

impl Xma {
    const EMPTY: Xma = Xma {
        array: 0,
        slots: Vec::new(),
    };
}

/// Written only when the context arrays are allocated or released.
static XMA: RwLock<Xma> = RwLock::new(Xma::EMPTY);

fn xma() -> RwLockReadGuard<'static, Xma> {
    XMA.read().unwrap_or_else(|e| e.into_inner())
}

/// A context's words in title memory.
#[derive(Clone, Copy)]
struct Context(*mut u32);

impl Context {
    fn get(self, word: usize) -> u32 {
        // SAFETY: inside the context array; the title reads and writes it
        // concurrently, like the hardware's.
        unsafe { self.0.add(word).read_volatile() }
    }

    fn set(self, word: usize, value: u32) {
        // SAFETY: as above.
        unsafe { self.0.add(word).write_volatile(value) }
    }

    fn field(self, word: usize, shift: u32, bits: u32) -> u32 {
        (self.get(word) >> shift) & ((1 << bits) - 1)
    }

    fn set_field(self, word: usize, shift: u32, bits: u32, value: u32) {
        let mask = ((1u32 << bits) - 1) << shift;
        self.set(word, (self.get(word) & !mask) | ((value << shift) & mask));
    }

    /// The caller holds this slot's ring lock. Copying all words here
    /// also makes diagnostic reads use the same synchronization protocol.
    fn snapshot(self, _ring: &MutexGuard<'_, Taken>) -> ContextWords {
        ContextWords(std::array::from_fn(|word| self.get(word)))
    }
}

/// A worker's private view of the shared words, captured under `ring`.
/// Different fields in a word are still the same memory location: the
/// mixer's writable-bit update conflicts with an unguarded format read.
#[derive(Clone, Copy)]
struct ContextWords([u32; 16]);

impl ContextWords {
    fn get(&self, word: usize) -> u32 {
        self.0[word]
    }

    fn field(&self, word: usize, shift: u32, bits: u32) -> u32 {
        (self.get(word) >> shift) & ((1 << bits) - 1)
    }

    fn set_field(&mut self, word: usize, shift: u32, bits: u32, value: u32) {
        let mask = ((1u32 << bits) - 1) << shift;
        self.0[word] = (self.get(word) & !mask) | ((value << shift) & mask);
    }

    fn channels(&self) -> usize {
        1 + self.field(1, 29, 1) as usize
    }

    fn rate(&self) -> u32 {
        const RATES: [u32; 4] = [24_000, 32_000, 44_100, 48_000];
        RATES[self.field(1, 27, 2) as usize]
    }
}

/// Decode from a private snapshot without holding `ring`. Changes to
/// cursor/error/input state are applied immediately, but only their bit
/// fields are merged into the live words under the short ring lock.
/// Never write back a whole stale snapshot over the mixer's updates.
struct DecoderContext<'a> {
    live: Context,
    words: ContextWords,
    ring: &'a Mutex<Taken>,
}

impl<'a> DecoderContext<'a> {
    fn new(live: Context, ring: &'a Mutex<Taken>) -> Self {
        let words = live.snapshot(&lock(ring));
        Self { live, words, ring }
    }

    fn get(&self, word: usize) -> u32 {
        self.words.get(word)
    }

    fn field(&self, word: usize, shift: u32, bits: u32) -> u32 {
        self.words.field(word, shift, bits)
    }

    fn channels(&self) -> usize {
        self.words.channels()
    }

    fn rate(&self) -> u32 {
        self.words.rate()
    }

    fn set_field(&mut self, word: usize, shift: u32, bits: u32, value: u32) {
        self.words.set_field(word, shift, bits, value);
        let _ring = lock(self.ring);
        // Word 0 is shared too: the mixer reads its ring-size field while
        // decoding changes its input-valid bits or loop count.
        self.live.set_field(word, shift, bits, value);
    }
}

impl Xma {
    fn context(&self, index: u32) -> Option<Context> {
        ((index as usize) < self.slots.len() && self.array != 0)
            .then(|| Context((self.array + index as usize * 64) as *mut u32))
    }

    fn enable(&self, index: u32) {
        let Some(context) = self.context(index) else {
            return;
        };
        let slot = &self.slots[index as usize];
        let mut voice = lock(&slot.voice);
        let words = {
            let mut ring = lock(&slot.ring);
            context.set_field(2, 26, 6, 0);
            context.set_field(3, 26, 6, 0);
            *ring = Taken::default();
            context.snapshot(&ring)
        };
        tracing::debug!(
            index,
            words = ?words.0[..10].iter().map(|w| format!("{w:08x}")).collect::<Vec<_>>(),
            "XMA voice enabled"
        );
        #[cfg(feature = "diagnostics")]
        dump_input(index, words);
        // Going on from the context before it, if that one kept its carry.
        let channels = words.channels();
        let decoder = resume_carry(words, channels, words.rate());
        if decoder.is_some() {
            tracing::debug!(index, "XMA voice goes on from its overlap buffer");
        }
        *voice = Some(Voice {
            decoder,
            pcm: VecDeque::with_capacity(xma::FRAME_SAMPLES * channels),
            scratch: Vec::with_capacity(xma::FRAME_SAMPLES * channels),
            frame_buf: Vec::with_capacity(xma::PACKET_BYTES),
            skip: words.field(1, 24, 3) as usize * xma::SUBFRAME_SAMPLES,
            ended: false,
            trace: Trace {
                since: Instant::now(),
                produced: 0,
                frames: 0,
                bad_frames: 0,
                peak: 0,
                ended_ms: None,
            },
        });
        slot.state.store(SLOT_ACTIVE, Ordering::Release);
        drop(voice);
        wake_decoder();
    }

    fn disable(&self, index: u32) {
        let Some(context) = self.context(index) else {
            return;
        };
        let slot = &self.slots[index as usize];
        let (voice, taken, words) = {
            let mut voice = lock(&slot.voice);
            let ring = lock(&slot.ring);
            slot.state.store(SLOT_INACTIVE, Ordering::Release);
            (voice.take(), *ring, context.snapshot(&ring))
        };
        let Some(voice) = voice else {
            return;
        };
        let t = &voice.trace;
        tracing::debug!(
            index,
            ms = t.since.elapsed().as_millis(),
            produced = t.produced,
            taken = taken.blocks * SAMPLES_PER_BLOCK / words.channels(),
            takes = taken.takes,
            partial_takes = taken.partial_takes,
            frames = t.frames,
            bad_frames = t.bad_frames,
            peak = t.peak,
            input_ended_ms = ?t.ended_ms,
            read_bit = words.field(2, 0, 26),
            input_bits = words.field(0, 0, 12) * xma::PACKET_BYTES as u32 * 8,
            "XMA voice disabled"
        );
    }

    /// Moves the title's read block on, which frees output space.
    fn advance_read(&self, index: u32, blocks: u32) {
        let Some(context) = self.context(index) else {
            return;
        };
        // Only short context snapshots/updates share this lock. The
        // decoder never holds it over decoding or copying output samples.
        let slot = &self.slots[index as usize];
        let mut taken = lock(&slot.ring);
        let size = context.field(0, 22, 5).max(1);
        // The count is the title's: reduced first, so the sum stays small.
        let read = (context.field(9, 0, 5) + blocks % size) % size;
        context.set_field(9, 0, 5, read);
        if blocks > 0 {
            context.set_field(1, 31, 1, 1);
        }
        taken.blocks += blocks as usize;
        taken.takes += 1;
        taken.partial_takes += u32::from(blocks < size);
        let _ = slot.state.compare_exchange(
            SLOT_DRAINED,
            SLOT_ACTIVE,
            Ordering::AcqRel,
            Ordering::Relaxed,
        );
        drop(taken);
        wake_decoder();
    }

    /// Applies masked field updates from a 64-byte `SHAPE_XMA_CONTEXT` in
    /// the APU heap (`ACP_COMMAND_TYPE_UPDATE_XMA_CONTEXT`).
    fn update_context(&self, index: u32, mask: u32, context_data_apu: u32) {
        const FIELDS: &[(u32, usize, u32)] = &[
            (0x0000_0001, 0, 0x0000_0fff), // sizeRead0
            (0x0000_0002, 1, 0x0000_0fff), // sizeRead1
            (0x0000_0004, 0, 0x000f_f000), // numLoops
            (0x0000_0008, 0, 0x0030_0000), // validBuffer
            (0x0000_0010, 0, 0x0010_0000), // validBuffer0
            (0x0000_0020, 0, 0x0020_0000), // validBuffer1
            (0x0000_0040, 0, 0x07c0_0000), // sizeWrite
            (0x0000_0080, 1, 0x0000_3000), // loopSubframeEnd
            (0x0000_0100, 1, 0x000e_0000), // loopSubframeSkip
            (0x0000_0200, 1, 0x00f0_0000), // numSubframesToDecode
            (0x0000_0400, 1, 0x0700_0000), // numSubframesToSkip
            (0x0000_0800, 1, 0x1800_0000), // sampleRate
            (0x0000_1000, 1, 0x2000_0000), // numChannels
            (0x0000_2000, 1, 0x8000_0000), // validWrite
            (0x0000_4000, 2, 0x03ff_ffff), // offsetRead
            (0x0000_8000, 3, 0x03ff_ffff), // loopStartOffset
            (0x0001_0000, 4, 0x03ff_ffff), // loopEndOffset
            (0x0002_0000, 4, 0x7c00_0000), // packetMetaData
            (0x0004_0000, 4, 0x8000_0000), // currentBuffer
            (0x0008_0000, 5, 0xffff_ffff), // ptrRead0
            (0x0010_0000, 6, 0xffff_ffff), // ptrRead1
            (0x0020_0000, 7, 0xffff_ffff), // ptrWrite
            (0x0040_0000, 8, 0xffff_ffff), // ptrOverlapAdd
            (0x0080_0000, 9, 0x0000_001f), // writeBufferOffsetRead
            (0x0100_0000, 0, 0xf800_0000), // offsetWrite
        ];
        let Some(context) = self.context(index) else {
            return;
        };
        let Some(src_bytes) = heap_bytes(context_data_apu, 64) else {
            return;
        };
        let mut word_masks = [0u32; 10];
        for &(flag, word, bits) in FIELDS {
            if mask & flag != 0 {
                word_masks[word] |= bits;
            }
        }
        let src: [u32; 10] = std::array::from_fn(|w| {
            u32::from_le_bytes(src_bytes[w * 4..w * 4 + 4].try_into().unwrap())
        });
        {
            let slot = &self.slots[index as usize];
            let mut ring = lock(&slot.ring);
            for (w, &bits) in word_masks[..9].iter().enumerate() {
                if bits == u32::MAX {
                    context.set(w, src[w]);
                } else if bits != 0 {
                    context.set(w, (context.get(w) & !bits) | (src[w] & bits));
                }
            }
            if word_masks[9] != 0 {
                let size = context.field(0, 22, 5).max(1);
                let prev_read = context.field(9, 0, 5) % size;
                let read_offset = src[9] & 0x1f;
                context.set(
                    9,
                    (context.get(9) & !word_masks[9]) | (src[9] & word_masks[9]),
                );
                if mask & 0x0000_2000 == 0 && read_offset % size != prev_read {
                    context.set_field(1, 31, 1, 1);
                    ring.blocks += ((read_offset % size + size - prev_read) % size) as usize;
                }
            }
            let _ = slot.state.compare_exchange(
                SLOT_DRAINED,
                SLOT_ACTIVE,
                Ordering::AcqRel,
                Ordering::Relaxed,
            );
        }
        wake_decoder();
    }

    /// Updates an XMA context's input buffer 0 or 1 and marks it valid
    /// (`ACP_COMMAND_TYPE_UPDATE_XMA_READ_BUFFER`).
    fn update_read_buffer(
        &self,
        index: u32,
        buffer_index: u32,
        buffer_size: u32,
        change_size: u32,
        change_address: u32,
        buffer_address: u32,
    ) {
        let Some(context) = self.context(index) else {
            return;
        };
        if buffer_index > 1 {
            return;
        }
        {
            let slot = &self.slots[index as usize];
            let _ring = lock(&slot.ring);
            if buffer_index == 0 {
                if change_size != 0 {
                    context.set_field(0, 0, 12, buffer_size);
                }
                if change_address != 0 {
                    context.set(5, buffer_address);
                }
            } else {
                if change_size != 0 {
                    context.set_field(1, 0, 12, buffer_size);
                }
                if change_address != 0 {
                    context.set(6, buffer_address);
                }
            }
            context.set_field(0, 20 + buffer_index, 1, 1);
            let _ = slot.state.compare_exchange(
                SLOT_DRAINED,
                SLOT_ACTIVE,
                Ordering::AcqRel,
                Ordering::Relaxed,
            );
        }
        wake_decoder();
    }

    /// Batch-updates XMA contexts from `ACP_COMMAND_UPDATE_XMA_CONTEXT_ENTRY`
    /// records (`ACP_COMMAND_TYPE_UPDATE_XMA_CONTEXTS` / `UPDATE_ALL_CONTEXTS`).
    fn update_contexts(
        &self,
        entry_count: u32,
        entries_apu: u32,
        index_count: u32,
        indices_apu: u32,
    ) {
        const ENTRY_BYTES: usize = 20;
        if entry_count == 0 || entries_apu == 0 {
            return;
        }
        let (entries, indices, count): (&[u8], Option<&[u8]>, usize) = if index_count > 0 {
            let count = index_count as usize;
            let Some(idx_bytes) = heap_bytes(indices_apu, count * 2) else {
                return;
            };
            let max_idx = (0..count)
                .map(|i| u16::from_le_bytes([idx_bytes[i * 2], idx_bytes[i * 2 + 1]]) as usize)
                .max()
                .unwrap_or(0);
            let Some(entries) = heap_bytes(entries_apu, (max_idx + 1) * ENTRY_BYTES) else {
                return;
            };
            (entries, Some(idx_bytes), count)
        } else {
            let count = entry_count as usize;
            let Some(entries) = heap_bytes(entries_apu, count * ENTRY_BYTES) else {
                return;
            };
            (entries, None, count)
        };
        for i in 0..count {
            let entry_idx = match indices {
                Some(idx_bytes) => {
                    u16::from_le_bytes([idx_bytes[i * 2], idx_bytes[i * 2 + 1]]) as usize
                }
                None => i,
            };
            let e = &entries[entry_idx * ENTRY_BYTES..(entry_idx + 1) * ENTRY_BYTES];
            let index = u32::from_le_bytes(e[0..4].try_into().unwrap());
            let Some(context) = self.context(index) else {
                continue;
            };
            let ptr0 = u32::from_le_bytes(e[4..8].try_into().unwrap());
            let ptr1 = u32::from_le_bytes(e[8..12].try_into().unwrap());
            let size0 = u32::from(u16::from_le_bytes([e[12], e[13]]));
            let size1 = u32::from(u16::from_le_bytes([e[14], e[15]]));
            let read_offset = u32::from(u16::from_le_bytes([e[16], e[17]])) & 0x1f;
            let valid_or = u32::from(u16::from_le_bytes([e[18], e[19]])) & 0x3;
            let slot = &self.slots[index as usize];
            let mut ring = lock(&slot.ring);
            let size = context.field(0, 22, 5).max(1);
            let prev_read = context.field(9, 0, 5) % size;
            context.set(5, ptr0);
            context.set(6, ptr1);
            context.set_field(0, 0, 12, size0);
            context.set_field(1, 0, 12, size1);
            context.set_field(9, 0, 5, read_offset);
            if read_offset % size != prev_read {
                context.set_field(1, 31, 1, 1);
                ring.blocks += ((read_offset % size + size - prev_read) % size) as usize;
            }
            let cur_valid = context.field(0, 20, 2);
            context.set_field(0, 20, 2, cur_valid | valid_or);
            let _ = slot.state.compare_exchange(
                SLOT_DRAINED,
                SLOT_ACTIVE,
                Ordering::AcqRel,
                Ordering::Relaxed,
            );
        }
        wake_decoder();
    }

    /// Fill enabled contexts one block per round, releasing the voice's
    /// lock between blocks. Reuse the worker's list between passes.
    fn pump(&self, busy: &mut Vec<u32>) {
        if self.array == 0 {
            return;
        }
        let start = Instant::now();
        busy.clear();
        busy.extend((0..self.slots.len() as u32).filter(|&i| {
            self.slots[i as usize].state.load(Ordering::Acquire) != SLOT_INACTIVE
        }));
        let mut active = 0;
        let mut first = true;
        while !busy.is_empty() {
            busy.retain(|&index| {
                let Some(context) = self.context(index) else {
                    return false;
                };
                let slot = &self.slots[index as usize];
                let state = slot.state.load(Ordering::Acquire);
                if state == SLOT_INACTIVE {
                    return false;
                }
                if state == SLOT_DRAINED {
                    let ring = lock(&slot.ring);
                    if context.field(0, 20, 2) == 0 {
                        return false;
                    }
                    drop(ring);
                }
                let mut voice = lock(&slot.voice);
                let Some(voice) = &mut *voice else {
                    return false;
                };
                active += u32::from(first);
                let more = step(context, voice, &slot.ring);
                let next_state = if voice.ended && voice.pcm.is_empty() {
                    SLOT_DRAINED
                } else {
                    SLOT_ACTIVE
                };
                slot.state.store(next_state, Ordering::Release);
                more
            });
            first = false;
        }
        let took = start.elapsed();
        if took.as_millis() >= 4 {
            tracing::debug!(active, ms = took.as_millis(), "slow XMA decoding pass");
        }
    }
}

/// Decode and publish at most one output block. The mixer can advance its
/// read position throughout decoding; shared words are read from a snapshot.
fn step(context: Context, voice: &mut Voice, ring: &Mutex<Taken>) -> bool {
    let mut decoding = DecoderContext::new(context, ring);
    let size = decoding.field(0, 22, 5);
    if size == 0 || decoding.field(1, 31, 1) == 0 {
        return false;
    }
    // Preserve complete-block publication and the bounded empty-step guard
    // for skipped frames, input boundaries and malformed looping streams.
    for _ in 0..8 {
        if voice.pcm.len() >= SAMPLES_PER_BLOCK || !decode(&mut decoding, voice) {
            break;
        }
    }
    if voice.pcm.is_empty() || (voice.pcm.len() < SAMPLES_PER_BLOCK && !voice.ended) {
        return false;
    }
    // Keep our out-of-range ring-offset fix. Only the decoder moves this
    // write position; samples are ready before the ring lock is taken.
    let write = decoding.field(0, 27, 5) % size;
    let address = (decoding.get(7) & !0x3f) as usize + write as usize * BLOCK_BYTES;
    let Some(out) = heap_bytes(address as u32, BLOCK_BYTES) else {
        return false;
    };
    let take = voice.pcm.len().min(SAMPLES_PER_BLOCK);
    let (s0, s1) = voice.pcm.as_slices();
    let n0 = take.min(s0.len());
    let n1 = take - n0;
    let dst = out.as_chunks_mut::<2>().0;
    let mut peak = voice.trace.peak;
    for (dst_pair, &sample) in dst[..n0].iter_mut().zip(&s0[..n0]) {
        peak = peak.max(sample.saturating_abs());
        *dst_pair = sample.to_le_bytes();
    }
    for (dst_pair, &sample) in dst[n0..n0 + n1].iter_mut().zip(&s1[..n1]) {
        peak = peak.max(sample.saturating_abs());
        *dst_pair = sample.to_le_bytes();
    }
    if take < SAMPLES_PER_BLOCK {
        dst[take..].fill([0, 0]);
    }
    voice.trace.peak = peak;
    voice.pcm.drain(..take);
    voice.trace.produced += SAMPLES_PER_BLOCK / decoding.channels();
    publish(context, size, (write + 1) % size, ring);
    true
}

/// Recheck the live read position. A mixer read during decoding may have
/// freed room, so using the snapshot here could lose that update.
fn publish(context: Context, size: u32, write: u32, ring: &Mutex<Taken>) {
    let _ring = lock(ring);
    context.set_field(0, 27, 5, write);
    // Keep our read-offset wrap fix too: an out-of-range read block must
    // not leave a looping stream filling forever.
    if write == context.field(9, 0, 5) % size {
        context.set_field(1, 31, 1, 0);
    }
}

/// Finds the bit offset of the first XMA frame in `data`, skipping any leading
/// continuation packets (`FrameCount == 0`) along the stream's skip chain.
fn first_frame_offset(data: &[u8]) -> Option<usize> {
    const PACKET_BITS: usize = xma::PACKET_BYTES * 8;
    let mut pkt = 0usize;
    while let Some(p) = xma::packet(data, pkt) {
        if p.frames > 0 {
            let bit = pkt * PACKET_BITS + 32 + p.first_frame_bit as usize;
            return (bit < data.len() * 8).then_some(bit);
        }
        pkt += 1 + p.skip as usize;
    }
    None
}

/// Reads an unsigned big-endian `n`-bit value (`n <= 16`) at `bit` in `data`.
fn read_bits_be(data: &[u8], bit: usize, n: usize) -> Option<u32> {
    if bit.checked_add(n)? > data.len() * 8 {
        return None;
    }
    let mut v = 0u32;
    for i in 0..n {
        let p = bit + i;
        let b = (data[p / 8] >> (7 - p % 8)) & 1;
        v = (v << 1) | u32::from(b);
    }
    Some(v)
}

/// Checks whether `at` is one of the complete frames declared to start inside
/// its packet header (`FrameCount` / `FrameOffsetInBits`).
fn is_declared_frame_start(data: &[u8], at: usize) -> bool {
    const PACKET_BITS: usize = xma::PACKET_BYTES * 8;
    let pkt = at / PACKET_BITS;
    let Some(p) = xma::packet(data, pkt) else {
        return false;
    };
    if p.frames == 0 {
        return false;
    }
    let mut pos = pkt * PACKET_BITS + 32 + p.first_frame_bit as usize;
    for _ in 0..p.frames {
        if pos == at {
            return true;
        }
        if pos > at {
            return false;
        }
        let Some(len) = read_bits_be(data, pos, 15) else {
            return false;
        };
        if len <= 15 || len == 0x7fff {
            return false;
        }
        pos += len as usize;
    }
    false
}

/// Decodes the next frame of the current input into `voice.pcm`; false
/// when there is nothing left to decode.
fn decode(context: &mut DecoderContext<'_>, voice: &mut Voice) -> bool {
    let valid = context.field(0, 20, 2);
    if voice.ended {
        // The title can refill either input while the context stays enabled.
        // Flush the previous tail once and leave the ring idle until a valid
        // buffer is published. The decoder resets its overlap when flushed.
        if valid == 0 {
            return false;
        }
        voice.ended = false;
        if context.field(2, 26, 5) == INPUT_INVALID {
            context.set_field(2, 26, 6, 0);
        }
    }
    let channels = context.channels();
    let mut current = context.field(4, 31, 1);
    if valid & (1 << current) == 0 {
        if valid & (1 << (1 - current)) == 0 {
            // Out of input: what the decoder carries goes to the overlap
            // buffer for the context after this one (the decoder keeps it
            // too, should the title refill this one); without a buffer, the
            // overlap tail, then nothing.
            if let Some(decoder) = &mut voice.decoder
                && !save_carry(context.words, decoder)
            {
                voice.scratch.clear();
                decoder.flush(&mut voice.scratch);
                voice.pcm.extend(&voice.scratch);
            }
            voice.ended = true;
            voice.trace.ended_ms = Some(voice.trace.since.elapsed().as_millis());
            context.set_field(2, 26, 5, INPUT_INVALID);
            context.set_field(2, 31, 1, 1);
            return !voice.pcm.is_empty();
        }
        current = 1 - current;
        context.set_field(4, 31, 1, current);
        context.set_field(2, 0, 26, 0);
    }
    if context.field(2, 26, 5) == CROSS_BOUNDARY_INVALID && valid == 0b11 {
        context.set_field(2, 26, 6, 0);
    }
    let input_buf = |buf: u32| -> (u32, u32) {
        match buf {
            0 => (context.get(5), context.field(0, 0, 12)),
            _ => (context.get(6), context.field(1, 0, 12)),
        }
    };
    let (address, packets) = input_buf(current);
    let Some(data) = heap_bytes(address & !0x7ff, packets as usize * xma::PACKET_BYTES) else {
        context.set_field(0, 20 + current, 1, 0);
        return true;
    };
    let mut at = context.field(2, 0, 26) as usize;
    if at < 32 {
        let Some(first) = first_frame_offset(data) else {
            context.set_field(0, 20 + current, 1, 0);
            return true;
        };
        at = first;
    }
    let mut crossed_from_bits: Option<usize> = None;
    let frame = match xma::read_frame_into(data, at, &mut voice.frame_buf) {
        Some(frame) => frame,
        None => {
            if at < data.len() * 8
                && is_declared_frame_start(data, at)
                && !matches!(read_bits_be(data, at, 15), Some(len) if len <= 15 || len == 0x7fff)
            {
                let other = 1 - current;
                if valid & (1 << other) == 0 {
                    // Frame crosses out of `current` while `other` is invalid:
                    // wait with `current` and `offsetRead` intact (`errorStatus = 8`).
                    context.set_field(2, 26, 5, CROSS_BOUNDARY_INVALID);
                    context.set_field(2, 31, 1, 1);
                    return false;
                }
                let (other_addr, other_pkts) = input_buf(other);
                let Some(other_data) =
                    heap_bytes(other_addr & !0x7ff, other_pkts as usize * xma::PACKET_BYTES)
                else {
                    context.set_field(0, 20 + current, 1, 0);
                    return true;
                };
                let pkt_idx = at / (xma::PACKET_BYTES * 8);
                let base_bits = pkt_idx * (xma::PACKET_BYTES * 8);
                let tail = &data[pkt_idx * xma::PACKET_BYTES..];
                let mut stitched = Vec::with_capacity(tail.len() + other_data.len());
                stitched.extend_from_slice(tail);
                stitched.extend_from_slice(other_data);
                let local_at = at - base_bits;
                let Some(mut frame) =
                    xma::read_frame_into(&stitched, local_at, &mut voice.frame_buf)
                else {
                    context.set_field(0, 20 + current, 1, 0);
                    return true;
                };
                frame.start += base_bits;
                frame.next = frame.next.map(|n| n + base_bits);
                crossed_from_bits = Some(data.len() * 8);
                frame
            } else {
                // This input is used up.
                context.set_field(0, 20 + current, 1, 0);
                return true;
            }
        }
    };
    let decoder = voice
        .decoder
        .get_or_insert_with(|| xma::Decoder::new(channels, context.rate()));
    voice.scratch.clear();
    voice.trace.frames += 1;
    if let Err(e) = decoder.decode(&voice.frame_buf, frame.bits, &mut voice.scratch) {
        voice.trace.bad_frames += 1;
        if voice.trace.bad_frames <= 2 {
            tracing::debug!(
                at,
                bits = frame.bits,
                head = ?&voice.frame_buf[..voice.frame_buf.len().min(8)],
                %e,
                "XMA frame did not decode"
            );
        }
    }
    let mut next = frame.next.unwrap_or(0);
    let loops = context.field(0, 12, 8);
    let loop_end = context.field(4, 0, 26) as usize;
    let ends_loop = loop_end != 0
        && loop_end < data.len() * 8
        && (frame.start == loop_end
            || (frame.start < loop_end && frame.next.is_none_or(|n| loop_end < n)));
    let looping = loops > 0 && ends_loop;
    if looping {
        let keep = (context.field(1, 12, 2) as usize + 1) * xma::SUBFRAME_SAMPLES * channels;
        voice.scratch.truncate(keep);
        next = context.field(3, 0, 26) as usize;
        if loops != 255 {
            context.set_field(0, 12, 8, loops - 1);
        }
    }
    // What is still to skip is this frame's (the stream's first, or a
    // loop's first when it is its last too).
    let skip = (voice.skip * channels).min(voice.scratch.len());
    voice.skip -= skip / channels;
    voice.pcm.extend(&voice.scratch[skip..]);
    if looping {
        // The loop's own skip is of its first frame, decoded next: not of
        // this one, its last.
        voice.skip = context.field(1, 17, 3) as usize * xma::SUBFRAME_SAMPLES;
        context.set_field(2, 0, 26, next as u32);
    } else if let Some(buf_bits) = crossed_from_bits {
        let other = 1 - current;
        context.set_field(0, 20 + current, 1, 0);
        context.set_field(4, 31, 1, other);
        let next_in_other = next.saturating_sub(buf_bits);
        if next_in_other == 0 {
            context.set_field(0, 20 + other, 1, 0);
        }
        context.set_field(2, 0, 26, next_in_other as u32);
    } else {
        if next == 0 {
            context.set_field(0, 20 + current, 1, 0);
        }
        context.set_field(2, 0, 26, next as u32);
    }
    true
}

/// `LARP_XMA_DUMP=<dir>`: saves the context words (`<n>-<index>.ctx`)
/// and input buffer 0 (`.xma`) of the first 32 voices enabled, to test
/// the decoder on a title's streams outside the title.
#[cfg(feature = "diagnostics")]
fn dump_input(index: u32, context: ContextWords) {
    static COUNT: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    let Some(dir) = std::env::var_os("LARP_XMA_DUMP") else {
        return;
    };
    let n = COUNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    if n >= 32 {
        return;
    }
    let dir = std::path::PathBuf::from(dir);
    let words: Vec<u8> = (0..16).flat_map(|w| context.get(w).to_le_bytes()).collect();
    let input = heap_bytes(
        context.get(5) & !0x7ff,
        context.field(0, 0, 12) as usize * xma::PACKET_BYTES,
    );
    let _ = std::fs::create_dir_all(&dir);
    let _ = std::fs::write(dir.join(format!("{n:02}-{index}.ctx")), words);
    let _ = std::fs::write(dir.join(format!("{n:02}-{index}.xma")), input.unwrap_or_default());
}

/// The ms of `LARP_VOICE_LOG=<ms>`, shared with the Opus decoder's log.
#[cfg(feature = "diagnostics")]
pub(crate) fn voice_log_ms() -> Option<u128> {
    static MS: OnceLock<Option<u128>> = OnceLock::new();
    *MS.get_or_init(|| {
        std::env::var("LARP_VOICE_LOG")
            .ok()
            .and_then(|v| v.parse().ok())
            .filter(|&ms| ms > 0)
    })
}

/// `LARP_VOICE_LOG=<ms>`: every `ms`, a line per enabled voice with the
/// samples per channel decoded into its ring and taken from it by the title
/// since it was enabled. A voice heard while these stand still would hold a
/// lip sync clip that follows its play position.
#[cfg(feature = "diagnostics")]
fn voice_log(xma: &Xma) {
    static LAST: Mutex<Option<Instant>> = Mutex::new(None);
    let Some(ms) = voice_log_ms() else {
        return;
    };
    let mut last = lock(&LAST);
    if last.is_some_and(|t| t.elapsed().as_millis() < ms) {
        return;
    }
    *last = Some(Instant::now());
    drop(last);
    for (index, slot) in xma.slots.iter().enumerate() {
        if slot.state.load(Ordering::Acquire) == SLOT_INACTIVE {
            continue;
        }
        let Some(context) = xma.context(index as u32) else {
            continue;
        };
        let voice = lock(&slot.voice);
        let Some(voice) = voice.as_ref() else {
            continue;
        };
        let (taken, words) = {
            let ring = lock(&slot.ring);
            (*ring, context.snapshot(&ring))
        };
        let taken = taken.blocks * SAMPLES_PER_BLOCK / words.channels();
        tracing::info!(
            index,
            ms = voice.trace.since.elapsed().as_millis(),
            produced = voice.trace.produced,
            taken,
            read_bit = words.field(2, 0, 26),
            ended = voice.ended,
            "XMA voice position"
        );
    }
}

/// Starts the decoding thread on the first enabled voice, and has it fill
/// rings now: a voice just enabled or read from. The thread runs at
/// `LARP_XMA_PRIORITY=<-2..2>` (not given: above normal). The GPU's
/// helper and submission threads run above normal too
/// (`LARP_HELPER_PRIORITY=1`), and on a CPU of 8 cores their ten-odd
/// threads starved the decoder: a voice's output ring ran dry under a
/// submission's load and the audio lagged and stuttered (#1970). At the
/// helpers' level it takes its turn again; a user of many cores who
/// rather keeps the decoder out of the way of everything sets 0.
fn wake_decoder() {
    static DECODER: OnceLock<std::thread::Thread> = OnceLock::new();
    static PARKED: AtomicBool = AtomicBool::new(false);
    static DIRTY: AtomicBool = AtomicBool::new(false);
    let thread = DECODER.get_or_init(|| {
        let priority = std::env::var("LARP_XMA_PRIORITY")
            .ok()
            .and_then(|v| v.trim().parse::<i32>().ok())
            .map_or(1, |p| p.clamp(-2, 2));
        tracing::info!(priority, "XMA decoder: thread (LARP_XMA_PRIORITY)");
        std::thread::Builder::new()
            .name("larp XMA decoder".into())
            .spawn(move || {
                #[cfg(windows)]
                if priority != 0 {
                    use windows_sys::Win32::System::Threading::{GetCurrentThread, SetThreadPriority};
                    // SAFETY: this thread's own priority.
                    unsafe { SetThreadPriority(GetCurrentThread(), priority) };
                }
                let mut busy = Vec::new();
                loop {
                    DIRTY.store(false, Ordering::SeqCst);
                    #[cfg(feature = "diagnostics")]
                    voice_log(&xma());
                    xma().pump(&mut busy);
                    if DIRTY.load(Ordering::Acquire) {
                        continue;
                    }
                    PARKED.store(true, Ordering::SeqCst);
                    if !DIRTY.load(Ordering::SeqCst) {
                        // A 256-byte output block lasts 2.7 ms at 48 kHz mono.
                        std::thread::park_timeout(std::time::Duration::from_millis(2));
                    }
                    PARKED.store(false, Ordering::Release);
                }
            })
            .map_or_else(|_| std::thread::current(), |h| h.thread().clone())
    });
    DIRTY.store(true, Ordering::SeqCst);
    if PARKED.load(Ordering::SeqCst) && PARKED.swap(false, Ordering::AcqRel) {
        thread.unpark();
    }
}

/// Runs an XMA command; false for one this does not know.
fn xma_command(command: u32, word: impl Fn(usize) -> Option<u32>) -> bool {
    let xma = xma();
    match command {
        ENABLE_XMA => xma.enable(word(0).unwrap_or(u32::MAX)),
        DISABLE_XMA => xma.disable(word(0).unwrap_or(u32::MAX)),
        ENABLE_XMAS | DISABLE_XMAS => {
            for i in 0..xma.slots.len() as u32 {
                if word(i as usize / 32).unwrap_or(0) & (1 << (i % 32)) != 0 {
                    match command {
                        ENABLE_XMAS => xma.enable(i),
                        _ => xma.disable(i),
                    }
                }
            }
        }
        ADVANCE_XMA_READ => xma.advance_read(word(0).unwrap_or(u32::MAX), word(1).unwrap_or(0)),
        UPDATE_XMA_CONTEXT => {
            xma.update_context(
                word(0).unwrap_or(u32::MAX),
                word(1).unwrap_or(0),
                word(2).unwrap_or(0),
            );
        }
        UPDATE_XMA_READ_BUFFER => {
            xma.update_read_buffer(
                word(0).unwrap_or(u32::MAX),
                word(1).unwrap_or(u32::MAX),
                word(2).unwrap_or(0),
                word(3).unwrap_or(0),
                word(4).unwrap_or(0),
                word(5).unwrap_or(0),
            );
        }
        UPDATE_XMA_CONTEXTS => {
            xma.update_contexts(
                word(0).unwrap_or(0),
                word(1).unwrap_or(0),
                word(2).unwrap_or(0),
                word(3).unwrap_or(0),
            );
        }
        UPDATE_ALL_CONTEXTS => {
            // `ACP_COMMAND_UPDATE_ALL_CONTEXTS` (`acphal.h:316-349`):
            // 7 entryCounts (words 0..6), 7 entries (7..13), 7 indexCounts (14..20), 7 indices (21..27).
            xma.update_contexts(
                word(6).unwrap_or(0),
                word(13).unwrap_or(0),
                word(20).unwrap_or(0),
                word(27).unwrap_or(0),
            );
        }
        _ => return false,
    }
    true
}

// The audio coprocessor.

const LOAD_FLOWGRAPH: u32 = 1;
const REGISTER_MESSAGES: u32 = 2;
const UNREGISTER_MESSAGES: u32 = 3;

const FLOWGRAPH_COMPLETED: u32 = 0x02;
const COMMAND_COMPLETED: u32 = 0x10;
const DISCONNECTED: u32 = 0x80;

/// Audio frames of 128 samples at 48 kHz.
const FRAMES_PER_SECOND: u64 = 375;

#[repr(C, packed)]
#[derive(Clone, Copy)]
struct Message {
    kind: u32,
    dropped: u32,
    usec: u32,
    data: [u8; 16],
}

struct State {
    connected: bool,
    /// Message kinds the title registered for.
    mask: u32,
    messages: VecDeque<Message>,
    /// Queue size given to `connect`.
    capacity: usize,
    /// Messages lost to a full queue since the last one queued.
    dropped: u32,
    since: Instant,
}

impl State {
    fn usec(&self) -> u64 {
        self.since.elapsed().as_micros() as u64
    }

    fn frame(&self) -> u32 {
        (self.usec() * FRAMES_PER_SECOND / 1_000_000) as u32
    }

    /// Queues a registered message; a full queue drops it and counts it in
    /// the next one that fits.
    fn post(&mut self, kind: u32, data: &[u8]) {
        if self.mask & kind == 0 {
            return;
        }
        if self.messages.len() >= self.capacity {
            self.dropped = self.dropped.saturating_add(1);
            tracing::debug!(kind, dropped = self.dropped, "coprocessor message dropped");
            return;
        }
        let mut message = Message {
            kind,
            dropped: std::mem::take(&mut self.dropped),
            usec: self.usec() as u32,
            data: [0; 16],
        };
        message.data[..data.len()].copy_from_slice(data);
        self.messages.push_back(message);
    }
}

/// The interface object: its method table, then our state.
#[repr(C)]
pub struct Acp {
    vtable: &'static AcpMethods,
    state: Mutex<State>,
}

/// Past the methods we know: a newer title's.
extern "system" fn beyond<const SLOT: usize>(_: *mut Acp) -> HRESULT {
    tracing::warn!(
        slot = format_args!("{SLOT:#x}"),
        "audio coprocessor method not implemented"
    );
    E_NOTIMPL
}

#[repr(C)]
struct AcpMethods {
    connect: extern "system" fn(*mut Acp, u32, u32) -> HRESULT,
    disconnect: extern "system" fn(*mut Acp) -> HRESULT,
    submit: extern "system" fn(*mut Acp, u32, u64, u32, *const c_void, u32) -> HRESULT,
    pop_message: extern "system" fn(*mut Acp, *mut Message) -> bool,
    message_count: extern "system" fn(*mut Acp) -> u32,
    release: extern "system" fn(*mut Acp),
    /// So that a method a newer title adds logs instead of jumping into
    /// whatever follows the table.
    spare: [extern "system" fn(*mut Acp) -> HRESULT; 8],
}

static ACP_METHODS: AcpMethods = AcpMethods {
    connect,
    disconnect,
    submit,
    pop_message,
    message_count,
    release,
    spare: [
        beyond::<0x30>,
        beyond::<0x38>,
        beyond::<0x40>,
        beyond::<0x48>,
        beyond::<0x50>,
        beyond::<0x58>,
        beyond::<0x60>,
        beyond::<0x68>,
    ],
};

fn state(this: *mut Acp) -> MutexGuard<'static, State> {
    // SAFETY: title code calls methods on the object `AcpHalCreate` made,
    // which lives until `release`.
    lock(unsafe { &(*this).state })
}

extern "system" fn connect(this: *mut Acp, commands: u32, messages: u32) -> HRESULT {
    if commands == 0 {
        return E_INVALIDARG;
    }
    let mut state = state(this);
    state.connected = true;
    state.capacity = messages as usize;
    S_OK
}

extern "system" fn disconnect(this: *mut Acp) -> HRESULT {
    let mut state = state(this);
    if !state.connected {
        return ACP_E_NOT_CONNECTED;
    }
    state.post(DISCONNECTED, &[]);
    state.connected = false;
    S_OK
}

/// Done at once: message registrations take effect, a flowgraph completes
/// unprocessed, a command with an id is acknowledged, and its notification
/// word is set.
extern "system" fn submit(
    this: *mut Acp,
    command: u32,
    id: u64,
    _frame: u32,
    data: *const c_void,
    notification: u32,
) -> HRESULT {
    static SEEN: AtomicU64 = AtomicU64::new(0);
    if command < 64 {
        let bit = 1u64 << command;
        if SEEN.load(Ordering::Relaxed) & bit == 0 && SEEN.fetch_or(bit, Ordering::Relaxed) & bit == 0 {
            tracing::info!(command, "first coprocessor command of this kind");
        }
    }
    let mut state = state(this);
    let word = |at: usize| -> Option<u32> {
        // SAFETY: the command's data starts with these u32 fields.
        (!data.is_null()).then(|| unsafe { data.cast::<u32>().add(at).read_unaligned() })
    };
    match command {
        REGISTER_MESSAGES => state.mask |= word(0).unwrap_or(0),
        UNREGISTER_MESSAGES => state.mask &= !word(0).unwrap_or(0),
        LOAD_FLOWGRAPH => {
            let flowgraph = word(1).unwrap_or(0);
            state.post(FLOWGRAPH_COMPLETED, &flowgraph.to_le_bytes());
        }
        _ if xma_command(command, word) => {}
        // shortcut: context updates and the other SHAPE units' commands are
        // acknowledged but not carried out; add them when a title sends
        // them (each kind is logged once above).
        _ => {}
    }
    if id != 0 {
        let mut done = [0u8; 16];
        done[..4].copy_from_slice(&command.to_le_bytes());
        done[4..12].copy_from_slice(&id.to_le_bytes());
        done[12..].copy_from_slice(&state.frame().to_le_bytes());
        state.post(COMMAND_COMPLETED, &done);
    }
    if notification != 0
        && let Some(word) = heap_unmap(notification)
    {
        // SAFETY: a u32 in a heap block, which the title reads as volatile.
        unsafe { word.cast::<u32>().write_volatile(1) };
    }
    S_OK
}

extern "system" fn pop_message(this: *mut Acp, out: *mut Message) -> bool {
    if out.is_null() {
        return false;
    }
    let Some(message) = state(this).messages.pop_front() else {
        return false;
    };
    // SAFETY: the title passes room for one message.
    unsafe { out.write_unaligned(message) };
    true
}

extern "system" fn message_count(this: *mut Acp) -> u32 {
    state(this).messages.len() as u32
}

extern "system" fn release(this: *mut Acp) {
    // SAFETY: made by `AcpHalCreate` with `Box::into_raw`; released once.
    drop(unsafe { Box::from_raw(this) });
}

pub extern "system" fn AcpHalCreate(out: *mut *mut Acp) -> HRESULT {
    if out.is_null() {
        return E_INVALIDARG;
    }
    let acp = Box::new(Acp {
        vtable: &ACP_METHODS,
        state: Mutex::new(State {
            connected: false,
            mask: 0,
            messages: VecDeque::new(),
            capacity: 0,
            dropped: 0,
            since: Instant::now(),
        }),
    });
    // SAFETY: checked non-null.
    unsafe { out.write(Box::into_raw(acp)) };
    S_OK
}

pub(crate) fn module() -> HleModule {
    HleModule {
        name: "audio",
        dlls: &["acphal.dll"],
        exports: vec![
            hle_export!(AcpHalAllocateShapeContexts),
            hle_export!(AcpHalReleaseShapeContexts),
            hle_export!(AcpHalCreate),
            hle_export!(ApuAlloc),
            hle_export!(ApuCreateHeap),
            hle_export!(ApuFree),
            hle_export!(ApuHeapGetState),
            hle_export!(ApuIsVirtualAddressValid),
            hle_export!(ApuMapApuAddress),
            hle_export!(ApuMapVirtualAddress),
        ],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn heap_range_check_rejects_overflow_and_out_of_bounds() {
        assert!(heap_range_fits(16, 8, 8));
        assert!(heap_range_fits(16, 16, 0));
        assert!(!heap_range_fits(16, 8, 9));
        assert!(!heap_range_fits(16, usize::MAX - 7, 16));
    }

    #[test]
    fn audio_lock_is_off_until_asked() {
        assert!(!env_switch_on_value(None));
        assert!(!env_switch_on_value(Some("")));
        assert!(!env_switch_on_value(Some("0")));
        assert!(!env_switch_on_value(Some(" off ")));
        assert!(!env_switch_on_value(Some("False")));
        assert!(env_switch_on_value(Some("1")));
        assert!(env_switch_on_value(Some("on")));
        assert!(env_switch_on_value(Some("TRUE")));
    }

    #[test]
    fn the_coprocessor_table_has_room_after_its_last_method() {
        let bytes = size_of::<AcpMethods>();
        assert!(bytes >= (6 + 8) * 8, "{bytes} bytes of table");
        let table = std::ptr::from_ref(&ACP_METHODS).cast::<*const ()>();
        let mut seen = Vec::new();
        for index in 6..6 + 8 {
            // SAFETY: a `repr(C)` table of function pointers, of at least this many.
            let entry = unsafe { table.add(index).read() };
            assert!(!entry.is_null(), "entry {index}");
            assert!(!seen.contains(&entry), "entry {index} repeats");
            seen.push(entry);
            type Spare = extern "system" fn(*mut Acp) -> HRESULT;
            // SAFETY: a spare entry, which takes the object and returns a result.
            let spare: Spare = unsafe { std::mem::transmute(entry) };
            assert_eq!(
                spare(std::ptr::null_mut()),
                crate::modules::xasync::E_NOTIMPL
            );
        }
    }

    #[test]
    fn heap_maps_every_byte_of_a_block() {
        let _serial = lock(&CONTEXT_TESTS);
        let (mut ptr, mut apu) = (std::ptr::null_mut(), 0);
        assert_eq!(ApuAlloc(&mut ptr, &mut apu, 0x100, 128, 1), S_OK);
        assert!(apu != 0 && apu.is_multiple_of(128));
        let inner = ptr.cast::<u8>().wrapping_add(0x40).cast_const().cast();
        assert_eq!(ApuMapVirtualAddress(inner), apu + 0x40);
        assert!(ApuIsVirtualAddressValid(ptr, 128));
        assert_eq!(heap_unmap(apu + 4), Some(ptr.cast::<u8>().wrapping_add(4)));
        ApuFree(ptr);
        assert_eq!(ApuMapVirtualAddress(ptr), 0);
        assert_eq!(ApuAlloc(&mut ptr, &mut apu, 0x100, 6, 1), E_INVALIDARG);
        assert_eq!(ApuAlloc(&mut ptr, &mut apu, 0x100, 16, 0), E_INVALIDARG);
        assert_eq!(ApuAlloc(&mut ptr, &mut apu, 0x100, 16, 3), E_INVALIDARG);
    }

    /// The context arrays and the heap exist once per process: tests that
    /// allocate from them run one at a time (a concurrent allocation could
    /// take a freed range a test expects back).
    static CONTEXT_TESTS: Mutex<()> = Mutex::new(());

    #[test]
    fn heap_reuses_freed_addresses() {
        let _serial = lock(&CONTEXT_TESTS);
        let (mut a, mut b, mut c) = (
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
        );
        let (mut apu_a, mut apu_b, mut apu_c) = (0, 0, 0);
        assert_eq!(ApuAlloc(&mut a, &mut apu_a, 0x1000, 0x1000, 1), S_OK);
        assert_eq!(ApuAlloc(&mut b, &mut apu_b, 0x1000, 0x1000, 1), S_OK);
        ApuFree(a);
        assert_eq!(ApuAlloc(&mut c, &mut apu_c, 0x800, 0x800, 1), S_OK);
        // The freed range is free again, whichever part `c` took.
        assert!(
            lock(&HEAP)
                .free
                .iter()
                .any(|(&s, &e)| s <= apu_a + 0x800 && apu_a + 0x1000 <= e)
                || apu_c == apu_a
        );
        assert_eq!(
            ApuMapApuAddress(apu_b + 8),
            b.cast::<u8>().wrapping_add(8).cast()
        );
        assert!(ApuMapApuAddress(0).is_null());
        assert_eq!(
            ApuCreateHeap(64 << 20, 0),
            0x8ACA_0001_u32 as i32,
            "too late"
        );
        ApuFree(b);
        ApuFree(c);
    }

    /// The state of each heap counts what was allocated from it. (Other
    /// tests share the heap, so the counts are lower bounds.)
    #[test]
    fn heap_state_counts_each_heap() {
        let _serial = lock(&CONTEXT_TESTS);
        let mut ptr = std::ptr::null_mut();
        assert_eq!(ApuAlloc(&mut ptr, std::ptr::null_mut(), 100, 64, 2), S_OK);
        let mut state = ApuHeapState::default();
        assert_eq!(ApuHeapGetState(&mut state, 2), S_OK);
        assert!(state.allocations >= 1 && state.bytes_allocated >= 100, "{state:?}");
        assert_eq!(ApuHeapGetState(&mut state, 3), E_INVALIDARG);
        assert_eq!(ApuHeapGetState(std::ptr::null_mut(), 1), E_INVALIDARG);
        assert_eq!(size_of::<ApuHeapState>(), 20);
        ApuFree(ptr);
    }

    /// Two packets of three silent mono frames each: a fixed one-subframe
    /// layout, no transmitted coefficients.
    fn silent_stream() -> Vec<u8> {
        let mut data = vec![0xffu8; 2 * xma::PACKET_BYTES];
        let mut put = |at: usize, value: u32, width: usize| {
            for i in 0..width {
                let (p, bit) = (at + i, (value >> (width - 1 - i)) & 1);
                data[p / 8] = (data[p / 8] & !(0x80 >> (p % 8))) | ((bit as u8) << (7 - p % 8));
            }
        };
        for packet in 0..2 {
            let base = packet * xma::PACKET_BYTES * 8;
            put(base, 3 << 26, 32);
            for frame in 0..3 {
                let at = base + 32 + frame * 31;
                put(at, 31, 15); // length
                put(at + 15, 0b10, 2); // fixed layout, one 512-sample subframe
                put(at + 17, 0, 8 + 1 + 3 + 2); // gain, no trim, empty subframe
            }
        }
        data
    }

    fn observed_context(index: u32) -> ContextWords {
        let xma = xma();
        let ring = lock(&xma.slots[index as usize].ring);
        xma.context(index).unwrap().snapshot(&ring)
    }

    fn set_context_field(index: u32, word: usize, shift: u32, bits: u32, value: u32) {
        let xma = xma();
        let _ring = lock(&xma.slots[index as usize].ring);
        xma.context(index).unwrap().set_field(word, shift, bits, value);
    }

    /// Run real decoding while the mixer's read command updates the same
    /// context. Also run this under ThreadSanitizer: progress alone does
    /// not detect unsynchronized volatile reads/writes of shared words.
    #[test]
    fn xma_decode_and_mixer_reads_share_context_safely() {
        let _serial = lock(&CONTEXT_TESTS);
        let mut words = [0u32; 16];
        let (mut input, mut input_apu) = (std::ptr::null_mut(), 0);
        assert_eq!(ApuAlloc(&mut input, &mut input_apu, 0x1000, 0x800, 1), S_OK);
        let stream = silent_stream();
        // SAFETY: the input allocation holds both packets.
        unsafe { std::ptr::copy_nonoverlapping(stream.as_ptr(), input.cast(), stream.len()) };
        let (mut output, mut output_apu) = (std::ptr::null_mut(), 0);
        assert_eq!(ApuAlloc(&mut output, &mut output_apu, 4 * BLOCK_BYTES as u32, 256, 2), S_OK);
        let mut voice = queued_voice(0);
        voice.ended = false;
        let state = std::sync::Arc::new(Xma {
            array: words.as_mut_ptr() as usize,
            slots: vec![Slot {
                voice: Mutex::new(Some(voice)),
                ring: Mutex::new(Taken::default()),
                state: AtomicU8::new(SLOT_ACTIVE),
            }],
        });
        let context = state.context(0).unwrap();
        context.set(0, 2 | 20 << 12 | 1 << 20 | 4 << 22);
        context.set(1, 1 << 31 | 3 << 27);
        context.set(2, 32);
        context.set(3, 32);
        context.set(4, 63);
        context.set(5, input_apu);
        context.set(7, output_apu);
        let start = std::sync::Arc::new(std::sync::Barrier::new(2));
        let decoder = state.clone();
        let decoder_start = start.clone();
        let worker = std::thread::spawn(move || {
            decoder_start.wait();
            let mut busy = Vec::new();
            for _ in 0..1000 {
                decoder.pump(&mut busy);
                #[cfg(feature = "diagnostics")]
                voice_log(&decoder);
                std::thread::yield_now();
            }
        });
        start.wait();
        for _ in 0..1000 {
            state.advance_read(0, 1);
            std::thread::yield_now();
        }
        worker.join().unwrap();
        assert_eq!(lock(&state.slots[0].ring).blocks, 1000);
        assert!(lock(&state.slots[0].voice).as_ref().unwrap().trace.frames > 0);
        ApuFree(input);
        ApuFree(output);
    }

    #[test]
    fn xma_snapshot_keeps_format_and_merges_only_changed_fields() {
        let _serial = lock(&CONTEXT_TESTS);
        let mut words = [0u32; 16];
        let state = Xma { array: words.as_mut_ptr() as usize, slots: vec![Slot::default()] };
        let context = state.context(0).unwrap();
        context.set(0, 2 | 1 << 20 | 4 << 22 | 3 << 27);
        // Input 1 size, loop end/start skips, initial skip, 48 kHz stereo;
        // the output starts full (writable is clear).
        context.set(1, 3 | 2 << 12 | 5 << 17 | 2 << 24 | 3 << 27 | 1 << 29);
        let mut decoding = DecoderContext::new(context, &state.slots[0].ring);
        // The snapshot is alive, but holds no ring guard: the mixer can
        // free a block and set writable immediately.
        state.advance_read(0, 1);
        {
            let _ring = lock(&state.slots[0].ring);
            // Model live changes after the snapshot was taken.
            context.set_field(0, 0, 12, 9);
            context.set_field(0, 27, 5, 2);
        }
        decoding.set_field(0, 20, 1, 0);
        let live = context.snapshot(&lock(&state.slots[0].ring));
        assert_eq!(decoding.channels(), 2);
        assert_eq!(decoding.rate(), 48_000);
        assert_eq!(decoding.field(1, 0, 12), 3);
        assert_eq!(decoding.field(1, 12, 2), 2);
        assert_eq!(decoding.field(1, 17, 3), 5);
        assert_eq!(decoding.field(1, 24, 3), 2);
        assert_eq!(decoding.field(1, 31, 1), 0, "format reads use the private snapshot");
        assert_eq!(live.field(1, 31, 1), 1, "the mixer's update survives");
        assert_eq!(live.field(9, 0, 5), 1);
        assert_eq!(live.field(0, 20, 1), 0, "decoder change was applied");
        assert_eq!(live.field(0, 0, 12), 9, "unrelated live fields were not overwritten");
        assert_eq!(live.field(0, 27, 5), 2);
    }

    #[test]
    fn xma_publication_uses_the_live_read_position() {
        let _serial = lock(&CONTEXT_TESTS);
        let mut words = [0u32; 16];
        let state = Xma { array: words.as_mut_ptr() as usize, slots: vec![Slot::default()] };
        let context = state.context(0).unwrap();
        context.set(0, 4 << 22 | 3 << 27);
        context.set(1, 1 << 31);
        let ring = &state.slots[0].ring;
        let decoding = DecoderContext::new(context, ring);
        assert_eq!(decoding.field(9, 0, 5), 0);
        // A write wrapping to 0 would fill the ring against the snapshot's
        // old read position. A mixer read during decoding makes room.
        state.advance_read(0, 1);
        publish(context, 4, 0, ring);
        let live = context.snapshot(&lock(ring));
        assert_eq!(live.field(0, 27, 5), 0);
        assert_eq!(live.field(9, 0, 5), 1);
        assert_eq!(live.field(1, 31, 1), 1, "do not lose the mixer's freed space");
        // Publication still marks a ring full when its LIVE positions meet.
        state.advance_read(0, 3);
        publish(context, 4, 0, ring);
        assert_eq!(context.snapshot(&lock(ring)).field(1, 31, 1), 0);
    }

    #[test]
    fn xma_read_commands_do_not_wait_for_decoder_state() {
        let _serial = lock(&CONTEXT_TESTS);
        let mut words = [0u32; 16];
        let state = std::sync::Arc::new(Xma {
            array: words.as_mut_ptr() as usize,
            slots: vec![Slot::default()],
        });
        let context = state.context(0).unwrap();
        context.set(0, 4 << 22);
        let decoding = lock(&state.slots[0].voice);
        let reader = state.clone();
        let (done, finished) = std::sync::mpsc::channel();
        let worker = std::thread::spawn(move || {
            reader.advance_read(0, 1);
            done.send(()).unwrap();
        });
        let completed = finished.recv_timeout(std::time::Duration::from_secs(5)).is_ok();
        // Always release/join before asserting, so a regression does not
        // leave a thread using the context after its storage is released.
        drop(decoding);
        worker.join().unwrap();
        assert!(completed, "the mixer waited for the decoder's voice lock");
        assert_eq!(context.field(9, 0, 5), 1);
        assert_eq!(context.field(1, 31, 1), 1);
        assert_eq!(lock(&state.slots[0].ring).blocks, 1);
    }

    fn queued_voice(blocks: usize) -> Voice {
        Voice {
            decoder: None,
            pcm: std::iter::repeat_n(0, blocks * SAMPLES_PER_BLOCK).collect(),
            scratch: Vec::new(),
            frame_buf: Vec::new(),
            skip: 0,
            ended: true,
            trace: Trace {
                since: Instant::now(),
                produced: 0,
                frames: 0,
                bad_frames: 0,
                peak: 0,
                ended_ms: None,
            },
        }
    }

    #[test]
    fn xma_visits_the_next_voice_before_refilling_the_first() {
        let _serial = lock(&CONTEXT_TESTS);
        let mut words = [0u32; 32];
        let state = std::sync::Arc::new(Xma {
            array: words.as_mut_ptr() as usize,
            slots: (0..2).map(|_| Slot {
                voice: Mutex::new(Some(queued_voice(4))),
                ring: Mutex::new(Taken::default()),
                state: AtomicU8::new(SLOT_ACTIVE),
            }).collect(),
        });
        let mut outputs = Vec::new();
        for i in 0..2 {
            let (mut output, mut apu) = (std::ptr::null_mut(), 0);
            assert_eq!(ApuAlloc(&mut output, &mut apu, 4 * BLOCK_BYTES as u32, 256, 2), S_OK);
            outputs.push(output);
            let context = state.context(i).unwrap();
            context.set(0, 4 << 22);
            context.set(1, 1 << 31);
            context.set(7, apu);
        }
        // Block voice 1. Voice 0 must publish only its first block before
        // the scheduler visits voice 1, regardless of CPU timing.
        let second = lock(&state.slots[1].voice);
        let decoder = state.clone();
        let worker = std::thread::spawn(move || decoder.pump(&mut Vec::new()));
        let deadline = Instant::now() + std::time::Duration::from_secs(5);
        let first = loop {
            let produced = state.slots[0].voice.try_lock().ok()
                .and_then(|v| v.as_ref().map(|v| v.trace.produced));
            if produced.is_some_and(|n| n > 0) || Instant::now() >= deadline {
                break produced;
            }
            std::thread::sleep(std::time::Duration::from_millis(1));
        };
        drop(second);
        worker.join().unwrap();
        outputs.into_iter().for_each(|p| ApuFree(p));
        assert_eq!(first, Some(SAMPLES_PER_BLOCK), "one voice filled before the next got a turn");
    }

    /// A read block past the end of the ring (6 on a ring of four) is block
    /// 2 of it: a stream that loops forever fills blocks 0 and 1 and the
    /// pass ends. It used to fill the ring for good, holding the voice.
    #[test]
    fn xma_read_blocks_past_the_ring_end_wrap() {
        let _serial = lock(&CONTEXT_TESTS);
        let mut request = ShapeContexts {
            counts: [0, 0, 0, 0, 4, 0],
            arrays: [std::ptr::null_mut(); 6],
            apu: [0; 6],
        };
        assert_eq!(AcpHalAllocateShapeContexts(&mut request), S_OK);
        let context = Context(request.arrays[4].cast::<u32>().wrapping_add(16));
        let (mut input, mut input_apu) = (std::ptr::null_mut(), 0);
        assert_eq!(ApuAlloc(&mut input, &mut input_apu, 0x1000, 0x800, 1), S_OK);
        let stream = silent_stream();
        // SAFETY: two packets were allocated.
        unsafe { std::ptr::copy_nonoverlapping(stream.as_ptr(), input.cast(), stream.len()) };
        let (mut output, mut output_apu) = (std::ptr::null_mut(), 0);
        assert_eq!(
            ApuAlloc(&mut output, &mut output_apu, 0x400, 0x100, 2),
            S_OK
        );
        // SAFETY: the ring was just allocated.
        unsafe { output.cast::<u8>().write_bytes(0x55, 0x400) };

        // As in `xma_contexts_decode_into_their_output_rings`, but looping
        // forever from the first frame to the last, and read block 6.
        context.set(0, 2 | 255 << 12 | 1 << 20 | 4 << 22);
        context.set(1, 1 << 31 | 3 << 27);
        context.set(2, 32);
        context.set(3, 32);
        context.set(4, (xma::PACKET_BYTES * 8 + 32 + 2 * 31) as u32);
        context.set(5, input_apu);
        context.set(7, output_apu);
        context.set(9, 6);

        let mut acp = std::ptr::null_mut();
        assert_eq!(AcpHalCreate(&mut acp), S_OK);
        // SAFETY: just created.
        let m = unsafe { (*acp).vtable };
        assert_eq!((m.connect)(acp, 0x1000, 0x1000), S_OK);
        let submit = |command: u32, words: &[u32]| {
            assert_eq!(
                (m.submit)(acp, command, 0xf1, u32::MAX, words.as_ptr().cast(), 0),
                S_OK
            );
        };
        submit(ENABLE_XMA, &[1]);
        // A pass on a thread of its own (the decoding thread runs them too),
        // so that one that never ends fails this test instead of hanging it.
        let (done, passed) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            xma().pump(&mut Vec::new());
            let _ = done.send(());
        });
        let five = std::time::Duration::from_secs(5);
        let wait = || passed.recv_timeout(five).is_ok();
        let ended = wait();
        if !ended {
            // End it as a full ring would, to release the contexts below.
            set_context_field(1, 1, 31, 1, 0);
            assert!(wait(), "the XMA pass did not end on a full ring either");
        }
        let words = observed_context(1);
        let (write, writable) = (words.field(0, 27, 5), words.field(1, 31, 1));
        // SAFETY: the ring.
        let ring = unsafe { std::slice::from_raw_parts(output.cast::<u8>(), 0x400) }.to_vec();

        submit(DISABLE_XMA, &[1]);
        (m.release)(acp);
        ApuFree(input);
        ApuFree(output);
        assert_eq!(AcpHalReleaseShapeContexts(), S_OK);
        assert!(ended, "the XMA pass never ended");
        // Blocks 0 and 1 written (silence), 2 and 3 left for the title.
        assert_eq!((write, writable), (2, 0));
        assert!(ring[..0x200].iter().all(|&b| b == 0));
        assert!(ring[0x200..].iter().all(|&b| b == 0x55));
    }

    /// A write block past the end of the ring (6 on a ring of four) is block
    /// 2 of it: blocks 2, 3 and 0 are filled, up to the read block (1). It
    /// used to write block 6 first, past the ring's end.
    #[test]
    fn xma_write_blocks_past_the_ring_end_wrap() {
        let _serial = lock(&CONTEXT_TESTS);
        let mut request = ShapeContexts {
            counts: [0, 0, 0, 0, 4, 0],
            arrays: [std::ptr::null_mut(); 6],
            apu: [0; 6],
        };
        assert_eq!(AcpHalAllocateShapeContexts(&mut request), S_OK);
        let context = Context(request.arrays[4].cast::<u32>().wrapping_add(16));
        let (mut input, mut input_apu) = (std::ptr::null_mut(), 0);
        assert_eq!(ApuAlloc(&mut input, &mut input_apu, 0x1000, 0x800, 1), S_OK);
        let stream = silent_stream();
        // SAFETY: two packets were allocated.
        unsafe { std::ptr::copy_nonoverlapping(stream.as_ptr(), input.cast(), stream.len()) };
        let (mut output, mut output_apu) = (std::ptr::null_mut(), 0);
        assert_eq!(
            ApuAlloc(&mut output, &mut output_apu, 0x800, 0x100, 2),
            S_OK
        );
        // SAFETY: the allocation was just made: the ring (four blocks) and a guard
        // area after it, which the pass must not touch.
        unsafe { output.cast::<u8>().write_bytes(0x55, 0x800) };

        // As in `xma_contexts_decode_into_their_output_rings`, but looping
        // forever from the first frame to the last; write block 6, read block 1.
        context.set(0, 2 | 255 << 12 | 1 << 20 | 4 << 22 | 6 << 27);
        context.set(1, 1 << 31 | 3 << 27);
        context.set(2, 32);
        context.set(3, 32);
        context.set(4, (xma::PACKET_BYTES * 8 + 32 + 2 * 31) as u32);
        context.set(5, input_apu);
        context.set(7, output_apu);
        context.set(9, 1);

        let mut acp = std::ptr::null_mut();
        assert_eq!(AcpHalCreate(&mut acp), S_OK);
        // SAFETY: just created.
        let m = unsafe { (*acp).vtable };
        assert_eq!((m.connect)(acp, 0x1000, 0x1000), S_OK);
        let submit = |command: u32, words: &[u32]| {
            assert_eq!(
                (m.submit)(acp, command, 0xf1, u32::MAX, words.as_ptr().cast(), 0),
                S_OK
            );
        };
        submit(ENABLE_XMA, &[1]);
        // A pass on a thread of its own (the decoding thread runs them too),
        // so that one that never ends fails this test instead of hanging it.
        let (done, passed) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            xma().pump(&mut Vec::new());
            let _ = done.send(());
        });
        let five = std::time::Duration::from_secs(5);
        let wait = || passed.recv_timeout(five).is_ok();
        let ended = wait();
        if !ended {
            // End it as a full ring would, to release the contexts below.
            set_context_field(1, 1, 31, 1, 0);
            assert!(wait(), "the XMA pass did not end on a full ring either");
        }
        let words = observed_context(1);
        let (write, writable) = (words.field(0, 27, 5), words.field(1, 31, 1));
        // SAFETY: the ring.
        let ring = unsafe { std::slice::from_raw_parts(output.cast::<u8>(), 0x800) }.to_vec();

        submit(DISABLE_XMA, &[1]);
        (m.release)(acp);
        ApuFree(input);
        ApuFree(output);
        assert_eq!(AcpHalReleaseShapeContexts(), S_OK);
        assert!(ended, "the XMA pass never ended");
        // Blocks 2, 3 and 0 written (silence), 1 left for the title, and
        // nothing past the ring.
        assert_eq!((write, writable), (1, 0));
        assert!(ring[0x400..].iter().all(|&b| b == 0x55), "written past the ring");
        let block = |n: usize| &ring[n * 0x100..(n + 1) * 0x100];
        assert!([0, 2, 3].iter().all(|&n| block(n).iter().all(|&b| b == 0)));
        assert!(block(1).iter().all(|&b| b == 0x55));
    }

    #[test]
    fn xma_contexts_decode_into_their_output_rings() {
        let _serial = lock(&CONTEXT_TESTS);
        let mut request = ShapeContexts {
            counts: [0, 0, 0, 0, 4, 0],
            arrays: [std::ptr::null_mut(); 6],
            apu: [0; 6],
        };
        assert_eq!(AcpHalAllocateShapeContexts(&mut request), S_OK);
        let context = Context(request.arrays[4].cast::<u32>().wrapping_add(16));

        let (mut input, mut input_apu) = (std::ptr::null_mut(), 0);
        assert_eq!(ApuAlloc(&mut input, &mut input_apu, 0x1000, 0x800, 1), S_OK);
        let stream = silent_stream();
        // SAFETY: two packets were allocated.
        unsafe { std::ptr::copy_nonoverlapping(stream.as_ptr(), input.cast(), stream.len()) };
        let (mut output, mut output_apu) = (std::ptr::null_mut(), 0);
        assert_eq!(
            ApuAlloc(&mut output, &mut output_apu, 0x400, 0x100, 2),
            S_OK
        );
        // SAFETY: the ring was just allocated.
        unsafe { output.cast::<u8>().write_bytes(0x55, 0x400) };

        // As the title sets one up: two packets, input 0 valid, a ring of
        // four blocks, writable, 48 kHz mono, reading from the first frame.
        context.set(0, 2 | 1 << 20 | 4 << 22);
        context.set(1, 1 << 31 | 3 << 27);
        context.set(2, 32);
        context.set(5, input_apu);
        context.set(7, output_apu);

        let mut acp = std::ptr::null_mut();
        assert_eq!(AcpHalCreate(&mut acp), S_OK);
        // SAFETY: just created.
        let m = unsafe { (*acp).vtable };
        assert_eq!((m.connect)(acp, 0x1000, 0x1000), S_OK);
        let submit = |command: u32, words: &[u32]| {
            assert_eq!(
                (m.submit)(acp, command, 0xf1, u32::MAX, words.as_ptr().cast(), 0),
                S_OK
            );
        };
        submit(ENABLE_XMA, &[1]);
        xma().pump(&mut Vec::new());
        // Full: all four blocks written (silence), the write block wrapped
        // onto the read block, and the ring no longer writable.
        assert_eq!(observed_context(1).field(0, 27, 5), 0);
        assert_eq!(observed_context(1).field(1, 31, 1), 0);
        // SAFETY: the ring.
        let ring = unsafe { std::slice::from_raw_parts(output.cast::<u8>(), 0x400) };
        assert!(ring.iter().all(|&b| b == 0));

        // Read four blocks at a time until the input has run out and the
        // ring keeps room (the decoding thread may fill it too).
        for _ in 0..20 {
            submit(ADVANCE_XMA_READ, &[1, 4]);
            xma().pump(&mut Vec::new());
            let words = observed_context(1);
            if words.field(2, 31, 1) == 1 && words.field(1, 31, 1) == 1 {
                break;
            }
        }
        // Six frames and the flushed tail: 3,328 samples, 26 blocks.
        let produced = |x: &Xma| lock(&x.slots[1].voice).as_ref().map(|v| v.trace.produced);
        assert_eq!(produced(&xma()), Some(26 * SAMPLES_PER_BLOCK));
        assert_eq!(observed_context(1).field(0, 20, 2), 0, "input used up");
        assert_eq!(observed_context(1).field(2, 26, 5), INPUT_INVALID);

        // A count near `u32::MAX` wraps the read block like any other
        // (3 + 0xffff_ffff blocks on a ring of four is block 2); the sum
        // used to overflow.
        set_context_field(1, 9, 0, 5, 3);
        submit(ADVANCE_XMA_READ, &[1, u32::MAX]);
        assert_eq!(observed_context(1).field(9, 0, 5), 2);

        // Refill the other input without disabling the voice. The next
        // block must take a fresh snapshot, notice the new valid bit and
        // packet count, and clear the old input-exhaustion flags.
        {
            let state = xma();
            let _ring = lock(&state.slots[1].ring);
            context.set(6, input_apu);
            context.set_field(1, 0, 12, 2);
            context.set_field(0, 21, 1, 1);
        }
        xma().pump(&mut Vec::new());
        assert!(produced(&xma()).unwrap() > 26 * SAMPLES_PER_BLOCK);
        let words = observed_context(1);
        assert_eq!(words.field(4, 31, 1), 1, "switched to the refilled input");
        assert_eq!(words.field(2, 26, 6), 0, "input exhaustion flags cleared");

        submit(DISABLE_XMA, &[1]);
        assert_eq!(produced(&xma()), None);
        (m.release)(acp);
        ApuFree(input);
        ApuFree(output);
        assert_eq!(AcpHalReleaseShapeContexts(), S_OK);
    }

    /// A context with an overlap buffer keeps its carry there when its
    /// input runs out, instead of flushing it; the next context of the voice
    /// goes on from it, once.
    #[test]
    fn consecutive_contexts_go_on_through_the_overlap_buffer() {
        let _serial = lock(&CONTEXT_TESTS);
        let (mut input, mut input_apu) = (std::ptr::null_mut(), 0);
        assert_eq!(ApuAlloc(&mut input, &mut input_apu, 0x1000, 0x800, 1), S_OK);
        let stream = silent_stream();
        // SAFETY: two packets were allocated.
        unsafe { std::ptr::copy_nonoverlapping(stream.as_ptr(), input.cast(), stream.len()) };
        let (mut overlap, mut overlap_apu) = (std::ptr::null_mut(), 0);
        assert_eq!(ApuAlloc(&mut overlap, &mut overlap_apu, 0x800, 0x100, 1), S_OK);

        let mut words = [0u32; 16];
        let context = Context(words.as_mut_ptr());
        // Two packets, input 0 valid, 48 kHz mono, an overlap buffer.
        context.set(0, 2 | 1 << 20 | 4 << 22);
        context.set(1, 1 << 31 | 3 << 27);
        context.set(2, 32);
        context.set(5, input_apu);
        context.set(8, overlap_apu);
        let mut voice = Voice {
            decoder: None,
            pcm: VecDeque::new(),
            scratch: Vec::new(),
            frame_buf: Vec::new(),
            skip: 0,
            ended: false,
            trace: Trace {
                since: Instant::now(),
                produced: 0,
                frames: 0,
                bad_frames: 0,
                peak: 0,
                ended_ms: None,
            },
        };
        let ring = Mutex::new(Taken::default());
        let mut decoding = DecoderContext::new(context, &ring);
        for _ in 0..32 {
            if !decode(&mut decoding, &mut voice) || voice.ended {
                break;
            }
        }
        assert!(voice.ended);
        // Six frames, and no tail: it went to the buffer.
        assert_eq!(voice.pcm.len(), 6 * xma::FRAME_SAMPLES);
        // SAFETY: the buffer just allocated.
        let kept = unsafe { std::slice::from_raw_parts(overlap.cast::<u8>(), carry_bytes(1)) };
        assert_eq!((&kept[..4], kept[4]), (&CARRY_TAG[..], 1));

        // The next context, given the same buffer, goes on from it; once.
        let mut next = [0u32; 16];
        let following = Context(next.as_mut_ptr());
        following.set(1, 3 << 27);
        following.set(8, overlap_apu);
        let following = following.snapshot(&lock(&ring));
        assert!(resume_carry(following, 1, following.rate()).is_some());
        assert!(resume_carry(following, 1, following.rate()).is_none(), "gone on from once");
        // A context of other channels does not take it.
        save_carry(decoding.words, voice.decoder.as_ref().unwrap());
        assert!(resume_carry(following, 2, 48_000).is_none());
        ApuFree(input);
        ApuFree(overlap);
    }

    /// A loop over the first two frames, which ends after the second
    /// frame's second subframe and starts two subframes into the first.
    /// Each end of the loop is cut in its own frame.
    #[test]
    fn a_loop_skips_subframes_of_its_first_frame() {
        let _serial = lock(&CONTEXT_TESTS);
        let (mut input, mut input_apu) = (std::ptr::null_mut(), 0);
        assert_eq!(ApuAlloc(&mut input, &mut input_apu, 0x1000, 0x800, 1), S_OK);
        let stream = silent_stream();
        // SAFETY: two packets were allocated.
        unsafe { std::ptr::copy_nonoverlapping(stream.as_ptr(), input.cast(), stream.len()) };

        // Frames start at bits 32, 63 and 94 of each packet.
        let (first, second, third) = (32, 63, 94);
        let (end_subframe, skip_subframes) = (1, 2);
        let mut words = [0u32; 16];
        let context = Context(words.as_mut_ptr());
        // Two packets, one loop, input 0 valid; 48 kHz mono.
        context.set(0, 2 | 1 << 12 | 1 << 20 | 4 << 22);
        context.set(
            1,
            1 << 31 | 3 << 27 | end_subframe << 12 | skip_subframes << 17,
        );
        context.set(2, first);
        context.set(3, first);
        context.set(4, second);
        context.set(5, input_apu);
        let mut voice = Voice {
            decoder: None,
            pcm: VecDeque::new(),
            scratch: Vec::new(),
            frame_buf: Vec::new(),
            skip: 0,
            ended: false,
            trace: Trace {
                since: Instant::now(),
                produced: 0,
                frames: 0,
                bad_frames: 0,
                peak: 0,
                ended_ms: None,
            },
        };
        let ring = Mutex::new(Taken::default());
        let mut decoding = DecoderContext::new(context, &ring);
        let mut step = |expect_next: u32| {
            let before = voice.pcm.len();
            assert!(decode(&mut decoding, &mut voice));
            assert_eq!(context.field(2, 0, 26), expect_next);
            voice.pcm.len() - before
        };
        let subframe = xma::SUBFRAME_SAMPLES;
        // Before the loop: the first frame whole.
        assert_eq!(step(second), 4 * subframe);
        // The loop's last frame: its first two subframes, then back.
        assert_eq!(step(first), 2 * subframe, "the loop's last frame");
        assert_eq!(context.field(0, 12, 8), 0, "one loop, taken");
        // The loop's first frame again: without its first two subframes.
        assert_eq!(step(second), 2 * subframe, "the loop's first frame");
        // No loops left: both frames whole, and on to the third.
        assert_eq!(step(third), 4 * subframe);
        ApuFree(input);
    }

    #[test]
    fn full_message_queues_count_drops() {
        let mut acp = std::ptr::null_mut();
        assert_eq!(AcpHalCreate(&mut acp), S_OK);
        // SAFETY: just created.
        let m = unsafe { (*acp).vtable };
        assert_eq!((m.connect)(acp, 16, 2), S_OK);
        let mask = COMMAND_COMPLETED;
        assert_eq!(
            (m.submit)(
                acp,
                REGISTER_MESSAGES,
                0,
                u32::MAX,
                (&raw const mask).cast(),
                0
            ),
            S_OK
        );
        for id in 1..=4 {
            assert_eq!((m.submit)(acp, 12, id, u32::MAX, std::ptr::null(), 0), S_OK);
        }
        assert_eq!((m.message_count)(acp), 2);
        let mut message = Message {
            kind: 0,
            dropped: 0,
            usec: 0,
            data: [0; 16],
        };
        assert!((m.pop_message)(acp, &mut message) && (m.pop_message)(acp, &mut message));
        assert_eq!((m.submit)(acp, 12, 5, u32::MAX, std::ptr::null(), 0), S_OK);
        assert!((m.pop_message)(acp, &mut message));
        let dropped = message.dropped;
        assert_eq!(dropped, 2);
        (m.release)(acp);
    }

    #[test]
    fn startup_as_fmod_does_it() {
        let _serial = lock(&CONTEXT_TESTS);
        // Context arrays: rate conversion, DMA and XMA.
        let mut request = ShapeContexts {
            counts: [0x200, 0, 0, 0x400, 0x200, 0],
            arrays: [std::ptr::null_mut(); 6],
            apu: [0; 6],
        };
        assert_eq!(size_of::<ShapeContexts>(), 0x60);
        assert_eq!(AcpHalAllocateShapeContexts(&mut request), S_OK);
        let arrays = request.arrays;
        assert!(!arrays[0].is_null() && !arrays[3].is_null() && !arrays[4].is_null());
        assert!(arrays[1].is_null());
        // SAFETY: 0x200 rate-conversion contexts of 32 bytes were allocated.
        unsafe { arrays[0].cast::<u8>().write_bytes(0, 0x200 << 5) };

        // Connect, register every message but frame starts, then wait for
        // the registration to be acknowledged.
        let mut acp = std::ptr::null_mut();
        assert_eq!(AcpHalCreate(&mut acp), S_OK);
        // SAFETY: just created.
        let m = unsafe { (*acp).vtable };
        assert_eq!((m.connect)(acp, 0x804, 0x804), S_OK);
        let mask = 0xfe_u32;
        let data = (&raw const mask).cast();
        assert_eq!(
            (m.submit)(acp, REGISTER_MESSAGES, 1, u32::MAX, data, 0),
            S_OK
        );
        let mut message = Message {
            kind: 0,
            dropped: 0,
            usec: 0,
            data: [0; 16],
        };
        assert!((m.pop_message)(acp, &mut message));
        let (kind, dropped) = (message.kind, message.dropped);
        assert_eq!((kind, dropped), (COMMAND_COMPLETED, 0));
        assert_eq!(
            u64::from_le_bytes(message.data[4..12].try_into().unwrap()),
            1
        );
        assert!(!(m.pop_message)(acp, &mut message));
        assert_eq!((m.disconnect)(acp), S_OK);
        assert_eq!((m.message_count)(acp), 1, "disconnected");
        (m.release)(acp);
        assert_eq!(AcpHalReleaseShapeContexts(), S_OK);
    }

    #[test]
    fn step_copies_wrapped_pcm_ring_via_as_slices() {
        let _serial = lock(&CONTEXT_TESTS);
        let (mut output, mut output_apu) = (std::ptr::null_mut(), 0);
        assert_eq!(ApuAlloc(&mut output, &mut output_apu, 0x400, 0x100, 2), S_OK);

        let mut words = [0u32; 16];
        let context = Context(words.as_mut_ptr());
        // 2 output blocks, writable, 48 kHz mono, no valid input (ended=true tail drain).
        context.set(0, 2 << 22);
        context.set(1, 1 << 31 | 3 << 27);
        context.set(7, output_apu);
        context.set(9, 1);

        let mut pcm = VecDeque::with_capacity(SAMPLES_PER_BLOCK + 16);
        let cap = pcm.capacity();
        let keep_first = 16usize;
        let pop_count = cap - 32;
        for _ in 0..pop_count {
            pcm.push_back(0);
        }
        for i in 0..keep_first as i16 {
            pcm.push_back((i - 64) * 10);
        }
        for _ in 0..pop_count {
            pcm.pop_front();
        }
        for i in keep_first as i16..SAMPLES_PER_BLOCK as i16 {
            pcm.push_back((i - 64) * 10);
        }
        let (s0, s1) = pcm.as_slices();
        assert!(!s0.is_empty() && !s1.is_empty(), "expected wrapped VecDeque slices");

        let mut voice = Voice {
            decoder: None,
            pcm,
            scratch: Vec::new(),
            frame_buf: Vec::new(),
            skip: 0,
            ended: true,
            trace: Trace {
                since: Instant::now(),
                produced: 0,
                frames: 0,
                bad_frames: 0,
                peak: 0,
                ended_ms: None,
            },
        };
        let ring = Mutex::new(Taken::default());
        assert!(step(context, &mut voice, &ring));
        assert!(voice.pcm.is_empty());
        assert_eq!(voice.trace.peak, 640);
        // SAFETY: output holds at least one 256-byte block.
        let written = unsafe { std::slice::from_raw_parts(output.cast::<u8>(), BLOCK_BYTES) };
        for (i, chunk) in written.as_chunks::<2>().0.iter().enumerate() {
            assert_eq!(i16::from_le_bytes(*chunk), (i as i16 - 64) * 10);
        }
        ApuFree(output);
    }

    #[test]
    fn shape_context_sizes_and_acp_error_codes_match_gdk() {
        let _serial = lock(&CONTEXT_TESTS);
        assert_eq!(AcpHalReleaseShapeContexts(), ACP_E_NOT_ALLOCATED);
        let mut request = ShapeContexts {
            counts: [4, 2, 3, 5, 1, 6],
            arrays: [std::ptr::null_mut(); 6],
            apu: [0; 6],
        };
        assert_eq!(AcpHalAllocateShapeContexts(&mut request), S_OK);
        assert_eq!(
            AcpHalAllocateShapeContexts(&mut request),
            ACP_E_ALREADY_ALLOCATED
        );
        // Check exact GDK sizeof(SHAPE_*_CONTEXT) allocations inside the APU heap.
        for (i, expected) in [32usize, 160, 32, 16, 64, 32].iter().enumerate() {
            assert!(heap_bytes(request.apu[i], request.counts[i] as usize * expected).is_some());
        }
        assert_eq!(AcpHalReleaseShapeContexts(), S_OK);

        let mut acp = std::ptr::null_mut();
        assert_eq!(AcpHalCreate(&mut acp), S_OK);
        // SAFETY: just created.
        let m = unsafe { (*acp).vtable };
        assert_eq!((m.disconnect)(acp), ACP_E_NOT_CONNECTED);
        assert!(!(m.pop_message)(acp, std::ptr::null_mut()));
        (m.release)(acp);
    }

    #[test]
    fn xma_update_commands_update_context_fields_per_gdk() {
        let _serial = lock(&CONTEXT_TESTS);
        let mut request = ShapeContexts {
            counts: [0, 0, 0, 0, 2, 0],
            arrays: [std::ptr::null_mut(); 6],
            apu: [0; 6],
        };
        assert_eq!(AcpHalAllocateShapeContexts(&mut request), S_OK);
        let mut acp = std::ptr::null_mut();
        assert_eq!(AcpHalCreate(&mut acp), S_OK);
        // SAFETY: just created.
        let m = unsafe { (*acp).vtable };
        assert_eq!((m.connect)(acp, 64, 64), S_OK);

        // Allocate a staging SHAPE_XMA_CONTEXT + entry array in the APU heap.
        let (mut stage, mut stage_apu) = (std::ptr::null_mut(), 0);
        assert_eq!(ApuAlloc(&mut stage, &mut stage_apu, 64, 64, 1), S_OK);
        let src = Context(stage.cast());
        src.set(0, 7 | (3 << 12) | (0b10 << 20) | (8 << 22) | (2 << 27));
        src.set(
            1,
            5 | (2 << 12) | (3 << 17) | (4 << 20) | (1 << 24) | (2 << 27) | (1 << 29) | (1 << 31),
        );
        src.set(2, 0x1234);
        src.set(3, 0x2345);
        src.set(4, 0x3456 | (0x15 << 26) | (1 << 31));
        src.set(5, 0x1111_0000);
        src.set(6, 0x2222_0000);
        src.set(7, 0x3333_0000);
        src.set(8, 0x4444_0000);
        src.set(9, 5);

        // 1) ACP_COMMAND_TYPE_UPDATE_XMA_CONTEXT (14) with full mask (0x01ff_ffff).
        let cmd14 = [0u32, 0x01ff_ffff, stage_apu];
        assert_eq!(
            (m.submit)(
                acp,
                UPDATE_XMA_CONTEXT,
                0,
                u32::MAX,
                cmd14.as_ptr().cast(),
                0
            ),
            S_OK
        );
        let w = observed_context(0);
        assert_eq!(w.field(0, 0, 12), 7);
        assert_eq!(w.field(0, 12, 8), 3);
        assert_eq!(w.field(0, 20, 2), 0b10);
        assert_eq!(w.field(0, 22, 5), 8);
        assert_eq!(w.field(0, 27, 5), 2);
        assert_eq!(w.field(1, 0, 12), 5);
        assert_eq!(w.field(1, 12, 2), 2);
        assert_eq!(w.field(1, 17, 3), 3);
        assert_eq!(w.field(1, 20, 4), 4);
        assert_eq!(w.field(1, 24, 3), 1);
        assert_eq!(w.channels(), 2);
        assert_eq!(w.rate(), 44_100);
        assert_eq!(w.field(1, 31, 1), 1);
        assert_eq!(w.field(2, 0, 26), 0x1234);
        assert_eq!(w.field(3, 0, 26), 0x2345);
        assert_eq!(w.field(4, 0, 26), 0x3456);
        assert_eq!(w.field(4, 26, 5), 0x15);
        assert_eq!(w.field(4, 31, 1), 1);
        assert_eq!(w.get(5), 0x1111_0000);
        assert_eq!(w.get(6), 0x2222_0000);
        assert_eq!(w.get(7), 0x3333_0000);
        assert_eq!(w.get(8), 0x4444_0000);
        assert_eq!(w.field(9, 0, 5), 5);

        // 2) ACP_COMMAND_TYPE_UPDATE_XMA_READ_BUFFER (19): updates buffer 0 and sets valid bit 0.
        let cmd19 = [0u32, 0, 12, 1, 1, 0x5555_0800];
        assert_eq!(
            (m.submit)(
                acp,
                UPDATE_XMA_READ_BUFFER,
                0,
                u32::MAX,
                cmd19.as_ptr().cast(),
                0
            ),
            S_OK
        );
        let w = observed_context(0);
        assert_eq!(w.field(0, 0, 12), 12);
        assert_eq!(w.get(5), 0x5555_0800);
        assert_eq!(w.field(0, 20, 2), 0b11);

        // 3) ACP_COMMAND_TYPE_UPDATE_XMA_CONTEXTS (27) with indirect index.
        let (mut entries_ptr, mut entries_apu) = (std::ptr::null_mut(), 0);
        let (mut idx_ptr, mut idx_apu) = (std::ptr::null_mut(), 0);
        assert_eq!(
            ApuAlloc(&mut entries_ptr, &mut entries_apu, 40, 16, 1),
            S_OK
        );
        assert_eq!(ApuAlloc(&mut idx_ptr, &mut idx_apu, 4, 4, 1), S_OK);
        let mut entry = [0u8; 20];
        entry[0..4].copy_from_slice(&1u32.to_le_bytes()); // contextIndex = 1
        entry[4..8].copy_from_slice(&0xAAAA_0000u32.to_le_bytes());
        entry[8..12].copy_from_slice(&0xBBBB_0000u32.to_le_bytes());
        entry[12..14].copy_from_slice(&9u16.to_le_bytes());
        entry[14..16].copy_from_slice(&11u16.to_le_bytes());
        entry[16..18].copy_from_slice(&7u16.to_le_bytes());
        entry[18..20].copy_from_slice(&0b01u16.to_le_bytes());
        // SAFETY: allocated 40 bytes and 4 bytes in APU heap.
        unsafe {
            std::ptr::copy_nonoverlapping(entry.as_ptr(), entries_ptr.cast::<u8>().add(20), 20);
            idx_ptr.cast::<u16>().write(1);
        }
        set_context_field(1, 0, 20, 2, 0b10); // OR'd with 0b01 -> 0b11
        let cmd27 = [2u32, entries_apu, 1, idx_apu];
        assert_eq!(
            (m.submit)(
                acp,
                UPDATE_XMA_CONTEXTS,
                0,
                u32::MAX,
                cmd27.as_ptr().cast(),
                0
            ),
            S_OK
        );
        let w1 = observed_context(1);
        assert_eq!(w1.get(5), 0xAAAA_0000);
        assert_eq!(w1.get(6), 0xBBBB_0000);
        assert_eq!(w1.field(0, 0, 12), 9);
        assert_eq!(w1.field(1, 0, 12), 11);
        assert_eq!(w1.field(9, 0, 5), 7);
        assert_eq!(w1.field(0, 20, 2), 0b11);

        ApuFree(stage);
        ApuFree(entries_ptr);
        ApuFree(idx_ptr);
        (m.release)(acp);
        assert_eq!(AcpHalReleaseShapeContexts(), S_OK);
    }

    #[test]
    fn xma_cross_buffer_frame_waits_on_invalid_second_buffer_and_decodes_when_valid() {
        let _serial = lock(&CONTEXT_TESTS);
        let put_bits = |buf: &mut [u8], at: usize, value: u32, width: usize| {
            for i in 0..width {
                let (p, bit) = (at + i, (value >> (width - 1 - i)) & 1);
                buf[p / 8] = (buf[p / 8] & !(0x80 >> (p % 8))) | ((bit as u8) << (7 - p % 8));
            }
        };

        // Construct a frame that starts near the end of buffer 0 (1 packet) and spans
        // across into packet 0 of buffer 1 (1 packet), followed by another frame in buffer 1.
        let mut buf0 = vec![0xffu8; xma::PACKET_BYTES];
        let mut buf1 = vec![0xffu8; xma::PACKET_BYTES];
        let start_in_buf0 = xma::PACKET_BYTES * 8 - 16; // 16 bits left in buf0
        let first_in_buf0 = start_in_buf0 - 32;
        let span_len = 31usize;
        let tail_bits_in_buf1 = span_len - 16; // 15 bits in buf1 after its 32-bit header
        // Buf0: 1 frame starting at first_in_buf0, length 31 (crosses 15 bits into buf1).
        put_bits(&mut buf0, 0, (1 << 26) | ((first_in_buf0 as u32) << 11), 32);
        put_bits(&mut buf0, start_in_buf0, span_len as u32, 15);
        put_bits(&mut buf0, start_in_buf0 + 15, 1, 1); // bit 0 of 0b10 in buf0
        // Buf1: header says 1 frame starting after tail_bits_in_buf1.
        put_bits(
            &mut buf1,
            0,
            (1 << 26) | ((tail_bits_in_buf1 as u32) << 11),
            32,
        );
        put_bits(&mut buf1, 32, 0, 15); // bit 1 of 0b10 + 14 zero bits in buf1
        let second_in_buf1 = 32 + tail_bits_in_buf1;
        put_bits(&mut buf1, second_in_buf1, 31, 15);
        put_bits(&mut buf1, second_in_buf1 + 15, 0b10, 2);
        put_bits(&mut buf1, second_in_buf1 + 17, 0, 14);

        let (mut in0, mut in0_apu) = (std::ptr::null_mut(), 0);
        let (mut in1, mut in1_apu) = (std::ptr::null_mut(), 0);
        assert_eq!(
            ApuAlloc(&mut in0, &mut in0_apu, xma::PACKET_BYTES as u32, 0x800, 1),
            S_OK
        );
        assert_eq!(
            ApuAlloc(&mut in1, &mut in1_apu, xma::PACKET_BYTES as u32, 0x800, 1),
            S_OK
        );
        // SAFETY: allocated 2048 bytes each.
        unsafe {
            std::ptr::copy_nonoverlapping(buf0.as_ptr(), in0.cast(), xma::PACKET_BYTES);
            std::ptr::copy_nonoverlapping(buf1.as_ptr(), in1.cast(), xma::PACKET_BYTES);
        }

        let mut words = [0u32; 16];
        let context = Context(words.as_mut_ptr());
        // Only buffer 0 valid initially; loopEndOffset set past buf0 to verify bounds check.
        context.set(0, 1 | (1 << 20) | (4 << 22));
        context.set(1, 1 | (1 << 31) | (3 << 27));
        context.set(2, 0);
        context.set(4, 100_000);
        context.set(5, in0_apu);
        context.set(6, in1_apu);

        let mut voice = Voice {
            decoder: None,
            pcm: VecDeque::new(),
            scratch: Vec::new(),
            frame_buf: Vec::new(),
            skip: 0,
            ended: false,
            trace: Trace {
                since: Instant::now(),
                produced: 0,
                frames: 0,
                bad_frames: 0,
                peak: 0,
                ended_ms: None,
            },
        };
        let ring = Mutex::new(Taken::default());
        let mut decoding = DecoderContext::new(context, &ring);

        // Buffer 1 is invalid: must set errorStatus=8 (CROSS_BOUNDARY_INVALID) and wait.
        assert!(!decode(&mut decoding, &mut voice));
        assert_eq!(context.field(2, 26, 5), CROSS_BOUNDARY_INVALID);
        assert_eq!(context.field(2, 31, 1), 1);
        assert_eq!(context.field(0, 20, 2), 0b01, "buffer 0 must stay valid");
        assert_eq!(voice.pcm.len(), 0);

        // Now mark buffer 1 valid and decode again: must clear error, decode spanning frame,
        // advance currentBuffer to 1, and position offsetRead at `second_in_buf1`.
        {
            let _ring = lock(&ring);
            context.set_field(0, 21, 1, 1);
        }
        let mut decoding = DecoderContext::new(context, &ring);
        assert!(decode(&mut decoding, &mut voice));
        assert_eq!(context.field(2, 26, 6), 0);
        assert_eq!(
            context.field(0, 20, 2),
            0b10,
            "buffer 0 consumed, buffer 1 still valid"
        );
        assert_eq!(context.field(4, 31, 1), 1, "switched to buffer 1");
        assert_eq!(context.field(2, 0, 26) as usize, second_in_buf1);
        assert_eq!(voice.pcm.len(), xma::FRAME_SAMPLES);

        // Next decode consumes the second frame in buffer 1 cleanly.
        assert!(decode(&mut decoding, &mut voice));
        assert_eq!(voice.pcm.len(), 2 * xma::FRAME_SAMPLES);
        assert_eq!(context.field(0, 20, 2), 0);

        ApuFree(in0);
        ApuFree(in1);

        // Continuation packet with FrameCount=0 and FrameOffsetInBits=0x7FFF must be skipped
        // instead of jumping to bit 32 + 0x7FFF.
        let mut cont = vec![0xffu8; 2 * xma::PACKET_BYTES];
        put_bits(&mut cont, 0, 0x7fff << 11, 32);
        put_bits(
            &mut cont,
            xma::PACKET_BYTES * 8,
            (1u32 << 26) | (64 << 11),
            32,
        );
        assert_eq!(
            first_frame_offset(&cont),
            Some(xma::PACKET_BYTES * 8 + 32 + 64)
        );
    }

    #[test]
    fn implicit_apu_heap_reports_default_64mb_and_1mb_sizes() {
        let _serial = lock(&CONTEXT_TESTS);
        // Trigger implicit heap creation if this test runs first.
        let (mut init_ptr, mut init_apu) = (std::ptr::null_mut(), 0);
        assert_eq!(ApuAlloc(&mut init_ptr, &mut init_apu, 64, 64, 1), S_OK);
        ApuFree(init_ptr);

        let (mut base_cached, mut base_non_cached) =
            (ApuHeapState::default(), ApuHeapState::default());
        assert_eq!(ApuHeapGetState(&mut base_cached, 1), S_OK);
        assert_eq!(ApuHeapGetState(&mut base_non_cached, 2), S_OK);
        assert_eq!(
            base_cached.bytes_free + base_cached.bytes_allocated + base_cached.bytes_lost,
            64 << 20
        );
        assert_eq!(
            base_non_cached.bytes_free
                + base_non_cached.bytes_allocated
                + base_non_cached.bytes_lost,
            1 << 20
        );

        let mut cached_ptr = std::ptr::null_mut();
        let mut non_cached_ptr = std::ptr::null_mut();
        assert_eq!(
            ApuAlloc(&mut cached_ptr, std::ptr::null_mut(), 4096, 64, 1),
            S_OK
        );
        assert_eq!(
            ApuAlloc(&mut non_cached_ptr, std::ptr::null_mut(), 256, 64, 2),
            S_OK
        );

        let (mut cur_cached, mut cur_non_cached) =
            (ApuHeapState::default(), ApuHeapState::default());
        assert_eq!(ApuHeapGetState(&mut cur_cached, 1), S_OK);
        assert_eq!(ApuHeapGetState(&mut cur_non_cached, 2), S_OK);
        assert_eq!(cur_cached.bytes_free, base_cached.bytes_free - 4096);
        assert_eq!(cur_cached.largest_free_block, cur_cached.bytes_free);
        assert_eq!(cur_non_cached.bytes_free, base_non_cached.bytes_free - 256);
        assert_eq!(cur_non_cached.largest_free_block, cur_non_cached.bytes_free);

        ApuFree(cached_ptr);
        ApuFree(non_cached_ptr);
    }

    #[test]
    fn full_output_ring_recovers_via_update_context_and_update_contexts_and_wakes_drained() {
        let _serial = lock(&CONTEXT_TESTS);
        let (mut input, mut input_apu) = (std::ptr::null_mut(), 0);
        assert_eq!(ApuAlloc(&mut input, &mut input_apu, 0x1000, 0x800, 1), S_OK);
        let stream = silent_stream();
        // SAFETY: two packets were allocated.
        unsafe { std::ptr::copy_nonoverlapping(stream.as_ptr(), input.cast(), stream.len()) };

        let (mut output, mut output_apu) = (std::ptr::null_mut(), 0);
        assert_eq!(
            ApuAlloc(&mut output, &mut output_apu, 4 * BLOCK_BYTES as u32, 256, 2),
            S_OK
        );
        let (mut stage, mut stage_apu) = (std::ptr::null_mut(), 0);
        assert_eq!(ApuAlloc(&mut stage, &mut stage_apu, 64, 64, 1), S_OK);
        let (mut entries_ptr, mut entries_apu) = (std::ptr::null_mut(), 0);
        assert_eq!(
            ApuAlloc(&mut entries_ptr, &mut entries_apu, 20, 16, 1),
            S_OK
        );

        let mut words = [0u32; 32];
        let state = Xma {
            array: words.as_mut_ptr() as usize,
            slots: (0..2).map(|_| Slot::default()).collect(),
        };
        let ctx0 = state.context(0).unwrap();
        // 2 packets, input 0 valid, 4-block output ring, writable, 48 kHz mono.
        ctx0.set(0, 2 | (1 << 20) | (4 << 22));
        ctx0.set(1, (1 << 31) | (3 << 27));
        ctx0.set(2, 32);
        ctx0.set(5, input_apu);
        ctx0.set(7, output_apu);

        state.enable(0);
        let mut busy = Vec::new();
        state.pump(&mut busy);
        // Output ring is now full: offsetWrite == 0 == writeBufferOffsetRead, validWrite == 0.
        assert_eq!(ctx0.field(0, 27, 5), 0);
        assert_eq!(ctx0.field(9, 0, 5), 0);
        assert_eq!(ctx0.field(1, 31, 1), 0);

        // 1) Recover from full ring via `update_context` (cmd 14) updating ONLY `writeBufferOffsetRead`
        // (`mask = 0x0080_0000`, `validWrite` bit in staging word 1 left 0).
        let stage_ctx = Context(stage.cast());
        stage_ctx.set(1, 0);
        stage_ctx.set(9, 2);
        state.update_context(0, 0x0080_0000, stage_apu);
        assert_eq!(ctx0.field(9, 0, 5), 2);
        assert_eq!(
            ctx0.field(1, 31, 1),
            1,
            "update_context must set validWrite = 1"
        );
        assert_eq!(lock(&state.slots[0].ring).blocks, 2);

        // Pump fills the 2 freed blocks and marks the ring full again at block 2.
        state.pump(&mut busy);
        assert_eq!(ctx0.field(0, 27, 5), 2);
        assert_eq!(ctx0.field(1, 31, 1), 0);

        // 2) Recover from full ring via `update_contexts` (cmds 20/27) wrapping `read_offset` 2 -> 1
        // (`(1 + 4 - 2) % 4 = 3` blocks freed).
        let mut entry = [0u8; 20];
        entry[0..4].copy_from_slice(&0u32.to_le_bytes());
        entry[4..8].copy_from_slice(&input_apu.to_le_bytes());
        entry[8..12].copy_from_slice(&0u32.to_le_bytes());
        entry[12..14].copy_from_slice(&2u16.to_le_bytes());
        entry[14..16].copy_from_slice(&0u16.to_le_bytes());
        entry[16..18].copy_from_slice(&1u16.to_le_bytes()); // writeBufferOffsetRead = 1
        entry[18..20].copy_from_slice(&0u16.to_le_bytes());
        // SAFETY: allocated 20 bytes in APU heap.
        unsafe { std::ptr::copy_nonoverlapping(entry.as_ptr(), entries_ptr.cast(), 20) };
        state.update_contexts(1, entries_apu, 0, 0);
        assert_eq!(ctx0.field(9, 0, 5), 1);
        assert_eq!(
            ctx0.field(1, 31, 1),
            1,
            "update_contexts must set validWrite = 1"
        );
        assert_eq!(lock(&state.slots[0].ring).blocks, 5);

        // 3) Drain voice 0 completely so `slot.state` becomes `SLOT_DRAINED`, then verify
        // `update_read_buffer`, `update_context`, `update_contexts`, and `advance_read` all
        // transition `SLOT_DRAINED -> SLOT_ACTIVE` while leaving inactive slot 1 `SLOT_INACTIVE`.
        for _ in 0..20 {
            state.advance_read(0, 4);
            state.pump(&mut busy);
            if state.slots[0].state.load(Ordering::Acquire) == SLOT_DRAINED {
                break;
            }
        }
        assert_eq!(state.slots[0].state.load(Ordering::Acquire), SLOT_DRAINED);
        assert_eq!(state.slots[1].state.load(Ordering::Acquire), SLOT_INACTIVE);

        state.slots[0].state.store(SLOT_DRAINED, Ordering::Release);
        state.advance_read(0, 1);
        assert_eq!(state.slots[0].state.load(Ordering::Acquire), SLOT_ACTIVE);

        state.slots[0].state.store(SLOT_DRAINED, Ordering::Release);
        state.update_context(0, 0x0080_0000, stage_apu);
        assert_eq!(state.slots[0].state.load(Ordering::Acquire), SLOT_ACTIVE);
        state.update_context(1, 0x0080_0000, stage_apu);
        assert_eq!(state.slots[1].state.load(Ordering::Acquire), SLOT_INACTIVE);

        state.slots[0].state.store(SLOT_DRAINED, Ordering::Release);
        state.update_contexts(1, entries_apu, 0, 0);
        assert_eq!(state.slots[0].state.load(Ordering::Acquire), SLOT_ACTIVE);

        state.slots[0].state.store(SLOT_DRAINED, Ordering::Release);
        state.update_read_buffer(0, 1, 2, 1, 1, input_apu);
        assert_eq!(state.slots[0].state.load(Ordering::Acquire), SLOT_ACTIVE);
        state.pump(&mut busy);
        assert_eq!(
            ctx0.field(4, 31, 1),
            1,
            "refilled drained voice decoded from buffer 1"
        );

        state.disable(0);
        ApuFree(input);
        ApuFree(output);
        ApuFree(stage);
        ApuFree(entries_ptr);
    }

    #[test]
    fn sparse_indirect_update_contexts_resolves_entries_past_entry_and_index_counts() {
        let _serial = lock(&CONTEXT_TESTS);
        let mut request = ShapeContexts {
            counts: [0, 0, 0, 0, 2, 0],
            arrays: [std::ptr::null_mut(); 6],
            apu: [0; 6],
        };
        assert_eq!(AcpHalAllocateShapeContexts(&mut request), S_OK);
        let mut acp = std::ptr::null_mut();
        assert_eq!(AcpHalCreate(&mut acp), S_OK);
        // SAFETY: just created.
        let m = unsafe { (*acp).vtable };
        assert_eq!((m.connect)(acp, 64, 64), S_OK);

        // Pool of 8 entries (160 bytes); only sparse indices [5, 7] are referenced, with
        // `entry_count = 2` and `index_count = 2` (`5 >= 2` and `7 >= 2`).
        let (mut entries_ptr, mut entries_apu) = (std::ptr::null_mut(), 0);
        let (mut idx_ptr, mut idx_apu) = (std::ptr::null_mut(), 0);
        assert_eq!(
            ApuAlloc(&mut entries_ptr, &mut entries_apu, 8 * 20, 16, 1),
            S_OK
        );
        assert_eq!(ApuAlloc(&mut idx_ptr, &mut idx_apu, 4, 4, 1), S_OK);

        // Configure both contexts with `sizeWrite = 8` and `validWrite = 0`.
        for ctx_idx in [0u32, 1] {
            set_context_field(ctx_idx, 0, 22, 5, 8);
            set_context_field(ctx_idx, 1, 31, 1, 0);
            set_context_field(ctx_idx, 9, 0, 5, 1);
        }

        let write_entry =
            |slot_idx: usize, ctx_idx: u32, p0: u32, s0: u16, roff: u16, valid: u16| {
                let mut e = [0u8; 20];
                e[0..4].copy_from_slice(&ctx_idx.to_le_bytes());
                e[4..8].copy_from_slice(&p0.to_le_bytes());
                e[12..14].copy_from_slice(&s0.to_le_bytes());
                e[16..18].copy_from_slice(&roff.to_le_bytes());
                e[18..20].copy_from_slice(&valid.to_le_bytes());
                // SAFETY: `slot_idx < 8` inside 160-byte APU allocation.
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        e.as_ptr(),
                        entries_ptr.cast::<u8>().add(slot_idx * 20),
                        20,
                    );
                }
            };
        write_entry(5, 0, 0x1234_0800, 6, 4, 0b01);
        write_entry(7, 1, 0x5678_0800, 10, 6, 0b10);
        // SAFETY: 4-byte allocation holds two `u16` indices.
        unsafe {
            idx_ptr.cast::<u16>().write(5);
            idx_ptr.cast::<u16>().add(1).write(7);
        }

        let mut cmd20 = [0u32; 28];
        cmd20[6] = 2; // xmaEntryCount = 2 (< sparse indices 5 and 7)
        cmd20[13] = entries_apu;
        cmd20[20] = 2; // xmaIndexCount = 2
        cmd20[27] = idx_apu;
        assert_eq!(
            (m.submit)(
                acp,
                UPDATE_ALL_CONTEXTS,
                0,
                u32::MAX,
                cmd20.as_ptr().cast(),
                0
            ),
            S_OK
        );

        let w0 = observed_context(0);
        assert_eq!(w0.get(5), 0x1234_0800);
        assert_eq!(w0.field(0, 0, 12), 6);
        assert_eq!(w0.field(9, 0, 5), 4);
        assert_eq!(w0.field(1, 31, 1), 1, "validWrite set on context 0");
        assert_eq!(w0.field(0, 20, 2), 0b01);

        let w1 = observed_context(1);
        assert_eq!(w1.get(5), 0x5678_0800);
        assert_eq!(w1.field(0, 0, 12), 10);
        assert_eq!(w1.field(9, 0, 5), 6);
        assert_eq!(w1.field(1, 31, 1), 1, "validWrite set on context 1");
        assert_eq!(w1.field(0, 20, 2), 0b10);

        ApuFree(entries_ptr);
        ApuFree(idx_ptr);
        (m.release)(acp);
        assert_eq!(AcpHalReleaseShapeContexts(), S_OK);
    }

    #[test]
    fn xma_spanning_frame_does_not_loop_when_loop_end_exceeds_current_buffer_bits() {
        let _serial = lock(&CONTEXT_TESTS);
        let put_bits = |buf: &mut [u8], at: usize, value: u32, width: usize| {
            for i in 0..width {
                let (p, bit) = (at + i, (value >> (width - 1 - i)) & 1);
                buf[p / 8] = (buf[p / 8] & !(0x80 >> (p % 8))) | ((bit as u8) << (7 - p % 8));
            }
        };

        let mut buf0 = vec![0xffu8; xma::PACKET_BYTES];
        let mut buf1 = vec![0xffu8; xma::PACKET_BYTES];
        let start_in_buf0 = xma::PACKET_BYTES * 8 - 16; // 16,368
        let first_in_buf0 = start_in_buf0 - 32;
        let span_len = 31usize;
        let tail_bits_in_buf1 = span_len - 16; // 15
        put_bits(&mut buf0, 0, (1 << 26) | ((first_in_buf0 as u32) << 11), 32);
        put_bits(&mut buf0, start_in_buf0, span_len as u32, 15);
        put_bits(&mut buf0, start_in_buf0 + 15, 1, 1);
        put_bits(
            &mut buf1,
            0,
            (1 << 26) | ((tail_bits_in_buf1 as u32) << 11),
            32,
        );
        put_bits(&mut buf1, 32, 0, 15);
        let second_in_buf1 = 32 + tail_bits_in_buf1; // 47 (stitched `frame.next` = 16,431)
        put_bits(&mut buf1, second_in_buf1, 31, 15);
        put_bits(&mut buf1, second_in_buf1 + 15, 0b10, 2);
        put_bits(&mut buf1, second_in_buf1 + 17, 0, 14);

        let (mut in0, mut in0_apu) = (std::ptr::null_mut(), 0);
        let (mut in1, mut in1_apu) = (std::ptr::null_mut(), 0);
        assert_eq!(
            ApuAlloc(&mut in0, &mut in0_apu, xma::PACKET_BYTES as u32, 0x800, 1),
            S_OK
        );
        assert_eq!(
            ApuAlloc(&mut in1, &mut in1_apu, xma::PACKET_BYTES as u32, 0x800, 1),
            S_OK
        );
        // SAFETY: allocated 2048 bytes each.
        unsafe {
            std::ptr::copy_nonoverlapping(buf0.as_ptr(), in0.cast(), xma::PACKET_BYTES);
            std::ptr::copy_nonoverlapping(buf1.as_ptr(), in1.cast(), xma::PACKET_BYTES);
        }

        let mut words = [0u32; 16];
        let context = Context(words.as_mut_ptr());
        // Both buffers valid, `numLoops = 2`, `loopSubframeEnd = 0` (would truncate to 128 samples
        // if looping triggered!), and `loopEndOffset = 16_400` (`>= data.len() * 8` = 16_384,
        // `< stitched frame.next` = 16_431).
        context.set(0, 1 | (2 << 12) | (0b11 << 20) | (4 << 22));
        context.set(1, 1 | (1 << 31) | (3 << 27));
        context.set(2, 0);
        context.set(3, 32);
        context.set(4, (xma::PACKET_BYTES * 8 + 16) as u32);
        context.set(5, in0_apu);
        context.set(6, in1_apu);

        let mut voice = Voice {
            decoder: None,
            pcm: VecDeque::new(),
            scratch: Vec::new(),
            frame_buf: Vec::new(),
            skip: 0,
            ended: false,
            trace: Trace {
                since: Instant::now(),
                produced: 0,
                frames: 0,
                bad_frames: 0,
                peak: 0,
                ended_ms: None,
            },
        };
        let ring = Mutex::new(Taken::default());
        let mut decoding = DecoderContext::new(context, &ring);

        assert!(decode(&mut decoding, &mut voice));
        assert_eq!(
            context.field(0, 12, 8),
            2,
            "must not decrement loop count past data.len() * 8"
        );
        assert_eq!(
            context.field(4, 31, 1),
            1,
            "must advance into buffer 1 instead of looping"
        );
        assert_eq!(context.field(2, 0, 26) as usize, second_in_buf1);
        assert_eq!(
            voice.pcm.len(),
            xma::FRAME_SAMPLES,
            "must not truncate frame to loopSubframeEnd"
        );

        ApuFree(in0);
        ApuFree(in1);
    }
}

/// Sizes and offsets as the console lays them out.
#[cfg(test)]
mod abi {
    use super::*;

    #[test]
    fn layouts_match_the_console() {
        assert_layout!(ShapeContexts, 96, { counts: 0, arrays: 24, apu: 72 });
        assert_layout!(Message, 28, { kind: 0, dropped: 4, usec: 8, data: 12 });
    }
}
