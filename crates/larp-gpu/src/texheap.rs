//! Host textures for the textures the title places, cut from heaps that
//! stay.
//!
//! A committed texture is an allocation of the graphics kernel's on
//! Microsoft's runtime, and the title places textures by the thousand a
//! second while it streams: a capture of a drive had 171,774 of them in
//! 150 s at 0.31 ms each on the title's render thread, 72% of the time of
//! its long frames. A texture placed in a heap that
//! is there already asks the kernel for nothing.
//!
//! The heaps and their pieces are D3D12 Memory Allocator's (`d3d12ma/`,
//! built by `build.rs`), behind the functions here: heaps of [`BLOCK`]
//! bytes in two pools of the layer's, by what they may hold
//! (`d3d12ma/shim.cpp` has why the pools are the layer's and their heaps of
//! one size), and a piece taken back when the host destroys the texture
//! placed in it (the piece is the texture's private data).
//!
//! Whether a heap may be made for a texture is the budget's word
//! (`crate::cardmem::may_grow`): while the card's use with one more heap is
//! at or under the target, it may; from there a texture takes free space of
//! the heaps there are, which `crate::mips` holds free by dropping kept
//! textures. A texture that finds no room there has a heap made all the
//! same, counted: it is one the title shows. A texture larger than a heap
//! has a heap of its own, counted.
//!
//! No heap goes back to the driver when its last texture goes. A heap given
//! back that moment was followed, seconds later, by a read of the title's
//! inside the range given back and a device removal; the title on the
//! console cuts its textures from ranges it owns, where a late read of a
//! texture gone finds old data and never faults. Once a frame the empty
//! heaps of all the pools are held under one ceiling in bytes, which
//! `crate::cardmem` sets by the card's room (`crate::cardmem::spare_bytes`),
//! and those past it go back at once, the one empty the longest first
//! ([`keep_empty`]). Kept heaps are counted with the budget's line.
//!
//! A texture that takes 128 KiB or less at the default 64 KiB is placed
//! on 4 KiB instead where the host allows it and it then takes less
//! (`d3d12ma/shim.cpp` `on_4k`): the title streams tens of thousands of
//! textures smaller than 64 KiB, and at the default each takes that. They
//! have heaps of their own, so that their coming and going leaves the
//! larger textures' heaps whole spaces.
//! Counted with the budget's line (`crate::cardmem`).
//!
//! The layer lets a texture go only once the submissions that name
//! it have finished, so a piece is not taken again while the card may use
//! it. A piece holds what the texture before it held: the levels a
//! placement shows are uploaded before they are read
//! (`crate::texevents`).

use std::ffi::c_void;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

use windows::Win32::Graphics::Direct3D12::{D3D12_RESOURCE_DESC, D3D12_RESOURCE_STATES, ID3D12Resource};
use windows::Win32::Graphics::Dxgi::{CreateDXGIFactory2, DXGI_CREATE_FACTORY_FLAGS, IDXGIAdapter, IDXGIFactory4};
use windows::core::{HRESULT, Interface};

unsafe extern "C" {
    fn larp_d3d12ma_create(device: *mut c_void, adapter: *mut c_void, block: u64, heaps: *mut *mut c_void) -> HRESULT;
    fn larp_d3d12ma_texture(
        heaps: *mut c_void,
        device: *mut c_void,
        desc: *const D3D12_RESOURCE_DESC,
        state: i32,
        grow: i32,
        texture: *mut *mut c_void,
        bytes: *mut u64,
        how: *mut u32,
        saved: *mut u64,
    ) -> HRESULT;
    fn larp_d3d12ma_bytes(heaps: *mut c_void, all: *mut u64, taken: *mut u64);
    fn larp_d3d12ma_blocks(heaps: *mut c_void, count: *mut u64, bytes: *mut u64, spare: *mut u64);
    fn larp_d3d12ma_empty_bytes(heaps: *mut c_void) -> u64;
    fn larp_d3d12ma_oldest_empty_ms(heaps: *mut c_void) -> u64;
    fn larp_d3d12ma_keep_empty(heaps: *mut c_void, max_bytes: u64);
    fn larp_d3d12ma_set_keep_empty(heaps: *mut c_void, keep: i32);
    fn larp_d3d12ma_piece(
        heaps: *mut c_void,
        size: u64,
        alignment: u64,
        target: i32,
        small: i32,
        grow: i32,
        piece: *mut *mut c_void,
        heap: *mut *mut c_void,
        offset: *mut u64,
        how: *mut u32,
    ) -> HRESULT;
    fn larp_d3d12ma_attach(piece: *mut c_void, texture: *mut c_void) -> HRESULT;
    fn larp_d3d12ma_let_go(piece: *mut c_void);
    fn larp_d3d12ma_location(texture: *mut c_void, heap: *mut u64, bytes: *mut u64) -> *mut c_void;
    fn larp_d3d12ma_leaving(piece: *mut c_void) -> i32;
    fn larp_d3d12ma_state(heaps: *mut c_void, state: *mut u64);
    fn larp_d3d12ma_sparse(
        heaps: *mut c_void, pool: u32, revision: u64, most: u64,
        pairs: *mut u64, capacity: u64, count: *mut u64,
    ) -> i32;
    fn larp_d3d12ma_drain(heaps: *mut c_void, pool: u32, heap: u64, taken: u64) -> i32;
}

/// The size of a heap of the pools' on a card of 10 GiB or more: textures of
/// up to this are cut from such heaps (the allocator's own default size for
/// its heaps).
pub(crate) const BLOCK: u64 = 64 << 20;
/// The size of a heap on a smaller card. A heap goes back only when it is
/// empty, and the title's streamed textures come and go in pieces of a few
/// megabytes: on a 6 GB card in a drive, 20 heaps of 64 MB held 506 MB of
/// textures and 773 MB of free space, with the card past its budget by
/// 820 MB. Half the size leaves half as much stranded in a heap with one
/// texture left, and lets a heap empty twice as soon.
pub(crate) const SMALL_CARD_BLOCK: u64 = 32 << 20;
/// Cards under this have heaps of [`SMALL_CARD_BLOCK`].
const SMALL_CARD: u64 = 10 << 30;

/// The heap size for a card of `dedicated` bytes of its own memory (0:
/// unknown, the default).
pub(crate) fn block_for(dedicated: u64) -> u64 {
    if dedicated != 0 && dedicated < SMALL_CARD { SMALL_CARD_BLOCK } else { BLOCK }
}

/// The heap size chosen at the allocator's making ([`block_for`]).
static CHOSEN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(BLOCK);

/// Whether the current run of failed makes has already been logged at
/// error level: retries log at debug instead, and a successful make resets
/// this so the next failure is loud again.
static MAKE_FAILURE_LOGGED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// The heap size of the pools now.
pub(crate) fn block() -> u64 {
    CHOSEN.load(std::sync::atomic::Ordering::Relaxed)
}

/// A mip's piece. The texture holds its own reference until GPU retirement.
pub(crate) struct Placement {
    piece: windows::core::IUnknown,
    heap: u64,
    bytes: u64,
}

impl Placement {
    /// A reference-counted test piece for drop tests only. Never pass it to the allocator.
    #[cfg(test)]
    pub(crate) fn test_piece(piece: windows::core::IUnknown) -> Self {
        Self { piece, heap: 0, bytes: 0 }
    }

    /// Takes a reference to the private piece of a newly made mip.
    pub(crate) fn of(texture: &ID3D12Resource) -> Option<Self> {
        let (mut heap, mut bytes) = (0, 0);
        // SAFETY: the live placed texture owns PIECE. GetPrivateData adds a
        // reference for us, and the shim writes the heap id and allocation size.
        let piece = unsafe { larp_d3d12ma_location(texture.as_raw(), &mut heap, &mut bytes) };
        if piece.is_null() {
            crate::cardmem::Refusal::Driver.record(1);
            return None;
        }
        // SAFETY: the shim returns one owned reference to an IUnknown allocation.
        Some(Self { piece: unsafe { windows::core::IUnknown::from_raw(piece) }, heap, bytes })
    }

    /// Numeric identity for matching a heap snapshot. Zero means unavailable.
    pub(crate) fn heap(&self) -> u64 {
        self.heap
    }

    /// Bytes occupied by this allocation in the pool's heap snapshot.
    pub(crate) fn bytes(&self) -> u64 {
        self.bytes
    }

    /// Credits a pooled piece exactly until Free, including any lingering owners.
    pub(crate) fn leaving(&self) -> bool {
        // SAFETY: self owns the allocation returned by the shim. Lock order
        // is MIPS then block vector. The allocator never calls back into MIPS.
        unsafe { larp_d3d12ma_leaving(self.piece.as_raw()) != 0 }
    }
}

/// A nonempty texture heap. Its id is compared only, never dereferenced.
#[derive(Clone, Copy)]
pub(crate) struct Block {
    /// Index in the allocator's fixed pool array.
    pub(crate) pool: usize,
    /// Identity of the live heap.
    pub(crate) heap: u64,
    /// Bytes occupied at this revision.
    pub(crate) taken: u64,
}

#[derive(Default)]
struct SparsePool {
    blocks: Vec<[u64; 2]>,
    revision: Option<u64>,
    last_sparse_most: u64,
}

impl SparsePool {
    fn refresh(&mut self, revision: u64, most: u64, scan: impl FnOnce(&mut Vec<[u64; 2]>) -> bool) -> bool {
        if self.revision == Some(revision) && self.last_sparse_most == most {
            return false;
        }
        self.last_sparse_most = most;
        self.revision = scan(&mut self.blocks).then_some(revision);
        if self.revision.is_none() {
            self.blocks.clear();
        }
        true
    }
}

/// The last sparse snapshot per D3D12MA pool, owned by the mip store.
#[derive(Default)]
pub(crate) struct Sparse {
    pools: [SparsePool; 3],
}

type PoolState = [[u64; 5]; 3];

fn pool_state(allocator: &Allocator) -> PoolState {
    let mut state = PoolState::default();
    // SAFETY: the allocator is live and state has five u64s for each of its three pools.
    unsafe { larp_d3d12ma_state(allocator.0, state.as_mut_ptr().cast()) };
    state
}

/// Pool bytes and effective use after pending returns. Dedicated heaps
/// have no reusable space. Each pool reports pending and occupied together,
/// so a piece cannot be both pending and free, even during retirement.
pub(crate) fn sweep_bytes() -> Option<[u64; 2]> {
    let allocator = ALLOCATOR.get()?;
    let mut totals = [0; 2];
    let size = block();
    for [_, pending, _, count, taken] in pool_state(allocator) {
        totals[0] += count.saturating_mul(size);
        totals[1] += sweep_taken(taken, pending);
    }
    Some(totals)
}

/// Use still owed by a pool after the pieces waiting for retirement return.
pub(crate) fn sweep_taken(taken: u64, pending: u64) -> u64 {
    taken.saturating_sub(pending)
}

impl Sparse {
    /// Reuse unchanged pools. Count whole blocks already draining against
    /// the device deficit, even though their pieces are still allocated.
    pub(crate) fn refresh(&mut self, most: u64) -> Option<(u64, bool)> {
        Some(self.refresh_in(ALLOCATOR.get()?, most, block()))
    }

    fn refresh_in(&mut self, allocator: &Allocator, most: u64, size: u64) -> (u64, bool) {
        let state = pool_state(allocator);
        let mut draining = 0;
        let mut changed = false;
        for i in [0, 2] {
            let [revision, _, marked, capacity, _] = state[i];
            draining += marked;
            changed |= self.pools[i].refresh(revision, most, |blocks| {
                let Ok(cap) = usize::try_from(capacity) else { return false };
                blocks.clear();
                if blocks.try_reserve(cap).is_err() {
                    return false;
                }
                blocks.resize(cap, [0; 2]);
                let mut count = 0;
                // SAFETY: two u64s per block, checked by the shim under the pool lock.
                let ok = unsafe {
                    larp_d3d12ma_sparse(
                        allocator.0, i as u32, revision, most, blocks.as_mut_ptr().cast(), capacity, &mut count,
                    )
                };
                blocks.truncate(usize::try_from(count).unwrap_or(cap));
                ok != 0
            });
        }
        (draining.saturating_mul(size), changed)
    }

    /// Nonempty heaps with their pool identities, excluding targets and drains.
    pub(crate) fn blocks(&self) -> impl Iterator<Item = Block> + '_ {
        self.pools.iter().enumerate().flat_map(|(pool, snapshot)| {
            snapshot.blocks.iter().map(move |&[heap, taken]| Block { pool, heap, taken })
        })
    }
}

/// Marks the block only if it still holds exactly the selected bytes.
pub(crate) fn drain(b: Block) -> bool {
    let Some(allocator) = ALLOCATOR.get() else { return false };
    // SAFETY: allocator lives for the run. The shim compares the id without dereferencing it.
    unsafe { larp_d3d12ma_drain(allocator.0, b.pool as u32, b.heap, b.taken) != 0 }
}

/// The allocator and its pools (the shim's `Heaps`), kept for the run.
struct Allocator(*mut c_void);
// SAFETY: D3D12 Memory Allocator's allocator is made for use from any
// thread (its own locks).
unsafe impl Send for Allocator {}
// SAFETY: as above.
unsafe impl Sync for Allocator {}

/// The base rest after a failed allocator make. Repeated failures back off
/// exponentially, so a permanent failure cannot make the render thread
/// contend on the allocator mutex every second.
const RETRY_AFTER_MS: u64 = 1000;
/// Stop increasing the rest after one minute.
const MAX_RETRY_AFTER_MS: u64 = 60_000;

/// The delay after consecutive failed makes.
fn retry_delay_ms(failures: u32) -> u64 {
    let shift = failures.saturating_sub(1).min(6);
    RETRY_AFTER_MS
        .saturating_mul(1u64 << shift)
        .min(MAX_RETRY_AFTER_MS)
}

/// Whether a make may be tried at now_ms, the last failure at last_fail_ms
/// (0: never failed).
fn retry_due(last_fail_ms: u64, failures: u32, now_ms: u64) -> bool {
    last_fail_ms == 0 || now_ms.saturating_sub(last_fail_ms) >= retry_delay_ms(failures)
}

/// Owns the reservation while slow host calls run without the mutex.
/// Releases it even if allocator creation unwinds.
struct MakingGuard<'a>(&'a std::sync::Mutex<bool>);

impl Drop for MakingGuard<'_> {
    fn drop(&mut self) {
        let mut making = self.0.lock().unwrap_or_else(|error| error.into_inner());
        *making = false;
    }
}

/// The allocator cell: one make at a time; placements that find a make in
/// progress return None instead of waiting. Failed makes use an exponential
/// cooldown from one second to one minute.
struct AllocatorCell {
    allocator: OnceLock<Allocator>,
    making: std::sync::Mutex<bool>,
    last_fail_ms: AtomicU64,
    failures: std::sync::atomic::AtomicU32,
}

impl AllocatorCell {
    const fn new() -> Self {
        Self {
            allocator: OnceLock::new(),
            making: std::sync::Mutex::new(false),
            last_fail_ms: AtomicU64::new(0),
            failures: std::sync::atomic::AtomicU32::new(0),
        }
    }

    fn get(&self) -> Option<&Allocator> {
        self.allocator.get()
    }

    /// The allocator, if it is already made or can be made without blocking
    /// a placement on another thread's slow factory/device/allocator work.
    fn get_or_make(
        &self,
        now: impl Fn() -> u64,
        make: impl FnOnce() -> Option<Allocator>,
    ) -> Option<&Allocator> {
        if let Some(a) = self.get() {
            return Some(a);
        }
        let now_ms = now();
        if !retry_due(
            self.last_fail_ms.load(Ordering::Acquire),
            self.failures.load(Ordering::Relaxed),
            now_ms,
        ) {
            return None;
        }
        let mut making = match self.making.try_lock() {
            Ok(guard) => guard,
            Err(std::sync::TryLockError::WouldBlock) => return None,
            Err(std::sync::TryLockError::Poisoned(error)) => error.into_inner(),
        };
        if *making {
            return None;
        }
        *making = true;
        drop(making);
        let _making = MakingGuard(&self.making);
        if let Some(a) = self.get() {
            return Some(a);
        }
        if !retry_due(
            self.last_fail_ms.load(Ordering::Acquire),
            self.failures.load(Ordering::Relaxed),
            now(),
        ) {
            return None;
        }
        match make() {
            Some(a) => {
                self.failures.store(0, Ordering::Relaxed);
                self.last_fail_ms.store(0, Ordering::Release);
                let _ = self.allocator.set(a);
                self.get()
            }
            None => {
                let _ =
                    self.failures
                        .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |failures| {
                            Some(failures.saturating_add(1))
                        });
                self.last_fail_ms.store(now().max(1), Ordering::Release);
                None
            }
        }
    }
}

static ALLOCATOR: AllocatorCell = AllocatorCell::new();

/// The most bytes of empty heaps a look found since the last line
/// ([`empty_bytes`], [`empty_since_line`]).
static EMPTY_MOST: AtomicU64 = AtomicU64::new(0);
/// The ceiling last said to [`keep_empty`].
static EMPTY_CEILING: AtomicU64 = AtomicU64::new(0);

fn allocator(host: &crate::host::Host) -> Option<&'static Allocator> {
    ALLOCATOR.get_or_make(crate::host::now_ms, || make_allocator(host))
}

/// Whether the process-lifetime allocator has been published. False while a
/// make is in flight or the retry backoff is active.
pub(crate) fn allocator_ready() -> bool {
    ALLOCATOR.get().is_some()
}

fn make_allocator(host: &crate::host::Host) -> Option<Allocator> {
    // SAFETY: plain queries and object creation; the allocator
    // holds the device and the adapter it is given.
    let made = unsafe {
        (|| -> windows::core::Result<Allocator> {
            let adapter: IDXGIAdapter =
                CreateDXGIFactory2::<IDXGIFactory4>(DXGI_CREATE_FACTORY_FLAGS(0))?
                    .EnumAdapterByLuid(host.device.GetAdapterLuid())?;
            let dedicated = adapter
                .GetDesc()
                .map_or(0, |d| d.DedicatedVideoMemory as u64);
            let block = block_for(dedicated);
            CHOSEN.store(block, std::sync::atomic::Ordering::Relaxed);
            let mut allocator = std::ptr::null_mut();
            larp_d3d12ma_create(
                host.device.as_raw(),
                adapter.as_raw(),
                block,
                &mut allocator,
            )
            .ok()?;
            // Empty heaps are kept, and given back by the layer's ceiling, on Intel
            // adapters only; other hosts' pools give them back as the allocator does upstream.
            larp_d3d12ma_set_keep_empty(allocator, i32::from(crate::host::is_intel_vendor()));
            Ok(Allocator(allocator))
        })()
    };
    match made {
        Ok(allocator) => {
            MAKE_FAILURE_LOGGED.store(false, std::sync::atomic::Ordering::Relaxed);
            tracing::info!(
                "placed textures: host textures cut from D3D12 Memory Allocator's heaps of {} MB in the \
                 layer's pools, a heap made while the card's budget allows",
                block() >> 20
            );
            Some(allocator)
        }
        Err(e) => {
            if MAKE_FAILURE_LOGGED.swap(true, std::sync::atomic::Ordering::Relaxed) {
                tracing::debug!(error = %e, "placed textures: no allocator for their host textures: none is made");
            } else {
                tracing::error!(error = %e, "placed textures: no allocator for their host textures: none is made");
            }
            None
        }
    }
}
/// A host texture of `desc` (the host's layout) in `state`, placed in a
/// piece of a heap of the allocator's (module comment: whether one may be
/// made for it). `None`, said once, if the allocator or the host refuses
/// it.
#[track_caller]
pub(crate) fn texture(
    host: &crate::host::Host,
    desc: *const D3D12_RESOURCE_DESC,
    state: D3D12_RESOURCE_STATES,
) -> Option<ID3D12Resource> {
    let allocator = allocator(host)?;
    let mut texture = std::ptr::null_mut();
    let (mut bytes, mut how, mut saved) = (0u64, 0u32, 0u64);
    let grow = crate::cardmem::may_grow(block());
    // SAFETY: the allocator and the device are live; `desc` is a whole
    // description the caller holds; the out pointers are ours.
    let made = unsafe {
        larp_d3d12ma_texture(
            allocator.0,
            host.device.as_raw(),
            desc,
            state.0,
            grow.into(),
            &mut texture,
            &mut bytes,
            &mut how,
            &mut saved,
        )
    };
    if made.is_err() || texture.is_null() {
        crate::cardmem::Refusal::Driver.record(1);
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| {
            tracing::error!(
                error = %windows::core::Error::from(made),
                bytes,
                "placed textures: a host texture could not be placed in a heap: none is made (said once)"
            );
        });
        return None;
    }
    match how & 3 {
        1 => crate::cardmem::Refusal::NoFit.record(1),
        2 => crate::cardmem::add(crate::cardmem::OWN_HEAP, 1),
        _ => {}
    }
    crate::cardmem::add(crate::cardmem::PLACED, 1);
    if how & 4 != 0 {
        crate::cardmem::add(crate::cardmem::PLACED_SMALL, 1);
        crate::cardmem::add(crate::cardmem::PLACED_SMALL_SAVED, saved);
    }
    crate::made::at("texture placed in a heap", bytes);
    // SAFETY: a reference the call gave us.
    Some(unsafe { ID3D12Resource::from_raw(texture) })
}

/// Whether the title's texture objects that would be committed are placed
/// in the pools' heaps instead ([`title_piece`]): `LARP_TITLE_TEXTURES_IN_HEAPS`
/// (opt-in, [`larp_core::switch::on`]), and only under Wine, where
/// vkd3d-proton frees a committed texture's chunk with its last texture
/// (#1181). On native Windows the switch is ignored: committed, as before.
pub(crate) fn title_textures_in_heaps() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let asked = larp_core::switch::on("LARP_TITLE_TEXTURES_IN_HEAPS");
        let on = asked && crate::host::on_wine();
        if asked {
            tracing::info!(
                on,
                wine = crate::host::on_wine(),
                "title textures: texture objects (not targets) placed in the layer's heaps that stay, not \
                 committed (LARP_TITLE_TEXTURES_IN_HEAPS; under Wine only)"
            );
        }
        on
    })
}

/// A piece of a heap of the pools for a title's texture object, which the
/// caller places in it (`crate::resource` `host_texture`, with the
/// enhanced-barrier layout, clear value and castable formats the title's
/// texture has) and then gives the piece to ([`Piece::attach`]).
///
/// A committed texture's memory is its own, and vkd3d-proton cuts the small
/// ones from chunks of 16 MiB that it frees with their last texture: both go
/// back to the driver when the title releases the texture, and the title
/// reads some of them later (#1181: point-light shadow maps in a chunk, read
/// 51 s after it was freed; a 2048x2048 texture read 8 to 11 s after). A
/// piece of a heap here goes back to the allocator instead, and the heap
/// stays while any other texture has a piece of it (and D3D12 Memory
/// Allocator may keep one empty heap a pool for a while, by its own rule),
/// so such a read mostly finds memory. Nothing is held past what the allocator holds
/// already: a heap that empties goes back by the allocator's own rule.
pub(crate) struct Piece {
    piece: *mut c_void,
    heap: windows::Win32::Graphics::Direct3D12::ID3D12Heap,
    offset: u64,
}

impl Piece {
    pub(crate) fn heap(&self) -> &windows::Win32::Graphics::Direct3D12::ID3D12Heap {
        &self.heap
    }

    pub(crate) fn offset(&self) -> u64 {
        self.offset
    }

    /// `texture`, placed in the piece, holds it until the host destroys it.
    /// `false` where it cannot be made to: the caller lets the texture go.
    pub(crate) fn attach(mut self, texture: &ID3D12Resource) -> bool {
        let piece = std::mem::replace(&mut self.piece, std::ptr::null_mut());
        // SAFETY: a piece of ours and a live texture; the call takes our
        // reference on the piece.
        unsafe { larp_d3d12ma_attach(piece, texture.as_raw()) }.is_ok()
    }
}

impl Drop for Piece {
    fn drop(&mut self) {
        if !self.piece.is_null() {
            // SAFETY: a piece of ours no texture took.
            unsafe { larp_d3d12ma_let_go(self.piece) };
        }
    }
}

/// A piece for a texture of `desc` (castable to `casts`), where it fits a
/// heap (larger ones stay committed). A small texture that is no target is
/// put on 4 KiB where the host allows that and it then takes less: `desc`
/// then names that alignment, as the placed texture's description must.
pub(crate) fn title_piece(
    host: &crate::host::Host,
    desc: &mut windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_DESC1,
    casts: &[u32],
) -> Option<Piece> {
    if !title_textures_in_heaps() {
        return None;
    }
    let allocator = allocator(host)?;
    let (size, alignment) = if casts.is_empty() {
        // SAFETY: a plain query on a live device.
        let info = unsafe { host.device.GetResourceAllocationInfo(0, &[plain_desc(desc)]) };
        (info.SizeInBytes, info.Alignment)
    } else {
        crate::poolheap::castable_info(host, &plain_desc(desc), casts)?
    };
    piece_for(
        allocator,
        &host.device,
        desc,
        size,
        alignment,
        casts.is_empty(),
        crate::cardmem::may_grow(block()),
    )
}

/// The plain description of `d` (no sampler feedback region), for the size queries.
fn plain_desc(d: &windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_DESC1) -> D3D12_RESOURCE_DESC {
    D3D12_RESOURCE_DESC {
        Dimension: d.Dimension,
        Alignment: d.Alignment,
        Width: d.Width,
        Height: d.Height,
        DepthOrArraySize: d.DepthOrArraySize,
        MipLevels: d.MipLevels,
        Format: d.Format,
        SampleDesc: d.SampleDesc,
        Layout: d.Layout,
        Flags: d.Flags,
    }
}

/// Whether a texture of `size` on `alignment` (as the device answered) can
/// be a piece of a heap of `block` bytes, the pools' heap size this run
/// ([`block`]); larger ones stay committed.
fn fits_a_heap(size: u64, alignment: u64, block: u64) -> bool {
    size != u64::MAX && alignment != 0 && size <= block
}

/// [`title_piece`] past the switch and the size query: a piece of
/// `allocator`'s heaps of `size` on `alignment` (what `device` answered for
/// `desc`, with its castable formats where it has any: `uncast` without), a
/// heap made for it if `grow`.
fn piece_for(
    allocator: &Allocator,
    device: &windows::Win32::Graphics::Direct3D12::ID3D12Device,
    desc: &mut windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_DESC1,
    mut size: u64,
    mut alignment: u64,
    uncast: bool,
    grow: bool,
) -> Option<Piece> {
    use windows::Win32::Graphics::Direct3D12::{
        D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
        D3D12_SMALL_RESOURCE_PLACEMENT_ALIGNMENT, D3D12_TEXTURE_LAYOUT_UNKNOWN, ID3D12Heap,
    };
    if !fits_a_heap(size, alignment, block()) {
        return None;
    }
    let target =
        (desc.Flags & (D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET | D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL)).0 != 0;
    // Render and depth targets stay committed: a placed target needs a
    // discard or clear before its first use and the residency priority the
    // committed path gives it; the late reads of #1181 are of textures the
    // title samples, not of its targets.
    if target {
        return None;
    }
    // As `d3d12ma/shim.cpp` `on_4k`.
    let mut small = false;
    if !target
        && uncast
        && size <= 128 << 10
        && desc.Alignment == 0
        && desc.SampleDesc.Count == 1
        && desc.Layout == D3D12_TEXTURE_LAYOUT_UNKNOWN
    {
        let mut on = plain_desc(desc);
        on.Alignment = u64::from(D3D12_SMALL_RESOURCE_PLACEMENT_ALIGNMENT);
        // SAFETY: as above.
        let info = unsafe { device.GetResourceAllocationInfo(0, &[on]) };
        if info.SizeInBytes != u64::MAX && info.Alignment == on.Alignment && info.SizeInBytes < size {
            (size, alignment, small) = (info.SizeInBytes, info.Alignment, true);
            desc.Alignment = on.Alignment;
        }
    }
    let (mut piece, mut heap, mut offset, mut how) = (std::ptr::null_mut(), std::ptr::null_mut(), 0u64, 0u32);
    // SAFETY: the allocator is live; the out pointers are ours.
    let taken = unsafe {
        larp_d3d12ma_piece(
            allocator.0,
            size,
            alignment,
            target.into(),
            small.into(),
            grow.into(),
            &mut piece,
            &mut heap,
            &mut offset,
            &mut how,
        )
    };
    if taken.is_err() || piece.is_null() {
        desc.Alignment = 0;
        return None;
    }
    // SAFETY: the piece's heap, live while the piece is; the clone is a
    // reference of our own.
    let Some(heap) = (unsafe { ID3D12Heap::from_raw_borrowed(&heap) }).cloned() else {
        // SAFETY: a piece of ours.
        unsafe { larp_d3d12ma_let_go(piece) };
        desc.Alignment = 0;
        return None;
    };
    match how & 3 {
        1 => crate::cardmem::Refusal::NoFit.record(1),
        2 => crate::cardmem::add(crate::cardmem::OWN_HEAP, 1),
        _ => {}
    }
    crate::cardmem::add(crate::cardmem::PLACED, 1);
    crate::made::at("title texture placed in a heap", size);
    Some(Piece { piece, heap, offset })
}

/// The bytes of the heaps on the card and, of them, those in pieces taken
/// (the allocator's own counts); `None` before the first texture. A piece
/// given back is free space of its heap, for the next texture: the heap
/// itself goes back to the system only when it is empty, so letting
/// textures go lowers the second figure and, as a rule, not the card's
/// memory in use.
pub(crate) fn bytes() -> Option<[u64; 2]> {
    let allocator = ALLOCATOR.get()?;
    let (mut heaps, mut taken) = (0u64, 0u64);
    // SAFETY: the allocator is live for the run; the out pointers are ours.
    unsafe { larp_d3d12ma_bytes(allocator.0, &mut heaps, &mut taken) };
    Some([heaps, taken])
}

/// The pools' heaps, their count and bytes, the bytes of all the
/// allocator's heaps (the rest are heaps of one texture), and how many of
/// the pools' heaps are empty and kept; None before the first texture. A
/// pass over the heaps: for a line, not a frame.
pub(crate) fn blocks() -> Option<[u64; 4]> {
    let allocator = ALLOCATOR.get()?;
    let (mut count, mut pooled, mut spare, mut all, mut taken) = (0u64, 0u64, 0u64, 0u64, 0u64);
    // SAFETY: the allocator is live for the run; the out pointers are ours.
    unsafe {
        larp_d3d12ma_blocks(allocator.0, &mut count, &mut pooled, &mut spare);
        larp_d3d12ma_bytes(allocator.0, &mut all, &mut taken);
    }
    Some([count, pooled, all, spare])
}

/// The bytes of the pools' empty heaps together, 0 before the first
/// texture. A count the pools keep as heaps empty and fill, not a pass over
/// the heaps: said once a frame.
pub(crate) fn empty_bytes() -> u64 {
    let Some(allocator) = ALLOCATOR.get() else {
        return 0;
    };
    // SAFETY: the allocator is live for the run.
    let empty = unsafe { larp_d3d12ma_empty_bytes(allocator.0) };
    EMPTY_MOST.fetch_max(empty, Ordering::Relaxed);
    empty
}

/// Gives the pools' empty heaps back to the driver until they hold `most`
/// bytes or fewer together, the heap empty the longest first, whichever
/// pool holds it. The ceiling is `crate::cardmem::spare_bytes`'s, said once
/// a frame. The late reads that removed the device came 5.0 s and 5.4 s
/// after the texture went, so the heaps kept are the ones emptied last.
/// Under commit pressure the ceiling is the floor ([`empty_ceiling`]).
pub(crate) fn keep_empty(most: u64) {
    let most = empty_ceiling(most, crate::commit_pressure::current());
    EMPTY_CEILING.store(most, Ordering::Relaxed);
    if !crate::host::is_intel_vendor() {
        return;
    }
    let Some(allocator) = ALLOCATOR.get() else {
        return;
    };
    // SAFETY: the allocator is live for the run.
    unsafe { larp_d3d12ma_keep_empty(allocator.0, most) };
}

/// The ceiling [`keep_empty`] holds the empty heaps under: `most` when the
/// system's commit `pressure` is normal (`crate::commit_pressure`); under
/// pressure no more than `crate::cardmem::SPARE_LEAST`, the floor the
/// ceiling has when the card's room is short, which keeps the heaps
/// emptied last for the title's late reads. Only heaps a pool keeps empty
/// are given back, and a heap is empty only once every texture cut from it
/// has gone, after the submissions that name it finished.
fn empty_ceiling(most: u64, pressure: crate::commit_pressure::CommitPressure) -> u64 {
    use crate::commit_pressure::CommitPressure;
    match pressure {
        CommitPressure::Normal => most,
        CommitPressure::Tight | CommitPressure::Critical => most.min(crate::cardmem::SPARE_LEAST),
    }
}

/// For the budget's line: the most bytes of empty heaps a look found since
/// the last line, the ceiling said last, and how long the heap empty the
/// longest has been empty, in ms; `None` before the first texture. A pass
/// over the heaps: for a line, not a frame.
pub(crate) fn empty_since_line() -> Option<[u64; 3]> {
    let allocator = ALLOCATOR.get()?;
    // SAFETY: the allocator is live for the run.
    let oldest = unsafe { larp_d3d12ma_oldest_empty_ms(allocator.0) };
    Some([
        EMPTY_MOST.swap(0, Ordering::Relaxed),
        EMPTY_CEILING.load(Ordering::Relaxed),
        oldest,
    ])
}

#[cfg(test)]
mod pressure_tests {
    use super::empty_ceiling;
    use crate::cardmem::SPARE_LEAST;
    use crate::commit_pressure::CommitPressure;

    #[test]
    fn commit_pressure_holds_the_empty_heaps_to_their_floor_and_normal_changes_nothing() {
        let room = 4 * SPARE_LEAST;
        assert_eq!(empty_ceiling(room, CommitPressure::Normal), room);
        assert_eq!(empty_ceiling(room, CommitPressure::Tight), SPARE_LEAST);
        assert_eq!(empty_ceiling(room, CommitPressure::Critical), SPARE_LEAST);
        // A ceiling already under the floor is not raised.
        assert_eq!(empty_ceiling(0, CommitPressure::Critical), 0);
        assert_eq!(empty_ceiling(SPARE_LEAST - 1, CommitPressure::Tight), SPARE_LEAST - 1);
    }
}

#[cfg(test)]
mod spare_tests {
    use std::time::Duration;

    use super::*;
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
    use windows::Win32::Graphics::Direct3D12::{
        D3D12_RESOURCE_DIMENSION_TEXTURE2D, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
        D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_FLAGS, D3D12_RESOURCE_STATE_COMMON,
        D3D12_TEXTURE_LAYOUT_UNKNOWN, D3D12CreateDevice, ID3D12Device,
    };
    use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_SAMPLE_DESC};

    const TEST_BLOCK: u64 = 8 << 20;

    /// A 1024 by 1024 RGBA texture with `flags`: 4 MB placed, two to a heap
    /// of [`TEST_BLOCK`]. A target goes to the targets' pool, apart from the
    /// others.
    fn texture_of_four_megabytes(flags: D3D12_RESOURCE_FLAGS) -> D3D12_RESOURCE_DESC {
        D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Alignment: 0,
            Width: 1024,
            Height: 1024,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: DXGI_FORMAT_R8G8B8A8_UNORM,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
            Flags: flags,
        }
    }

    /// A texture of `desc` placed in a heap of the allocator's, which may
    /// make one.
    ///
    /// # Safety
    /// `allocator` is the shim's live `Heaps` over `device`.
    unsafe fn place_texture(
        allocator: *mut c_void,
        device: &ID3D12Device,
        desc: &D3D12_RESOURCE_DESC,
    ) -> ID3D12Resource {
        let mut texture = std::ptr::null_mut();
        let (mut bytes, mut how, mut saved) = (0u64, 0u32, 0u64);
        // SAFETY: the caller's word; the out pointers are ours.
        unsafe {
            larp_d3d12ma_texture(
                allocator,
                device.as_raw(),
                desc,
                D3D12_RESOURCE_STATE_COMMON.0,
                1,
                &mut texture,
                &mut bytes,
                &mut how,
                &mut saved,
            )
            .ok()
            .unwrap();
            assert_eq!(bytes, 4 << 20);
            ID3D12Resource::from_raw(texture)
        }
    }

    /// The pools' heaps and, of them, the empty ones.
    fn heaps_and_empty(allocator: *mut c_void) -> [u64; 2] {
        let (mut count, mut bytes, mut spare) = (0u64, 0u64, 0u64);
        // SAFETY: the allocator is live; the out pointers are ours.
        unsafe { larp_d3d12ma_blocks(allocator, &mut count, &mut bytes, &mut spare) };
        [count, spare]
    }

    /// How long the heap empty the longest has been empty, in ms.
    fn oldest_empty_ms(allocator: *mut c_void) -> u64 {
        // SAFETY: the allocator is live.
        unsafe { larp_d3d12ma_oldest_empty_ms(allocator) }
    }

    /// Gives back empty heaps down to `most` bytes of them.
    fn keep_empty_in(allocator: *mut c_void, most: u64) {
        // SAFETY: the allocator is live.
        unsafe { larp_d3d12ma_keep_empty(allocator, most) };
    }

    /// A device on the default adapter and the allocator over it, with
    /// heaps of [`TEST_BLOCK`].
    fn device_and_allocator() -> (ID3D12Device, *mut c_void) {
        // SAFETY: plain creation on the default adapter, and the allocator
        // over that device and its adapter; the out pointers are ours and
        // outlive the calls.
        unsafe {
            let mut device: Option<ID3D12Device> = None;
            D3D12CreateDevice(None, D3D_FEATURE_LEVEL_12_0, &mut device).unwrap();
            let device = device.unwrap();
            let adapter: IDXGIAdapter =
                CreateDXGIFactory2::<IDXGIFactory4>(DXGI_CREATE_FACTORY_FLAGS(0))
                    .unwrap()
                    .EnumAdapterByLuid(device.GetAdapterLuid())
                    .unwrap();
            let mut allocator = std::ptr::null_mut();
            larp_d3d12ma_create(
                device.as_raw(),
                adapter.as_raw(),
                TEST_BLOCK,
                &mut allocator,
            )
            .ok()
            .unwrap();
            // These tests are of the kept heaps and their ceiling (an Intel host's allocator).
            larp_d3d12ma_set_keep_empty(allocator, 1);
            (device, allocator)
        }
    }

    /// The allocator on a real device: no heap goes back as it empties, and
    /// a ceiling gives back the heaps empty the longest first, down to it.
    #[test]
    #[ignore = "requires a hardware D3D12 adapter"]
    fn the_heaps_empty_the_longest_go_first_down_to_the_ceiling() {
        let (device, allocator) = device_and_allocator();
        let desc = texture_of_four_megabytes(D3D12_RESOURCE_FLAG_NONE);
        let mut textures: Vec<ID3D12Resource> = (0..6)
            // SAFETY: the allocator is live over `device`.
            .map(|_| unsafe { place_texture(allocator, &device, &desc) })
            .collect();
        assert_eq!(
            heaps_and_empty(allocator),
            [3, 0],
            "six textures of 4 MB in heaps of 8 MB"
        );

        for _ in 0..3 {
            drop(textures.drain(..2));
            std::thread::sleep(Duration::from_millis(300));
        }
        assert_eq!(
            heaps_and_empty(allocator),
            [3, 3],
            "no heap is given back as it empties"
        );
        // SAFETY: the allocator is live.
        assert_eq!(
            unsafe { larp_d3d12ma_empty_bytes(allocator) },
            3 * TEST_BLOCK
        );

        let first = oldest_empty_ms(allocator);
        keep_empty_in(allocator, 3 * TEST_BLOCK);
        assert_eq!(
            heaps_and_empty(allocator),
            [3, 3],
            "at the ceiling, none goes"
        );

        keep_empty_in(allocator, 2 * TEST_BLOCK + TEST_BLOCK / 2);
        let second = oldest_empty_ms(allocator);
        assert_eq!(
            heaps_and_empty(allocator),
            [2, 2],
            "one heap past the ceiling goes"
        );
        assert!(
            second + 200 <= first,
            "the heap emptied first went: the oldest was empty for {first} ms and is now {second} ms"
        );

        keep_empty_in(allocator, TEST_BLOCK);
        let third = oldest_empty_ms(allocator);
        assert_eq!(heaps_and_empty(allocator), [1, 1]);
        assert!(
            third + 200 <= second,
            "the heap emptied second went: {second} ms then {third} ms"
        );

        keep_empty_in(allocator, 0);
        assert_eq!(
            heaps_and_empty(allocator),
            [0, 0],
            "with no ceiling, all go"
        );
        assert_eq!(oldest_empty_ms(allocator), 0);
    }

    /// The ceiling is over the pools together: a heap empty in one pool and
    /// one in another make two heaps against it, and the one empty the
    /// longest goes whichever pool holds it.
    #[test]
    #[ignore = "requires a hardware D3D12 adapter"]
    fn the_ceiling_holds_the_empty_heaps_of_all_the_pools_together() {
        let (device, allocator) = device_and_allocator();
        let target = texture_of_four_megabytes(D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET);
        let plain = texture_of_four_megabytes(D3D12_RESOURCE_FLAG_NONE);
        // SAFETY: the allocator is live over `device`.
        let (in_targets, in_plain) = unsafe {
            (
                place_texture(allocator, &device, &target),
                place_texture(allocator, &device, &plain),
            )
        };
        assert_eq!(heaps_and_empty(allocator), [2, 0], "a heap in each pool");

        drop(in_targets);
        std::thread::sleep(Duration::from_millis(300));
        drop(in_plain);
        assert_eq!(heaps_and_empty(allocator), [2, 2]);

        keep_empty_in(allocator, TEST_BLOCK);
        assert_eq!(
            heaps_and_empty(allocator),
            [1, 1],
            "one empty heap for the pools together, not one for each"
        );
        assert!(
            oldest_empty_ms(allocator) < 200,
            "the heap kept is the one emptied last"
        );

        // SAFETY: as above.
        let again = unsafe { place_texture(allocator, &device, &target) };
        assert_eq!(
            heaps_and_empty(allocator),
            [2, 1],
            "a target makes a heap again: the targets' pool kept none"
        );
        drop(again);
    }

    #[test]
    #[ignore = "requires a hardware D3D12 adapter"]
    fn sparse_drain_tracks_actual_returns_and_reuses_marked_heaps_last() {
        let mut device: Option<ID3D12Device> = None;
        // SAFETY: local device and allocator outputs outlive all placements below.
        let (device, allocator) = unsafe {
            if D3D12CreateDevice(None, D3D_FEATURE_LEVEL_12_0, &mut device).is_err() {
                eprintln!("no D3D12 device, skipping sparse drain");
                return;
            }
            let device = device.expect("created device");
            let adapter: IDXGIAdapter = CreateDXGIFactory2::<IDXGIFactory4>(DXGI_CREATE_FACTORY_FLAGS(0))
                .and_then(|f| f.EnumAdapterByLuid(device.GetAdapterLuid())).expect("device adapter");
            let mut raw = std::ptr::null_mut();
            larp_d3d12ma_create(device.as_raw(), adapter.as_raw(), TEST_BLOCK, &mut raw).ok().expect("allocator");
            larp_d3d12ma_set_keep_empty(raw, 1);
            (device, Allocator(raw))
        };
        let desc = texture_of_four_megabytes(D3D12_RESOURCE_FLAG_NONE);
        // SAFETY: device and allocator live until after all textures are dropped.
        let place = || unsafe { place_texture(allocator.0, &device, &desc) };
        let (first, b, third) = (place(), place(), place());
        let a = Placement::of(&first).expect("first piece");
        let c = Placement::of(&third).expect("third piece");
        assert_ne!(a.heap(), 0);
        assert_eq!(a.heap(), Placement::of(&b).expect("second piece").heap());
        assert_ne!(a.heap(), c.heap());
        let mut sparse = Sparse::default();
        assert_eq!(sparse.refresh_in(&allocator, 500, TEST_BLOCK), (0, true));
        assert_eq!(c.bytes(), 4 << 20);
        assert_eq!(sparse.blocks().map(|b| (b.heap, b.taken)).collect::<Vec<_>>(), [(c.heap(), c.bytes())]);
        assert_eq!(sparse.refresh_in(&allocator, 500, TEST_BLOCK), (0, false));
        drop(b);
        assert_eq!(sparse.refresh_in(&allocator, 500, TEST_BLOCK), (0, true));
        assert_eq!(sparse.blocks().count(), 2);
        // SAFETY: a owns the matching piece in pool zero. A stale size must be rejected.
        unsafe {
            assert_eq!(larp_d3d12ma_drain(allocator.0, 0, a.heap(), TEST_BLOCK), 0);
            assert_ne!(larp_d3d12ma_drain(allocator.0, 0, a.heap(), TEST_BLOCK / 2), 0);
        }
        let d = place();
        assert_eq!(Placement::of(&d).expect("fourth piece").heap(), c.heap(), "the unmarked heap has room");
        let held = first.clone();
        assert!(a.leaving() && a.leaving());
        drop((first, a));
        assert_eq!(&pool_state(&allocator)[0][1..], &[TEST_BLOCK / 2, 1, 2, 3 * TEST_BLOCK / 2]);
        drop(held);
        assert_eq!(&pool_state(&allocator)[0][1..], &[0, 0, 2, TEST_BLOCK]);
        keep_empty_in(allocator.0, 0);
        assert_eq!(heaps_and_empty(allocator.0), [1, 0]);
        drop((third, c, d));
        keep_empty_in(allocator.0, 0);
        assert_eq!(heaps_and_empty(allocator.0), [0, 0]);
    }
}

#[cfg(test)]
mod search_tests {
    //! The allocator's search of one heap (`BlockMetadata_TLSF::
    //! CreateAllocationRequest`), on virtual blocks: no device.
    use std::ffi::c_void;
    use std::time::{Duration, Instant};

    unsafe extern "C" {
        fn larp_d3d12ma_test_heap(pieces: u32, piece: u64) -> *mut c_void;
        fn larp_d3d12ma_test_ask(heap: *mut c_void, bytes: u64, align: u64, rounds: u32) -> u32;
        fn larp_d3d12ma_test_heap_of(sizes: *const u64, count: u32, holes: u32) -> *mut c_void;
        fn larp_d3d12ma_test_place(heap: *mut c_void, bytes: u64, align: u64, flags: u32) -> u64;
        fn larp_d3d12ma_test_heap_free(heap: *mut c_void);
    }

    /// `ALLOCATION_FLAG_STRATEGY_MIN_MEMORY` and `_MIN_TIME`.
    const MIN_MEMORY: u32 = 0x0001_0000;
    const MIN_TIME: u32 = 0x0002_0000;

    const PIECE: u64 = 64 << 10;

    /// A heap of `pieces` 64 KiB pieces with every other one free.
    struct Fragmented(*mut c_void);

    impl Fragmented {
        fn new(pieces: u32) -> Self {
            // SAFETY: a plain function of the shim's; no device is used.
            let heap = unsafe { larp_d3d12ma_test_heap(pieces, PIECE) };
            assert!(!heap.is_null());
            Self(heap)
        }

        /// How many of `rounds` requests for `bytes` the heap refuses.
        fn refused(&self, bytes: u64, rounds: u32) -> u32 {
            // SAFETY: the heap is live until drop.
            unsafe { larp_d3d12ma_test_ask(self.0, bytes, PIECE, rounds) }
        }

        /// What one refusal of two pieces' bytes takes: the least of
        /// several timed runs.
        fn refusal(&self, rounds: u32) -> Duration {
            let run = || {
                let from = Instant::now();
                assert_eq!(self.refused(2 * PIECE, rounds), rounds);
                from.elapsed() / rounds
            };
            (0..7).map(|_| run()).min().unwrap()
        }
    }

    impl Drop for Fragmented {
        fn drop(&mut self) {
            // SAFETY: made by `new`, freed once.
            unsafe { larp_d3d12ma_test_heap_free(self.0) }
        }
    }

    #[test]
    fn a_fragmented_heap_places_what_fits_and_refuses_what_does_not() {
        let heap = Fragmented::new(1024);
        assert_eq!(heap.refused(PIECE / 4, 64), 0);
        assert_eq!(heap.refused(PIECE, 64), 0);
        assert_eq!(heap.refused(PIECE + 1, 64), 64);
        assert_eq!(heap.refused(2 * PIECE, 64), 64);
        assert_eq!(heap.refused(PIECE, 64), 0, "a refusal leaves the heap as it was");
    }

    /// The search still goes on to the lists of larger pieces when the
    /// first one it finds does not fit: a 96 KiB hole at 64 KiB cannot
    /// hold 64 KiB on 256 KiB, the 128 KiB hole at 256 KiB can, and it is
    /// in a later list.
    #[test]
    fn a_piece_in_a_later_list_is_found_when_the_first_fails_alignment() {
        const K: u64 = 1 << 10;
        let sizes = [64 * K, 96 * K, 96 * K, 128 * K, 128 * K];
        // SAFETY: plain functions of the shim's; no device is used.
        let heap = Fragmented(unsafe { larp_d3d12ma_test_heap_of(sizes.as_ptr(), 5, 0b01010) });
        assert!(!heap.0.is_null());
        // SAFETY: the heap is live until drop.
        let place = |bytes, align, flags| unsafe { larp_d3d12ma_test_place(heap.0, bytes, align, flags) };
        assert_eq!(place(96 * K, 1, MIN_MEMORY), 64 * K, "the first hole is where the test means it to be");
        assert_eq!(place(128 * K, 1, MIN_MEMORY), 256 * K, "and the second");
        for (flags, name) in [(0, "default"), (MIN_TIME, "MIN_TIME"), (MIN_MEMORY, "MIN_MEMORY")] {
            assert_eq!(place(64 * K, 256 * K, flags), 256 * K, "{name}");
        }
        assert_eq!(place(64 * K, 512 * K, 0), u64::MAX, "no hole starts on 512 KiB");
    }

    /// The search gives the same answers as the released file's, so
    /// only its cost can be told apart: it must not walk every free
    /// piece of a heap to refuse. The assertion is on the ratio of two
    /// times measured here, each the least of seven runs: about 1 now,
    /// about 300 with the released file (113 us against 0.36 us).
    #[test]
    fn a_refusal_does_not_walk_the_free_pieces() {
        let (few, many) = (Fragmented::new(16), Fragmented::new(64 << 10));
        let (few, many) = (few.refusal(20_000), many.refusal(200));
        println!("a refusal by a heap of 8 free pieces {few:?}, of 32,768 free pieces {many:?}");
        assert!(many < few * 32, "8 free pieces {few:?}, 32,768 free pieces {many:?}");
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[test]
    fn sparse_pool_rescans_only_after_mutation_or_threshold_change() {
        let mut pool = SparsePool::default();
        let scans = Cell::new(0);
        for (revision, most, expected) in [(7, 500, 1), (7, 500, 1), (8, 500, 2), (8, 750, 3)] {
            pool.refresh(revision, most, |blocks| {
                scans.set(scans.get() + 1);
                blocks.clear();
                blocks.push([revision, 64]);
                true
            });
            assert_eq!(scans.get(), expected);
            assert_eq!(pool.blocks, [[revision, 64]]);
        }
        pool.refresh(9, 750, |_| false);
        assert!(pool.blocks.is_empty(), "a failed scan must not publish stale ids");
        pool.refresh(9, 750, |blocks| {
            blocks.push([19, 32]);
            true
        });
        assert_eq!(pool.blocks, [[19, 32]]);
    }

    #[test]
    fn a_failed_make_rests_before_the_next_try() {
        assert!(retry_due(0, 0, 0));
        assert!(!retry_due(100, 1, 1099));
        assert!(retry_due(100, 1, 1100));
        assert!(!retry_due(1100, 2, 3099));
        assert!(retry_due(1100, 2, 3100));
        assert_eq!(retry_delay_ms(1), 1000);
        assert_eq!(retry_delay_ms(2), 2000);
        assert_eq!(retry_delay_ms(3), 4000);
        assert_eq!(retry_delay_ms(7), MAX_RETRY_AFTER_MS);
        assert_eq!(retry_delay_ms(u32::MAX), MAX_RETRY_AFTER_MS);
    }

    #[test]
    fn a_failed_make_is_retried_after_the_rest_and_a_made_one_is_kept() {
        let cell = AllocatorCell::new();
        let tries = AtomicUsize::new(0);
        let now = Cell::new(10);
        let fail = || {
            tries.fetch_add(1, Ordering::Relaxed);
            None
        };
        assert!(cell.get_or_make(|| now.get(), fail).is_none());
        assert_eq!(tries.load(Ordering::Relaxed), 1);
        // Still resting: no new try is made.
        now.set(500);
        assert!(cell
            .get_or_make(|| now.get(), || {
                tries.fetch_add(1, Ordering::Relaxed);
                None
            })
            .is_none());
        assert_eq!(tries.load(Ordering::Relaxed), 1);
        // Rested: tried again, and this make succeeds and is kept.
        now.set(1010);
        assert!(cell
            .get_or_make(|| now.get(), || {
                tries.fetch_add(1, Ordering::Relaxed);
                Some(Allocator(std::ptr::null_mut()))
            })
            .is_some());
        assert_eq!(tries.load(Ordering::Relaxed), 2);
        now.set(2000);
        assert!(cell
            .get_or_make(|| now.get(), || {
                tries.fetch_add(1, Ordering::Relaxed);
                None
            })
            .is_some());
        assert_eq!(tries.load(Ordering::Relaxed), 2);
        assert!(cell.get().is_some());
    }

    /// A make that takes longer than the rest and then fails: the rest
    /// runs from the failure, so the next try waits a full
    /// [`RETRY_AFTER_MS`] past it, not past when the make started.
    #[test]
    fn a_slow_failed_make_rests_a_full_rest_from_its_failure() {
        let cell = AllocatorCell::new();
        let tries = AtomicUsize::new(0);
        let now = Cell::new(10);
        // The make starts at t=10 and fails at t=1510.
        assert!(cell
            .get_or_make(|| now.get(), || {
                tries.fetch_add(1, Ordering::Relaxed);
                now.set(now.get() + 1500);
                None
            })
            .is_none());
        assert_eq!(tries.load(Ordering::Relaxed), 1);
        // 490 ms after the failure (well past a rest from the start):
        // still resting, no new try is made.
        now.set(2000);
        assert!(cell
            .get_or_make(|| now.get(), || {
                tries.fetch_add(1, Ordering::Relaxed);
                Some(Allocator(std::ptr::null_mut()))
            })
            .is_none());
        assert_eq!(tries.load(Ordering::Relaxed), 1);
        // 999 ms after the failure: still resting.
        now.set(2509);
        assert!(cell
            .get_or_make(|| now.get(), || {
                tries.fetch_add(1, Ordering::Relaxed);
                Some(Allocator(std::ptr::null_mut()))
            })
            .is_none());
        assert_eq!(tries.load(Ordering::Relaxed), 1);
        // A full rest after the failure: tried again, and kept.
        now.set(2510);
        assert!(cell
            .get_or_make(|| now.get(), || {
                tries.fetch_add(1, Ordering::Relaxed);
                Some(Allocator(std::ptr::null_mut()))
            })
            .is_some());
        assert_eq!(tries.load(Ordering::Relaxed), 2);
    }

    #[test]
    fn small_cards_get_smaller_heaps() {
        assert_eq!(block_for(6 << 30), SMALL_CARD_BLOCK);
        assert_eq!(block_for(8 << 30), SMALL_CARD_BLOCK);
        assert_eq!(block_for(12 << 30), BLOCK);
        assert_eq!(block_for(0), BLOCK);
        assert_eq!(SMALL_CARD_BLOCK & 0xFFFF, 0);
    }

    /// A failure at t=0 still rests: the stored stamp is `max(1)`, so it
    /// cannot read as "never failed" and retry every placement.
    #[test]
    fn a_failure_at_zero_rests_before_the_next_try() {
        let cell = AllocatorCell::new();
        let tries = AtomicUsize::new(0);
        let now = Cell::new(0);
        assert!(cell
            .get_or_make(|| now.get(), || {
                tries.fetch_add(1, Ordering::Relaxed);
                None
            })
            .is_none());
        assert_eq!(tries.load(Ordering::Relaxed), 1);
        // Not rested yet (the stamp is 1, so t=1000 is only 999 ms later):
        // no new try is made.
        now.set(1000);
        assert!(cell
            .get_or_make(|| now.get(), || {
                tries.fetch_add(1, Ordering::Relaxed);
                Some(Allocator(std::ptr::null_mut()))
            })
            .is_none());
        assert_eq!(tries.load(Ordering::Relaxed), 1);
        // Rested: tried again, and this make succeeds.
        now.set(1001);
        assert!(cell
            .get_or_make(|| now.get(), || {
                tries.fetch_add(1, Ordering::Relaxed);
                Some(Allocator(std::ptr::null_mut()))
            })
            .is_some());
        assert_eq!(tries.load(Ordering::Relaxed), 2);
    }

    /// Concurrent placements fall back while the first make is in progress;
    /// its successful allocator is published once for later placements.
    #[test]
    fn concurrent_arrivals_make_and_publish_once() {
        use std::sync::{Arc, Barrier, mpsc};
        use std::time::Duration;

        let cell = Arc::new(AllocatorCell::new());
        let makes = Arc::new(AtomicUsize::new(0));
        let entered = Arc::new(Barrier::new(2));
        let release = Arc::new(Barrier::new(2));

        let maker_cell = Arc::clone(&cell);
        let maker_makes = Arc::clone(&makes);
        let maker_entered = Arc::clone(&entered);
        let maker_release = Arc::clone(&release);
        let maker = std::thread::spawn(move || {
            maker_cell
                .get_or_make(
                    || 10,
                    || {
                        maker_makes.fetch_add(1, Ordering::Relaxed);
                        maker_entered.wait();
                        maker_release.wait();
                        Some(Allocator(std::ptr::null_mut()))
                    },
                )
                .map(|a| a as *const Allocator as usize)
        });
        entered.wait();

        let (tx, rx) = mpsc::channel();
        let workers_ready = Arc::new(Barrier::new(8));
        let workers: Vec<_> = (0..7)
            .map(|_| {
                let cell = Arc::clone(&cell);
                let tx = tx.clone();
                let workers_ready = Arc::clone(&workers_ready);
                std::thread::spawn(move || {
                    let _ = workers_ready.wait();
                    let result = cell
                        .get_or_make(|| 10, || panic!("a placement must not start a second make"))
                        .map(|a| a as *const Allocator as usize);
                    tx.send(result).unwrap();
                })
            })
            .collect();
        drop(tx);
        let _ = workers_ready.wait();

        let mut arrivals = Vec::new();
        for _ in 0..7 {
            match rx.recv_timeout(Duration::from_secs(2)) {
                Ok(result) => arrivals.push(result),
                Err(_) => break,
            }
        }
        release.wait();
        let published = maker.join().unwrap();
        for worker in workers {
            worker.join().unwrap();
        }

        assert_eq!(
            arrivals.len(),
            7,
            "all concurrent placements return while the make is still blocked"
        );
        assert!(
            arrivals.iter().all(Option::is_none),
            "placements during the make fall back instead of waiting"
        );
        assert_eq!(makes.load(Ordering::Relaxed), 1);
        let published = published.expect("the first make publishes the allocator");
        assert_eq!(
            Some(published),
            cell.get().map(|a| a as *const Allocator as usize)
        );
    }

    /// A panicking make must release the reservation for a later retry.
    #[test]
    fn a_panicking_make_releases_the_making_slot() {
        let cell = AllocatorCell::new();
        let panic = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _ = cell.get_or_make(|| 10, || panic!("injected allocator make panic"));
        }));
        assert!(panic.is_err());
        assert!(
            cell.get_or_make(|| 10, || Some(Allocator(std::ptr::null_mut())))
                .is_some()
        );
    }

    /// A slow failed make must not hold up the other placement threads.
    /// After it fails, repeated failures back off from one to two seconds.
    #[test]
    fn a_failing_make_does_not_block_placements_and_backs_off() {
        use std::sync::{Arc, Barrier, mpsc};
        use std::time::Duration;

        let cell = Arc::new(AllocatorCell::new());
        let tries = Arc::new(AtomicUsize::new(0));
        let entered = Arc::new(Barrier::new(2));
        let release = Arc::new(Barrier::new(2));

        let first_cell = Arc::clone(&cell);
        let first_tries = Arc::clone(&tries);
        let first_entered = Arc::clone(&entered);
        let first_release = Arc::clone(&release);
        let first = std::thread::spawn(move || {
            let _ = first_cell.get_or_make(
                || 100,
                || {
                    first_tries.fetch_add(1, Ordering::Relaxed);
                    first_entered.wait();
                    first_release.wait();
                    None
                },
            );
        });
        entered.wait();

        let (tx, rx) = mpsc::channel();
        let workers_ready = Arc::new(Barrier::new(9));
        let workers: Vec<_> = (0..8)
            .map(|_| {
                let cell = Arc::clone(&cell);
                let tries = Arc::clone(&tries);
                let tx = tx.clone();
                let workers_ready = Arc::clone(&workers_ready);
                std::thread::spawn(move || {
                    let _ = workers_ready.wait();
                    let result = cell.get_or_make(
                        || 100,
                        || {
                            tries.fetch_add(1, Ordering::Relaxed);
                            None
                        },
                    );
                    tx.send(result.is_none()).unwrap();
                })
            })
            .collect();
        drop(tx);
        let _ = workers_ready.wait();

        let mut returned_while_making = 0;
        for _ in 0..8 {
            match rx.recv_timeout(Duration::from_secs(2)) {
                Ok(returned_none) => {
                    assert!(
                        returned_none,
                        "a placement falls back while the make is busy"
                    );
                    returned_while_making += 1;
                }
                Err(_) => break,
            }
        }
        release.wait();
        first.join().unwrap();
        for worker in workers {
            worker.join().unwrap();
        }
        assert_eq!(
            returned_while_making, 8,
            "all placements must fall back without waiting for the make"
        );
        assert_eq!(tries.load(Ordering::Relaxed), 1);

        // First failure at t=100: the first retry is due at t=1100.
        assert!(
            cell.get_or_make(
                || 1099,
                || {
                    tries.fetch_add(1, Ordering::Relaxed);
                    None
                },
            )
            .is_none()
        );
        assert_eq!(tries.load(Ordering::Relaxed), 1);
        assert!(
            cell.get_or_make(
                || 1100,
                || {
                    tries.fetch_add(1, Ordering::Relaxed);
                    None
                },
            )
            .is_none()
        );
        assert_eq!(tries.load(Ordering::Relaxed), 2);

        // Second failure at t=1100: the next retry is due after two seconds.
        assert!(
            cell.get_or_make(
                || 3099,
                || {
                    tries.fetch_add(1, Ordering::Relaxed);
                    None
                },
            )
            .is_none()
        );
        assert_eq!(tries.load(Ordering::Relaxed), 2);
        assert!(
            cell.get_or_make(
                || 3100,
                || {
                    tries.fetch_add(1, Ordering::Relaxed);
                    None
                },
            )
            .is_none()
        );
        assert_eq!(tries.load(Ordering::Relaxed), 3);
    }

    /// A title texture is a piece only where it fits a heap of this run's
    /// size: on a small card's 32 MB heaps a 48 MB one stays committed.
    #[test]
    fn a_title_piece_fits_the_heaps_of_this_card() {
        let big = 48 << 20;
        assert!(!fits_a_heap(big, 64 << 10, block_for(8 << 30)));
        assert!(fits_a_heap(big, 64 << 10, block_for(12 << 30)));
        assert!(fits_a_heap(SMALL_CARD_BLOCK, 64 << 10, SMALL_CARD_BLOCK));
        assert!(!fits_a_heap(u64::MAX, 64 << 10, BLOCK));
        assert!(!fits_a_heap(4096, 0, BLOCK));
    }

    /// #1181: the title reads some textures after it releases them. A title
    /// texture placed in a piece gives the piece back when the host destroys
    /// it, while its heap stays as long as another texture has a piece of it
    /// (so a late read lands in mapped memory); the next texture takes the
    /// freed space with no new heap; once every texture is gone the heaps go
    /// back by the allocator's own rule (at most one empty heap a pool),
    /// nothing held past it; and a piece no texture took goes back. With the
    /// debug layer, where there is one: no warning or error, and the device
    /// stays.
    #[test]
    #[ignore = "requires a D3D12 device"]
    fn title_pieces_are_taken_again_and_their_heaps_go_back_by_the_allocators_rule() {
        use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
        use windows::Win32::Graphics::Direct3D12::{
            D3D12_BARRIER_LAYOUT_COMMON, D3D12_INFO_QUEUE_FILTER, D3D12_INFO_QUEUE_FILTER_DESC,
            D3D12_MESSAGE_SEVERITY, D3D12_MESSAGE_SEVERITY_INFO, D3D12_MESSAGE_SEVERITY_MESSAGE,
            D3D12_RESOURCE_DESC1, D3D12_RESOURCE_DIMENSION_TEXTURE2D, D3D12_TEXTURE_LAYOUT_UNKNOWN,
            D3D12CreateDevice, D3D12GetDebugInterface, ID3D12Debug, ID3D12Device, ID3D12Device10, ID3D12InfoQueue,
            ID3D12Resource,
        };
        use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_BC3_UNORM, DXGI_SAMPLE_DESC};
        use windows::Win32::Graphics::Dxgi::{
            CreateDXGIFactory2, DXGI_CREATE_FACTORY_FLAGS, IDXGIAdapter, IDXGIFactory4,
        };
        use windows::core::Interface;
        // The debug layer removes the devices the process made before it
        // (descriptor::host's test): a process of its own.
        const CHILD: &str = "LARP_TEST_DEBUG_LAYER_CHILD";
        const NAME: &str =
            "texheap::tests::title_pieces_are_taken_again_and_their_heaps_go_back_by_the_allocators_rule";
        if std::env::var_os(CHILD).is_none() {
            let out = std::process::Command::new(std::env::current_exe().expect("this test binary"))
                .args(["--exact", NAME, "--ignored", "--test-threads=1", "--nocapture"])
                .env(CHILD, "1")
                .output()
                .expect("the test binary started again");
            let said = format!("{}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
            assert!(out.status.success() && said.contains("1 passed;"), "{said}");
            return;
        }
        // SAFETY: plain D3D12 calls on objects made here; the allocator is
        // made on this device and outlives every piece taken of it.
        unsafe {
            let mut debug: Option<ID3D12Debug> = None;
            if D3D12GetDebugInterface(&mut debug).is_ok()
                && let Some(debug) = &debug
            {
                debug.EnableDebugLayer();
            }
            let mut device: Option<ID3D12Device> = None;
            D3D12CreateDevice(None, D3D_FEATURE_LEVEL_12_0, &mut device).expect("a device");
            let device = device.expect("a device");
            let queue: Option<ID3D12InfoQueue> = device.cast().ok();
            println!("debug layer: {}", if queue.is_some() { "on" } else { "none on this host" });
            if let Some(queue) = &queue {
                let mut deny: [D3D12_MESSAGE_SEVERITY; 2] =
                    [D3D12_MESSAGE_SEVERITY_INFO, D3D12_MESSAGE_SEVERITY_MESSAGE];
                let filter = D3D12_INFO_QUEUE_FILTER {
                    DenyList: D3D12_INFO_QUEUE_FILTER_DESC {
                        NumSeverities: deny.len() as u32,
                        pSeverityList: deny.as_mut_ptr(),
                        ..Default::default()
                    },
                    ..Default::default()
                };
                queue.PushStorageFilter(&filter).expect("a storage filter");
                queue.ClearStoredMessages();
            }
            let placer: ID3D12Device10 = device.cast().expect("CreatePlacedResource2 (ID3D12Device10)");
            let adapter: IDXGIAdapter = CreateDXGIFactory2::<IDXGIFactory4>(DXGI_CREATE_FACTORY_FLAGS(0))
                .and_then(|f| f.EnumAdapterByLuid(device.GetAdapterLuid()))
                .expect("the device's adapter");
            let mut raw = std::ptr::null_mut();
            larp_d3d12ma_create(device.as_raw(), adapter.as_raw(), BLOCK, &mut raw).ok().expect("the allocator");
            let allocator = Allocator(raw);
            let heaps = || {
                let (mut count, mut bytes, mut spare) = (0u64, 0u64, 0u64);
                larp_d3d12ma_blocks(raw, &mut count, &mut bytes, &mut spare);
                count
            };
            let taken = || {
                let (mut all, mut taken) = (0u64, 0u64);
                larp_d3d12ma_bytes(raw, &mut all, &mut taken);
                taken
            };
            let quiet = |what: &str| {
                if let Some(queue) = &queue {
                    let n = queue.GetNumStoredMessages();
                    assert_eq!(n, 0, "{what}: {n} warnings or errors from the debug layer");
                }
                device.GetDeviceRemovedReason().expect(what);
            };
            // The report's texture: 2048x2048 BC3 with its levels, read 8 to
            // 11 s after the title released it.
            let bc3 = D3D12_RESOURCE_DESC1 {
                Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                Width: 2048,
                Height: 2048,
                DepthOrArraySize: 1,
                MipLevels: 12,
                Format: DXGI_FORMAT_BC3_UNORM,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
                ..Default::default()
            };
            let size = device.GetResourceAllocationInfo(0, &[plain_desc(&bc3)]).SizeInBytes;
            // A texture placed as `crate::resource` `host_texture` places it:
            // its heap (as a pointer) and the texture.
            let place = || -> (usize, ID3D12Resource) {
                let mut desc = bc3;
                let info = device.GetResourceAllocationInfo(0, &[plain_desc(&desc)]);
                let piece = piece_for(&allocator, &device, &mut desc, info.SizeInBytes, info.Alignment, true, true)
                    .expect("a piece");
                let heap = piece.heap().as_raw() as usize;
                let mut texture: Option<ID3D12Resource> = None;
                placer
                    .CreatePlacedResource2(
                        piece.heap(),
                        piece.offset(),
                        &desc,
                        D3D12_BARRIER_LAYOUT_COMMON,
                        None,
                        None,
                        &mut texture,
                    )
                    .expect("a texture placed in the piece");
                let texture = texture.expect("a texture placed in the piece");
                assert!(piece.attach(&texture), "the texture holds its piece");
                (heap, texture)
            };

            let (heap_a, a) = place();
            let (heap_b, b) = place();
            assert_eq!(heap_a, heap_b, "two textures of this size share a heap");
            assert_eq!(heaps(), 1);
            let held = taken();
            assert_eq!(held, 2 * size);
            quiet("two textures placed");

            // The title releases one: its piece goes back, its heap stays
            // while the other has a piece of it.
            drop(a);
            assert_eq!(taken(), held - size, "the released texture's piece went back to the allocator");
            assert_eq!(heaps(), 1, "the heap stays while another texture has a piece of it");

            // The next texture takes free space of that heap: no new heap.
            let (heap_c, c) = place();
            assert_eq!(heap_c, heap_a, "the next texture is placed in the heap there is");
            assert_eq!(heaps(), 1, "no heap made for it");
            assert_eq!(taken(), held);

            // A piece no texture took goes back.
            let mut desc = bc3;
            let piece = piece_for(&allocator, &device, &mut desc, size, 64 << 10, true, true).expect("a piece");
            assert_eq!(taken(), held + size);
            drop(piece);
            assert_eq!(taken(), held, "a piece no texture took went back");

            // Several heaps' worth, then every texture gone: the heaps go
            // back by the allocator's rule, at most one empty heap kept.
            let many: Vec<_> = (0..2 * (BLOCK / size) + 1).map(|_| place()).collect();
            assert!(heaps() >= 2, "{} heaps for {} textures", heaps(), many.len() + 2);
            quiet("several heaps of textures placed");
            drop((b, c, many));
            assert_eq!(taken(), 0, "every piece went back");
            assert!(heaps() <= 1, "{} empty heaps kept: none is held past the allocator's rule", heaps());
            quiet("every texture released");
        }
    }

    /// End-to-end hardware verification of commit-pressure memory return
    /// under the D3D12 debug layer: drives `commit_pressure::note`
    /// (`Normal -> Tight -> Critical`) -> `mips::trim_kept` -> `Hosted::drop`
    /// -> `host::retire` -> hardware GPU fence -> `host::bury` -> D3D12MA 64 MiB
    /// mip-heap release (both NVIDIA/AMD `keep_empty = 0` and Intel
    /// `keep_empty = 1` with `empty_ceiling(..., Critical) == SPARE_LEAST`),
    /// asserting 0 D3D12 debug warnings/errors, `GetDeviceRemovedReason == S_OK`,
    /// deferral until fence completion, and Windows private/system commit drops.
    ///
    /// `cargo test -p larp-gpu --lib texheap::tests::commit_pressure_mip_trim_reclaims_commit_under_debug_layer -- --exact --ignored --nocapture`
    #[test]
    #[ignore = "requires a hardware D3D12 adapter; measures end-to-end commit_pressure -> mips::trim_kept -> D3D12MA commit reclaim under the debug layer"]
    fn commit_pressure_mip_trim_reclaims_commit_under_debug_layer() {
        use crate::commit_pressure::{self, CommitPressure, Reading};
        use windows::Win32::Foundation::{CloseHandle, HANDLE, WAIT_OBJECT_0};
        use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
        use windows::Win32::Graphics::Direct3D12::{
            D3D12_COMMAND_LIST_TYPE_DIRECT, D3D12_COMMAND_QUEUE_DESC, D3D12_FENCE_FLAG_NONE,
            D3D12_INFO_QUEUE_FILTER, D3D12_INFO_QUEUE_FILTER_DESC, D3D12_MESSAGE_SEVERITY,
            D3D12_MESSAGE_SEVERITY_INFO, D3D12_MESSAGE_SEVERITY_MESSAGE, D3D12_RESOURCE_DESC,
            D3D12_RESOURCE_DIMENSION_TEXTURE2D, D3D12_RESOURCE_STATE_COMMON,
            D3D12_TEXTURE_LAYOUT_UNKNOWN, D3D12CreateDevice, D3D12GetDebugInterface,
            ID3D12CommandAllocator, ID3D12CommandList, ID3D12CommandQueue, ID3D12Debug,
            ID3D12Device, ID3D12Fence, ID3D12GraphicsCommandList, ID3D12InfoQueue, ID3D12Resource,
        };
        use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_BC3_UNORM, DXGI_SAMPLE_DESC};
        use windows::Win32::Graphics::Dxgi::{
            CreateDXGIFactory2, DXGI_ADAPTER_FLAG_REMOTE, DXGI_ADAPTER_FLAG_SOFTWARE,
            DXGI_CREATE_FACTORY_FLAGS, IDXGIAdapter, IDXGIFactory4,
        };
        use windows::Win32::System::Threading::{CreateEventW, WaitForSingleObject};
        use windows::core::Interface;

        const CHILD: &str = "TEST_COMMIT_PRESSURE_DEBUG_CHILD";
        const NAME: &str = "texheap::tests::commit_pressure_mip_trim_reclaims_commit_under_debug_layer";
        if std::env::var_os(CHILD).is_none() {
            let out = std::process::Command::new(std::env::current_exe().expect("this test binary"))
                .args(["--exact", NAME, "--ignored", "--test-threads=1", "--nocapture"])
                .env(CHILD, "1")
                .env("LARP_COMMIT_PRESSURE", "1")
                .output()
                .expect("the test binary started again");
            let said = format!(
                "{}{}",
                String::from_utf8_lossy(&out.stdout),
                String::from_utf8_lossy(&out.stderr)
            );
            print!("{said}");
            assert!(out.status.success() && said.contains("1 passed;"), "{said}");
            return;
        }

        let commit = || -> (u64, u64) {
            let priv_b = crate::host::private_bytes();
            let sys_b = crate::host::system_commit().map_or(0, |(u, _)| u);
            (priv_b, sys_b)
        };
        let say = |label: &str, base: (u64, u64), heaps_info: [u64; 3]| -> (u64, u64) {
            let now = commit();
            let dp = (now.0 >> 20) as i64 - (base.0 >> 20) as i64;
            let ds = (now.1 >> 20) as i64 - (base.1 >> 20) as i64;
            println!(
                "{label:<32} heaps={:>2} (empty={:>2}, {:>4} MiB) | priv={:>5} MiB ({:+5}) | sys={:>6} MiB ({:+5})",
                heaps_info[0],
                heaps_info[2],
                heaps_info[1] >> 20,
                now.0 >> 20,
                dp,
                now.1 >> 20,
                ds,
            );
            now
        };

        // SAFETY: plain D3D12/DXGI/Win32 calls on objects created in this
        // isolated child process; every placed texture is retired via
        // `host::retire` and only dropped after its GPU fence completes.
        unsafe {
            let Ok(factory) = CreateDXGIFactory2::<IDXGIFactory4>(DXGI_CREATE_FACTORY_FLAGS(0)) else {
                println!("skipping: DXGI factory unavailable");
                return;
            };
            let mut hardware: Option<(IDXGIAdapter, String)> = None;
            for i in 0.. {
                let Ok(adapter) = factory.EnumAdapters1(i) else { break };
                let Ok(desc) = adapter.GetDesc1() else { continue };
                let software = desc.Flags & (DXGI_ADAPTER_FLAG_SOFTWARE.0 | DXGI_ADAPTER_FLAG_REMOTE.0) as u32 != 0;
                if !software {
                    let end = desc.Description.iter().position(|&c| c == 0).unwrap_or(desc.Description.len());
                    let name = String::from_utf16_lossy(&desc.Description[..end]);
                    hardware = Some((adapter.into(), name));
                    break;
                }
            }
            let Some((adapter, adapter_name)) = hardware else {
                println!("skipping: no hardware D3D12 adapter");
                return;
            };

            let mut debug: Option<ID3D12Debug> = None;
            if D3D12GetDebugInterface(&mut debug).is_ok()
                && let Some(debug) = &debug
            {
                debug.EnableDebugLayer();
            }
            let mut device: Option<ID3D12Device> = None;
            if let Err(e) = D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_12_0, &mut device) {
                println!("skipping: D3D12CreateDevice failed on {adapter_name}: {e}");
                return;
            }
            let Some(device) = device else {
                println!("skipping: D3D12CreateDevice returned no device");
                return;
            };
            let info_queue: Option<ID3D12InfoQueue> = device.cast().ok();
            println!(
                "adapter: {adapter_name} | debug layer: {}",
                if info_queue.is_some() { "on" } else { "unavailable on this host" }
            );
            if let Some(q) = &info_queue {
                let mut deny: [D3D12_MESSAGE_SEVERITY; 2] =
                    [D3D12_MESSAGE_SEVERITY_INFO, D3D12_MESSAGE_SEVERITY_MESSAGE];
                let filter = D3D12_INFO_QUEUE_FILTER {
                    DenyList: D3D12_INFO_QUEUE_FILTER_DESC {
                        NumSeverities: deny.len() as u32,
                        pSeverityList: deny.as_mut_ptr(),
                        ..Default::default()
                    },
                    ..Default::default()
                };
                q.PushStorageFilter(&filter).expect("storage filter");
                q.ClearStoredMessages();
            }

            let cmd_queue: ID3D12CommandQueue = device
                .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                    Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                    ..Default::default()
                })
                .expect("command queue");
            let cmd_alloc: ID3D12CommandAllocator =
                device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).expect("command allocator");
            let cmd_list: ID3D12GraphicsCommandList = device
                .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &cmd_alloc, None)
                .expect("command list");
            cmd_list.Close().expect("initial close");
            let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("fence");
            let fence_event: HANDLE = CreateEventW(None, false, false, None).expect("fence event");
            let mut fence_val = 0u64;

            let mut raw = std::ptr::null_mut();
            larp_d3d12ma_create(device.as_raw(), adapter.as_raw(), BLOCK, &mut raw)
                .ok()
                .expect("allocator");

            let blocks = || -> [u64; 3] {
                let (mut count, mut bytes, mut spare) = (0u64, 0u64, 0u64);
                larp_d3d12ma_blocks(raw, &mut count, &mut bytes, &mut spare);
                [count, bytes, spare]
            };
            let quiet = |what: &str| {
                if let Some(q) = &info_queue {
                    let n = q.GetNumStoredMessages();
                    assert_eq!(n, 0, "{what}: {n} warnings or errors from D3D12 debug layer");
                }
                device.GetDeviceRemovedReason().expect(what);
            };
            let mut submit_gpu = |textures: &[ID3D12Resource]| -> u64 {
                cmd_alloc.Reset().expect("reset alloc");
                cmd_list.Reset(&cmd_alloc, None).expect("reset list");
                for tex in textures {
                    cmd_list.DiscardResource(tex, None);
                }
                cmd_list.Close().expect("close list");
                let list: ID3D12CommandList = cmd_list.cast().expect("cast list");
                cmd_queue.ExecuteCommandLists(&[Some(list)]);
                fence_val += 1;
                cmd_queue.Signal(&fence, fence_val).expect("signal fence");
                crate::host::test_mark_submission_started(fence_val);
                fence_val
            };
            let wait_and_bury = |stamp: u64| {
                if fence.GetCompletedValue() < stamp {
                    fence.SetEventOnCompletion(stamp, fence_event).expect("SetEventOnCompletion");
                    let waited = WaitForSingleObject(fence_event, 10_000);
                    assert_eq!(waited, WAIT_OBJECT_0, "GPU fence timed out");
                }
                cmd_alloc.Reset().expect("reset alloc after fence");
                cmd_list.Reset(&cmd_alloc, None).expect("reset list after fence");
                cmd_list.Close().expect("close list after fence");
                crate::host::test_finish_submission(stamp);
            };

            let desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                Width: 2048,
                Height: 2048,
                DepthOrArraySize: 1,
                MipLevels: 12,
                Format: DXGI_FORMAT_BC3_UNORM,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
                ..Default::default()
            };
            let tex_size = device.GetResourceAllocationInfo(0, &[desc]).SizeInBytes;
            let per_heap = (BLOCK / tex_size) as usize;
            let place = || -> (ID3D12Resource, u64) {
                let mut tex_raw = std::ptr::null_mut();
                let (mut bytes, mut how, mut saved) = (0u64, 0u32, 0u64);
                larp_d3d12ma_texture(
                    raw,
                    device.as_raw(),
                    &desc,
                    D3D12_RESOURCE_STATE_COMMON.0,
                    1,
                    &mut tex_raw,
                    &mut bytes,
                    &mut how,
                    &mut saved,
                )
                .ok()
                .expect("larp_d3d12ma_texture");
                (ID3D12Resource::from_raw(tex_raw), bytes)
            };

            // Warm-up: prime the WDDM/driver one-time deferred-destroy ring
            // (3 x 64 MiB on NVIDIA) so steady-state commit drops measure 1:1.
            larp_d3d12ma_set_keep_empty(raw, 0);
            let w0 = say("W0 cold baseline", commit(), blocks());
            let warm: Vec<_> = (0..5 * per_heap).map(|_| place()).collect();
            let w1 = say("W1 warm-up placed (5 heaps)", w0, blocks());
            drop(warm);
            larp_d3d12ma_keep_empty(raw, 0);
            let _ = say("W2 warm-up cleared", w1, blocks());
            assert_eq!(blocks()[0], 0);
            quiet("warm-up");

            // Phase 1: NVIDIA/AMD path (keep_empty = 0).
            // Place 8 x 64 MiB heaps (512 MiB) into mips::Store via Hosted::with_test_texture.
            let n1 = 8 * per_heap;
            let p1_base = say("P1_0 baseline (keep_empty=0)", commit(), blocks());
            let mut seeded = Vec::with_capacity(n1);
            let mut total_bytes = 0u64;
            for i in 0..n1 {
                let (tex, bytes) = place();
                total_bytes += bytes;
                seeded.push((i as u32, crate::texevents::Hosted::with_test_texture(tex, bytes), bytes));
            }
            crate::mips::test_seed_kept(total_bytes, seeded);
            let p1_placed = say("P1_1 placed 8 heaps (kept)", p1_base, blocks());
            assert_eq!(blocks()[0], 8);
            assert_eq!(crate::mips::kept_bytes(), total_bytes);

            // Submit GPU work referencing all 88 textures; keep submission 1 in flight.
            let stamp1 = {
                let live = crate::mips::test_kept_resources();
                assert_eq!(live.len(), n1);
                submit_gpu(&live)
            };
            // Normal -> Tight (headroom 2 GiB < 3 GiB): mips::trim_kept halves ceiling immediately,
            // retiring oldest 44 textures into host::RETIRED without freeing live GPU heaps yet.
            commit_pressure::note(Reading {
                used: 30 << 30,
                limit: 32 << 30,
                growth: 0,
                headroom: 2 << 30,
            });
            assert_eq!(commit_pressure::current(), CommitPressure::Tight);
            assert!(crate::mips::kept_bytes() <= total_bytes / 2, "Tight must halve kept_bytes");
            assert!(crate::host::retired_waiting() > 0, "retired textures must wait for submission {stamp1}");
            assert_eq!(blocks()[0], 8, "heaps stay allocated until GPU submission completes");
            let p1_tight_pre = say("P1_2a Tight (pre-fence)", p1_placed, blocks());

            // Fence 1 finishes -> host::bury drops retired textures -> D3D12MA releases emptied heaps.
            wait_and_bury(stamp1);
            assert_eq!(crate::host::retired_waiting(), 0);
            let p1_tight_post = say("P1_2b Tight (post-fence)", p1_tight_pre, blocks());
            let heaps_after_tight = blocks()[0];
            assert!(heaps_after_tight <= 5, "expected <= 5 heaps after Tight trim, got {heaps_after_tight}");
            let tight_drop = p1_tight_pre.0.saturating_sub(p1_tight_post.0);
            assert!(
                tight_drop >= BLOCK,
                "expected >= 64 MiB private commit drop after Tight fence, got {} MiB",
                tight_drop >> 20
            );
            quiet("Phase 1 Tight");

            // Submit GPU work referencing the remaining kept textures; keep submission 2 in flight.
            let stamp2 = {
                let live = crate::mips::test_kept_resources();
                assert!(!live.is_empty());
                submit_gpu(&live)
            };
            // Tight -> Critical (headroom 1 GiB < 1.5 GiB): mips::trim_kept empties kept store to 0.
            commit_pressure::note(Reading {
                used: 31 << 30,
                limit: 32 << 30,
                growth: 0,
                headroom: 1 << 30,
            });
            assert_eq!(commit_pressure::current(), CommitPressure::Critical);
            assert_eq!(crate::mips::kept_bytes(), 0, "Critical must empty kept_bytes");
            assert!(crate::host::retired_waiting() > 0, "retired textures must wait for submission {stamp2}");
            let p1_crit_pre = say("P1_3a Critical (pre-fence)", p1_tight_post, blocks());

            wait_and_bury(stamp2);
            assert_eq!(crate::host::retired_waiting(), 0);
            let p1_crit_post = say("P1_3b Critical (post-fence)", p1_crit_pre, blocks());
            assert!(blocks()[0] <= 1, "upstream D3D12MA keeps at most 1 empty heap, got {}", blocks()[0]);
            let total_drop = p1_placed.0.saturating_sub(p1_crit_post.0);
            assert!(
                total_drop >= 6 * BLOCK,
                "expected >= 384 MiB total private commit drop after Critical fence, got {} MiB",
                total_drop >> 20
            );
            larp_d3d12ma_keep_empty(raw, 0);
            let _ = say("P1_3c keep_empty(0)", p1_crit_post, blocks());
            assert_eq!(blocks()[0], 0);
            quiet("Phase 1 Critical");

            // Phase 2: Intel path (keep_empty = 1 -> empty_ceiling(Critical) == SPARE_LEAST).
            commit_pressure::note(Reading {
                used: 26 << 30,
                limit: 32 << 30,
                growth: 0,
                headroom: 6 << 30,
            });
            assert_eq!(commit_pressure::current(), CommitPressure::Normal);
            larp_d3d12ma_set_keep_empty(raw, 1);

            let n2 = 5 * per_heap;
            let p2_base = say("P2_0 baseline (keep_empty=1)", commit(), blocks());
            let mut seeded2 = Vec::with_capacity(n2);
            let mut total_bytes2 = 0u64;
            for i in 0..n2 {
                let (tex, bytes) = place();
                total_bytes2 += bytes;
                seeded2.push((1000 + i as u32, crate::texevents::Hosted::with_test_texture(tex, bytes), bytes));
            }
            crate::mips::test_seed_kept(total_bytes2, seeded2);
            let p2_placed = say("P2_1 placed 5 heaps (kept)", p2_base, blocks());
            assert_eq!(blocks()[0], 5);

            let stamp3 = {
                let live = crate::mips::test_kept_resources();
                assert_eq!(live.len(), n2);
                submit_gpu(&live)
            };
            commit_pressure::note(Reading {
                used: 31 << 30,
                limit: 32 << 30,
                growth: 0,
                headroom: 1 << 30,
            });
            assert_eq!(commit_pressure::current(), CommitPressure::Critical);
            assert_eq!(crate::mips::kept_bytes(), 0);
            wait_and_bury(stamp3);
            let p2_kept_empty = say("P2_2 retired (5 empty kept)", p2_placed, blocks());
            assert_eq!(blocks()[0], 5);
            assert_eq!(blocks()[2], 5);

            let floor = empty_ceiling(512 << 20, CommitPressure::Critical);
            assert_eq!(floor, crate::cardmem::SPARE_LEAST);
            larp_d3d12ma_keep_empty(raw, floor);
            let p2_trimmed = say("P2_3 keep_empty(SPARE_LEAST)", p2_kept_empty, blocks());
            assert_eq!(blocks()[0], 2);
            assert_eq!(blocks()[2], 2);
            let intel_drop = p2_kept_empty.0.saturating_sub(p2_trimmed.0);
            assert!(
                intel_drop >= 2 * BLOCK,
                "expected >= 128 MiB private commit drop from Intel empty_ceiling, got {} MiB",
                intel_drop >> 20
            );
            quiet("Phase 2 Intel ceiling");

            larp_d3d12ma_keep_empty(raw, 0);
            let _ = say("P2_4 keep_empty(0) cleanup", p2_trimmed, blocks());
            assert_eq!(blocks()[0], 0);
            crate::mips::test_clear_kept();
            let _ = CloseHandle(fence_event);
            quiet("Phase 2 cleanup");
        }
    }
}
