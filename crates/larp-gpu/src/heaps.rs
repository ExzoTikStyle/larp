//! Host buffers cut from heaps of ours, for the buffers a frame makes and
//! lets go.
//!
//! A committed buffer is an allocation of the graphics kernel's on
//! Microsoft's runtime (`crate::made`): made and freed every frame by the
//! hundred, they keep the card at paging work. A placed buffer is a piece of
//! a heap that stays: making one maps nothing, and letting it go gives its
//! piece back for the next. vkd3d-proton cuts its buffers so by itself.
//!
//! A piece is whole multiples of 64 KiB, the alignment D3D12 places a
//! buffer on; it is given back when the host destroys the buffer, by a
//! private-data object of the buffer's that the host releases then (as
//! `crate::host`'s `Gone`). The layer lets a buffer go only once the
//! submissions that name it have finished (`crate::host::retire`, a list's
//! reset), so a piece is never taken again while the card may use it.
//!
//! What a piece holds when it is taken again is what the buffer before it
//! held: a committed buffer starts zeroed, a placed one does not. So only
//! buffers whose taker writes every byte it reads later are cut here: upload
//! memory the CPU fills, read-back buffers a copy fills, ray tracing's
//! structures, scratch, decoded inputs, instance arrays and compacted sizes
//! (zeroed by their maker), a list's indirect arguments, and buffer objects'
//! uploaded copies, whose every byte of the object goes up before their
//! first use (`crate::shadow`'s `Shadow::uploaded_copy`). Other host copies
//! of title memory, which are read where nothing was written, stay committed
//! (the fed graphics heap's is placed over a heap of its own, new and
//! zeroed: `Host::uav_buffer_in_heap`).
//!
//! A piece may also be taken with no buffer in it ([`Tiles`]): the memory
//! that tiles of a reserved buffer are mapped to, ray tracing's structure
//! memory and positions' pool (`crate::sparse`), whose takers write every
//! byte before it is read too.
//!
//! **Heaps go back.** A piece is taken from the fullest heap that has room
//! for it, so that pieces gather in few heaps and the others empty. Keep at
//! most one empty spare heap per kind to avoid frame-boundary churn; any
//! excess empty heap is released immediately in [`put_back`]. `Brief` spares
//! always expire after 30 seconds ([`SPARE_IDLE`]) of continuous disuse. Other
//! kinds keep their sole spare indefinitely when `crate::cardmem` reports ample
//! budget and headroom (or when DXGI reports no figures), and expire it after
//! 30 seconds of continuous disuse when local (`Place::Card`) or non-local
//! (`Place::Pc`) budget or headroom is tight. A heap's number stays its own
//! while it lives (pieces name it); a released one's number is taken by the
//! next heap made. Releasing is safe once every piece is free: a buffer's
//! piece is given back when the host destroys the buffer, and a [`Tiles`]
//! only once no tile is mapped to it and no submission may use it.
//!
//! **The lock.** `POOLS` protects only the table of heaps, their free pieces,
//! and idle spare timestamps. `CreateHeap`, `crate::cardmem::snapshot()`
//! (`cardmem::LOOK` -> DXGI `QueryVideoMemoryInfo` -> `texheap`), and heap
//! releases (`release` / `crate::host::retire`) happen strictly outside
//! `POOLS`. [`put_back`] (called from `Piece::release` during any buffer's
//! last `Release`, which may execute under a title lock where
//! `crate::cardmem::room()` forbids taking a look) never calls
//! `crate::cardmem::snapshot()`; budget-checked idle-spare expiry runs only
//! from [`second`] and [`take`]'s growth slow path.
//!
//! The opt-in RT split and timed spare release are adapted under GPL-3.0-or-later
//! from sousanamain/larp (91ab133c); `Brief` always expires after 30 seconds,
//! while the other kinds expire after 30 seconds only under `cardmem` pressure,
//! independent of upload ahead spare expiry.

use std::collections::BTreeMap;
use std::ffi::c_void;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::time::{Duration, Instant};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;
use windows::core::{GUID, HRESULT, IUnknown, Interface};

/// A heap's size, and the largest buffer cut from one (larger ones are
/// committed, as before).
const HEAP: u64 = 128 << 20;
const MOST: u64 = 32 << 20;
/// Minimum effective card-memory budget to retain idle 128 MiB spare heaps.
const SPARE_BUDGET_MIN: u64 = 10 << 30;
/// Treat the last 5% of DXGI non-local (shared) memory as headroom before
/// parking idle host-visible spare heaps, matching `cardmem`'s shared margin.
const NON_LOCAL_MARGIN_DIVISOR: u64 = 20;

/// The piece a buffer of `size` bytes takes (whole 64 KiB steps); `None`
/// where it is larger than [`MOST`] (the caller commits it).
fn piece_len(size: u64) -> Option<u64> {
    let len = size.max(1).next_multiple_of(STEP);
    (len <= MOST).then_some(len)
}
/// What a buffer is placed on (`D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT`).
const STEP: u64 = 64 << 10;

/// Where a buffer's memory is and how it is reached.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(usize)]
pub(crate) enum Kind {
    /// The card's memory; shaders may write it.
    Card = 0,
    /// Upload memory, mapped for writing.
    Upload = 1,
    /// Read-back memory.
    ReadBack = 2,
    /// System memory the CPU maps (write-back) and shaders read and write
    /// (`Host::shared_buffer`'s).
    Shared = 3,
    /// Device-local scratch, decoded inputs and instance arrays held by RT lists.
    Brief = 4,
}

const KINDS: usize = Kind::Brief as usize + 1;
const ALL_KINDS: [Kind; KINDS] = [Kind::Card, Kind::Upload, Kind::ReadBack, Kind::Shared, Kind::Brief];
/// Reserve room for the four regular spares (`Card`, `Upload`, `ReadBack`,
/// `Shared`) before retaining spares indefinitely under `cardmem` headroom.
const BASE_SPARE_BYTES: u64 = (KINDS - 1) as u64 * HEAP;
/// Continuous disuse before a `Brief` spare (always) or a pressured spare
/// (when [`should_retain_spare`] returns `false`) is released.
const SPARE_IDLE: Duration = Duration::from_secs(30);
static CARD_SPLIT: std::sync::OnceLock<bool> = std::sync::OnceLock::new();

fn card_split_in(value: Option<&std::ffi::OsStr>) -> bool {
    larp_core::switch::word_in("LARP_CARD_SPLIT", value, &["0", "1"]) == Some("1")
}

/// Whether RT lists get their own pool for transient device-local buffers.
pub(crate) fn card_split() -> bool {
    *CARD_SPLIT.get_or_init(|| card_split_in(std::env::var_os("LARP_CARD_SPLIT").as_deref()))
}

impl Kind {
    /// Where its heaps lie, for `crate::hostmem`.
    fn place(self) -> crate::hostmem::Place {
        match self {
            Kind::Card | Kind::Brief => crate::hostmem::Place::Card,
            _ => crate::hostmem::Place::Pc,
        }
    }
}

/// Free-threaded `ID3D12Heap` handle so `Pool<T>` derives `Send` automatically
/// for every `T: Send` without an overly broad `unsafe impl Send for Pool`.
#[derive(Clone)]
struct HostHeap(ID3D12Heap);

// SAFETY: D3D12 heaps are free-threaded.
unsafe impl Send for HostHeap {}

/// Metadata and RAII budget reservation attached to an unused ahead-created
/// spare heap until its first cut, eviction, or teardown.
struct AheadTag<R = crate::ahead::Reservation<'static>> {
    since_ms: u64,
    _reservation: R,
}

struct Heap<T = HostHeap, R = crate::ahead::Reservation<'static>> {
    heap: T,
    free: Free,
    /// Present while this heap is an unused ahead-created spare (`crate::ahead`);
    /// cleared on first cut, or dropped with the heap on eviction/teardown/unwind,
    /// strictly refunding the RAII budget reservation in every path.
    ahead: Option<AheadTag<R>>,
}

impl<T, R> Heap<T, R> {
    fn empty(&self) -> bool {
        self.free.empty(HEAP)
    }
}

/// A heap's free pieces, apart from the heap (no device needed to test them).
struct Free {
    /// Offset to length, none touching another.
    pieces: BTreeMap<u64, u64>,
    /// Their bytes.
    bytes: u64,
}

impl Free {
    /// A new empty heap of `size` bytes with one free piece spanning `[0, size)`.
    fn empty_heap(size: u64) -> Free {
        let mut pieces = BTreeMap::new();
        if size > 0 {
            pieces.insert(0, size);
        }
        Free { pieces, bytes: size }
    }

    /// A new heap of `size` bytes whose first piece, `len` bytes at 0, is taken.
    fn first_taken(size: u64, len: u64) -> Free {
        let mut pieces = BTreeMap::new();
        if size > len {
            pieces.insert(len, size - len);
        }
        Free {
            pieces,
            bytes: size - len,
        }
    }

    /// The first free piece at least `len` long: its offset and length.
    fn fit(&self, len: u64) -> Option<(u64, u64)> {
        self.pieces
            .iter()
            .find(|&(_, &n)| n >= len)
            .map(|(&at, &n)| (at, n))
    }

    /// `len` bytes taken from the front of the free piece of `n` at `at` ([`Free::fit`]'s).
    fn take(&mut self, at: u64, n: u64, len: u64) {
        self.pieces.remove(&at);
        if n > len {
            self.pieces.insert(at + len, n - len);
        }
        self.bytes -= len;
    }

    /// A piece free again: joined with the free pieces beside it.
    fn give_back(&mut self, mut at: u64, mut len: u64) {
        self.bytes += len;
        if let Some((&before, &n)) = self.pieces.range(..at).next_back()
            && before + n == at
        {
            self.pieces.remove(&before);
            at = before;
            len += n;
        }
        if let Some(&n) = self.pieces.get(&(at + len)) {
            self.pieces.remove(&(at + len));
            len += n;
        }
        self.pieces.insert(at, len);
    }

    /// Every piece of a heap of `size` bytes is free.
    fn empty(&self, size: u64) -> bool {
        self.bytes == size
    }
}

/// Give memory pressure time to ease before another 128 MiB allocation.
const HEAP_RETRY_DELAY: Duration = Duration::from_secs(1);

enum HeapCreation {
    Ready(u64),
    Cooling(u64, Instant),
    Retrying(u64),
    Refused,
}

#[derive(Debug, PartialEq, Eq)]
enum CreationNotice {
    OutOfMemory,
    Refused,
}

impl HeapCreation {
    /// Open one retry after the cooldown. The caller holds the pool lock.
    fn begin(&mut self, now: impl FnOnce() -> Instant) -> Option<u64> {
        match *self {
            Self::Ready(epoch) => Some(epoch),
            Self::Cooling(epoch, until) if now() >= until => {
                *self = Self::Retrying(epoch);
                Some(epoch)
            }
            _ => None,
        }
    }

    fn failed(
        &mut self,
        attempt: u64,
        error: Option<HRESULT>,
        now: impl FnOnce() -> Instant,
    ) -> Option<CreationNotice> {
        if matches!(self, Self::Refused) {
            return None;
        }
        if error != Some(HRESULT(crate::object::E_OUTOFMEMORY)) {
            *self = Self::Refused;
            return Some(CreationNotice::Refused);
        }
        let notice = match *self {
            Self::Ready(epoch) if epoch == attempt => Some(CreationNotice::OutOfMemory),
            Self::Retrying(epoch) if epoch == attempt => None,
            _ => return None,
        };
        // A new epoch leaves outstanding allocations unable to move the
        // deadline or reopen creation, whichever order they finish in.
        *self = Self::Cooling(attempt.wrapping_add(1), now() + HEAP_RETRY_DELAY);
        notice
    }

    fn succeeded(&mut self, attempt: u64) -> bool {
        if matches!(*self, Self::Retrying(epoch) if epoch == attempt) {
            *self = Self::Ready(attempt);
            true
        } else {
            false
        }
    }
}

struct Pool<T = HostHeap, R = crate::ahead::Reservation<'static>> {
    /// By number; `None`: released, the number free for the next heap made.
    heaps: Vec<Option<Heap<T, R>>>,
    creation: HeapCreation,
    /// Earliest `now_ms` at which another ahead heap may be requested after an
    /// unused ahead spare was evicted (`crate::ahead::UNUSED_RECLAIM_MS`).
    ahead_rest_until: u64,
    /// Slot and time of the last piece's return when this pool holds a sole
    /// empty spare heap.
    idle_spare: Option<(usize, Instant)>,
}

#[cfg(test)]
#[derive(Debug, PartialEq, Eq)]
enum HeapRequest<T> {
    Existing(T, usize, u64),
    Grow(u64),
}

impl<T: Clone, R> Pool<T, R> {
    /// Cuts `len` bytes from the fullest heap with room, first fit within it.
    /// Consuming an unused ahead spare drops its [`AheadTag`] reservation immediately.
    /// Returns `(heap, number, offset, consumed_unused_ahead)`.
    fn cut(&mut self, len: u64) -> Option<(T, usize, u64, bool)> {
        let fullest = self
            .heaps
            .iter()
            .enumerate()
            .filter_map(|(i, h)| {
                let h = h.as_ref()?;
                let (at, n) = h.free.fit(len)?;
                Some((h.free.bytes, i, at, n))
            })
            .min_by_key(|&(free, ..)| free);
        let (_, i, at, n) = fullest?;
        let h = self.heaps[i].as_mut()?;
        h.free.take(at, n, len);
        if self.idle_spare.is_some_and(|(slot, _)| slot == i) {
            self.idle_spare = None;
        }
        let was_ahead = h.ahead.take().is_some();
        Some((h.heap.clone(), i, at, was_ahead))
    }

    /// Take an existing fit before consulting the growth cooldown.
    #[cfg(test)]
    fn request(&mut self, len: u64, now: impl FnOnce() -> Instant) -> Option<HeapRequest<T>> {
        if let Some((heap, i, at, _)) = self.cut(len) {
            return Some(HeapRequest::Existing(heap, i, at));
        }
        self.creation.begin(now).map(HeapRequest::Grow)
    }

    fn has_empty_spare(&self) -> bool {
        self.heaps.iter().flatten().any(Heap::empty)
    }

    /// Whether this pool wants an upload heap pre-created ahead (`crate::ahead`,
    /// adapted from `ka1qux/clancy-larp` `51d5e554`, GPL-3.0-or-later):
    /// past 75% used across live heaps, no empty spare yet, not in post-eviction
    /// cooldown, and admitted by `may_make` (256 MiB cap + commit headroom).
    fn wants_ahead_with(
        &self,
        now_ms: u64,
        may_make: impl FnOnce(bool, bool, u64) -> bool,
    ) -> bool {
        if now_ms < self.ahead_rest_until {
            return false;
        }
        let (all, free, spare) = self
            .heaps
            .iter()
            .flatten()
            .fold((0u64, 0u64, false), |(all, free, spare), h| {
                (all.saturating_add(HEAP), free.saturating_add(h.free.bytes), spare || h.empty())
            });
        let used = all.saturating_sub(free);
        may_make(crate::ahead::past(used, all), spare, HEAP)
    }

    fn install_heap(&mut self, made: Heap<T, R>, attempt: u64) -> (usize, bool) {
        let number = match self.heaps.iter().position(Option::is_none) {
            Some(i) => {
                self.heaps[i] = Some(made);
                i
            }
            None => {
                self.heaps.push(Some(made));
                self.heaps.len() - 1
            }
        };
        let recovered = self.creation.succeeded(attempt);
        (number, recovered)
    }

    /// Installs an ahead-created empty spare unless the pool already has an
    /// empty spare (preventing double spare allocation). Returns `Err` with the
    /// unused heap (still owning its RAII budget reservation) for off-lock drop.
    fn install_ahead_heap(
        &mut self,
        made: Heap<T, R>,
        attempt: u64,
    ) -> Result<(usize, bool), (Heap<T, R>, bool)> {
        if self.has_empty_spare() {
            let recovered = self.creation.succeeded(attempt);
            return Err((made, recovered));
        }
        Ok(self.install_heap(made, attempt))
    }

    /// Removes unused ahead-created empty spares whose age reached `max_idle_ms`
    /// and starts a `max_idle_ms` post-eviction cooldown. Returned heaps retain
    /// their RAII budget reservations and must be dropped outside the pool lock.
    fn take_expired_ahead(&mut self, now_ms: u64, max_idle_ms: u64) -> Vec<Heap<T, R>> {
        let mut expired = Vec::new();
        for slot in &mut self.heaps {
            if let Some(h) = slot.take_if(|h| {
                h.empty()
                    && h.ahead
                        .as_ref()
                        .is_some_and(|tag| now_ms.saturating_sub(tag.since_ms) >= max_idle_ms)
            }) {
                expired.push(h);
            }
        }
        if !expired.is_empty() {
            self.ahead_rest_until = now_ms.saturating_add(max_idle_ms);
        }
        expired
    }

    /// Removes all unused ahead-created empty spares for off-lock drop on teardown.
    fn take_all_unused_ahead(&mut self) -> Vec<Heap<T, R>> {
        let mut unused = Vec::new();
        for slot in &mut self.heaps {
            if let Some(h) = slot.take_if(|h| h.empty() && h.ahead.is_some()) {
                unused.push(h);
            }
        }
        unused
    }
}

/// Card-memory figures used to decide whether to retain an empty spare heap.
#[derive(Clone, Copy, Debug)]
struct SpareBudget {
    local: crate::cardmem::Figures,
    /// `cardmem::spare_bytes(Some(snapshot), 0)`: half the local room under
    /// `target()`, clamped to `[SPARE_LEAST, SPARE_MOST]`, or `SPARE_LEAST`
    /// under combined local + shared spill pressure.
    card_spare_ceiling: u64,
    non_local_budget: u64,
    non_local_used: u64,
}

impl SpareBudget {
    fn from_snapshot(s: crate::cardmem::Snapshot) -> Self {
        Self {
            local: s.local,
            card_spare_ceiling: crate::cardmem::spare_bytes(Some(s), 0),
            non_local_budget: s.non_local_budget,
            non_local_used: s.non_local_used,
        }
    }
}

fn current_spare_budget() -> Option<SpareBudget> {
    crate::cardmem::snapshot().map(SpareBudget::from_snapshot)
}

/// Whether `kind` may keep its sole empty 128 MiB spare heap indefinitely
/// past [`SPARE_IDLE`] under `budget`.
///
/// `Brief` always expires after [`SPARE_IDLE`]. Without DXGI figures (`None`),
/// every other kind retains one spare indefinitely. `Card` spares are gated by
/// local budget and `cardmem::spare_bytes` headroom (including combined
/// local+shared spill pressure); otherwise they stay parked for [`SPARE_IDLE`]
/// to avoid per-frame `CreateHeap` churn before expiring. Host-visible kinds
/// (`Upload`, `ReadBack`, `Shared`) use only DXGI non-local budget/headroom.
fn should_retain_spare(kind: Kind, budget: Option<SpareBudget>) -> bool {
    if kind == Kind::Brief {
        return false;
    }
    let Some(b) = budget else {
        return true;
    };
    let place = kind.place();
    if place == crate::hostmem::Place::Card {
        if b.local.budget < SPARE_BUDGET_MIN {
            return false;
        }
        let room = b.local.target().saturating_sub(b.local.used);
        if room < b.local.reserve() || b.card_spare_ceiling < BASE_SPARE_BYTES {
            return false;
        }
    }
    if place == crate::hostmem::Place::Pc && b.non_local_budget != 0 {
        let non_local_room = b.non_local_budget.saturating_sub(b.non_local_used);
        let non_local_floor = (b.non_local_budget / NON_LOCAL_MARGIN_DIVISOR).max(BASE_SPARE_BYTES);
        if non_local_room < non_local_floor {
            return false;
        }
    }
    true
}

static POOLS: Mutex<[Pool; KINDS]> = Mutex::new([const { Pool::new() }; KINDS]);

#[cfg(test)]
pub(crate) static CARD_POOL_TEST_LOCK: Mutex<()> = Mutex::new(());

/// Buffers placed, buffers given back, pieces lost (a buffer that took no
/// private data), heaps released.
static COUNT: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

fn pools() -> std::sync::MutexGuard<'static, [Pool; KINDS]> {
    POOLS.lock().unwrap_or_else(|e| e.into_inner())
}

/// Gate name for upload heaps in `crate::ahead`.
const UPLOAD_GATE: &str = "heaps of upload memory";

/// Whether heaps of `kind` use background ahead-of-time creation and
/// single-maker coalescing (`crate::ahead`, `LARP_UPLOAD_AHEAD`).
fn gated(kind: Kind) -> bool {
    kind == Kind::Upload && crate::ahead::on()
}

/// A piece of `len` bytes of a heap of `kind`: the heap, its number and the
/// offset. Taken from the fullest heap with a free piece that long (module
/// comment, "Heaps go back"), first fit within it; a heap is made when none
/// has room.
///
/// `POOLS` protects the table only: the heap is made with no lock held, so
/// that a creation (a driver call of 128 MiB) never holds up the buffers the
/// host gives back ([`put_back`]) or another take that finds room. The made
/// heap is then installed under the lock, in a free number looked for again
/// (one may have been released meanwhile), with its first piece cut from it.
/// A heap is in `POOLS` only once installed, so nothing cuts from it or
/// releases it before. Out of memory pauses growth of that kind and admits
/// one retry at a time.
///
/// Upload heaps ([`gated`]) are created one maker at a time and pre-created
/// ahead once past 75% used with no spare (`crate::ahead`, adapted from
/// `ka1qux/clancy-larp` `51d5e554`, GPL-3.0-or-later): concurrent exhaustion
/// waits up to 250 ms for the active maker instead of double-allocating.
struct PoolKindGuard<'a> {
    pools: std::sync::MutexGuard<'a, [Pool; KINDS]>,
    kind: usize,
}

impl std::ops::Deref for PoolKindGuard<'_> {
    type Target = Pool;
    fn deref(&self) -> &Self::Target {
        &self.pools[self.kind]
    }
}

impl std::ops::DerefMut for PoolKindGuard<'_> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.pools[self.kind]
    }
}

/// Result of [`take_from_pool_with`].
struct TakenHeap<T> {
    heap: T,
    number: usize,
    at: u64,
    made_inline: bool,
    recovered: bool,
}

/// Shared production cut-or-create orchestration for [`take`], accepting
/// injectable pool locking, coalescing gate, allocator, and ahead-request
/// callbacks so unit tests exercise the exact production coalescing and
/// re-check-after-ticket path without D3D12 hardware.
fn take_from_pool_with<'g, T, R, Guard>(
    len: u64,
    gated: bool,
    mut lock_pool: impl FnMut() -> Guard,
    mut turn_gate: impl FnMut() -> crate::ahead::Turn<'g>,
    make_heap: impl FnOnce(u64) -> Option<T>,
    wants_ahead: impl Fn(&Pool<T, R>) -> bool,
    ask_ahead: impl FnOnce(),
) -> Option<TakenHeap<T>>
where
    T: Clone,
    Guard: std::ops::DerefMut<Target = Pool<T, R>>,
{
    let mut turn: Option<Option<crate::ahead::Ticket<'g>>> = None;
    let attempt = loop {
        {
            let mut pool = lock_pool();
            if let Some((heap, number, at, _was_ahead)) = pool.cut(len) {
                let want_ahead = gated && wants_ahead(&pool);
                drop(pool);
                drop(turn);
                if want_ahead {
                    ask_ahead();
                }
                return Some(TakenHeap {
                    heap,
                    number,
                    at,
                    made_inline: false,
                    recovered: false,
                });
            }
            if !gated || turn.is_some() {
                match pool.creation.begin(Instant::now) {
                    Some(attempt) => break attempt,
                    None => {
                        drop(pool);
                        drop(turn);
                        return None;
                    }
                }
            }
        }
        match turn_gate() {
            crate::ahead::Turn::Make(ticket) => turn = Some(ticket),
            crate::ahead::Turn::Again => {}
        }
    };
    let Some(heap) = make_heap(attempt) else {
        drop(turn);
        return None;
    };
    let made = Heap {
        heap: heap.clone(),
        free: Free::first_taken(HEAP, len),
        ahead: None,
    };
    let (number, recovered) = {
        let mut pool = lock_pool();
        pool.install_heap(made, attempt)
    };
    drop(turn);
    Some(TakenHeap {
        heap,
        number,
        at: 0,
        made_inline: true,
        recovered,
    })
}

#[track_caller]
fn take(device: &ID3D12Device, kind: Kind, len: u64) -> Option<(ID3D12Heap, usize, u64)> {
    let gated = gated(kind);
    let taken = take_from_pool_with(
        len,
        gated,
        || PoolKindGuard {
            pools: pools(),
            kind: kind as usize,
        },
        || crate::ahead::turn(UPLOAD_GATE),
        |attempt| {
            // Before creating a new 128 MiB heap, reclaim any other kind's spare that
            // has been continuously idle for at least `SPARE_IDLE` and is disallowed
            // by `cardmem`. Lock order: `POOLS` is not held here; `sweep_idle` samples
            // `cardmem::snapshot()` and drops heaps strictly outside `POOLS`.
            sweep_idle(&POOLS, Instant::now(), Some(kind), current_spare_budget, release);
            make_heap(device, kind, attempt).map(HostHeap)
        },
        |pool| pool.wants_ahead_with(crate::host::now_ms(), crate::ahead::may_make),
        || crate::ahead::ask(upload_heap_ahead),
    )?;
    if gated && taken.made_inline {
        crate::ahead::made(crate::ahead::What::Heap, false);
    }
    if taken.recovered {
        tracing::info!(kind = kind as usize, "heap creation for placed buffers resumed");
    }
    Some((taken.heap.0, taken.number, taken.at))
}

/// Allocates a 128 MiB D3D12 heap of `kind` with no pool lock held.
#[track_caller]
fn make_heap(device: &ID3D12Device, kind: Kind, attempt: u64) -> Option<ID3D12Heap> {
    let desc = D3D12_HEAP_DESC {
        SizeInBytes: HEAP,
        Properties: match kind {
            Kind::Card | Kind::Brief => D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
            Kind::Upload => D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_UPLOAD, ..Default::default() },
            Kind::ReadBack => D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() },
            Kind::Shared => D3D12_HEAP_PROPERTIES {
                Type: D3D12_HEAP_TYPE_CUSTOM,
                CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_WRITE_BACK,
                MemoryPoolPreference: D3D12_MEMORY_POOL_L0,
                ..Default::default()
            },
        },
        Alignment: 0,
        Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS,
    };
    let mut heap: Option<ID3D12Heap> = None;
    // SAFETY: plain creation with no pool lock held.
    let made = unsafe { device.CreateHeap(&desc, &mut heap) };
    let Some(heap) = made.as_ref().ok().and(heap) else {
        let error = made.err().map(|err| err.code());
        let notice = pools()[kind as usize].creation.failed(attempt, error, Instant::now);
        match notice {
            Some(CreationNotice::OutOfMemory) => tracing::warn!(
                kind = kind as usize,
                cooldown = ?HEAP_RETRY_DELAY,
                "out of memory creating a heap for placed buffers; pausing heap creation of this kind"
            ),
            Some(CreationNotice::Refused) => tracing::warn!(
                kind = kind as usize,
                ?error,
                "no heap for placed buffers; disabling heap creation of this kind"
            ),
            None => (),
        }
        return None;
    };
    crate::made::at("heap of placed buffers", HEAP);
    crate::hostmem::heap_of_pieces(kind.place(), HEAP);
    crate::residency::set_heap(
        device,
        &heap,
        if kind.place() == crate::hostmem::Place::Card {
            crate::residency::Priority::Critical
        } else {
            crate::residency::Priority::Low
        },
    );
    crate::host::name(&heap, || "a heap of placed buffers".into());
    Some(heap)
}

/// Background worker job (`crate::ahead`): pre-creates one 128 MiB upload heap
/// off-lock when the upload pool is still past 75% with no spare and budget +
/// commit headroom allow it.
fn upload_heap_ahead() {
    if crate::ahead::is_shutdown() || crate::host::device_removed() {
        return;
    }
    let Some(host) = crate::host::host_if_initialized() else { return };
    let Some(ticket) = crate::ahead::try_ticket(UPLOAD_GATE) else { return };
    let now = crate::host::now_ms();
    let (attempt, reservation) = {
        let mut pools = pools();
        let pool = &mut pools[Kind::Upload as usize];
        if !pool.wants_ahead_with(now, crate::ahead::may_make) {
            drop(pools);
            drop(ticket);
            return;
        }
        let Some(reservation) = crate::ahead::try_reserve(HEAP) else {
            drop(pools);
            drop(ticket);
            return;
        };
        let Some(attempt) = pool.creation.begin(Instant::now) else {
            drop(pools);
            drop(reservation);
            drop(ticket);
            return;
        };
        (attempt, reservation)
    };
    let Some(heap) = make_heap(&host.device, Kind::Upload, attempt) else {
        drop(reservation);
        drop(ticket);
        return;
    };
    let installed_at = crate::host::now_ms();
    let made = Heap {
        heap: HostHeap(heap),
        free: Free::empty_heap(HEAP),
        ahead: Some(AheadTag {
            since_ms: installed_at,
            _reservation: reservation,
        }),
    };
    let (discarded, recovered) = {
        let mut pools = pools();
        match pools[Kind::Upload as usize].install_ahead_heap(made, attempt) {
            Ok((_, recovered)) => (None, recovered),
            Err((discarded, recovered)) => (Some(discarded), recovered),
        }
    };
    if let Some(discarded) = discarded {
        drop(ticket);
        // Dropping `discarded` also drops its RAII `Reservation`, refunding the budget.
        release(Kind::Upload, discarded);
    } else {
        crate::ahead::made(crate::ahead::What::Heap, true);
        drop(ticket);
    }
    if recovered {
        tracing::info!(
            kind = Kind::Upload as usize,
            "heap creation for placed buffers resumed"
        );
    }
}

/// Evicts unused ahead-created upload heaps idle past `UNUSED_RECLAIM_MS` (60 s),
/// starting a 60 s cooldown and dropping COM heaps (and their RAII budget
/// reservations) outside `POOLS` (`host::sweep`).
pub(crate) fn reclaim_unused_ahead(now_ms: u64) {
    if !crate::ahead::on() {
        return;
    }
    let expired = {
        let Ok(mut pools) = POOLS.try_lock() else { return };
        pools[Kind::Upload as usize].take_expired_ahead(now_ms, crate::ahead::UNUSED_RECLAIM_MS)
    };
    if !expired.is_empty() {
        tracing::debug!(
            heaps = expired.len(),
            heap_mib = HEAP >> 20,
            "heaps: evicted unused ahead-created upload heap(s) after 60 s cooldown"
        );
    }
    for heap in expired {
        release(Kind::Upload, heap);
    }
}

/// Drops any unused ahead-created upload heaps (and their RAII budget
/// reservations) outside `POOLS` on device teardown.
pub(crate) fn drop_unused_ahead() {
    let unused = {
        let mut pools = pools();
        pools[Kind::Upload as usize].take_all_unused_ahead()
    };
    for heap in unused {
        release(Kind::Upload, heap);
    }
}

/// Returns which pools (excluding `skip_kind`) currently hold a sole empty
/// spare that has been continuously idle for at least [`SPARE_IDLE`].
fn due_idle_kinds<T, R>(pools: &[Pool<T, R>; KINDS], skip_kind: Option<Kind>, now: Instant) -> [bool; KINDS] {
    let mut due = [false; KINDS];
    for kind in ALL_KINDS {
        if skip_kind == Some(kind) {
            continue;
        }
        let pool = &pools[kind as usize];
        if let Some((slot, since)) = pool.idle_spare
            && now.saturating_duration_since(since) >= SPARE_IDLE
            && pool.heaps.get(slot).and_then(Option::as_ref).is_some_and(Heap::empty)
        {
            due[kind as usize] = true;
        }
    }
    due
}

/// Reclaims sole empty spare heaps whose idle duration has reached [`SPARE_IDLE`]
/// and that are not retained indefinitely under `budget`.
///
/// Called under `POOLS` after sampling `cardmem` outside `POOLS`, re-verifying
/// `idle_spare`, elapsed duration, and `Heap::empty()` so a spare reused in the
/// unlocked window is never dropped.
fn trim_pools<T, R>(
    pools: &mut [Pool<T, R>; KINDS],
    budget: Option<SpareBudget>,
    skip_kind: Option<Kind>,
    now: Instant,
) -> Vec<(Kind, Heap<T, R>)> {
    let mut released = Vec::new();
    for kind in ALL_KINDS {
        if skip_kind == Some(kind) || should_retain_spare(kind, budget) {
            continue;
        }
        let pool = &mut pools[kind as usize];
        let Some((slot, since)) = pool.idle_spare else {
            continue;
        };
        if now.saturating_duration_since(since) < SPARE_IDLE {
            continue;
        }
        if pool.heaps.get(slot).and_then(Option::as_ref).is_some_and(Heap::empty) {
            pool.idle_spare = None;
            if let Some(heap) = pool.heaps[slot].take() {
                released.push((kind, heap));
            }
        } else {
            pool.idle_spare = None;
        }
    }
    released
}

/// Sweeps idle spares that have aged at least [`SPARE_IDLE`].
///
/// Lock order:
/// 1. Briefly lock `table` to inspect the 5 `idle_spare` timestamps (`O(KINDS)`).
/// 2. Release `table` before calling `read_budget()` (`cardmem::snapshot()` ->
///    `cardmem::LOOK` -> DXGI -> `texheap`), and skip `read_budget()` altogether
///    if no non-`Brief` spare is due.
/// 3. Re-lock `table` only if at least one due kind is not retained, re-checking
///    `idle_spare` and `Heap::empty()` in [`trim_pools`].
/// 4. Release `table` before calling `retire` (dropping heaps or calling
///    `crate::host::retire` outside `POOLS`).
fn sweep_idle<T, R>(
    table: &Mutex<[Pool<T, R>; KINDS]>,
    now: Instant,
    skip_kind: Option<Kind>,
    read_budget: impl FnOnce() -> Option<SpareBudget>,
    mut retire: impl FnMut(Kind, Heap<T, R>),
) {
    let due = {
        let pools = table.lock().unwrap_or_else(|e| e.into_inner());
        due_idle_kinds(&pools, skip_kind, now)
    };
    if !due.iter().any(|&d| d) {
        return;
    }
    let need_budget = ALL_KINDS
        .into_iter()
        .any(|kind| kind != Kind::Brief && due[kind as usize]);
    let budget = if need_budget { read_budget() } else { None };
    let any_evictable = ALL_KINDS
        .into_iter()
        .any(|kind| due[kind as usize] && !should_retain_spare(kind, budget));
    if !any_evictable {
        return;
    }
    let released = {
        let mut pools = table.lock().unwrap_or_else(|e| e.into_inner());
        trim_pools(&mut pools, budget, skip_kind, now)
    };
    // Retirement may drop the heap inline, so keep it outside POOLS.
    for (kind, heap) in released {
        retire(kind, heap);
    }
}

/// Gives a placed buffer's piece back ([`put_back`]), counted.
fn give(kind: Kind, heap: usize, at: u64, len: u64) {
    put_back(kind, heap, at, len);
    COUNT[1].fetch_add(1, Ordering::Relaxed);
}

/// A piece free again: joined with the free pieces beside it. Excess empty
/// heaps (beyond one spare per kind) are released outside `POOLS`; the sole
/// empty heap stays parked with its idle timestamp so [`second`] and [`take`]
/// can expire it after [`SPARE_IDLE`] when `cardmem` disallows indefinite
/// retention.
///
/// Lock order: never calls `crate::cardmem::snapshot()`. This runs from
/// `Piece::release` during a buffer's last `Release`, which may execute
/// under a title lock where `crate::cardmem::room()` forbids taking a look.
fn put_back(kind: Kind, heap: usize, at: u64, len: u64) {
    let released = pools()[kind as usize].put_back(heap, at, len, Instant::now);
    if let Some(h) = released {
        release(kind, h);
    }
}

impl<T, R> Pool<T, R> {
    const fn new() -> Self {
        Self {
            heaps: Vec::new(),
            creation: HeapCreation::Ready(0),
            ahead_rest_until: 0,
            idle_spare: None,
        }
    }

    fn put_back(&mut self, heap: usize, at: u64, len: u64, now: impl FnOnce() -> Instant) -> Option<Heap<T, R>> {
        let h = self.heaps.get_mut(heap)?.as_mut()?;
        h.free.give_back(at, len);
        if !h.empty() {
            return None;
        }
        if self.heaps.iter().enumerate().any(|(i, h)| i != heap && h.as_ref().is_some_and(Heap::empty)) {
            return self.heaps[heap].take();
        }
        self.idle_spare = Some((heap, now()));
        None
    }
}

/// Called once a second during presentation (never under a title lock).
/// Reclaims any sole empty spare heap that has been continuously idle for
/// at least [`SPARE_IDLE`] and is not retained under `cardmem` (plus the
/// opt-in `Brief` spare unconditionally). Inspects only the five `idle_spare`
/// slots under `POOLS`, skipping `cardmem` when nothing non-`Brief` is due.
pub(crate) fn second(now: Instant) {
    sweep_idle(&POOLS, now, None, current_spare_budget, release);
}

// Keep the bytes charged until retirement, even after the slot has been reused.
struct ReleasedHeap {
    kind: Kind,
    _heap: Heap,
}

impl Drop for ReleasedHeap {
    fn drop(&mut self) {
        crate::hostmem::heap_of_pieces_gone(self.kind.place(), HEAP);
        COUNT[3].fetch_add(1, Ordering::Relaxed);
    }
}

fn release(kind: Kind, heap: Heap) {
    let released = ReleasedHeap { kind, _heap: heap };
    if kind == Kind::Brief {
        // List holds protect individual pieces through completion. The idle
        // timer and budget only select spares. Every Brief heap goes through
        // the submission gate outside POOLS, since retire can drop inline.
        crate::host::retire(released);
    }
}

/// The piece a placed buffer lies in, given back when the host destroys the
/// buffer: private data of the buffer, a minimal COM object (its first
/// field the table of `IUnknown`'s three methods). Its bytes are counted in
/// `pool` (`crate::hostmem`) while it is taken.
#[repr(C)]
struct Piece {
    methods: &'static Methods,
    refs: AtomicU32,
    pool: crate::hostmem::Pool,
    kind: Kind,
    heap: usize,
    at: u64,
    len: u64,
}

#[repr(C)]
struct Methods {
    query: unsafe extern "system" fn(*mut c_void, *const GUID, *mut *mut c_void) -> HRESULT,
    add_ref: unsafe extern "system" fn(*mut c_void) -> u32,
    release: unsafe extern "system" fn(*mut c_void) -> u32,
}

static METHODS: Methods = Methods { query: Piece::query, add_ref: Piece::add_ref, release: Piece::release };

/// The key of a [`Piece`] in a buffer's private data.
const KEY: GUID = GUID::from_u128(0x8f3a_2c51_6d0b_4e7a_9c14_5b2e_71d8_a6f3);

impl Piece {
    unsafe extern "system" fn query(this: *mut c_void, iid: *const GUID, out: *mut *mut c_void) -> HRESULT {
        if out.is_null() {
            return windows::Win32::Foundation::E_POINTER;
        }
        // SAFETY: the caller's pointers; `this` is a live `Piece`.
        unsafe {
            if !iid.is_null() && *iid == IUnknown::IID {
                Piece::add_ref(this);
                *out = this;
                return windows::Win32::Foundation::S_OK;
            }
            *out = std::ptr::null_mut();
        }
        windows::Win32::Foundation::E_NOINTERFACE
    }

    unsafe extern "system" fn add_ref(this: *mut c_void) -> u32 {
        // SAFETY: a live `Piece`.
        unsafe { &*this.cast::<Piece>() }.refs.fetch_add(1, Ordering::Relaxed) + 1
    }

    unsafe extern "system" fn release(this: *mut c_void) -> u32 {
        // SAFETY: a live `Piece`.
        let left = unsafe { &*this.cast::<Piece>() }.refs.fetch_sub(1, Ordering::AcqRel) - 1;
        if left == 0 {
            // SAFETY: the last reference: made by `Box::into_raw` in `buffer`.
            let piece = unsafe { Box::from_raw(this.cast::<Piece>()) };
            crate::hostmem::piece_back(piece.pool, piece.kind.place(), piece.len);
            give(piece.kind, piece.heap, piece.at, piece.len);
        }
        left
    }
}

/// A buffer of `size` bytes of `kind` for `pool`, placed in a heap of ours,
/// starting in `state` with `flags`; `None` where it is too large for one
/// or no heap can be made (the caller makes a committed one, as before).
/// Its bytes are not zeroed.
/// Normalizes a placed buffer's `InitialState` for `CreatePlacedResource`.
///
/// Per D3D12 rules, buffers on `DEFAULT` (`Card` / `Brief`) and `CUSTOM` (`Shared`) heaps
/// always start in `D3D12_RESOURCE_STATE_COMMON` (except `RAYTRACING_ACCELERATION_STRUCTURE`
/// on `DEFAULT` heaps), while `UPLOAD` starts in `GENERIC_READ` and `READBACK` in `COPY_DEST`.
pub(crate) fn placed_buffer_initial_state(
    kind: Kind,
    requested: D3D12_RESOURCE_STATES,
) -> D3D12_RESOURCE_STATES {
    match kind {
        Kind::Upload => D3D12_RESOURCE_STATE_GENERIC_READ,
        Kind::ReadBack => D3D12_RESOURCE_STATE_COPY_DEST,
        Kind::Card | Kind::Brief
            if requested == D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE =>
        {
            requested
        }
        Kind::Card | Kind::Brief | Kind::Shared => D3D12_RESOURCE_STATE_COMMON,
    }
}

#[track_caller]
pub(crate) fn buffer(
    device: &ID3D12Device,
    kind: Kind,
    pool: crate::hostmem::Pool,
    size: u64,
    state: D3D12_RESOURCE_STATES,
    flags: D3D12_RESOURCE_FLAGS,
) -> Option<ID3D12Resource> {
    let len = piece_len(size)?;
    let (heap, number, at) = take(device, kind, len)?;
    let initial_state = placed_buffer_initial_state(kind, state);
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: size.max(1),
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: flags,
        ..Default::default()
    };
    let mut made: Option<ID3D12Resource> = None;
    // SAFETY: a heap of ours and a piece of it nothing else lies in.
    let placed = unsafe { device.CreatePlacedResource(&heap, at, &desc, initial_state, None, &mut made) };
    let Some(buffer) = placed.as_ref().ok().and(made) else {
        give(kind, number, at, len);
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| {
            tracing::warn!(
                error = ?placed.err(),
                size,
                kind = kind as usize,
                "a buffer could not be placed in a heap of ours: committed instead (said once)"
            );
        });
        return None;
    };
    let piece = Box::into_raw(Box::new(Piece {
        methods: &METHODS,
        refs: AtomicU32::new(1),
        pool,
        kind,
        heap: number,
        at,
        len,
    }));
    // SAFETY: a COM object of ours, its first field its method table; the
    // `IUnknown` made here owns the reference it was made with.
    let unknown = unsafe { IUnknown::from_raw(piece.cast()) };
    // SAFETY: a plain call on a live buffer; the host takes a reference of
    // its own, and releases it when it destroys the buffer.
    if unsafe { buffer.SetPrivateDataInterface(&KEY, &unknown) }.is_err() {
        // The piece is given back when `unknown` goes, right here: keep it
        // out of the heap instead, so that nothing else is placed in it
        // while this buffer lives.
        std::mem::forget(unknown);
        COUNT[2].fetch_add(1, Ordering::Relaxed);
    }
    // Counted while taken; a lost piece stays counted, as it stays taken.
    crate::hostmem::piece(pool, kind.place(), len);
    COUNT[0].fetch_add(1, Ordering::Relaxed);
    Some(buffer)
}

/// A piece of a heap of ours with no buffer placed in it: memory that tiles of a reserved
/// resource are mapped to (`crate::sparse`). Counted in its pool (`crate::hostmem`) while it is
/// held, and given back when it is dropped: its holder drops it only once no tile is mapped to
/// it and no submission that may use it is running, so a piece is never another buffer's while
/// the card may reach it through a mapping.
/// A piece that was one buffer's is another's only in a later submission: D3D12 needs no
/// aliasing barrier there ("the synchronization definition of ExecuteCommandLists is equivalent
/// to an aliasing barrier", `CreatePlacedResource`), and a buffer needs no initialization.
pub(crate) struct Tiles {
    heap: ID3D12Heap,
    number: usize,
    at: u64,
    len: u64,
    kind: Kind,
    pool: crate::hostmem::Pool,
}

// SAFETY: D3D12 heaps are free-threaded.
unsafe impl Send for Tiles {}
// SAFETY: as above.
unsafe impl Sync for Tiles {}

impl Tiles {
    /// The heap it lies in.
    pub(crate) fn heap(&self) -> &ID3D12Heap {
        &self.heap
    }

    /// Its offset in the heap, in bytes (on 64 KiB, a tile's size).
    pub(crate) fn at(&self) -> u64 {
        self.at
    }
}

impl Drop for Tiles {
    fn drop(&mut self) {
        crate::hostmem::piece_back(self.pool, self.kind.place(), self.len);
        put_back(self.kind, self.number, self.at, self.len);
    }
}

/// A piece of `len` bytes (whole 64 KiB tiles, at most the largest piece a buffer is cut from)
/// of a heap of `kind` for `pool`, with no buffer in it; `None` where it is larger or no heap
/// has room and none can be made.
pub(crate) fn tiles(device: &ID3D12Device, kind: Kind, pool: crate::hostmem::Pool, len: u64) -> Option<Tiles> {
    if len == 0 || !len.is_multiple_of(STEP) || len > MOST {
        return None;
    }
    let (heap, number, at) = take(device, kind, len)?;
    crate::hostmem::piece(pool, kind.place(), len);
    Some(Tiles { heap, number, at, len, kind, pool })
}

/// For the line of `crate::made`: buffers placed and given back since the
/// start, pieces lost, heaps held, heaps released since the start.
pub(crate) fn counts() -> [u64; 5] {
    let heaps = pools().iter().map(|p| p.heaps.iter().flatten().count() as u64).sum();
    [
        COUNT[0].load(Ordering::Relaxed),
        COUNT[1].load(Ordering::Relaxed),
        COUNT[2].load(Ordering::Relaxed),
        heaps,
        COUNT[3].load(Ordering::Relaxed),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    const OOM: Option<HRESULT> = Some(HRESULT(crate::object::E_OUTOFMEMORY));

    #[test]
    fn card_split_requires_an_explicit_one() {
        assert!(!card_split_in(None));
        for value in ["", "0 ", "on", "2"] {
            assert!(!card_split_in(Some(value.as_ref())), "{value}");
        }
        assert!(card_split_in(Some("1 ".as_ref())));
        assert_eq!(Kind::Brief.place(), crate::hostmem::Place::Card);
    }

    fn test_pools<T>() -> Mutex<[Pool<T>; KINDS]> {
        Mutex::new([const { Pool::new() }; KINDS])
    }

    #[test]
    fn card_split_spare_ages_only_after_the_last_return_and_restarts_on_reuse() {
        let pools = test_pools();
        let start = Instant::now();
        let due = start + Duration::from_secs(30);
        let brief = Kind::Brief as usize;
        {
            let mut table = pools.lock().unwrap();
            for kind in [Kind::Card, Kind::Brief] {
                let pool = &mut table[kind as usize];
                pool.heaps.push(Some(Heap { heap: 7u8, free: Free::first_taken(HEAP, 2 * STEP), ahead: None }));
                assert!(pool.put_back(0, 0, STEP, unexpected_clock).is_none());
            }
        }
        let sweep = |now| {
            let mut retired = None;
            sweep_idle(&pools, now, None, || None, |kind, h| {
                assert_eq!(kind, Kind::Brief);
                retired = Some(h.heap);
            });
            retired
        };
        assert_eq!(sweep(due), None, "one piece is still held by the list");
        {
            let mut table = pools.lock().unwrap();
            for kind in [Kind::Card, Kind::Brief] {
                assert!(table[kind as usize].put_back(0, STEP, STEP, || due).is_none());
            }
        }
        let expiry = due + Duration::from_secs(30);
        {
            let mut table = pools.lock().unwrap();
            let pool = &mut table[brief];
            pool.heaps.push(Some(Heap { heap: 8, free: Free::first_taken(HEAP, STEP), ahead: None }));
            let surplus = pool.put_back(1, 0, STEP, unexpected_clock);
            assert_eq!(surplus.map(|h| h.heap), Some(8), "only one spare per pool");
        }
        assert_eq!(sweep(expiry - Duration::from_millis(1)), None);
        assert_eq!(pools.lock().unwrap()[brief].request(STEP, unexpected_clock), Some(HeapRequest::Existing(7, 0, 0)));
        assert_eq!(sweep(expiry), None, "spare in use again");
        assert!(pools.lock().unwrap()[brief].put_back(0, 0, STEP, || expiry).is_none());
        assert_eq!(sweep(expiry), None, "old deadline was cancelled");
        assert_eq!(sweep(expiry + Duration::from_secs(30)), Some(7));
        assert_eq!(sweep(expiry + Duration::from_secs(60)), None);
        let table = pools.lock().unwrap();
        assert!(table[brief].heaps[0].is_none());
        assert!(table[Kind::Card as usize].heaps[0].as_ref().unwrap().empty());
    }

    #[test]
    fn card_split_expired_heap_can_drop_immediately_outside_the_pool_lock() {
        use std::sync::{Arc, Weak};
        struct Probe(Weak<Mutex<[Pool<Probe>; KINDS]>>);
        impl Drop for Probe {
            fn drop(&mut self) {
                let Some(pools) = self.0.upgrade() else { return };
                assert!(pools.try_lock().is_ok(), "heap dropped under the pool lock");
            }
        }

        let pools = Arc::new(test_pools());
        let start = Instant::now();
        {
            let mut table = pools.lock().unwrap();
            let pool = &mut table[Kind::Brief as usize];
            pool.heaps.push(Some(Heap { heap: Probe(Arc::downgrade(&pools)), free: Free::first_taken(HEAP, STEP), ahead: None }));
            assert!(pool.put_back(0, 0, STEP, || start).is_none());
        }
        let mut retired = false;
        sweep_idle(
            &pools,
            start + SPARE_IDLE,
            None,
            || panic!("Brief-only expiry must not query cardmem"),
            |kind, heap| {
                assert_eq!(kind, Kind::Brief);
                drop(heap);
                retired = true;
            },
        );
        assert!(retired);
    }

    fn unexpected_clock() -> Instant {
        panic!("this creation state should not need the clock");
    }

    #[test]
    fn out_of_memory_allows_one_retry_per_cooldown_until_recovered() {
        let start = Instant::now();
        let mut creation = HeapCreation::Ready(0);
        let attempt = creation.begin(unexpected_clock).unwrap();
        assert_eq!(creation.begin(unexpected_clock), Some(attempt));
        assert_eq!(
            creation.failed(attempt, OOM, || start),
            Some(CreationNotice::OutOfMemory)
        );

        let due = start + HEAP_RETRY_DELAY;
        assert_eq!(creation.begin(|| due - Duration::from_millis(1)), None);
        let retry = creation.begin(|| due).unwrap();
        assert_eq!(creation.begin(unexpected_clock), None);

        let failed_at = due + HEAP_RETRY_DELAY;
        assert_eq!(creation.failed(retry, OOM, || failed_at), None);
        let next_due = failed_at + HEAP_RETRY_DELAY;
        assert_eq!(creation.begin(|| next_due - Duration::from_millis(1)), None);
        let retry = creation.begin(|| next_due).unwrap();
        assert_eq!(creation.begin(unexpected_clock), None);
        assert!(creation.succeeded(retry));

        let successful = creation.begin(unexpected_clock).unwrap();
        let attempt = creation.begin(unexpected_clock).unwrap();
        assert_eq!(successful, attempt);
        assert!(!creation.succeeded(successful));
        assert_eq!(
            creation.failed(attempt, OOM, || next_due),
            Some(CreationNotice::OutOfMemory)
        );
    }

    #[test]
    fn outstanding_creations_cannot_change_a_newer_retry_epoch() {
        let start = Instant::now();
        let mut creation = HeapCreation::Ready(0);
        let attempt = creation.begin(unexpected_clock).unwrap();
        let early_oom = creation.begin(unexpected_clock).unwrap();
        let early_ok = creation.begin(unexpected_clock).unwrap();
        let late_ok = creation.begin(unexpected_clock).unwrap();
        let late_oom = creation.begin(unexpected_clock).unwrap();
        let after_recovery_oom = creation.begin(unexpected_clock).unwrap();
        assert_eq!(
            creation.failed(attempt, OOM, || start),
            Some(CreationNotice::OutOfMemory)
        );
        assert_eq!(creation.failed(early_oom, OOM, unexpected_clock), None);
        assert!(!creation.succeeded(early_ok));

        let retry = creation.begin(|| start + HEAP_RETRY_DELAY).unwrap();
        assert!(!creation.succeeded(late_ok));
        assert_eq!(creation.failed(late_oom, OOM, unexpected_clock), None);
        assert_eq!(creation.begin(unexpected_clock), None);
        assert!(creation.succeeded(retry));
        assert_eq!(creation.failed(after_recovery_oom, OOM, unexpected_clock), None);
        assert_eq!(creation.begin(unexpected_clock), Some(retry));
    }

    #[test]
    fn a_freed_range_bypasses_growth_during_cooldown_and_retry() {
        let start = Instant::now();
        let mut pool = Pool {
            heaps: vec![Some(Heap {
                heap: 17u8,
                free: Free::first_taken(HEAP, HEAP),
                ahead: None,
            })],
            ..Pool::new()
        };
        let growth = |pool: &mut Pool<u8>, now| match pool.request(STEP, || now) {
            Some(HeapRequest::Grow(epoch)) => epoch,
            _ => panic!("expected to begin a heap creation"),
        };
        let initial_oom = growth(&mut pool, start);
        let old_oom = growth(&mut pool, start);
        let old_success = growth(&mut pool, start);
        assert_eq!(pool.creation.failed(initial_oom, OOM, || start), Some(CreationNotice::OutOfMemory));

        let first_due = start + HEAP_RETRY_DELAY;
        let failed_retry = growth(&mut pool, first_due);
        assert_eq!(pool.creation.failed(failed_retry, OOM, || first_due), None);
        assert_eq!(pool.creation.failed(old_oom, OOM, unexpected_clock), None);

        let reuse = |pool: &mut Pool<u8>| {
            pool.heaps[0].as_mut().unwrap().free.give_back(STEP, STEP);
            assert_eq!(pool.request(STEP, unexpected_clock), Some(HeapRequest::Existing(17, 0, STEP)));
        };
        reuse(&mut pool);
        let next_due = first_due + HEAP_RETRY_DELAY;
        assert_eq!(pool.request(STEP, || next_due - Duration::from_millis(1)), None);
        let active = growth(&mut pool, next_due);
        assert!(!pool.creation.succeeded(old_success));
        reuse(&mut pool);
        assert_eq!(pool.request(STEP, unexpected_clock), None);
        assert!(pool.creation.succeeded(active));
        assert_eq!(pool.request(STEP, unexpected_clock), Some(HeapRequest::Grow(active)));
    }

    #[test]
    fn a_permanent_failure_wins_over_an_outstanding_retry_for_its_kind() {
        let start = Instant::now();
        let invalid = Some(HRESULT(crate::object::E_INVALIDARG));
        for failure in [invalid, None] {
            let [mut creation, mut other_kind] = [HeapCreation::Ready(0), HeapCreation::Ready(0)];
            let attempt = creation.begin(unexpected_clock).unwrap();
            let will_refuse = creation.begin(unexpected_clock).unwrap();
            let second_refusal = creation.begin(unexpected_clock).unwrap();
            assert_eq!(
                creation.failed(attempt, OOM, || start),
                Some(CreationNotice::OutOfMemory)
            );
            let retry = creation.begin(|| start + HEAP_RETRY_DELAY).unwrap();
            assert_eq!(
                creation.failed(will_refuse, failure, unexpected_clock),
                Some(CreationNotice::Refused)
            );
            assert!(!creation.succeeded(retry));
            assert_eq!(creation.failed(second_refusal, failure, unexpected_clock), None);
            assert_eq!(creation.begin(unexpected_clock), None);
            assert_eq!(other_kind.begin(unexpected_clock), Some(0));
        }
    }

    /// A buffer object's uploaded copy (`crate::shadow`'s
    /// `Shadow::uploaded_copy`) as it asks for it: a card-heap piece in the
    /// copies' pool with unordered access, of the asked width, given back
    /// when the host destroys it and then taken by the next one; a copy past
    /// the largest piece is left to the caller, which commits it. Skipped
    /// without a D3D12 device.
    #[test]
    fn uploaded_copies_are_card_heap_pieces_up_to_the_largest() {
        // Avoid allocating two device heaps at once with the shadow test.
        let _card_pool = super::CARD_POOL_TEST_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        // Trimming visits every pool, and other tests can initialize the
        // host that supplies the budget. Give this test its own pools.
        crate::host::alone_in_process::alone(
            module_path!(),
            "uploaded_copies_are_card_heap_pieces_up_to_the_largest",
            &[],
            check_uploaded_copies,
        );
    }

    fn check_uploaded_copies() {
        use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
        use windows::Win32::Graphics::Direct3D12::{
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON, D3D12CreateDevice,
        };
        let mut device: Option<ID3D12Device> = None;
        // SAFETY: plain device creation on the default adapter.
        if unsafe { D3D12CreateDevice(None, D3D_FEATURE_LEVEL_12_0, &mut device) }.is_err() {
            eprintln!("skipped: no host GPU here");
            return;
        }
        let device = device.expect("a device");
        let copy = |size| {
            buffer(
                &device,
                Kind::Card,
                crate::hostmem::Pool::Copies,
                size,
                D3D12_RESOURCE_STATE_COMMON,
                D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            )
        };
        // An empty heap expires after `SPARE_IDLE` under pressure. Keep a neighbour
        // live so the address comparison tests reuse within the same heap.
        let neighbour = copy(STEP).expect("a live piece in the card heap");
        let tight = Some(spare_budget(8 * GIB, 4 * GIB, 0, 0, false));
        for size in [STEP, 3 * STEP, MOST] {
            let placed = copy(size).expect("placed in a card heap");
            // SAFETY: a live buffer.
            let desc = unsafe { placed.GetDesc() };
            assert_eq!(desc.Width, size);
            assert!(desc.Flags.contains(D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS));
            // SAFETY: as above.
            let at = unsafe { placed.GetGPUVirtualAddress() };
            drop(placed);
            sweep_idle(&POOLS, Instant::now() + SPARE_IDLE, None, || tight, release);
            assert_eq!(live_heap_count(&pools()), 1, "the heap must still be live");
            let again = copy(size).expect("placed again");
            // SAFETY: as above.
            assert_eq!(unsafe { again.GetGPUVirtualAddress() }, at, "the piece given back is taken again");
        }
        assert!(copy(MOST + STEP).is_none(), "past the largest piece: committed by the caller");
        drop(neighbour);
        let (_, idle_since) = pools()[Kind::Card as usize]
            .idle_spare
            .expect("sole empty Card spare recorded");
        sweep_idle(
            &POOLS,
            idle_since + SPARE_IDLE - Duration::from_millis(1),
            None,
            || tight,
            release,
        );
        assert_eq!(live_heap_count(&pools()), 1, "hysteresis retains Card spare before 30s");
        sweep_idle(&POOLS, idle_since + SPARE_IDLE, None, || tight, release);
        assert_eq!(live_heap_count(&pools()), 0, "the idle Card spare expires after 30s under pressure");
    }

    #[test]
    fn a_piece_is_whole_steps_up_to_the_largest() {
        assert_eq!(piece_len(0), Some(STEP));
        assert_eq!(piece_len(STEP + 1), Some(2 * STEP));
        assert_eq!(piece_len(MOST - 1), Some(MOST));
        assert_eq!(piece_len(MOST), Some(MOST));
        // Larger buffers are committed, not placed.
        assert_eq!(piece_len(MOST + 1), None);
    }

    /// A heap as large as its largest piece: that piece fills it and
    /// leaves no free piece behind.
    #[test]
    fn a_heap_filled_by_one_piece_is_empty_once_it_is_back() {
        let mut free = Free::first_taken(MOST, MOST);
        assert!(free.pieces.is_empty());
        assert!(!free.empty(MOST));
        assert_eq!(free.fit(STEP), None);
        free.give_back(0, MOST);
        assert!(free.empty(MOST));
        assert_eq!(free.pieces.iter().collect::<Vec<_>>(), [(&0, &MOST)]);
    }

    #[test]
    fn a_heap_is_empty_only_after_its_last_piece_is_back() {
        let mut free = Free::first_taken(HEAP, STEP);
        let mut taken = vec![(0, STEP)];
        for len in [3 * STEP, 8 * STEP, 100 * STEP] {
            let (at, n) = free.fit(len).expect("room");
            free.take(at, n, len);
            taken.push((at, len));
        }
        // The rest of the heap, so that no byte is free.
        let (at, n) = free.fit(STEP).expect("room");
        free.take(at, n, n);
        taken.push((at, n));
        assert_eq!(free.bytes, 0);
        // Back out of order, the last one between two free pieces.
        for &i in &[0, 2, 4, 1] {
            let (at, len) = taken[i];
            free.give_back(at, len);
            assert!(!free.empty(HEAP));
        }
        let (at, len) = taken[3];
        free.give_back(at, len);
        assert!(free.empty(HEAP));
        assert_eq!(free.pieces.iter().collect::<Vec<_>>(), [(&0, &HEAP)]);
    }

    #[test]
    fn placed_buffer_initial_state_normalizes_buffers_to_d3d12_rules() {
        assert_eq!(
            placed_buffer_initial_state(Kind::Card, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
            D3D12_RESOURCE_STATE_COMMON
        );
        assert_eq!(
            placed_buffer_initial_state(Kind::Brief, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
            D3D12_RESOURCE_STATE_COMMON
        );
        assert_eq!(
            placed_buffer_initial_state(
                Kind::Card,
                D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE,
            ),
            D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE
        );
        assert_eq!(
            placed_buffer_initial_state(
                Kind::Shared,
                D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE,
            ),
            D3D12_RESOURCE_STATE_COMMON
        );
        assert_eq!(
            placed_buffer_initial_state(Kind::Shared, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
            D3D12_RESOURCE_STATE_COMMON
        );
        assert_eq!(
            placed_buffer_initial_state(Kind::Upload, D3D12_RESOURCE_STATE_COMMON),
            D3D12_RESOURCE_STATE_GENERIC_READ
        );
        assert_eq!(
            placed_buffer_initial_state(Kind::ReadBack, D3D12_RESOURCE_STATE_COMMON),
            D3D12_RESOURCE_STATE_COPY_DEST
        );
    }

    #[test]
    fn upload_pool_triggers_ahead_past_75_percent_and_skips_with_spare() {
        let allow_all = |full, spare, bytes| {
            crate::ahead::may_make_for(full, spare, 0, bytes, false)
        };
        let budget = crate::ahead::Budget::new(crate::ahead::MOST_HELD);
        // Exactly 75% used (96 MiB of 128 MiB): must NOT trigger ahead creation.
        let mut pool = Pool::<u32, crate::ahead::Reservation<'_>> {
            heaps: vec![Some(Heap {
                heap: 1u32,
                free: Free::first_taken(HEAP, 96 << 20),
                ahead: None,
            })],
            ..Pool::new()
        };
        assert!(!pool.wants_ahead_with(1_000, allow_all));

        // 75% + 64 KiB used: triggers ahead creation.
        let _ = pool.cut(STEP).expect("64 KiB cut fits");
        assert!(pool.wants_ahead_with(1_000, allow_all));

        // Once an empty ahead spare is installed, wants_ahead becomes false and
        // a second spare install is refused (never double-allocate spares) and refunds budget.
        let spare = Heap {
            heap: 2u32,
            free: Free::empty_heap(HEAP),
            ahead: Some(AheadTag {
                since_ms: 1_000,
                _reservation: budget.try_reserve(HEAP).expect("reserve spare 1"),
            }),
        };
        assert!(pool.install_ahead_heap(spare, 0).is_ok());
        assert_eq!(budget.held(), HEAP);
        assert!(!pool.wants_ahead_with(1_000, allow_all));

        let duplicate = Heap {
            heap: 3u32,
            free: Free::empty_heap(HEAP),
            ahead: Some(AheadTag {
                since_ms: 1_000,
                _reservation: budget.try_reserve(HEAP).expect("reserve duplicate spare"),
            }),
        };
        assert_eq!(budget.held(), 2 * HEAP);
        let err = pool.install_ahead_heap(duplicate, 0);
        assert!(
            err.is_err(),
            "pool with an existing empty spare must refuse a second ahead spare"
        );
        drop(err);
        assert_eq!(
            budget.held(),
            HEAP,
            "dropping refused duplicate spare must refund its RAII reservation"
        );
    }

    #[test]
    fn unused_ahead_heap_evicts_after_60s_with_60s_cooldown() {
        const REST: u64 = crate::ahead::UNUSED_RECLAIM_MS;
        assert_eq!(REST, 60_000);
        let allow_all = |full, spare, bytes| {
            crate::ahead::may_make_for(full, spare, 0, bytes, false)
        };
        let budget = crate::ahead::Budget::new(crate::ahead::MOST_HELD);
        let mut pool = Pool::<u32, crate::ahead::Reservation<'_>> {
            heaps: vec![
                Some(Heap {
                    heap: 1u32,
                    free: Free::first_taken(HEAP, 100 << 20),
                    ahead: None,
                }),
                Some(Heap {
                    heap: 2u32,
                    free: Free::empty_heap(HEAP),
                    ahead: Some(AheadTag {
                        since_ms: 1_000,
                        _reservation: budget.try_reserve(HEAP).expect("reserve spare"),
                    }),
                }),
            ],
            ..Pool::new()
        };
        assert_eq!(budget.held(), HEAP);

        // 59,999 ms elapsed: still within 60 s window, not evicted.
        assert!(pool.take_expired_ahead(1_000 + REST - 1, REST).is_empty());
        assert_eq!(budget.held(), HEAP);

        // 60,000 ms elapsed: evicted and 60 s post-eviction cooldown starts.
        let evicted = pool.take_expired_ahead(1_000 + REST, REST);
        assert_eq!(evicted.len(), 1);
        assert_eq!(evicted[0].heap, 2u32);
        assert!(pool.heaps[1].is_none());
        assert_eq!(
            budget.held(),
            HEAP,
            "reservation stays owned by evicted spare until dropped"
        );
        drop(evicted);
        assert_eq!(budget.held(), 0, "dropping evicted spare refunds budget");

        // During cooldown (until 121_000 ms): refuses ahead creation even though > 75% used.
        assert!(!pool.wants_ahead_with(1_000 + REST, allow_all));
        assert!(!pool.wants_ahead_with(1_000 + 2 * REST - 1, allow_all));

        // Cooldown expired: allowed again.
        assert!(pool.wants_ahead_with(1_000 + 2 * REST, allow_all));

        // Positive control: an ahead heap that HAS a piece cut from it drops its
        // `AheadTag` reservation immediately and is NOT evicted as an unused ahead spare later.
        let used_ahead = Heap {
            heap: 4u32,
            free: Free::empty_heap(HEAP),
            ahead: Some(AheadTag {
                since_ms: 200_000,
                _reservation: budget.try_reserve(HEAP).expect("reserve second spare"),
            }),
        };
        assert_eq!(budget.held(), HEAP);
        pool.heaps[0] = None;
        assert!(pool.install_ahead_heap(used_ahead, 0).is_ok());
        let (_, idx, at, was_ahead) = pool.cut(STEP).expect("cut from ahead spare");
        assert!(was_ahead, "first cut from ahead spare must report was_ahead");
        assert_eq!(
            budget.held(),
            0,
            "consuming ahead spare must immediately refund its RAII reservation"
        );
        pool.heaps[idx].as_mut().unwrap().free.give_back(at, STEP);
        assert!(pool.heaps[idx].as_ref().unwrap().empty());
        assert!(
            pool.take_expired_ahead(200_000 + REST, REST).is_empty(),
            "a previously used heap must not be evicted as an unused ahead spare"
        );
    }

    #[test]
    fn expired_ahead_heap_unwind_refunds_budget() {
        const REST: u64 = crate::ahead::UNUSED_RECLAIM_MS;
        let budget = crate::ahead::Budget::new(crate::ahead::MOST_HELD);
        let mut pool = Pool::<u32, crate::ahead::Reservation<'_>> {
            heaps: vec![Some(Heap {
                heap: 7u32,
                free: Free::empty_heap(HEAP),
                ahead: Some(AheadTag {
                    since_ms: 1_000,
                    _reservation: budget.try_reserve(HEAP).expect("reserve 128 MiB"),
                }),
            })],
            ..Pool::new()
        };
        assert_eq!(budget.held(), HEAP);

        let unwound = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let expired = pool.take_expired_ahead(1_000 + REST, REST);
            assert_eq!(expired.len(), 1);
            // Simulate a panic (e.g. from tracing::debug!) after taking expired
            // spares from `POOLS` and before any manual cleanup loop runs.
            panic!("simulated unwind after taking expired ahead spare");
        }));
        assert!(unwound.is_err());
        assert!(pool.heaps[0].is_none());
        assert_eq!(
            budget.held(),
            0,
            "unwinding after taking an expired spare must strictly refund the budget"
        );
    }

    /// Deterministically proves the calling thread does NOT hold `mutex` by
    /// acquiring it on a probe thread with a bounded timeout (avoids racy `try_lock`).
    fn assert_mutex_unlocked<T: Send + 'static>(mutex: &std::sync::Arc<Mutex<T>>, context: &str) {
        let m = std::sync::Arc::clone(mutex);
        let (tx, rx) = std::sync::mpsc::channel();
        let probe = std::thread::spawn(move || {
            let guard = m.lock().unwrap_or_else(|e| e.into_inner());
            drop(guard);
            let _ = tx.send(());
        });
        assert!(
            rx.recv_timeout(Duration::from_secs(5)).is_ok(),
            "pool mutex was held by caller during {context}"
        );
        probe.join().unwrap();
    }

    #[test]
    fn off_lock_creation_drop_and_single_maker_coalescing() {
        use std::sync::atomic::AtomicUsize;
        use std::sync::{Arc, Barrier};

        const THREADS: usize = 6;

        #[derive(Clone)]
        struct LockCheckedHeap {
            id: usize,
            pool: Arc<Mutex<Pool<LockCheckedHeap, ()>>>,
            drops_unlocked: Arc<AtomicUsize>,
        }

        impl Drop for LockCheckedHeap {
            fn drop(&mut self) {
                assert_mutex_unlocked(&self.pool, "heap drop");
                self.drops_unlocked.fetch_add(1, Ordering::Relaxed);
            }
        }

        let pool = Arc::new(Mutex::new(Pool::<LockCheckedHeap, ()>::new()));
        let drops_unlocked = Arc::new(AtomicUsize::new(0));
        let gate = Arc::new(crate::ahead::Gate::new());
        let created = Arc::new(AtomicUsize::new(0));

        // 1. Concurrent exhaustion through the shared production helper
        //    `take_from_pool_with` coalesces deterministically behind one maker
        //    and allocates OFF-LOCK.
        let start = Arc::new(Barrier::new(THREADS));
        let threads: Vec<_> = (0..THREADS)
            .map(|_| {
                let pool = Arc::clone(&pool);
                let drops_unlocked = Arc::clone(&drops_unlocked);
                let gate = Arc::clone(&gate);
                let created = Arc::clone(&created);
                let start = Arc::clone(&start);
                std::thread::spawn(move || {
                    start.wait();
                    take_from_pool_with(
                        STEP,
                        true,
                        || pool.lock().unwrap(),
                        || gate.turn_with("test-upload-pool", Duration::from_secs(10), |_| {}),
                        |_attempt| {
                            // Deterministically wait for every sibling to coalesce on `gate`.
                            assert!(
                                gate.wait_until_waiting(THREADS - 1, Duration::from_secs(5)),
                                "all sibling threads must park on coalescing gate"
                            );
                            assert_mutex_unlocked(&pool, "heap creation");
                            let id = created.fetch_add(1, Ordering::Relaxed) + 1;
                            Some(LockCheckedHeap {
                                id,
                                pool: Arc::clone(&pool),
                                drops_unlocked: Arc::clone(&drops_unlocked),
                            })
                        },
                        |_| false,
                        || {},
                    )
                    .expect("coalesced take must succeed")
                    .heap
                })
            })
            .collect();
        let handles: Vec<_> = threads.into_iter().map(|t| t.join().unwrap()).collect();
        assert_eq!(
            created.load(Ordering::Relaxed),
            1,
            "6 concurrent callers must coalesce into 1 heap allocation"
        );
        assert_eq!(gate.waits(), (THREADS - 1) as u64);
        assert!(handles.iter().all(|h| h.id == 1));
        drop(handles);

        // 2. Ahead install, duplicate discard off-lock drop, and 60 s eviction off-lock drop
        //    with RAII budget reservations stored directly inside each spare.
        let budget = Arc::new(crate::ahead::Budget::new(crate::ahead::MOST_HELD));
        let pool_raii = Arc::new(Mutex::new(Pool::<u32, crate::ahead::Reservation<'_>>::new()));
        let spare1 = Heap {
            heap: 100u32,
            free: Free::empty_heap(HEAP),
            ahead: Some(AheadTag {
                since_ms: 1_000,
                _reservation: budget.try_reserve(HEAP).expect("reserve 128 MiB"),
            }),
        };
        {
            let mut p = pool_raii.lock().unwrap();
            assert!(p.install_ahead_heap(spare1, 0).is_ok());
        }
        assert_eq!(budget.held(), HEAP);

        // Second concurrent spare must be discarded and dropped OUTSIDE pool lock, refunding budget.
        let spare2 = Heap {
            heap: 101u32,
            free: Free::empty_heap(HEAP),
            ahead: Some(AheadTag {
                since_ms: 1_000,
                _reservation: budget.try_reserve(HEAP).expect("reserve second 128 MiB"),
            }),
        };
        assert_eq!(budget.held(), 2 * HEAP);
        let discarded = {
            let mut p = pool_raii.lock().unwrap();
            p.install_ahead_heap(spare2, 0).err().map(|(h, _)| h)
        };
        assert!(discarded.is_some());
        drop(discarded);
        assert_eq!(budget.held(), HEAP);

        // 60 s expiration evicts spare1 and drops it OUTSIDE pool lock, refunding budget.
        let expired = {
            let mut p = pool_raii.lock().unwrap();
            p.take_expired_ahead(
                1_000 + crate::ahead::UNUSED_RECLAIM_MS,
                crate::ahead::UNUSED_RECLAIM_MS,
            )
        };
        assert_eq!(expired.len(), 1);
        drop(expired);
        assert_eq!(budget.held(), 0);

        // Also verify `LockCheckedHeap` drop checks off-lock drop on duplicate discard and eviction.
        let lc_spare1 = Heap {
            heap: LockCheckedHeap {
                id: 200,
                pool: Arc::clone(&pool),
                drops_unlocked: Arc::clone(&drops_unlocked),
            },
            free: Free::empty_heap(HEAP),
            ahead: Some(AheadTag {
                since_ms: 1_000,
                _reservation: (),
            }),
        };
        let lc_spare2 = Heap {
            heap: LockCheckedHeap {
                id: 201,
                pool: Arc::clone(&pool),
                drops_unlocked: Arc::clone(&drops_unlocked),
            },
            free: Free::empty_heap(HEAP),
            ahead: Some(AheadTag {
                since_ms: 1_000,
                _reservation: (),
            }),
        };
        let lc_discarded = {
            let mut p = pool.lock().unwrap();
            assert!(p.install_ahead_heap(lc_spare1, 0).is_ok());
            p.install_ahead_heap(lc_spare2, 0).err().map(|(h, _)| h)
        };
        assert!(lc_discarded.is_some());
        drop(lc_discarded);
        let lc_expired = {
            let mut p = pool.lock().unwrap();
            p.take_expired_ahead(
                1_000 + crate::ahead::UNUSED_RECLAIM_MS,
                crate::ahead::UNUSED_RECLAIM_MS,
            )
        };
        assert_eq!(lc_expired.len(), 1);
        drop(lc_expired);
        assert!(drops_unlocked.load(Ordering::Relaxed) >= 2);

        // Drain remaining test heap outside lock so `LockCheckedHeap::drop` sees unlocked mutex.
        let leftover = {
            let mut p = pool.lock().unwrap();
            std::mem::take(&mut p.heaps)
        };
        drop(leftover);
    }

    const GIB: u64 = 1 << 30;
    const MIB: u64 = 1 << 20;

    fn spare_budget(
        budget: u64,
        used: u64,
        non_local_budget: u64,
        non_local_used: u64,
        spill_pressure: bool,
    ) -> SpareBudget {
        let local = crate::cardmem::Figures { budget, system: budget, used };
        let card_spare_ceiling = if spill_pressure {
            crate::cardmem::SPARE_LEAST
        } else {
            (local.target().saturating_sub(used) / 2)
                .clamp(crate::cardmem::SPARE_LEAST, crate::cardmem::SPARE_MOST)
        };
        SpareBudget {
            local,
            card_spare_ceiling,
            non_local_budget,
            non_local_used,
        }
    }

    fn empty_pools() -> [Pool<u8>; KINDS] {
        [const { Pool::new() }; KINDS]
    }

    fn live_heap_count<T, R>(pools: &[Pool<T, R>; KINDS]) -> usize {
        pools.iter().map(|p| p.heaps.iter().flatten().count()).sum()
    }

    #[test]
    fn card_spare_hysteresis_retains_before_30s_and_expires_after_30s_under_pressure() {
        let start = Instant::now();
        let cases = [
            ("8 GiB local budget", Some(spare_budget(8 * GIB, 4 * GIB, 16 * GIB, GIB, false))),
            ("24 GiB over target", Some(spare_budget(23400 * MIB, 23000 * MIB, 16 * GIB, 2 * GIB, false))),
        ];
        for (label, tight) in cases {
            let pools = test_pools();
            {
                let mut table = pools.lock().unwrap();
                let card = &mut table[Kind::Card as usize];
                card.heaps.push(Some(Heap { heap: 10u8, free: Free::first_taken(HEAP, STEP), ahead: None }));
                // Sole empty Card heap is retained immediately on put_back (no per-frame churn).
                assert!(card.put_back(0, 0, STEP, || start).is_none(), "{label}: put_back must keep sole spare");
                assert_eq!(card.idle_spare, Some((0, start)));

                // Excess empty Card heap is released immediately without shifting the 1st spare's clock.
                card.heaps.push(Some(Heap { heap: 11u8, free: Free::first_taken(HEAP, STEP), ahead: None }));
                assert_eq!(
                    card.put_back(1, 0, STEP, unexpected_clock).map(|h| h.heap),
                    Some(11),
                    "{label}: excess empty heap must still release immediately"
                );
                assert_eq!(card.idle_spare, Some((0, start)));
            }

            // Before SPARE_IDLE, sweep_idle keeps the spare and never samples cardmem.
            for elapsed in [Duration::ZERO, Duration::from_secs(15), SPARE_IDLE - Duration::from_millis(1)] {
                sweep_idle(
                    &pools,
                    start + elapsed,
                    None,
                    || panic!("{label}: must not sample cardmem before SPARE_IDLE"),
                    |kind, h| panic!("{label}: spare {kind:?}/{} expired early at {elapsed:?}", h.heap),
                );
            }

            // Frame-boundary reuse at t+29s cancels the old deadline and restarts the 30s window.
            let reuse_at = start + Duration::from_secs(29);
            {
                let mut table = pools.lock().unwrap();
                let card = &mut table[Kind::Card as usize];
                assert_eq!(card.request(STEP, unexpected_clock), Some(HeapRequest::Existing(10, 0, 0)));
                assert_eq!(card.idle_spare, None);
                assert!(card.put_back(0, 0, STEP, || reuse_at).is_none());
                assert_eq!(card.idle_spare, Some((0, reuse_at)));
            }
            sweep_idle(
                &pools,
                start + SPARE_IDLE,
                None,
                || panic!("{label}: must not sample cardmem after deadline restart"),
                |_, h| panic!("{label}: restarted spare {} expired on old deadline", h.heap),
            );
            sweep_idle(
                &pools,
                reuse_at + SPARE_IDLE - Duration::from_millis(1),
                None,
                || panic!("{label}: must not sample cardmem 1ms before restarted expiry"),
                |_, h| panic!("{label}: restarted spare {} expired 1ms early", h.heap),
            );

            // Once continuously idle for >= 30s under pressure, the Card spare is evicted.
            let mut retired = Vec::new();
            sweep_idle(
                &pools,
                reuse_at + SPARE_IDLE,
                None,
                || tight,
                |kind, h| retired.push((kind, h.heap)),
            );
            assert_eq!(retired, vec![(Kind::Card, 10)], "{label}: spare must expire at 30s");
            let table = pools.lock().unwrap();
            assert_eq!(live_heap_count(&table), 0);
            assert_eq!(table[Kind::Card as usize].idle_spare, None);
        }
    }

    #[test]
    fn card_spare_stays_retained_past_30s_with_generous_headroom() {
        let start = Instant::now();
        let ample_cases = [
            Some(spare_budget(15200 * MIB, 10000 * MIB, 16 * GIB, 2 * GIB, false)),
            Some(spare_budget(23400 * MIB, 12000 * MIB, 32 * GIB, 4 * GIB, false)),
            None,
        ];
        for budget in ample_cases {
            let pools = test_pools();
            {
                let mut table = pools.lock().unwrap();
                for (idx, kind) in ALL_KINDS.into_iter().enumerate() {
                    let pool = &mut table[kind as usize];
                    pool.heaps.push(Some(Heap { heap: idx as u8, free: Free::first_taken(HEAP, STEP), ahead: None }));
                    assert!(pool.put_back(0, 0, STEP, || start).is_none());
                }
            }
            let mut retired = Vec::new();
            sweep_idle(&pools, start + SPARE_IDLE, None, || budget, |kind, h| retired.push((kind, h.heap)));
            assert_eq!(retired, vec![(Kind::Brief, 4)]);
            retired.clear();
            sweep_idle(
                &pools,
                start + Duration::from_secs(300),
                None,
                || budget,
                |kind, h| retired.push((kind, h.heap)),
            );
            assert!(retired.is_empty(), "Card and host-visible spares stay retained past 30s");
            let table = pools.lock().unwrap();
            assert_eq!(live_heap_count(&table), 4);
            assert!(table[Kind::Card as usize].heaps[0].is_some());
        }
    }

    #[test]
    fn sweep_idle_samples_budget_and_drops_card_heap_outside_pool_lock() {
        use std::sync::{Arc, Weak};
        struct Probe(Weak<Mutex<[Pool<Probe>; KINDS]>>);
        impl Drop for Probe {
            fn drop(&mut self) {
                let Some(pools) = self.0.upgrade() else { return };
                assert!(pools.try_lock().is_ok(), "Card heap dropped under the pool lock");
            }
        }

        let pools = Arc::new(test_pools());
        let start = Instant::now();
        {
            let mut table = pools.lock().unwrap();
            let card = &mut table[Kind::Card as usize];
            card.heaps.push(Some(Heap { heap: Probe(Arc::downgrade(&pools)), free: Free::first_taken(HEAP, STEP), ahead: None }));
            assert!(card.put_back(0, 0, STEP, || start).is_none());
        }
        let tight = Some(spare_budget(8 * GIB, 4 * GIB, 16 * GIB, GIB, false));
        let mut sampled_outside_lock = false;
        let mut retired = false;
        sweep_idle(
            &pools,
            start + SPARE_IDLE,
            None,
            || {
                assert!(pools.try_lock().is_ok(), "cardmem sampled under the pool lock");
                sampled_outside_lock = true;
                tight
            },
            |kind, heap| {
                assert_eq!(kind, Kind::Card);
                drop(heap);
                retired = true;
            },
        );
        assert!(sampled_outside_lock);
        assert!(retired);
    }

    #[test]
    fn tight_local_budget_releases_device_local_spares_but_keeps_host_visible_spares() {
        // Small local budgets expire Card/Brief spares after SPARE_IDLE; ample
        // non-local headroom keeps Upload/ReadBack/Shared spares even on an 8 GiB GPU.
        let start = Instant::now();
        for (budget, used) in [
            (5226 * MIB, 3000 * MIB),
            (7100 * MIB, 4500 * MIB),
            (8 * GIB, 4 * GIB),
        ] {
            let b = Some(spare_budget(budget, used, 16 * GIB, GIB, false));
            let mut pools = empty_pools();
            for (idx, kind) in ALL_KINDS.into_iter().enumerate() {
                pools[kind as usize].heaps.push(Some(Heap {
                    heap: idx as u8,
                    free: Free::first_taken(HEAP, STEP),
                    ahead: None,
                }));
                assert!(
                    pools[kind as usize].put_back(0, 0, STEP, || start).is_none(),
                    "put_back must retain sole empty {:?} spare immediately",
                    kind
                );
            }
            assert!(
                trim_pools(&mut pools, b, None, start + SPARE_IDLE - Duration::from_millis(1)).is_empty(),
                "spares must survive until SPARE_IDLE elapses"
            );
            let released: Vec<_> = trim_pools(&mut pools, b, None, start + SPARE_IDLE)
                .into_iter()
                .map(|(k, h)| (k, h.heap))
                .collect();
            assert_eq!(
                released,
                vec![(Kind::Card, 0), (Kind::Brief, 4)],
                "tight local budget {} MiB must expire device-local spares after 30s while keeping host-visible spares",
                budget >> 20
            );
            assert_eq!(live_heap_count(&pools), 3, "host-visible spares remain with ample non-local headroom");
        }
    }

    #[test]
    fn low_headroom_and_spill_pressure_release_empty_spares_including_previously_parked() {
        let start = Instant::now();
        let ample_16g = Some(spare_budget(15200 * MIB, 10000 * MIB, 16 * GIB, 2 * GIB, false));
        let mut pools = empty_pools();
        // Start with ample headroom: put_back retains every sole empty spare.
        for (idx, kind) in ALL_KINDS.into_iter().enumerate() {
            pools[kind as usize].heaps.push(Some(Heap {
                heap: idx as u8,
                free: Free::first_taken(HEAP, STEP),
                ahead: None,
            }));
            assert!(pools[kind as usize].put_back(0, 0, STEP, || start).is_none());
        }
        assert_eq!(live_heap_count(&pools), KINDS);

        // At 35s under ample headroom, only Brief expires; Card + host-visible spares stay live.
        let ample_trimmed: Vec<_> = trim_pools(&mut pools, ample_16g, None, start + Duration::from_secs(35))
            .into_iter()
            .map(|(k, h)| (k, h.heap))
            .collect();
        assert_eq!(ample_trimmed, vec![(Kind::Brief, 4)]);
        assert_eq!(live_heap_count(&pools), 4);

        // Headroom drops below 1 GiB on 16 GB card (target 14725 MiB, used 14000 MiB => 725 MiB room):
        // the previously parked Card spare (already idle >= 30s) is now evicted immediately.
        let tight_16g = Some(spare_budget(15200 * MIB, 14000 * MIB, 16 * GIB, 2 * GIB, false));
        let trimmed: Vec<_> = trim_pools(&mut pools, tight_16g, None, start + Duration::from_secs(40))
            .into_iter()
            .map(|(kind, heap)| (kind, heap.heap))
            .collect();
        assert_eq!(trimmed, vec![(Kind::Card, 0)]);
        assert_eq!(live_heap_count(&pools), 3);

        // Spill pressure on a 16 GB card (75% local used + tight shared segment)
        // must also disallow retaining any kind past SPARE_IDLE.
        let spill_16g = Some(spare_budget(16 * GIB, 12 * GIB, 8 * GIB, 7800 * MIB, true));
        for kind in ALL_KINDS {
            assert!(!should_retain_spare(kind, spill_16g), "spill pressure must drop {:?} spare", kind);
        }

        // Over target on a 24 GB card retains a freshly emptied Card heap before 30s, then expires it at 30s.
        let over_24g = Some(spare_budget(23400 * MIB, 23000 * MIB, 16 * GIB, 2 * GIB, false));
        let parked_at = start + Duration::from_secs(40);
        pools[Kind::Card as usize].heaps[0] = Some(Heap {
            heap: 42,
            free: Free::first_taken(HEAP, STEP),
            ahead: None,
        });
        assert!(pools[Kind::Card as usize].put_back(0, 0, STEP, || parked_at).is_none());
        assert!(trim_pools(&mut pools, over_24g, None, parked_at + SPARE_IDLE - Duration::from_millis(1)).is_empty());
        let evicted: Vec<_> = trim_pools(&mut pools, over_24g, None, parked_at + SPARE_IDLE)
            .into_iter()
            .map(|(k, h)| (k, h.heap))
            .collect();
        assert_eq!(evicted, vec![(Kind::Card, 42)]);
        assert_eq!(live_heap_count(&pools), 3);
    }

    #[test]
    fn non_local_pressure_releases_host_visible_spares_while_keeping_device_local_spares() {
        // Ample local VRAM (8 GiB used of 16 GiB) without spill pressure, but
        // DXGI non-local segment has only 256 MiB remaining.
        let non_local_tight = Some(spare_budget(16 * GIB, 8 * GIB, 8 * GIB, 8 * GIB - 256 * MIB, false));
        assert!(should_retain_spare(Kind::Card, non_local_tight));
        for kind in [Kind::Upload, Kind::ReadBack, Kind::Shared, Kind::Brief] {
            assert!(
                !should_retain_spare(kind, non_local_tight),
                "tight non-local segment must disallow indefinite {:?} spare",
                kind
            );
        }

        let start = Instant::now();
        let mut pools = empty_pools();
        for (idx, kind) in ALL_KINDS.into_iter().enumerate() {
            pools[kind as usize].heaps.push(Some(Heap {
                heap: idx as u8,
                free: Free::first_taken(HEAP, STEP),
                ahead: None,
            }));
            assert!(pools[kind as usize].put_back(0, 0, STEP, || start).is_none());
        }
        assert!(trim_pools(&mut pools, non_local_tight, None, start + SPARE_IDLE - Duration::from_millis(1)).is_empty());
        let trimmed: Vec<_> = trim_pools(&mut pools, non_local_tight, None, start + SPARE_IDLE)
            .into_iter()
            .map(|(k, h)| (k, h.heap))
            .collect();
        assert_eq!(
            trimmed,
            vec![(Kind::Upload, 1), (Kind::ReadBack, 2), (Kind::Shared, 3), (Kind::Brief, 4)]
        );
        assert_eq!(live_heap_count(&pools), 1);
        assert!(pools[Kind::Card as usize].heaps[0].is_some());
    }

    #[test]
    fn ample_headroom_retains_one_spare_per_kind_and_releases_second_empty_heap() {
        // 16 GB and 24 GB GPUs with ample headroom, plus no-figures fallback.
        let start = Instant::now();
        let cases = [
            Some(spare_budget(15200 * MIB, 10000 * MIB, 16 * GIB, 2 * GIB, false)),
            Some(spare_budget(23400 * MIB, 12000 * MIB, 32 * GIB, 4 * GIB, false)),
            None,
        ];
        for budget in cases {
            let mut pools = empty_pools();
            for (idx, kind) in ALL_KINDS.into_iter().enumerate() {
                let first_id = (idx * 2) as u8;
                let second_id = first_id + 1;
                pools[kind as usize].heaps.push(Some(Heap {
                    heap: first_id,
                    free: Free::first_taken(HEAP, STEP),
                    ahead: None,
                }));
                pools[kind as usize].heaps.push(Some(Heap {
                    heap: second_id,
                    free: Free::first_taken(HEAP, STEP),
                    ahead: None,
                }));
                // First heap empties: retained as the sole spare for this kind.
                assert!(
                    pools[kind as usize].put_back(0, 0, STEP, || start).is_none(),
                    "first empty {:?} heap should stay as spare",
                    kind
                );
                // Second heap empties: released immediately so at most 1 spare is kept.
                assert_eq!(
                    pools[kind as usize].put_back(1, 0, STEP, unexpected_clock).map(|h| h.heap),
                    Some(second_id),
                    "second empty {:?} heap must be released",
                    kind
                );
                assert!(pools[kind as usize].heaps[0].is_some());
                assert!(pools[kind as usize].heaps[1].is_none());
            }
            assert_eq!(live_heap_count(&pools), KINDS);
            let expired: Vec<_> = trim_pools(&mut pools, budget, None, start + SPARE_IDLE)
                .into_iter()
                .map(|(k, _)| k)
                .collect();
            assert_eq!(expired, vec![Kind::Brief]);
            assert_eq!(live_heap_count(&pools), 4);
        }
    }

    #[test]
    fn non_empty_heaps_with_live_pieces_are_never_released_under_pressure() {
        let start = Instant::now();
        let tight = Some(spare_budget(7100 * MIB, 7000 * MIB, 4 * GIB, 4 * GIB, true));
        let mut pools = empty_pools();
        for (idx, kind) in ALL_KINDS.into_iter().enumerate() {
            let mut free = Free::first_taken(HEAP, STEP);
            let (at2, n2) = free.fit(2 * STEP).expect("room for second piece");
            free.take(at2, n2, 2 * STEP);
            pools[kind as usize].heaps.push(Some(Heap {
                heap: idx as u8,
                free,
                ahead: None,
            }));
            // Free only the first piece: second piece (2 * STEP) is still live.
            assert!(
                pools[kind as usize].put_back(0, 0, STEP, unexpected_clock).is_none(),
                "non-empty {:?} heap must not be released while a piece is live",
                kind
            );
            assert!(pools[kind as usize].heaps[0].is_some());
        }
        // Explicit trim under maximum pressure must also leave every non-empty heap intact.
        assert!(trim_pools(&mut pools, tight, None, start + Duration::from_secs(60)).is_empty());
        assert_eq!(live_heap_count(&pools), KINDS);

        // Once the final live piece is returned, each heap parks and expires after SPARE_IDLE.
        for kind in ALL_KINDS {
            assert!(pools[kind as usize].put_back(0, STEP, 2 * STEP, || start).is_none());
        }
        assert!(trim_pools(&mut pools, tight, None, start + SPARE_IDLE - Duration::from_millis(1)).is_empty());
        let expired: Vec<_> = trim_pools(&mut pools, tight, None, start + SPARE_IDLE)
            .into_iter()
            .map(|(k, h)| (k, h.heap))
            .collect();
        assert_eq!(
            expired,
            vec![
                (Kind::Card, 0),
                (Kind::Upload, 1),
                (Kind::ReadBack, 2),
                (Kind::Shared, 3),
                (Kind::Brief, 4),
            ]
        );
        assert_eq!(live_heap_count(&pools), 0);
    }

    #[test]
    fn pre_grow_trim_skips_growing_kind_and_reclaims_other_idle_spares() {
        let start = Instant::now();
        let tight = Some(spare_budget(8 * GIB, 6 * GIB, 8 * GIB, 2 * GIB, false));
        let mut pools = empty_pools();
        for (idx, kind) in ALL_KINDS.into_iter().enumerate() {
            pools[kind as usize].heaps.push(Some(Heap {
                heap: idx as u8,
                free: Free::first_taken(HEAP, STEP),
                ahead: None,
            }));
            assert!(pools[kind as usize].put_back(0, 0, STEP, || start).is_none());
        }
        // Growing `Kind::Card` respects hysteresis before SPARE_IDLE, then trims empty
        // device-local spares from other kinds (`Brief`) without discarding `Kind::Card`
        // or host-visible spares that still have ample non-local headroom.
        assert!(
            trim_pools(&mut pools, tight, Some(Kind::Card), start + SPARE_IDLE - Duration::from_millis(1)).is_empty()
        );
        let trimmed: Vec<_> = trim_pools(&mut pools, tight, Some(Kind::Card), start + SPARE_IDLE)
            .into_iter()
            .map(|(k, h)| (k, h.heap))
            .collect();
        assert_eq!(trimmed, vec![(Kind::Brief, 4)]);
        assert!(pools[Kind::Card as usize].heaps[0].is_some());
        assert_eq!(live_heap_count(&pools), 4);
    }

    #[test]
    fn reallocated_sole_empty_heap_is_not_released_by_trim_under_pressure() {
        // Simulates the window between checking `due_idle_kinds`
        // (releasing `POOLS` to sample `cardmem`) and re-acquiring `POOLS` to
        // trim: if another thread takes a piece from that heap meanwhile,
        // `trim_pools` must keep it intact (and even if returned before trim,
        // its 30s idle clock has restarted).
        let start = Instant::now();
        let tight = Some(spare_budget(8 * GIB, 7 * GIB, 8 * GIB, 7 * GIB, true));
        let mut pools = empty_pools();
        pools[Kind::Card as usize].heaps.push(Some(Heap {
            heap: 99,
            free: Free::first_taken(HEAP, STEP),
            ahead: None,
        }));
        assert!(pools[Kind::Card as usize].put_back(0, 0, STEP, || start).is_none());
        // Another thread allocates a piece from the empty heap before trim runs.
        assert_eq!(
            pools[Kind::Card as usize].request(STEP, unexpected_clock),
            Some(HeapRequest::Existing(99, 0, 0))
        );
        assert!(trim_pools(&mut pools, tight, None, start + SPARE_IDLE).is_empty());
        assert!(pools[Kind::Card as usize].heaps[0].is_some());

        // If that piece is returned at `start + 25s`, the 30s timer restarts.
        let returned_at = start + Duration::from_secs(25);
        assert!(pools[Kind::Card as usize].put_back(0, 0, STEP, || returned_at).is_none());
        assert!(trim_pools(&mut pools, tight, None, start + SPARE_IDLE).is_empty());
        let trimmed = trim_pools(&mut pools, tight, None, returned_at + SPARE_IDLE);
        assert!(matches!(trimmed.as_slice(), [(Kind::Card, Heap { heap: 99, .. })]));
    }

    #[test]
    fn pressure_cancels_the_brief_deadline_before_slot_reuse() {
        let start = Instant::now();
        let due = start + SPARE_IDLE;
        let tight = Some(spare_budget(8 * GIB, 4 * GIB, 0, 0, false));
        for kind in [Kind::Brief, Kind::Card] {
            let pools = test_pools();
            {
                let mut table = pools.lock().unwrap();
                let pool = &mut table[kind as usize];
                pool.heaps.push(Some(Heap { heap: 7u8, free: Free::first_taken(HEAP, STEP), ahead: None }));
                assert!(pool.put_back(0, 0, STEP, || start).is_none());
                assert_eq!(pool.idle_spare, Some((0, start)));
                let trimmed = trim_pools(&mut table, tight, None, due);
                assert_eq!(
                    trimmed.iter().map(|(k, h)| (*k, h.heap)).collect::<Vec<_>>(),
                    vec![(kind, 7)]
                );
                assert_eq!(table[kind as usize].idle_spare, None);
                table[kind as usize].heaps[0] = Some(Heap { heap: 8, free: Free::first_taken(HEAP, STEP), ahead: None });
            }
            sweep_idle(&pools, due, None, || tight, |_, _| panic!("new {kind:?} heap still in use"));
            assert!(pools.lock().unwrap()[kind as usize].put_back(0, 0, STEP, || due).is_none());
            sweep_idle(&pools, due, None, || tight, |_, _| panic!("new {kind:?} spare inherited the old deadline"));
            let mut retired = None;
            sweep_idle(&pools, due + SPARE_IDLE, None, || tight, |k, h| {
                assert_eq!(k, kind);
                retired = Some(h.heap);
            });
            assert_eq!(retired, Some(8));
        }
    }

    #[test]
    fn budget_and_headroom_boundaries_gate_spare_retention_precisely() {
        // `Brief` always expires after `SPARE_IDLE` regardless of budget.
        assert!(!should_retain_spare(Kind::Brief, None));
        assert!(!should_retain_spare(
            Kind::Brief,
            Some(spare_budget(24 * GIB, 4 * GIB, 32 * GIB, 4 * GIB, false))
        ));

        // Budget boundary at 10 GiB (`SPARE_BUDGET_MIN`).
        let just_below = Some(spare_budget(SPARE_BUDGET_MIN - 1, 0, 0, 0, false));
        let at_min = Some(spare_budget(SPARE_BUDGET_MIN, 0, 0, 0, false));
        assert!(!should_retain_spare(Kind::Card, just_below));
        assert!(should_retain_spare(Kind::Card, at_min));
        for kind in [Kind::Upload, Kind::ReadBack, Kind::Shared] {
            assert!(should_retain_spare(kind, just_below));
            assert!(should_retain_spare(kind, at_min));
        }

        // Half of the room under target must cover the four standard spares (512 MiB).
        let budget = 16 * GIB;
        let target = crate::cardmem::Figures { budget, system: budget, used: 0 }.target();
        let with_room = |room| Some(spare_budget(budget, target - room, 0, 0, false));
        assert!(should_retain_spare(Kind::Card, with_room(GIB)));
        assert!(!should_retain_spare(Kind::Card, with_room(GIB - 1)));
        for kind in [Kind::Upload, Kind::ReadBack, Kind::Shared] {
            assert!(should_retain_spare(kind, with_room(GIB - 1)));
        }
    }
}
