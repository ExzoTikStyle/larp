//! Upload memory for bytes the CPU sends to buffers and textures in the
//! card's memory.
//!
//! Each user cuts aligned pieces from fixed-size arenas, writes the bytes
//! into the returned mapping, and keeps the cut alive until a GPU submission
//! takes it ([`Staging::taken`] for lock-guarded writers; [`PinnedStaging::submitted`]
//! plus lock-free RAII [`Pin`]s for concurrent readers/writers). An arena is
//! reused once nothing waits in it (`waiting == 0`), no [`Pin`] references it,
//! and the highest submission that took a piece from it has finished
//! (`sent_in <= finished`). A piece exceeding the arena threshold, or whose
//! arena allocation fails, gets an upload buffer of its own, which the caller
//! retires after its copy is queued.
//!
//! Callers keep locks only around ring metadata: host D3D12 allocations and
//! redundant/trimmed buffer drops happen with locks released.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering, Ordering::Relaxed};

use windows::Win32::Graphics::Direct3D12::ID3D12Resource;

use crate::host::host;

/// Bytes of a standard [`Staging`] upload arena.
const ARENA: u64 = 16 << 20;
/// A [`Staging`] upload over this gets a buffer of its own.
const ARENA_PIECE_MOST: u64 = 4 << 20;
/// How long an idle spare arena stays pooled before `trim` releases it.
pub(crate) const IDLE_MS: u64 = 5_000;

/// Where a ring's upload memory is made.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RingHeap {
    /// The PC's memory, on every host.
    Host,
    /// The card's memory, mapped for the CPU, on every host.
    CardMapped,
    /// The card's memory under Wine, the PC's on Windows. vkd3d-proton stops
    /// placing upload buffers in the card's memory once anything was made in
    /// a GPU upload heap, so a ring there gets it only by asking for it. On
    /// Windows each write would cross the bus on the thread that copies the
    /// bytes, and the arenas would take the card's memory from the title.
    CardMappedOnWine,
}

impl RingHeap {
    /// Whether the ring asks for memory in the card's on this host.
    pub(crate) const fn card_mapped(self, on_wine: bool) -> bool {
        match self {
            Self::Host => false,
            Self::CardMapped => true,
            Self::CardMappedOnWine => on_wine,
        }
    }
}

/// Atomic pin counter operations abstracted so `loom` can model the exact
/// release/acquire protocol alongside `std::sync::atomic::AtomicUsize`.
trait PinWord {
    fn new(value: usize) -> Self;
    fn acquire(&self);
    fn release(&self);
    fn load_acquire(&self) -> usize;
}

impl PinWord for AtomicUsize {
    fn new(value: usize) -> Self {
        Self::new(value)
    }

    fn acquire(&self) {
        self.fetch_add(1, Ordering::Relaxed);
    }

    fn release(&self) {
        // Release: pairs with the Acquire load in `PinWord::load_acquire`
        // (via `Arena::reusable`), ensuring all CPU writes and reads under
        // this pin happen-before arena reuse or release.
        self.fetch_sub(1, Ordering::Release);
    }

    fn load_acquire(&self) -> usize {
        // Acquire: pairs with the Release fetch_sub in `PinWord::release` /
        // `Pin::drop` so prior writes and reads complete before reuse.
        self.load(Ordering::Acquire)
    }
}

/// Shared pin-count gate guarding one arena against premature reuse or trim.
struct PinGate<W: PinWord>(Arc<W>);

impl<W: PinWord> PinGate<W> {
    fn new() -> Self {
        Self(Arc::new(W::new(0)))
    }

    fn is_pinned(&self) -> bool {
        self.0.load_acquire() != 0
    }
}

impl PinGate<AtomicUsize> {
    fn issue(&self) -> Pin {
        self.0.acquire();
        Pin(Arc::clone(&self.0))
    }
}

/// Lock-free RAII pin keeping an arena alive while CPU writers or readers
/// hold unsubmitted cuts from it.
pub(crate) struct Pin(Arc<AtomicUsize>);

impl Clone for Pin {
    fn clone(&self) -> Self {
        // Relaxed: the cloned `Pin` already keeps the refcount above zero.
        self.0.acquire();
        Self(Arc::clone(&self.0))
    }
}

impl Drop for Pin {
    fn drop(&mut self) {
        // Release: pairs with the Acquire load in `Arena::reusable` so all
        // CPU writes and reads under this pin happen-before reuse or drop.
        self.0.release();
    }
}

/// One upload arena in a [`RingCore`].
struct Arena<B, W: PinWord = AtomicUsize> {
    buffer: B,
    data: *mut u8,
    used: u64,
    waiting: u32,
    sent_in: u64,
    idle_since: Option<u64>,
    pins: PinGate<W>,
}

// SAFETY: `Arena::data` points to mapped upload memory owned by `Arena::buffer`
// whose suballocated slices are written only by the cutting thread and kept
// unrecycled by `waiting > 0`, `Pin`, or `sent_in > finished`.
unsafe impl<B: Send, W: PinWord + Send + Sync> Send for Arena<B, W> {}

impl<B, W: PinWord> Arena<B, W> {
    fn new(buffer: B, data: *mut u8) -> Self {
        Self {
            buffer,
            data,
            used: 0,
            waiting: 0,
            sent_in: 0,
            idle_since: None,
            pins: PinGate::new(),
        }
    }

    fn reusable(&self, finished: u64) -> bool {
        // Acquire: pairs with `Pin::drop` Release via `PinGate::is_pinned` so
        // prior writes/reads complete before resetting `used` or releasing.
        self.waiting == 0 && !self.pins.is_pinned() && self.sent_in <= finished
    }

    fn expired(&mut self, finished: u64, now: u64) -> bool {
        if self.reusable(finished) {
            let since = *self.idle_since.get_or_insert(now);
            now.saturating_sub(since) >= IDLE_MS
        } else {
            self.idle_since = None;
            false
        }
    }
}

/// Upload memory cut for one transfer from a [`RingCore`].
pub(crate) struct Cut<B> {
    /// Backing upload resource (arena or dedicated own buffer).
    pub(crate) buffer: B,
    /// Byte offset of this cut within `buffer`.
    pub(crate) offset: u64,
    /// Mapped CPU pointer at `offset`.
    pub(crate) data: *mut u8,
    /// Index of the owning arena in [`RingCore`], or `None` for an own buffer.
    pub(crate) arena: Option<usize>,
    /// RAII pin keeping the owning arena alive when `pinned == true`.
    pub(crate) pin: Option<Pin>,
}

/// Convenience alias for D3D12 [`PinnedStaging`] cuts.
pub(crate) type PinnedCut = Cut<ID3D12Resource>;

// SAFETY: `Cut::data` points within the mapped `Cut::buffer` kept alive by
// `Cut::buffer` and protected from reuse/drop by `Cut::pin` or `waiting`.
unsafe impl<B: Send> Send for Cut<B> {}

/// Upload allocation request returned when [`RingCore::cut`] must allocate
/// without holding the user's lock.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum WantKind {
    /// Request exceeds `own_limit`; allocate a dedicated buffer of `u64` bytes.
    Own(u64),
    /// Allocate a fixed-size arena, carrying requested `u64` bytes for
    /// exact-sized fallback if arena allocation fails.
    Arena(u64),
}

/// Newly created upload memory passed into [`RingCore::cut_with`].
enum MadeKind<B> {
    /// Dedicated own buffer, mapped pointer, and byte capacity.
    Own(B, *mut u8, u64),
    /// New fixed-size arena buffer and mapped base pointer.
    Arena(B, *mut u8),
}

/// Win32-free core ring managing reusable upload arenas and dedicated buffers.
struct RingCore<B> {
    arena_bytes: u64,
    own_limit: u64,
    align: u64,
    arenas: Vec<Option<Arena<B>>>,
    current: Option<usize>,
    made_arenas: u64,
    reused_arenas: u64,
    made_own: u64,
}

impl<B: Clone> RingCore<B> {
    const fn new(arena_bytes: u64, own_limit: u64, align: u64) -> Self {
        Self {
            arena_bytes,
            own_limit,
            align: if align == 0 { 1 } else { align },
            arenas: Vec::new(),
            current: None,
            made_arenas: 0,
            reused_arenas: 0,
            made_own: 0,
        }
    }

    fn arena_piece(&self, len: u64) -> Option<u64> {
        if len > self.own_limit {
            return None;
        }
        let piece = len.max(1).checked_next_multiple_of(self.align)?;
        (piece <= self.arena_bytes).then_some(piece)
    }

    fn has_room(&self, piece: u64) -> bool {
        self.current.is_some_and(|i| {
            self.arenas[i].as_ref().is_some_and(|a| {
                a.used
                    .checked_add(piece)
                    .is_some_and(|end| end <= self.arena_bytes)
            })
        })
    }

    fn cut(
        &mut self,
        len: u64,
        finished: impl FnOnce() -> u64,
        pinned: bool,
    ) -> Result<Cut<B>, WantKind> {
        let Some(piece) = self.arena_piece(len) else {
            return Err(WantKind::Own(len));
        };
        if !self.has_room(piece) {
            let finished = finished();
            let Some(i) = self
                .arenas
                .iter()
                .position(|slot| slot.as_ref().is_some_and(|a| a.reusable(finished)))
            else {
                return Err(WantKind::Arena(len));
            };
            let arena = self.arenas[i].as_mut().expect("reusable slot exists");
            arena.used = 0;
            arena.idle_since = None;
            self.current = Some(i);
            self.reused_arenas += 1;
        }
        Ok(self.cut_current(piece, pinned))
    }

    fn cut_with(
        &mut self,
        len: u64,
        made: MadeKind<B>,
        finished: impl FnOnce() -> u64,
        keep_spare: bool,
        pinned: bool,
    ) -> Result<(Cut<B>, Option<MadeKind<B>>), MadeKind<B>> {
        match made {
            MadeKind::Own(buffer, data, capacity) => {
                if capacity < len {
                    return Err(MadeKind::Own(buffer, data, capacity));
                }
                if !keep_spare
                    && len <= self.own_limit
                    && let Ok(cut) = self.cut(len, finished, pinned)
                {
                    return Ok((cut, Some(MadeKind::Own(buffer, data, capacity))));
                }
                self.made_own += 1;
                Ok((
                    Cut {
                        buffer,
                        offset: 0,
                        data,
                        arena: None,
                        pin: None,
                    },
                    None,
                ))
            }
            MadeKind::Arena(buffer, data) => {
                let Some(piece) = self.arena_piece(len) else {
                    return Err(MadeKind::Arena(buffer, data));
                };
                if !keep_spare
                    && let Ok(cut) = self.cut(len, finished, pinned)
                {
                    return Ok((cut, Some(MadeKind::Arena(buffer, data))));
                }
                let slot = Arena::new(buffer, data);
                let i = self
                    .arenas
                    .iter()
                    .position(Option::is_none)
                    .unwrap_or(self.arenas.len());
                if i == self.arenas.len() {
                    self.arenas.push(Some(slot));
                } else {
                    self.arenas[i] = Some(slot);
                }
                self.made_arenas += 1;
                if !self.has_room(piece) {
                    self.current = Some(i);
                }
                Ok((self.cut_current(piece, pinned), None))
            }
        }
    }

    fn cut_current(&mut self, piece: u64, pinned: bool) -> Cut<B> {
        let i = self.current.expect("current arena selected");
        let a = self.arenas[i].as_mut().expect("current slot present");
        let at = a.used;
        a.used += piece;
        a.idle_since = None;
        let pin = if pinned {
            Some(a.pins.issue())
        } else {
            a.waiting += 1;
            None
        };
        // SAFETY: `[at, at + piece)` lies within `a.buffer`'s mapped `arena_bytes`.
        let data = unsafe { a.data.add(at as usize) };
        Cut {
            buffer: a.buffer.clone(),
            offset: at,
            data,
            arena: Some(i),
            pin,
        }
    }

    fn taken(&mut self, arena: Option<usize>, number: u64) {
        if let Some(i) = arena
            && let Some(Some(a)) = self.arenas.get_mut(i)
        {
            a.waiting = a.waiting.saturating_sub(1);
            a.sent_in = a.sent_in.max(number);
            a.idle_since = None;
        }
    }

    fn submitted(&mut self, arena: Option<usize>, number: u64) {
        if let Some(i) = arena
            && let Some(Some(a)) = self.arenas.get_mut(i)
        {
            a.sent_in = a.sent_in.max(number);
            a.idle_since = None;
        }
    }

    fn trim(&mut self, finished: u64, now: u64) -> Vec<B> {
        let mut released = Vec::new();
        for (i, slot) in self.arenas.iter_mut().enumerate() {
            if Some(i) == self.current {
                continue;
            }
            if slot.as_mut().is_some_and(|a| a.expired(finished, now)) {
                released.push(slot.take().expect("slot checked Some").buffer);
            }
        }
        released
    }

    fn stats(&self) -> (u64, u64, u64) {
        (self.made_arenas, self.reused_arenas, self.made_own)
    }

    fn current_used_bytes(&self) -> Option<u64> {
        self.current
            .and_then(|i| self.arenas[i].as_ref().map(|a| a.used))
    }

    fn has_reusable_spare(&self, finished: u64) -> bool {
        self.arenas.iter().enumerate().any(|(i, slot)| {
            Some(i) != self.current && slot.as_ref().is_some_and(|a| a.reusable(finished))
        })
    }
}

/// Lock-free cumulative upload ring counters (`made_arenas`, `reused_arenas`,
/// `made_own`), updated only on arena transitions or dedicated own cuts.
pub(crate) struct UploadStats([AtomicU64; 3]);

impl UploadStats {
    pub(crate) const fn new() -> Self {
        Self([const { AtomicU64::new(0) }; 3])
    }

    fn add_delta(&self, before: (u64, u64, u64), after: (u64, u64, u64)) {
        if after.0 > before.0 {
            self.0[0].fetch_add(after.0 - before.0, Relaxed);
        }
        if after.1 > before.1 {
            self.0[1].fetch_add(after.1 - before.1, Relaxed);
        }
        if after.2 > before.2 {
            self.0[2].fetch_add(after.2 - before.2, Relaxed);
        }
    }

    /// Returns `(made_arenas, reused_arenas, made_own)`.
    pub(crate) fn snapshot(&self) -> (u64, u64, u64) {
        (
            self.0[0].load(Relaxed),
            self.0[1].load(Relaxed),
            self.0[2].load(Relaxed),
        )
    }
}

/// Throttled periodic report helper reading [`UploadStats`] without locking.
pub(crate) struct UploadReport {
    stats: &'static UploadStats,
    last: [AtomicU64; 3],
    next_ms: AtomicU64,
}

impl UploadReport {
    pub(crate) const fn new(stats: &'static UploadStats) -> Self {
        Self {
            stats,
            last: [const { AtomicU64::new(0) }; 3],
            next_ms: AtomicU64::new(0),
        }
    }

    /// Formats a periodic upload-arena report line at most once per `every_ms`
    /// when any counter moved since the previous report.
    pub(crate) fn take_line(&self, subject: &str, now_ms: u64, every_ms: u64) -> Option<String> {
        let snap = self.stats.snapshot();
        if snap == (0, 0, 0) {
            return None;
        }
        let next = self.next_ms.load(Relaxed);
        if now_ms < next
            || self
                .next_ms
                .compare_exchange(next, now_ms.saturating_add(every_ms), Relaxed, Relaxed)
                .is_err()
        {
            return None;
        }
        let delta = (
            snap.0.saturating_sub(self.last[0].swap(snap.0, Relaxed)),
            snap.1.saturating_sub(self.last[1].swap(snap.1, Relaxed)),
            snap.2.saturating_sub(self.last[2].swap(snap.2, Relaxed)),
        );
        (delta != (0, 0, 0)).then(|| format_upload_line(subject, delta, snap))
    }
}

fn format_upload_line(
    subject: &str,
    delta: (u64, u64, u64),
    total: (u64, u64, u64),
) -> String {
    format!(
        "{subject}: upload arenas since the last line: {} arenas made ({} total), {} reused \
         ({} total), {} dedicated own ({} total)",
        delta.0, total.0, delta.1, total.1, delta.2, total.2
    )
}

/// Upload memory cut for one upload: the CPU writes the piece, and the
/// copy of the submission that takes it reads it.
pub(crate) struct Piece {
    pub(crate) buffer: ID3D12Resource,
    /// Where the piece begins in `buffer`.
    pub(crate) offset: u64,
    /// Where the CPU writes it (`buffer`'s mapping at `offset`).
    pub(crate) data: *mut u8,
    /// The arena it was cut from; none for a buffer of its own.
    pub(crate) arena: Option<usize>,
}

impl From<Cut<ID3D12Resource>> for Piece {
    fn from(cut: Cut<ID3D12Resource>) -> Self {
        Self {
            buffer: cut.buffer,
            offset: cut.offset,
            data: cut.data,
            arena: cut.arena,
        }
    }
}

/// A lock-guarded user's arenas (`shadow`, `heapfeed`).
pub(crate) struct Staging {
    core: RingCore<ID3D12Resource>,
    heap: RingHeap,
    name: &'static str,
    made: fn(bool, u64),
}

// SAFETY: the arenas' mappings are written only by the holder of `Staging`
// behind its user lock; D3D12 objects are free-threaded.
unsafe impl Send for Staging {}

impl Staging {
    /// No arenas yet. `name`: what its arenas are called on the host;
    /// `heap`: where its memory is made; `made`: told of each upload buffer
    /// made (whether an arena, bytes).
    pub(crate) const fn new(name: &'static str, heap: RingHeap, made: fn(bool, u64)) -> Staging {
        Staging {
            core: RingCore::new(ARENA, ARENA_PIECE_MOST, 16),
            heap,
            name,
            made,
        }
    }

    /// Where the ring's memory is made.
    #[cfg(test)]
    pub(crate) fn heap(&self) -> RingHeap {
        self.heap
    }

    /// Cuts `len` bytes from an arena, or requests an allocation ([`Want`])
    /// to be made with the user's lock released and installed via
    /// [`Staging::cut_with`].
    pub(crate) fn cut(&mut self, len: u64) -> Result<Piece, Want> {
        self.core
            .cut(len, crate::host::finished, false)
            .map(Piece::from)
            .map_err(|kind| Want {
                kind,
                heap: self.heap,
                name: self.name,
                made: self.made,
            })
    }

    /// Cuts `len` bytes from `made` allocated outside the user's lock,
    /// keeping redundant arenas as warm spares.
    pub(crate) fn cut_with(&mut self, len: u64, made: Made) -> Result<Piece, Made> {
        self.core
            .cut_with(len, made.0, crate::host::finished, true, false)
            .map(|(cut, _)| Piece::from(cut))
            .map_err(Made)
    }

    /// [`Staging::cut_with`] of `made` when `Some` and large enough, else
    /// [`Staging::cut`]. Unused `made` remains in `*made` for unlocked drop.
    pub(crate) fn cut_from(&mut self, len: u64, made: &mut Option<Made>) -> Result<Piece, Want> {
        match made.take().map(|m| self.cut_with(len, m)) {
            Some(Ok(piece)) => Ok(piece),
            Some(Err(m)) => {
                *made = Some(m);
                self.cut(len)
            }
            None => self.cut(len),
        }
    }

    /// Records that a cut from `arena` was queued in submission `number`.
    pub(crate) fn taken(&mut self, arena: Option<usize>, number: u64) {
        self.core.taken(arena, number);
    }

    /// Releases spare arenas idle past [`IDLE_MS`] for unlocked drop.
    pub(crate) fn trim(&mut self, finished: u64, now: u64) -> Vec<ID3D12Resource> {
        let released = self.core.trim(finished, now);
        if !released.is_empty() {
            tracing::debug!(
                arenas = released.len(),
                name = self.name,
                "staging: trimmed idle upload arenas"
            );
        }
        released
    }
}

/// Upload memory a [`Staging::cut`] wants made.
pub(crate) struct Want {
    kind: WantKind,
    heap: RingHeap,
    name: &'static str,
    made: fn(bool, u64),
}

impl Want {
    #[cfg(test)]
    fn bytes(&self) -> u64 {
        match self.kind {
            WantKind::Own(len) => len,
            WantKind::Arena(_) => ARENA,
        }
    }

    #[cfg(test)]
    fn is_own(&self) -> bool {
        matches!(self.kind, WantKind::Own(_))
    }

    /// Makes it on the host with no lock held.
    pub(crate) fn make(self) -> Option<Made> {
        make_d3d12_upload(self.kind, ARENA, self.heap, self.name, self.made).map(Made)
    }
}

/// Upload memory made for a [`Want`], for [`Staging::cut_with`].
pub(crate) struct Made(MadeKind<ID3D12Resource>);

/// Fence- and pin-tracked upload arena ring (`pieces`, `texevents`) whose cuts
/// outlive the ring lock until submitted or dropped.
pub(crate) struct PinnedStaging {
    core: RingCore<ID3D12Resource>,
    heap: RingHeap,
    name: &'static str,
    made: fn(bool, u64),
    stats: Option<&'static UploadStats>,
}

// SAFETY: D3D12 resources are free-threaded; cuts keep arenas alive via `Pin`
// and only the cutting thread writes a cut's suballocated range.
unsafe impl Send for PinnedStaging {}

impl PinnedStaging {
    /// Creates an empty pinned upload ring with configurable arena size,
    /// own-buffer threshold, alignment, placement mode, and optional stats sink.
    pub(crate) const fn new(
        arena_bytes: u64,
        own_limit: u64,
        align: u64,
        card_mapped: bool,
        name: &'static str,
        made: fn(bool, u64),
        stats: Option<&'static UploadStats>,
    ) -> Self {
        Self {
            core: RingCore::new(arena_bytes, own_limit, align),
            heap: if card_mapped { RingHeap::CardMapped } else { RingHeap::Host },
            name,
            made,
            stats,
        }
    }

    /// Where the ring's memory is made.
    #[cfg(test)]
    pub(crate) fn heap(&self) -> RingHeap {
        self.heap
    }

    /// Cuts `len` bytes from the current or a reusable arena, returning a
    /// pinned [`PinnedCut`] or an allocation request [`PinnedWant`].
    pub(crate) fn cut(&mut self, len: u64, finished: u64) -> Result<PinnedCut, PinnedWant> {
        let before = self.core.stats();
        let res = self.core.cut(len, || finished, true);
        if let Some(stats) = self.stats {
            stats.add_delta(before, self.core.stats());
        }
        res.map_err(|kind| PinnedWant {
            kind,
            arena_bytes: self.core.arena_bytes,
            heap: self.heap,
            name: self.name,
            made: self.made,
        })
    }

    /// Completes a cut using `made` allocated outside the ring lock, returning
    /// any redundant buffer as `Some(PinnedMade)` for unlocked drop.
    pub(crate) fn cut_with(
        &mut self,
        len: u64,
        made: PinnedMade,
        finished: u64,
    ) -> Result<(PinnedCut, Option<PinnedMade>), PinnedMade> {
        let before = self.core.stats();
        let res = self.core.cut_with(len, made.0, || finished, false, true);
        if let Some(stats) = self.stats {
            stats.add_delta(before, self.core.stats());
        }
        res.map(|(cut, spare)| (cut, spare.map(PinnedMade)))
            .map_err(PinnedMade)
    }

    /// Marks `arena` as referenced by GPU submission `number`.
    /// Must be called under the ring lock before dropping the cut's [`Pin`].
    pub(crate) fn submitted(&mut self, arena: Option<usize>, number: u64) {
        self.core.submitted(arena, number);
    }

    /// Releases spare arenas unpinned and GPU-finished for at least [`IDLE_MS`].
    pub(crate) fn trim(&mut self, finished: u64, now: u64) -> Vec<ID3D12Resource> {
        self.core.trim(finished, now)
    }

    /// Returns `(made_arenas, reused_arenas, made_own)`.
    pub(crate) fn stats(&self) -> (u64, u64, u64) {
        self.core.stats()
    }

    /// Bytes currently consumed in the active arena, if any.
    pub(crate) fn current_used_bytes(&self) -> Option<u64> {
        self.core.current_used_bytes()
    }

    /// Whether another arena slot besides the active one is unpinned and GPU-finished.
    pub(crate) fn has_reusable_spare(&self, finished: u64) -> bool {
        self.core.has_reusable_spare(finished)
    }
}

/// Upload memory a [`PinnedStaging::cut`] wants made unlocked.
pub(crate) struct PinnedWant {
    kind: WantKind,
    arena_bytes: u64,
    heap: RingHeap,
    name: &'static str,
    made: fn(bool, u64),
}

impl PinnedWant {
    /// Whether this request asks for a fixed-size arena rather than a dedicated own buffer.
    pub(crate) fn is_arena(&self) -> bool {
        matches!(self.kind, WantKind::Arena(_))
    }

    /// Allocates the requested upload memory without holding any ring lock.
    pub(crate) fn make(self) -> Option<PinnedMade> {
        make_d3d12_upload(
            self.kind,
            self.arena_bytes,
            self.heap,
            self.name,
            self.made,
        )
        .map(PinnedMade)
    }
}

/// Newly created upload memory passed into [`PinnedStaging::cut_with`].
pub(crate) struct PinnedMade(MadeKind<ID3D12Resource>);

#[cfg(test)]
impl PinnedMade {
    /// `buffer` as an arena over the bytes at `data`, which must hold an
    /// arena of the ring it goes to for as long as the ring cuts from it.
    pub(crate) fn test_arena(buffer: ID3D12Resource, data: *mut u8) -> Self {
        Self(MadeKind::Arena(buffer, data))
    }
}

impl PinnedMade {
    /// Whether this allocation is a fixed-size arena (rather than an exact-sized own fallback).
    pub(crate) fn is_arena(&self) -> bool {
        matches!(self.0, MadeKind::Arena(..))
    }
}

/// Allocates a fixed-size host `UPLOAD` arena off-lock for background ahead-of-time
/// pre-creation (`crate::ahead`), returning `None` on failure without falling back
/// to an exact-sized own buffer.
pub(crate) fn make_ahead_pinned_arena(arena_bytes: u64, name: &'static str) -> Option<PinnedMade> {
    let host = crate::host::host_if_initialized()?;
    let (buffer, data) = host.upload_buffer(crate::hostmem::Pool::Upload, arena_bytes)?;
    crate::host::name(&buffer, || name.into());
    Some(PinnedMade(MadeKind::Arena(buffer, data)))
}

/// Where a card-mapped-capable upload allocation was placed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(usize)]
enum Placement {
    CardMapped = 0,
    UploadFallback = 1,
    UploadOverBudget = 2,
}

#[repr(align(64))]
struct PaddedCounter(AtomicU64);

static PLACEMENTS: [PaddedCounter; 3] = [const { PaddedCounter(AtomicU64::new(0)) }; 3];
static PLACEMENT_LOGGED: [AtomicBool; 3] = [const { AtomicBool::new(false) }; 3];

fn record_placement(counts: &[PaddedCounter; 3], placement: Placement) {
    counts[placement as usize].0.fetch_add(1, Relaxed);
}

fn should_log_once(flags: &[AtomicBool; 3], placement: Placement) -> bool {
    let flag = &flags[placement as usize];
    !flag.load(Relaxed) && !flag.swap(true, Relaxed)
}

fn log_placement_once(placement: Placement, bytes: u64) {
    if !should_log_once(&PLACEMENT_LOGGED, placement) {
        return;
    }
    match placement {
        Placement::CardMapped => {
            tracing::info!(
                bytes,
                "staging: upload arenas placed in card-mapped memory (said once)"
            );
        }
        Placement::UploadFallback => {
            tracing::info!(
                bytes,
                "staging: card-mapped upload allocation unavailable; fell back to \
                 host UPLOAD memory (said once)"
            );
        }
        Placement::UploadOverBudget => {
            tracing::info!(
                bytes,
                "staging: local card memory near budget; routing upload allocation \
                 to host UPLOAD memory (said once)"
            );
        }
    }
}

fn drain_placements(counts: &[PaddedCounter; 3]) -> [u64; 3] {
    [
        counts[Placement::CardMapped as usize].0.swap(0, Relaxed),
        counts[Placement::UploadFallback as usize].0.swap(0, Relaxed),
        counts[Placement::UploadOverBudget as usize].0.swap(0, Relaxed),
    ]
}

/// Drains per-placement staging allocation counters since the last report:
/// `[card_mapped, upload_fallback, upload_over_budget]`.
pub(crate) fn take_placement_counts() -> [u64; 3] {
    drain_placements(&PLACEMENTS)
}

/// Allocates CPU-written (write-combined), GPU-read staging memory for a ring
/// that asks for the card's memory on this host ([`RingHeap::card_mapped`]).
///
/// While local card memory stays within the placeable budget
/// (`reserve_budget()` returns `Some(token)`), prefers a card-mapped buffer
/// (`D3D12_HEAP_TYPE_GPU_UPLOAD` / ReBAR or NVAPI CVV). If card-mapped
/// allocation returns `None`, `release_budget(token)` refunds the unused
/// reservation before falling back to a standard `UPLOAD` buffer.
fn allocate_staging<T, R>(
    reserve_budget: impl FnOnce() -> Option<R>,
    release_budget: impl FnOnce(R),
    try_card: impl FnOnce() -> Option<T>,
    try_upload: impl FnOnce() -> Option<T>,
) -> Option<(T, Placement)> {
    struct ReleaseOnDrop<R, F: FnOnce(R)> {
        state: Option<(R, F)>,
    }

    impl<R, F: FnOnce(R)> Drop for ReleaseOnDrop<R, F> {
        fn drop(&mut self) {
            if let Some((reservation, release)) = self.state.take() {
                release(reservation);
            }
        }
    }

    if let Some(reservation) = reserve_budget() {
        let mut guard = ReleaseOnDrop {
            state: Some((reservation, release_budget)),
        };
        if let Some(buf) = try_card() {
            guard.state = None;
            Some((buf, Placement::CardMapped))
        } else {
            drop(guard);
            try_upload().map(|buf| (buf, Placement::UploadFallback))
        }
    } else {
        try_upload().map(|buf| (buf, Placement::UploadOverBudget))
    }
}

/// Pure allocation strategy: allocates a dedicated `Own` buffer when
/// `want_own` is true, or attempts an `arena_bytes` arena and falls back to an
/// exact-sized `len.max(1)` `Own` buffer if arena allocation fails.
fn make_upload_with<B>(
    want_own: bool,
    len: u64,
    arena_bytes: u64,
    alloc_arena: impl FnOnce(u64) -> Option<(B, *mut u8)>,
    alloc_own: impl FnOnce(u64) -> Option<(B, *mut u8)>,
) -> Option<MadeKind<B>> {
    let own_bytes = len.max(1);
    if want_own {
        let (buffer, data) = alloc_own(own_bytes)?;
        return Some(MadeKind::Own(buffer, data, own_bytes));
    }
    if let Some((buffer, data)) = alloc_arena(arena_bytes) {
        return Some(MadeKind::Arena(buffer, data));
    }
    let (buffer, data) = alloc_own(own_bytes)?;
    Some(MadeKind::Own(buffer, data, own_bytes))
}

/// Shared D3D12 allocation helper used by both [`Staging`] and [`PinnedStaging`].
fn make_d3d12_upload(
    want: WantKind,
    arena_bytes: u64,
    heap: RingHeap,
    name: &'static str,
    made: fn(bool, u64),
) -> Option<MadeKind<ID3D12Resource>> {
    let host = host()?;
    let card_mapped = heap.card_mapped(crate::host::on_wine());
    let alloc = |bytes: u64| -> Option<(ID3D12Resource, *mut u8)> {
        if card_mapped {
            let slot = std::cell::RefCell::new(None);
            let ((buffer, data), placement) = allocate_staging(
                || {
                    let res = crate::cardmem::reserve_committed_card(bytes)?;
                    *slot.borrow_mut() = Some(res);
                    Some(())
                },
                |()| {
                    slot.borrow_mut().take();
                },
                || {
                    let res = slot.borrow_mut().take()?;
                    host.card_mapped_buffer_with_reservation(crate::hostmem::Pool::Upload, bytes, res)
                },
                || host.upload_buffer(crate::hostmem::Pool::Upload, bytes),
            )?;
            record_placement(&PLACEMENTS, placement);
            log_placement_once(placement, bytes);
            Some((buffer, data))
        } else {
            // `texevents` needs the PC's memory: `mips::level_image`
            // (`Got::Upload`) reads its cuts back on the CPU
            // (`tight_upload`), and such a read of the card's memory stalls
            // over the bus.
            host.upload_buffer(crate::hostmem::Pool::Upload, bytes)
        }
    };
    let (want_own, len) = match want {
        WantKind::Own(len) => (true, len),
        WantKind::Arena(len) => (false, len),
    };
    let out = make_upload_with(want_own, len, arena_bytes, alloc, alloc)?;
    match &out {
        MadeKind::Arena(buffer, _) => {
            crate::host::name(buffer, || name.into());
            made(true, arena_bytes);
        }
        MadeKind::Own(_, _, bytes) => {
            made(false, *bytes);
        }
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    const TEST_ARENA: u64 = 1024;
    const TEST_OWN: u64 = 256;

    impl PinWord for loom::sync::atomic::AtomicUsize {
        fn new(value: usize) -> Self {
            Self::new(value)
        }

        fn acquire(&self) {
            self.fetch_add(1, loom::sync::atomic::Ordering::Relaxed);
        }

        fn release(&self) {
            self.fetch_sub(1, loom::sync::atomic::Ordering::Release);
        }

        fn load_acquire(&self) -> usize {
            self.load(loom::sync::atomic::Ordering::Acquire)
        }
    }

    struct LoomPin<W: PinWord>(Arc<W>);

    impl<W: PinWord> Clone for LoomPin<W> {
        fn clone(&self) -> Self {
            self.0.acquire();
            Self(Arc::clone(&self.0))
        }
    }

    impl<W: PinWord> Drop for LoomPin<W> {
        fn drop(&mut self) {
            self.0.release();
        }
    }

    impl<W: PinWord> PinGate<W> {
        fn issue_test(&self) -> LoomPin<W> {
            self.0.acquire();
            LoomPin(Arc::clone(&self.0))
        }
    }

    fn make_ring(align: u64) -> RingCore<u64> {
        RingCore::new(TEST_ARENA, TEST_OWN, align)
    }

    fn arena(id: u64, backing: &mut [u8]) -> MadeKind<u64> {
        MadeKind::Arena(id, backing.as_mut_ptr())
    }

    #[test]
    fn a_spare_waits_for_every_piece_and_its_last_submission() {
        let mut slot = Arena::<u64>::new(1, std::ptr::null_mut());
        slot.waiting = 1;
        slot.sent_in = 12;
        assert!(!slot.expired(12, 0));
        assert!(!slot.expired(12, IDLE_MS));
        slot.waiting = 0;
        slot.sent_in = 14;
        assert!(!slot.expired(13, 2 * IDLE_MS));
        let idle_since = 3 * IDLE_MS;
        assert!(!slot.expired(14, idle_since));
        assert!(!slot.expired(14, idle_since + IDLE_MS - 1));
        assert!(slot.expired(14, idle_since + IDLE_MS));
    }

    #[test]
    fn allocate_staging_prefers_card_mapped_within_budget_and_falls_back_to_upload() {
        let mut fallback_called = false;
        let mut released = None;
        let got = allocate_staging(
            || Some(42u32),
            |token| released = Some(token),
            || Some("card_mapped"),
            || {
                fallback_called = true;
                Some("upload")
            },
        );
        assert_eq!(got, Some(("card_mapped", Placement::CardMapped)));
        assert!(
            !fallback_called,
            "fallback must not run when card-mapped allocation succeeds"
        );
        assert_eq!(
            released, None,
            "successful card-mapped allocation must keep its budget reservation"
        );

        let mut released = None;
        let got = allocate_staging(
            || Some(7u32),
            |token| released = Some(token),
            || None,
            || Some("upload"),
        );
        assert_eq!(got, Some(("upload", Placement::UploadFallback)));
        assert_eq!(
            released,
            Some(7),
            "card-mapped fallback must release its budget reservation"
        );

        let mut released = None;
        let got: Option<(&str, Placement)> = allocate_staging(
            || Some(9u32),
            |token| released = Some(token),
            || None,
            || None,
        );
        assert_eq!(got, None);
        assert_eq!(
            released,
            Some(9),
            "oom after card-mapped failure must still release its reservation"
        );

        let mut card_called = false;
        let mut released_over = false;
        let got = allocate_staging(
            || None::<u32>,
            |_| released_over = true,
            || {
                card_called = true;
                Some("card_mapped")
            },
            || Some("upload"),
        );
        assert_eq!(got, Some(("upload", Placement::UploadOverBudget)));
        assert!(
            !card_called,
            "over-budget path must not try card-mapped allocation"
        );
        assert!(
            !released_over,
            "skipped card-mapped path holds no reservation to release"
        );
    }

    #[test]
    fn allocate_staging_releases_reservation_on_try_card_panic_unwind() {
        let mut released = None;
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _ = allocate_staging(
                || Some(55u32),
                |token| released = Some(token),
                || -> Option<&str> { panic!("simulated panic in card allocation") },
                || Some("upload"),
            );
        }));
        assert!(result.is_err());
        assert_eq!(released, Some(55));
    }

    #[test]
    fn staging_cut_requests_16mib_arenas_and_4mib_piece_threshold() {
        assert_eq!(ARENA, 16 << 20);
        assert_eq!(ARENA_PIECE_MOST, 4 << 20);
        let mut staging = Staging::new("test upload", RingHeap::Host, |_, _| {});

        let Err(arena_edge) = staging.cut(ARENA_PIECE_MOST) else {
            panic!("empty staging must request an arena at ARENA_PIECE_MOST");
        };
        assert!(!arena_edge.is_own(), "4 MiB must fit inside an arena");
        assert_eq!(arena_edge.bytes(), ARENA);

        let Err(own_edge) = staging.cut(ARENA_PIECE_MOST + 1) else {
            panic!("staging must request its own buffer above ARENA_PIECE_MOST");
        };
        assert!(own_edge.is_own(), "4 MiB + 1 must allocate its own buffer");
        assert_eq!(own_edge.bytes(), ARENA_PIECE_MOST + 1);
    }

    #[test]
    fn a_ring_heap_is_the_cards_by_kind_and_host() {
        // (kind, on Windows, under Wine)
        for (heap, windows, wine) in [
            (RingHeap::Host, false, false),
            (RingHeap::CardMapped, true, true),
            (RingHeap::CardMappedOnWine, false, true),
        ] {
            assert_eq!(heap.card_mapped(false), windows, "{heap:?} on Windows");
            assert_eq!(heap.card_mapped(true), wine, "{heap:?} under Wine");
        }
    }

    #[test]
    fn a_rings_heap_reaches_the_memory_it_wants() {
        for heap in [RingHeap::Host, RingHeap::CardMapped, RingHeap::CardMappedOnWine] {
            let mut staging = Staging::new("test upload", heap, |_, _| {});
            for len in [1, ARENA_PIECE_MOST + 1] {
                let Err(want) = staging.cut(len) else {
                    panic!("empty staging must ask for memory");
                };
                assert_eq!(want.heap, heap, "{len} bytes");
            }
        }
        for (card_mapped, heap) in [(false, RingHeap::Host), (true, RingHeap::CardMapped)] {
            let mut ring = PinnedStaging::new(
                TEST_ARENA,
                TEST_OWN,
                16,
                card_mapped,
                "test upload",
                |_, _| {},
                None,
            );
            for len in [1, TEST_OWN + 1] {
                let Err(want) = ring.cut(len, 0) else {
                    panic!("an empty ring must ask for memory");
                };
                assert_eq!(want.heap, heap, "{len} bytes");
            }
        }
    }

    #[test]
    fn record_placement_counts_and_drains_each_variant() {
        assert!(std::mem::align_of::<PaddedCounter>() >= 64);
        assert!(std::mem::size_of::<PaddedCounter>() >= 64);
        let counts: [PaddedCounter; 3] = [const { PaddedCounter(AtomicU64::new(0)) }; 3];
        record_placement(&counts, Placement::CardMapped);
        record_placement(&counts, Placement::CardMapped);
        record_placement(&counts, Placement::UploadFallback);
        record_placement(&counts, Placement::UploadOverBudget);
        assert_eq!(counts[Placement::CardMapped as usize].0.load(Relaxed), 2);
        assert_eq!(
            counts[Placement::UploadFallback as usize].0.load(Relaxed),
            1
        );
        assert_eq!(
            counts[Placement::UploadOverBudget as usize].0.load(Relaxed),
            1
        );
        assert_eq!(drain_placements(&counts), [2, 1, 1]);
        assert_eq!(drain_placements(&counts), [0, 0, 0]);
    }

    #[test]
    fn should_log_once_stays_latched_after_drain() {
        let counts: [PaddedCounter; 3] = [const { PaddedCounter(AtomicU64::new(0)) }; 3];
        let logged: [AtomicBool; 3] = [const { AtomicBool::new(false) }; 3];

        record_placement(&counts, Placement::CardMapped);
        assert!(should_log_once(&logged, Placement::CardMapped));
        assert!(!should_log_once(&logged, Placement::CardMapped));
        assert_eq!(drain_placements(&counts), [1, 0, 0]);

        record_placement(&counts, Placement::CardMapped);
        assert!(!should_log_once(&logged, Placement::CardMapped));
        assert!(should_log_once(&logged, Placement::UploadFallback));
        assert!(!should_log_once(&logged, Placement::UploadFallback));
        assert!(should_log_once(&logged, Placement::UploadOverBudget));
    }

    #[test]
    fn suballocates_with_exact_16_and_512_byte_alignments() {
        let mut mem16 = vec![0u8; TEST_ARENA as usize];
        let mut r16 = make_ring(16);
        assert_eq!(r16.cut(1, || 0, true).err(), Some(WantKind::Arena(1)));
        let (c0, spare) = r16
            .cut_with(1, arena(1, &mut mem16), || 0, false, true)
            .ok()
            .unwrap();
        assert!(spare.is_none());
        assert_eq!(c0.offset, 0);
        let c1 = r16.cut(17, || 0, true).ok().unwrap();
        assert_eq!(c1.offset, 16);
        // Zero-length clamps to minimum alignment block (never zero-stride aliasing).
        let c2 = r16.cut(0, || 0, true).ok().unwrap();
        assert_eq!(c2.offset, 48);

        let mut mem512 = vec![0u8; TEST_ARENA as usize];
        let mut r512 = make_ring(512);
        let (p0, _) = r512
            .cut_with(100, arena(10, &mut mem512), || 0, false, true)
            .ok()
            .unwrap();
        let p1 = r512.cut(100, || 0, true).ok().unwrap();
        assert_eq!(p0.offset, 0);
        assert_eq!(p1.offset, 512);
        assert_eq!(r512.cut(100, || 0, true).err(), Some(WantKind::Arena(100)));
    }

    #[test]
    fn reuses_arena_only_after_submitted_finished_and_all_pins_dropped() {
        let mut m1 = vec![0u8; TEST_ARENA as usize];
        let mut m2 = vec![0u8; TEST_ARENA as usize];
        let mut r = make_ring(512);
        let (c0, _) = r
            .cut_with(256, arena(1, &mut m1), || 0, false, true)
            .ok()
            .unwrap();
        let c1 = r.cut(256, || 0, true).ok().unwrap();
        assert_eq!(r.cut(256, || 0, true).err(), Some(WantKind::Arena(256)));

        let extra_pin = c1.pin.clone();
        r.submitted(c0.arena, 5);
        r.submitted(c1.arena, 5);
        drop(c0);
        drop(c1);

        // Even once GPU submission 5 finished, extra_pin blocks reuse.
        assert_eq!(r.cut(256, || 5, true).err(), Some(WantKind::Arena(256)));
        drop(extra_pin);
        assert_eq!(r.cut(256, || 4, true).err(), Some(WantKind::Arena(256)));
        let (c2, _) = r
            .cut_with(256, arena(2, &mut m2), || 4, false, true)
            .ok()
            .unwrap();
        let c3 = r.cut(256, || 4, true).ok().unwrap();
        assert_eq!(c2.buffer, 2);
        r.submitted(c2.arena, 6);
        r.submitted(c3.arena, 6);
        drop((c2, c3));

        let recycled = r.cut(256, || 5, true).ok().unwrap();
        assert_eq!(recycled.buffer, 1);
        assert_eq!(recycled.offset, 0);
        assert_eq!(r.stats(), (2, 1, 0));
    }

    #[test]
    fn dropping_pin_without_submit_unblocks_arena_reuse() {
        let mut mem = vec![0u8; TEST_ARENA as usize];
        let mut r = make_ring(512);
        let c0 = r
            .cut_with(256, arena(1, &mut mem), || 0, false, true)
            .ok()
            .unwrap()
            .0;
        let c1 = r.cut(256, || 0, true).ok().unwrap();
        drop((c0, c1));
        let next = r.cut(256, || 0, true).ok().unwrap();
        assert_eq!(next.buffer, 1);
        assert_eq!(next.offset, 0);
        assert_eq!(r.stats(), (1, 1, 0));
    }

    #[test]
    fn concurrent_cut_with_returns_redundant_arena_as_spare() {
        let mut m1 = vec![0u8; TEST_ARENA as usize];
        let mut m2 = vec![0u8; TEST_ARENA as usize];
        let mut r = make_ring(512);
        let _c0 = r
            .cut_with(256, arena(1, &mut m1), || 0, false, true)
            .ok()
            .unwrap()
            .0;
        let (c1, spare) = r
            .cut_with(256, arena(2, &mut m2), || 0, false, true)
            .ok()
            .unwrap();
        assert_eq!(c1.buffer, 1);
        assert!(matches!(spare, Some(MadeKind::Arena(2, _))));
        assert_eq!(r.stats(), (1, 0, 0));
    }

    #[test]
    fn oversized_requests_bypass_arenas_and_validate_capacity() {
        let mut own = vec![0u8; 512];
        let mut m1 = vec![0u8; TEST_ARENA as usize];
        let mut r = make_ring(16);
        assert_eq!(
            r.cut(TEST_OWN + 1, || 0, true).err(),
            Some(WantKind::Own(TEST_OWN + 1))
        );
        assert!(
            r.cut_with(TEST_OWN + 1, arena(1, &mut m1), || 0, false, true)
                .is_err()
        );
        assert!(
            r.cut_with(
                TEST_OWN + 2,
                MadeKind::Own(99, own.as_mut_ptr(), TEST_OWN + 1),
                || 0,
                false,
                true,
            )
            .is_err()
        );
        let (cut, spare) = r
            .cut_with(
                TEST_OWN + 1,
                MadeKind::Own(99, own.as_mut_ptr(), TEST_OWN + 1),
                || 0,
                false,
                true,
            )
            .ok()
            .unwrap();
        assert!(spare.is_none());
        assert_eq!((cut.buffer, cut.offset, cut.arena), (99, 0, None));
        assert!(cut.pin.is_none());
        assert_eq!(r.stats(), (0, 0, 1));
    }

    #[test]
    fn arena_fallback_to_exact_sized_own_when_arena_allocation_fails() {
        let mut own = vec![0u8; 256];
        let mut r = make_ring(16);
        assert_eq!(r.cut(256, || 0, true).err(), Some(WantKind::Arena(256)));

        let mut arena_asked = None;
        let mut own_asked = None;
        let made = make_upload_with(
            false,
            256,
            TEST_ARENA,
            |bytes| {
                arena_asked = Some(bytes);
                None
            },
            |bytes| {
                own_asked = Some(bytes);
                Some((77u64, own.as_mut_ptr()))
            },
        );
        assert_eq!(arena_asked, Some(TEST_ARENA));
        assert_eq!(own_asked, Some(256));
        let Some(made @ MadeKind::Own(77, _, 256)) = made else {
            panic!("failed arena allocation must fall back to exact-sized 256-byte Own");
        };

        let (cut, spare) = r.cut_with(256, made, || 0, false, true).ok().unwrap();
        assert!(spare.is_none());
        assert_eq!((cut.buffer, cut.offset, cut.arena), (77, 0, None));
        assert!(cut.pin.is_none());
        assert_eq!(r.stats(), (0, 0, 1));

        // If another thread installed/freed an arena meanwhile, `cut_with`
        // prefers the arena and returns the fallback `Own` as spare to drop.
        let mut arena_mem = vec![0u8; TEST_ARENA as usize];
        let _active = r
            .cut_with(256, arena(1, &mut arena_mem), || 0, false, true)
            .ok()
            .unwrap();
        let redundant = MadeKind::Own(88u64, own.as_mut_ptr(), 256);
        let (reused_cut, spare_own) = r
            .cut_with(256, redundant, || 0, false, true)
            .ok()
            .unwrap();
        assert_eq!(reused_cut.buffer, 1);
        assert!(matches!(spare_own, Some(MadeKind::Own(88, _, 256))));
        assert_eq!(r.stats(), (1, 0, 1));
    }

    #[test]
    fn arena_fallback_own_covers_padded_detile_slice_for_short_last_row() {
        use larp_formats::texture::{Desc, Dimension, Layout, Swizzle};
        use windows::Win32::Graphics::Direct3D12::{
            D3D12_PLACED_SUBRESOURCE_FOOTPRINT, D3D12_SUBRESOURCE_FOOTPRINT,
        };

        const ARENA_BYTES: u64 = 64 << 10;
        const OWN_LIMIT: u64 = 16 << 10;

        for (id, width, height, footprints_bytes, expected_bytes) in [
            (101u64, 1u32, 1u32, 4u64, 256u64),
            (102u64, 32u32, 32u32, 8_064u64, 8_192u64),
        ] {
            let layout = Layout::new(&Desc {
                dimension: Dimension::Tex2d,
                width,
                height,
                depth: 1,
                mips: 1,
                element_bytes: 4,
                block: 1,
                samples: 1,
                swizzle: Swizzle::LINEAR,
            })
            .expect("valid linear layout");
            let tiled = vec![0x3Cu8; layout.size as usize];
            let part = crate::texture::Part {
                mip: 0,
                slice: 0,
                footprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                    Offset: 0,
                    Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                        RowPitch: 256,
                        Depth: 1,
                        ..Default::default()
                    },
                },
                rows: height,
            };
            let padded = crate::texture::part_slice_bytes(&part.footprint, part.rows)
                .expect("padded slice");
            let upload_bytes = crate::texture::detile_upload_bytes(
                footprints_bytes,
                std::slice::from_ref(&part),
            )
            .expect("upload bytes");
            assert_eq!((padded, upload_bytes), (expected_bytes, expected_bytes));

            let mut r = RingCore::<u64>::new(ARENA_BYTES, OWN_LIMIT, 512);
            assert_eq!(
                r.cut(upload_bytes, || 0, true).err(),
                Some(WantKind::Arena(upload_bytes))
            );

            let mut own_buf = Vec::new();
            let mut arena_asked = None;
            let mut own_asked = None;
            let made = make_upload_with(
                false,
                upload_bytes,
                ARENA_BYTES,
                |bytes| {
                    arena_asked = Some(bytes);
                    None
                },
                |bytes| {
                    own_asked = Some(bytes);
                    own_buf = vec![0u8; bytes as usize];
                    Some((id, own_buf.as_mut_ptr()))
                },
            )
            .expect("falls back to Own when arena allocation fails");
            assert_eq!(arena_asked, Some(ARENA_BYTES));
            assert_eq!(own_asked, Some(upload_bytes));
            assert!(own_buf.len() as u64 >= padded);

            let (cut, spare) = r.cut_with(upload_bytes, made, || 0, false, true).ok().unwrap();
            assert!(spare.is_none());
            assert_eq!((cut.buffer, cut.offset, cut.arena), (id, 0, None));
            assert!(crate::texture::detile_into(&layout, &tiled, cut.data, &[part]));
            let row_bytes = width as usize * 4;
            for row in 0..height as usize {
                let start = row * 256;
                assert!(own_buf[start..start + row_bytes].iter().all(|&b| b == 0x3C));
            }
        }
    }

    #[test]
    fn trim_keeps_current_and_releases_expired_idle_spares_and_reuses_slots() {
        let mut m1 = vec![0u8; TEST_ARENA as usize];
        let mut m2 = vec![0u8; TEST_ARENA as usize];
        let mut m3 = vec![0u8; TEST_ARENA as usize];
        let mut m4 = vec![0u8; TEST_ARENA as usize];
        let mut r = make_ring(512);

        let c0 = r
            .cut_with(256, arena(1, &mut m1), || 0, false, true)
            .ok()
            .unwrap()
            .0;
        let c1 = r.cut(256, || 0, true).ok().unwrap();
        r.submitted(c0.arena, 10);
        r.submitted(c1.arena, 10);
        drop((c0, c1));

        let c2 = r
            .cut_with(256, arena(2, &mut m2), || 9, false, true)
            .ok()
            .unwrap()
            .0;
        let c3 = r.cut(256, || 9, true).ok().unwrap();
        r.submitted(c2.arena, 11);
        r.submitted(c3.arena, 11);
        drop((c2, c3));

        assert!(r.trim(9, 1_000).is_empty());
        assert!(r.trim(10, 2_000).is_empty());
        assert!(r.trim(10, 2_000 + IDLE_MS - 1).is_empty());
        assert_eq!(r.trim(10, 2_000 + IDLE_MS), vec![1]);

        assert!(r.trim(11, 2_000 + IDLE_MS * 3).is_empty());

        let c4 = r
            .cut_with(256, arena(3, &mut m3), || 10, false, true)
            .ok()
            .unwrap()
            .0;
        assert_eq!(c4.arena, Some(0));
        let c5 = r.cut(256, || 10, true).ok().unwrap();
        let _c6 = r
            .cut_with(256, arena(4, &mut m4), || 10, false, true)
            .ok()
            .unwrap()
            .0;
        r.submitted(c5.arena, 12);
        drop(c5);
        assert!(r.trim(12, 50_000).is_empty());
        drop(c4);
        let t_unpinned = 50_000 + IDLE_MS - 1;
        assert!(r.trim(12, t_unpinned).is_empty());
        assert_eq!(r.trim(12, 50_000 + IDLE_MS), vec![2]);
        assert!(r.trim(12, t_unpinned + IDLE_MS - 1).is_empty());
        assert_eq!(r.trim(12, t_unpinned + IDLE_MS), vec![3]);
    }

    #[test]
    fn reusing_idling_spare_clears_stale_idle_timestamp() {
        let mut m1 = vec![0u8; TEST_ARENA as usize];
        let mut m2 = vec![0u8; TEST_ARENA as usize];
        let mut m3 = vec![0u8; TEST_ARENA as usize];
        let mut r = make_ring(512);

        let c0 = r
            .cut_with(256, arena(1, &mut m1), || 0, false, true)
            .ok()
            .unwrap()
            .0;
        let c1 = r.cut(256, || 0, true).ok().unwrap();
        r.submitted(c0.arena, 1);
        r.submitted(c1.arena, 1);
        drop((c0, c1));

        let c2 = r
            .cut_with(256, arena(2, &mut m2), || 0, false, true)
            .ok()
            .unwrap()
            .0;
        let c3 = r.cut(256, || 0, true).ok().unwrap();
        r.submitted(c2.arena, 4);
        r.submitted(c3.arena, 4);
        drop((c2, c3));

        assert!(r.trim(1, 1_000).is_empty());
        let r0 = r.cut(256, || 1, true).ok().unwrap();
        assert_eq!(r0.buffer, 1);
        let r1 = r.cut(256, || 1, true).ok().unwrap();
        r.submitted(r0.arena, 3);
        r.submitted(r1.arena, 3);
        drop((r0, r1));
        let _c4 = r
            .cut_with(256, arena(3, &mut m3), || 2, false, true)
            .ok()
            .unwrap()
            .0;

        assert!(r.trim(3, 1_000 + IDLE_MS).is_empty());
        assert!(r.trim(3, 1_000 + IDLE_MS * 2 - 1).is_empty());
        assert_eq!(r.trim(3, 1_000 + IDLE_MS * 2), vec![1]);
    }

    #[test]
    fn cross_thread_pin_blocks_reuse_and_trim_until_reader_drops_pin() {
        use std::sync::mpsc;
        use std::time::Duration;

        struct NotifyOnDrop(Option<mpsc::Sender<()>>);
        impl NotifyOnDrop {
            fn send(&mut self) {
                if let Some(tx) = self.0.take() {
                    tx.send(()).expect("worker awaits release signal");
                }
            }
        }
        impl Drop for NotifyOnDrop {
            fn drop(&mut self) {
                if let Some(tx) = self.0.take() {
                    let _ = tx.send(());
                }
            }
        }

        let mut backing = vec![0u8; TEST_ARENA as usize];
        let mut r = make_ring(512);
        let c0 = r
            .cut_with(256, arena(1, &mut backing), || 0, false, true)
            .ok()
            .unwrap()
            .0;
        let c1 = r.cut(256, || 0, true).ok().unwrap();
        // SAFETY: c0 owns [0, 256) inside `backing`.
        unsafe {
            std::ptr::write_bytes(c0.data, 0x5A, 256);
        }
        let reader_pin = c0.pin.clone().expect("arena cut carries pin");
        let ptr_val = c0.data as usize;
        r.submitted(c0.arena, 7);
        r.submitted(c1.arena, 7);
        drop((c0, c1));

        let (tx, rx) = mpsc::channel();
        let (done_tx, done_rx) = mpsc::channel();
        let wait = Duration::from_secs(5);
        std::thread::scope(|s| {
            let mut notify = NotifyOnDrop(Some(done_tx));
            s.spawn(move || {
                // SAFETY: `reader_pin` keeps `backing` unrecycled while reading.
                let slice = unsafe { std::slice::from_raw_parts(ptr_val as *const u8, 256) };
                assert!(slice.iter().all(|&b| b == 0x5A));
                tx.send(()).expect("main awaits worker read");
                assert_eq!(done_rx.recv_timeout(wait), Ok(()));
                drop(reader_pin);
            });
            assert_eq!(rx.recv_timeout(wait), Ok(()));
            assert_eq!(r.cut(256, || 7, true).err(), Some(WantKind::Arena(256)));
            assert!(r.trim(7, 100_000).is_empty());
            notify.send();
        });

        let reused = r.cut(256, || 7, true).ok().unwrap();
        assert_eq!((reused.buffer, reused.offset), (1, 0));
    }

    #[test]
    fn pin_release_acquire_protocol_under_loom() {
        loom::model(|| {
            use loom::cell::UnsafeCell;
            use loom::sync::{Arc as LoomArc, Mutex as LoomMutex};
            use loom::thread;

            let mut slot_arena = Arena::<(), loom::sync::atomic::AtomicUsize>::new(
                (),
                std::ptr::null_mut(),
            );
            let writer_pin = slot_arena.pins.issue_test();
            let reader_pin = writer_pin.clone();
            let payload = LoomArc::new(UnsafeCell::new(0u64));
            // SAFETY: sole access before spawning worker threads.
            payload.with_mut(|p| unsafe { *p = 0xDEAD_BEEF });
            slot_arena.sent_in = 0;

            let arena = LoomArc::new(LoomMutex::new(slot_arena));

            let writer_arena = LoomArc::clone(&arena);
            let writer = thread::spawn(move || {
                {
                    let mut g = writer_arena.lock().expect("writer mutex");
                    g.sent_in = 1;
                }
                drop(writer_pin);
            });

            let reader_payload = LoomArc::clone(&payload);
            let reader = thread::spawn(move || {
                // Non-atomic read under `reader_pin` without locking `arena`.
                let val = reader_payload.with(|p| unsafe { *p });
                assert_eq!(val, 0xDEAD_BEEF);
                drop(reader_pin);
            });

            let recycler_arena = LoomArc::clone(&arena);
            let recycler_payload = LoomArc::clone(&payload);
            let recycler = thread::spawn(move || {
                let g = recycler_arena.lock().expect("recycler mutex");
                if g.reusable(1) {
                    // SAFETY: `reusable(1)` observed `pins == 0` via Acquire.
                    recycler_payload.with_mut(|p| unsafe { *p = 0xCAFE_BABE });
                    true
                } else {
                    false
                }
            });

            writer.join().expect("writer");
            reader.join().expect("reader");
            let recycled = recycler.join().expect("recycler");

            let g = arena.lock().expect("final check");
            assert!(g.reusable(1));
            let final_val = payload.with(|p| unsafe { *p });
            if recycled {
                assert_eq!(final_val, 0xCAFE_BABE);
            } else {
                assert_eq!(final_val, 0xDEAD_BEEF);
            }
        });
    }

    #[test]
    fn upload_report_tracks_deltas_and_throttles() {
        static STATS: UploadStats = UploadStats::new();
        static REPORT: UploadReport = UploadReport::new(&STATS);

        assert_eq!(REPORT.take_line("pieces", 1_000, 60_000), None);
        STATS.add_delta((0, 0, 0), (2, 1, 3));
        let first = REPORT
            .take_line("pieces", 1_000, 60_000)
            .expect("activity emits line");
        assert!(first.contains("2 arenas made (2 total)"), "{first}");
        assert!(first.contains("1 reused (1 total)"), "{first}");
        assert!(first.contains("3 dedicated own (3 total)"), "{first}");

        STATS.add_delta((2, 1, 3), (3, 5, 3));
        assert_eq!(REPORT.take_line("pieces", 30_000, 60_000), None);
        assert_eq!(REPORT.take_line("pieces", 60_999, 60_000), None);

        let second = REPORT
            .take_line("pieces", 61_000, 60_000)
            .expect("due interval emits delta");
        assert!(second.contains("1 arenas made (3 total)"), "{second}");
        assert!(second.contains("4 reused (5 total)"), "{second}");
        assert!(second.contains("0 dedicated own (3 total)"), "{second}");
        assert_eq!(REPORT.take_line("pieces", 200_000, 60_000), None);
    }

    #[test]
    #[ignore = "requires D3D12 upload buffers"]
    fn trimming_a_spare_preserves_the_indices_of_queued_uploads() {
        let mut staging = Staging::new("test upload", RingHeap::Host, |_, _| {});
        let make = || {
            Want {
                kind: WantKind::Arena(ARENA_PIECE_MOST),
                heap: RingHeap::Host,
                name: "test upload",
                made: |_, _| {},
            }
            .make()
            .unwrap()
        };
        let first = staging.cut_with(ARENA_PIECE_MOST, make()).ok().unwrap();
        for _ in 1..ARENA / ARENA_PIECE_MOST {
            let piece = staging.cut(ARENA_PIECE_MOST).ok().unwrap();
            staging.taken(piece.arena, 7);
        }
        let active = staging.cut_with(ARENA_PIECE_MOST, make()).ok().unwrap();
        assert_eq!(first.arena, Some(0));
        assert_eq!(active.arena, Some(1));

        assert!(staging.trim(7, IDLE_MS).is_empty());
        staging.taken(first.arena, 8);
        assert!(staging.trim(7, IDLE_MS * 2).is_empty());
        assert!(staging.trim(8, IDLE_MS * 3).is_empty());
        let released = staging.trim(8, IDLE_MS * 4);
        assert_eq!(released.as_slice(), &[first.buffer]);
        assert!(staging.core.arenas[0].is_none());
        staging.taken(active.arena, 9);
        let _ = staging.cut_with(ARENA_PIECE_MOST, make()).ok().unwrap();
        assert_eq!(staging.core.arenas.len(), 2);
        assert_eq!(staging.core.arenas[1].as_ref().unwrap().sent_in, 9);
    }
}
