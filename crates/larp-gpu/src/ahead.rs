//! Upload memory made ahead of its need on a low-priority background worker.
//!
//! Adapted from `ka1qux/clancy-larp` (`51d5e554`), licensed under GPL-3.0-or-later.
//!
//! Upload memory is otherwise allocated inline by the thread that runs out:
//! placed-buffer upload heaps (`crate::heaps`, 128 MiB) and texture-event
//! upload arenas (`crate::texevents`, 32 MiB). With `LARP_UPLOAD_AHEAD` on
//! (explicit opt-in; off by default):
//!
//! - **Ahead.** When an upload pool is past 75% used with no spare, a single
//!   background worker at `THREAD_PRIORITY_BELOW_NORMAL` pre-creates the next
//!   heap/arena and installs it as a spare. Ahead spares are strictly bounded
//!   at [`MOST_HELD`] (256 MiB) total across all kinds, gated on Windows commit
//!   headroom (`>=` [`COMMIT_HEADROOM_FLOOR`]), and evicted after
//!   [`UNUSED_RECLAIM_MS`] (60 s) unused with a 60 s cooldown.
//! - **Single-maker coalescing.** One maker runs per kind at a time ([`Gate`]):
//!   a thread that runs out while another makes one waits up to [`WAIT_MOST`]
//!   (250 ms), asking for a temporary boost to `THREAD_PRIORITY_NORMAL`, and
//!   retries before falling back to inline creation. A denied priority change
//!   leaves the same bounded wait and ticket wakeup in place.
//!
//! Off (the default, or `LARP_UPLOAD_AHEAD=0`), upload memory is allocated
//! inline where it runs out, as before.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::time::{Duration, Instant};

use windows::Win32::Foundation::{CloseHandle, HANDLE};
use windows::Win32::System::Threading::{
    GetCurrentThread, GetCurrentThreadId, OpenThread, SetThreadPriority,
    THREAD_PRIORITY_BELOW_NORMAL, THREAD_PRIORITY_NORMAL, THREAD_SET_INFORMATION,
    THREAD_SET_LIMITED_INFORMATION,
};

// The worker requests BELOW_NORMAL while idle and at most NORMAL on hurry.
const _: () = assert!(THREAD_PRIORITY_BELOW_NORMAL.0 < THREAD_PRIORITY_NORMAL.0);
const _: () = assert!(THREAD_PRIORITY_NORMAL.0 == 0);

/// Maximum bytes of ahead-created unused spares across all kinds (256 MiB).
pub(crate) const MOST_HELD: u64 = 256 << 20;
/// Bounded wait for another thread's in-flight creation before inline fallback.
pub(crate) const WAIT_MOST: Duration = Duration::from_millis(250);
/// Minimum Windows commit headroom required before speculative ahead creation (4 GiB).
pub(crate) const COMMIT_HEADROOM_FLOOR: u64 = 4 << 30;
/// Unused spare eviction age and post-eviction cooldown (60 s).
pub(crate) const UNUSED_RECLAIM_MS: u64 = 60_000;
/// Interval between Windows commit headroom queries (5 s).
const HEADROOM_SAMPLE_MS: u64 = 5_000;
/// Maximum pending deduplicated jobs queued for the ahead worker.
const WORKER_QUEUE_CAP: usize = 8;

/// [`on`] of a value already read.
fn on_value(value: Option<&std::ffi::OsStr>) -> bool {
    larp_core::switch::asked_in("LARP_UPLOAD_AHEAD", value).unwrap_or(false)
}

/// Whether upload memory is made ahead and coalesced per kind:
/// `LARP_UPLOAD_AHEAD`, off by default unless set to an on word.
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = on_value(std::env::var_os("LARP_UPLOAD_AHEAD").as_deref());
        tracing::info!(
            on,
            most_mib = MOST_HELD >> 20,
            commit_floor_gib = COMMIT_HEADROOM_FLOOR >> 30,
            unused_reclaim_s = UNUSED_RECLAIM_MS / 1000,
            "upload memory: background ahead-of-time creation and single-maker coalescing (LARP_UPLOAD_AHEAD)"
        );
        on
    })
}

/// Whether `used` bytes of `all` are strictly past three quarters (75%).
pub(crate) fn past(used: u64, all: u64) -> bool {
    u128::from(used) * 4 > u128::from(all) * 3
}

/// Whether Windows commit headroom (`limit - used`) is too tight for speculative
/// ahead creation. Unreadable headroom (`None`) fails closed to avoid OOM;
/// inline allocation still proceeds when actually exhausted.
pub(crate) fn commit_headroom_tight(headroom: Option<u64>) -> bool {
    headroom.is_none_or(|h| h < COMMIT_HEADROOM_FLOOR)
}

/// Pure admission decision for ahead-of-time upload memory creation:
/// the pool is past 75% (`full`), has no existing `spare`, commit headroom is
/// not `tight`, and `held + bytes <= MOST_HELD` without overflow.
pub(crate) fn may_make_for(full: bool, spare: bool, held: u64, bytes: u64, tight: bool) -> bool {
    full && !spare && !tight && held.checked_add(bytes).is_some_and(|next| next <= MOST_HELD)
}

/// Atomic byte budget capping total unused ahead spares at `cap`.
pub(crate) struct Budget {
    held: AtomicU64,
    cap: u64,
}

/// RAII reservation of `bytes` against a [`Budget`].
///
/// Stored directly inside each unused ahead spare and automatically refunds
/// `bytes` back to its [`Budget`] on [`Drop`] — whether the spare is consumed,
/// discarded, evicted, or unwound during a panic.
pub(crate) struct Reservation<'a> {
    budget: &'a Budget,
    bytes: u64,
}

impl Drop for Reservation<'_> {
    fn drop(&mut self) {
        self.budget.release(self.bytes);
    }
}

impl Budget {
    pub(crate) const fn new(cap: u64) -> Self {
        Self {
            held: AtomicU64::new(0),
            cap,
        }
    }

    pub(crate) fn held(&self) -> u64 {
        self.held.load(Ordering::Relaxed)
    }

    /// Atomically reserves `bytes` if `held + bytes <= cap`.
    pub(crate) fn try_reserve(&self, bytes: u64) -> Option<Reservation<'_>> {
        // AcqRel: serializes concurrent reservations against the 256 MiB cap.
        self.held
            .fetch_update(Ordering::AcqRel, Ordering::Relaxed, |cur| {
                cur.checked_add(bytes).filter(|&next| next <= self.cap)
            })
            .ok()?;
        Some(Reservation {
            budget: self,
            bytes,
        })
    }

    /// Releases `bytes` back to the budget, saturating at zero.
    pub(crate) fn release(&self, bytes: u64) {
        // AcqRel: pairs with `try_reserve` so released headroom is immediately visible.
        let _ = self
            .held
            .fetch_update(Ordering::AcqRel, Ordering::Relaxed, |cur| {
                Some(cur.saturating_sub(bytes))
            });
    }
}

/// Layer-wide ahead spare byte budget (capped at [`MOST_HELD`]).
static BUDGET: Budget = Budget::new(MOST_HELD);

/// Atomically reserves `bytes` from the global 256 MiB ahead spare budget.
pub(crate) fn try_reserve(bytes: u64) -> Option<Reservation<'static>> {
    BUDGET.try_reserve(bytes)
}

/// Packed headroom sample state: bit 0 is `tight`, bits `1..64` hold
/// `now_ms.clamp(1, HEADROOM_STAMP_MAX)`. `0` means no sample has completed
/// yet, which fails closed (`tight = true`).
const HEADROOM_TIGHT_BIT: u64 = 1;
const HEADROOM_STAMP_SHIFT: u32 = 1;
const HEADROOM_STAMP_MAX: u64 = u64::MAX >> HEADROOM_STAMP_SHIFT;

#[inline]
const fn pack_headroom(stamp: u64, tight: bool) -> u64 {
    (stamp << HEADROOM_STAMP_SHIFT) | (tight as u64)
}

#[inline]
const fn unpack_headroom(raw: u64) -> Option<(u64, bool)> {
    let stamp = raw >> HEADROOM_STAMP_SHIFT;
    if stamp == 0 {
        None
    } else {
        Some((stamp, (raw & HEADROOM_TIGHT_BIT) != 0))
    }
}

/// Panic-safe guard clearing [`HeadroomMonitor::sampling`] on scope exit.
struct SamplingGuard<'a>(&'a AtomicBool);

impl Drop for SamplingGuard<'_> {
    fn drop(&mut self) {
        // Release: pairs with Acquire CAS in `is_tight_with` so the published
        // sample is visible to the next sampler.
        self.0.store(false, Ordering::Release);
    }
}

/// Cached Windows commit headroom monitor sampled at most once per
/// [`HEADROOM_SAMPLE_MS`].
///
/// Sample result (`tight`) and timestamp (`stamp`) are published together in
/// one atomic word so callers never observe a fresh timestamp paired with an
/// uninitialized or stale `tight` flag. Before the first sample completes (or
/// when sampling returns `None`), callers fail closed (`true`) to deny
/// speculative ahead creation.
pub(crate) struct HeadroomMonitor {
    published: AtomicU64,
    sampling: AtomicBool,
    logged_tight: AtomicBool,
}

impl HeadroomMonitor {
    pub(crate) const fn new() -> Self {
        Self {
            published: AtomicU64::new(0),
            sampling: AtomicBool::new(false),
            logged_tight: AtomicBool::new(false),
        }
    }

    /// Refreshes commit headroom if never sampled or older than [`HEADROOM_SAMPLE_MS`],
    /// returning whether commit headroom is currently tight (fail-closed while
    /// the first sample is still in flight or returns `None`).
    pub(crate) fn is_tight_with(
        &self,
        now_ms: u64,
        sample: impl FnOnce() -> Option<(u64, u64)>,
    ) -> bool {
        let stamp = now_ms.clamp(1, HEADROOM_STAMP_MAX);
        // Acquire: pairs with the Release store publishing `(stamp, tight)`.
        if let Some((last_stamp, tight)) = unpack_headroom(self.published.load(Ordering::Acquire))
            && stamp.saturating_sub(last_stamp) < HEADROOM_SAMPLE_MS
        {
            return tight;
        }
        // Acquire: pairs with the Release store in `SamplingGuard::drop`.
        if self
            .sampling
            .compare_exchange(false, true, Ordering::Acquire, Ordering::Relaxed)
            .is_err()
        {
            // Another thread is sampling: return the last completed sample, or
            // fail closed (`true`) if the first sample has not completed yet.
            return unpack_headroom(self.published.load(Ordering::Acquire))
                .is_none_or(|(_, tight)| tight);
        }
        let _guard = SamplingGuard(&self.sampling);
        // Re-check under the sampling guard in case a sample just finished.
        let prev = unpack_headroom(self.published.load(Ordering::Acquire));
        if let Some((last_stamp, tight)) = prev
            && stamp.saturating_sub(last_stamp) < HEADROOM_SAMPLE_MS
        {
            return tight;
        }
        let headroom = sample().map(|(used, limit)| limit.saturating_sub(used));
        let tight = commit_headroom_tight(headroom);
        // Release: publishes both `stamp` and `tight` atomically for Acquire readers.
        self.published
            .store(pack_headroom(stamp, tight), Ordering::Release);
        let was_tight = prev.is_some_and(|(_, t)| t);
        if tight && !was_tight {
            let headroom_mib = headroom.map(|h| h >> 20);
            if !self.logged_tight.swap(true, Ordering::Relaxed) {
                tracing::info!(
                    headroom_mib = ?headroom_mib,
                    floor_mib = COMMIT_HEADROOM_FLOOR >> 20,
                    "upload memory: Windows commit headroom below floor; pausing ahead creation (said once)"
                );
            } else {
                tracing::debug!(
                    headroom_mib = ?headroom_mib,
                    floor_mib = COMMIT_HEADROOM_FLOOR >> 20,
                    "upload memory: Windows commit headroom low again; pausing ahead creation"
                );
            }
        }
        tight
    }
}

static HEADROOM: HeadroomMonitor = HeadroomMonitor::new();

/// Refreshes the cached Windows commit headroom sample (called from `host::sweep`).
pub(crate) fn refresh_headroom(now_ms: u64) {
    if on() && !is_shutdown() {
        let _ = HEADROOM.is_tight_with(now_ms, crate::host::system_commit);
    }
}

/// Whether Windows commit headroom is currently too tight for ahead creation.
pub(crate) fn commit_tight() -> bool {
    HEADROOM.is_tight_with(crate::host::now_ms(), crate::host::system_commit)
}

/// [`may_make_for`] with the switch, shutdown state, global budget, and cached
/// Windows commit headroom.
pub(crate) fn may_make(full: bool, spare: bool, bytes: u64) -> bool {
    if !on() || is_shutdown() || !full || spare {
        return false;
    }
    let held = BUDGET.held();
    if held.checked_add(bytes).is_none_or(|next| next > MOST_HELD) {
        return false;
    }
    may_make_for(full, spare, held, bytes, commit_tight())
}

/// Kind of upload memory tracked in `crate::made`'s periodic summary.
#[derive(Clone, Copy)]
pub(crate) enum What {
    Heap = 0,
    Arena = 1,
}

/// `[heaps_ahead, heaps_inline, arenas_ahead, arenas_inline]`.
static COUNT: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// Records one upload allocation of `what`, either `ahead` on the background
/// worker or inline where a thread ran out.
pub(crate) fn made(what: What, ahead: bool) {
    COUNT[what as usize * 2 + usize::from(!ahead)].fetch_add(1, Ordering::Relaxed);
}

static PRIORITY_FAILURES: AtomicU64 = AtomicU64::new(0);

/// Returns `([heaps_ahead, heaps_inline, arenas_ahead, arenas_inline, waits, priority_failures], held_bytes)`
/// for `crate::made`'s periodic log line.
pub(crate) fn counts() -> ([u64; 6], u64) {
    (
        [
            COUNT[0].load(Ordering::Relaxed),
            COUNT[1].load(Ordering::Relaxed),
            COUNT[2].load(Ordering::Relaxed),
            COUNT[3].load(Ordering::Relaxed),
            GATE.waits(),
            PRIORITY_FAILURES.load(Ordering::Relaxed),
        ],
        BUDGET.held(),
    )
}

/// Single-maker coalescing gate per upload memory kind.
///
/// Never held across D3D12 allocations or OS priority calls.
pub(crate) struct Gate {
    state: Mutex<GateState>,
    moved: Condvar,
    #[cfg(test)]
    waiting_cv: Condvar,
    waits: AtomicU64,
}

struct GateState {
    /// Active `(kind, worker_task_gen)` entries. `Some(gen)` identifies our
    /// background worker's active task generation; `None` is an inline maker.
    making: Vec<(&'static str, Option<u64>)>,
    /// Threads currently waiting for an active maker.
    waiting: usize,
}

/// Exclusive right to create upload memory for `kind`.
///
/// Dropping the ticket releases `kind` and wakes all coalesced waiters; callers
/// must drop it after installing the created memory and releasing pool locks.
pub(crate) struct Ticket<'a> {
    gate: &'a Gate,
    kind: &'static str,
}

impl Drop for Ticket<'_> {
    fn drop(&mut self) {
        let mut g = self.gate.state.lock().unwrap_or_else(|e| e.into_inner());
        g.making.retain(|&(k, _)| k != self.kind);
        drop(g);
        self.gate.moved.notify_all();
    }
}

/// Decision returned by [`Gate::turn_with`] for a thread that hit exhaustion.
pub(crate) enum Turn<'a> {
    /// This thread allocates now: with a [`Ticket`] if it became the single
    /// maker, or `None` if coalescing is off or the bounded wait expired.
    Make(Option<Ticket<'a>>),
    /// Another maker finished meanwhile: re-check the pool before allocating.
    Again,
}

impl Gate {
    pub(crate) const fn new() -> Self {
        Self {
            state: Mutex::new(GateState {
                making: Vec::new(),
                waiting: 0,
            }),
            moved: Condvar::new(),
            #[cfg(test)]
            waiting_cv: Condvar::new(),
            waits: AtomicU64::new(0),
        }
    }

    pub(crate) fn waits(&self) -> u64 {
        self.waits.load(Ordering::Relaxed)
    }

    /// Blocks up to `timeout` until at least `expected` callers are parked in
    /// [`Self::turn_with`], enabling deterministic concurrency tests without sleeps.
    #[cfg(test)]
    pub(crate) fn wait_until_waiting(&self, expected: usize, timeout: Duration) -> bool {
        let until = Instant::now() + timeout;
        let mut g = self.state.lock().unwrap_or_else(|e| e.into_inner());
        while g.waiting < expected {
            let Some(left) = until
                .checked_duration_since(Instant::now())
                .filter(|d| !d.is_zero())
            else {
                return false;
            };
            g = self
                .waiting_cv
                .wait_timeout(g, left)
                .unwrap_or_else(|e| e.into_inner())
                .0;
        }
        true
    }

    /// Acquires a non-blocking maker ticket for `kind` on behalf of our
    /// background worker's `worker_gen`, or `None` if another thread is already
    /// making `kind`.
    pub(crate) fn try_ticket_with_gen(
        &self,
        kind: &'static str,
        worker_gen: Option<u64>,
    ) -> Option<Ticket<'_>> {
        let mut g = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if g.making.iter().any(|&(k, _)| k == kind) {
            return None;
        }
        g.making.push((kind, worker_gen));
        Some(Ticket { gate: self, kind })
    }

    /// Coalesces a thread that hit exhaustion for `kind`:
    /// - If no maker is active, grants `Turn::Make(Some(ticket))`.
    /// - If another thread is making `kind`, waits up to `most` (invoking
    ///   `on_hurry(worker_gen)` off-lock when the active maker is our background
    ///   worker) and returns `Turn::Again` when the maker finishes or
    ///   `Turn::Make(None)` on timeout.
    pub(crate) fn turn_with(
        &self,
        kind: &'static str,
        most: Duration,
        on_hurry: impl FnOnce(u64),
    ) -> Turn<'_> {
        let mut g = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let Some(&(_, worker_gen)) = g.making.iter().find(|&&(k, _)| k == kind) else {
            g.making.push((kind, None));
            return Turn::Make(Some(Ticket { gate: self, kind }));
        };
        if let Some(task_gen) = worker_gen {
            // Release gate mutex before calling Win32 SetThreadPriority.
            drop(g);
            on_hurry(task_gen);
            g = self.state.lock().unwrap_or_else(|e| e.into_inner());
            if !g.making.iter().any(|&(k, _)| k == kind) {
                return Turn::Again;
            }
        }
        self.waits.fetch_add(1, Ordering::Relaxed);
        let until = Instant::now() + most;
        g.waiting += 1;
        #[cfg(test)]
        self.waiting_cv.notify_all();
        let turn = loop {
            if !g.making.iter().any(|&(k, _)| k == kind) {
                break Turn::Again;
            }
            let Some(left) = until
                .checked_duration_since(Instant::now())
                .filter(|d| !d.is_zero())
            else {
                break Turn::Make(None);
            };
            g = self
                .moved
                .wait_timeout(g, left)
                .unwrap_or_else(|e| e.into_inner())
                .0;
        };
        g.waiting -= 1;
        turn
    }
}

static GATE: Gate = Gate::new();

/// Coalesces an exhausted caller for `kind` at the layer's gate; when
/// `LARP_UPLOAD_AHEAD` is off (or shutdown has begun), falls straight back to
/// inline creation with no ticket.
pub(crate) fn turn(kind: &'static str) -> Turn<'static> {
    if on() && !is_shutdown() {
        GATE.turn_with(kind, WAIT_MOST, hurry)
    } else {
        Turn::Make(None)
    }
}

/// Non-blocking maker ticket at the layer's gate for our background worker.
pub(crate) fn try_ticket(kind: &'static str) -> Option<Ticket<'static>> {
    GATE.try_ticket_with_gen(kind, current_worker_task_gen())
}

thread_local! {
    static WORKER_TASK_GEN: std::cell::Cell<Option<u64>> = const { std::cell::Cell::new(None) };
}

/// Active generation of the currently executing [`AheadWorker`] task on this
/// thread, or `None` outside an ahead worker job.
pub(crate) fn current_worker_task_gen() -> Option<u64> {
    WORKER_TASK_GEN.with(std::cell::Cell::get)
}

/// Owned Win32 thread handle closed automatically on [`Drop`].
struct OwnedThreadHandle(HANDLE);

// SAFETY: Win32 thread handles can be passed to `SetThreadPriority` and
// `CloseHandle` from any thread while synchronized by the enclosing `Mutex`.
unsafe impl Send for OwnedThreadHandle {}

impl Drop for OwnedThreadHandle {
    fn drop(&mut self) {
        if !self.0.is_invalid() {
            // SAFETY: `self.0` was opened by `OpenThread` and is owned uniquely here.
            let _ = unsafe { CloseHandle(self.0) };
        }
    }
}

fn priority_failure(error: &windows::core::Error) {
    static SAID: std::sync::Once = std::sync::Once::new();
    PRIORITY_FAILURES.fetch_add(1, Ordering::Relaxed);
    SAID.call_once(|| {
        tracing::warn!(%error, "upload memory: worker priority change unavailable, continuing with bounded waits (said once)");
    });
}

fn open_current_thread_for_priority() -> Option<OwnedThreadHandle> {
    // Wine's set_thread_info checks THREAD_SET_INFORMATION for base priority.
    // Keep the narrower access on native Windows.
    let access = if crate::host::on_wine() {
        THREAD_SET_INFORMATION
    } else {
        THREAD_SET_LIMITED_INFORMATION
    };
    // SAFETY: `GetCurrentThreadId` returns this thread's valid Win32 TID;
    // `OpenThread` returns a new handle owned by `OwnedThreadHandle`.
    unsafe { OpenThread(access, false, GetCurrentThreadId()) }
        .inspect_err(priority_failure)
        .ok()
        .map(OwnedThreadHandle)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Boost {
    Ready,
    /// A boost succeeded or lowering failed. Request BELOW_NORMAL at job end.
    RestoreNeeded,
    /// Keep coalescing, but do not retry once per waiter on the same job.
    Denied,
}

fn set_current_below_normal() -> Boost {
    // SAFETY: pseudo-handle for the calling thread; lowers priority to BELOW_NORMAL.
    match unsafe { SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL) } {
        Ok(()) => Boost::Ready,
        Err(error) => {
            priority_failure(&error);
            Boost::RestoreNeeded
        }
    }
}

fn set_handle_normal(handle: &OwnedThreadHandle) -> Boost {
    // SAFETY: `handle.0` is a live worker handle held
    // under the worker's `priority` mutex until worker exit. Priority is capped
    // strictly at `THREAD_PRIORITY_NORMAL` (never ABOVE_NORMAL or HIGHEST).
    match unsafe { SetThreadPriority(handle.0, THREAD_PRIORITY_NORMAL) } {
        Ok(()) => Boost::RestoreNeeded,
        Err(error) => {
            priority_failure(&error);
            Boost::Denied
        }
    }
}

struct WorkerPriorityState {
    handle: Option<OwnedThreadHandle>,
    /// Active task generation currently executing on the worker, or `None` while idle.
    active_gen: Option<u64>,
    /// Monotonically increasing task generation counter.
    next_gen: u64,
    boost: Boost,
}

struct WorkerPriority {
    state: Mutex<WorkerPriorityState>,
    #[cfg(test)]
    idle_cv: Condvar,
}

impl WorkerPriority {
    fn new() -> Self {
        Self {
            state: Mutex::new(WorkerPriorityState {
                handle: None,
                active_gen: None,
                next_gen: 0,
                boost: Boost::Ready,
            }),
            #[cfg(test)]
            idle_cv: Condvar::new(),
        }
    }
}

struct FinishJobGuard {
    priority: Arc<WorkerPriority>,
}

impl Drop for FinishJobGuard {
    fn drop(&mut self) {
        WORKER_TASK_GEN.with(|cell| cell.set(None));
        let mut p = self.priority.state.lock().unwrap_or_else(|e| e.into_inner());
        p.active_gen = None;
        // Restore under the generation lock so a late waiter cannot boost
        // the next job. A rejected request needs no compensating OS call.
        p.boost = match p.boost {
            Boost::RestoreNeeded => set_current_below_normal(),
            Boost::Ready | Boost::Denied => Boost::Ready,
        };
        #[cfg(test)]
        self.priority.idle_cv.notify_all();
    }
}

struct ClearHandleOnExit(Arc<WorkerPriority>);

impl Drop for ClearHandleOnExit {
    fn drop(&mut self) {
        let handle = {
            let mut p = self.0.state.lock().unwrap_or_else(|e| e.into_inner());
            p.active_gen = None;
            p.boost = Boost::Ready;
            p.handle.take()
        };
        drop(handle);
    }
}

type BoxJob = Box<dyn FnOnce() + Send>;

struct WorkerQueue {
    state: Mutex<WorkerQueueState>,
    cv: Condvar,
    #[cfg(test)]
    closed_cv: Condvar,
    cap: usize,
}

struct WorkerQueueState {
    items: VecDeque<(usize, BoxJob)>,
    queued_keys: Vec<usize>,
    closed: bool,
}

impl WorkerQueue {
    fn new(cap: usize) -> Self {
        Self {
            state: Mutex::new(WorkerQueueState {
                items: VecDeque::new(),
                queued_keys: Vec::new(),
                closed: false,
            }),
            cv: Condvar::new(),
            #[cfg(test)]
            closed_cv: Condvar::new(),
            cap,
        }
    }

    fn push_dedup(&self, key: usize, job: BoxJob) -> bool {
        let mut g = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if g.closed || g.items.len() >= self.cap || g.queued_keys.contains(&key) {
            return false;
        }
        g.queued_keys.push(key);
        g.items.push_back((key, job));
        drop(g);
        self.cv.notify_one();
        true
    }

    fn pop(&self) -> Option<BoxJob> {
        let mut g = self.state.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            if let Some((key, job)) = g.items.pop_front() {
                g.queued_keys.retain(|&k| k != key);
                return Some(job);
            }
            if g.closed {
                return None;
            }
            g = self.cv.wait(g).unwrap_or_else(|e| e.into_inner());
        }
    }

    fn close_and_discard_pending(&self) -> Vec<(usize, BoxJob)> {
        let mut g = self.state.lock().unwrap_or_else(|e| e.into_inner());
        g.closed = true;
        g.queued_keys.clear();
        let discarded: Vec<_> = g.items.drain(..).collect();
        drop(g);
        self.cv.notify_all();
        #[cfg(test)]
        self.closed_cv.notify_all();
        discarded
    }

    #[cfg(test)]
    fn wait_until_closed(&self, timeout: Duration) -> bool {
        let until = Instant::now() + timeout;
        let mut g = self.state.lock().unwrap_or_else(|e| e.into_inner());
        while !g.closed {
            let Some(left) = until
                .checked_duration_since(Instant::now())
                .filter(|d| !d.is_zero())
            else {
                return false;
            };
            g = self
                .closed_cv
                .wait_timeout(g, left)
                .unwrap_or_else(|e| e.into_inner())
                .0;
        }
        true
    }
}

/// Dedicated single-thread background worker with bounded deduplicated queue,
/// generation-synchronized bounded priority boost (`BELOW_NORMAL` -> `NORMAL`),
/// and clean join on shutdown.
pub(crate) struct AheadWorker {
    queue: Arc<WorkerQueue>,
    priority: Arc<WorkerPriority>,
    handle: Mutex<Option<std::thread::JoinHandle<()>>>,
}

impl AheadWorker {
    /// Spawns one named background worker and requests `THREAD_PRIORITY_BELOW_NORMAL`.
    pub(crate) fn start(name: &str) -> Option<Self> {
        let queue = Arc::new(WorkerQueue::new(WORKER_QUEUE_CAP));
        let priority = Arc::new(WorkerPriority::new());
        let q = Arc::clone(&queue);
        let prio = Arc::clone(&priority);
        let join = match std::thread::Builder::new().name(name.to_owned()).spawn(move || {
            let _clear_on_exit = ClearHandleOnExit(Arc::clone(&prio));
            let boost = set_current_below_normal();
            let handle = open_current_thread_for_priority();
            {
                let mut p = prio.state.lock().unwrap_or_else(|e| e.into_inner());
                p.handle = handle;
                p.boost = boost;
            }
            while let Some(job) = q.pop() {
                let task_gen = {
                    let mut p = prio.state.lock().unwrap_or_else(|e| e.into_inner());
                    p.next_gen = p.next_gen.wrapping_add(1).max(1);
                    let task_gen = p.next_gen;
                    p.active_gen = Some(task_gen);
                    task_gen
                };
                WORKER_TASK_GEN.with(|cell| cell.set(Some(task_gen)));
                let _finish_job = FinishJobGuard {
                    priority: Arc::clone(&prio),
                };
                job();
            }
        }) {
            Ok(h) => h,
            Err(e) => {
                tracing::warn!("{name}: worker thread failed to spawn; upload memory will be made inline: {e}");
                return None;
            }
        };
        Some(Self {
            queue,
            priority,
            handle: Mutex::new(Some(join)),
        })
    }

    /// Enqueues `job` under deduplication `key` unless closed, full, or already queued.
    pub(crate) fn ask_keyed(&self, key: usize, job: impl FnOnce() + Send + 'static) -> bool {
        self.queue.push_dedup(key, Box::new(job))
    }

    /// Accepts a hurry only for the active generation. Returns whether the
    /// generation matched even if the OS refused the optional boost to NORMAL.
    ///
    /// Synchronized under `self.priority.state` against `FinishJobGuard::drop`
    /// so a late waiter can never leave an idle or subsequent job stuck at `NORMAL`.
    pub(crate) fn hurry_for(&self, task_gen: u64) -> bool {
        let mut p = self.priority.state.lock().unwrap_or_else(|e| e.into_inner());
        if p.active_gen != Some(task_gen) {
            return false;
        }
        if p.boost == Boost::Ready {
            p.boost = p.handle.as_ref().map_or(Boost::Denied, set_handle_normal);
        }
        true
    }

    /// Whether the worker thread has not yet been joined.
    #[cfg(test)]
    pub(crate) fn is_running(&self) -> bool {
        self.handle.lock().unwrap_or_else(|e| e.into_inner()).is_some()
    }

    /// Waits up to `timeout` until no job is active on the worker (after
    /// `FinishJobGuard::drop` has cleared `active_gen` and attempted any restore).
    #[cfg(test)]
    pub(crate) fn wait_until_idle(&self, timeout: Duration) -> bool {
        let until = Instant::now() + timeout;
        let mut p = self.priority.state.lock().unwrap_or_else(|e| e.into_inner());
        while p.active_gen.is_some() {
            let Some(left) = until
                .checked_duration_since(Instant::now())
                .filter(|d| !d.is_zero())
            else {
                return false;
            };
            p = self
                .priority
                .idle_cv
                .wait_timeout(p, left)
                .unwrap_or_else(|e| e.into_inner())
                .0;
        }
        true
    }

    /// Closes the queue, discards unstarted pending jobs, wakes the worker,
    /// and joins its thread. Idempotent.
    pub(crate) fn shutdown(&self) {
        let discarded = self.queue.close_and_discard_pending();
        drop(discarded);
        let join = self.handle.lock().unwrap_or_else(|e| e.into_inner()).take();
        if let Some(handle) = join {
            let _ = handle.join();
        }
    }
}

impl Drop for AheadWorker {
    fn drop(&mut self) {
        self.shutdown();
    }
}

enum WorkerSlot {
    Empty,
    Running(Arc<AheadWorker>),
    Failed,
    Stopped,
}

static NEXT_OWNER_ID: AtomicU64 = AtomicU64::new(1);

/// Exclusive teardown token held only by the real process [`crate::host::Host`].
///
/// Foreign or mock `Host` instances created in unit tests carry `None` instead
/// of a `WorkerOwner`, so dropping them never shuts down the process-wide ahead
/// worker or permanently disables ahead creation and coalescing.
pub(crate) struct WorkerOwner {
    id: u64,
}

struct WorkerRuntime {
    shutdown: AtomicBool,
    /// `0` until the real host registers ownership; holds the unique owner ID while active.
    owner_id: AtomicU64,
    worker: Mutex<WorkerSlot>,
}

impl WorkerRuntime {
    const fn new() -> Self {
        Self {
            shutdown: AtomicBool::new(false),
            owner_id: AtomicU64::new(0),
            worker: Mutex::new(WorkerSlot::Empty),
        }
    }

    /// Registers the unique teardown owner for this runtime. Returns `None` if
    /// an owner is already registered or the runtime is already shut down.
    fn claim_owner(&self) -> Option<WorkerOwner> {
        if self.is_shutdown() {
            return None;
        }
        let id = loop {
            let candidate = NEXT_OWNER_ID.fetch_add(1, Ordering::Relaxed);
            if candidate != 0 {
                break candidate;
            }
        };
        // AcqRel: publishes unique owner registration and pairs with `shutdown_for`.
        self.owner_id
            .compare_exchange(0, id, Ordering::AcqRel, Ordering::Acquire)
            .ok()?;
        Some(WorkerOwner { id })
    }

    fn is_shutdown(&self) -> bool {
        // Acquire: pairs with the Release store in `shutdown_for`.
        self.shutdown.load(Ordering::Acquire)
    }

    fn worker(&self, name: &str) -> Option<Arc<AheadWorker>> {
        if self.is_shutdown() {
            return None;
        }
        {
            let g = self.worker.lock().unwrap_or_else(|e| e.into_inner());
            match &*g {
                WorkerSlot::Running(w) => return Some(Arc::clone(w)),
                WorkerSlot::Failed | WorkerSlot::Stopped => return None,
                WorkerSlot::Empty => {}
            }
        }
        // Spawn outside `worker` lock so no lock is held across thread creation.
        let created = AheadWorker::start(name).map(Arc::new);
        let mut g = self.worker.lock().unwrap_or_else(|e| e.into_inner());
        match (&*g, created) {
            (WorkerSlot::Empty, Some(w)) => {
                *g = WorkerSlot::Running(Arc::clone(&w));
                Some(w)
            }
            (WorkerSlot::Empty, None) => {
                *g = WorkerSlot::Failed;
                None
            }
            (WorkerSlot::Running(existing), extra) => {
                let existing = Arc::clone(existing);
                drop(g);
                if let Some(extra) = extra {
                    extra.shutdown();
                }
                Some(existing)
            }
            (_, extra) => {
                drop(g);
                if let Some(extra) = extra {
                    extra.shutdown();
                }
                None
            }
        }
    }

    fn hurry_for(&self, task_gen: u64) {
        if self.is_shutdown() {
            return;
        }
        let w = {
            let g = self.worker.lock().unwrap_or_else(|e| e.into_inner());
            match &*g {
                WorkerSlot::Running(w) => Some(Arc::clone(w)),
                _ => None,
            }
        };
        if let Some(w) = w {
            let _ = w.hurry_for(task_gen);
        }
    }

    fn ask_keyed(&self, name: &str, key: usize, job: impl FnOnce() + Send + 'static) -> bool {
        if self.is_shutdown() {
            return false;
        }
        self.worker(name).is_some_and(|w| w.ask_keyed(key, job))
    }

    /// Stops and joins the worker and runs `on_teardown` strictly when `owner`
    /// matches this runtime's registered owner. Returns `false` for a foreign owner.
    fn shutdown_for(&self, owner: WorkerOwner, on_teardown: impl FnOnce()) -> bool {
        // AcqRel: matches and consumes the registered owner ID atomically.
        if self
            .owner_id
            .compare_exchange(owner.id, 0, Ordering::AcqRel, Ordering::Acquire)
            .is_err()
        {
            return false;
        }
        // Release: pairs with Acquire loads in `is_shutdown()`.
        self.shutdown.store(true, Ordering::Release);
        let running = {
            let mut g = self.worker.lock().unwrap_or_else(|e| e.into_inner());
            match std::mem::replace(&mut *g, WorkerSlot::Stopped) {
                WorkerSlot::Running(w) => Some(w),
                _ => None,
            }
        };
        if let Some(w) = running {
            w.shutdown();
        }
        on_teardown();
        true
    }

    #[cfg(test)]
    fn is_worker_running(&self) -> bool {
        let g = self.worker.lock().unwrap_or_else(|e| e.into_inner());
        matches!(&*g, WorkerSlot::Running(w) if w.is_running())
    }
}

static RUNTIME: WorkerRuntime = WorkerRuntime::new();

/// Claims exclusive teardown ownership of the process-wide ahead worker for the
/// real host device (`crate::host::host`).
pub(crate) fn claim_host_owner() -> Option<WorkerOwner> {
    RUNTIME.claim_owner()
}

/// Whether real host teardown has shut down background ahead-of-time creation.
pub(crate) fn is_shutdown() -> bool {
    RUNTIME.is_shutdown()
}

fn hurry(task_gen: u64) {
    RUNTIME.hurry_for(task_gen);
}

/// Asks the background worker to run `job` unless it is already queued, the
/// switch is off, or teardown has started. Never waits for the job.
pub(crate) fn ask(job: fn()) {
    if !on() || is_shutdown() {
        return;
    }
    let _ = RUNTIME.ask_keyed("larp-upload-ahead", job as usize, job);
}

/// Stops and joins the background worker thread on real host teardown and
/// releases any unused ahead spares outside pool locks so no background thread
/// can touch a torn-down device or leak after exit.
pub(crate) fn shutdown_for_owner(owner: WorkerOwner) {
    let _ = RUNTIME.shutdown_for(owner, || {
        crate::heaps::drop_unused_ahead();
        crate::texevents::drop_unused_ahead();
    });
}

#[cfg(test)]
pub(crate) fn ensure_global_worker_for_test() -> bool {
    RUNTIME.worker("larp-upload-ahead").is_some()
}

#[cfg(test)]
pub(crate) fn global_worker_is_running_for_test() -> bool {
    RUNTIME.is_worker_running()
}

#[cfg(test)]
pub(crate) fn run_on_global_worker_for_test(key: usize, job: impl FnOnce() + Send + 'static) -> bool {
    RUNTIME.ask_keyed("larp-upload-ahead", key, job)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Barrier;
    use std::sync::atomic::AtomicUsize;

    #[test]
    fn past_seventy_five_percent_threshold() {
        const HEAP: u64 = 128 << 20;
        const ARENA: u64 = 32 << 20;
        // Exact 75% is NOT past three quarters.
        assert!(!past(96 << 20, HEAP));
        assert!(past((96 << 20) + 1, HEAP));
        assert!(!past(24 << 20, ARENA));
        assert!(past((24 << 20) + 512, ARENA));
        assert!(!past(0, 0));
        // Overflow safety via u128.
        assert!(past(u64::MAX, u64::MAX));
    }

    #[test]
    fn upload_ahead_switch_defaults_off_and_accepts_explicit_opt_in() {
        let enabled = |value: Option<&str>| on_value(value.map(std::ffi::OsStr::new));
        assert!(!enabled(None), "unset must default off");
        assert!(!enabled(Some("")), "empty value must keep default off");
        assert!(
            !enabled(Some("  ")),
            "whitespace-only value must keep default off"
        );
        assert!(
            !enabled(Some("\"\"")),
            "quoted empty value must keep default off"
        );
        assert!(!enabled(Some("maybe")), "unknown word must keep default off");
        for off in ["0", "0 ", "off", "False", "no", "\"0\""] {
            assert!(!enabled(Some(off)), "{off:?} must keep upload-ahead off");
        }
        for on in ["1", " 1 ", "on", "ON", "true", "True", "yes", "\"1\""] {
            assert!(enabled(Some(on)), "{on:?} must opt in to upload-ahead");
        }
        assert_eq!(
            on(),
            on_value(std::env::var_os("LARP_UPLOAD_AHEAD").as_deref()),
            "on() must match on_value() for the process environment"
        );
        if !on() {
            assert!(
                !may_make(true, false, 128 << 20),
                "may_make must stay disabled while LARP_UPLOAD_AHEAD is off"
            );
            assert!(
                matches!(turn("upload-ahead-default-off-check"), Turn::Make(None)),
                "turn must bypass the coalescing gate while LARP_UPLOAD_AHEAD is off"
            );
        }
    }

    #[test]
    fn budget_enforces_256_mib_cap_and_refunds_uncommitted() {
        const HEAP: u64 = 128 << 20;
        const ARENA: u64 = 32 << 20;
        assert_eq!(MOST_HELD, 256 << 20);

        // Pure predicate checks.
        assert!(may_make_for(true, false, 0, HEAP, false));
        assert!(!may_make_for(false, false, 0, HEAP, false));
        assert!(!may_make_for(true, true, 0, HEAP, false));
        assert!(!may_make_for(true, false, 0, HEAP, true));
        assert!(may_make_for(true, false, MOST_HELD - HEAP, HEAP, false));
        assert!(!may_make_for(true, false, MOST_HELD - HEAP + 1, HEAP, false));
        assert!(!may_make_for(true, false, u64::MAX, HEAP, false));

        // Atomic Budget checks.
        let budget = Budget::new(MOST_HELD);
        let r1 = budget.try_reserve(HEAP).expect("first 128 MiB fits");
        let r2 = budget
            .try_reserve(HEAP)
            .expect("second 128 MiB reaches 256 MiB cap");
        assert_eq!(budget.held(), MOST_HELD);
        assert!(budget.try_reserve(1).is_none(), "past 256 MiB cap must refuse");
        assert!(
            budget.try_reserve(ARENA).is_none(),
            "arena past 256 MiB cap must refuse"
        );
        assert!(budget.try_reserve(u64::MAX).is_none(), "overflow must refuse");

        // Reservation refunds automatically on drop (whether discarded, consumed, or unwound).
        drop(r2);
        assert_eq!(budget.held(), HEAP);
        let r3 = budget.try_reserve(ARENA).expect("32 MiB fits after refund");
        assert_eq!(budget.held(), HEAP + ARENA);
        drop(r1);
        drop(r3);
        assert_eq!(budget.held(), 0);
        budget.release(u64::MAX);
        assert_eq!(budget.held(), 0);

        // Concurrent threads racing 128 MiB reservations never overshoot 256 MiB.
        let shared = Arc::new(Budget::new(MOST_HELD));
        let start = Arc::new(Barrier::new(8));
        let hold = Arc::new(Barrier::new(8));
        let granted = Arc::new(AtomicUsize::new(0));
        std::thread::scope(|s| {
            for _ in 0..8 {
                let shared = Arc::clone(&shared);
                let start = Arc::clone(&start);
                let hold = Arc::clone(&hold);
                let granted = Arc::clone(&granted);
                s.spawn(move || {
                    start.wait();
                    let res = shared.try_reserve(HEAP);
                    if res.is_some() {
                        assert!(shared.held() <= MOST_HELD);
                        granted.fetch_add(1, Ordering::Relaxed);
                    }
                    // Keep winning reservations alive until all racers have tried.
                    hold.wait();
                    drop(res);
                });
            }
        });
        assert_eq!(granted.load(Ordering::Relaxed), 2);
        assert_eq!(shared.held(), 0);
    }

    #[test]
    fn commit_headroom_refuses_below_floor_and_unknown() {
        const GIB: u64 = 1 << 30;
        assert_eq!(COMMIT_HEADROOM_FLOOR, 4 * GIB);
        // Tight below 4 GiB and when unreadable.
        assert!(commit_headroom_tight(Some(4 * GIB - 1)));
        assert!(commit_headroom_tight(Some(1300 << 20)));
        assert!(commit_headroom_tight(Some(0)));
        assert!(commit_headroom_tight(None));
        // Positive controls at or above 4 GiB.
        assert!(!commit_headroom_tight(Some(4 * GIB)));
        assert!(!commit_headroom_tight(Some(16 * GIB)));

        // Monitor caches per interval and refuses when tight.
        let monitor = HeadroomMonitor::new();
        let samples = AtomicUsize::new(0);
        let tight = monitor.is_tight_with(1_000, || {
            samples.fetch_add(1, Ordering::Relaxed);
            Some((28 * GIB, 30 * GIB)) // 2 GiB headroom
        });
        assert!(tight, "2 GiB headroom must be tight");
        assert_eq!(samples.load(Ordering::Relaxed), 1);

        // Within cache window: reuses cached tight state without resampling.
        let cached = monitor.is_tight_with(2_000, || {
            samples.fetch_add(1, Ordering::Relaxed);
            Some((0, 32 * GIB))
        });
        assert!(cached);
        assert_eq!(samples.load(Ordering::Relaxed), 1);

        // Past 5 s cache window: resamples and clears tight state.
        let recovered = monitor.is_tight_with(7_000, || {
            samples.fetch_add(1, Ordering::Relaxed);
            Some((20 * GIB, 32 * GIB)) // 12 GiB headroom
        });
        assert!(!recovered, "12 GiB headroom must allow ahead creation");
        assert_eq!(samples.load(Ordering::Relaxed), 2);
    }

    #[test]
    fn headroom_monitor_fails_closed_while_first_sample_blocked_or_none() {
        use std::sync::mpsc;

        const GIB: u64 = 1 << 30;
        let monitor = Arc::new(HeadroomMonitor::new());
        let (entered_tx, entered_rx) = mpsc::channel();
        let (release_tx, release_rx) = mpsc::channel();

        let m1 = Arc::clone(&monitor);
        let sampler = std::thread::spawn(move || {
            m1.is_tight_with(1_000, || {
                let _ = entered_tx.send(());
                if release_rx.recv_timeout(Duration::from_secs(5)).is_err() {
                    return None;
                }
                // Plenty of headroom (12 GiB) once completed.
                Some((20 * GIB, 32 * GIB))
            })
        });

        // Wait until the first sampler is deterministically blocked inside `sample()`.
        entered_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("first sampler must start");

        // Concurrent caller while the first sample is still in flight MUST fail
        // closed (`true`) without invoking a second sampler.
        let concurrent_during_first = monitor.is_tight_with(1_000, || {
            panic!("concurrent caller must not start a second sampler");
        });
        assert!(
            concurrent_during_first,
            "first sample in flight must fail closed to deny speculative allocation"
        );

        // Unblock the first sample and verify result + freshness publish together.
        let _ = release_tx.send(());
        assert!(
            !sampler.join().unwrap(),
            "first sampler with 12 GiB headroom must report not tight"
        );
        let cached_after_publish = monitor.is_tight_with(2_000, || {
            panic!("fresh published sample must be reused without resampling");
        });
        assert!(
            !cached_after_publish,
            "freshly published 12 GiB sample must allow ahead creation"
        );

        // First sample returning `None` must also fail closed and cache tight state.
        let monitor_none = HeadroomMonitor::new();
        assert!(
            monitor_none.is_tight_with(1_000, || None),
            "unreadable commit headroom (None) must fail closed"
        );
        assert!(
            monitor_none.is_tight_with(2_000, || {
                panic!("cached None/tight sample must not resample within window");
            }),
            "cached None/tight result must remain fail-closed within sample window"
        );
    }

    #[test]
    fn gate_coalesces_concurrent_makers_without_double_allocation() {
        const THREADS: usize = 8;
        let gate = Arc::new(Gate::new());
        let made = Arc::new(AtomicUsize::new(0));
        let again = Arc::new(AtomicUsize::new(0));
        let room = Arc::new(Mutex::new(false));
        let start = Arc::new(Barrier::new(THREADS));

        let threads: Vec<_> = (0..THREADS)
            .map(|_| {
                let gate = Arc::clone(&gate);
                let made = Arc::clone(&made);
                let again = Arc::clone(&again);
                let room = Arc::clone(&room);
                let start = Arc::clone(&start);
                std::thread::spawn(move || {
                    start.wait();
                    loop {
                        if *room.lock().unwrap() {
                            return;
                        }
                        match gate.turn_with("upload heap", Duration::from_secs(10), |_| {}) {
                            Turn::Make(ticket) => {
                                assert!(ticket.is_some());
                                // Deterministically wait for every sibling to park on `gate`.
                                assert!(
                                    gate.wait_until_waiting(THREADS - 1, Duration::from_secs(5)),
                                    "all sibling threads must coalesce on gate"
                                );
                                made.fetch_add(1, Ordering::Relaxed);
                                *room.lock().unwrap() = true;
                                drop(ticket);
                            }
                            Turn::Again => {
                                again.fetch_add(1, Ordering::Relaxed);
                            }
                        }
                    }
                })
            })
            .collect();
        for t in threads {
            t.join().unwrap();
        }
        assert_eq!(
            made.load(Ordering::Relaxed),
            1,
            "exactly one maker must allocate"
        );
        assert_eq!(
            again.load(Ordering::Relaxed),
            THREADS - 1,
            "every sibling must coalesce and observe Turn::Again"
        );
        assert_eq!(gate.waits(), (THREADS - 1) as u64);
    }

    #[test]
    fn gate_hurries_only_our_worker_and_falls_back_after_timeout() {
        assert_eq!(WAIT_MOST, Duration::from_millis(250));
        let gate = Arc::new(Gate::new());

        // Worker holds ticket (`worker_gen = Some(42)`): waiter passes `42` to `on_hurry` and gets `Again`.
        let worker_ticket = gate
            .try_ticket_with_gen("upload", Some(42))
            .expect("worker ticket");
        assert!(gate.try_ticket_with_gen("upload", Some(43)).is_none());
        let hurried_gen = Arc::new(AtomicU64::new(0));
        let g2 = Arc::clone(&gate);
        let h2 = Arc::clone(&hurried_gen);
        let waiter = std::thread::spawn(move || {
            matches!(
                g2.turn_with("upload", Duration::from_secs(10), |task_gen| {
                    h2.store(task_gen, Ordering::Release);
                }),
                Turn::Again
            )
        });
        assert!(
            gate.wait_until_waiting(1, Duration::from_secs(5)),
            "waiter must park on gate before ticket release"
        );
        drop(worker_ticket);
        assert!(waiter.join().unwrap());
        assert_eq!(
            hurried_gen.load(Ordering::Acquire),
            42,
            "waiting on worker must invoke hurry with the active task generation"
        );

        // Inline maker holds ticket (`worker_gen = None`): timeout returns `Turn::Make(None)` without hurry.
        let Turn::Make(Some(inline_ticket)) =
            gate.turn_with("upload", Duration::from_millis(10), |_| {})
        else {
            panic!("expected inline ticket");
        };
        let hurried_inline = AtomicBool::new(false);
        let timed_out = gate.turn_with("upload", Duration::from_millis(10), |_| {
            hurried_inline.store(true, Ordering::Relaxed);
        });
        assert!(matches!(timed_out, Turn::Make(None)));
        assert!(!hurried_inline.load(Ordering::Relaxed));
        drop(inline_ticket);
    }

    #[test]
    fn denied_boost_still_wakes_waiters_when_the_worker_finishes() {
        use std::sync::mpsc;
        use windows::Win32::System::Threading::THREAD_QUERY_INFORMATION;

        let worker = AheadWorker::start("larp-upload-ahead-denied").expect("worker starts");
        let gate = Arc::new(Gate::new());
        let maker = Arc::clone(&gate);
        let (entered_tx, entered_rx) = mpsc::channel();
        let (release_tx, release_rx) = mpsc::channel();
        assert!(worker.ask_keyed(1, move || {
            let generation = current_worker_task_gen().expect("active job");
            let _ticket = maker.try_ticket_with_gen("upload", Some(generation)).expect("maker");
            // SAFETY: this live thread owns the new handle. Query-only access
            // forces a real SetThreadPriority failure even on native Windows.
            let read_only = unsafe { OpenThread(THREAD_QUERY_INFORMATION, false, GetCurrentThreadId()) }
                .map(OwnedThreadHandle)
                .expect("query handle");
            let _ = entered_tx.send((generation, read_only));
            let _ = release_rx.recv_timeout(Duration::from_secs(10));
        }));
        let (generation, read_only) = entered_rx.recv_timeout(Duration::from_secs(5)).expect("maker started");
        let original = worker.priority.state.lock().unwrap().handle.replace(read_only).expect("worker handle");
        std::thread::scope(|s| {
            let waiter = s.spawn(|| {
                matches!(
                    gate.turn_with("upload", Duration::from_secs(10), |task_gen| {
                        assert_eq!(task_gen, generation);
                        assert!(worker.hurry_for(task_gen));
                    }),
                    Turn::Again
                )
            });
            assert!(gate.wait_until_waiting(1, Duration::from_secs(5)), "waiter parked after hurry");
            let boost = worker.priority.state.lock().unwrap().boost;
            worker.priority.state.lock().unwrap().handle = Some(original);
            assert!(worker.hurry_for(generation), "second waiter still coalesces");
            let repeated = worker.priority.state.lock().unwrap().boost;
            release_tx.send(()).expect("release maker");
            assert!(waiter.join().unwrap(), "ticket release must wake the waiter for a recheck");
            assert_eq!(boost, Boost::Denied, "a refused request needs no restore");
            assert_eq!(repeated, Boost::Denied, "do not retry for each waiter");
        });
        assert!(worker.wait_until_idle(Duration::from_secs(5)));
        assert_eq!(worker.priority.state.lock().unwrap().boost, Boost::Ready);
        assert!(!worker.hurry_for(generation), "finished generation must reject late hurry");
    }

    // Keep the native assertion strict. On Wine, independently probe the
    // transition on a disposable thread with its own pseudo-handle, so a bug
    // in the worker's handle rights cannot make the test excuse a missed boost.
    fn expected_hurry() -> (Boost, i32) {
        if !crate::host::on_wine() {
            return (Boost::RestoreNeeded, THREAD_PRIORITY_NORMAL.0);
        }
        std::thread::spawn(|| {
            use windows::Win32::System::Threading::GetThreadPriority;
            // SAFETY: this pseudo-handle is used only by the calling thread.
            unsafe {
                let thread = GetCurrentThread();
                SetThreadPriority(thread, THREAD_PRIORITY_BELOW_NORMAL).expect("probe lowers priority");
                assert_eq!(GetThreadPriority(thread), THREAD_PRIORITY_BELOW_NORMAL.0);
                match SetThreadPriority(thread, THREAD_PRIORITY_NORMAL) {
                    Ok(()) => {
                        assert_eq!(GetThreadPriority(thread), THREAD_PRIORITY_NORMAL.0);
                        (Boost::RestoreNeeded, THREAD_PRIORITY_NORMAL.0)
                    }
                    Err(_) => {
                        assert_eq!(GetThreadPriority(thread), THREAD_PRIORITY_BELOW_NORMAL.0);
                        (Boost::Denied, THREAD_PRIORITY_BELOW_NORMAL.0)
                    }
                }
            }
        })
        .join()
        .expect("priority probe completed")
    }

    #[test]
    fn worker_runs_below_normal_boosts_strictly_to_normal_and_joins_cleanly() {
        use std::sync::mpsc;
        use windows::Win32::System::Threading::GetThreadPriority;

        let (expected_boost, expected_priority) = expected_hurry();
        let worker = AheadWorker::start("larp-upload-ahead-test").expect("worker starts");
        assert!(worker.is_running());

        // Declared after `worker` so unwind drops every sender before `AheadWorker::drop`
        // waits on `join()`, letting blocked worker closures exit immediately on disconnect.
        let (entered_tx, entered_rx) = mpsc::channel();
        let (check_boost_tx, check_boost_rx) = mpsc::channel();
        let (boosted_tx, boosted_rx) = mpsc::channel();
        let (restored_tx, restored_rx) = mpsc::channel();
        let pending_ran = Arc::new(AtomicUsize::new(0));

        assert!(worker.ask_keyed(1, move || {
            let gen1 = current_worker_task_gen().expect("worker task must have active generation");
            // SAFETY: querying current thread priority.
            let p0 = unsafe { GetThreadPriority(GetCurrentThread()) };
            let _ = entered_tx.send((gen1, p0));
            if check_boost_rx.recv_timeout(Duration::from_secs(5)).is_err() {
                return;
            }
            // SAFETY: querying current thread priority after hurry_for().
            let p1 = unsafe { GetThreadPriority(GetCurrentThread()) };
            let _ = boosted_tx.send(p1);
        }));

        // Wait until job 1 has started and recorded BELOW_NORMAL.
        let (gen1, p0) = entered_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("job 1 must start");
        assert_eq!(
            p0, THREAD_PRIORITY_BELOW_NORMAL.0,
            "worker must start at THREAD_PRIORITY_BELOW_NORMAL"
        );

        // Queue a second job while job 1 is running to verify priority restoration afterward,
        // and verify deduplication of key 2.
        assert!(worker.ask_keyed(2, move || {
            // SAFETY: querying current thread priority on subsequent job.
            let p2 = unsafe { GetThreadPriority(GetCurrentThread()) };
            let _ = restored_tx.send(p2);
        }));
        assert!(
            !worker.ask_keyed(2, || {}),
            "duplicate queued key must be coalesced"
        );

        // A timely hurry is accepted even if the host denies the OS boost.
        assert!(worker.hurry_for(gen1), "hurry for active generation must apply");
        assert_eq!(worker.priority.state.lock().unwrap().boost, expected_boost);
        let _ = check_boost_tx.send(());

        let p_boost = boosted_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("job 1 boosted priority must arrive");
        let p_restored = restored_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("job 2 restored priority must arrive");
        assert_eq!(
            p_boost, expected_priority,
            "hurried worker must match the independent priority probe"
        );
        assert_eq!(
            p_restored,
            THREAD_PRIORITY_BELOW_NORMAL.0,
            "worker must drop back to THREAD_PRIORITY_BELOW_NORMAL after job"
        );

        // Block job 3, enqueue pending job 4, then shut down: job 4 must not run and thread must join.
        let (j3_entered_tx, j3_entered_rx) = mpsc::channel();
        let (j3_release_tx, j3_release_rx) = mpsc::channel();
        assert!(worker.ask_keyed(3, move || {
            let _ = j3_entered_tx.send(());
            let _ = j3_release_rx.recv_timeout(Duration::from_secs(5));
        }));
        j3_entered_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("job 3 must enter");

        let p4 = Arc::clone(&pending_ran);
        assert!(worker.ask_keyed(4, move || {
            p4.fetch_add(1, Ordering::Relaxed);
        }));

        let worker_ref = &worker;
        std::thread::scope(|s| {
            s.spawn(move || {
                // `j3_release_tx` moves here so any panic still drops the sender and unblocks job 3.
                let _release_on_exit = j3_release_tx;
                assert!(
                    worker_ref.queue.wait_until_closed(Duration::from_secs(5)),
                    "shutdown must close queue before releasing active job"
                );
                let _ = _release_on_exit.send(());
            });
            worker.shutdown();
        });

        assert!(
            !worker.is_running(),
            "worker thread must be joined after shutdown"
        );
        assert!(
            worker.priority.state.lock().unwrap().handle.is_none(),
            "Win32 thread handle must be closed on worker exit"
        );
        assert_eq!(
            pending_ran.load(Ordering::Relaxed),
            0,
            "pending unstarted jobs must be discarded on shutdown"
        );
        assert!(
            !worker.ask_keyed(5, || {}),
            "ask after shutdown must be refused"
        );
        // Shutdown must be idempotent.
        worker.shutdown();
    }

    #[test]
    fn late_hurry_never_leaves_worker_stuck_at_normal() {
        use std::sync::mpsc;
        use windows::Win32::System::Threading::GetThreadPriority;

        let (expected_boost, expected_priority) = expected_hurry();
        let worker = AheadWorker::start("larp-upload-ahead-late-hurry").expect("worker starts");

        // 1. Run job 1 to completion and capture its task generation.
        let (gen1_tx, gen1_rx) = mpsc::channel();
        assert!(worker.ask_keyed(1, move || {
            let task_gen = current_worker_task_gen().expect("job 1 generation");
            let _ = gen1_tx.send(task_gen);
        }));
        let gen1 = gen1_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("job 1 must complete");
        assert!(
            worker.wait_until_idle(Duration::from_secs(5)),
            "worker must become idle after job 1 finishes"
        );

        // 2. Late waiter arrives AFTER job 1 finished while worker is idle:
        //    must be ignored and must NOT boost the worker to NORMAL.
        assert!(
            !worker.hurry_for(gen1),
            "late hurry for finished generation while idle must be rejected"
        );

        // 3. Start job 2 and verify it begins at BELOW_NORMAL (not stuck at NORMAL),
        //    then verify a late hurry for gen1 during job 2 STILL does not boost job 2,
        //    while a timely hurry for gen2 requests a boost for job 2 alone.
        //    Senders are declared after `worker` so an assertion panic drops them first
        //    and unblocks job 2 via `Disconnected` before `AheadWorker::drop` joins.
        let (after_stale_tx, after_stale_rx) = mpsc::channel();
        let (after_fresh_tx, after_fresh_rx) = mpsc::channel();
        let (j2_info_tx, j2_info_rx) = mpsc::channel();
        let (j2_after_stale_tx, j2_after_stale_rx) = mpsc::channel();
        let (j2_after_fresh_tx, j2_after_fresh_rx) = mpsc::channel();

        assert!(worker.ask_keyed(2, move || {
            let gen2 = current_worker_task_gen().expect("job 2 generation");
            // SAFETY: querying current thread priority.
            let p_start = unsafe { GetThreadPriority(GetCurrentThread()) };
            let _ = j2_info_tx.send((gen2, p_start));

            if after_stale_rx.recv_timeout(Duration::from_secs(5)).is_err() {
                return;
            }
            // SAFETY: querying current thread priority after stale hurry_for(gen1).
            let p_stale = unsafe { GetThreadPriority(GetCurrentThread()) };
            let _ = j2_after_stale_tx.send(p_stale);

            if after_fresh_rx.recv_timeout(Duration::from_secs(5)).is_err() {
                return;
            }
            // SAFETY: querying current thread priority after fresh hurry_for(gen2).
            let p_fresh = unsafe { GetThreadPriority(GetCurrentThread()) };
            let _ = j2_after_fresh_tx.send(p_fresh);
        }));

        let (gen2, p_start) = j2_info_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("job 2 must start");
        assert_ne!(gen1, gen2);
        assert_eq!(
            p_start, THREAD_PRIORITY_BELOW_NORMAL.0,
            "late hurry while idle must not leave worker at THREAD_PRIORITY_NORMAL"
        );

        assert!(
            !worker.hurry_for(gen1),
            "late hurry for gen1 during job 2 must be rejected"
        );
        assert_eq!(worker.priority.state.lock().unwrap().boost, Boost::Ready);
        let _ = after_stale_tx.send(());
        let p_stale = j2_after_stale_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("job 2 priority after stale hurry");
        assert_eq!(
            p_stale, THREAD_PRIORITY_BELOW_NORMAL.0,
            "late hurry for gen1 must not boost job 2"
        );

        assert!(
            worker.hurry_for(gen2),
            "timely hurry for active gen2 must be accepted"
        );
        assert_eq!(worker.priority.state.lock().unwrap().boost, expected_boost);
        let _ = after_fresh_tx.send(());
        let p_fresh = j2_after_fresh_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("job 2 priority after fresh hurry");
        assert_eq!(
            p_fresh, expected_priority,
            "fresh hurry must match the independent priority probe"
        );

        // 4. Subsequent job 3 must observe BELOW_NORMAL again.
        let (j3_tx, j3_rx) = mpsc::channel();
        assert!(worker.ask_keyed(3, move || {
            // SAFETY: querying current thread priority.
            let p3 = unsafe { GetThreadPriority(GetCurrentThread()) };
            let _ = j3_tx.send(p3);
        }));
        let p3 = j3_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("job 3 must complete");
        assert_eq!(
            p3, THREAD_PRIORITY_BELOW_NORMAL.0,
            "worker must restore THREAD_PRIORITY_BELOW_NORMAL after job 2 finishes"
        );

        worker.shutdown();
    }

    #[test]
    fn unwind_during_blocked_worker_job_joins_without_hanging() {
        use std::sync::mpsc;

        const SENTINEL: &str = "forced generation regression check failure";
        // Hang guards only: each wait returns as soon as the expected event happens.
        const HANG_GUARD: Duration = Duration::from_secs(60);

        let (worker_err_tx, worker_err_rx) = mpsc::channel();
        let (done_tx, done_rx) = mpsc::channel();

        let join = std::thread::spawn(move || {
            let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let worker = AheadWorker::start("larp-upload-ahead-unwind-test")
                    .expect("worker starts");
                let (entered_tx, entered_rx) = mpsc::channel();
                let (release_tx, release_rx) = mpsc::channel::<()>();

                assert!(worker.ask_keyed(1, move || {
                    let _ = entered_tx.send(());
                    let err = release_rx
                        .recv_timeout(HANG_GUARD)
                        .expect_err("release_tx must disconnect on unwind rather than send");
                    let _ = worker_err_tx.send(err);
                }));
                entered_rx
                    .recv_timeout(HANG_GUARD)
                    .expect("worker job must enter before forced panic");
                // Keep `release_tx` alive across the forced unwind so `release_tx` drops
                // immediately before `worker` drops and `AheadWorker::drop` joins cleanly.
                // `resume_unwind` starts unwinding without running the panic hook, so no
                // backtrace is captured and symbolised first, which with RUST_BACKTRACE set
                // on a loaded Windows runner can take longer than the job's wait.
                if std::hint::black_box(true) {
                    std::panic::resume_unwind(Box::new(SENTINEL));
                }
                drop(release_tx);
            }));
            let _ = done_tx.send(outcome);
        });

        let outcome = done_rx
            .recv_timeout(HANG_GUARD)
            .expect("unwind + AheadWorker::drop join must complete without hanging");
        join.join().expect("helper unwind thread must exit cleanly");

        let panic_err = outcome.expect_err("forced panic must unwind cleanly");
        let payload = panic_err
            .downcast_ref::<&'static str>()
            .copied()
            .or_else(|| panic_err.downcast_ref::<String>().map(String::as_str));
        assert_eq!(
            payload,
            Some(SENTINEL),
            "catch_unwind must catch the exact forced panic sentinel rather than an earlier setup failure"
        );

        let recv_err = worker_err_rx
            .recv_timeout(HANG_GUARD)
            .expect("worker job must observe release_rx result on unwind");
        assert_eq!(
            recv_err,
            mpsc::RecvTimeoutError::Disconnected,
            "blocked worker job must wake with Disconnected rather than timing out"
        );
    }

    #[test]
    fn worker_runtime_shutdown_is_scoped_to_registered_owner() {
        use std::sync::mpsc;

        let runtime = WorkerRuntime::new();
        let owner = runtime.claim_owner().expect("first host claims ownership");
        assert!(
            runtime.claim_owner().is_none(),
            "second owner claim on active runtime must be refused"
        );

        let (tx1, rx1) = mpsc::channel();
        assert!(runtime.ask_keyed("larp-upload-ahead-owner-test", 1, move || {
            let _ = tx1.send(());
        }));
        rx1.recv_timeout(Duration::from_secs(5))
            .expect("initial job runs on worker");
        assert!(runtime.is_worker_running());

        // Foreign owner token cannot shut down the runtime or disable work.
        let teardown_calls = AtomicUsize::new(0);
        let foreign = WorkerOwner {
            id: owner.id.wrapping_add(1),
        };
        assert!(
            !runtime.shutdown_for(foreign, || {
                teardown_calls.fetch_add(1, Ordering::Relaxed);
            }),
            "foreign owner must not shut down active runtime"
        );
        assert!(!runtime.is_shutdown());
        assert!(runtime.is_worker_running());
        assert_eq!(teardown_calls.load(Ordering::Relaxed), 0);

        let (tx2, rx2) = mpsc::channel();
        assert!(runtime.ask_keyed("larp-upload-ahead-owner-test", 2, move || {
            let _ = tx2.send(());
        }));
        rx2.recv_timeout(Duration::from_secs(5))
            .expect("worker still runs jobs after rejected foreign shutdown");

        // Registered owner shuts down and joins the worker and runs teardown once.
        assert!(runtime.shutdown_for(owner, || {
            teardown_calls.fetch_add(1, Ordering::Relaxed);
        }));
        assert!(runtime.is_shutdown());
        assert!(!runtime.is_worker_running());
        assert_eq!(teardown_calls.load(Ordering::Relaxed), 1);
        assert!(
            !runtime.ask_keyed("larp-upload-ahead-owner-test", 3, || {}),
            "jobs after real owner shutdown must be refused"
        );
    }
}
