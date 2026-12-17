//! Command allocators and command lists.
//!
//! The title's inlined code writes packets into a list only while its put
//! pointer is below a limit, and calls the list's method otherwise. Our
//! lists keep the pointer and every limit at zero, so every command reaches
//! the table as a call.
//!
//! Each list records onto a host command list as its methods are called
//! (decision 0007); draw state lives in `crate::draw`. Methods not
//! written yet log once with their caller, so a run lists what to do next.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::mem::offset_of;

use crate::object::{
    self, ALLOCATOR, E_INVALIDARG, HRESULT, Iid, LIST, Object, S_OK, Table, This, guid,
};
use crate::queue::Written;
use crate::resource::PAGEABLE_IIDS;

const ALLOCATOR_IIDS: [Iid; 4] = [
    guid(
        0x6102dee4,
        0xaf59,
        0x4b09,
        [0xb9, 0x99, 0xb4, 0x4d, 0x73, 0xf0, 0x9b, 0x24],
    ),
    PAGEABLE_IIDS[0],
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];

/// The list interfaces up to `ID3D12GraphicsCommandList6` (the table has
/// all their slots): those whose ids are the same as on PC, the console's
/// own List5 and List6 (the title asks for List6), then the
/// device child's.
const LIST_IIDS: [Iid; 10] = [
    guid(
        0x7116d91c,
        0xe7e4,
        0x47ce,
        [0xb8, 0xc6, 0xec, 0x81, 0x68, 0xf4, 0x37, 0xe5],
    ),
    guid(
        0x5b160d0f,
        0xac1b,
        0x4185,
        [0x8b, 0xa8, 0xb3, 0xae, 0x42, 0xa5, 0xa4, 0x55],
    ),
    guid(
        0x553103fb,
        0x1fe7,
        0x4557,
        [0xbb, 0x38, 0x94, 0x6d, 0x7d, 0x0e, 0x7c, 0xa7],
    ),
    guid(
        0x38c3e585,
        0xff17,
        0x412c,
        [0x91, 0x50, 0x4f, 0xc6, 0xf9, 0xd7, 0x2a, 0x28],
    ),
    guid(
        0x6fda83a7,
        0xb84c,
        0x4e38,
        [0x9a, 0xc8, 0xc7, 0xbd, 0x22, 0x01, 0x6b, 0x3d],
    ),
    guid(
        0x8754318e,
        0xd3a9,
        0x4541,
        [0x98, 0xcf, 0x64, 0x5b, 0x50, 0xdc, 0x48, 0x74],
    ),
    guid(
        0x55050859,
        0x4024,
        0x474c,
        [0x98, 0xcf, 0x64, 0x5b, 0x51, 0xdc, 0x48, 0x74],
    ),
    guid(
        0xc3827890,
        0x4024,
        0x474c,
        [0x98, 0xcf, 0x64, 0x5b, 0x51, 0xdc, 0x48, 0x74],
    ),
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];

#[repr(C)]
struct Allocator {
    object: Object,
    kind: u32,
}

/// The layout the title's inlined code reads.
#[repr(C)]
struct List {
    object: Object,
    kind: u32,
    /// The put pointer, then the plain, draw, API and unbiased API limits:
    /// all zero, so every inline check fails.
    put: [u64; 5],
    reserved: [u32; 64],
    /// State the inline code keeps for building packets; unused by us.
    graphics_root_headers: [u32; 128],
    compute_root_headers: [u32; 128],
    pipeline_shadow: [u32; 8],
    /// Newer titles' lists are larger: the title's state flush
    /// (title+0x32786) copies a pipeline's 32 bytes to +0x544..+0x564 and
    /// tests +0x548, so its layout runs past 0x560. Its size is unknown;
    /// this keeps our fields clear of whatever the title writes there.
    newer: [u32; 256],
    /// Ours, after the console layout: memory handed out by
    /// [`allocate_upload`], kept until the list is reset; the host list the
    /// calls record into (decision 0007), and the draw state the title set.
    uploads: std::sync::Mutex<Vec<Vec<u8>>>,
    has_uploads: std::sync::atomic::AtomicBool,
    host: Option<crate::host::HostList>,
    state: recording::State,
    /// The parts of the recording before `host`, in order, each closed: the
    /// list is cut at its waits for memory values ([`cut`]).
    earlier: Vec<Part>,
    /// The waits recorded before the first work of `host`: the queue stands
    /// at them before it runs `host`.
    gate: Vec<ValueWait>,
    /// A submission took the host side since the title last reset the
    /// list; then whether what it took did work besides the title's
    /// pipeline syncs (`crate::host::HostList::untouched`).
    taken: std::sync::atomic::AtomicBool,
    worked: std::sync::atomic::AtomicBool,
    /// The title's waits for earlier work (pipeline sync 0x420) recorded
    /// since its last reset ([`sync_wait`]).
    syncs: std::sync::atomic::AtomicU32,
    /// Open PIX `BeginEvent` names and overflow count currently active on this
    /// title list, kept when `pix::forward_enabled()` so host list splits
    /// (`cut` / `end_at_write`) preserve the event stack on the replacement host
    /// list and excess `EndEvent`s consume overflowed `BeginEvent`s first.
    open_events: std::sync::Mutex<OpenEvents>,
    /// Work units recorded into the current host list since its open or last
    /// length cut (`LARP_LIST_CUT`).
    cut_units: u32,
}

#[derive(Default)]
struct OpenEvents {
    names: Vec<String>,
    overflow: u32,
}

impl OpenEvents {
    fn clear(&mut self) {
        self.names.clear();
        self.overflow = 0;
    }
}

/// Dropped title lists' host lists, kept for the run with `LARP_COMMAND_MEMORY=keep` (the
/// default on an Intel card under Windows, [`keep_command_memory`]) so their command
/// memory is never released while other lists run. Empty on every other host.
static KEPT_DROPPED: std::sync::Mutex<Vec<Idle>> = std::sync::Mutex::new(Vec::new());

impl List {
    /// A closed recording moves to its submission as a unit. The title
    /// cannot reset this list until submission has taken both owners.
    fn take_recording(&mut self, host: &crate::host::HostList) -> (Vec<Vec<u8>>, crate::draw::State) {
        host.assert_closed();
        *self.has_uploads.get_mut() = false;
        let uploads = std::mem::take(self.uploads.get_mut().unwrap_or_else(|e| e.into_inner()));
        let state = std::mem::replace(self.state.get_mut(), spare_state());
        (uploads, state)
    }
}

impl Drop for List {
    fn drop(&mut self) {
        crate::dlssfg::discard_recording(std::ptr::from_ref(self).cast());
        if keep_command_memory() {
            let mut kept = Vec::new();
            if let Some(host) = self.host.take() {
                kept.push(Idle(host, 0));
            }
            for part in std::mem::take(&mut self.earlier) {
                kept.push(Idle(part.host, 0));
            }
            if !kept.is_empty() {
                KEPT_DROPPED.lock().unwrap_or_else(|e| e.into_inner()).extend(kept);
            }
        }
    }
}

/// One part of a title list cut at its waits: the waits the queue stands
/// at, then the host list that runs once they are met.
struct Part {
    waits: Vec<ValueWait>,
    host: crate::host::HostList,
}
const _: () = assert!(offset_of!(List, put) == 0x18);
const _: () = assert!(offset_of!(List, pipeline_shadow) + 32 == 0x560);

/// D3D12 gives an open command list to one recording thread at a time.
/// Submission borrows only closed lists and finishes or detaches their
/// state before Reset. The title synchronizes those handoffs. Keep this
/// cell !Sync: only the list entry points recover it from a title pointer.
mod recording {
    use std::cell::UnsafeCell;
    #[cfg(debug_assertions)]
    use std::sync::atomic::{AtomicBool, Ordering};

    #[derive(Default)]
    pub(super) struct State {
        value: UnsafeCell<crate::draw::State>,
        // Check the external exclusion contract in debug builds. In release
        // a plain flag still rejects recursive entry from a recording hook.
        #[cfg(debug_assertions)]
        busy: AtomicBool,
        #[cfg(not(debug_assertions))]
        busy: std::cell::Cell<bool>,
    }

    struct Borrow<'a>(&'a State);

    impl Drop for Borrow<'_> {
        fn drop(&mut self) {
            #[cfg(debug_assertions)]
            self.0.busy.store(false, Ordering::Relaxed);
            #[cfg(not(debug_assertions))]
            self.0.busy.set(false);
        }
    }

    impl State {
        pub(super) fn new(value: crate::draw::State) -> Self {
            Self { value: UnsafeCell::new(value), busy: Default::default() }
        }

        #[inline]
        pub(super) fn with<R>(&self, f: impl FnOnce(&mut crate::draw::State) -> R) -> R {
            #[cfg(debug_assertions)]
            debug_assert!(!self.busy.swap(true, Ordering::Relaxed), "overlapping command list state access");
            #[cfg(not(debug_assertions))]
            if self.busy.replace(true) {
                crate::host::fail(format_args!("command list: recursive access to draw state"));
            }
            let _borrow = Borrow(self);
            // SAFETY: State is !Sync, and the flag excludes reentry until
            // Borrow drops, including on unwind. The callback cannot return
            // a reference tied to this borrow.
            f(unsafe { &mut *self.value.get() })
        }

        pub(super) fn get_mut(&mut self) -> &mut crate::draw::State {
            self.value.get_mut()
        }

        #[cfg(test)]
        pub(super) fn is_busy(&self) -> bool {
            #[cfg(debug_assertions)]
            {
                self.busy.load(Ordering::Relaxed)
            }
            #[cfg(not(debug_assertions))]
            {
                self.busy.get()
            }
        }
    }
}

#[cfg(all(test, debug_assertions))]
#[test]
fn recording_state_rejects_reentry_and_releases_on_unwind() {
    let state = recording::State::default();
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        state.with(|_| state.with(|_| ()));
    }));
    assert!(result.is_err(), "a second mutable borrow must be refused");
    assert_eq!(state.with(|_| 7), 7, "the outer borrow was released");
}

/// Micro-benchmark comparing per-call `Mutex<draw::State>` locking (matching
/// `main`) against `recording::State` (`UnsafeCell` + release reentry flag)
/// across realistic draw-state recording calls:
/// `cargo test --release --locked -p larp-gpu --lib recording_state_throughput -- --ignored --nocapture`.
#[cfg(test)]
#[test]
#[ignore = "benchmark"]
fn recording_state_throughput() {
    const ROUNDS: usize = 5;
    const WARMUP_DRAWS: usize = 10_000;
    const DRAWS_PER_ROUND: usize = 250_000;
    const OPS_PER_DRAW: usize = 8;

    trait StateCell {
        fn with_used(&self, f: impl FnOnce(&mut crate::draw::State));
    }

    impl StateCell for std::sync::Mutex<crate::draw::State> {
        #[inline]
        fn with_used(&self, f: impl FnOnce(&mut crate::draw::State)) {
            let mut state = self.lock().unwrap_or_else(|e| e.into_inner());
            state.mark_used();
            f(&mut state);
        }
    }

    impl StateCell for recording::State {
        #[inline]
        fn with_used(&self, f: impl FnOnce(&mut crate::draw::State)) {
            self.with(|state| {
                state.mark_used();
                f(state);
            });
        }
    }

    #[inline(never)]
    fn rec_set_pipeline<S: StateCell>(cell: &S, pipeline: This) {
        cell.with_used(|s| s.set_pipeline(pipeline));
    }

    #[inline(never)]
    fn rec_set_table<S: StateCell>(cell: &S, slot: u32, handle: u64) {
        cell.with_used(|s| s.set_table(false, slot, handle));
    }

    #[inline(never)]
    fn rec_set_view<S: StateCell>(cell: &S, slot: u32, address: u64, size: u64) {
        cell.with_used(|s| s.set_view(false, slot, address, size));
    }

    #[inline(never)]
    fn rec_set_constants<S: StateCell>(cell: &S, slot: u32, values: &[u32], offset: u32) {
        cell.with_used(|s| s.set_constants(false, slot, values, offset));
    }

    #[inline(never)]
    fn rec_set_vertex_buffers<S: StateCell>(cell: &S, start: u32, views: &[crate::draw::VertexView]) {
        cell.with_used(|s| s.set_vertex_buffers(start, views));
    }

    #[inline(never)]
    fn rec_set_index_buffer<S: StateCell>(cell: &S, view: Option<&crate::draw::IndexView>) {
        cell.with_used(|s| s.set_index_buffer(view));
    }

    #[inline(never)]
    fn rec_set_quad_mask<S: StateCell>(cell: &S, mask: u64) {
        cell.with_used(|s| s.set_quad_mask(mask));
    }

    fn run_draws<S: StateCell>(cell: &S, draws: usize) -> std::time::Duration {
        let started = std::time::Instant::now();
        for step in 0..draws {
            let step = std::hint::black_box(step);
            let s = step as u32;
            let consts = [s, s.wrapping_add(1), s.wrapping_add(2), s.wrapping_add(3)];
            let vbs = [crate::draw::VertexView::default(); 2];
            let ib = crate::draw::IndexView::default();
            rec_set_pipeline(cell, (((step & 0x3f) + 1) * 64) as This);
            rec_set_table(cell, 0, 0x1000_0000 + ((step as u64 & 0xff) << 8));
            rec_set_view(cell, 1, 0x2000_0000 + ((step as u64 & 0xfff) << 8), 256);
            rec_set_view(cell, 2, 0x3000_0000 + ((step as u64 & 0xfff) << 8), 256);
            rec_set_constants(cell, 3, &consts, 0);
            rec_set_vertex_buffers(cell, 0, &vbs);
            rec_set_index_buffer(cell, Some(&ib));
            rec_set_quad_mask(cell, u64::MAX - (step as u64 & 3));
        }
        std::hint::black_box(cell);
        started.elapsed()
    }

    fn summarize(samples: &[f64]) -> (f64, f64, f64, f64) {
        let mut sorted = samples.to_vec();
        sorted.sort_by(f64::total_cmp);
        let median = sorted[sorted.len() / 2];
        let min = sorted[0];
        let max = sorted[sorted.len() - 1];
        (median, min, max, max - min)
    }

    let mutex_state = std::sync::Mutex::new(crate::draw::State::default());
    let recording_state = recording::State::default();

    let _ = run_draws(&mutex_state, WARMUP_DRAWS);
    let _ = run_draws(&recording_state, WARMUP_DRAWS);

    let ops_per_round = DRAWS_PER_ROUND * OPS_PER_DRAW;
    let is_release = !cfg!(debug_assertions);
    println!(
        "recording_state_throughput (release={is_release}, {ROUNDS} interleaved rounds x {DRAWS_PER_ROUND} draws x {OPS_PER_DRAW} ops = {ops_per_round} ops/round):"
    );

    let mut mutex_ns = Vec::with_capacity(ROUNDS);
    let mut recording_ns = Vec::with_capacity(ROUNDS);

    for round in 0..ROUNDS {
        let (m_dur, r_dur, order) = if round % 2 == 0 {
            let m = run_draws(&mutex_state, DRAWS_PER_ROUND);
            let r = run_draws(&recording_state, DRAWS_PER_ROUND);
            (m, r, "mutex->rec")
        } else {
            let r = run_draws(&recording_state, DRAWS_PER_ROUND);
            let m = run_draws(&mutex_state, DRAWS_PER_ROUND);
            (m, r, "rec->mutex")
        };
        let m_op = m_dur.as_secs_f64() * 1e9 / ops_per_round as f64;
        let r_op = r_dur.as_secs_f64() * 1e9 / ops_per_round as f64;
        let saved = m_op - r_op;
        let speedup = m_op / r_op;
        let pct = saved / m_op * 100.0;
        println!(
            "  round {} ({order}): mutex={m_op:.3} ns/op, recording={r_op:.3} ns/op, saved={saved:+.3} ns/op ({speedup:.2}x, {pct:+.1}%)",
            round + 1
        );
        mutex_ns.push(m_op);
        recording_ns.push(r_op);
    }

    let (m_med, m_min, m_max, m_spread) = summarize(&mutex_ns);
    let (r_med, r_min, r_max, r_spread) = summarize(&recording_ns);
    let med_saved = m_med - r_med;
    let med_draw_saved = med_saved * OPS_PER_DRAW as f64;
    let med_speedup = m_med / r_med;
    let med_pct = med_saved / m_med * 100.0;
    println!("  mutex     median={m_med:.3} ns/op (min={m_min:.3}, max={m_max:.3}, spread={m_spread:.3})");
    println!("  recording median={r_med:.3} ns/op (min={r_min:.3}, max={r_max:.3}, spread={r_spread:.3})");
    println!(
        "  delta     median saved={med_saved:+.3} ns/op ({med_draw_saved:+.2} ns/draw, {med_speedup:.2}x, {med_pct:+.1}%)"
    );
}

/// Runs `f` with the host list and draw state of a title list, if there
/// is a host GPU, marking the draw state dirty unless `reset` is skipping
/// a redundant clear on a recycled spare. Releases `List::state` before
/// returning `f`'s output so deferred drops (such as evicted spare bind
/// buffers) execute strictly off-lock.
#[inline]
fn with_state_on<R>(
    this: This,
    list: &crate::host::HostList,
    mark_used: bool,
    f: impl FnOnce(&crate::host::HostList, &mut crate::draw::State) -> R,
) -> R {
    #[cfg(feature = "diagnostics")]
    let started = std::time::Instant::now();
    // SAFETY: the title passes one of our lists.
    let state = unsafe { &(*this.cast::<List>()).state };
    let out = state.with(|state| {
        if mark_used {
            state.mark_used();
        }
        f(list, state)
    });
    #[cfg(feature = "diagnostics")]
    crate::copystat::recorded(started);
    out
}

#[inline]
fn with_state_raw<R>(
    this: This,
    mark_used: bool,
    f: impl FnOnce(&crate::host::HostList, &mut crate::draw::State) -> R,
) -> Option<R> {
    let list = host_list(this)?;
    Some(with_state_on(this, list, mark_used, f))
}

/// Runs `f` with the host list and draw state of a title list, if there
/// is a host GPU, draining any pending RT ordering first.
pub(crate) fn with_state(this: This, f: impl FnOnce(&crate::host::HostList, &mut crate::draw::State)) {
    with_work(this, f);
}

// State setters do not consume pending writes. Draws, dispatches and
// external upscalers drain them before binding and recording.
#[inline]
fn set_state(this: This, f: impl FnOnce(&crate::host::HostList, &mut crate::draw::State)) {
    let _ = with_state_raw(this, true, f);
}

#[inline]
fn with_work(this: This, f: impl FnOnce(&crate::host::HostList, &mut crate::draw::State)) {
    let Some(host) = host_list(this) else { return };
    crate::barriers::flush(host);
    with_state_on(this, host, true, f);
}

/// The submission of `lists` has run: each gives its descriptor tables'
/// slots back ([`crate::draw::State::tables_done`]). A list cut at waits
/// keeps them: its state goes with its last part.
pub(crate) fn tables_done(lists: &[This]) {
    for &this in lists {
        if this.is_null() {
            continue;
        }
        // SAFETY: the title passes our lists.
        let list = unsafe { &*this.cast::<List>() };
        if !waits_in(list) {
            if let Some(host) = &list.host {
                host.assert_closed();
            }
            list.state.with(crate::draw::State::tables_done);
        }
    }
}

/// The host lists a title list was recorded into, as the addresses the
/// host knows them by: its earlier parts, then the one it records in.
#[cfg(feature = "diagnostics")]
pub(crate) fn host_parts(this: This) -> Vec<usize> {
    use windows::core::Interface;
    if this.is_null() {
        return Vec::new();
    }
    // SAFETY: the title passes one of our lists, closed: nothing records
    // into it.
    let list = unsafe { &*this.cast::<List>() };
    (list.earlier.iter().map(|p| &p.host).chain(list.host.as_ref()))
        .map(|h| h.list.as_raw() as usize)
        .collect()
}

/// The host list behind a title list, if there is a host GPU.
pub(crate) fn host_list<'a>(this: This) -> Option<&'a crate::host::HostList> {
    let host = host_for_barriers(this)?;
    // Even a hook can record commands. Forget adjacency before handing
    // out the list, without inferring which stages the caller will run.
    host.after_full_barrier.store(false, std::sync::atomic::Ordering::Relaxed);
    Some(host)
}

/// Only BarrierX can consume the previous command's full synchronization.
fn host_for_barriers<'a>(this: This) -> Option<&'a crate::host::HostList> {
    if this.is_null() {
        return None;
    }
    // SAFETY: the title passes one of our lists.
    unsafe { (*this.cast::<List>()).host.as_ref() }
}

/// All the host lists a closed title list was recorded into, in order: its
/// earlier parts (cut at its value writes and waits), then its current
/// one. For a submission that runs them at once, which takes only lists
/// without waits.
pub(crate) fn host_lists_of<'a>(this: This) -> Vec<&'a crate::host::HostList> {
    if this.is_null() {
        return Vec::new();
    }
    // SAFETY: the title passes one of our lists, closed: nothing records
    // into it.
    let list = unsafe { &*this.cast::<List>() };
    list.earlier.iter().map(|p| &p.host).chain(list.host.as_ref()).collect()
}

/// Record RT work on a title list. The one recording thread owns the open
/// command stream. The callback reports whether it replaced the compute
/// bindings, so the state lock is only needed after the host calls.
pub(crate) fn with_recording(this: This, f: impl FnOnce(&crate::host::HostList) -> bool) -> Option<()> {
    if this.is_null() {
        return None;
    }
    // SAFETY: the title passes a command list, ours or not: an object whose first field is
    // its function table.
    let table = unsafe { this.cast::<*const ()>().read() };
    if table != LIST_FUNCTIONS.0.as_ptr().cast() && table != NEWER_LIST_FUNCTIONS.0.as_ptr().cast() {
        return None;
    }
    // SAFETY: one of our lists, by its table.
    let list = unsafe { &*this.cast::<List>() };
    let host = host_list(this)?;
    host.leave_mesh();
    Some(list.state.with(|state| {
        state.mark_used();
        // RT records its own scratch allocations outside the draw cursor.
        state.flush_scratch(host);
        if f(host) {
            state.host_compute_lost();
        }
    }))
}

/// The type the title made its list `this` with (a D3D12 command list type;
/// 0: the graphics queue's), if it is one of ours (its function table is
/// ours). The host's lists are all of one type, so only this tells which of
/// the title's queues runs it.
pub(crate) fn kind_of(this: This) -> Option<u32> {
    if this.is_null() {
        return None;
    }
    // SAFETY: the title passes a command list, ours or not: an object whose first field is
    // its function table.
    let table = unsafe { this.cast::<*const ()>().read() };
    if table != LIST_FUNCTIONS.0.as_ptr().cast() && table != NEWER_LIST_FUNCTIONS.0.as_ptr().cast() {
        return None;
    }
    // SAFETY: one of our lists, by its table; its type is fixed when it is made.
    Some(unsafe { (*this.cast::<List>()).kind })
}

/// The host side of a submitted list, taken from it: a queue that waits
/// for a fence runs it later, and the title may reset the list meanwhile.
/// With it go the upload memory and the dynamic descriptor slots its
/// commands name, kept until it has run.
pub(crate) struct Detached {
    host: crate::host::HostList,
    _uploads: Vec<Vec<u8>>,
    /// The recording's draw state; none with an earlier part of a list cut
    /// at waits (the state goes with the list's last part).
    _state: Option<crate::draw::State>,
}

impl Detached {
    #[cfg(test)]
    pub(crate) fn for_test(host: crate::host::HostList) -> Self {
        Self { host, _uploads: Vec::new(), _state: None }
    }

    pub(crate) fn host(&self) -> &crate::host::HostList {
        &self.host
    }
}

/// A host list that has run and waits to be used again, and the bytes of
/// upload memory it keeps.
struct Idle(crate::host::HostList, u64);

// SAFETY: D3D12 objects are free-threaded, and an idle list is touched by
// nobody until it is taken out again.
unsafe impl Send for Idle {}

/// Host lists that have run, given back (`crate::host::HostList::release_collecting`:
/// closed, holding no allocator): the host side of a list a queue held, or
/// of a part of a list cut at a wait, is taken from the title's list at its
/// submission, and the title's list needs another. Each was made new and
/// thrown away after its run: a hundred a frame in gameplay, each two
/// command allocators and two lists, and for four in ten a budget and an
/// argument buffer (one run: "104 host lists made 21.2 ms" a frame, and the
/// graphics kernel's time to free them).
static IDLE: std::sync::Mutex<(Vec<Idle>, u64)> = std::sync::Mutex::new((Vec::new(), 0));

/// The most host lists kept idle, and the most upload memory they may keep
/// between them (a list keeps no scratch chunks over a reset). The count is
/// above what a frame's flights hold at once, not a budget: a list dropped
/// here is made again at the next need, with its prelude's list and its
/// budget and argument buffers, and on Microsoft's runtime each
/// of those is an allocation of the graphics kernel's own, mapped into the
/// card's address space and unmapped again (one run, native Windows, at
/// 128: 45 host lists made a frame, 250 allocations a second, the card
/// running packets 8% of the time; under vkd3d-proton they are pieces of
/// larger allocations and 7 lists a frame were made).
const IDLE_MOST: (usize, u64) = (1024, 256 << 20);

/// Whether host command lists and their command memory are never released
/// (`LARP_COMMAND_MEMORY`, default `keep` on an Intel card under Windows,
/// `crate::host::is_intel`, `release` on every other host). By MaxiMaster3557's
/// cnf-larp-arc-b580 (`ed0a635e`), on Intel Arc Battlemage (`32.0.101.9175`) releasing
/// command lists or allocators that recorded title draws causes `0x8000...` GPU page
/// faults in other running lists (#2246). `crate::allocators` reads it too: its
/// threads' pools of reset allocators then keep every allocator given back.
pub(crate) fn keep_command_memory() -> bool {
    static KEEP: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *KEEP.get_or_init(|| {
        let keep = match std::env::var("LARP_COMMAND_MEMORY").ok().as_deref().map(str::trim) {
            Some("release" | "0" | "off") => false,
            Some("keep" | "1" | "on") => true,
            _ => crate::host::is_intel(),
        };
        if keep {
            tracing::warn!(
                "host lists and their command allocators are never released on this card: an Intel Arc card loses its device once command memory the title's draws were recorded into is released (LARP_COMMAND_MEMORY=release: as on other cards)"
            );
        }
        keep
    })
}

/// Work-unit cap per host list (`LARP_LIST_CUT`, default `256` on an Intel card under
/// Windows, `crate::host::is_intel`, `0` = no cut on every other host) so no host list /
/// allocator runs past the first 64 KiB piece of its command memory (the fork's
/// `ed0a635e`, as [`keep_command_memory`]). With 0, [`maybe_cut`] returns at once: a
/// title's list is recorded into the host lists it was before.
/// [`list_cut`]'s units from `LARP_LIST_CUT` and the host: a set value wins; else 256 on a
/// native-Windows Intel card that is not Alchemist, 0 otherwise. On an A750 (driver 9175) the
/// cut made ~514 host lists a frame and their closing and submission left the card idle ~80 ms
/// of 223; uncut, 180 lists, 121 ms (Arc VI's larp-on-arc `2d8404f`, no device loss).
fn list_cut_for(env: Option<&str>, intel: bool, xe_hpg: bool) -> u32 {
    match env.map(str::trim) {
        Some(v) => v.parse::<u32>().unwrap_or(0),
        None if intel && !xe_hpg => 256,
        None => 0,
    }
}

#[cfg(test)]
#[test]
fn alchemist_is_not_cut_battlemage_is_and_the_switch_wins() {
    assert_eq!(list_cut_for(None, true, true), 0, "Alchemist: no cut");
    assert_eq!(list_cut_for(None, true, false), 256, "other Intel (Battlemage): cut");
    assert_eq!(list_cut_for(None, false, false), 0, "not Intel: no cut");
    assert_eq!(list_cut_for(Some("256"), true, true), 256, "set value on Alchemist");
    assert_eq!(list_cut_for(Some("x"), true, false), 0, "unreadable: no cut");
}

fn list_cut() -> u32 {
    static UNITS: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *UNITS.get_or_init(|| {
        let units = list_cut_for(
            std::env::var("LARP_LIST_CUT").ok().as_deref(),
            crate::host::is_intel(),
            crate::host::is_intel_xe_hpg(),
        );
        if units > 0 {
            tracing::warn!(
                units,
                mesh = list_cut_mesh(),
                "title lists are cut into host lists of this many units (4 a draw, `mesh` a mesh dispatch, 1 a title call), so that none runs past the first piece of its command memory (LARP_LIST_CUT=0: not; LARP_LIST_CUT_MESH: a mesh dispatch's units)"
            );
        }
        units
    })
}

/// Units charged for a mesh dispatch / indirect mesh draw under [`list_cut`]
/// (`LARP_LIST_CUT_MESH`, default `8`).
fn list_cut_mesh() -> u32 {
    static UNITS: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *UNITS.get_or_init(|| {
        std::env::var("LARP_LIST_CUT_MESH")
            .ok()
            .and_then(|v| v.trim().parse::<u32>().ok())
            .filter(|&n| n > 0)
            .unwrap_or(8)
    })
}

static LONG_CUTS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Cuts title list `this` onto a fresh host list when recording `units` more
/// work would reach [`list_cut`], keeping each host list (and its dedicated
/// allocator under `LARP_ALLOCATOR_PER_LIST`) inside the first piece of its
/// command memory.
fn maybe_cut(this: This, units: u32) {
    let limit = list_cut();
    if limit == 0 || this.is_null() {
        return;
    }
    // SAFETY: the title passes one of our lists; a list is recorded by one
    // thread at a time and is not submitted while it records.
    let list = unsafe { &mut *this.cast_mut().cast::<List>() };
    let next = list.cut_units.saturating_add(units);
    if next < limit {
        list.cut_units = next;
        return;
    }
    let Some(current) = list.host.as_ref() else {
        return;
    };
    if current.untouched() {
        list.cut_units = units;
        return;
    }
    let Some(fresh) = fresh_list() else {
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| {
            tracing::warn!("command lists: no host list for cutting a long list (said once)");
        });
        return;
    };
    let open = crate::query::hand_over(current);
    close_part(current, &list.state);
    let total = LONG_CUTS.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
    if total <= 4 || total.is_power_of_two() {
        tracing::info!(
            parts = list.earlier.len() + 2,
            "a long list is cut into host lists (LARP_LIST_CUT), since the start: {total}"
        );
    }
    if let Some(done) = list.host.replace(fresh) {
        let waits = std::mem::take(&mut list.gate);
        list.earlier.push(Part { waits, host: done });
    }
    list.cut_units = units;
    if let Some(host) = list.host.as_ref() {
        host.rr.records_for(list.kind);
        list.state.get_mut().replay(host);
        crate::query::take_over(host, open);
        replay_open_pix_if(list, host, crate::pix::forward_enabled());
    }
}

/// Draw states of lists that have run, cleared (`State::clear`), for the
/// title's lists whose state goes with their submission ([`detach`]): a
/// state taken new there grew its vectors and maps again in every
/// recording. At most [`IDLE_MOST`]'s count of them.
static SPARE_STATES: std::sync::Mutex<Vec<crate::draw::State>> = std::sync::Mutex::new(Vec::new());

/// A cleared draw state ([`SPARE_STATES`]), or a new one.
fn spare_state() -> crate::draw::State {
    SPARE_STATES.lock().unwrap_or_else(|e| e.into_inner()).pop().unwrap_or_default()
}

/// A host list that has run and was given back ([`IDLE`]), if one is kept.
fn idle_list() -> Option<crate::host::HostList> {
    let mut idle = IDLE.lock().unwrap_or_else(|e| e.into_inner());
    let Idle(list, bytes) = idle.0.pop()?;
    idle.1 -= bytes;
    Some(list)
}

/// A host list open for recording on one of this thread's allocators (for
/// the part after a cut): one that has run, or a new one.
fn fresh_list() -> Option<crate::host::HostList> {
    match idle_list() {
        Some(list) => {
            list.open();
            Some(list)
        }
        None => crate::host::host().and_then(|h| {
            let mut list = h.new_list().ok()?;
            list.mark_title();
            Some(list)
        }),
    }
}

/// A closed host list on no allocator, for a title list whose host side a
/// submission takes: the title's next call on its list is a reset, which
/// opens it on the thread that records ([`reset`]). One that has run, or a
/// new one.
fn spare_list() -> Option<crate::host::HostList> {
    idle_list().or_else(|| {
        crate::host::host().and_then(|h| {
            let mut list = h.new_closed_list().ok()?;
            list.mark_title();
            Some(list)
        })
    })
}

/// The host sides of lists whose submission has run (submissions are
/// waited for; `ran` names the ones it ran, by their place in `lists`):
/// what they held is let go, as before, and the host lists are given back
/// (their allocators with them) and kept for [`fresh_list`] and
/// [`spare_list`].
pub(crate) fn recycle(lists: Vec<Detached>, ran: &[usize]) {
    let mut evicted = crate::host::RecycledBindBuffers::default();
    recycle_into(lists, ran, &mut evicted);
    drop(evicted);
}

/// [`recycle`] collecting evicted bind buffers into caller-owned `evicted`
/// (declared strictly outside any outer mutex) so COM resources drop off-lock
/// even on unwind.
pub(crate) fn recycle_into(
    lists: Vec<Detached>,
    ran: &[usize],
    evicted: &mut crate::host::RecycledBindBuffers,
) {
    let keep_all = keep_command_memory();
    if crate::perf_flags::opt_list_reuse() {
        let mut states = Vec::with_capacity(lists.len());
        let mut to_idle = Vec::with_capacity(lists.len());
        let idle_len = IDLE.lock().unwrap_or_else(|e| e.into_inner()).0.len();
        let mut projected = idle_len;
        for (i, Detached { host, _uploads, _state }) in lists.into_iter().enumerate() {
            if let Some(mut state) = _state {
                state.flush_scratch(&host);
                state.clear_for_recycle();
                states.push(state);
            }
            drop(_uploads);
            if !keep_all && !ran.contains(&i) {
                #[cfg(feature = "diagnostics")]
                crate::copystat::add(crate::copystat::C::HostListsNotRun, 1);
                continue;
            }
            if !keep_all && projected >= IDLE_MOST.0 {
                #[cfg(feature = "diagnostics")]
                crate::copystat::add(crate::copystat::C::HostListsOver, 1);
                continue;
            }
            host.release_collecting(evicted);
            let bytes = host.scratch_kept();
            to_idle.push((host, bytes));
            projected += 1;
        }
        if !states.is_empty() {
            let mut spare = SPARE_STATES.lock().unwrap_or_else(|e| e.into_inner());
            for state in states {
                if spare.len() < IDLE_MOST.0 {
                    spare.push(state);
                } else {
                    break;
                }
            }
        }
        if !to_idle.is_empty() {
            let mut idle = IDLE.lock().unwrap_or_else(|e| e.into_inner());
            for (host, bytes) in to_idle {
                if keep_all || (idle.0.len() < IDLE_MOST.0 && idle.1 + bytes <= IDLE_MOST.1) {
                    idle.0.push(Idle(host, bytes));
                    idle.1 += bytes;
                } else {
                    #[cfg(feature = "diagnostics")]
                    crate::copystat::add(crate::copystat::C::HostListsOver, 1);
                }
            }
        }
        return;
    }
    for (i, Detached { host, _uploads, _state }) in lists.into_iter().enumerate() {
        // The descriptor slots and the upload memory its commands named
        // (the state cleared as dropping it did, and kept for another).
        if let Some(mut state) = _state {
            state.flush_scratch(&host);
            state.clear_for_recycle();
            let mut spare = SPARE_STATES.lock().unwrap_or_else(|e| e.into_inner());
            if spare.len() < IDLE_MOST.0 {
                spare.push(state);
            }
        }
        drop(_uploads);
        if !keep_all && !ran.contains(&i) {
            #[cfg(feature = "diagnostics")]
            crate::copystat::add(crate::copystat::C::HostListsNotRun, 1);
            continue;
        }
        if !keep_all && IDLE.lock().unwrap_or_else(|e| e.into_inner()).0.len() >= IDLE_MOST.0 {
            #[cfg(feature = "diagnostics")]
            crate::copystat::add(crate::copystat::C::HostListsOver, 1);
            continue;
        }
        // As the title's reset does: what the list kept for its commands
        // goes; and its allocators' leases.
        host.release_collecting(evicted);
        let bytes = host.scratch_kept();
        let mut idle = IDLE.lock().unwrap_or_else(|e| e.into_inner());
        if keep_all || (idle.0.len() < IDLE_MOST.0 && idle.1 + bytes <= IDLE_MOST.1) {
            idle.0.push(Idle(host, bytes));
            idle.1 += bytes;
        } else {
            #[cfg(feature = "diagnostics")]
            crate::copystat::add(crate::copystat::C::HostListsOver, 1);
        }
    }
}

/// A wait for a memory value recorded into list `this`: the list is cut
/// there (`crate::queue`). On the console the queue runs the
/// list up to the wait, stands there until the value is in memory, and
/// runs on; the list's bottom-of-pipe writes before the wait are done by
/// then, and other queues may be waiting for exactly those. So the
/// recording is cut here: the host list so far is closed and kept as a
/// part of its own ([`Part`]), the title's calls record into a new host
/// list from here on, and the wait stands before that one. A submission
/// then gives the queue the parts in order ([`detach_parts`]).
///
/// A wait before any work (the first call after a reset, or a wait right
/// after another) cuts nothing: it joins the waits before the current
/// host list.
///
/// The host list after a wait begins with no barrier: what another queue
/// wrote before the value, ordered on the console by the signal and the
/// wait alone, ran in an earlier `ExecuteCommandLists` call, whose
/// completion orders it (`crate::barriers`, the module header).
///
/// A bottom-of-pipe value write that a queue may wait for ends its host
/// list too ([`end_at_write`]), so that a waiter goes behind what was
/// recorded before the write and nothing after it.
fn cut(this: This, wait: ValueWait) {
    cut_with(this, wait, crate::pix::forward_enabled(), fresh_list);
}

fn cut_with(
    this: This,
    wait: ValueWait,
    forward_pix: bool,
    make_fresh: impl FnOnce() -> Option<crate::host::HostList>,
) {
    waited_at(&wait);
    if this.is_null() {
        return;
    }
    // SAFETY: the title passes one of our lists; a list is recorded by one
    // thread at a time and is not submitted while it records.
    let list = unsafe { &mut *this.cast_mut().cast::<List>() };
    let Some(current) = list.host.as_ref() else {
        return;
    };
    if current.untouched() {
        list.gate.push(wait);
        return;
    }
    let Some(fresh) = make_fresh() else {
        // shortcut: without a new host list the wait stands before the part
        // it was recorded in.
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| tracing::warn!("command lists: no host list for the part after a wait; the wait moves to the part's start (said once)"));
        list.gate.push(wait);
        return;
    };
    // The title's queries open here go on in the next part.
    let open = crate::query::hand_over(current);
    close_part(current, &list.state);
    static CUTS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    if CUTS.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 4 {
        tracing::debug!(parts = list.earlier.len() + 2, "command lists: a list is cut at a wait for a memory value");
    }
    if let Some(done) = list.host.replace(fresh) {
        let waits = std::mem::replace(&mut list.gate, vec![wait]);
        list.earlier.push(Part { waits, host: done });
    }
    list.cut_units = 0;
    // What the title set so far, on the new host list.
    if let Some(host) = list.host.as_ref() {
        host.rr.records_for(list.kind);
        list.state.get_mut().replay(host);
        crate::query::take_over(host, open);
        replay_open_pix_if(list, host, forward_pix);
    }
}

/// The memory value waits have named, as the 8-byte words they read: a
/// bottom-of-pipe value write into one of them ends its host list
/// ([`end_at_write`]). The title waits for values in slots it keeps for
/// the purpose and writes them every frame (its cross-queue fences), so a
/// slot is named by the first frame's waits; a write into a slot no wait
/// has named yet counts when its flight has run, later than its place,
/// never earlier.
static WAITED: std::sync::Mutex<Option<std::collections::HashSet<u64>>> = std::sync::Mutex::new(None);

/// Notes the memory `wait` reads ([`WAITED`]).
fn waited_at(wait: &ValueWait) {
    let (address, bytes) = wait.place();
    if address == 0 {
        return;
    }
    let mut waited = WAITED.lock().unwrap_or_else(|e| e.into_inner());
    let words = waited.get_or_insert_with(Default::default);
    for word in (address as u64 & !7..address as u64 + bytes as u64).step_by(8) {
        words.insert(word);
    }
}

/// Whether a value wait has named any of the `bytes` at `address`
/// ([`WAITED`]).
fn waited(address: u64, bytes: usize) -> bool {
    let waited = WAITED.lock().unwrap_or_else(|e| e.into_inner());
    let Some(words) = waited.as_ref() else {
        return false;
    };
    (address & !7..address + bytes as u64).step_by(8).any(|word| words.contains(&word))
}

/// A bottom-of-pipe value write into memory a value wait has named
/// ([`WAITED`]), recorded into list `this`: on the console it is made when
/// the work recorded before it in the queue has run, and a queue waiting
/// for it goes on from there, while the work recorded after it runs on.
/// So the host list so far takes the write as its last thing, is closed
/// and kept as a part of its own ([`Part`], with no wait before the part
/// after it), and the title's calls record into a new host list from here
/// on, which takes what the title set so far, as at a wait ([`cut`]). The
/// submission sends the lists in groups, a fence signal behind each list
/// that ends at such a write (`crate::host::Host::submit`), and a queue
/// waiting for the value goes behind that signal.
///
/// With nothing recorded since a part that ended at a write, and no wait
/// between, the write joins that part: nothing lies between the two
/// places. Without a new host list the write stays in the host list it was
/// recorded in and counts when that one has run (said once, counted).
fn end_at_write(this: This, address: u64, what: Written, bytes: usize) {
    end_at_write_with(
        this,
        address,
        what,
        bytes,
        crate::pix::forward_enabled(),
        fresh_list,
    );
}

fn end_at_write_with(
    this: This,
    address: u64,
    what: Written,
    bytes: usize,
    forward_pix: bool,
    make_fresh: impl FnOnce() -> Option<crate::host::HostList>,
) {
    use crate::queues::{WRITE_ENDED, WRITE_JOINED, WRITE_NO_LIST, write};
    // SAFETY: the title passes one of our lists; a list is recorded by one
    // thread at a time and is not submitted while it records.
    let list = unsafe { &mut *this.cast_mut().cast::<List>() };
    let Some(current) = list.host.as_ref() else {
        return;
    };
    if list.gate.is_empty()
        && current.untouched()
        && let Some(last) = list.earlier.last()
        && last.host.ends_at_write()
    {
        defer_write_on(&last.host, address, what, bytes);
        write(WRITE_JOINED);
        return;
    }
    defer_write_on(current, address, what, bytes);
    let Some(fresh) = make_fresh() else {
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| {
            tracing::warn!(
                "command lists: no host list for the part after a bottom-of-pipe write; it counts when its list has run \
                 (said once)"
            )
        });
        write(WRITE_NO_LIST);
        return;
    };
    // The title's queries open here go on in the next part.
    let open = crate::query::hand_over(current);
    current.end_at_write();
    close_part(current, &list.state);
    static ENDS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    if ENDS.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 4 {
        tracing::debug!(
            parts = list.earlier.len() + 2,
            address = format_args!("{address:#x}"),
            "command lists: a host list ends at a bottom-of-pipe write a queue may wait for"
        );
    }
    if let Some(done) = list.host.replace(fresh) {
        let waits = std::mem::take(&mut list.gate);
        list.earlier.push(Part { waits, host: done });
    }
    list.cut_units = 0;
    // What the title set so far, on the new host list.
    if let Some(host) = list.host.as_ref() {
        host.rr.records_for(list.kind);
        list.state.get_mut().replay(host);
        crate::query::take_over(host, open);
        replay_open_pix_if(list, host, forward_pix);
    }
    write(WRITE_ENDED);
}

/// Whether title list `list` recorded a wait for a memory value: then a
/// submission gives it to its queue part by part ([`detach_parts`]).
fn waits_in(list: &List) -> bool {
    !list.gate.is_empty() || list.earlier.iter().any(|p| !p.waits.is_empty())
}

/// Whether list `this` recorded a wait for a memory value (with waits cut
/// into lists).
pub(crate) fn cut_list(this: This) -> bool {
    if this.is_null() {
        return false;
    }
    // SAFETY: one of our lists, closed and submitted: nothing records
    // into it.
    waits_in(unsafe { &*this.cast::<List>() })
}

/// What a queue is given for submitted lists that were cut at their waits:
/// the waits it stands at, the host lists it runs once they are met, and
/// the order those run in.
pub(crate) type Parts = Vec<(Vec<ValueWait>, Vec<Detached>, Vec<usize>)>;

/// Takes the host sides of the submitted `lists`, part by part ([`cut`]),
/// and leaves each list a closed host list for its next reset, as
/// [`detach`] does. What comes back is in the order the queue runs it: a
/// new entry starts at every part that has waits; host lists without
/// waits join the entry before them. The list's upload memory and draw
/// state (its dynamic descriptor slots) go with its last part, which runs
/// last.
/// shortcut: a list the submission names a second time runs again only if
/// it has no wait and its host lists are in the entry being filled;
/// otherwise the second naming is dropped (logged once).
pub(crate) fn detach_parts(lists: &[This]) -> Parts {
    let mut parts: Parts = vec![(Vec::new(), Vec::new(), Vec::new())];
    // The lists taken: where its host lists are (entry, places), or none
    // for a list with a wait.
    let mut seen: Vec<(This, Option<(usize, Vec<usize>)>)> = Vec::new();
    for &this in lists {
        if this.is_null() {
            continue;
        }
        if let Some((_, at)) = seen.iter().find(|(t, _)| *t == this) {
            match at {
                Some((entry, places)) if entry + 1 == parts.len() => parts[*entry].2.extend_from_slice(places),
                _ => {
                    static ONCE: std::sync::Once = std::sync::Once::new();
                    ONCE.call_once(|| {
                        tracing::warn!(
                            "command lists: a list named twice by a submission that waits for memory values runs once \
                             (said once)"
                        )
                    });
                }
            }
            continue;
        }
        let Some(fresh) = spare_list() else {
            continue;
        };
        // SAFETY: one of our lists, closed and submitted: nothing records
        // into it until the title resets it.
        let list = unsafe { &mut *this.cast_mut().cast::<List>() };
        let Some(host) = list.host.replace(fresh) else {
            continue;
        };
        taking(list, list.earlier.first().map_or(&host, |part| &part.host));
        let earlier = std::mem::take(&mut list.earlier);
        let gate = std::mem::take(&mut list.gate);
        list.cut_units = 0;
        let (uploads, state) = list.take_recording(&host);
        let single = gate.is_empty() && earlier.iter().all(|part| part.waits.is_empty());
        let mut pieces: Vec<(Vec<ValueWait>, Detached)> = earlier
            .into_iter()
            .map(|part| {
                (
                    part.waits,
                    Detached {
                        host: part.host,
                        _uploads: Vec::new(),
                        _state: None,
                    },
                )
            })
            .collect();
        pieces.push((
            gate,
            Detached {
                host,
                _uploads: uploads,
                _state: Some(state),
            },
        ));
        let mut places = Vec::new();
        for (waits, detached) in pieces {
            if !waits.is_empty() {
                parts.push((waits, Vec::new(), Vec::new()));
            }
            let entry = parts.len() - 1;
            let (_, taken, order) = &mut parts[entry];
            let place = taken.len();
            order.push(place);
            taken.push(detached);
            places.push(place);
        }
        seen.push((this, single.then(|| (parts.len() - 1, places))));
    }
    // (The first entry is empty if the first list begins with a wait.)
    parts.retain(|(_, taken, _)| !taken.is_empty());
    parts
}

/// A submission takes `host`, the first host list of title list `list`:
/// it is told what the title's list holds that the host lists do not show
/// ([`crate::host::Repeat`]). A list submitted again with no reset since
/// (the title's setup lists, recorded once) has a host side given back by
/// then, holding nothing (it is not run): what its first submission ran is
/// not run again, but its pipeline syncs are ([`crate::host::Host`]'s
/// submission).
fn taking(list: &List, host: &crate::host::HostList) {
    use std::sync::atomic::Ordering::Relaxed;
    let again = list.taken.swap(true, Relaxed);
    if !again {
        list.worked.store(!host.untouched(), Relaxed);
    }
    host.mark(crate::host::Repeat {
        syncs: list.syncs.load(Relaxed) > 0,
        again,
        worked: again && list.worked.load(Relaxed),
    });
}

/// Takes the host sides of submitted lists without waits for memory values
/// (each once, however often the submission names it) and leaves each list
/// a closed host list for its next reset ([`spare_list`]): what was taken,
/// and which of them run in what order. A list cut at its bottom-of-pipe
/// writes ([`end_at_write`]) gives its parts in order, its upload memory and
/// draw state going with the last.
pub(crate) fn detach(lists: &[This]) -> (Vec<Detached>, Vec<usize>) {
    take_in_order(lists, |this, taken| {
        let Some(fresh) = spare_list() else {
            return;
        };
        // SAFETY: one of our lists, closed and submitted: nothing records
        // into it until the title resets it.
        let list = unsafe { &mut *this.cast_mut().cast::<List>() };
        let Some(host) = list.host.replace(fresh) else {
            return;
        };
        taking(list, list.earlier.first().map_or(&host, |part| &part.host));
        let earlier = std::mem::take(&mut list.earlier);
        list.cut_units = 0;
        let (uploads, state) = list.take_recording(&host);
        taken.extend(earlier.into_iter().map(|part| Detached {
            host: part.host,
            _uploads: Vec::new(),
            _state: None,
        }));
        taken.push(Detached {
            host,
            _uploads: uploads,
            _state: Some(state),
        });
    })
}

/// What `take` adds for each of `lists`, and the order it runs in: `take`
/// is asked once per list, however often the list is named, and adds the
/// list's parts one after another; each naming runs all of them. Null lists
/// are left out, and one `take` added nothing for is asked again where it is
/// named again.
fn take_in_order<T>(lists: &[This], mut take: impl FnMut(This, &mut Vec<T>)) -> (Vec<T>, Vec<usize>) {
    let mut taken: Vec<T> = Vec::with_capacity(lists.len());
    let mut order = Vec::with_capacity(lists.len());
    // The lists taken: where in `taken` their parts begin, and how many.
    let mut seen: Vec<(This, usize, usize)> = Vec::with_capacity(lists.len());
    for &this in lists {
        if this.is_null() {
            continue;
        }
        if let Some(&(_, start, len)) = seen.iter().find(|(t, ..)| *t == this) {
            order.extend(start..start + len);
            continue;
        }
        let start = taken.len();
        take(this, &mut taken);
        let len = taken.len() - start;
        if len > 0 {
            order.extend(start..start + len);
            seen.push((this, start, len));
        }
    }
    (taken, order)
}

#[cfg(test)]
mod take_in_order_tests {
    use super::{This, take_in_order};

    /// A title list's address (never read).
    fn list(n: usize) -> This {
        (n * 0x1000) as This
    }

    /// The parts of list `n` as `n * 10 + part`, `parts[n]` of them.
    fn run(named: &[usize], parts: &[usize]) -> (Vec<usize>, Vec<usize>, Vec<usize>) {
        let lists: Vec<This> = named.iter().map(|&n| list(n)).collect();
        let mut asked = Vec::new();
        let (taken, order) = take_in_order(&lists, |this, taken: &mut Vec<usize>| {
            let n = this as usize / 0x1000;
            asked.push(n);
            taken.extend((0..parts[n]).map(|part| n * 10 + part));
        });
        (taken, order, asked)
    }

    #[test]
    fn a_list_named_twice_is_taken_once_and_runs_twice() {
        let (taken, order, asked) = run(&[1, 2, 1], &[0, 1, 1]);
        assert_eq!(asked, [1, 2]);
        assert_eq!(taken, [10, 20]);
        assert_eq!(order, [0, 1, 0]);
    }

    #[test]
    fn a_cut_list_named_twice_runs_all_its_parts_in_order_each_time() {
        // List 2 is three parts, between and behind lists of one and two.
        let (taken, order, asked) = run(&[1, 2, 3, 2, 3], &[0, 1, 3, 2]);
        assert_eq!(asked, [1, 2, 3]);
        assert_eq!(taken, [10, 20, 21, 22, 30, 31]);
        assert_eq!(order, [0, 1, 2, 3, 4, 5, 1, 2, 3, 4, 5]);
    }

    #[test]
    fn null_lists_are_left_out() {
        let (taken, order, asked) = run(&[0, 2, 0, 1], &[9, 1, 1]);
        assert_eq!(asked, [2, 1], "a null list is never asked for");
        assert_eq!(taken, [20, 10]);
        assert_eq!(order, [0, 1]);
        assert_eq!(run(&[0, 0], &[9]), (vec![], vec![], vec![]));
        assert_eq!(run(&[], &[]), (vec![], vec![], vec![]));
    }

    #[test]
    fn a_list_with_no_spare_for_it_is_left_out_and_asked_again() {
        // No spare host list at the first ask of list 1; there is one later.
        let mut spares = [false, true, true].into_iter();
        let (taken, order) = take_in_order(&[list(1), list(2), list(1), list(1)], |this, taken: &mut Vec<usize>| {
            if spares.next().expect("asked once more than there are lists to take") {
                taken.push(this as usize / 0x1000);
            }
        });
        assert_eq!(taken, [2, 1]);
        assert_eq!(order, [0, 1, 1]);
    }
}

pub(crate) extern "system" fn create_allocator(
    _: This,
    kind: u32,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    let allocator = Box::new(Allocator {
        object: Object::new(&ALLOCATOR_FUNCTIONS),
        kind,
    });
    object::hand_out(ALLOCATOR, allocator, iid, &ALLOCATOR_IIDS, out)
}

/// Lists start open, as in D3D12.
pub(crate) extern "system" fn create_list(
    _: This,
    _nodes: u32,
    kind: u32,
    allocator: This,
    pipeline: This,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    new_list(kind, allocator, pipeline, iid, out)
}

/// The console's list creation: type, flags, node mask and barrier batch
/// size in a description.
#[repr(C)]
#[derive(Debug)]
pub(crate) struct ListDesc {
    kind: u32,
    flags: u32,
    nodes: u32,
    barrier_batch: u32,
}

pub(crate) extern "system" fn create_list_x(
    _: This,
    desc: *const ListDesc,
    allocator: This,
    pipeline: This,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    tracing::debug!(?desc, "command lists: console command list made");
    new_list(desc.kind, allocator, pipeline, iid, out)
}

/// `pipeline` is the list's initial pipeline (null: none), bound until the
/// title sets another, as after a reset.
fn new_list(
    kind: u32,
    allocator: This,
    pipeline: This,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    if allocator.is_null() {
        return E_INVALIDARG;
    }
    tracing::debug!(kind, "command lists: made");
    let list = Box::new(List {
        object: if crate::device::newer() {
            Object::new(&NEWER_LIST_FUNCTIONS)
        } else {
            Object::new(&LIST_FUNCTIONS)
        },
        kind,
        put: [0; 5],
        reserved: [0; 64],
        graphics_root_headers: [0; 128],
        compute_root_headers: [0; 128],
        pipeline_shadow: [0; 8],
        newer: [0; 256],
        uploads: Default::default(),
        has_uploads: Default::default(),
        host: crate::host::host().and_then(|h| match h.new_list() {
            Ok(mut list) => {
                list.mark_title();
                list.rr.records_for(kind);
                Some(list)
            }
            Err(e) => {
                tracing::warn!(error = %e, "command lists: no host command list");
                None
            }
        }),
        state: {
            let mut state = crate::draw::State::default();
            state.set_pipeline(pipeline);
            recording::State::new(state)
        },
        earlier: Vec::new(),
        gate: Vec::new(),
        taken: std::sync::atomic::AtomicBool::new(false),
        worked: std::sync::atomic::AtomicBool::new(false),
        syncs: std::sync::atomic::AtomicU32::new(0),
        open_events: std::sync::Mutex::new(OpenEvents::default()),
        cut_units: 0,
    });
    object::hand_out(LIST, list, iid, &LIST_IIDS, out)
}

extern "system" fn allocator_query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    let found = object::is(iid, &ALLOCATOR_IIDS).then_some(this);
    object::answer(ALLOCATOR, iid, found, out)
}
extern "system" fn allocator_release(this: This) -> u32 {
    object::release_boxed::<Allocator>(this)
}
/// Nothing is recorded, so there is nothing to free.
extern "system" fn allocator_reset(_: This) -> HRESULT {
    S_OK
}

extern "system" fn list_query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    object::answer(LIST, iid, object::is(iid, &LIST_IIDS).then_some(this), out)
}
extern "system" fn list_release(this: This) -> u32 {
    object::release_boxed::<List>(this)
}
extern "system" fn list_type(this: This) -> u32 {
    // SAFETY: `this` is one of our lists.
    unsafe { (*this.cast::<List>()).kind }
}

/// Every split and the final Close publish the used scratch prefix before
/// handing the closed part to submission (including its prelude).
fn close_part(host: &crate::host::HostList, state: &recording::State) {
    state.with(|state| state.flush_scratch(host));
    host.close();
    host.assert_closed();
}

extern "system" fn close(this: This) -> HRESULT {
    let _zone = larp_tracy::zone!("list: close");
    if let Some(host) = host_list(this) {
        crate::descriptor::host::clear_list_memo(std::ptr::from_ref(host) as usize);
        // SAFETY: host_list found the live title list being closed.
        close_part(host, unsafe { &(*this.cast::<List>()).state });
    }
    S_OK
}
extern "system" fn reset(this: This, allocator: This, pipeline: This) -> HRESULT {
    if allocator.is_null() {
        return E_INVALIDARG;
    }
    larp_tracy::title_thread_name("title: records lists");
    recording_priority();
    let _zone = larp_tracy::zone!("list: reset");
    crate::dlssfg::discard_recording(this);
    // Every submission of the list has run (submissions are waited for).
    // The parts of a recording that was cut and never submitted go with it
    // (a submission takes the parts it runs).
    let kind = {
        // SAFETY: the title passes one of our lists, and neither records
        // into it nor submits it during its reset.
        let list = unsafe { &mut *this.cast_mut().cast::<List>() };
        if std::mem::take(list.has_uploads.get_mut()) {
            list.uploads.get_mut().unwrap_or_else(|e| e.into_inner()).clear();
        }
        list.earlier.clear();
        list.gate.clear();
        list.taken.store(false, std::sync::atomic::Ordering::Relaxed);
        list.worked.store(false, std::sync::atomic::Ordering::Relaxed);
        list.syncs.store(0, std::sync::atomic::Ordering::Relaxed);
        list.open_events
            .get_mut()
            .unwrap_or_else(|e| e.into_inner())
            .clear();
        list.cut_units = 0;
        list.kind
    };
    let mut evicted = crate::host::RecycledBindBuffers::default();
    with_state_raw(this, false, |host, state| {
        crate::descriptor::host::clear_list_memo(std::ptr::from_ref(host) as usize);
        state.flush_scratch(host);
        host.reset(&mut evicted);
        host.rr.records_for(kind);
        crate::cardzones::own(host, crate::cardzones::START);
        state.reset(pipeline);
    });
    drop(evicted);
    S_OK
}

/// The title's recording threads (`LARP_OPT_RECORD_PRIORITY`, opt-in): a
/// thread that resets one of the title's lists, below
/// `THREAD_PRIORITY_HIGHEST`, is raised to it for as long as the setting
/// asks, and put back to the priority it had when it no longer does.
///
/// The title runs its fourteen job threads at `HIGHEST` and the threads
/// that record its lists at `NORMAL`. On the console each has a processor
/// of its own; on a host with fewer cores than the title keeps busy (an
/// 8-core Ryzen 7 3700X: the process held ~92% of all 16 hardware threads
/// in the city) the scheduler lets any ready job thread go first, and the
/// long recording tasks at the end of a frame wait. Measured there
/// (RTX 3080), two distinct runs: an A/B/A/B run reading frame time
/// against draws gave 2.3 ms less a frame (+-0.45), and the later city
/// `ab`-mode run gave -3.6 ms (+-0.5) on 8 cores and -6.1 ms (+-0.5) on
/// 6 cores. Different scenes and protocols, same direction: the gain is
/// in the holes between submissions, with GPU busy unchanged. Only the recording threads are touched: a thread already at
/// `HIGHEST` or above (the render thread) is left as it is, and nothing is
/// ever lowered below where it was.
///
/// `1` (or `on`) raises them for the run; `ab` switches the setting at
/// every frame-rate line of the log, which then says which way the frames
/// above it ran, for an A/B measurement in one run; unset, `0` or anything
/// else leaves every thread as the title made it.
///
/// The `ab` switch is lazy per thread, like the raise itself: a thread
/// follows at its next list reset, so one that stops recording while
/// raised stays at `HIGHEST` into the next (`off`) segment until it next
/// resets a list. The segments are therefore not perfectly clean — a
/// thread that went quiet mid-segment carries its raised priority over
/// the boundary — and an `ab` table should be read with that in mind
/// (the same caveat #3751 documented for its off windows).
///
/// Off Windows this is a silent no-op: the setting is never read there
/// ([`crate::perf_flags::opt_record_priority`] reports 0), so no thread is
/// raised, named or logged.
fn recording_priority() {
    let mode = crate::perf_flags::opt_record_priority();
    if mode == 0 {
        return;
    }
    let want = record_priority_wanted(mode, RECORD_PRIORITY_PHASE.load(std::sync::atomic::Ordering::Relaxed));
    #[cfg(not(windows))]
    let _ = want;
    #[cfg(windows)]
    {
        use std::cell::Cell;
        use windows::Win32::System::Threading::{
            GetCurrentThread, GetCurrentThreadId, GetThreadPriority, SetThreadPriority, THREAD_PRIORITY,
            THREAD_PRIORITY_HIGHEST,
        };
        /// Not looked at yet.
        const UNSEEN: i32 = i32::MIN;
        /// At `HIGHEST` or above already, or its priority unreadable: left
        /// as it is for the run.
        const LEFT: i32 = i32::MAX;
        thread_local! {
            /// `UNSEEN`, `LEFT`, or the priority the thread had when it was
            /// raised.
            static RAISED_FROM: Cell<i32> = const { Cell::new(UNSEEN) };
            /// Whether this thread was named in the log yet.
            static NAMED: Cell<bool> = const { Cell::new(false) };
        }
        RAISED_FROM.with(|from| {
            let was = from.get();
            if was == LEFT || (!want && was == UNSEEN) {
                return;
            }
            // SAFETY: the pseudo-handle of this thread.
            unsafe {
                let thread = GetCurrentThread();
                if want && was == UNSEEN {
                    // `THREAD_PRIORITY_ERROR_RETURN` is i32::MAX: left alone.
                    let now = GetThreadPriority(thread);
                    let raised = now < THREAD_PRIORITY_HIGHEST.0
                        && SetThreadPriority(thread, THREAD_PRIORITY_HIGHEST).is_ok();
                    from.set(if raised { now } else { LEFT });
                    // Once a thread (eight at most): which threads these
                    // are, for a trace of the scheduler beside the log.
                    if !NAMED.with(|n| n.replace(true)) {
                        tracing::info!(
                            thread = GetCurrentThreadId(),
                            priority = now,
                            "recording threads: a thread that records the title's lists {}",
                            if raised { "raised to HIGHEST" } else { "left as it is" },
                        );
                    }
                } else if !want && was != UNSEEN && SetThreadPriority(thread, THREAD_PRIORITY(was)).is_ok() {
                    from.set(UNSEEN);
                }
            }
        });
    }
}

/// `LARP_OPT_RECORD_PRIORITY=ab`: whether the recording threads run raised
/// until the next frame-rate line.
static RECORD_PRIORITY_PHASE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);

/// Whether the recording threads are to run raised now ([`recording_priority`]),
/// for a setting `mode` ([`crate::perf_flags::opt_record_priority`]) at `ab`
/// phase `phase`. Pure — the caller loads the phase from
/// `RECORD_PRIORITY_PHASE` — so the tests below pass a phase instead of
/// mutating shared state and cannot race each other under the parallel
/// test runner.
fn record_priority_wanted(mode: u8, phase: bool) -> bool {
    match mode {
        0 => false,
        1 => true,
        _ => phase,
    }
}

#[cfg(test)]
mod record_priority_tests {
    use super::record_priority_wanted;

    #[test]
    fn unset_never_raises() {
        // The `ab` phase must not leak into a setting that does not ask for it.
        assert!(!record_priority_wanted(0, false));
        assert!(!record_priority_wanted(0, true));
    }

    #[test]
    fn on_always_raises() {
        assert!(record_priority_wanted(1, false));
        assert!(record_priority_wanted(1, true));
    }

    #[test]
    fn ab_follows_the_frame_rate_lines() {
        assert!(!record_priority_wanted(2, false));
        assert!(record_priority_wanted(2, true));
    }

    /// Off Windows the setting is inert end to end: the read seams report 0
    /// without reading it, `record_priority_wanted` is false at both `ab`
    /// phases, and `record_priority_line()` returns before it can flip
    /// `RECORD_PRIORITY_PHASE`. With the setting unset the inert and the
    /// live paths would look alike anyway (mode 0 either way); this pins the
    /// gate so a later change cannot make the mode nonzero off Windows, or
    /// let the line flip the phase unconditionally.
    #[cfg(not(windows))]
    #[test]
    fn inert_off_windows() {
        assert_eq!(crate::perf_flags::opt_record_priority(), 0);
        assert_eq!(crate::perf_flags::record_priority_if_read(), 0);
        assert!(!record_priority_wanted(0, false));
        assert!(!record_priority_wanted(0, true));
        super::record_priority_line();
        assert!(
            super::RECORD_PRIORITY_PHASE.load(std::sync::atomic::Ordering::Relaxed),
            "the `ab` phase starts raised; an inert line must leave it"
        );
    }
}

/// At each frame-rate line of the log: with `LARP_OPT_RECORD_PRIORITY=ab`,
/// says how the recording threads ran over its frames and switches for the
/// next ones (each thread follows at its next list reset). Off Windows the
/// mode is always 0, so this never switches and never says anything.
pub(crate) fn record_priority_line() {
    if crate::perf_flags::record_priority_if_read() != 2 {
        return;
    }
    let was = RECORD_PRIORITY_PHASE.fetch_xor(true, std::sync::atomic::Ordering::Relaxed);
    tracing::info!(
        "recording threads (LARP_OPT_RECORD_PRIORITY=ab): {} over the frames of the line above, {} from now",
        if was { "raised" } else { "as the title made them" },
        if was { "as the title made them" } else { "raised" },
    );
}

/// A resource barrier as titles pass it: type, flags, then a resource and
/// either a subresource and two states (transition) or a second resource
/// (aliasing). The same layout as the host's.
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct Barrier {
    kind: u32,
    flags: u32,
    first: This,
    second: u64,
    last: u64,
}

enum LegacyBarrierHost<T, H> {
    Null,
    Owned(This, H),
    Twin(This, T),
}

/// Resolves a legacy aliasing (`kind == 1`) or UAV (`kind == 2`) barrier to
/// host resource pointers and commits list retention (`hold_twin` / `hold_owned`)
/// only if every non-null resource on the barrier resolves.
fn resolve_legacy_barrier<T, H>(
    b: &Barrier,
    mut resolve: impl FnMut(This, bool) -> Option<LegacyBarrierHost<T, H>>,
    mut hold_twin: impl FnMut(T),
    mut hold_owned: impl FnMut(H),
) -> Option<Barrier> {
    let mut commit = |resolved: Option<LegacyBarrierHost<T, H>>, fallback: This| -> This {
        match resolved {
            None => fallback,
            Some(LegacyBarrierHost::Null) => std::ptr::null(),
            Some(LegacyBarrierHost::Owned(ptr, owned)) => {
                hold_owned(owned);
                ptr
            }
            Some(LegacyBarrierHost::Twin(ptr, twin)) => {
                hold_twin(twin);
                ptr
            }
        }
    };
    match b.kind {
        1 => {
            let first = if b.first.is_null() { None } else { Some(resolve(b.first, false)?) };
            let second = if b.second == 0 { None } else { Some(resolve(b.second as This, false)?) };
            Some(Barrier {
                first: commit(first, b.first),
                second: commit(second, std::ptr::null()) as u64,
                ..*b
            })
        }
        2 => {
            let first = if b.first.is_null() { None } else { Some(resolve(b.first, true)?) };
            Some(Barrier {
                first: commit(first, b.first),
                ..*b
            })
        }
        _ => None,
    }
}

/// The barrier on host resources, or `None` if it names a resource the host
/// GPU does not have (buffers so far), or is a transition of a texture:
/// recorded here as the texture barrier it stands for
/// (`crate::barriers::title_transition`).
fn host_barrier(list: &crate::host::HostList, b: &Barrier) -> Option<Barrier> {
    use windows::core::Interface;
    if b.kind == 0 {
        // A split barrier's first half: its second half transitions.
        const BEGIN_ONLY: u32 = 1;
        if b.flags & BEGIN_ONLY != 0 {
            return None;
        }
        if crate::resource::host_side(b.first).is_some() {
            let (subresource, before) = (b.second as u32, (b.second >> 32) as u32);
            crate::barriers::title_transition(list, b.first as usize, subresource, before, b.last as u32);
        }
        return None;
    }
    // A title texture's host texture is named by enhanced barriers alone
    // (`crate::barriers`): a legacy barrier that names one names no
    // resource on the host. A texture of the layer's own (an object at a
    // loaded handle) or a depth texture's colour twin is retained on the
    // host list until reset so the host resource outlives any title release.
    let resolve = |r: This, prefer_twin: bool| -> Option<
        LegacyBarrierHost<
            std::sync::Arc<crate::resource::Twin>,
            std::sync::Arc<crate::resource::HostTexture>,
        >,
    > {
        let (copy, twin) = crate::resource::host_side(r)?;
        if prefer_twin
            && let Some(twin) = twin
        {
            #[cfg(feature = "diagnostics")]
            let _ = crate::resource::twin_resource(r);
            return Some(LegacyBarrierHost::Twin(
                twin.colour.texture.as_raw().cast_const().cast(),
                twin,
            ));
        }
        if copy.rest().is_some() {
            Some(LegacyBarrierHost::Owned(
                copy.texture.as_raw().cast_const().cast(),
                copy,
            ))
        } else {
            Some(LegacyBarrierHost::Null)
        }
    };
    resolve_legacy_barrier(
        b,
        resolve,
        |twin| list.holds_twin(&twin),
        |copy| list.hold(Box::new(copy)),
    )
}

/// An unordered access barrier on every resource: earlier shader writes
/// finish before later work reads or writes.
const UAV_BARRIER: Barrier = Barrier {
    kind: 2,
    flags: 0,
    first: std::ptr::null(),
    second: 0,
    last: 0,
};

/// Returns the console's barrier "actions" (none).
extern "system" fn barrier(this: This, count: u32, barriers: *const Barrier) -> u32 {
    let _zone = larp_tracy::zone_fine!("list: barrier");
    maybe_cut(this, 1);
    if let Some(list) = host_list(this)
        && !barriers.is_null()
    {
        list.leave_mesh();
        crate::barriers::flush(list);
        // SAFETY: the title passes `count` barriers.
        let barriers = unsafe { std::slice::from_raw_parts(barriers, count as usize) };
        let mut host: Vec<Barrier> = barriers
            .iter()
            .filter_map(|b| host_barrier(list, b))
            .collect();
        // Buffers have host copies, not resources the barrier can name:
        // a barrier on one waits for every shader write before it.
        if barriers.iter().any(|b| {
            b.kind != 1 && !b.first.is_null() && crate::resource::buffer_bytes(b.first).is_some()
        }) {
            host.push(UAV_BARRIER);
            #[cfg(feature = "diagnostics")]
            crate::copystat::add(crate::copystat::C::WaitsForBuffers, 1);
        }
        if !host.is_empty() {
            list.noted_barrier();
            #[cfg(feature = "diagnostics")]
            crate::barriers::other_barrier(list);
            use windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_BARRIER;
            const _: () = assert!(size_of::<Barrier>() == size_of::<D3D12_RESOURCE_BARRIER>());
            // SAFETY: the same layout; borrowed resource pointers, never
            // released through this slice.
            let host = unsafe {
                std::slice::from_raw_parts(
                    host.as_ptr().cast::<D3D12_RESOURCE_BARRIER>(),
                    host.len(),
                )
            };
            // SAFETY: an open list and live resources.
            unsafe { list.list.ResourceBarrier(host) };
        }
    }
    0
}

/// A command of the title's about to be recorded into the list uses
/// title texture `resource` in a way that needs legacy state `state`
/// (`crate::host::HostList::uses`): nothing for a resource with no host
/// texture.
#[cfg_attr(feature = "diagnostics", track_caller)]
pub(crate) fn uses(list: &crate::host::HostList, resource: This, state: u32) {
    if let Some((copy, _)) = crate::resource::host_side(resource) {
        list.uses(resource, &copy, state);
    }
}

const COPY_DEST: u32 = 0x400;
const COPY_SOURCE: u32 = 0x800;

/// `len` bytes at `offset` of a title buffer, if they are inside it.
fn buffer_range(buffer: This, offset: u64, len: u64) -> Option<*mut u8> {
    let (data, size) = crate::resource::buffer_bytes(buffer)?;
    let end = offset.checked_add(len)?;
    if end > size {
        tracing::warn!(offset, len, size, "copies: a range reaches outside its buffer");
        return None;
    }
    // SAFETY: inside the buffer, checked above.
    Some(unsafe { data.add(offset as usize) })
}

/// A GPU copy of the title's, `len` bytes from title address `src` to
/// `dst`, of which a side is memory the GPU owns
/// (`crate::regions::owned`), or whose source lies in a buffer object of
/// `crate::bufobj`'s class: recorded where the list stands, on the card,
/// from the source's host copy into the destination's. A side the GPU does
/// not own is handled as a shader's read or write of its copy: the source
/// brought up to date from title memory before the lists, the destination
/// declared written and put back into title memory after the submission. A
/// buffer object's copy holds the object's bytes as they were at the
/// recording (its first use uploads them; `tex_cmd_copy`'s staging buffer
/// is released right after the copy is recorded). False otherwise: the copy
/// is done in title memory at submission, as before.
fn copy_owned(list: &crate::host::HostList, dst: u64, src: u64, len: u64) -> bool {
    let n = len as usize;
    // A buffer object of the class as the destination leaves it first: the
    // copy then finds its mirrored copy.
    crate::bufobj::destination(dst as usize, n);
    // The fed heap (`crate::heapfeed`) as either side: its card buffer holds
    // what the card wrote there, and a copy into it made in title memory
    // would not reach it.
    // A piece (`crate::pieces`) as either side: its bytes are on the card
    // only.
    let owned_side = crate::regions::owned(dst as usize, n)
        || crate::regions::owned(src as usize, n)
        || crate::heapfeed::holds(dst, len)
        || crate::heapfeed::holds(src, len)
        || crate::pieces::holds(dst, len)
        || crate::pieces::holds(src, len);
    if len == 0 || !(owned_side || crate::bufobj::in_one(src as usize, n)) {
        // Partly over a taken buffer (`crate::wcheap`): made in title
        // memory, whose bytes there are not the GPU's (counted).
        if len > 0 && (crate::regions::touches_taken(dst as usize, n) || crate::regions::touches_taken(src as usize, n)) {
            crate::regions::refused(crate::regions::Refused::CopyPart, dst as usize, n);
        }
        return false;
    }
    let (Some(from), Some(to), Some(host)) =
        (crate::shadow::find(src, len), crate::shadow::find(dst, len), crate::host::host())
    else {
        // Only a buffer object's source: done in title memory, which holds
        // its bytes.
        if !owned_side {
            return false;
        }
        crate::regions::refused(crate::regions::Refused::Copy, dst as usize, n);
        return true;
    };
    if from.left(src) < len || to.left(dst) < len {
        if !owned_side {
            return false;
        }
        crate::regions::refused(crate::regions::Refused::Copy, dst as usize, n);
        return true;
    }
    from.refresh(list, src, len, crate::askwhy::Ask::sized(crate::askwhy::Who::CopySource, len));
    to.refresh(list, dst, len, crate::askwhy::Ask::sized(crate::askwhy::Who::CopyDest, len));
    to.gpu_writes(list, dst, len);
    let (at, into) = (from.offset(src), to.offset(dst));
    #[cfg(feature = "diagnostics")]
    if owned_side {
        crate::regions::on_card(dst as usize, src as usize, n);
        list.note_op(|| format!("title copy {src:#x} -> {dst:#x} ({len:#x} bytes) on the card, memory the GPU owns"));
    } else {
        list.note_op(|| format!("title copy {src:#x} -> {dst:#x} ({len:#x} bytes) on the card, from a buffer object's copy"));
    }
    crate::barriers::wait(list, crate::barriers::Wait::CopyBefore);
    // SAFETY: an open list; the ranges lie in the live buffers (checked
    // above), which the list keeps.
    unsafe {
        if std::sync::Arc::ptr_eq(&from, &to) {
            // One buffer: through one of the list's own.
            use windows::Win32::Graphics::Direct3D12::{D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE};
            let Some(through) = host.uav_buffer(crate::hostmem::Pool::Bind, len) else {
                crate::regions::refused(crate::regions::Refused::Copy, dst as usize, n);
                return true;
            };
            list.list.CopyBufferRegion(&through, 0, &from.buffer, at, len);
            list.list.ResourceBarrier(&[crate::host::transition(
                &through,
                D3D12_RESOURCE_STATE_COPY_DEST,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            )]);
            crate::barriers::wait(list, crate::barriers::Wait::CopyBetween);
            list.list.CopyBufferRegion(&to.buffer, into, &through, 0, len);
            list.keep(&through);
        } else {
            list.list.CopyBufferRegion(&to.buffer, into, &from.buffer, at, len);
        }
    }
    crate::barriers::wait(list, crate::barriers::Wait::CopyAfter);
    true
}

/// Buffer to buffer: both are host memory, copied at submission (on the
/// card where a side is memory the GPU owns, [`copy_owned`]).
extern "system" fn copy_buffer_region(
    this: This,
    dst: This,
    dst_offset: u64,
    src: This,
    src_offset: u64,
    len: u64,
) {
    let _zone = larp_tracy::zone_fine!("list: copy buffer region");
    maybe_cut(this, 1);
    if let Some(list) = host_list(this)
        && let Some(to) = buffer_range(dst, dst_offset, len)
        && let Some(from) = buffer_range(src, src_offset, len)
    {
        list.leave_mesh();
        crate::barriers::flush(list);
        if !crate::rt::size_copied(list, to as usize, from as usize, len)
            && !copy_owned(list, to as u64, from as u64, len)
        {
            list.defer_copy(to, from, len as usize, crate::host::StepFrom::CopyRegion);
        }
    }
}

/// Whether one of two resources is a target in a stand-in format and the
/// other is not ([`crate::resource::target_format`]): their texels differ
/// in size, so the host cannot copy between them (logged once).
fn unlike(dst: This, src: This) -> bool {
    let unlike = crate::resource::stands_in(dst) != crate::resource::stands_in(src);
    if unlike {
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| {
            tracing::warn!(?dst, ?src, "copies: a copy between a stand-in target and title-format texels skipped (said once)")
        });
    }
    unlike
}

extern "system" fn copy_resource(this: This, dst: This, src: This) {
    let _zone = larp_tracy::zone_fine!("list: copy resource");
    use windows::core::Interface;
    maybe_cut(this, 1);
    let Some(list) = host_list(this) else {
        return;
    };
    list.leave_mesh();
    crate::barriers::flush(list);
    if let (Some(to), Some(from)) = (
        crate::resource::host_resource(dst),
        crate::resource::host_resource(src),
    ) {
        if to.as_raw() == from.as_raw() || unlike(dst, src) {
            return;
        }
        // A source the title fills holds what its statements put there
        // (diagnostics: a use before any, counted).
        #[cfg(feature = "diagnostics")]
        if crate::texture::title_written(from) {
            crate::texture::used(src);
        }
        uses(list, dst, COPY_DEST);
        uses(list, src, COPY_SOURCE);
        crate::texture::host_written(dst);
        #[cfg(feature = "diagnostics")]
        list.note_op(|| format!("copy resource {src:?} to {dst:?}"));
        // SAFETY: an open list and live textures.
        unsafe { list.list.CopyResource(to, from) };
    } else if let (Some((to, a)), Some((from, b))) = (
        crate::resource::buffer_bytes(dst),
        crate::resource::buffer_bytes(src),
    ) && !copy_owned(list, to as u64, from as u64, a.min(b))
    {
        list.defer_copy(to, from, a.min(b) as usize, crate::host::StepFrom::CopyResource);
    }
}

extern "system" fn copy_resource_x(this: This, dst: This, src: This, _flags: u32) {
    copy_resource(this, dst, src);
}

/// A copy location as titles pass it, laid out as the host's: a resource,
/// then a subresource index (type 0) or a placed footprint (type 1).
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct CopyLocation {
    resource: This,
    kind: u32,
    footprint: crate::resource::PlacedFootprint,
}

/// Subresource index encoded in `CopyLocation` when `kind == 0`
/// (`D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX`).
fn copy_location_subresource(location: &CopyLocation) -> Option<u32> {
    (location.kind == 0).then_some(location.footprint.offset as u32)
}

/// Whether copying from `src_subresource` (`source_box`) to `dst_subresource`
/// at `(x, y, z)` on the same texture must be skipped: full-subresource copies
/// (`None`), degenerate/empty boxes (`min >= max`), or overlapping regions on
/// the same subresource.
fn same_subresource_copy_conflicts(
    dst_subresource: u32,
    src_subresource: u32,
    x: u32,
    y: u32,
    z: u32,
    source_box: Option<[u32; 6]>,
) -> bool {
    if dst_subresource != src_subresource {
        return false;
    }
    let Some([left, top, front, right, bottom, back]) = source_box else {
        return true;
    };
    if left >= right || top >= bottom || front >= back {
        return true;
    }
    let overlaps_1d = |src_min: u32, src_max: u32, dst_min: u32| -> bool {
        let extent = u64::from(src_max - src_min);
        let dst_max = u64::from(dst_min) + extent;
        u64::from(src_min) < dst_max && u64::from(dst_min) < u64::from(src_max)
    };
    overlaps_1d(left, right, x)
        && overlaps_1d(top, bottom, y)
        && overlaps_1d(front, back, z)
}

/// Storage block byte size and square texel extent for a texture format.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct BlockLayout {
    bytes: u64,
    dim: u64,
}

/// How a texture-to-texture `CopyTextureRegion` between two formats executes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TextureCopyRoute {
    Direct,
    Staged(BlockLayout),
    Incompatible,
}

/// Validated footprints, normalized source box, and buffer size for a staged
/// cross-format texture copy.
#[derive(Debug, Clone, Copy, PartialEq)]
struct StagedCopyPlan {
    src_footprint: windows::Win32::Graphics::Direct3D12::D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
    dst_footprint: windows::Win32::Graphics::Direct3D12::D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
    src_box: Option<windows::Win32::Graphics::Direct3D12::D3D12_BOX>,
    buffer_bytes: u64,
}

/// D3D12 casting family key for `CopyTextureRegion` compatibility: `A8_UNORM`
/// (`65`) is its own family rather than `R8_TYPELESS` (`60`).
fn copy_format_family(format: u32) -> u32 {
    if format == 65 {
        65
    } else {
        crate::resource::family(format)
    }
}

/// Storage block byte size and square texel extent for single-plane PC DXGI
/// formats (`1..=115`, excluding multi-planar depth-stencil and 2x1 packed RGB).
fn copy_format_block(format: u32) -> Option<BlockLayout> {
    if format > 115 || matches!(format, 19..=22 | 44..=47 | 68 | 69) {
        return None;
    }
    let (bytes, dim) = crate::resource::element(format)?;
    Some(BlockLayout { bytes, dim })
}

/// Resolves a single-plane `_TYPELESS` DXGI format to a concrete typed format
/// in the same casting family for `D3D12_SUBRESOURCE_FOOTPRINT::Format`.
fn concrete_copy_format(format: u32) -> u32 {
    match format {
        1 => 3,   // R32G32B32A32_TYPELESS -> R32G32B32A32_UINT
        5 => 7,   // R32G32B32_TYPELESS -> R32G32B32_UINT
        9 => 11,  // R16G16B16A16_TYPELESS -> R16G16B16A16_UNORM
        15 => 17, // R32G32_TYPELESS -> R32G32_UINT
        23 => 24, // R10G10B10A2_TYPELESS -> R10G10B10A2_UNORM
        27 => 28, // R8G8B8A8_TYPELESS -> R8G8B8A8_UNORM
        33 => 35, // R16G16_TYPELESS -> R16G16_UNORM
        39 => 41, // R32_TYPELESS -> R32_FLOAT
        48 => 49, // R8G8_TYPELESS -> R8G8_UNORM
        53 => 56, // R16_TYPELESS -> R16_UNORM
        60 => 61, // R8_TYPELESS -> R8_UNORM
        70 => 71, // BC1_TYPELESS -> BC1_UNORM
        73 => 74, // BC2_TYPELESS -> BC2_UNORM
        76 => 77, // BC3_TYPELESS -> BC3_UNORM
        79 => 80, // BC4_TYPELESS -> BC4_UNORM
        82 => 83, // BC5_TYPELESS -> BC5_UNORM
        90 => 87, // B8G8R8A8_TYPELESS -> B8G8R8A8_UNORM
        92 => 88, // B8G8R8X8_TYPELESS -> B8G8R8X8_UNORM
        94 => 95, // BC6H_TYPELESS -> BC6H_UF16
        97 => 98, // BC7_TYPELESS -> BC7_UNORM
        other => other,
    }
}

/// Classifies a texture-to-texture `CopyTextureRegion` between `src_format` and
/// `dst_format`: same-family and native uncompressed <-> BC copies stay on the
/// direct path, incompatible families with matching block layout stage through
/// an intermediate buffer, and mismatched block sizes are counted as
/// incompatible and kept on the direct path.
fn texture_copy_route(src_format: u32, dst_format: u32) -> TextureCopyRoute {
    if src_format == 0 || dst_format == 0 {
        return TextureCopyRoute::Incompatible;
    }
    if src_format == dst_format || copy_format_family(src_format) == copy_format_family(dst_format) {
        return TextureCopyRoute::Direct;
    }
    match (copy_format_block(src_format), copy_format_block(dst_format)) {
        (Some(src), Some(dst)) if src == dst => TextureCopyRoute::Staged(src),
        // D3D12 natively supports reinterpreting between uncompressed and BC
        // formats of matching block byte width (e.g. R32G32B32A32 <-> BC7).
        (Some(src), Some(dst)) if src.bytes == dst.bytes => TextureCopyRoute::Direct,
        (Some(_), Some(_)) => TextureCopyRoute::Incompatible,
        // Multi-planar depth-stencil / video formats keep direct host handling.
        _ => TextureCopyRoute::Direct,
    }
}

/// Texel `[width, height, depth]` of subresource `sub` of `desc`, or `None` if
/// `desc` is not a 1D/2D/3D texture or `sub` is out of range.
fn texture_subresource_extent(
    desc: &windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_DESC,
    sub: u32,
) -> Option<[u32; 3]> {
    use windows::Win32::Graphics::Direct3D12::{
        D3D12_RESOURCE_DIMENSION_TEXTURE1D, D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        D3D12_RESOURCE_DIMENSION_TEXTURE3D,
    };
    if desc.Width == 0 || desc.Height == 0 || desc.MipLevels == 0 || desc.DepthOrArraySize == 0 {
        return None;
    }
    let is_1d = desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE1D;
    let is_2d = desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D;
    let is_3d = desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D;
    if !is_1d && !is_2d && !is_3d {
        return None;
    }
    let mips = u32::from(desc.MipLevels);
    let slices = if is_3d { 1 } else { u32::from(desc.DepthOrArraySize) };
    let total = mips.checked_mul(slices)?;
    if sub >= total {
        return None;
    }
    let mip = sub % mips;
    let w = u32::try_from(desc.Width.checked_shr(mip)?.max(1)).ok()?;
    let h = if is_1d {
        1
    } else {
        desc.Height.checked_shr(mip)?.max(1)
    };
    let d = if is_3d {
        u32::from(desc.DepthOrArraySize).checked_shr(mip)?.max(1)
    } else {
        1
    };
    Some([w, h, d])
}

/// Validates dimensions, block alignment, and subresource bounds for staging a
/// cross-format texture copy through an intermediate buffer.
fn plan_staged_texture_copy(
    dst_desc: &windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_DESC,
    dst_sub: u32,
    dst_origin: [u32; 3],
    src_desc: &windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_DESC,
    src_sub: u32,
    source_box: Option<[u32; 6]>,
    block: BlockLayout,
) -> Option<StagedCopyPlan> {
    use windows::Win32::Graphics::Direct3D12::{
        D3D12_BOX, D3D12_PLACED_SUBRESOURCE_FOOTPRINT, D3D12_RESOURCE_DESC,
        D3D12_RESOURCE_DIMENSION_TEXTURE1D, D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL,
        D3D12_SUBRESOURCE_FOOTPRINT, D3D12_TEXTURE_DATA_PITCH_ALIGNMENT,
    };
    use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT;

    if block.bytes == 0 || block.dim == 0 {
        return None;
    }
    if src_desc.SampleDesc.Count > 1 || dst_desc.SampleDesc.Count > 1 {
        return None;
    }
    if block.dim > 1
        && (src_desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE1D
            || dst_desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE1D)
    {
        return None;
    }
    let [src_w, src_h, src_d] = texture_subresource_extent(src_desc, src_sub)?;
    let [dst_w, dst_h, dst_d] = texture_subresource_extent(dst_desc, dst_sub)?;
    let block_u32 = u32::try_from(block.dim).ok()?;
    let src_aligned_w = src_w.checked_next_multiple_of(block_u32)?;
    let src_aligned_h = src_h.checked_next_multiple_of(block_u32)?;
    let dst_aligned_w = dst_w.checked_next_multiple_of(block_u32)?;
    let dst_aligned_h = dst_h.checked_next_multiple_of(block_u32)?;

    if !dst_origin[0].is_multiple_of(block_u32) || !dst_origin[1].is_multiple_of(block_u32) {
        return None;
    }

    let align_edge = |edge: u32, mip_extent: u32, aligned_extent: u32| -> Option<u32> {
        if edge > aligned_extent {
            return None;
        }
        if edge.is_multiple_of(block_u32) {
            Some(edge)
        } else if edge == mip_extent {
            Some(aligned_extent)
        } else {
            None
        }
    };

    let (copy_w, copy_h, copy_d, src_box) = match source_box {
        None => (src_aligned_w, src_aligned_h, src_d, None),
        Some([left, top, front, right, bottom, back]) => {
            if left >= right || top >= bottom || front >= back {
                return None;
            }
            if !left.is_multiple_of(block_u32) || !top.is_multiple_of(block_u32) || back > src_d {
                return None;
            }
            let aligned_right = align_edge(right, src_w, src_aligned_w)?;
            let aligned_bottom = align_edge(bottom, src_h, src_aligned_h)?;
            let copy_w = aligned_right.checked_sub(left)?;
            let copy_h = aligned_bottom.checked_sub(top)?;
            let copy_d = back.checked_sub(front)?;
            let normalized = if left == 0
                && top == 0
                && front == 0
                && aligned_right == src_aligned_w
                && aligned_bottom == src_aligned_h
                && back == src_d
            {
                None
            } else {
                Some(D3D12_BOX {
                    left,
                    top,
                    front,
                    right: aligned_right,
                    bottom: aligned_bottom,
                    back,
                })
            };
            (copy_w, copy_h, copy_d, normalized)
        }
    };

    if dst_origin[0].checked_add(copy_w)? > dst_aligned_w
        || dst_origin[1].checked_add(copy_h)? > dst_aligned_h
        || dst_origin[2].checked_add(copy_d)? > dst_d
    {
        return None;
    }

    let src_fmt = u32::try_from(src_desc.Format.0).ok()?;
    let dst_fmt = u32::try_from(dst_desc.Format.0).ok()?;
    let is_depth = |desc: &D3D12_RESOURCE_DESC, fmt: u32| {
        desc.Flags.contains(D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL) || matches!(fmt, 40 | 55)
    };
    if (is_depth(src_desc, src_fmt) || is_depth(dst_desc, dst_fmt))
        && (src_box.is_some()
            || dst_origin != [0, 0, 0]
            || copy_w != dst_aligned_w
            || copy_h != dst_aligned_h
            || copy_d != dst_d)
    {
        return None;
    }

    let blocks_x = u64::from(copy_w) / block.dim;
    let blocks_y = u64::from(copy_h) / block.dim;
    let row_bytes = blocks_x.checked_mul(block.bytes)?;
    let row_pitch_u64 =
        row_bytes.checked_next_multiple_of(u64::from(D3D12_TEXTURE_DATA_PITCH_ALIGNMENT))?;
    let row_pitch = u32::try_from(row_pitch_u64).ok()?;
    let total_rows = blocks_y.checked_mul(u64::from(copy_d))?;
    let buffer_bytes = row_pitch_u64.checked_mul(total_rows)?;
    if buffer_bytes == 0 || buffer_bytes > isize::MAX as u64 {
        return None;
    }

    let make_footprint = |fmt: u32| D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
        Offset: 0,
        Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
            Format: DXGI_FORMAT(concrete_copy_format(fmt) as i32),
            Width: copy_w,
            Height: copy_h,
            Depth: copy_d,
            RowPitch: row_pitch,
        },
    };
    Some(StagedCopyPlan {
        src_footprint: make_footprint(src_fmt),
        dst_footprint: make_footprint(dst_fmt),
        src_box,
        buffer_bytes,
    })
}

struct TextureCopySide<'a> {
    title: This,
    host: &'a windows::Win32::Graphics::Direct3D12::ID3D12Resource,
    desc: &'a windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_DESC,
    subresource: u32,
}

/// Counts of cross-format texture copy routing outcomes since the previous
/// periodic report line.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub(crate) struct StagedTextureCopyStats {
    pub(crate) staged: u64,
    pub(crate) refused: u64,
    pub(crate) no_buffer: u64,
    pub(crate) incompatible: u64,
}

const STAGED_COPY_STAGED: usize = 0;
const STAGED_COPY_REFUSED: usize = 1;
const STAGED_COPY_NO_BUFFER: usize = 2;
const STAGED_COPY_INCOMPATIBLE: usize = 3;

static STAGED_COPY_COUNTS: [std::sync::atomic::AtomicU64; 4] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 4];

fn record_staged_copy(counter: usize) {
    STAGED_COPY_COUNTS[counter].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

/// Takes and zeroes the accumulated cross-format texture copy counters.
pub(crate) fn take_staged_texture_copy_stats() -> StagedTextureCopyStats {
    use std::sync::atomic::Ordering::Relaxed;
    StagedTextureCopyStats {
        staged: STAGED_COPY_COUNTS[STAGED_COPY_STAGED].swap(0, Relaxed),
        refused: STAGED_COPY_COUNTS[STAGED_COPY_REFUSED].swap(0, Relaxed),
        no_buffer: STAGED_COPY_COUNTS[STAGED_COPY_NO_BUFFER].swap(0, Relaxed),
        incompatible: STAGED_COPY_COUNTS[STAGED_COPY_INCOMPATIBLE].swap(0, Relaxed),
    }
}

fn format_staged_texture_copy_line(stats: StagedTextureCopyStats) -> Option<String> {
    (stats != StagedTextureCopyStats::default()).then(|| {
        format!(
            "  cross-format texture copies since the last line: {} staged, {} refused, {} no-buffer, {} incompatible (kept direct)",
            stats.staged, stats.refused, stats.no_buffer, stats.incompatible,
        )
    })
}

/// Logs periodic cross-format texture copy counters when any occurred since the
/// last report line.
pub(crate) fn staged_texture_copy_line() {
    if let Some(line) = format_staged_texture_copy_line(take_staged_texture_copy_stats()) {
        tracing::info!("{line}");
    }
}

fn note_refused_staged_texture_copy(
    src_format: i32,
    dst_format: i32,
    src_sub: u32,
    dst_sub: u32,
    dst_origin: [u32; 3],
    source_box: Option<[u32; 6]>,
) {
    record_staged_copy(STAGED_COPY_REFUSED);
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        tracing::warn!(
            src_format,
            dst_format,
            src_sub,
            dst_sub,
            ?dst_origin,
            ?source_box,
            "copies: invalid cross-format staged texture copy kept on direct path (said once)"
        );
    });
}

fn note_no_buffer_staged_texture_copy(bytes: u64, src_format: i32, dst_format: i32) {
    record_staged_copy(STAGED_COPY_NO_BUFFER);
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        tracing::warn!(
            bytes,
            src_format,
            dst_format,
            "copies: cross-format staged texture copy buffer allocation failed; kept on direct path (said once)"
        );
    });
}

fn note_incompatible_texture_copy(src_format: u32, dst_format: u32) {
    record_staged_copy(STAGED_COPY_INCOMPATIBLE);
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        tracing::warn!(
            src_format,
            dst_format,
            "copies: incompatible cross-format texture copy kept on direct path (said once)"
        );
    });
}

/// Plans a staged cross-format texture copy, allocates its intermediate buffer
/// with `allocate`, and invokes `record` if both succeed. Returns `true` when
/// staged, or `false` after counting `refused` or `no_buffer` so the caller can
/// fall back to direct `CopyTextureRegion`.
fn try_stage_cross_format_texture_copy<B>(
    dst_desc: &windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_DESC,
    dst_sub: u32,
    dst_origin: [u32; 3],
    src_desc: &windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_DESC,
    src_sub: u32,
    source_box: Option<[u32; 6]>,
    block: BlockLayout,
    allocate: impl FnOnce(u64) -> Option<B>,
    record: impl FnOnce(&StagedCopyPlan, B),
) -> bool {
    let Some(plan) = plan_staged_texture_copy(
        dst_desc,
        dst_sub,
        dst_origin,
        src_desc,
        src_sub,
        source_box,
        block,
    ) else {
        note_refused_staged_texture_copy(
            src_desc.Format.0,
            dst_desc.Format.0,
            src_sub,
            dst_sub,
            dst_origin,
            source_box,
        );
        return false;
    };
    let Some(through) = allocate(plan.buffer_bytes) else {
        note_no_buffer_staged_texture_copy(
            plan.buffer_bytes,
            src_desc.Format.0,
            dst_desc.Format.0,
        );
        return false;
    };
    record_staged_copy(STAGED_COPY_STAGED);
    record(&plan, through);
    true
}

/// Copies a subresource region between two incompatible-family textures of the
/// same block layout (`BC3 <-> BC7`, `BC1 <-> BC4`, etc.) via a transient
/// device-local intermediate buffer retained until list reset after GPU completion.
/// Returns `true` when the staged copy was recorded, or `false` after counting
/// `refused` / `no_buffer` so the caller falls back to direct `CopyTextureRegion`.
fn stage_cross_format_texture_copy(
    list: &crate::host::HostList,
    dst: TextureCopySide<'_>,
    dst_origin: [u32; 3],
    src: TextureCopySide<'_>,
    source_box: Option<[u32; 6]>,
    block: BlockLayout,
) -> bool {
    use windows::Win32::Graphics::Direct3D12::{
        D3D12_BOX, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_DEST,
        D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_TEXTURE_COPY_LOCATION,
        D3D12_TEXTURE_COPY_LOCATION_0, D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
        D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
    };

    try_stage_cross_format_texture_copy(
        dst.desc,
        dst.subresource,
        dst_origin,
        src.desc,
        src.subresource,
        source_box,
        block,
        |bytes| crate::host::host().and_then(|host| host.uav_buffer(crate::hostmem::Pool::Bind, bytes)),
        |plan, through| {
            crate::host::name(&through, || {
                format!(
                    "staged copy {}x{}x{} f{} to f{}",
                    plan.src_footprint.Footprint.Width,
                    plan.src_footprint.Footprint.Height,
                    plan.src_footprint.Footprint.Depth,
                    src.desc.Format.0,
                    dst.desc.Format.0
                )
            });
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| {
                tracing::debug!(
                    src_format = src.desc.Format.0,
                    dst_format = dst.desc.Format.0,
                    width = plan.src_footprint.Footprint.Width,
                    height = plan.src_footprint.Footprint.Height,
                    depth = plan.src_footprint.Footprint.Depth,
                    bytes = plan.buffer_bytes,
                    "copies: staged incompatible texture copy through intermediate buffer (said once)"
                );
            });

            #[cfg(feature = "diagnostics")]
            if crate::texture::title_written(src.host) {
                crate::texture::used(src.title);
            }
            uses(list, src.title, COPY_SOURCE);
            uses(list, dst.title, COPY_DEST);
            crate::texture::host_written(dst.title);
            #[cfg(feature = "diagnostics")]
            list.note_op(|| {
                format!(
                    "staged copy to {:?} {}x{} f{} sub {} at {},{},{} from {:?} f{} sub {} box {:?} ({} bytes)",
                    dst.title,
                    dst.desc.Width,
                    dst.desc.Height,
                    dst.desc.Format.0,
                    dst.subresource,
                    dst_origin[0],
                    dst_origin[1],
                    dst_origin[2],
                    src.title,
                    src.desc.Format.0,
                    src.subresource,
                    plan.src_box,
                    plan.buffer_bytes
                )
            });

            // SAFETY: `list` is an open host command list; `src.host` and `dst.host`
            // are live textures; `through` is a newly allocated device-local buffer in
            // `COMMON` state sized to `plan.buffer_bytes`, kept alive on `list` via
            // `list.keep(&through)` until list reset after GPU completion;
            // `transmute_copy` borrows the live COM pointers without changing refcounts;
            // `plan.src_box` and `dst_origin` were validated against both subresources.
            unsafe {
                let stage_dst = D3D12_TEXTURE_COPY_LOCATION {
                    pResource: std::mem::transmute_copy(&through),
                    Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                        PlacedFootprint: plan.src_footprint,
                    },
                };
                let src_loc = D3D12_TEXTURE_COPY_LOCATION {
                    pResource: std::mem::transmute_copy(src.host),
                    Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                        SubresourceIndex: src.subresource,
                    },
                };
                let stage_src = D3D12_TEXTURE_COPY_LOCATION {
                    pResource: std::mem::transmute_copy(&through),
                    Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                        PlacedFootprint: plan.dst_footprint,
                    },
                };
                let dst_loc = D3D12_TEXTURE_COPY_LOCATION {
                    pResource: std::mem::transmute_copy(dst.host),
                    Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                        SubresourceIndex: dst.subresource,
                    },
                };
                let src_box_ptr = plan.src_box.as_ref().map(|b| b as *const D3D12_BOX);
                list.list.ResourceBarrier(&[crate::host::transition(
                    &through,
                    D3D12_RESOURCE_STATE_COMMON,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                )]);
                list.list
                    .CopyTextureRegion(&stage_dst, 0, 0, 0, &src_loc, src_box_ptr);
                list.list.ResourceBarrier(&[crate::host::transition(
                    &through,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    D3D12_RESOURCE_STATE_COPY_SOURCE,
                )]);
                list.list.CopyTextureRegion(
                    &dst_loc,
                    dst_origin[0],
                    dst_origin[1],
                    dst_origin[2],
                    &stage_src,
                    None,
                );
            }
            list.keep(&through);
        },
    )
}

/// Texture to texture on the GPU; buffer to texture through an upload
/// buffer filled at submission. Texture to buffer (read back) is not done
/// yet.
extern "system" fn copy_texture_region(
    this: This,
    dst: *const CopyLocation,
    x: u32,
    y: u32,
    z: u32,
    src: *const CopyLocation,
    source_box: *const [u32; 6],
) {
    let _zone = larp_tracy::zone_fine!("list: copy texture region");
    maybe_cut(this, 1);
    use windows::Win32::Graphics::Direct3D12::{D3D12_BOX, D3D12_TEXTURE_COPY_LOCATION};
    use windows::core::Interface;
    const FOOTPRINT: u32 = 1;
    // SAFETY: the title passes both locations (null is tolerated).
    let (Some(list), Some(&dst), Some(&src)) = (host_list(this), unsafe { dst.as_ref() }, unsafe {
        src.as_ref()
    }) else {
        return;
    };
    list.leave_mesh();
    crate::barriers::flush(list);
    let Some((to, dst_fmt)) = crate::resource::host_resource_and_format(dst.resource) else {
        // Texture to buffer: a read back. The list copies the texels
        // into a host buffer of ours; once it has run they go to the
        // title's buffer (`HostList::defer_read_back`).
        // The title reads two tiny float targets back every frame (5x1
        // and 1x1 RGBA32F, 80 and 16 bytes: one run), and read a buffer
        // nobody wrote.
        static COUNT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let n = COUNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
        let made = read_back(list, dst, x, y, z, src, source_box);
        if n <= 16 || n.is_multiple_of(4096) || made.is_err() {
            static REFUSED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
            if made.is_err() && REFUSED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) >= 16 {
                return;
            }
            let source = crate::resource::host_resource(src.resource).map(|r| {
                // SAFETY: a live resource.
                let d = unsafe { r.GetDesc() };
                format!("{}x{} f{} mips {}", d.Width, d.Height, d.Format.0, d.MipLevels)
            });
            tracing::debug!(
                copies = n,
                made = ?made,
                source = ?source,
                source_kind = src.kind,
                destination_kind = dst.kind,
                destination_offset = dst.footprint.offset,
                destination_bytes = ?dst.footprint.bytes(),
                "copies: a texture to buffer copy (a read back)"
            );
        }
        return;
    };
    if unlike(dst.resource, src.resource) {
        return;
    }
    let mut from = src;
    let _upload; // keeps the source alive while this call records it
    #[cfg(feature = "diagnostics")]
    let mut read = None;
    if src.kind == FOOTPRINT {
        let (Some(host), Some(bytes)) = (crate::host::host(), src.footprint.bytes()) else {
            return;
        };
        let Some(data) = buffer_range(src.resource, src.footprint.offset, bytes) else {
            return;
        };
        // Memory the GPU owns: from its host copy, on the card.
        let (buffer, offset) = if crate::regions::owned(data as usize, bytes as usize) {
            let Some(placed) = owned_footprint_source(list, host, data as u64, bytes) else {
                return;
            };
            placed
        } else {
            let Some((buffer, staging)) = list.upload(host, bytes) else {
                return;
            };
            // The list owns this mapped D3D12 upload buffer. Wine can report
            // its address as MEM_FREE, so use the host-upload path.
            list.defer_fill(staging, data, bytes as usize, crate::host::StepFrom::FillFootprint);
            (buffer, 0)
        };
        from.resource = buffer.as_raw().cast_const().cast();
        from.footprint.offset = offset;
        #[cfg(feature = "diagnostics")]
        {
            // SAFETY: a live buffer.
            read = Some((unsafe { buffer.GetGPUVirtualAddress() } + offset, bytes));
        }
        _upload = buffer;
    } else {
        let Some((texture, src_fmt)) = crate::resource::host_resource_and_format(src.resource) else {
            return;
        };
        if to.as_raw() == texture.as_raw() {
            if let (Some(dst_sub), Some(src_sub)) =
                (copy_location_subresource(&dst), copy_location_subresource(&src))
            {
                // SAFETY: `source_box`, when non-null, points to a readable title
                // `D3D12_BOX` (`[u32; 6]`), as required by `CopyTextureRegion`.
                let src_box = unsafe { source_box.as_ref() }.copied();
                if same_subresource_copy_conflicts(dst_sub, src_sub, x, y, z, src_box) {
                    return;
                }
            }
        } else if let (Some(dst_sub), Some(src_sub)) =
            (copy_location_subresource(&dst), copy_location_subresource(&src))
        {
            match texture_copy_route(src_fmt, dst_fmt) {
                TextureCopyRoute::Direct => {}
                TextureCopyRoute::Staged(block) => {
                    // SAFETY: `to` and `texture` are live D3D12 texture resources.
                    let (dst_desc, src_desc) = unsafe { (to.GetDesc(), texture.GetDesc()) };
                    // SAFETY: `source_box`, when non-null, points to a readable
                    // title `D3D12_BOX` (`[u32; 6]`), as required by
                    // `CopyTextureRegion`.
                    let src_box = unsafe { source_box.as_ref() }.copied();
                    if stage_cross_format_texture_copy(
                        list,
                        TextureCopySide {
                            title: dst.resource,
                            host: &to,
                            desc: &dst_desc,
                            subresource: dst_sub,
                        },
                        [x, y, z],
                        TextureCopySide {
                            title: src.resource,
                            host: &texture,
                            desc: &src_desc,
                            subresource: src_sub,
                        },
                        src_box,
                        block,
                    ) {
                        return;
                    }
                }
                TextureCopyRoute::Incompatible => {
                    note_incompatible_texture_copy(src_fmt, dst_fmt);
                }
            }
        }
        #[cfg(feature = "diagnostics")]
        if crate::texture::title_written(texture) {
            crate::texture::used(src.resource);
        }
        uses(list, src.resource, COPY_SOURCE);
        from.resource = texture.as_raw().cast_const().cast();
    }
    uses(list, dst.resource, COPY_DEST);
    crate::texture::host_written(dst.resource);
    let mut to_location = dst;
    to_location.resource = to.as_raw().cast_const().cast();
    let host_box = (!source_box.is_null()).then(|| source_box.cast::<D3D12_BOX>());
    #[cfg(feature = "diagnostics")]
    {
        let text = || {
            // SAFETY: a live texture; the box is the title's or null.
            let (d, b) = unsafe { (to.GetDesc(), host_box.map(|b| *b)) };
            format!(
                "copy to {:?} {}x{} f{} sub/kind {} at {x},{y},{z} from {:?} kind {} footprint {:?} box {b:?}",
                dst.resource,
                d.Width,
                d.Height,
                d.Format.0,
                dst.kind,
                src.resource,
                src.kind,
                (src.kind == FOOTPRINT).then_some(src.footprint)
            )
        };
        match read {
            Some(range) => list.note_read(text, range),
            None => list.note_op(text),
        }
    }
    const _: () = {
        assert!(size_of::<CopyLocation>() == size_of::<D3D12_TEXTURE_COPY_LOCATION>());
        assert!(
            std::mem::offset_of!(CopyLocation, footprint)
                == std::mem::offset_of!(D3D12_TEXTURE_COPY_LOCATION, Anonymous)
        );
        assert!(std::mem::offset_of!(crate::resource::PlacedFootprint, offset) == 0);
        assert!(size_of::<[u32; 6]>() == size_of::<D3D12_BOX>());
        assert!(align_of::<[u32; 6]>() == align_of::<D3D12_BOX>());
    };
    // SAFETY: an open list; both locations in the host's layout, naming
    // live resources; the box is the title's (same layout).
    unsafe {
        list.list.CopyTextureRegion(
            (&raw const to_location).cast(),
            x,
            y,
            z,
            (&raw const from).cast(),
            host_box,
        )
    };
}

/// The buffer and offset a buffer-to-texture copy reads `bytes` of title
/// memory at `data` from, memory the GPU owns: its host copy, where the
/// offset suits a placed footprint (512 bytes); else a buffer of the list's
/// own the bytes are first copied into on the card. `None` (said once) if
/// there is no host copy.
fn owned_footprint_source(
    list: &crate::host::HostList,
    host: &crate::host::Host,
    data: u64,
    bytes: u64,
) -> Option<(windows::Win32::Graphics::Direct3D12::ID3D12Resource, u64)> {
    use windows::Win32::Graphics::Direct3D12::{
        D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT,
    };
    let Some(shadow) = crate::shadow::find(data, bytes).filter(|s| s.left(data) >= bytes) else {
        crate::regions::refused(crate::regions::Refused::Copy, data as usize, bytes as usize);
        return None;
    };
    shadow.refresh(list, data, bytes, crate::askwhy::Ask::sized(crate::askwhy::Who::CopySource, bytes));
    #[cfg(feature = "diagnostics")]
    crate::regions::on_card(0, data as usize, bytes as usize);
    let at = shadow.offset(data);
    crate::barriers::wait(list, crate::barriers::Wait::CopyBefore);
    if at.is_multiple_of(u64::from(D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT)) {
        return Some((shadow.buffer.clone(), at));
    }
    let Some(through) = host.uav_buffer(crate::hostmem::Pool::Bind, bytes) else {
        crate::regions::refused(crate::regions::Refused::Copy, data as usize, bytes as usize);
        return None;
    };
    // SAFETY: an open list; the range lies in the live copy (checked
    // above); `through` is fresh, so in the common state until this copy.
    unsafe {
        list.list.CopyBufferRegion(&through, 0, &shadow.buffer, at, bytes);
        list.list.ResourceBarrier(&[crate::host::transition(
            &through,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        )]);
    }
    list.keep(&through);
    Some((through, 0))
}

/// Records a texture to buffer copy (a read back) of [`copy_texture_region`]
/// into `list`, or says why not.
#[allow(clippy::too_many_arguments)] // the method's own arguments
fn read_back(
    list: &crate::host::HostList,
    dst: CopyLocation,
    x: u32,
    y: u32,
    z: u32,
    src: CopyLocation,
    source_box: *const [u32; 6],
) -> Result<(), &'static str> {
    use windows::Win32::Graphics::Direct3D12::D3D12_BOX;
    use windows::core::Interface;
    const FOOTPRINT: u32 = 1;
    if dst.kind != FOOTPRINT || src.kind == FOOTPRINT {
        return Err("not a texture subresource into a placed footprint");
    }
    if (x, y, z) != (0, 0, 0) {
        return Err("a destination corner other than the footprint's");
    }
    let host = crate::host::host().ok_or("no host")?;
    let (footprint, [size, row, rows, pitch]) = dst.footprint.host_rows().ok_or("an unknown format")?;
    // The title's buffer holds every row at its own pitch.
    let bytes = pitch * (rows - 1) + row;
    let data = buffer_range(dst.resource, dst.footprint.offset, bytes).ok_or("a destination outside its buffer")?;
    // A buffer object of `crate::bufobj`'s class there leaves it: the texels
    // go to title memory.
    crate::bufobj::destination(data as usize, bytes as usize);
    let texture = crate::resource::host_resource(src.resource).ok_or("no host texture")?;
    // Memory the GPU owns: straight into its host copy, on the card, where
    // the title's rows are pitched as the host's and the offset suits a
    // placed footprint; else not made (said once).
    let owned = if crate::regions::owned(data as usize, bytes as usize) {
        use windows::Win32::Graphics::Direct3D12::D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT;
        let mut title = dst.footprint;
        title.offset = 0;
        let copy = crate::shadow::find(data as u64, bytes).filter(|s| s.left(data as u64) >= bytes);
        let Some(copy) = copy.filter(|c| {
            title == footprint && c.offset(data as u64).is_multiple_of(u64::from(D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT))
        }) else {
            crate::regions::refused(crate::regions::Refused::ReadBack, data as usize, bytes as usize);
            return Err("into memory the GPU owns, with rows or an offset the host cannot copy to");
        };
        copy.refresh(list, data as u64, bytes, crate::askwhy::Ask::sized(crate::askwhy::Who::CopyDest, bytes as u64));
        copy.gpu_writes(list, data as u64, bytes);
        #[cfg(feature = "diagnostics")]
        crate::regions::on_card(data as usize, 0, bytes as usize);
        title.offset = copy.offset(data as u64);
        Some((copy.buffer.clone(), title))
    } else {
        None
    };
    if let Some((buffer, placed)) = owned {
        #[cfg(feature = "diagnostics")]
        if crate::texture::title_written(texture) {
            crate::texture::used(src.resource);
        }
        uses(list, src.resource, COPY_SOURCE);
        let mut from = src;
        from.resource = texture.as_raw().cast_const().cast();
        let mut to = dst;
        to.resource = buffer.as_raw().cast_const().cast();
        to.footprint = placed;
        let host_box = (!source_box.is_null()).then(|| source_box.cast::<D3D12_BOX>());
        crate::barriers::wait(list, crate::barriers::Wait::CopyBefore);
        // SAFETY: an open list; both locations in the host's layout, naming
        // a live texture and the live host copy, which the list keeps; the
        // footprint lies in the copy (checked above); the box is the
        // title's.
        unsafe {
            list.list
                .CopyTextureRegion((&raw const to).cast(), 0, 0, 0, (&raw const from).cast(), host_box)
        };
        crate::barriers::wait(list, crate::barriers::Wait::CopyAfter);
        return Ok(());
    }
    let buffer = host.read_back_buffer(crate::hostmem::Pool::ReadBack, size).ok_or("no read-back buffer")?;
    #[cfg(feature = "diagnostics")]
    if crate::texture::title_written(texture) {
        crate::texture::used(src.resource);
    }
    uses(list, src.resource, COPY_SOURCE);
    let mut from = src;
    from.resource = texture.as_raw().cast_const().cast();
    let mut to = dst;
    to.resource = buffer.as_raw().cast_const().cast();
    to.footprint = footprint;
    let host_box = (!source_box.is_null()).then(|| source_box.cast::<D3D12_BOX>());
    #[cfg(feature = "diagnostics")]
    list.note_op(|| {
        format!(
            "read back of {:?} sub {} into buffer {:?}+{:#x}: {rows} rows of {row} bytes",
            src.resource, src.footprint.offset as u32, dst.resource, dst.footprint.offset
        )
    });
    // SAFETY: an open list; both locations in the host's layout (asserted
    // in `copy_texture_region`), naming a live texture and our buffer, which
    // the list keeps until it is reset; the box is the title's.
    unsafe {
        list.list
            .CopyTextureRegion((&raw const to).cast(), 0, 0, 0, (&raw const from).cast(), host_box)
    };
    list.defer_read_back(buffer, data, [row as usize, rows as usize, pitch as usize]);
    Ok(())
}

/// What a copy of flattened `subresource` of a title-managed texture needs
/// from the barriers, by the subresource's current host layout (`None` where
/// the lookup found no such subresource).
enum CopyBracket {
    /// `subresource` names no subresource of the texture: no copy is
    /// recorded.
    Invalid,
    /// Its layout already holds the copy's read: no layout bracket.
    Unbracketed,
    /// Its layout must be taken to COPY_SOURCE (from this one) and back.
    Around(u32),
}

fn copy_bracket(layout: Option<u32>) -> CopyBracket {
    match layout {
        None => CopyBracket::Invalid,
        Some(layout) if crate::barriers::holds(layout, crate::barriers::ACCESS_COPY_SOURCE) => {
            CopyBracket::Unbracketed
        }
        Some(layout) => CopyBracket::Around(layout),
    }
}

/// The title's copy of a readback item's level, where it states it
/// (`gctx_copy_from_texture_memory_q`, `crate::copyback::buffers`
/// `item_copy`): subresource `subresource` of title texture `resource` into
/// the item's block `buffer` at `footprint`, recorded in title list `this`
/// where it stands, as a read back of [`copy_texture_region`]'s.
/// False if there is no list or host copy, or if `subresource` names no
/// subresource of the texture.
pub(crate) fn copy_into_block(
    this: This,
    resource: This,
    subresource: u32,
    buffer: &windows::Win32::Graphics::Direct3D12::ID3D12Resource,
    footprint: windows::Win32::Graphics::Direct3D12::D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
) -> bool {
    use windows::Win32::Graphics::Direct3D12::*;
    let (Some(list), Some(copy)) = (host_list(this), crate::resource::host_copy(resource)) else {
        return false;
    };
    let texture = &copy.texture;
    // The title's `gctx_copy_from_texture_memory_q` uses `CopyMemoryToMemoryX`
    // on the console and may not transition the texture into a copy-source
    // layout first. For title-managed textures (`rest().is_none()`), bracket
    // with a layout transition to `COPY_SOURCE` (and back) when the texture's
    // current layout does not allow copy reads, or emit a copy-before barrier
    // otherwise so prior GPU writes (and DCC on AMD) are visible to
    // `CopyTextureRegion`. Layer-owned textures (`rest().is_some()`) are
    // transitioned by `uses` via `own_use`.
    let bracket = if copy.rest().is_none() {
        match copy_bracket(list.layout_of_now(&copy, subresource)) {
            CopyBracket::Invalid => return false,
            CopyBracket::Unbracketed => None,
            CopyBracket::Around(l) => {
                Some(crate::barriers::around(texture, [subresource, 0, 0, 0, 0, 0], l, crate::barriers::ACCESS_COPY_SOURCE))
            }
        }
    } else {
        None
    };
    list.leave_mesh();
    crate::barriers::flush(list);
    #[cfg(feature = "diagnostics")]
    if crate::texture::title_written(texture) {
        crate::texture::used(resource);
    }
    uses(list, resource, COPY_SOURCE);
    #[cfg(feature = "diagnostics")]
    list.note_op(|| format!("copy of {resource:?} sub {subresource} into a readback item's block"));
    if let Some([to_barrier, _]) = bracket {
        crate::barriers::record_textures(&list.list, &[to_barrier]);
    } else if copy.rest().is_none() {
        crate::barriers::wait(list, crate::barriers::Wait::CopyBefore);
    }
    // SAFETY: an open list; a live texture and our buffer, which the list
    // keeps until it is reset; the footprint lies in the buffer.
    unsafe {
        let to = D3D12_TEXTURE_COPY_LOCATION {
            pResource: std::mem::transmute_copy(buffer),
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: footprint },
        };
        let from = D3D12_TEXTURE_COPY_LOCATION {
            pResource: std::mem::transmute_copy(texture),
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: subresource },
        };
        list.list.CopyTextureRegion(&to, 0, 0, 0, &from, None);
    }
    if let Some([_, from_barrier]) = bracket {
        crate::barriers::record_textures(&list.list, &[from_barrier]);
    } else if copy.rest().is_none() {
        crate::barriers::wait(list, crate::barriers::Wait::CopyAfter);
    }
    list.keep(buffer);
    true
}

#[allow(clippy::too_many_arguments)] // the method's own arguments
extern "system" fn copy_texture_region_x(
    this: This,
    dst: *const CopyLocation,
    x: u32,
    y: u32,
    z: u32,
    src: *const CopyLocation,
    source_box: *const [u32; 6],
    _flags: u32,
) {
    copy_texture_region(this, dst, x, y, z, src, source_box);
}

fn resolve_extent(
    desc: &windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_DESC,
    shape: [u32; 3],
    sub: u32,
) -> Result<[i32; 2], &'static str> {
    if !crate::barriers::subresource_in_range(shape, crate::barriers::WHOLE, sub) {
        return Err("subresource index out of range");
    }
    // Each array slice and depth/stencil plane repeats the same mip chain.
    let mip = sub % shape[0];
    const OVERFLOW: &str = "resolve extent overflow";
    let width = desc.Width.checked_shr(mip).ok_or(OVERFLOW)?;
    let height = desc.Height.checked_shr(mip).ok_or(OVERFLOW)?;
    Ok([
        i32::try_from(width.max(1)).map_err(|_| OVERFLOW)?,
        i32::try_from(height.max(1)).map_err(|_| OVERFLOW)?,
    ])
}

#[derive(Debug, PartialEq)]
enum ResolveDispatch {
    Full,
    Region(windows::Win32::Foundation::RECT),
}

fn resolve_dispatch(
    dst: &windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_DESC,
    dst_shape: [u32; 3],
    dst_sub: u32,
    src: &windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_DESC,
    src_shape: [u32; 3],
    src_sub: u32,
) -> Result<ResolveDispatch, &'static str> {
    use windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_DIMENSION_TEXTURE2D;

    // Both commands resolve an MSAA texture into a single-sampled texture.
    if src.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D
        || dst.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D
    {
        return Err("non-Texture2D resource");
    }
    if src.SampleDesc.Count <= 1 || dst.SampleDesc.Count != 1 {
        return Err("invalid MSAA sample counts");
    }
    let dst_extent = resolve_extent(dst, dst_shape, dst_sub)?;
    let src_extent = resolve_extent(src, src_shape, src_sub)?;
    // ResolveSubresource requires matching base dimensions as well as matching mip extents.
    if dst.Width == src.Width
        && dst.Height == src.Height
        && dst.DepthOrArraySize == src.DepthOrArraySize
        && dst_extent == src_extent
    {
        return Ok(ResolveDispatch::Full);
    }
    Ok(ResolveDispatch::Region(windows::Win32::Foundation::RECT {
        left: 0,
        top: 0,
        right: dst_extent[0].min(src_extent[0]),
        bottom: dst_extent[1].min(src_extent[1]),
    }))
}

extern "system" fn resolve(
    this: This,
    dst: This,
    dst_sub: u32,
    src: This,
    src_sub: u32,
    format: u32,
) {
    let _zone = larp_tracy::zone_fine!("list: resolve");
    maybe_cut(this, 1);
    if let Some(list) = host_list(this)
        && let (Some(to), Some(from)) = (
            crate::resource::host_copy(dst),
            crate::resource::host_copy(src),
        )
    {
        use windows::Win32::Graphics::Direct3D12::D3D12_RESOLVE_MODE_AVERAGE;
        use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT;
        const RESOLVE_DEST: u32 = 0x1000;
        const RESOLVE_SOURCE: u32 = 0x2000;
        if unlike(dst, src) {
            return;
        }
        // SAFETY: both host copies own their live textures.
        let (a, b) = unsafe { (to.texture.GetDesc(), from.texture.GetDesc()) };
        let dispatch = match resolve_dispatch(&a, to.shape(), dst_sub, &b, from.shape(), src_sub) {
            Ok(dispatch) => dispatch,
            Err(reason) => {
                static SKIPPED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
                static ONCE: std::sync::Once = std::sync::Once::new();
                SKIPPED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                ONCE.call_once(|| {
                    tracing::warn!(
                        ?dst, dst_sub, ?src, src_sub,
                        "resolve: skipped due to {reason} (said once)"
                    );
                });
                return;
            }
        };
        list.leave_mesh();
        crate::barriers::flush(list);
        list.uses(dst, &to, RESOLVE_DEST);
        list.uses(src, &from, RESOLVE_SOURCE);
        crate::texture::host_written(dst);
        #[cfg(feature = "diagnostics")]
        list.note_op(|| format!("resolve {src:?} to {dst:?} format {format}"));
        let (to, from) = (&to.texture, &from.texture);
        let format = if crate::resource::stands_in(dst) {
            a.Format
        } else {
            DXGI_FORMAT(format as i32)
        };
        // SAFETY: the open list holds both textures. resolve_dispatch checked
        // the subresources and bounded any region by both selected mips.
        unsafe {
            match dispatch {
                ResolveDispatch::Full => list
                    .list
                    .ResolveSubresource(to, dst_sub, from, src_sub, format),
                ResolveDispatch::Region(rect) => list.list7.ResolveSubresourceRegion(
                    to,
                    dst_sub,
                    0,
                    0,
                    from,
                    src_sub,
                    Some(&rect),
                    format,
                    D3D12_RESOLVE_MODE_AVERAGE,
                ),
            }
        }
    }
}

#[repr(C)]
pub(crate) struct Rect {
    left: i32,
    top: i32,
    right: i32,
    bottom: i32,
}

extern "system" fn clear_rtv(
    this: This,
    handle: u64,
    color: *const [f32; 4],
    count: u32,
    rects: *const Rect,
) {
    let _zone = larp_tracy::zone_fine!("list: clear");
    maybe_cut(this, 1);
    let (Some(list), Some(record)) = (host_list(this), crate::descriptor::rtv_record(handle))
    else {
        return;
    };
    let (Some(texture), Some(host)) = (
        crate::resource::host_resource(record.resource),
        crate::host::host(),
    ) else {
        return;
    };
    // SAFETY: the title passes four floats (null is tolerated).
    let Some(color) = (unsafe { color.as_ref() }) else {
        return;
    };
    let rects = (count > 0 && !rects.is_null()).then(|| {
        // SAFETY: the title passes `count` rectangles, laid out as the host's.
        unsafe { std::slice::from_raw_parts(rects.cast(), count as usize) }
    });
    #[cfg(feature = "diagnostics")]
    crate::capture::op(std::ptr::from_ref(list) as usize, || {
        // SAFETY: a live resource.
        let d = unsafe { texture.GetDesc() };
        format!(
            "clear colour of {:#x} {}x{} f{} to {color:?}, {count} rectangles",
            record.resource as usize, d.Width, d.Height, d.Format.0
        )
    });
    #[cfg(feature = "diagnostics")]
    crate::passrec::clear(list, record.resource as usize, || format!("colour to {color:?}, {count} rectangles"));
    const RENDER_TARGET: u32 = 0x4;
    list.leave_mesh();
    crate::barriers::flush(list);
    let rtv = host.rtv(0, Some(texture), record.desc().as_ref());
    // SAFETY: an open list, a fresh view of a live texture.
    unsafe {
        uses(list, record.resource, RENDER_TARGET);
        list.list.ClearRenderTargetView(rtv, color, rects);
    }
}

/// Depth (1) and stencil (2) bits accepted by `ClearDepthStencilView`.
/// Zero means neither plane is cleared and the call is a D3D12-invalid no-op.
fn dsv_clear_flags(flags: u32) -> Option<i32> {
    let clear = (flags & 3) as i32;
    (clear != 0).then_some(clear)
}

/// `ClearDepthStencilView(handle, flags, depth, stencil, count, rects)`;
/// flags: 1 depth, 2 stencil.
extern "system" fn clear_dsv(
    this: This,
    handle: u64,
    flags: u32,
    depth: f32,
    stencil: u8,
    count: u32,
    rects: *const Rect,
) {
    let _zone = larp_tracy::zone_fine!("list: clear");
    maybe_cut(this, 1);
    use windows::Win32::Graphics::Direct3D12::D3D12_CLEAR_FLAGS;
    let Some(clear_flags) = dsv_clear_flags(flags) else {
        return;
    };
    let (Some(list), Some(record)) = (host_list(this), crate::descriptor::dsv_record(handle))
    else {
        return;
    };
    list.leave_mesh();
    crate::barriers::flush(list);
    let (Some(texture), Some(host)) = (
        crate::resource::host_resource(record.resource),
        crate::host::host(),
    ) else {
        return;
    };
    let rects = (count > 0 && !rects.is_null()).then(|| {
        // SAFETY: the title passes `count` rectangles, laid out as the host's.
        unsafe { std::slice::from_raw_parts(rects.cast(), count as usize) }
    });
    #[cfg(feature = "diagnostics")]
    crate::capture::op(std::ptr::from_ref(list) as usize, || {
        // SAFETY: a live resource.
        let d = unsafe { texture.GetDesc() };
        format!(
            "clear depth of {:#x} {}x{} f{} flags {flags:#x} to {depth} stencil {stencil}, {count} rectangles",
            record.resource as usize, d.Width, d.Height, d.Format.0
        )
    });
    #[cfg(feature = "diagnostics")]
    crate::passrec::clear(list, record.resource as usize, || {
        format!("depth flags {flags:#x} to {depth} stencil {stencil}, {count} rectangles")
    });
    const DEPTH_WRITE: u32 = 0x10;
    uses(list, record.resource, DEPTH_WRITE);
    if crate::resource::depth_and_unordered(record.resource) {
        crate::resource::DEPTH_UNORDERED[2].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
    let dsv = host.dsv(texture, record.depth_desc().as_ref());
    // SAFETY: an open list, a fresh view of a live texture.
    unsafe {
        list.list
            .ClearDepthStencilView(dsv, D3D12_CLEAR_FLAGS(clear_flags), depth, stencil, rects)
    };
}

/// `CopyMemoryToMemoryX(destination, source, size, flags)`: GPU addresses
/// are title memory, copied at submission like buffer copies (if mapped).
extern "system" fn copy_memory(this: This, dst: u64, src: u64, len: u64, _flags: u32) {
    let _zone = larp_tracy::zone_fine!("list: copy memory");
    if let Some(list) = host_list(this)
        && dst != 0
        && src != 0
    {
        list.leave_mesh();
        crate::barriers::flush(list);
        if !copy_owned(list, dst, src, len) {
            let len = len as usize;
            list.defer(move || {
                if crate::texture::committed(src as *const u8, len)
                    && crate::texture::committed(dst as *const u8, len)
                {
                    // SAFETY: both ranges are committed title memory.
                    unsafe { std::ptr::copy(src as *const u8, dst as *mut u8, len) };
                }
            });
        }
    }
}

/// `DriverHintX(feature, value)`: no hints for the host.
extern "system" fn driver_hint(_: This, _feature: u64, _value: u64) -> u64 {
    0
}

/// `DispatchX` calls since the last report line, by the value of their
/// flags.
#[cfg(feature = "diagnostics")]
static DISPATCH_X: std::sync::Mutex<std::collections::BTreeMap<u32, u64>> =
    std::sync::Mutex::new(std::collections::BTreeMap::new());

/// Of the `DispatchX` calls with [`USE_THREAD_DIMENSIONS`] that reached the
/// host since the last report line: the threads they asked for and the
/// groups dispatched for them.
#[cfg(feature = "diagnostics")]
static DISPATCH_X_RUN: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// A `DispatchX` call with [`USE_THREAD_DIMENSIONS`] goes to the host: the
/// threads it asked for and the groups dispatched for it.
#[cfg(feature = "diagnostics")]
pub(crate) fn note_dispatch_x(threads: u64, groups: u64) {
    DISPATCH_X_RUN[0].fetch_add(threads, std::sync::atomic::Ordering::Relaxed);
    DISPATCH_X_RUN[1].fetch_add(groups, std::sync::atomic::Ordering::Relaxed);
}

/// The report's line of `DispatchX` calls by flags.
#[cfg(feature = "diagnostics")]
pub(crate) fn dispatch_x_line(frames: f64) {
    let by = std::mem::take(&mut *DISPATCH_X.lock().unwrap_or_else(|e| e.into_inner()));
    let by: Vec<String> = by.iter().map(|(flags, n)| format!("{flags:#x}: {:.1}", *n as f64 / frames)).collect();
    let [threads, groups] =
        [0, 1].map(|k| DISPATCH_X_RUN[k].swap(0, std::sync::atomic::Ordering::Relaxed) as f64 / frames);
    tracing::debug!(
        "  DispatchX calls per frame by their flags: [{}]; those with bit 5 (x y z count threads) that ran asked for \
         {threads:.1} threads and {groups:.1} groups were dispatched (each count divided by the program's group size, \
         rounded up)",
        by.join(", ")
    );
}

/// `COMPUTE_DISPATCH_INITIATOR.USE_THREAD_DIMENSIONS` in `DispatchX`'s
/// flags: x, y and z count threads, not thread groups; such a dispatch
/// runs the groups that hold the threads it counts.
const USE_THREAD_DIMENSIONS: u32 = 1 << 5;

/// `DispatchX(x, y, z, flags)`: a dispatch with the hardware's
/// `COMPUTE_DISPATCH_INITIATOR` bits in `flags` (the ray-tracing builder
/// dispatches this way). Of them [`USE_THREAD_DIMENSIONS`] is followed;
/// bit 15, waves of 32 lanes, is the program's own.
extern "system" fn dispatch_x(this: This, x: u32, y: u32, z: u32, flags: u32) {
    let _zone = larp_tracy::zone_fine!("list: dispatch");
    #[cfg(feature = "diagnostics")]
    {
        *DISPATCH_X.lock().unwrap_or_else(|e| e.into_inner()).entry(flags).or_default() += 1;
    }
    state::dispatch_x(this, x, y, z, flags & USE_THREAD_DIMENSIONS != 0);
}

/// `BeginQuery(heap, type, index)`: an occlusion query runs on the host
/// (`crate::query`).
extern "system" fn begin_query(this: This, heap: This, kind: u32, index: u32) {
    maybe_cut(this, 1);
    if let Some(host) = host_list(this) {
        crate::query::begin(host, heap, kind, index);
    }
}

/// `EndQuery(heap, type, index)`, likewise.
extern "system" fn end_query(this: This, heap: This, kind: u32, index: u32) {
    if let Some(host) = host_list(this) {
        crate::query::end(host, heap, kind, index);
    }
}

/// `ResolveQueryData(heap, type, first, count, buffer, offset)`: writes
/// each query's result into the buffer once the list has run. Occlusion
/// counts (0) of an occlusion heap are the answers the host counted
/// (`crate::query`), each as it is when this list has run: the lists that
/// counted them ran before it. Otherwise timestamps (type 2) are the GPU
/// clock then; occlusion counts of a heap the layer does not answer say a
/// million samples passed and binary occlusion (1) visible, so nothing is
/// culled by a query.
/// shortcut: timestamps, binary occlusion and pipeline statistics are not
/// run on the host GPU; their results are plausible values, not measured
/// ones (time spans come out as the submission's length). The title
/// resolves none of them.
/// Checked alignment and bounds test for `ResolveQueryData`:
/// `AlignedDestinationBufferOffset` must be 8-byte aligned and
/// `offset + count * elem_bytes <= size`.
fn resolve_range_fits(offset: u64, count: u64, elem_bytes: u64, size: u64) -> bool {
    if !offset.is_multiple_of(8) {
        return false;
    }
    count
        .checked_mul(elem_bytes)
        .and_then(|total| offset.checked_add(total))
        .is_some_and(|end| end <= size)
}

extern "system" fn resolve_queries(
    this: This,
    heap: This,
    kind: u32,
    first: u32,
    count: u32,
    buffer: This,
    offset: u64,
) {
    let _zone = larp_tracy::zone_fine!("list: resolve queries");
    use crate::query::{BINARY_OCCLUSION as BINARY, OCCLUSION, PIPELINE_STATISTICS, TIMESTAMP};
    let Some((data, size)) = crate::resource::buffer_bytes(buffer) else {
        return;
    };
    if let Some((answers, at)) = crate::query::resolved(heap, kind, first, count) {
        if !resolve_range_fits(offset, at.len() as u64, 8, size) {
            return;
        }
        if let Some(list) = host_list(this) {
            list.queries().hold(answers);
        }
        for (i, &from) in at.iter().enumerate() {
            // SAFETY: inside the buffer, checked above.
            let to = unsafe { data.add((offset + i as u64 * 8) as usize) };
            defer_write(this, to as u64, Written::Answer(from), 8);
        }
        return;
    }
    let (what, bytes) = match kind {
        OCCLUSION => (Written::Value(1 << 20), 8),
        BINARY => (Written::Value(1), 8),
        TIMESTAMP => (Written::GpuTimestamp, 8),
        PIPELINE_STATISTICS => (Written::Value(0), 88),
        _ => (Written::Value(0), 16),
    };
    if !resolve_range_fits(offset, u64::from(count), bytes, size) {
        return;
    }
    for i in 0..u64::from(count) {
        // Wider results are written as 8-byte pieces.
        for piece in 0..bytes / 8 {
            // SAFETY: inside the buffer, checked above.
            let at = unsafe { data.add((offset + i * bytes + piece * 8) as usize) };
            let what = if piece == 0 { what } else { Written::Value(0) };
            defer_write(this, at as u64, what, 8);
        }
    }
}

/// IUnknown 3, object 4, device child 1, allocator 2.
static ALLOCATOR_FUNCTIONS: Table<24> = {
    let mut f = object::d3d12_object(object::missing_table::<ALLOCATOR, 24>());
    f[0] = allocator_query as *const ();
    f[2] = allocator_release as *const ();
    f[7] = object::parent_device as *const (); // 0x38
    f[8] = allocator_reset as *const (); // 0x40
    f[9] = object::ignore as *const (); // 0x48 allocation callback
    Table(f)
};

extern "system" fn set_pipeline(this: This, pipeline: This) {
    let _zone = larp_tracy::zone_fine!("list: set pipeline");
    crate::pipeline::bound(pipeline);
    set_state(this, |_, state| state.set_pipeline(pipeline));
}

/// Pipeline syncs `(flags, control, address, size)`: the cache
/// write-back or invalidate (vt+0x418 on newer lists) and the wait for
/// earlier work (vt+0x420) of the title's setup lists, and one cache action
/// a list after a texture is created.
/// The title orders no shader write before a read with a sync (it
/// uses barriers). The cache action records nothing (the host's barriers
/// make memory visible).
extern "system" fn sync_cache(this: This, flags: u32, control: u32, _address: u64, _size: u64) {
    #[cfg(feature = "diagnostics")]
    if let Some(list) = host_list(this) {
        crate::barriers::sync_seen(list, true, flags, control, "nothing recorded");
    }
    let _ = (this, flags, control);
}

/// The wait for earlier work of the pipeline syncs ([`sync_cache`]): a
/// global barrier ALL / COMMON to ALL / COMMON (`crate::barriers::sync_wait`).
extern "system" fn sync_wait(this: This, flags: u32, control: u32, _address: u64, _size: u64) {
    if !this.is_null() {
        // SAFETY: the title passes one of our lists.
        unsafe { &*this.cast::<List>() }.syncs.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
    if let Some(list) = host_list(this) {
        list.leave_mesh();
        #[cfg(feature = "diagnostics")]
        crate::barriers::sync_seen(list, false, flags, control, "a global barrier ALL>ALL access COMMON>COMMON");
        crate::barriers::sync_wait(list);
        #[cfg(feature = "diagnostics")]
        crate::barriers::title_ordered_indirect(list);
    }
    let _ = (this, flags, control);
}

/// Reset with console flags `(allocator, pipeline, flags)`; the flags only
/// tune the console's command memory.
extern "system" fn reset_x(this: This, allocator: This, pipeline: This, _flags: u32) -> HRESULT {
    reset(this, allocator, pipeline)
}

/// Newer lists' 0x4a0 `(size, alignment) -> pointer`: memory the list
/// owns until it is reset, which the CPU writes and the GPU reads at the
/// same address; null on failure. The title's BVH builder puts
/// its instance descriptions and its per-geometry records there and binds
/// them as root views (and wrote through our old `E_NOTIMPL` as a
/// pointer). The block is ours, from our heap: the list's state is told
/// its range, and a root view bound inside it takes the block's bytes
/// (`crate::draw::State::upload_block`).
extern "system" fn allocate_upload(this: This, size: u32, alignment: u32) -> *mut u8 {
    let _zone = larp_tracy::zone_fine!("list: allocate upload");
    // (both 32 bits wide: the upper halves of their registers are not the title's)
    let (size, align) = (u64::from(size), (alignment as usize).max(16));
    let Some(len) = usize::try_from(size).ok().and_then(|s| s.checked_add(align)) else {
        return std::ptr::null_mut();
    };
    if this.is_null() || !align.is_power_of_two() {
        return std::ptr::null_mut();
    }
    let mut block = vec![0u8; len];
    let start = block.as_mut_ptr();
    // SAFETY: the offset is below `align`, so `size` bytes fit after it.
    let at = unsafe { start.add(start.align_offset(align)) };
    // SAFETY: the title passes one of our lists.
    let list = unsafe { &*this.cast::<List>() };
    // Moving the vector keeps its heap block where it is. Reset and
    // detach have exclusive access, so the flag publishes no data.
    list.uploads.lock().unwrap_or_else(|e| e.into_inner()).push(block);
    list.has_uploads.store(true, std::sync::atomic::Ordering::Relaxed);
    set_state(this, |_, s| s.upload_block(at as u64, size));
    at
}

/// Draw state the host has no use for (root signatures: ours come with
/// the pipeline; depth order and shading rate hints): any arguments,
/// nothing returned.
extern "system" fn ignored_state(_: This) {}

/// The title's draw state (decision 0007, step 3), kept for its draws or
/// set on the host list at once. Without a host GPU these do nothing.
mod state {
    use super::{This, set_state as with_state, with_work};
    use crate::draw::{IndexView, VertexView};
    use windows::Win32::Foundation::RECT;
    use windows::Win32::Graphics::Direct3D12::D3D12_VIEWPORT;

    /// `count` items at `items`, or none.
    fn items<'a, T>(items: *const T, count: u32) -> &'a [T] {
        if items.is_null() || count == 0 {
            return &[];
        }
        // SAFETY: the title passes `count` items.
        unsafe { std::slice::from_raw_parts(items, count as usize) }
    }

    pub(super) extern "system" fn topology(this: This, topology: u32) {
        with_state(this, |list, s| s.set_topology(list, topology));
    }
    pub(super) extern "system" fn viewports(
        this: This,
        count: u32,
        viewports: *const D3D12_VIEWPORT,
    ) {
        // (Through the draw state, which keeps them for the host list
        // that continues this one after a cut: `State::replay`.)
        with_state(this, |list, s| s.set_viewports(list, items(viewports, count)));
    }
    pub(super) extern "system" fn scissors(this: This, count: u32, rects: *const RECT) {
        with_state(this, |list, s| s.set_scissors(list, items(rects, count)));
    }
    pub(super) extern "system" fn blend_factor(this: This, factor: *const [f32; 4]) {
        with_state(this, |list, s| {
            // SAFETY: the title passes four floats or null.
            s.set_blend_factor(list, unsafe { factor.as_ref() })
        });
    }
    pub(super) extern "system" fn stencil_ref(this: This, reference: u32) {
        with_state(this, |list, s| s.set_stencil_ref(list, reference));
    }
    pub(super) extern "system" fn depth_bounds(this: This, min: f32, max: f32) {
        with_state(this, |list, s| s.set_depth_bounds(list, min, max));
    }
    pub(super) extern "system" fn quad_mask(this: This, mask: u64) {
        with_state(this, |_, s| s.set_quad_mask(mask));
    }
    pub(super) extern "system" fn heaps(this: This, count: u32, heaps: *const This) {
        with_state(this, |_, s| s.set_heaps(items(heaps, count)));
    }
    pub(super) extern "system" fn compute_table(this: This, slot: u32, handle: u64) {
        let _zone = larp_tracy::zone_fine!("list: table");
        with_state(this, |_, s| s.set_table(true, slot, handle));
    }
    pub(super) extern "system" fn graphics_table(this: This, slot: u32, handle: u64) {
        let _zone = larp_tracy::zone_fine!("list: table");
        with_state(this, |_, s| s.set_table(false, slot, handle));
    }
    pub(super) extern "system" fn compute_constant(this: This, slot: u32, value: u32, offset: u32) {
        with_state(this, |_, s| s.set_constants(true, slot, &[value], offset));
    }
    pub(super) extern "system" fn graphics_constant(
        this: This,
        slot: u32,
        value: u32,
        offset: u32,
    ) {
        with_state(this, |_, s| s.set_constants(false, slot, &[value], offset));
    }
    pub(super) extern "system" fn compute_constants(
        this: This,
        slot: u32,
        count: u32,
        values: *const u32,
        offset: u32,
    ) {
        let _zone = larp_tracy::zone_fine!("list: constants");
        with_state(this, |_, s| {
            s.set_constants(true, slot, items(values, count), offset)
        });
    }
    pub(super) extern "system" fn graphics_constants(
        this: This,
        slot: u32,
        count: u32,
        values: *const u32,
        offset: u32,
    ) {
        let _zone = larp_tracy::zone_fine!("list: constants");
        with_state(this, |_, s| {
            s.set_constants(false, slot, items(values, count), offset)
        });
    }
    /// Root constant buffer, shader resource and unordered access views.
    pub(super) extern "system" fn compute_view(this: This, slot: u32, address: u64) {
        let _zone = larp_tracy::zone_fine!("list: root view");
        #[cfg(feature = "diagnostics")]
        crate::writers::view(true, slot, address, false);
        with_state(this, |_, s| s.set_view(true, slot, address, 0));
    }
    pub(super) extern "system" fn graphics_view(this: This, slot: u32, address: u64) {
        let _zone = larp_tracy::zone_fine!("list: root view");
        #[cfg(feature = "diagnostics")]
        crate::writers::view(false, slot, address, false);
        with_state(this, |_, s| s.set_view(false, slot, address, 0));
    }
    /// The size the engine's setter stored for a root view bound now on
    /// this thread (`crate::rootsize::bound`; 0: none, and always 0 on a
    /// build without the hooks): it goes with the view to the draws that
    /// use it. Diagnostics: the bind is counted, and with
    /// `LARP_WRITERS=1` its binder noted, apart if the hooks are in and
    /// gave no size.
    fn root_size(compute: bool, uav: bool, slot: u32, address: u64) -> u64 {
        let size = crate::rootsize::bound(compute, uav, slot, address);
        #[cfg(feature = "diagnostics")]
        {
            let sizeless = crate::rootsize::is_hooked() && address != 0 && size.is_none();
            crate::writers::view(compute, slot, address, sizeless);
        }
        size.unwrap_or(0)
    }
    /// Root shader resource and unordered access views have entries of
    /// their own: bound as the views above, with the size the engine has
    /// for a shader resource view (`crate::rootsize`).
    pub(super) extern "system" fn compute_srv(this: This, slot: u32, address: u64) {
        let _zone = larp_tracy::zone_fine!("list: root view");
        let size = root_size(true, false, slot, address);
        with_state(this, |_, s| s.set_view(true, slot, address, size));
    }
    pub(super) extern "system" fn graphics_srv(this: This, slot: u32, address: u64) {
        let _zone = larp_tracy::zone_fine!("list: root view");
        let size = root_size(false, false, slot, address);
        with_state(this, |_, s| s.set_view(false, slot, address, size));
    }
    pub(super) extern "system" fn compute_uav(this: This, slot: u32, address: u64) {
        let _zone = larp_tracy::zone_fine!("list: root view");
        let size = root_size(true, true, slot, address);
        with_state(this, |_, s| s.set_view(true, slot, address, size));
    }
    pub(super) extern "system" fn graphics_uav(this: This, slot: u32, address: u64) {
        let _zone = larp_tracy::zone_fine!("list: root view");
        let size = root_size(false, true, slot, address);
        with_state(this, |_, s| s.set_view(false, slot, address, size));
    }
    pub(super) extern "system" fn index_buffer(this: This, view: *const IndexView) {
        let _zone = larp_tracy::zone_fine!("list: index buffer");
        // SAFETY: the title passes a view or null.
        with_state(this, |_, s| s.set_index_buffer(unsafe { view.as_ref() }));
    }
    pub(super) extern "system" fn vertex_buffers(
        this: This,
        start: u32,
        count: u32,
        views: *const VertexView,
    ) {
        let _zone = larp_tracy::zone_fine!("list: vertex buffers");
        with_state(this, |_, s| {
            if views.is_null() {
                s.clear_vertex_buffers(start, count);
            } else {
                s.set_vertex_buffers(start, items(views, count));
            }
        });
    }
    /// `(count, handles, one range, depth)`: with one range, the handles
    /// follow the first at the render target view size (128 bytes).
    pub(super) extern "system" fn targets(
        this: This,
        count: u32,
        handles: *const u64,
        one_range: i32,
        depth: *const u64,
    ) {
        let _zone = larp_tracy::zone_fine!("list: targets");
        // A copy of the handles, on the stack up to the eight targets a
        // list sets at most.
        let mut fixed = [0u64; 8];
        let more: Vec<u64>;
        let handles: &[u64] = if one_range != 0 && !handles.is_null() {
            // SAFETY: the title passes the first handle.
            let first = unsafe { *handles };
            match fixed.get_mut(..count as usize) {
                Some(fixed) => {
                    for (i, h) in fixed.iter_mut().enumerate() {
                        *h = first + 128 * i as u64;
                    }
                    fixed
                }
                None => {
                    more = (0..u64::from(count)).map(|i| first + 128 * i).collect();
                    &more
                }
            }
        } else {
            let given = items(handles, count);
            match fixed.get_mut(..given.len()) {
                Some(fixed) => {
                    fixed.copy_from_slice(given);
                    fixed
                }
                None => {
                    more = given.to_vec();
                    &more
                }
            }
        };
        // SAFETY: the title passes a handle or null.
        let depth = unsafe { depth.as_ref() }.copied().unwrap_or(0);
        with_state(this, |list, s| s.set_targets(list, &handles, depth));
    }
    pub(super) extern "system" fn draw(
        this: This,
        vertices: u32,
        instances: u32,
        first: u32,
        first_instance: u32,
    ) {
        let _zone = larp_tracy::zone_fine!("list: draw");
        super::count_draw();
        super::maybe_cut(this, 4);
        with_work(this, |list, s| {
            s.draw(list, vertices, instances, first, first_instance)
        });
    }
    pub(super) extern "system" fn dispatch(this: This, x: u32, y: u32, z: u32) {
        let _zone = larp_tracy::zone_fine!("list: dispatch");
        super::count_dispatch();
        super::maybe_cut(this, 4);
        with_work(this, |list, s| s.dispatch(list, x, y, z, false));
    }
    /// `DispatchX`; `threads`: x, y and z count threads.
    pub(super) fn dispatch_x(this: This, x: u32, y: u32, z: u32, threads: bool) {
        super::count_dispatch();
        super::maybe_cut(this, 4);
        with_work(this, |list, s| s.dispatch(list, x, y, z, threads));
    }
    /// `DispatchMesh(x, y, z)` (the PC method of List6); the title's mesh
    /// programs take `x` groups only.
    pub(super) extern "system" fn dispatch_mesh(this: This, x: u32, y: u32, z: u32) {
        let _zone = larp_tracy::zone_fine!("list: mesh dispatch");
        super::count_draw();
        if y * z != 1 {
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| tracing::warn!(x, y, z, "mesh dispatches: one with y or z groups; only x is run (said once)"));
        }
        super::maybe_cut(this, super::list_cut_mesh());
        with_work(this, |list, s| s.dispatch_mesh(list, x));
    }
    /// `DispatchMeshX(x, flags, indirect arguments, payload)`.
    /// shortcut: dispatches whose group count is in GPU memory (indirect)
    /// are dropped; make them ExecuteIndirect when the title uses them.
    pub(super) extern "system" fn dispatch_mesh_x(
        this: This,
        x: u32,
        _flags: u64,
        indirect: u64,
        _payload: u64,
    ) {
        let _zone = larp_tracy::zone_fine!("list: mesh dispatch");
        super::count_draw();
        if indirect != 0 {
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| tracing::warn!("mesh dispatches: an indirect one dropped (said once)"));
            return;
        }
        super::maybe_cut(this, super::list_cut_mesh());
        with_work(this, |list, s| s.dispatch_mesh(list, x));
    }
    pub(super) extern "system" fn draw_indexed(
        this: This,
        indices: u32,
        instances: u32,
        first: u32,
        base: i32,
        first_instance: u32,
    ) {
        let _zone = larp_tracy::zone_fine!("list: draw");
        super::count_draw();
        super::maybe_cut(this, 4);
        with_work(this, |list, s| {
            s.draw_indexed(list, indices, instances, first, base, first_instance)
        });
    }
}

fn count_draw() {
    // Only the debug report of attempted commands reads these counters.
    // Leave the native-frame and optional card timing measurements alone.
    if cfg!(feature = "diagnostics") { DRAWS.fetch_add(1, std::sync::atomic::Ordering::Relaxed); }
    crate::framewaits::happened(crate::framewaits::Then::Draw);
}

/// The byte range read by the supported single-argument host signatures.
/// Padded records are allowed, but each record must contain its argument and
/// stay 4-byte aligned.
fn indirect_record_bytes(args: &[[u32; 4]], stride: u32, max: u32) -> Option<u64> {
    let [[kind, ..]] = args else {
        return None;
    };
    let minimum = match *kind {
        0 => 16,             // draw
        1 => 20,             // indexed draw
        2 | 10 | 105 => 12,  // dispatch, mesh, single-pass dispatch
        _ => return None,
    };
    (max != 0 && stride >= minimum && stride.is_multiple_of(4))
        .then(|| u64::from(stride) * u64::from(max))
}

/// Validates an indirect arguments or count buffer offset and byte extent
/// against the buffer's own size without integer overflow.
fn indirect_buffer_address(base: u64, width: u64, offset: u64, bytes: u64) -> Option<u64> {
    if bytes == 0 || !offset.is_multiple_of(4) || offset.checked_add(bytes)? > width {
        return None;
    }
    let address = base.checked_add(offset)?;
    address.checked_add(bytes)?;
    Some(address)
}

/// `ExecuteIndirect(signature, max count, arguments, offset, count buffer,
/// offset)`. The title's signatures (title+0x2479466)
/// hold one argument each: draw (stride 16), indexed draw (20), dispatch
/// (12), mesh dispatch (12), and the console's single-pass dispatch, type
/// 105 (stride 12: the three group counts; its flags live in the
/// signature, the title passes none), run as a plain dispatch. They run
/// through the host's indirect execution (`State::execute_indirect`).
/// shortcut: signatures that change root arguments are dropped (logged
/// once per signature).
extern "system" fn execute_indirect(
    this: This,
    signature: This,
    max: u32,
    arguments: This,
    offset: u64,
    count: This,
    count_offset: u64,
) {
    let _zone = larp_tracy::zone_fine!("list: ExecuteIndirect");
    if max == 0 {
        return;
    }
    count_draw();
    let Some((stride, args)) = crate::signature::layout(signature) else {
        return;
    };
    let address = indirect_record_bytes(args, stride, max).and_then(|bytes| {
        crate::resource::buffer_bytes(arguments)
            .and_then(|(p, width)| indirect_buffer_address(p as u64, width, offset, bytes))
    });
    let counter = crate::resource::buffer_bytes(count)
        .and_then(|(p, width)| indirect_buffer_address(p as u64, width, count_offset, 4));
    let mut outcome = crate::draw::Prepare::Dropped;
    if let ([[kind, ..]], Some(address)) = (args, address)
        && (count.is_null() || counter.is_some())
    {
        const DISPATCH: u32 = 2;
        const DISPATCH_SINGLE: u32 = 105;
        const MESH: u32 = 10;
        let kind = if *kind == DISPATCH_SINGLE { DISPATCH } else { *kind };
        maybe_cut(this, if kind == MESH { list_cut_mesh() } else { 4 });
        with_work(this, |list, s| {
            outcome = s.execute_indirect(list, (kind, stride, max), address, counter);
            // Match direct draws: zero-pixel quad-masked indirect draws are
            // neither recorded nor dropped, so they do not update occlusion queries.
            if kind != DISPATCH && outcome != crate::draw::Prepare::MaskedOut {
                s.queried(list, outcome == crate::draw::Prepare::Ready);
            }
        });
    } else {
        #[cfg(feature = "diagnostics")]
        crate::pipeline::note_why(format!(
            "indirect signature {args:?}: arguments in a buffer {}, count in a buffer {}",
            address.is_some(),
            count.is_null() || counter.is_some()
        ));
    }
    if outcome != crate::draw::Prepare::Dropped {
        return;
    }
    INDIRECT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    static SEEN: std::sync::Mutex<Vec<usize>> = std::sync::Mutex::new(Vec::new());
    let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    if !seen.contains(&(signature as usize)) {
        seen.push(signature as usize);
        tracing::warn!(
            stride,
            ?args,
            max,
            address = ?address.map(|a| format!("{a:#x}")),
            counted = !count.is_null(),
            "indirect execution: dropped (said once per signature)"
        );
    }
}

/// Indirect executions dropped since the last call.
pub(crate) fn take_indirect() -> u64 {
    INDIRECT.swap(0, std::sync::atomic::Ordering::Relaxed)
}
static INDIRECT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
fn count_dispatch() {
    if cfg!(feature = "diagnostics") { DISPATCHES.fetch_add(1, std::sync::atomic::Ordering::Relaxed); }
}
static DRAWS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static DISPATCHES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Draws (any kind, mesh and indirect included) and compute dispatches
/// recorded since the last call.
pub(crate) fn take_counts() -> (u64, u64) {
    use std::sync::atomic::Ordering::Relaxed;
    (DRAWS.swap(0, Relaxed), DISPATCHES.swap(0, Relaxed))
}

/// A GPU wait for a memory value: the list's commands after it run when
/// the value at `address` compares as asked with `reference`. Only
/// 32-bit waits mask the observed word.
#[derive(Clone, Copy, Debug)]
pub(crate) struct ValueWait {
    address: u64,
    comparison: u32,
    reference: u64,
    mask: Option<u32>,
}

impl ValueWait {
    #[cfg(test)]
    pub(crate) fn for_test(address: u64, comparison: u32, reference: u64, mask: Option<u32>) -> Self {
        Self { address, comparison, reference, mask }
    }

    /// Whether the memory holds what is waited for now.
    /// shortcut: the comparison codes are taken to be the comparison
    /// functions' (1 never .. 8 always, value against reference); one not
    /// known counts as met, and so does memory that is not mapped.
    ///
    /// The value is read through the kernel, which reports memory that is
    /// not there instead of faulting (as the copies of title memory are
    /// read, `crate::host::copy_mapped`). Asking Windows first whether the
    /// memory is committed (`VirtualQuery`) walks the page tables to the
    /// end of the region: the title keeps these values in a 1.1 GB
    /// allocation (0xd00000000), where one question took about 8 ms, and a
    /// queue asks at every submission and every signal, for each queue that
    /// stands at a wait (the title has five queues). That was
    /// 1.0-2.2 s of every cutscene frame on the thread that submits (several
    /// runs: "between its submissions ... kernel"; 47 of 110 looks at
    /// that thread in one run found it in this question).
    pub(crate) fn met(&self) -> bool {
        #[cfg(feature = "diagnostics")]
        let started = std::time::Instant::now();
        let met = self.holds();
        #[cfg(feature = "diagnostics")]
        {
            use crate::copystat::{C, add};
            add(C::WaitChecks, 1);
            add(C::WaitCheckNs, started.elapsed().as_nanos() as u64);
        }
        met
    }

    fn holds(&self) -> bool {
        let (address, bytes) = self.place();
        if address == 0 {
            return true;
        }
        // The low `bytes` bytes; the rest stays zero.
        let mut raw = [0u8; 8];
        if !crate::host::read_into(address as *const u8, &mut raw[..bytes]) {
            return true;
        }
        self.holds_for(u64::from_le_bytes(raw))
    }

    /// The raw value at the address now, if the memory is there: for the
    /// stall report.
    pub(crate) fn now(&self) -> Option<u64> {
        let (address, bytes) = self.place();
        let mut raw = [0u8; 8];
        (address != 0 && crate::host::read_into(address as *const u8, &mut raw[..bytes]))
            .then(|| u64::from_le_bytes(raw))
    }

    /// Where the value waited for is: address and bytes.
    pub(crate) fn place(&self) -> (usize, usize) {
        (self.address as usize, if self.mask.is_some() { 4 } else { 8 })
    }

    /// Whether the wait is met with `value` at its address.
    pub(crate) fn holds_for(&self, value: u64) -> bool {
        let value = self.mask.map_or(value, |mask| u64::from(value as u32 & mask));
        let reference = self.reference;
        match self.comparison {
            1 => false,
            2 => value < reference,
            3 => value == reference,
            4 => value <= reference,
            5 => value > reference,
            6 => value != reference,
            7 => value >= reference,
            _ => true,
        }
    }
}

fn wait_for(this: This, address: u64, comparison: u32, reference: u64, mask: Option<u32>) {
    let _zone = larp_tracy::zone_fine!("list: wait for a memory value");
    if let Some(list) = host_list(this) {
        crate::barriers::flush(list);
    }
    let wait = ValueWait {
        address,
        comparison,
        reference,
        mask,
    };
    static SEEN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    if SEEN.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 12 {
        tracing::debug!(
            address = format_args!("{address:#x}"),
            comparison,
            reference,
            ?mask,
            met = wait.met(),
            "command lists: a list waits for a memory value"
        );
    }
    #[cfg(feature = "diagnostics")]
    if let Some(host) = host_list(this) {
        crate::capture::op(std::ptr::from_ref(host) as usize, || {
            format!(
                "WAIT VALUE at {address:#x} comparison {comparison} reference {reference:#x} mask {mask:#x?} met {}",
                wait.met()
            )
        });
    }
    // The list is cut here, and the wait stands before what follows.
    cut(this, wait);
}
extern "system" fn wait_value(
    this: This,
    address: u64,
    comparison: u32,
    reference: u32,
    mask: u32,
    _flags: u32,
) {
    wait_for(this, address, comparison, u64::from(reference), Some(mask));
}
extern "system" fn wait_value64(
    this: This,
    address: u64,
    comparison: u32,
    reference: u64,
    _flags: u32,
) {
    wait_for(this, address, comparison, reference, None);
}

/// The enhanced barriers `(group count, groups)`: the title's barrier
/// groups, PC `D3D12_BARRIER_GROUP`s of buffer and texture barriers,
/// passed to the host: the buffer barriers as global barriers with their
/// syncs and accesses, the texture barriers on the textures' host copies,
/// which are in the layouts the title states (`crate::barriers`).
extern "system" fn barrier_groups(this: This, count: u32, groups: *const u8) {
    let _zone = larp_tracy::zone_fine!("list: barrier groups");
    // Diagnostics: counted.
    #[cfg(feature = "diagnostics")]
    if count > 0 {
        crate::copystat::add(crate::copystat::C::WaitsForGroups, 1);
    }
    if count > 0 {
        maybe_cut(this, 1);
    }
    if count > 0
        && let Some(list) = host_for_barriers(this)
    {
        list.leave_mesh();
        let _orders = crate::barriers::title_groups(list, count, groups);
        #[cfg(feature = "diagnostics")]
        if _orders {
            crate::barriers::title_ordered_indirect(list);
        }
    }
}

/// The bottom-of-pipe value writes `(address, value, flush, flags)`, 32 and
/// 64 bits: made when the work recorded before them has run. Flag 1 writes
/// the GPU timestamp instead (64-bit form), flag 2 the system timestamp.
///
/// A value write into memory a value wait has named ends its host list
/// there ([`end_at_write`]): a queue waiting for it goes on when the work
/// recorded before it has run. Every write is stored in title memory when
/// its flight has run, later than its place and never earlier; for the
/// others that is all there is, which none of their readers can tell: no
/// queue waits for them, and the title's CPU reads them without a fence
/// (the clocks a few frames later for its frame statistics, the
/// watchdog's location markers at a crash).
extern "system" fn write32(this: This, address: u64, value: u32, _flush: u32, _flags: u32) {
    crate::queues::write(crate::queues::WRITE_VALUE32);
    value_written(this, address, u64::from(value));
    write_value(this, address, Written::Value(u64::from(value)), 4);
}
extern "system" fn write64(this: This, address: u64, value: u64, _flush: u32, flags: u32) {
    const GPU_TIMESTAMP: u32 = 1;
    const SYSTEM_TIMESTAMP: u32 = 2;
    let what = match flags {
        GPU_TIMESTAMP => Written::GpuTimestamp,
        SYSTEM_TIMESTAMP => Written::SystemTimestamp,
        _ => Written::Value(value),
    };
    crate::queues::write(match what {
        Written::GpuTimestamp => crate::queues::WRITE_GPU_CLOCK,
        Written::SystemTimestamp => crate::queues::WRITE_SYSTEM_CLOCK,
        _ => crate::queues::WRITE_VALUE64,
    });
    if let Written::Value(value) = what {
        value_written(this, address, value);
        write_value(this, address, what, 8);
    } else {
        defer_write(this, address, what, 8);
    }
}

/// A bottom-of-pipe value write: at its place if a value wait has named
/// its memory ([`end_at_write`]), else when its flight has run. Only where
/// submissions are sent ahead (`crate::host::late`): a submission that
/// runs at once has nothing in the air for a queue to wait behind.
fn write_value(this: This, address: u64, what: Written, bytes: usize) {
    if address != 0 && crate::host::late() && host_list(this).is_some() && waited(address, bytes) {
        crate::queues::write(crate::queues::WRITE_WAITED);
        end_at_write(this, address, what, bytes);
        return;
    }
    defer_write(this, address, what, bytes);
}

/// The title wrote a value at the bottom of the pipe (not a timestamp, not
/// a query result): listed (diagnostics).
fn value_written(this: This, address: u64, value: u64) {
    let _zone = larp_tracy::zone_fine!("list: write a value");
    if address == 0 || this.is_null() {
        return;
    }
    #[cfg(not(feature = "diagnostics"))]
    let _ = value;
    #[cfg(feature = "diagnostics")]
    if let Some(host) = host_list(this) {
        crate::capture::op(std::ptr::from_ref(host) as usize, || {
            format!("WRITE VALUE at {address:#x} value {value:#x}")
        });
    }
}

fn defer_write(this: This, address: u64, what: Written, bytes: usize) {
    if address == 0 {
        return;
    }
    if let Some(list) = host_list(this) {
        defer_write_on(list, address, what, bytes);
        return;
    }
    let _ = this;
    // Without a host GPU nothing runs later: write now.
    what.write(address as *mut u8, bytes);
}

/// [`defer_write`] into host list `list`.
fn defer_write_on(list: &crate::host::HostList, address: u64, what: Written, bytes: usize) {
    list.after_full_barrier.store(false, std::sync::atomic::Ordering::Relaxed);
    // At a piece's address (`crate::pieces`): not memory; refused (counted).
    if crate::pieces::holds(address, bytes as u64) {
        crate::pieces::refused(crate::pieces::Refused::ListWrite, address, bytes as u64);
        return;
    }
    // Into a buffer object of `crate::bufobj`'s class: it leaves the
    // class (the write lands in title memory).
    crate::bufobj::destination(address as usize, bytes);
    // Into memory the GPU owns: its host copy does not see it (said
    // once, counted).
    if crate::regions::touches_owned(address as usize, bytes) {
        crate::regions::refused(crate::regions::Refused::Write, address as usize, bytes);
    }
    list.defer_write(address as *mut u8, what, bytes);
}

fn replay_open_pix_if(list: &List, host: &crate::host::HostList, forward: bool) {
    if !forward {
        return;
    }
    for name in &list
        .open_events
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .names
    {
        host.pix_begin_event(name);
    }
}

fn apply_pix_marker(this: This, marker: crate::pix::DecodedMarker) {
    apply_pix_marker_if(this, marker, crate::pix::forward_enabled());
}

fn apply_pix_marker_if(this: This, marker: crate::pix::DecodedMarker, forward: bool) {
    crate::pix::log_marker("list", &marker);
    if !forward || this.is_null() {
        return;
    }
    // SAFETY: `this` is non-null and points to one of our live `List`s.
    let list = unsafe { &*this.cast::<List>() };
    let Some(host) = list.host.as_ref() else {
        return;
    };
    match marker.kind {
        crate::pix::EventKind::SetMarker => host.pix_set_marker(&marker.name),
        crate::pix::EventKind::BeginEvent => {
            let mut open = list.open_events.lock().unwrap_or_else(|e| e.into_inner());
            if open.names.len() >= crate::pix::MAX_LIST_EVENT_DEPTH {
                open.overflow = open.overflow.saturating_add(1);
                return;
            }
            host.pix_begin_event(&marker.name);
            open.names.push(marker.name);
        }
        crate::pix::EventKind::EndEvent => {
            let mut open = list.open_events.lock().unwrap_or_else(|e| e.into_inner());
            if open.overflow > 0 {
                open.overflow -= 1;
                return;
            }
            if open.names.pop().is_some() {
                host.pix_end_event();
            }
        }
    }
}

extern "system" fn set_marker(
    this: This,
    metadata: u32,
    data: *const std::ffi::c_void,
    size: u32,
) {
    // SAFETY: caller passes `data` readable for `size` bytes (or null/0) while recording.
    if let Some(decoded) = unsafe {
        crate::pix::decode_marker_ptr(crate::pix::EventKind::SetMarker, metadata, data, size)
    } {
        apply_pix_marker(this, decoded);
    }
}

extern "system" fn begin_event(
    this: This,
    metadata: u32,
    data: *const std::ffi::c_void,
    size: u32,
) {
    // SAFETY: caller passes `data` readable for `size` bytes (or null/0) while recording.
    if let Some(decoded) = unsafe {
        crate::pix::decode_marker_ptr(crate::pix::EventKind::BeginEvent, metadata, data, size)
    } {
        apply_pix_marker(this, decoded);
    }
}

extern "system" fn end_event(this: This) {
    if crate::pix::enabled() {
        apply_pix_marker(this, crate::pix::DecodedMarker::end_event());
    }
}

extern "system" fn insert_gpu_marker(
    this: This,
    opcode: u8,
    data: *const std::ffi::c_void,
    size: u32,
) {
    // SAFETY: caller passes `data` readable for `size` bytes (or null/0) while recording.
    if let Some(decoded) = unsafe { crate::pix::decode_gpu_marker_ptr(opcode, data, size) } {
        apply_pix_marker(this, decoded);
    }
}

extern "system" fn insert_timing_marker(_this: This, opcode: u8) {
    if crate::pix::enabled() {
        crate::pix::log_timing_marker("list", opcode);
    }
}

/// The list methods by their slot in older titles' lists (the 2020-era
/// layout): IUnknown 3, object 4, device child 1, list 1, graphics list 96
/// (59 as on PC, then console ones), then versions 1-6 (6 + 1 + 1 + 11 + 3
/// + 13): 140 slots.
const METHODS: [(usize, *const ()); 55] = [
    (0, list_query as *const ()),
    (2, list_release as *const ()),
    (7, object::parent_device as *const ()),      // 0x38
    (8, list_type as *const ()),                  // 0x40
    (9, close as *const ()),                      // 0x48
    (10, reset as *const ()),                     // 0x50
    (12, state::draw as *const ()),               // 0x60 instanced
    (13, state::draw_indexed as *const ()),       // 0x68 indexed
    (14, state::dispatch as *const ()),           // 0x70
    (15, copy_buffer_region as *const ()),        // 0x78
    (16, copy_texture_region as *const ()),       // 0x80
    (17, copy_resource as *const ()),             // 0x88
    (19, resolve as *const ()),                   // 0x98
    (20, state::topology as *const ()),           // 0xa0
    (21, state::viewports as *const ()),          // 0xa8
    (22, state::scissors as *const ()),           // 0xb0
    (23, state::blend_factor as *const ()),       // 0xb8
    (24, state::stencil_ref as *const ()),        // 0xc0
    (25, set_pipeline as *const ()),              // 0xc8
    (26, barrier as *const ()),                   // 0xd0
    (32, state::heaps as *const ()),              // 0x100
    (33, ignored_state as *const ()),             // 0x108 compute root signature
    (34, ignored_state as *const ()),             // 0x110 graphics root signature
    (35, state::compute_table as *const ()),      // 0x118
    (36, state::graphics_table as *const ()),     // 0x120
    (37, state::compute_constant as *const ()),   // 0x128
    (38, state::graphics_constant as *const ()),  // 0x130
    (39, state::compute_constants as *const ()),  // 0x138
    (40, state::graphics_constants as *const ()), // 0x140
    (41, state::compute_view as *const ()),       // 0x148 CBV
    (42, state::graphics_view as *const ()),      // 0x150 CBV
    (43, state::compute_srv as *const ()),        // 0x158 SRV
    (44, state::graphics_srv as *const ()),       // 0x160 SRV
    (45, state::compute_uav as *const ()),        // 0x168 UAV
    (46, state::graphics_uav as *const ()),       // 0x170 UAV
    (47, state::index_buffer as *const ()),       // 0x178
    (48, state::vertex_buffers as *const ()),     // 0x180
    (50, state::targets as *const ()),            // 0x190
    (51, clear_dsv as *const ()),                 // 0x198
    (52, clear_rtv as *const ()),                 // 0x1a0
    (56, set_marker as *const ()),                // 0x1c0 PIX SetMarker
    (57, begin_event as *const ()),               // 0x1c8 PIX BeginEvent
    (58, end_event as *const ()),                 // 0x1d0 PIX EndEvent
    (59, execute_indirect as *const ()),          // 0x1d8 indirect
    (60, copy_memory as *const ()),               // 0x1e0
    (68, state::depth_bounds as *const ()),       // 0x220 depth bounds
    (69, write32 as *const ()),                   // 0x228
    (70, write64 as *const ()),                   // 0x230
    (71, wait_value as *const ()),                // 0x238, 32 bits
    (72, wait_value64 as *const ()),              // 0x240, 64 bits
    (73, ignored_state as *const ()),             // 0x248 pixel shader depth order
    (83, copy_texture_region_x as *const ()),     // 0x298
    (84, copy_resource_x as *const ()),           // 0x2a0
    (124, ignored_state as *const ()),            // 0x3e0 shading rate
    (127, state::dispatch_mesh as *const ()),     // 0x3f8 mesh dispatch
];
/// The rest of [`METHODS`], kept apart only to stay readable.
const MORE_METHODS: [(usize, *const ()); 9] = [
    (28, begin_query as *const ()),            // 0xe0 BeginQuery
    (29, end_query as *const ()),              // 0xe8 EndQuery
    (30, resolve_queries as *const ()),        // 0xf0
    (78, dispatch_x as *const ()),             // 0x270
    (98, state::dispatch_mesh_x as *const ()), // 0x310
    (99, driver_hint as *const ()),            // 0x318
    // Pipeline syncs, 0x408 and 0x410 (0x418 and 0x420 on newer lists):
    // a cache action, a wait for earlier work.
    (129, sync_cache as *const ()),
    (130, sync_wait as *const ()),
    (137, reset_x as *const ()), // 0x448
];

/// Newer titles' lists (`ID3D12GraphicsCommandList` and
/// `ID3D12XboxDmaCommandList`) insert two PIX/marker methods right after
/// `SetMarker` (56 / 0x1c0), `BeginEvent` (57 / 0x1c8), and `EndEvent`
/// (58 / 0x1d0), and before `ExecuteIndirect`: slot 59 (0x1d8) =
/// `InsertGpuMarker` and slot 60 (0x1e0) = `InsertTimingMarker`. That shifts
/// `ExecuteIndirect` from 0x1d8 (59) to 0x1e8 (61) and every slot from
/// 0x1d8 (`>= 59`) on by `+2`, matching what is inferred from the title's
/// call shapes: `ExecuteIndirect` 0x1e8, bottom-of-pipe writes 0x238/0x240,
/// waits 0x248/0x250, depth bounds 0x230, shading rate 0x3f0/0x400, syncs
/// 0x418/0x420, `ResetX` 0x458 (asserts on failure).
const fn newer_slot(slot: usize) -> usize {
    if slot >= 59 { slot + 2 } else { slot }
}

/// Methods only newer titles' lists have. Slots 59/60 (`0x1d8`/`0x1e0`)
/// are Xbox `InsertGpuMarker` / `InsertTimingMarker`. `0x490` (146): the enhanced barrier
/// `(group count, groups)`, with 16-byte groups `(type, count, barriers)`
/// and 40-byte buffer barriers (title+0x95e0 builds them). `0x470` (142) `(u64)`:
/// the quad sample mask, sixteen bits of sample enables for each pixel of a
/// 2 x 2 quad, in place of the pipeline's sample mask until the next
/// pipeline set; the title sends it from its state flush before a draw, and
/// fades entities and cross-fades levels of detail with it.
/// Kept by the draw state
/// (`crate::draw::State::set_quad_mask`), which draws with a pipeline's
/// variant that kills the pixels it leaves out.
const NEWER_METHODS: [(usize, *const ()); 5] = [
    (59, insert_gpu_marker as *const ()),
    (60, insert_timing_marker as *const ()),
    (142, state::quad_mask as *const ()),
    (146, barrier_groups as *const ()),
    (148, allocate_upload as *const ()),
];

const fn list_table(newer: bool) -> [*const (); 160] {
    let mut f = object::d3d12_object(object::missing_table::<LIST, 160>());
    let mut i = 0;
    while i < METHODS.len() + MORE_METHODS.len() {
        let (slot, method) = if i < METHODS.len() {
            METHODS[i]
        } else {
            MORE_METHODS[i - METHODS.len()]
        };
        f[if newer { newer_slot(slot) } else { slot }] = method;
        i += 1;
    }
    let mut i = 0;
    while newer && i < NEWER_METHODS.len() {
        f[NEWER_METHODS[i].0] = NEWER_METHODS[i].1;
        i += 1;
    }
    f
}

/// Every slot up to the limit exists and logs, for the methods newer
/// titles add.
static LIST_FUNCTIONS: Table<160> = Table(list_table(false));
static NEWER_LIST_FUNCTIONS: Table<160> = Table(list_table(true));

#[cfg(test)]
mod wait_tests;

/// A copy of a subresource past the texture's last must not be recorded:
/// the layout lookup finds none, which is not the no-bracket path.
#[cfg(test)]
mod copy_bracket_tests {
    use super::{CopyBracket, copy_bracket};
    use crate::barriers::{
        ACCESS_COPY_SOURCE, LAYOUT_COMMON, LAYOUT_COPY_DEST, LAYOUT_COPY_SOURCE,
        LAYOUT_UNORDERED_ACCESS, WHOLE, holds, resolve_subresource_layout,
    };

    #[test]
    fn out_of_range_subresource_fails_closed() {
        // 2 mips * 3 array slices * 2 planes = 12 subresources.
        let shape = [2, 3, 2];
        let total = shape[0] * shape[1] * shape[2];
        let entries = [(WHOLE, LAYOUT_COPY_SOURCE)];

        // The last valid subresource has a layout that holds the copy's read.
        let last = resolve_subresource_layout(shape, LAYOUT_COMMON, entries, total - 1).unwrap();
        assert!(matches!(copy_bracket(Some(last)), CopyBracket::Unbracketed));

        // At and past mips * slices * planes there is no such subresource:
        // the copy must fail closed, not take the no-bracket path.
        for subresource in [total, total + 1, u32::MAX] {
            assert_eq!(resolve_subresource_layout(shape, LAYOUT_COMMON, entries, subresource), None);
            assert!(matches!(copy_bracket(None), CopyBracket::Invalid));
        }
    }

    #[test]
    fn copy_bracket_separates_held_and_unheld_layouts_from_invalid() {
        assert!(matches!(copy_bracket(None), CopyBracket::Invalid));
        for layout in [LAYOUT_COPY_SOURCE, LAYOUT_COMMON] {
            assert!(holds(layout, ACCESS_COPY_SOURCE));
            assert!(matches!(copy_bracket(Some(layout)), CopyBracket::Unbracketed));
        }
        for layout in [LAYOUT_COPY_DEST, LAYOUT_UNORDERED_ACCESS] {
            assert!(!holds(layout, ACCESS_COPY_SOURCE));
            assert!(matches!(copy_bracket(Some(layout)), CopyBracket::Around(l) if l == layout));
        }
    }
}

#[cfg(test)]
mod pix_table_tests {
    use super::*;
    use crate::host::pix_test_support::{MockListPixOp, mock_host_list};
    use crate::pix::{DecodedMarker, EventKind, MAX_LIST_EVENT_DEPTH, MarkerColor};

    fn test_list(host: crate::host::HostList) -> Box<List> {
        Box::new(List {
            object: Object::new(&NEWER_LIST_FUNCTIONS),
            kind: 0,
            put: [0; 5],
            reserved: [0; 64],
            graphics_root_headers: [0; 128],
            compute_root_headers: [0; 128],
            pipeline_shadow: [0; 8],
            newer: [0; 256],
            uploads: Default::default(),
            has_uploads: Default::default(),
            host: Some(host),
            state: Default::default(),
            earlier: Vec::new(),
            gate: Vec::new(),
            taken: std::sync::atomic::AtomicBool::new(false),
            worked: std::sync::atomic::AtomicBool::new(false),
            syncs: std::sync::atomic::AtomicU32::new(0),
            open_events: std::sync::Mutex::new(OpenEvents::default()),
            cut_units: 0,
        })
    }

    #[test]
    fn closed_recording_transfers_uploads_and_leaves_the_spare_empty() {
        let mut list = test_list(mock_host_list().0);
        let this: This = std::ptr::from_mut::<List>(&mut *list).cast();
        let address = allocate_upload(this, 24, 32);
        assert!(!address.is_null());
        assert_eq!(address as usize % 32, 0);
        assert!(*list.has_uploads.get_mut());
        assert_eq!(close(this), S_OK);
        let host = list.host.take().unwrap();
        let (uploads, _state) = list.take_recording(&host);
        assert_eq!(uploads.len(), 1);
        assert!(uploads[0].as_ptr_range().contains(&address.cast_const()));
        assert!(!*list.has_uploads.get_mut());
        assert!(list.uploads.get_mut().unwrap().is_empty());
    }

    fn marker(kind: EventKind, name: &str) -> DecodedMarker {
        DecodedMarker {
            kind,
            name: name.to_owned(),
            color: MarkerColor::None,
            timestamp: 0,
        }
    }

    #[test]
    fn work_flushes_pending_rt_before_binding_and_skips_when_idle() {
        let (mut host, log) = mock_host_list();
        host.pending_barriers = crate::barriers::Pending::with_deferred(true);
        let mut list = test_list(host);
        let this: This = std::ptr::from_mut::<List>(&mut *list).cast();
        let mut idle_calls = 0;
        with_work(this, |_, _| {
            assert!(log.ops.lock().unwrap().is_empty());
            idle_calls += 1;
        });
        assert_eq!(idle_calls, 1);

        let host = list.host.as_ref().unwrap();
        crate::barriers::begin_rt(host, false, [(1, 5)].into_iter());
        let mut rt_calls = 0;
        with_work(this, |_, _| {
            assert_eq!(log.ops.lock().unwrap().len(), 2);
            rt_calls += 1;
        });
        assert_eq!(rt_calls, 1);
        host.close();
        log.assert_no_failures();
        assert_eq!(log.ops.lock().unwrap().len(), 3);
    }

    #[test]
    fn old_and_newer_list_marker_slots_match_title_layout() {
        let older = list_table(false);
        assert_eq!(older[56], set_marker as *const ());
        assert_eq!(older[57], begin_event as *const ());
        assert_eq!(older[58], end_event as *const ());
        assert_eq!(older[59], execute_indirect as *const ());
        assert_eq!(older[60], copy_memory as *const ());

        let newer = list_table(true);
        assert_eq!(newer[56], set_marker as *const ());
        assert_eq!(newer[57], begin_event as *const ());
        assert_eq!(newer[58], end_event as *const ());
        assert_eq!(newer[59], insert_gpu_marker as *const ());
        assert_eq!(newer[60], insert_timing_marker as *const ());
        assert_eq!(newer[61], execute_indirect as *const ());
        assert_eq!(newer[62], copy_memory as *const ());
        assert_eq!(newer[142], state::quad_mask as *const ());
        assert_eq!(newer[146], barrier_groups as *const ());
        assert_eq!(newer[148], allocate_upload as *const ());
    }

    #[test]
    fn only_barrier_groups_can_reuse_a_full_wait() {
        use std::sync::atomic::Ordering::Relaxed;
        let (host, log) = mock_host_list();
        let mut list = test_list(host);
        let this: This = std::ptr::from_mut::<List>(&mut *list).cast();
        let covered = || host_for_barriers(this).unwrap().after_full_barrier.load(Relaxed);
        assert!(!covered());
        sync_wait(this, 0, 0, 0, 0);
        assert!(covered());
        host_list(this).unwrap();
        assert!(!covered());
        sync_wait(this, 0, 0, 0, 0);
        assert!(covered());
        with_recording(this, |_| { assert!(!covered()); false }).unwrap();
        log.assert_no_failures();
    }

    #[test]
    fn replay_open_pix_restores_scopes_across_cut_and_end_at_write() {
        let (part0, log0) = mock_host_list();
        let mut list = test_list(part0);
        let this: This = std::ptr::from_mut::<List>(&mut *list).cast();

        apply_pix_marker_if(this, marker(EventKind::BeginEvent, "Frame"), true);
        apply_pix_marker_if(this, marker(EventKind::BeginEvent, "Shadows"), true);
        apply_pix_marker_if(this, marker(EventKind::SetMarker, "Cascade0"), true);

        // Touch part0 so `cut` splits the recording instead of merging into `gate`.
        let mut scratch_word: u64 = 0;
        let scratch_addr = (&raw mut scratch_word) as u64;
        list.host
            .as_ref()
            .unwrap()
            .defer_write(scratch_addr as *mut u8, Written::Value(1), 4);

        let (part1, log1) = mock_host_list();
        let zero_wait = ValueWait {
            address: 0,
            comparison: 0,
            reference: 0,
            mask: None,
        };
        cut_with(this, zero_wait, true, || Some(part1));

        // Part 0 closed with 2 balanced EndEvents; Part 1 immediately replayed
        // both open BeginEvent scopes in stack order.
        log0.assert_no_failures();
        assert_eq!(
            *log0.ops.lock().unwrap(),
            vec![
                MockListPixOp::BeginEvent("Frame".to_owned()),
                MockListPixOp::BeginEvent("Shadows".to_owned()),
                MockListPixOp::SetMarker("Cascade0".to_owned()),
                MockListPixOp::EndEvent,
                MockListPixOp::EndEvent,
                MockListPixOp::Close,
            ]
        );
        assert_eq!(list.host.as_ref().unwrap().pix_depth(), 2);
        log1.assert_no_failures();
        assert_eq!(
            *log1.ops.lock().unwrap(),
            vec![
                MockListPixOp::BeginEvent("Frame".to_owned()),
                MockListPixOp::BeginEvent("Shadows".to_owned()),
            ]
        );

        // Close "Shadows" and open "Lighting" on Part 1, then split via `end_at_write`.
        apply_pix_marker_if(this, DecodedMarker::end_event(), true);
        apply_pix_marker_if(this, marker(EventKind::BeginEvent, "Lighting"), true);
        let (part2, log2) = mock_host_list();
        end_at_write_with(this, scratch_addr, Written::Value(2), 4, true, || {
            Some(part2)
        });

        log1.assert_no_failures();
        assert_eq!(
            *log1.ops.lock().unwrap(),
            vec![
                MockListPixOp::BeginEvent("Frame".to_owned()),
                MockListPixOp::BeginEvent("Shadows".to_owned()),
                MockListPixOp::EndEvent,
                MockListPixOp::BeginEvent("Lighting".to_owned()),
                MockListPixOp::EndEvent,
                MockListPixOp::EndEvent,
                MockListPixOp::Close,
            ]
        );
        assert_eq!(list.host.as_ref().unwrap().pix_depth(), 2);
        log2.assert_no_failures();
        assert_eq!(
            *log2.ops.lock().unwrap(),
            vec![
                MockListPixOp::BeginEvent("Frame".to_owned()),
                MockListPixOp::BeginEvent("Lighting".to_owned()),
            ]
        );

        // Final close balances the 2 open scopes on Part 2.
        assert_eq!(close(this), S_OK);
        assert_eq!(list.host.as_ref().unwrap().pix_depth(), 0);
        log2.assert_no_failures();
        assert_eq!(
            *log2.ops.lock().unwrap(),
            vec![
                MockListPixOp::BeginEvent("Frame".to_owned()),
                MockListPixOp::BeginEvent("Lighting".to_owned()),
                MockListPixOp::EndEvent,
                MockListPixOp::EndEvent,
                MockListPixOp::Close,
            ]
        );
    }

    #[test]
    fn list_event_cap_keeps_open_events_and_host_pix_depth_in_sync() {
        let (host, log) = mock_host_list();
        let mut list = test_list(host);
        let this: This = std::ptr::from_mut::<List>(&mut *list).cast();

        // Stray EndEvent on an empty list must never reach the host.
        apply_pix_marker_if(this, DecodedMarker::end_event(), true);
        assert!(log.ops.lock().unwrap().is_empty());

        for i in 0..(MAX_LIST_EVENT_DEPTH + 8) {
            apply_pix_marker_if(this, marker(EventKind::BeginEvent, &format!("s-{i}")), true);
        }

        {
            let open = list.open_events.lock().unwrap();
            assert_eq!(open.names.len(), MAX_LIST_EVENT_DEPTH);
            assert_eq!(open.overflow, 8);
        }
        assert_eq!(
            list.host.as_ref().unwrap().pix_depth() as usize,
            MAX_LIST_EVENT_DEPTH
        );
        assert_eq!(log.ops.lock().unwrap().len(), MAX_LIST_EVENT_DEPTH);

        // First 8 EndEvents consume the overflowed BeginEvents with zero host EndEvents.
        for _ in 0..8 {
            apply_pix_marker_if(this, DecodedMarker::end_event(), true);
        }
        {
            let open = list.open_events.lock().unwrap();
            assert_eq!(open.names.len(), MAX_LIST_EVENT_DEPTH);
            assert_eq!(open.overflow, 0);
        }
        assert_eq!(
            list.host.as_ref().unwrap().pix_depth() as usize,
            MAX_LIST_EVENT_DEPTH
        );
        assert_eq!(log.ops.lock().unwrap().len(), MAX_LIST_EVENT_DEPTH);

        // One more EndEvent now closes exactly one real scope.
        apply_pix_marker_if(this, DecodedMarker::end_event(), true);
        assert_eq!(
            list.open_events.lock().unwrap().names.len(),
            MAX_LIST_EVENT_DEPTH - 1
        );
        assert_eq!(
            list.host.as_ref().unwrap().pix_depth() as usize,
            MAX_LIST_EVENT_DEPTH - 1
        );
        assert_eq!(
            log.ops.lock().unwrap().last(),
            Some(&MockListPixOp::EndEvent)
        );

        // Reopen 1 to reach cap, then overflow by 2, then close those 2 overflowed scopes.
        for i in 0..3 {
            apply_pix_marker_if(
                this,
                marker(EventKind::BeginEvent, &format!("reopen-{i}")),
                true,
            );
        }
        {
            let open = list.open_events.lock().unwrap();
            assert_eq!(open.names.len(), MAX_LIST_EVENT_DEPTH);
            assert_eq!(open.overflow, 2);
        }
        assert_eq!(
            list.host.as_ref().unwrap().pix_depth() as usize,
            MAX_LIST_EVENT_DEPTH
        );

        for _ in 0..2 {
            apply_pix_marker_if(this, DecodedMarker::end_event(), true);
        }
        {
            let open = list.open_events.lock().unwrap();
            assert_eq!(open.names.len(), MAX_LIST_EVENT_DEPTH);
            assert_eq!(open.overflow, 0);
        }
        assert_eq!(
            list.host.as_ref().unwrap().pix_depth() as usize,
            MAX_LIST_EVENT_DEPTH
        );

        assert_eq!(close(this), S_OK);
        assert_eq!(list.host.as_ref().unwrap().pix_depth(), 0);
        log.assert_no_failures();
        let recorded = log.ops.lock().unwrap();
        let begins = recorded
            .iter()
            .filter(|op| matches!(op, MockListPixOp::BeginEvent(_)))
            .count();
        let ends = recorded
            .iter()
            .filter(|op| matches!(op, MockListPixOp::EndEvent))
            .count();
        assert_eq!(begins, MAX_LIST_EVENT_DEPTH + 1);
        assert_eq!(begins, ends);
    }

    #[test]
    fn with_state_raw_drops_returned_value_after_releasing_list_state_lock() {
        use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

        struct StateLockDropProbe<'a> {
            state: &'a super::recording::State,
            drops: &'a AtomicUsize,
            saw_lock_free: &'a AtomicBool,
        }

        impl Drop for StateLockDropProbe<'_> {
            fn drop(&mut self) {
                self.drops.fetch_add(1, Ordering::SeqCst);
                if !self.state.is_busy() {
                    self.saw_lock_free.store(true, Ordering::SeqCst);
                }
            }
        }

        let (host, _) = mock_host_list();
        let list = test_list(host);
        let this: This = std::ptr::from_ref::<List>(&*list).cast();

        let inner_drops = AtomicUsize::new(0);
        let inner_saw_free = AtomicBool::new(false);
        let returned_drops = AtomicUsize::new(0);
        let returned_saw_free = AtomicBool::new(false);

        let deferred = with_state_raw(this, false, |_host, _state| {
            // Positive control: `List::state` IS held inside the closure, so a
            // value dropped before `with_state_raw` returns sees it busy.
            assert!(list.state.is_busy());
            drop(StateLockDropProbe {
                state: &list.state,
                drops: &inner_drops,
                saw_lock_free: &inner_saw_free,
            });
            assert_eq!(inner_drops.load(Ordering::SeqCst), 1);
            assert!(
                !inner_saw_free.load(Ordering::SeqCst),
                "positive control: dropping inside with_state_raw must observe List::state locked"
            );
            StateLockDropProbe {
                state: &list.state,
                drops: &returned_drops,
                saw_lock_free: &returned_saw_free,
            }
        });
        assert!(deferred.is_some());
        assert_eq!(
            returned_drops.load(Ordering::SeqCst),
            0,
            "returned deferred-drop value must stay alive until caller drops it"
        );
        drop(deferred);
        assert_eq!(returned_drops.load(Ordering::SeqCst), 1);
        assert!(
            returned_saw_free.load(Ordering::SeqCst),
            "returned value (e.g. evicted bind buffers from reset) must drop strictly after List::state unlocks"
        );
    }
}

#[cfg(test)]
mod legacy_barrier_tests {
    use super::{Barrier, LegacyBarrierHost, This, resolve_legacy_barrier};
    use std::sync::Arc;

    #[test]
    fn uav_barrier_on_depth_twin_retains_twin_and_rewrites_pointer() {
        let twin = Arc::new(10u32);
        let title_depth = 0x1000usize as This;
        let host_twin_ptr = 0x2000usize as This;
        let b = Barrier { kind: 2, flags: 0, first: title_depth, second: 0, last: 0 };

        let mut held_twins: Vec<Arc<u32>> = Vec::new();
        let mut held_owned: Vec<Arc<u32>> = Vec::new();
        let out = resolve_legacy_barrier(
            &b,
            |r, prefer_twin| {
                assert_eq!(r, title_depth);
                assert!(prefer_twin);
                Some(LegacyBarrierHost::Twin(host_twin_ptr, Arc::clone(&twin)))
            },
            |t| held_twins.push(t),
            |o| held_owned.push(o),
        )
        .expect("resolved UAV barrier");

        assert_eq!(out.first, host_twin_ptr);
        assert_eq!(held_twins.len(), 1);
        assert!(held_owned.is_empty());

        let weak = Arc::downgrade(&twin);
        drop(twin);
        assert!(weak.upgrade().is_some(), "twin must remain alive while list holds it");
        held_twins.clear();
        assert!(weak.upgrade().is_none(), "twin must drop once list clears");
    }

    #[test]
    fn uav_and_aliasing_barriers_on_owned_textures_retain_owners() {
        let owned_a = Arc::new(1u32);
        let owned_b = Arc::new(2u32);
        let title_a = 0x1000usize as This;
        let title_b = 0x2000usize as This;
        let host_a = 0xA000usize as This;
        let host_b = 0xB000usize as This;

        let alias = Barrier {
            kind: 1,
            flags: 0,
            first: title_a,
            second: title_b as u64,
            last: 0,
        };
        let mut held_twins: Vec<Arc<u32>> = Vec::new();
        let mut held_owned: Vec<Arc<u32>> = Vec::new();
        let out_alias = resolve_legacy_barrier(
            &alias,
            |r, prefer_twin| {
                assert!(!prefer_twin);
                if r == title_a {
                    Some(LegacyBarrierHost::Owned(host_a, Arc::clone(&owned_a)))
                } else {
                    Some(LegacyBarrierHost::Owned(host_b, Arc::clone(&owned_b)))
                }
            },
            |t| held_twins.push(t),
            |o| held_owned.push(o),
        )
        .expect("resolved aliasing barrier");

        assert_eq!(out_alias.first, host_a);
        assert_eq!(out_alias.second, host_b as u64);
        assert!(held_twins.is_empty());
        assert_eq!(held_owned.len(), 2);

        let uav = Barrier { kind: 2, flags: 0, first: title_a, second: 0, last: 0 };
        let out_uav = resolve_legacy_barrier(
            &uav,
            |r, prefer_twin| {
                assert_eq!(r, title_a);
                assert!(prefer_twin);
                Some(LegacyBarrierHost::Owned(host_a, Arc::clone(&owned_a)))
            },
            |t| held_twins.push(t),
            |o| held_owned.push(o),
        )
        .expect("resolved owned UAV barrier");

        assert_eq!(out_uav.first, host_a);
        assert_eq!(Arc::strong_count(&owned_a), 3);
        assert_eq!(Arc::strong_count(&owned_b), 2);
    }

    #[test]
    fn aliasing_barrier_rejecting_second_resource_retains_nothing() {
        let owned_a = Arc::new(1u32);
        let title_a = 0x1000usize as This;
        let title_b = 0x2000usize as This;
        let host_a = 0xA000usize as This;
        let alias = Barrier {
            kind: 1,
            flags: 0,
            first: title_a,
            second: title_b as u64,
            last: 0,
        };

        let mut held_twins: Vec<Arc<u32>> = Vec::new();
        let mut held_owned: Vec<Arc<u32>> = Vec::new();
        let out = resolve_legacy_barrier(
            &alias,
            |r, _| {
                if r == title_a {
                    Some(LegacyBarrierHost::Owned(host_a, Arc::clone(&owned_a)))
                } else {
                    None
                }
            },
            |t| held_twins.push(t),
            |o| held_owned.push(o),
        );

        assert!(out.is_none());
        assert!(held_twins.is_empty());
        assert!(held_owned.is_empty());
        assert_eq!(Arc::strong_count(&owned_a), 1);
    }

    #[test]
    fn null_and_title_managed_barriers_retain_nothing() {
        let null_uav = Barrier { kind: 2, flags: 0, first: std::ptr::null(), second: 0, last: 0 };
        let mut held_twins: Vec<Arc<u32>> = Vec::new();
        let mut held_owned: Vec<Arc<u32>> = Vec::new();
        let out_null = resolve_legacy_barrier(
            &null_uav,
            |_, _| -> Option<LegacyBarrierHost<Arc<u32>, Arc<u32>>> {
                panic!("null barrier should not resolve")
            },
            |t| held_twins.push(t),
            |o| held_owned.push(o),
        )
        .expect("null UAV barrier");
        assert!(out_null.first.is_null());

        let title_uav = Barrier { kind: 2, flags: 0, first: 0x3000usize as This, second: 0, last: 0 };
        let out_title = resolve_legacy_barrier(
            &title_uav,
            |_, _| Some(LegacyBarrierHost::<Arc<u32>, Arc<u32>>::Null),
            |t| held_twins.push(t),
            |o| held_owned.push(o),
        )
        .expect("title-managed UAV barrier");
        assert!(out_title.first.is_null());
        assert!(held_twins.is_empty());
        assert!(held_owned.is_empty());
    }
}

#[cfg(test)]
mod spec_guard_tests {
    use super::{
        ALLOCATOR_IIDS, BlockLayout, COPY_DEST, COPY_SOURCE, CopyLocation, LIST_IIDS,
        ResolveDispatch, S_OK, STAGED_COPY_NO_BUFFER, STAGED_COPY_REFUSED, STAGED_COPY_STAGED,
        StagedTextureCopyStats, TextureCopyRoute, This, close, concrete_copy_format,
        copy_format_block, copy_format_family, copy_texture_region, create_allocator, create_list,
        dsv_clear_flags, format_staged_texture_copy_line, host_list, host_lists_of,
        indirect_buffer_address, indirect_record_bytes, note_incompatible_texture_copy,
        plan_staged_texture_copy, record_staged_copy, resolve_dispatch, resolve_range_fits,
        same_subresource_copy_conflicts, take_staged_texture_copy_stats, texture_copy_route,
        try_stage_cross_format_texture_copy,
    };
    use windows::Win32::Foundation::RECT;
    use windows::Win32::Graphics::Direct3D12::{
        D3D12_BOX, D3D12_RESOURCE_DESC, D3D12_RESOURCE_DIMENSION_TEXTURE1D,
        D3D12_RESOURCE_DIMENSION_TEXTURE2D, D3D12_RESOURCE_DIMENSION_TEXTURE3D,
        D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL, D3D12_RESOURCE_FLAG_NONE,
    };
    use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT, DXGI_SAMPLE_DESC};

    fn resolve_texture(
        width: u64,
        height: u32,
        mips: u16,
        slices: u16,
        samples: u32,
    ) -> D3D12_RESOURCE_DESC {
        D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: width,
            Height: height,
            MipLevels: mips,
            DepthOrArraySize: slices,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: samples,
                Quality: 0,
            },
            ..Default::default()
        }
    }

    fn region(right: i32, bottom: i32) -> Result<ResolveDispatch, &'static str> {
        Ok(ResolveDispatch::Region(RECT {
            left: 0,
            top: 0,
            right,
            bottom,
        }))
    }

    #[test]
    fn resolve_clips_equal_bases_to_the_selected_mip() {
        let dst = resolve_texture(257, 3, 4, 3, 1);
        let src = resolve_texture(257, 3, 1, 3, 4);
        // Four mips per slice, three slices per plane: plane 1, slice 2, mip 2.
        assert_eq!(
            resolve_dispatch(&dst, [4, 3, 2], 22, &src, [1, 3, 2], 5),
            region(64, 1)
        );
        assert_eq!(
            resolve_dispatch(&dst, [4, 3, 2], 24, &src, [1, 3, 2], 5),
            Err("subresource index out of range")
        );
        assert_eq!(
            resolve_dispatch(&dst, [4, 3, 2], 22, &src, [1, 3, 2], 6),
            Err("subresource index out of range")
        );
    }

    #[test]
    fn resolve_uses_region_for_matching_mips_of_different_bases() {
        let dst = resolve_texture(512, 256, 3, 2, 1);
        let src = resolve_texture(256, 128, 1, 2, 4);
        // Slice 1, mip 1 of the destination matches slice 1 of the MSAA source.
        assert_eq!(
            resolve_dispatch(&dst, [3, 2, 1], 4, &src, [1, 2, 1], 1),
            region(256, 128)
        );
    }

    #[test]
    fn resolve_uses_full_for_matching_bases_and_selected_slices() {
        let dst = resolve_texture(512, 256, 3, 3, 1);
        let src = resolve_texture(512, 256, 1, 3, 4);
        assert_eq!(
            resolve_dispatch(&dst, [3, 3, 1], 6, &src, [1, 3, 1], 1),
            Ok(ResolveDispatch::Full)
        );
    }

    #[test]
    fn resolve_uses_region_for_different_array_sizes() {
        let dst = resolve_texture(128, 64, 1, 1, 1);
        let src = resolve_texture(128, 64, 1, 2, 4);
        assert_eq!(
            resolve_dispatch(&dst, [1, 1, 1], 0, &src, [1, 2, 1], 1),
            region(128, 64)
        );
    }

    #[test]
    fn resolve_clips_each_axis_to_the_smaller_extent() {
        let dst = resolve_texture(256, 64, 1, 1, 1);
        let src = resolve_texture(128, 128, 1, 1, 4);
        assert_eq!(
            resolve_dispatch(&dst, [1; 3], 0, &src, [1; 3], 0),
            region(128, 64)
        );
    }

    #[test]
    fn resolve_requires_msaa_to_single_sample_2d_textures() {
        use windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_DIMENSION_TEXTURE3D;

        let dst = resolve_texture(128, 64, 1, 1, 1);
        let src = resolve_texture(128, 64, 1, 1, 4);
        let volume_dst = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE3D,
            ..dst
        };
        let volume_src = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE3D,
            ..src
        };
        let dispatch = |to, from| resolve_dispatch(to, [1; 3], 0, from, [1; 3], 0);
        assert_eq!(dispatch(&dst, &src), Ok(ResolveDispatch::Full));
        assert_eq!(dispatch(&volume_dst, &src), Err("non-Texture2D resource"));
        assert_eq!(dispatch(&dst, &volume_src), Err("non-Texture2D resource"));
        assert_eq!(dispatch(&dst, &dst), Err("invalid MSAA sample counts"));
        assert_eq!(dispatch(&src, &src), Err("invalid MSAA sample counts"));
    }

    #[test]
    fn resolve_rejects_extents_outside_rect_range_before_clipping() {
        let dst = resolve_texture(128, 64, 1, 1, 1);
        let src = resolve_texture(128, 64, 1, 1, 4);
        let wide = resolve_texture(i32::MAX as u64 + 1, 64, 1, 1, 1);
        let tall = resolve_texture(128, i32::MAX as u32 + 1, 1, 1, 4);
        let dispatch = |to, from| resolve_dispatch(to, [1; 3], 0, from, [1; 3], 0);
        assert_eq!(dispatch(&dst, &src), Ok(ResolveDispatch::Full));
        assert_eq!(dispatch(&wide, &src), Err("resolve extent overflow"));
        assert_eq!(dispatch(&dst, &tall), Err("resolve extent overflow"));
    }

    #[test]
    fn same_subresource_copy_conflicts_enforces_subresource_and_box_overlap() {
        // Different subresources on the same resource never conflict.
        assert!(!same_subresource_copy_conflicts(1, 0, 0, 0, 0, None));
        assert!(!same_subresource_copy_conflicts(1, 0, 0, 0, 0, Some([0, 0, 0, 64, 64, 1])));

        // Same subresource: full-subresource copy (None) or degenerate boxes must be skipped.
        assert!(same_subresource_copy_conflicts(0, 0, 0, 0, 0, None));
        assert!(same_subresource_copy_conflicts(0, 0, 64, 0, 0, None));
        assert!(same_subresource_copy_conflicts(0, 0, 64, 0, 0, Some([0, 0, 0, 0, 16, 1])));
        assert!(same_subresource_copy_conflicts(0, 0, 64, 0, 0, Some([8, 0, 0, 4, 16, 1])));
        assert!(same_subresource_copy_conflicts(0, 0, 0, 64, 0, Some([0, 16, 0, 16, 16, 1])));
        assert!(same_subresource_copy_conflicts(0, 0, 0, 0, 1, Some([0, 0, 2, 16, 16, 1])));

        // Same subresource: non-overlapping atlas/tile blits along X, Y, Z, and reverse order.
        assert!(!same_subresource_copy_conflicts(0, 0, 64, 0, 0, Some([0, 0, 0, 64, 64, 1])));
        assert!(!same_subresource_copy_conflicts(0, 0, 0, 64, 0, Some([0, 0, 0, 64, 64, 1])));
        assert!(!same_subresource_copy_conflicts(0, 0, 0, 0, 1, Some([0, 0, 0, 64, 64, 1])));
        assert!(!same_subresource_copy_conflicts(0, 0, 0, 0, 0, Some([64, 0, 0, 128, 64, 1])));

        // Same subresource: overlapping boxes on all three axes.
        assert!(same_subresource_copy_conflicts(0, 0, 0, 0, 0, Some([0, 0, 0, 64, 64, 1])));
        assert!(same_subresource_copy_conflicts(0, 0, 32, 32, 0, Some([0, 0, 0, 64, 64, 1])));
        assert!(same_subresource_copy_conflicts(0, 0, 0, 0, 0, Some([32, 32, 0, 96, 96, 1])));

        // High coordinates near u32::MAX must not wrap during dst_max computation.
        assert!(!same_subresource_copy_conflicts(
            0,
            0,
            u32::MAX - 2,
            0,
            0,
            Some([0, 0, 0, 8, 1, 1]),
        ));
        assert!(same_subresource_copy_conflicts(
            0,
            0,
            u32::MAX - 4,
            0,
            0,
            Some([u32::MAX - 8, 0, 0, u32::MAX, 1, 1]),
        ));
    }

    #[test]
    fn dsv_clear_flags_rejects_zero_and_keeps_depth_stencil_bits() {
        assert_eq!(dsv_clear_flags(0), None);
        assert_eq!(dsv_clear_flags(0x8000_0000), None);
        assert_eq!(dsv_clear_flags(0xFFFF_FFFC), None);
        assert_eq!(dsv_clear_flags(1), Some(1));
        assert_eq!(dsv_clear_flags(2), Some(2));
        assert_eq!(dsv_clear_flags(3), Some(3));
        assert_eq!(dsv_clear_flags(0xFFFF_FFFF), Some(3));
    }

    #[test]
    fn resolve_range_fits_rejects_unaligned_overflow_and_out_of_bounds() {
        assert!(resolve_range_fits(0, 4, 8, 32));
        assert!(resolve_range_fits(16, 2, 8, 32));
        assert!(resolve_range_fits(0, 1, 88, 88));
        assert!(resolve_range_fits(8, 0, 8, 8));
        assert!(!resolve_range_fits(4, 1, 8, 32));
        assert!(!resolve_range_fits(1, 1, 8, 32));
        assert!(!resolve_range_fits(7, 1, 8, 32));
        assert!(!resolve_range_fits(24, 2, 8, 32));
        assert!(!resolve_range_fits(u64::MAX - 7, 1, 8, u64::MAX));
        assert!(!resolve_range_fits(0, u64::MAX, 88, u64::MAX));
    }

    #[test]
    fn indirect_record_bytes_validates_stride_alignment_and_max() {
        assert_eq!(indirect_record_bytes(&[[0, 0, 0, 0]], 16, 4), Some(64));
        assert_eq!(indirect_record_bytes(&[[0, 0, 0, 0]], 24, 2), Some(48));
        assert_eq!(indirect_record_bytes(&[[1, 0, 0, 0]], 20, 2), Some(40));
        assert_eq!(indirect_record_bytes(&[[2, 0, 0, 0]], 12, 3), Some(36));
        assert_eq!(indirect_record_bytes(&[[10, 0, 0, 0]], 12, 2), Some(24));
        assert_eq!(indirect_record_bytes(&[[105, 0, 0, 0]], 16, 1), Some(16));
        // Zero max, too-small stride, unaligned stride, empty/multi-arg, or unsupported kind.
        assert_eq!(indirect_record_bytes(&[[0, 0, 0, 0]], 16, 0), None);
        assert_eq!(indirect_record_bytes(&[[1, 0, 0, 0]], 16, 1), None);
        assert_eq!(indirect_record_bytes(&[[2, 0, 0, 0]], 8, 1), None);
        assert_eq!(indirect_record_bytes(&[[0, 0, 0, 0]], 18, 1), None);
        assert_eq!(indirect_record_bytes(&[], 16, 1), None);
        assert_eq!(indirect_record_bytes(&[[0, 0, 0, 0], [1, 0, 0, 0]], 32, 1), None);
        assert_eq!(indirect_record_bytes(&[[99, 0, 0, 0]], 16, 1), None);
    }

    #[test]
    fn indirect_buffer_address_checks_alignment_width_and_overflow() {
        assert_eq!(indirect_buffer_address(0x1000, 64, 16, 32), Some(0x1010));
        assert_eq!(indirect_buffer_address(0x1000, 64, 32, 32), Some(0x1020));
        assert_eq!(indirect_buffer_address(0x1000, 64, 0, 0), None);
        assert_eq!(indirect_buffer_address(0x1000, 64, 2, 16), None);
        assert_eq!(indirect_buffer_address(0x1000, 64, 48, 32), None);
        assert_eq!(indirect_buffer_address(u64::MAX - 8, 64, 16, 16), None);
        assert_eq!(indirect_buffer_address(0x1000, 64, u64::MAX, 4), None);
    }

    fn copy_texture_desc(
        format: u32,
        width: u64,
        height: u32,
        mips: u16,
        depth_or_array: u16,
    ) -> D3D12_RESOURCE_DESC {
        D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: width,
            Height: height,
            DepthOrArraySize: depth_or_array,
            MipLevels: mips,
            Format: DXGI_FORMAT(format as i32),
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Flags: D3D12_RESOURCE_FLAG_NONE,
            ..Default::default()
        }
    }

    #[test]
    fn texture_copy_route_stages_incompatible_same_block_families_and_keeps_same_family_direct() {
        const BC16: BlockLayout = BlockLayout { bytes: 16, dim: 4 };
        const BC8: BlockLayout = BlockLayout { bytes: 8, dim: 4 };
        const TEXEL4: BlockLayout = BlockLayout { bytes: 4, dim: 1 };
        const TEXEL8: BlockLayout = BlockLayout { bytes: 8, dim: 1 };
        const TEXEL1: BlockLayout = BlockLayout { bytes: 1, dim: 1 };

        // Identical formats stay on the direct fast path.
        for f in [98, 77, 28, 65, 115] {
            assert_eq!(texture_copy_route(f, f), TextureCopyRoute::Direct, "identical format {f}");
        }

        // Same-family typeless / typed / sRGB pairs stay direct.
        for family_group in [
            &[97u32, 98, 99][..], // BC7
            &[76, 77, 78],        // BC3
            &[70, 71, 72],        // BC1
            &[73, 74, 75],        // BC2
            &[79, 80, 81],        // BC4
            &[82, 83, 84],        // BC5
            &[94, 95, 96],        // BC6H
            &[27, 28, 29, 30, 31, 32], // R8G8B8A8
            &[87, 90, 91],             // B8G8R8A8
            &[88, 92, 93],             // B8G8R8X8
            &[39, 40, 41, 42, 43],     // R32
            &[53, 54, 55, 56, 57, 58, 59], // R16
            &[60, 61, 62, 63, 64],     // R8 (excluding A8 = 65)
        ] {
            for &a in family_group {
                for &b in family_group {
                    assert_eq!(
                        texture_copy_route(a, b),
                        TextureCopyRoute::Direct,
                        "same-family {a} -> {b}"
                    );
                }
            }
        }

        // D3D12 native uncompressed <-> BC same block byte width stay direct.
        for (a, b) in [(3, 98), (2, 77), (17, 71), (11, 80)] {
            assert_eq!(texture_copy_route(a, b), TextureCopyRoute::Direct);
            assert_eq!(texture_copy_route(b, a), TextureCopyRoute::Direct);
        }

        // Multi-planar / stencil cross-copy preserved on direct path.
        assert_eq!(texture_copy_route(45, 61), TextureCopyRoute::Direct);
        assert_eq!(texture_copy_route(61, 45), TextureCopyRoute::Direct);

        // Cross-family 16-byte BC pairs (notably BC3 <-> BC7) require buffer staging.
        for a in [76u32, 77, 78] {
            for b in [97u32, 98, 99] {
                assert_eq!(texture_copy_route(a, b), TextureCopyRoute::Staged(BC16));
                assert_eq!(texture_copy_route(b, a), TextureCopyRoute::Staged(BC16));
            }
        }
        for (a, b) in [(74, 98), (83, 77), (95, 98)] {
            assert_eq!(texture_copy_route(a, b), TextureCopyRoute::Staged(BC16));
            assert_eq!(texture_copy_route(b, a), TextureCopyRoute::Staged(BC16));
        }

        // Cross-family 8-byte BC pairs (BC1 <-> BC4).
        for (a, b) in [(71, 80), (70, 81)] {
            assert_eq!(texture_copy_route(a, b), TextureCopyRoute::Staged(BC8));
            assert_eq!(texture_copy_route(b, a), TextureCopyRoute::Staged(BC8));
        }

        // Cross-family uncompressed same-texel-size pairs (including R8_UNORM <-> A8_UNORM).
        for (a, b) in [(28, 87), (42, 28), (42, 67), (26, 42)] {
            assert_eq!(texture_copy_route(a, b), TextureCopyRoute::Staged(TEXEL4));
            assert_eq!(texture_copy_route(b, a), TextureCopyRoute::Staged(TEXEL4));
        }
        assert_eq!(texture_copy_route(10, 17), TextureCopyRoute::Staged(TEXEL8));
        assert_eq!(texture_copy_route(17, 10), TextureCopyRoute::Staged(TEXEL8));
        assert_eq!(texture_copy_route(61, 65), TextureCopyRoute::Staged(TEXEL1));
        assert_eq!(texture_copy_route(65, 61), TextureCopyRoute::Staged(TEXEL1));

        // Mismatched block/texel sizes and UNKNOWN are incompatible.
        for (a, b) in [(71, 98), (80, 77), (61, 28), (0, 0), (0, 98), (77, 0)] {
            assert_eq!(
                texture_copy_route(a, b),
                TextureCopyRoute::Incompatible,
                "incompatible {a} -> {b}"
            );
        }
    }

    #[test]
    fn concrete_copy_format_maps_every_typeless_format_within_its_family() {
        let typeless = [
            1u32, 5, 9, 15, 23, 27, 33, 39, 48, 53, 60, 70, 73, 76, 79, 82, 90, 92, 94, 97,
        ];
        for f in 1u32..=115 {
            if let Some(block) = copy_format_block(f) {
                let concrete = concrete_copy_format(f);
                assert_eq!(
                    copy_format_family(concrete),
                    copy_format_family(f),
                    "format {f} -> {concrete} changed family"
                );
                assert_eq!(
                    copy_format_block(concrete),
                    Some(block),
                    "format {f} -> {concrete} changed block layout"
                );
                if typeless.contains(&f) {
                    assert_ne!(concrete, f, "typeless format {f} must map to concrete format");
                } else {
                    assert_eq!(concrete, f, "typed format {f} should stay unchanged");
                }
            }
        }
        assert_eq!(concrete_copy_format(39), 41);
        assert_eq!(concrete_copy_format(53), 56);
        assert_eq!(concrete_copy_format(90), 87);
        assert_eq!(concrete_copy_format(92), 88);
    }

    #[test]
    fn plan_staged_texture_copy_computes_aligned_footprints_and_small_bc_mips() {
        const BC16: BlockLayout = BlockLayout { bytes: 16, dim: 4 };
        const BC8: BlockLayout = BlockLayout { bytes: 8, dim: 4 };

        // Full 256x128 BC3_TYPELESS (76) -> BC7_UNORM_SRGB (99) mip 0.
        let src_full = copy_texture_desc(76, 256, 128, 1, 1);
        let dst_full = copy_texture_desc(99, 256, 128, 1, 1);
        let plan = plan_staged_texture_copy(&dst_full, 0, [0, 0, 0], &src_full, 0, None, BC16)
            .expect("full BC3 -> BC7 plan");
        assert_eq!(plan.src_footprint.Offset, 0);
        assert_eq!(plan.dst_footprint.Offset, 0);
        assert_eq!(plan.src_footprint.Footprint.Format, DXGI_FORMAT(77));
        assert_eq!(plan.dst_footprint.Footprint.Format, DXGI_FORMAT(99));
        assert_eq!(plan.src_footprint.Footprint.Width, 256);
        assert_eq!(plan.src_footprint.Footprint.Height, 128);
        assert_eq!(plan.src_footprint.Footprint.Depth, 1);
        assert_eq!(plan.src_footprint.Footprint.RowPitch, 1024);
        assert_eq!(plan.dst_footprint.Footprint.RowPitch, 1024);
        assert_eq!(plan.buffer_bytes, 32_768);
        assert_eq!(plan.src_box, None);

        // Non-256-multiple row width (68x16 -> 17 blocks * 16B = 272 -> 512 pitch).
        let src_odd = copy_texture_desc(77, 68, 16, 1, 1);
        let dst_odd = copy_texture_desc(98, 68, 16, 1, 1);
        let odd_plan = plan_staged_texture_copy(&dst_odd, 0, [0, 0, 0], &src_odd, 0, None, BC16)
            .expect("non-256 row width plan");
        assert_eq!(odd_plan.src_footprint.Footprint.RowPitch, 512);
        assert_eq!(odd_plan.buffer_bytes, 2_048);

        // Partial aligned box [64, 32, 0, 192, 96, 1] -> (32, 16, 0).
        let partial = plan_staged_texture_copy(
            &dst_full,
            0,
            [32, 16, 0],
            &src_full,
            0,
            Some([64, 32, 0, 192, 96, 1]),
            BC16,
        )
        .expect("partial aligned BC box");
        assert_eq!(partial.src_footprint.Footprint.Width, 128);
        assert_eq!(partial.src_footprint.Footprint.Height, 64);
        assert_eq!(partial.src_footprint.Footprint.RowPitch, 512);
        assert_eq!(partial.buffer_bytes, 8_192);
        assert_eq!(
            partial.src_box,
            Some(D3D12_BOX {
                left: 64,
                top: 32,
                front: 0,
                right: 192,
                bottom: 96,
                back: 1,
            })
        );

        // Small BC mips: 16x16 5-mip BC3 -> BC7 at mip 3 (2x2) and mip 4 (1x1).
        let src_mips = copy_texture_desc(77, 16, 16, 5, 1);
        let dst_mips = copy_texture_desc(98, 16, 16, 5, 1);
        for (mip, boxes) in [
            (3u32, &[None, Some([0, 0, 0, 2, 2, 1]), Some([0, 0, 0, 4, 4, 1])][..]),
            (4u32, &[None, Some([0, 0, 0, 1, 1, 1]), Some([0, 0, 0, 4, 4, 1])][..]),
        ] {
            for &src_box in boxes {
                let small = plan_staged_texture_copy(
                    &dst_mips, mip, [0, 0, 0], &src_mips, mip, src_box, BC16,
                )
                .expect("small BC mip plan");
                assert_eq!(small.src_footprint.Footprint.Width, 4);
                assert_eq!(small.src_footprint.Footprint.Height, 4);
                assert_eq!(small.src_footprint.Footprint.RowPitch, 256);
                assert_eq!(small.buffer_bytes, 256);
                assert_eq!(small.src_box, None);
            }
        }

        // Non-power-of-two BC texture (10x10 -> aligned 12x12) with partial box [4, 4, 0, 10, 10, 1].
        let npot_src = copy_texture_desc(77, 10, 10, 1, 1);
        let npot_dst = copy_texture_desc(98, 12, 12, 1, 1);
        let npot = plan_staged_texture_copy(
            &npot_dst,
            0,
            [0, 0, 0],
            &npot_src,
            0,
            Some([4, 4, 0, 10, 10, 1]),
            BC16,
        )
        .expect("NPOT edge box");
        assert_eq!(npot.src_footprint.Footprint.Width, 8);
        assert_eq!(npot.src_footprint.Footprint.Height, 8);
        assert_eq!(npot.src_footprint.Footprint.RowPitch, 256);
        assert_eq!(npot.buffer_bytes, 512);
        assert_eq!(
            npot.src_box,
            Some(D3D12_BOX {
                left: 4,
                top: 4,
                front: 0,
                right: 12,
                bottom: 12,
                back: 1,
            })
        );

        // Array slice subresource indexing: 256x256, 5 mips, 4 slices, sub 6 -> slice 1 mip 1 (128x128).
        let arr_src = copy_texture_desc(77, 256, 256, 5, 4);
        let arr_dst = copy_texture_desc(98, 256, 256, 5, 4);
        let arr = plan_staged_texture_copy(&arr_dst, 6, [0, 0, 0], &arr_src, 6, None, BC16)
            .expect("array mip 1 copy");
        assert_eq!(arr.src_footprint.Footprint.Width, 128);
        assert_eq!(arr.src_footprint.Footprint.Height, 128);
        assert_eq!(arr.src_footprint.Footprint.RowPitch, 512);
        assert_eq!(arr.buffer_bytes, 16_384);

        // 3D texture copy (64x64x4, mip 0 and mip 1 32x32x2, partial depth slice [0, 0, 1, 32, 32, 3]).
        let mut vol_src = copy_texture_desc(77, 64, 64, 2, 4);
        vol_src.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE3D;
        let mut vol_dst = copy_texture_desc(98, 64, 64, 2, 4);
        vol_dst.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE3D;
        let vol_mip1 = plan_staged_texture_copy(&vol_dst, 1, [0, 0, 0], &vol_src, 1, None, BC16)
            .expect("3D mip 1");
        assert_eq!(vol_mip1.src_footprint.Footprint.Width, 32);
        assert_eq!(vol_mip1.src_footprint.Footprint.Height, 32);
        assert_eq!(vol_mip1.src_footprint.Footprint.Depth, 2);
        assert_eq!(vol_mip1.src_footprint.Footprint.RowPitch, 256);
        assert_eq!(vol_mip1.buffer_bytes, 4_096);

        let vol_slice = plan_staged_texture_copy(
            &vol_dst,
            0,
            [0, 0, 2],
            &vol_src,
            0,
            Some([0, 0, 1, 32, 32, 3]),
            BC16,
        )
        .expect("3D partial depth slice");
        assert_eq!(vol_slice.src_footprint.Footprint.Depth, 2);
        assert_eq!(vol_slice.src_footprint.Footprint.RowPitch, 256);
        assert_eq!(vol_slice.buffer_bytes, 4_096);

        // BC1 -> BC4 (8B/block): 128x16 -> 32 blocks * 8B = 256 -> RowPitch 256, 4 block rows -> 1024.
        let bc1_src = copy_texture_desc(71, 128, 16, 1, 1);
        let bc4_dst = copy_texture_desc(80, 128, 16, 1, 1);
        let bc8 = plan_staged_texture_copy(&bc4_dst, 0, [0, 0, 0], &bc1_src, 0, None, BC8)
            .expect("BC1 -> BC4 plan");
        assert_eq!(bc8.src_footprint.Footprint.RowPitch, 256);
        assert_eq!(bc8.buffer_bytes, 1_024);
    }

    #[test]
    fn plan_staged_texture_copy_rejects_invalid_bounds_alignment_msaa_and_overflow() {
        const BC16: BlockLayout = BlockLayout { bytes: 16, dim: 4 };
        const TEXEL4: BlockLayout = BlockLayout { bytes: 4, dim: 1 };

        let src = copy_texture_desc(77, 256, 256, 3, 2);
        let dst = copy_texture_desc(98, 256, 256, 3, 2);

        // Out-of-range subresources (3 mips * 2 slices = 6).
        assert_eq!(plan_staged_texture_copy(&dst, 6, [0, 0, 0], &src, 0, None, BC16), None);
        assert_eq!(plan_staged_texture_copy(&dst, 0, [0, 0, 0], &src, 6, None, BC16), None);

        // Empty or inverted source boxes.
        for bad_box in [
            [0, 0, 0, 0, 64, 1],
            [64, 0, 0, 32, 64, 1],
            [0, 64, 0, 64, 64, 1],
            [0, 0, 1, 64, 64, 1],
        ] {
            assert_eq!(
                plan_staged_texture_copy(&dst, 0, [0, 0, 0], &src, 0, Some(bad_box), BC16),
                None
            );
        }

        // Unaligned BC source box and destination origin.
        assert_eq!(
            plan_staged_texture_copy(&dst, 0, [0, 0, 0], &src, 0, Some([2, 0, 0, 64, 64, 1]), BC16),
            None
        );
        assert_eq!(
            plan_staged_texture_copy(&dst, 0, [0, 0, 0], &src, 0, Some([0, 1, 0, 64, 64, 1]), BC16),
            None
        );
        assert_eq!(
            plan_staged_texture_copy(&dst, 0, [0, 0, 0], &src, 0, Some([0, 0, 0, 62, 64, 1]), BC16),
            None
        );
        assert_eq!(
            plan_staged_texture_copy(&dst, 0, [2, 0, 0], &src, 0, Some([0, 0, 0, 64, 64, 1]), BC16),
            None
        );
        assert_eq!(
            plan_staged_texture_copy(&dst, 0, [0, 3, 0], &src, 0, Some([0, 0, 0, 64, 64, 1]), BC16),
            None
        );

        // Source box exceeding aligned source mip bounds.
        assert_eq!(
            plan_staged_texture_copy(&dst, 0, [0, 0, 0], &src, 0, Some([0, 0, 0, 260, 64, 1]), BC16),
            None
        );
        assert_eq!(
            plan_staged_texture_copy(&dst, 0, [0, 0, 0], &src, 0, Some([0, 0, 0, 64, 260, 1]), BC16),
            None
        );
        assert_eq!(
            plan_staged_texture_copy(&dst, 0, [0, 0, 0], &src, 0, Some([0, 0, 0, 64, 64, 2]), BC16),
            None
        );

        // Destination bounds and overflow near u32::MAX.
        assert_eq!(
            plan_staged_texture_copy(&dst, 0, [224, 0, 0], &src, 0, Some([0, 0, 0, 64, 64, 1]), BC16),
            None
        );
        assert_eq!(
            plan_staged_texture_copy(
                &dst,
                0,
                [u32::MAX - 4, 0, 0],
                &src,
                0,
                Some([0, 0, 0, 8, 8, 1]),
                BC16
            ),
            None
        );

        // MSAA rejected on either side.
        let mut msaa_src = src;
        msaa_src.SampleDesc.Count = 4;
        let mut msaa_dst = dst;
        msaa_dst.SampleDesc.Count = 4;
        assert_eq!(plan_staged_texture_copy(&dst, 0, [0, 0, 0], &msaa_src, 0, None, BC16), None);
        assert_eq!(plan_staged_texture_copy(&msaa_dst, 0, [0, 0, 0], &src, 0, None, BC16), None);

        // 1D BC texture rejected.
        let mut bc_1d = copy_texture_desc(77, 64, 1, 1, 1);
        bc_1d.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE1D;
        assert_eq!(plan_staged_texture_copy(&dst, 0, [0, 0, 0], &bc_1d, 0, None, BC16), None);
        assert_eq!(plan_staged_texture_copy(&bc_1d, 0, [0, 0, 0], &src, 0, None, BC16), None);

        // Depth-stencil allows full subresource at (0,0,0), rejects partial box or non-zero origin.
        let mut d32_src = copy_texture_desc(40, 64, 64, 1, 1);
        d32_src.Flags = D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL;
        let rgba_dst = copy_texture_desc(28, 64, 64, 1, 1);
        assert!(plan_staged_texture_copy(&rgba_dst, 0, [0, 0, 0], &d32_src, 0, None, TEXEL4).is_some());
        assert_eq!(
            plan_staged_texture_copy(
                &rgba_dst,
                0,
                [0, 0, 0],
                &d32_src,
                0,
                Some([0, 0, 0, 32, 32, 1]),
                TEXEL4
            ),
            None
        );
        let rgba_big = copy_texture_desc(28, 128, 128, 1, 1);
        assert_eq!(
            plan_staged_texture_copy(&rgba_big, 0, [4, 0, 0], &d32_src, 0, None, TEXEL4),
            None
        );
    }

    static STAGED_COPY_STATS_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    #[test]
    fn staged_texture_copy_report_line_omits_when_zero_and_formats_counts() {
        assert_eq!(
            format_staged_texture_copy_line(StagedTextureCopyStats::default()),
            None
        );
        assert_eq!(
            format_staged_texture_copy_line(StagedTextureCopyStats {
                staged: 3,
                refused: 2,
                no_buffer: 5,
                incompatible: 7,
            })
            .as_deref(),
            Some(
                "  cross-format texture copies since the last line: 3 staged, 2 refused, 5 no-buffer, 7 incompatible (kept direct)"
            )
        );
        for stats in [
            StagedTextureCopyStats {
                staged: 1,
                ..Default::default()
            },
            StagedTextureCopyStats {
                refused: 1,
                ..Default::default()
            },
            StagedTextureCopyStats {
                no_buffer: 1,
                ..Default::default()
            },
            StagedTextureCopyStats {
                incompatible: 1,
                ..Default::default()
            },
        ] {
            assert!(format_staged_texture_copy_line(stats).is_some());
        }
    }

    #[test]
    fn staged_texture_copy_counters_increment_and_reset_on_take() {
        let _guard = STAGED_COPY_STATS_TEST_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let _ = take_staged_texture_copy_stats();

        for _ in 0..3 {
            record_staged_copy(STAGED_COPY_STAGED);
        }
        for _ in 0..2 {
            record_staged_copy(STAGED_COPY_REFUSED);
        }
        for _ in 0..5 {
            record_staged_copy(STAGED_COPY_NO_BUFFER);
        }
        for _ in 0..7 {
            note_incompatible_texture_copy(71, 77);
        }

        let taken = take_staged_texture_copy_stats();
        assert_eq!(
            taken,
            StagedTextureCopyStats {
                staged: 3,
                refused: 2,
                no_buffer: 5,
                incompatible: 7,
            }
        );
        assert_eq!(
            format_staged_texture_copy_line(taken).as_deref(),
            Some(
                "  cross-format texture copies since the last line: 3 staged, 2 refused, 5 no-buffer, 7 incompatible (kept direct)"
            )
        );
        let after = take_staged_texture_copy_stats();
        assert_eq!(after, StagedTextureCopyStats::default());
        assert_eq!(format_staged_texture_copy_line(after), None);
    }

    #[test]
    fn stage_cross_format_texture_copy_falls_back_and_counts_on_refused_missing_host_and_alloc_failure() {
        const BC16: BlockLayout = BlockLayout { bytes: 16, dim: 4 };
        const TEXEL4: BlockLayout = BlockLayout { bytes: 4, dim: 1 };

        let _guard = STAGED_COPY_STATS_TEST_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let _ = take_staged_texture_copy_stats();

        let src = copy_texture_desc(77, 64, 64, 1, 1);
        let dst = copy_texture_desc(98, 64, 64, 1, 1);

        // 1. Refused plan (unaligned BC source box): returns false so caller falls through to direct CopyTextureRegion.
        let mut alloc_called = false;
        let mut recorded = false;
        assert!(!try_stage_cross_format_texture_copy(
            &dst,
            0,
            [0, 0, 0],
            &src,
            0,
            Some([2, 0, 0, 64, 64, 1]),
            BC16,
            |_| {
                alloc_called = true;
                Some(0xDEADu32)
            },
            |_, _| {
                recorded = true;
            },
        ));
        assert!(!alloc_called);
        assert!(!recorded);
        assert_eq!(
            take_staged_texture_copy_stats(),
            StagedTextureCopyStats {
                refused: 1,
                ..Default::default()
            }
        );

        // 2. Partial depth copy refused: returns false and counts refused.
        let mut d32_src = copy_texture_desc(40, 64, 64, 1, 1);
        d32_src.Flags = D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL;
        let rgba_dst = copy_texture_desc(28, 64, 64, 1, 1);
        let mut depth_alloc_called = false;
        let mut depth_recorded = false;
        assert!(!try_stage_cross_format_texture_copy(
            &rgba_dst,
            0,
            [0, 0, 0],
            &d32_src,
            0,
            Some([0, 0, 0, 32, 32, 1]),
            TEXEL4,
            |_| {
                depth_alloc_called = true;
                Some(0xDEADu32)
            },
            |_, _| {
                depth_recorded = true;
            },
        ));
        assert!(!depth_alloc_called);
        assert!(!depth_recorded);
        assert_eq!(
            take_staged_texture_copy_stats(),
            StagedTextureCopyStats {
                refused: 1,
                ..Default::default()
            }
        );

        // 3. Missing host: returns false so caller falls through to direct CopyTextureRegion and counts no_buffer.
        let mut requested_bytes = None;
        let mut recorded_missing_host = false;
        let missing_host: Option<()> = None;
        assert!(!try_stage_cross_format_texture_copy(
            &dst,
            0,
            [0, 0, 0],
            &src,
            0,
            None,
            BC16,
            |bytes| {
                requested_bytes = Some(bytes);
                missing_host.and_then(|()| Some(0xBEEFu32))
            },
            |_, _| {
                recorded_missing_host = true;
            },
        ));
        assert_eq!(requested_bytes, Some(4096));
        assert!(!recorded_missing_host);
        assert_eq!(
            take_staged_texture_copy_stats(),
            StagedTextureCopyStats {
                no_buffer: 1,
                ..Default::default()
            }
        );

        // 4. uav_buffer allocation failure: returns false so caller falls through to direct CopyTextureRegion.
        let mut alloc_fail_bytes = None;
        let mut recorded_alloc_fail = false;
        let present_host = Some(());
        assert!(!try_stage_cross_format_texture_copy(
            &dst,
            0,
            [0, 0, 0],
            &src,
            0,
            None,
            BC16,
            |bytes| {
                alloc_fail_bytes = Some(bytes);
                present_host.and_then(|()| Option::<u32>::None)
            },
            |_, _| {
                recorded_alloc_fail = true;
            },
        ));
        assert_eq!(alloc_fail_bytes, Some(4096));
        assert!(!recorded_alloc_fail);
        assert_eq!(
            take_staged_texture_copy_stats(),
            StagedTextureCopyStats {
                no_buffer: 1,
                ..Default::default()
            }
        );

        // 5. Positive control: valid plan + buffer allocation returns true, records staged copy, and counts staged.
        let mut staged_bytes = None;
        let mut recorded_token = None;
        let mut recorded_plan_bytes = None;
        assert!(try_stage_cross_format_texture_copy(
            &dst,
            0,
            [0, 0, 0],
            &src,
            0,
            None,
            BC16,
            |bytes| {
                staged_bytes = Some(bytes);
                Some(0xCAFEu32)
            },
            |plan, token| {
                recorded_plan_bytes = Some(plan.buffer_bytes);
                recorded_token = Some(token);
            },
        ));
        assert_eq!(staged_bytes, Some(4096));
        assert_eq!(recorded_plan_bytes, Some(4096));
        assert_eq!(recorded_token, Some(0xCAFEu32));
        assert_eq!(
            take_staged_texture_copy_stats(),
            StagedTextureCopyStats {
                staged: 1,
                ..Default::default()
            }
        );
    }

    #[test]
    #[ignore = "requires a hardware D3D12 adapter with enhanced barriers; run in isolation"]
    fn staged_cross_format_texture_copy_readback_on_hardware() {
        use std::ptr::{from_ref, null};
        use std::sync::Arc;
        use std::sync::atomic::AtomicI32;
        use windows::Win32::Foundation::{CloseHandle, HANDLE, WAIT_OBJECT_0};
        use windows::Win32::Graphics::Direct3D12::{
            D3D12_COMMAND_LIST_TYPE_COPY, D3D12_COMMAND_QUEUE_DESC, D3D12_FENCE_FLAG_NONE,
            D3D12_HEAP_FLAG_NONE, D3D12_HEAP_PROPERTIES, D3D12_HEAP_TYPE_DEFAULT,
            D3D12_HEAP_TYPE_READBACK, D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
            D3D12_RESOURCE_DIMENSION_BUFFER, D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL,
            D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE, D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_COPY_DEST, D3D12_TEXTURE_COPY_LOCATION,
            D3D12_TEXTURE_COPY_LOCATION_0, D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, D3D12_TEXTURE_DATA_PITCH_ALIGNMENT,
            D3D12_TEXTURE_LAYOUT_ROW_MAJOR, ID3D12CommandAllocator, ID3D12CommandList,
            ID3D12CommandQueue, ID3D12Device, ID3D12Fence, ID3D12GraphicsCommandList,
            ID3D12GraphicsCommandList7, ID3D12Resource,
        };
        use windows::Win32::Graphics::Dxgi::Common::{
            DXGI_FORMAT, DXGI_FORMAT_B8G8R8A8_UNORM, DXGI_FORMAT_BC3_UNORM, DXGI_FORMAT_BC7_UNORM,
            DXGI_FORMAT_D32_FLOAT, DXGI_FORMAT_R8G8B8A8_UNORM,
        };
        use windows::Win32::System::Threading::{CreateEventW, WaitForSingleObject};
        use windows::core::{IUnknown, Interface};

        struct HardwareTexture(IUnknown, Arc<crate::resource::HostTexture>);

        impl HardwareTexture {
            fn new(format: DXGI_FORMAT, width: u64, height: u32) -> Self {
                Self::new_with(format, width, height, 1, D3D12_RESOURCE_FLAG_NONE)
            }

            fn new_with(
                format: DXGI_FORMAT,
                width: u64,
                height: u32,
                mips: u16,
                flags: windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_FLAGS,
            ) -> Self {
                let heap = D3D12_HEAP_PROPERTIES {
                    Type: D3D12_HEAP_TYPE_DEFAULT,
                    CreationNodeMask: 1,
                    VisibleNodeMask: 1,
                    ..Default::default()
                };
                let desc = D3D12_RESOURCE_DESC {
                    Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                    Width: width,
                    Height: height,
                    DepthOrArraySize: 1,
                    MipLevels: mips,
                    Format: format,
                    SampleDesc: DXGI_SAMPLE_DESC {
                        Count: 1,
                        Quality: 0,
                    },
                    Flags: flags,
                    ..Default::default()
                };
                let mut raw = null();
                assert_eq!(
                    crate::resource::create_committed(
                        null(),
                        from_ref(&heap).cast(),
                        0,
                        from_ref(&desc).cast(),
                        D3D12_RESOURCE_STATE_COMMON.0 as u32,
                        null(),
                        &crate::resource::PAGEABLE_IIDS[0],
                        &mut raw,
                    ),
                    S_OK,
                );
                assert!(!raw.is_null());
                // SAFETY: `create_committed` succeeded and returned an owned guest resource interface.
                let owner = unsafe { IUnknown::from_raw(raw.cast_mut().cast()) };
                Self(owner, crate::resource::host_copy(raw).expect("host texture"))
            }

            fn guest(&self) -> This {
                self.0.as_raw().cast()
            }
        }

        struct EventHandle(HANDLE);

        impl Drop for EventHandle {
            fn drop(&mut self) {
                // SAFETY: `EventHandle` owns this Win32 event handle.
                let _ = unsafe { CloseHandle(self.0) };
            }
        }

        fn subresource_loc(tex: &HardwareTexture, sub: u32) -> CopyLocation {
            let mut footprint = crate::resource::PlacedFootprint::default();
            footprint.offset = u64::from(sub);
            CopyLocation {
                resource: tex.guest(),
                kind: 0,
                footprint,
            }
        }

        fn new_guest_list(kind: u32) -> (IUnknown, This, IUnknown, This) {
            let mut alloc_raw = null();
            assert_eq!(
                create_allocator(null(), kind, &ALLOCATOR_IIDS[0], &mut alloc_raw),
                S_OK
            );
            assert!(!alloc_raw.is_null());
            // SAFETY: `create_allocator` returned an owned guest allocator interface.
            let alloc = unsafe { IUnknown::from_raw(alloc_raw.cast_mut().cast()) };

            let mut list_raw = null();
            assert_eq!(
                create_list(null(), 0, kind, alloc_raw, null(), &LIST_IIDS[0], &mut list_raw),
                S_OK
            );
            assert!(!list_raw.is_null());
            // SAFETY: `create_list` returned an owned guest command list interface.
            let guest_list = unsafe { IUnknown::from_raw(list_raw.cast_mut().cast()) };
            (alloc, alloc_raw, guest_list, list_raw)
        }

        fn upload_subresource(
            host: &crate::host::Host,
            hlist: &crate::host::HostList,
            tex: &HardwareTexture,
            sub: u32,
            data: &[u8],
            row_bytes: usize,
            rows: usize,
        ) {
            assert_eq!(data.len(), row_bytes * rows);
            // SAFETY: `tex.1.texture` is a live texture resource on `host.device`.
            let desc = unsafe { tex.1.texture.GetDesc() };
            let mut fp = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
            let mut fp_rows = 0u32;
            let mut fp_row_bytes = 0u64;
            let mut total = 0u64;
            // SAFETY: `desc` and `sub` name a valid subresource; output pointers are valid.
            unsafe {
                host.device.GetCopyableFootprints(
                    &desc,
                    sub,
                    1,
                    0,
                    Some(&mut fp),
                    Some(&mut fp_rows),
                    Some(&mut fp_row_bytes),
                    Some(&mut total),
                );
            }
            assert_eq!(fp_rows as usize, rows);
            assert_eq!(fp_row_bytes as usize, row_bytes);
            let upload_pitch = fp.Footprint.RowPitch as usize;
            assert!(upload_pitch >= row_bytes);
            let min_total = rows
                .checked_sub(1)
                .map_or(0, |last_row| last_row * upload_pitch + row_bytes) as u64;
            assert!(total >= min_total);

            let (upload_res, mapped) = hlist.upload(host, total).expect("upload buffer");
            // SAFETY: `hlist.upload` returned a mapped upload buffer of `total` bytes
            // owned by `hlist` until reset; each row fits within `upload_pitch`.
            unsafe {
                std::ptr::write_bytes(mapped, 0xEE, total as usize);
                for r in 0..rows {
                    std::ptr::copy_nonoverlapping(
                        data.as_ptr().add(r * row_bytes),
                        mapped.add(r * upload_pitch),
                        row_bytes,
                    );
                }
                let upload_dst = D3D12_TEXTURE_COPY_LOCATION {
                    pResource: std::mem::transmute_copy(&tex.1.texture),
                    Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: sub },
                };
                let upload_src = D3D12_TEXTURE_COPY_LOCATION {
                    pResource: std::mem::transmute_copy(&upload_res),
                    Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: fp },
                };
                hlist
                    .list
                    .CopyTextureRegion(&upload_dst, 0, 0, 0, &upload_src, None);
            }
        }

        fn read_back_subresource(
            device: &ID3D12Device,
            cmd_list: &ID3D12GraphicsCommandList,
            texture: &ID3D12Resource,
            sub: u32,
        ) -> (ID3D12Resource, D3D12_PLACED_SUBRESOURCE_FOOTPRINT, usize, usize) {
            // SAFETY: `texture` is a live resource on `device`.
            let desc = unsafe { texture.GetDesc() };
            let mut fp = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
            let mut rows = 0u32;
            let mut row_bytes = 0u64;
            let mut total = 0u64;
            // SAFETY: `desc` and `sub` name a valid subresource; output pointers are valid.
            unsafe {
                device.GetCopyableFootprints(
                    &desc,
                    sub,
                    1,
                    0,
                    Some(&mut fp),
                    Some(&mut rows),
                    Some(&mut row_bytes),
                    Some(&mut total),
                );
            }
            let row_bytes = usize::try_from(row_bytes).expect("row bytes fit usize");
            let rows = rows as usize;
            assert_eq!(
                fp.Footprint.RowPitch as usize,
                row_bytes.next_multiple_of(D3D12_TEXTURE_DATA_PITCH_ALIGNMENT as usize),
            );
            let heap = D3D12_HEAP_PROPERTIES {
                Type: D3D12_HEAP_TYPE_READBACK,
                ..Default::default()
            };
            let buf_desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                Width: total,
                Height: 1,
                DepthOrArraySize: 1,
                MipLevels: 1,
                SampleDesc: DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                ..Default::default()
            };
            let mut buffer: Option<ID3D12Resource> = None;
            // SAFETY: plain readback buffer creation and open list copy on live resources.
            unsafe {
                device
                    .CreateCommittedResource(
                        &heap,
                        D3D12_HEAP_FLAG_NONE,
                        &buf_desc,
                        D3D12_RESOURCE_STATE_COPY_DEST,
                        None,
                        &mut buffer,
                    )
                    .expect("create readback buffer");
                let readback = buffer.expect("readback buffer");
                let dst_loc = D3D12_TEXTURE_COPY_LOCATION {
                    pResource: std::mem::transmute_copy(&readback),
                    Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: fp },
                };
                let src_loc = D3D12_TEXTURE_COPY_LOCATION {
                    pResource: std::mem::transmute_copy(texture),
                    Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: sub },
                };
                cmd_list.CopyTextureRegion(&dst_loc, 0, 0, 0, &src_loc, None);
                (readback, fp, row_bytes, rows)
            }
        }

        let Some(host) = crate::host::host() else {
            eprintln!("skipped: no D3D12 host with enhanced barriers here");
            return;
        };
        eprintln!(
            "D3D12 adapter: {}",
            crate::host::wait_test_support::adapter_name(host)
        );
        static ERROR: AtomicI32 = AtomicI32::new(-1);
        let callback = crate::barriers::scope_hardware_test::Callback::listen(host, &ERROR);
        assert!(
            !larp_core::switch::on("LARP_D3D12_DEBUG") || callback.is_some(),
            "install Windows Graphics Tools for debug validation"
        );

        let _guard = STAGED_COPY_STATS_TEST_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let _ = take_staged_texture_copy_stats();

        // 1-3. Full-subresource DIRECT-list cases (staged BC3->BC7, staged RGBA8->BGRA8, direct control).
        for (label, src_fmt, dst_fmt, width, height, block_dim, block_bytes, expected_staged) in [
            (
                "BC3_UNORM -> BC7_UNORM",
                DXGI_FORMAT_BC3_UNORM,
                DXGI_FORMAT_BC7_UNORM,
                20u32,
                12u32,
                4usize,
                16usize,
                1u64,
            ),
            (
                "R8G8B8A8_UNORM -> B8G8R8A8_UNORM",
                DXGI_FORMAT_R8G8B8A8_UNORM,
                DXGI_FORMAT_B8G8R8A8_UNORM,
                16u32,
                4u32,
                1usize,
                4usize,
                1u64,
            ),
            (
                "R8G8B8A8_UNORM -> R8G8B8A8_UNORM (direct control)",
                DXGI_FORMAT_R8G8B8A8_UNORM,
                DXGI_FORMAT_R8G8B8A8_UNORM,
                16u32,
                4u32,
                1usize,
                4usize,
                0u64,
            ),
        ] {
            let src = HardwareTexture::new(src_fmt, u64::from(width), height);
            let dst = HardwareTexture::new(dst_fmt, u64::from(width), height);
            assert_eq!(src.1.format(), src_fmt.0 as u32);
            assert_eq!(dst.1.format(), dst_fmt.0 as u32);

            let (_alloc, _alloc_raw, _guest_list, list_raw) = new_guest_list(0);

            let row_bytes = (width as usize / block_dim) * block_bytes;
            let rows = height as usize / block_dim;
            let expected: Vec<u8> = (0..(row_bytes * rows))
                .map(|i| (i.wrapping_mul(37).wrapping_add(0x5A) ^ (i >> 3)) as u8)
                .collect();

            {
                let hlist = host_list(list_raw).expect("host command list");
                crate::barriers::title_transition(
                    hlist,
                    src.guest() as usize,
                    u32::MAX,
                    0,
                    COPY_DEST,
                );
                upload_subresource(host, hlist, &src, 0, &expected, row_bytes, rows);
                hlist.uses(src.guest(), &src.1, COPY_DEST);
                crate::barriers::title_transition(
                    hlist,
                    src.guest() as usize,
                    u32::MAX,
                    COPY_DEST,
                    COPY_SOURCE,
                );
                crate::barriers::title_transition(
                    hlist,
                    dst.guest() as usize,
                    u32::MAX,
                    0,
                    COPY_DEST,
                );
            }

            let dst_loc = subresource_loc(&dst, 0);
            let src_loc = subresource_loc(&src, 0);
            copy_texture_region(list_raw, &dst_loc, 0, 0, 0, &src_loc, null());
            assert_eq!(
                take_staged_texture_copy_stats(),
                StagedTextureCopyStats {
                    staged: expected_staged,
                    refused: 0,
                    no_buffer: 0,
                    incompatible: 0,
                },
                "{label}: unexpected copy counters",
            );

            let mut actual = vec![0xA5u8; row_bytes * rows];
            {
                let hlist = host_list(list_raw).expect("host command list");
                crate::barriers::title_transition(
                    hlist,
                    dst.guest() as usize,
                    u32::MAX,
                    COPY_DEST,
                    COPY_SOURCE,
                );
                let (readback, placed, rb_row_bytes, rb_rows) =
                    read_back_subresource(&host.device, &hlist.list, &dst.1.texture, 0);
                assert_eq!(placed.Footprint.Width, width);
                assert_eq!(placed.Footprint.Height, height);
                assert_eq!((rb_row_bytes, rb_rows), (row_bytes, rows));
                hlist.uses(dst.guest(), &dst.1, COPY_SOURCE);
                hlist.defer_read_back(readback, actual.as_mut_ptr(), [row_bytes, rows, row_bytes]);
            }

            assert_eq!(close(list_raw), S_OK);
            let runs = host_lists_of(list_raw);
            host.execute(&runs);
            // SAFETY: plain device-health query on the live host device.
            unsafe { host.device.GetDeviceRemovedReason() }.unwrap();
            if let Some(cb) = &callback {
                cb.assert_clean();
            }
            assert_eq!(
                actual, expected,
                "{label}: destination readback bytes differ from source"
            );
            eprintln!(
                "{label}: readback matched {} bytes ({rows} rows x {row_bytes} bytes)",
                expected.len(),
            );
        }

        // 4. 10x10 BC mip (mip 1 of 20x20 2-mip texture) with partial box [4, 4, 0, 10, 10, 1] widened to 12.
        {
            let label = "BC3_UNORM -> BC7_UNORM (10x10 mip 1 box [4,4,0,10,10,1])";
            let src = HardwareTexture::new_with(
                DXGI_FORMAT_BC3_UNORM,
                20,
                20,
                2,
                D3D12_RESOURCE_FLAG_NONE,
            );
            let dst = HardwareTexture::new_with(
                DXGI_FORMAT_BC7_UNORM,
                20,
                20,
                2,
                D3D12_RESOURCE_FLAG_NONE,
            );
            assert_eq!(src.1.format(), DXGI_FORMAT_BC3_UNORM.0 as u32);
            assert_eq!(dst.1.format(), DXGI_FORMAT_BC7_UNORM.0 as u32);

            let (_alloc, _alloc_raw, _guest_list, list_raw) = new_guest_list(0);
            let block_bytes = 16usize;
            let blocks_x = 3usize;
            let blocks_y = 3usize;
            let row_bytes = blocks_x * block_bytes;
            let rows = blocks_y;
            let total_bytes = row_bytes * rows;
            let src_bytes: Vec<u8> = (0..total_bytes)
                .map(|i| (i.wrapping_mul(41).wrapping_add(0x1D) ^ (i >> 2)) as u8)
                .collect();
            let dst_init: Vec<u8> = src_bytes.iter().map(|&b| b ^ 0xA5).collect();

            {
                let hlist = host_list(list_raw).expect("host command list");
                crate::barriers::title_transition(
                    hlist,
                    src.guest() as usize,
                    u32::MAX,
                    0,
                    COPY_DEST,
                );
                crate::barriers::title_transition(
                    hlist,
                    dst.guest() as usize,
                    u32::MAX,
                    0,
                    COPY_DEST,
                );
                upload_subresource(host, hlist, &src, 1, &src_bytes, row_bytes, rows);
                upload_subresource(host, hlist, &dst, 1, &dst_init, row_bytes, rows);
                hlist.uses(src.guest(), &src.1, COPY_DEST);
                hlist.uses(dst.guest(), &dst.1, COPY_DEST);
                crate::barriers::title_transition(
                    hlist,
                    src.guest() as usize,
                    u32::MAX,
                    COPY_DEST,
                    COPY_SOURCE,
                );
            }

            let src_box = [4u32, 4, 0, 10, 10, 1];
            let dst_loc = subresource_loc(&dst, 1);
            let src_loc = subresource_loc(&src, 1);
            copy_texture_region(list_raw, &dst_loc, 4, 4, 0, &src_loc, &src_box);
            assert_eq!(
                take_staged_texture_copy_stats(),
                StagedTextureCopyStats {
                    staged: 1,
                    refused: 0,
                    no_buffer: 0,
                    incompatible: 0,
                },
                "{label}: unexpected copy counters",
            );

            let mut actual = vec![0x5Au8; total_bytes];
            {
                let hlist = host_list(list_raw).expect("host command list");
                crate::barriers::title_transition(
                    hlist,
                    dst.guest() as usize,
                    u32::MAX,
                    COPY_DEST,
                    COPY_SOURCE,
                );
                let (readback, placed, rb_row_bytes, rb_rows) =
                    read_back_subresource(&host.device, &hlist.list, &dst.1.texture, 1);
                assert_eq!(placed.Footprint.Width, 12);
                assert_eq!(placed.Footprint.Height, 12);
                assert_eq!((rb_row_bytes, rb_rows), (row_bytes, rows));
                hlist.uses(dst.guest(), &dst.1, COPY_SOURCE);
                hlist.defer_read_back(readback, actual.as_mut_ptr(), [row_bytes, rows, row_bytes]);
            }

            assert_eq!(close(list_raw), S_OK);
            let runs = host_lists_of(list_raw);
            host.execute(&runs);
            // SAFETY: plain device-health query on the live host device.
            unsafe { host.device.GetDeviceRemovedReason() }.unwrap();
            if let Some(cb) = &callback {
                cb.assert_clean();
            }

            let mut expected = dst_init.clone();
            for by in 1..3 {
                for bx in 1..3 {
                    let off = (by * blocks_x + bx) * block_bytes;
                    expected[off..off + block_bytes]
                        .copy_from_slice(&src_bytes[off..off + block_bytes]);
                }
            }
            assert_ne!(expected, dst_init);
            assert_eq!(
                actual, expected,
                "{label}: destination mip readback bytes differ from expected partial-block result"
            );
            eprintln!(
                "{label}: readback matched {total_bytes} bytes (4 copied 4x4 blocks at [4..12, 4..12], 5 border blocks preserved)",
            );
        }

        // 5. D32_FLOAT -> R8G8B8A8_UNORM full-subresource copy at (0, 0, 0).
        {
            let label = "D32_FLOAT -> R8G8B8A8_UNORM (full copy)";
            let (width, height) = (16u32, 4u32);
            let src = HardwareTexture::new_with(
                DXGI_FORMAT_D32_FLOAT,
                u64::from(width),
                height,
                1,
                D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL | D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE,
            );
            let dst = HardwareTexture::new(DXGI_FORMAT_R8G8B8A8_UNORM, u64::from(width), height);
            assert_eq!(src.1.format(), DXGI_FORMAT_D32_FLOAT.0 as u32);
            assert_eq!(dst.1.format(), DXGI_FORMAT_R8G8B8A8_UNORM.0 as u32);

            let (_alloc, _alloc_raw, _guest_list, list_raw) = new_guest_list(0);
            let row_bytes = width as usize * 4;
            let rows = height as usize;
            let expected: Vec<u8> = (0..(width as usize * rows))
                .flat_map(|i| (0.0625f32 + (i as f32) * 0.01171875f32).to_le_bytes())
                .collect();

            {
                let hlist = host_list(list_raw).expect("host command list");
                crate::barriers::title_transition(
                    hlist,
                    src.guest() as usize,
                    u32::MAX,
                    0,
                    COPY_DEST,
                );
                upload_subresource(host, hlist, &src, 0, &expected, row_bytes, rows);
                hlist.uses(src.guest(), &src.1, COPY_DEST);
                crate::barriers::title_transition(
                    hlist,
                    src.guest() as usize,
                    u32::MAX,
                    COPY_DEST,
                    COPY_SOURCE,
                );
                crate::barriers::title_transition(
                    hlist,
                    dst.guest() as usize,
                    u32::MAX,
                    0,
                    COPY_DEST,
                );
            }

            let dst_loc = subresource_loc(&dst, 0);
            let src_loc = subresource_loc(&src, 0);
            copy_texture_region(list_raw, &dst_loc, 0, 0, 0, &src_loc, null());
            assert_eq!(
                take_staged_texture_copy_stats(),
                StagedTextureCopyStats {
                    staged: 1,
                    refused: 0,
                    no_buffer: 0,
                    incompatible: 0,
                },
                "{label}: unexpected copy counters",
            );

            let mut actual = vec![0xA5u8; row_bytes * rows];
            {
                let hlist = host_list(list_raw).expect("host command list");
                crate::barriers::title_transition(
                    hlist,
                    dst.guest() as usize,
                    u32::MAX,
                    COPY_DEST,
                    COPY_SOURCE,
                );
                let (readback, placed, rb_row_bytes, rb_rows) =
                    read_back_subresource(&host.device, &hlist.list, &dst.1.texture, 0);
                assert_eq!(placed.Footprint.Width, width);
                assert_eq!(placed.Footprint.Height, height);
                assert_eq!((rb_row_bytes, rb_rows), (row_bytes, rows));
                hlist.uses(dst.guest(), &dst.1, COPY_SOURCE);
                hlist.defer_read_back(readback, actual.as_mut_ptr(), [row_bytes, rows, row_bytes]);
            }

            assert_eq!(close(list_raw), S_OK);
            let runs = host_lists_of(list_raw);
            host.execute(&runs);
            // SAFETY: plain device-health query on the live host device.
            unsafe { host.device.GetDeviceRemovedReason() }.unwrap();
            if let Some(cb) = &callback {
                cb.assert_clean();
            }
            assert_eq!(
                actual, expected,
                "{label}: destination readback bytes differ from depth source"
            );
            eprintln!(
                "{label}: readback matched {} bytes ({rows} rows x {row_bytes} bytes)",
                expected.len(),
            );
        }

        // 6. Staged copy recorded on a D3D12_COMMAND_LIST_TYPE_COPY list and executed on a copy queue.
        {
            let label = "BC3_UNORM -> BC7_UNORM (D3D12_COMMAND_LIST_TYPE_COPY)";
            let (width, height) = (20u32, 12u32);
            let row_bytes = (width as usize / 4) * 16;
            let rows = height as usize / 4;
            let expected: Vec<u8> = (0..(row_bytes * rows))
                .map(|i| (i.wrapping_mul(53).wrapping_add(0x33) ^ (i >> 1)) as u8)
                .collect();

            let src = HardwareTexture::new(DXGI_FORMAT_BC3_UNORM, u64::from(width), height);
            let dst = HardwareTexture::new(DXGI_FORMAT_BC7_UNORM, u64::from(width), height);

            // Upload source on DIRECT list and return src to COMMON for COPY-queue promotion.
            {
                let (_alloc, _alloc_raw, _guest_list, upload_list_raw) = new_guest_list(0);
                let hlist = host_list(upload_list_raw).expect("upload host command list");
                crate::barriers::title_transition(
                    hlist,
                    src.guest() as usize,
                    u32::MAX,
                    0,
                    COPY_DEST,
                );
                upload_subresource(host, hlist, &src, 0, &expected, row_bytes, rows);
                hlist.uses(src.guest(), &src.1, COPY_DEST);
                crate::barriers::title_transition(
                    hlist,
                    src.guest() as usize,
                    u32::MAX,
                    COPY_DEST,
                    0,
                );
                assert_eq!(close(upload_list_raw), S_OK);
                let runs = host_lists_of(upload_list_raw);
                host.execute(&runs);
                // SAFETY: plain device-health query on the live host device.
                unsafe { host.device.GetDeviceRemovedReason() }.unwrap();
                if let Some(cb) = &callback {
                    cb.assert_clean();
                }
            }

            // Record the staged copy onto a real D3D12_COMMAND_LIST_TYPE_COPY command list and execute on a copy queue.
            {
                // SAFETY: plain D3D12 copy queue, copy allocator, copy list, fence, and Win32 event creation.
                let (copy_queue, copy_alloc, copy_cmd, copy_cmd7, copy_fence, fence_event): (
                    ID3D12CommandQueue,
                    ID3D12CommandAllocator,
                    ID3D12GraphicsCommandList,
                    ID3D12GraphicsCommandList7,
                    ID3D12Fence,
                    EventHandle,
                ) = unsafe {
                    let q = host
                        .device
                        .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                            Type: D3D12_COMMAND_LIST_TYPE_COPY,
                            ..Default::default()
                        })
                        .expect("create D3D12 copy queue");
                    let a: ID3D12CommandAllocator = host
                        .device
                        .CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COPY)
                        .expect("create D3D12 copy allocator");
                    let l: ID3D12GraphicsCommandList = host
                        .device
                        .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COPY, &a, None)
                        .expect("create D3D12 copy command list");
                    let l7 = l.cast::<ID3D12GraphicsCommandList7>().expect("copy list7");
                    let f: ID3D12Fence = host
                        .device
                        .CreateFence(0, D3D12_FENCE_FLAG_NONE)
                        .expect("create copy fence");
                    let ev = EventHandle(
                        CreateEventW(None, false, false, None).expect("create fence event"),
                    );
                    (q, a, l, l7, f, ev)
                };
                // SAFETY: plain type query on live copy command list.
                assert_eq!(unsafe { copy_cmd.GetType() }, D3D12_COMMAND_LIST_TYPE_COPY);

                let mut host_copy_list = host.new_closed_list().expect("host copy list container");
                host_copy_list.list = copy_cmd.clone();
                host_copy_list.list7 = copy_cmd7;

                let copy_kind = D3D12_COMMAND_LIST_TYPE_COPY.0 as u32;
                let (_copy_alloc_guest, _copy_alloc_raw, _copy_guest_list, copy_list_raw) =
                    new_guest_list(copy_kind);
                // SAFETY: `copy_list_raw` was just created by `new_guest_list` and has no concurrent user.
                if let Some(old) = unsafe { (*copy_list_raw.cast_mut().cast::<super::List>()).host.replace(host_copy_list) } {
                    // SAFETY: `old.list` was opened on `create_list` with nothing recorded; close before drop.
                    let _ = unsafe { old.list.Close() };
                }

                let dst_loc = subresource_loc(&dst, 0);
                let src_loc = subresource_loc(&src, 0);
                copy_texture_region(copy_list_raw, &dst_loc, 0, 0, 0, &src_loc, null());
                assert_eq!(
                    take_staged_texture_copy_stats(),
                    StagedTextureCopyStats {
                        staged: 1,
                        refused: 0,
                        no_buffer: 0,
                        incompatible: 0,
                    },
                    "{label}: unexpected copy counters",
                );

                // Close the COPY list directly (skipping HostList::close timestamp queries unsupported on COPY lists).
                // SAFETY: `copy_list_raw` holds our open `D3D12_COMMAND_LIST_TYPE_COPY` list.
                unsafe {
                    host_list(copy_list_raw)
                        .expect("host copy list")
                        .list
                        .Close()
                        .expect("close copy command list");
                    let cmd: ID3D12CommandList = copy_cmd.cast().expect("cast to ID3D12CommandList");
                    copy_queue.ExecuteCommandLists(&[Some(cmd)]);
                    copy_queue.Signal(&copy_fence, 1).expect("signal copy fence");
                    copy_fence
                        .SetEventOnCompletion(1, fence_event.0)
                        .expect("set copy fence event");
                    assert_eq!(WaitForSingleObject(fence_event.0, 10_000), WAIT_OBJECT_0);
                    host.device.GetDeviceRemovedReason().unwrap();
                }
                if let Some(cb) = &callback {
                    cb.assert_clean();
                }
                // Release the COPY HostList (and kept staging buffer) only after the copy queue fence completes.
                // SAFETY: `copy_list_raw` is closed and GPU copy execution completed above.
                let finished = unsafe { (*copy_list_raw.cast_mut().cast::<super::List>()).host.take() };
                drop(finished);
                drop(copy_cmd);
                drop(copy_alloc);
            }

            // Read back destination on DIRECT list and verify byte-for-byte parity.
            let mut actual = vec![0xA5u8; row_bytes * rows];
            {
                let (_alloc, _alloc_raw, _guest_list, rb_list_raw) = new_guest_list(0);
                let hlist = host_list(rb_list_raw).expect("readback host command list");
                crate::barriers::title_transition(
                    hlist,
                    dst.guest() as usize,
                    u32::MAX,
                    0,
                    COPY_SOURCE,
                );
                let (readback, placed, rb_row_bytes, rb_rows) =
                    read_back_subresource(&host.device, &hlist.list, &dst.1.texture, 0);
                assert_eq!(placed.Footprint.Width, width);
                assert_eq!(placed.Footprint.Height, height);
                assert_eq!((rb_row_bytes, rb_rows), (row_bytes, rows));
                hlist.uses(dst.guest(), &dst.1, COPY_SOURCE);
                hlist.defer_read_back(readback, actual.as_mut_ptr(), [row_bytes, rows, row_bytes]);
                assert_eq!(close(rb_list_raw), S_OK);
                let runs = host_lists_of(rb_list_raw);
                host.execute(&runs);
                // SAFETY: plain device-health query on the live host device.
                unsafe { host.device.GetDeviceRemovedReason() }.unwrap();
                if let Some(cb) = &callback {
                    cb.assert_clean();
                }
            }
            assert_eq!(
                actual, expected,
                "{label}: COPY-queue destination readback bytes differ from source"
            );
            eprintln!(
                "{label}: readback matched {} bytes ({rows} rows x {row_bytes} bytes)",
                expected.len(),
            );
        }
    }
}
