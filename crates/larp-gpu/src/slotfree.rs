//! The title's view slots go back to its pool only when no list in flight
//! can name them, and their host slots keep what they showed until then.
//!
//! The title gives a view slot back with `desc_view_pool_free`, a lock-free
//! push onto a list that is last in, first out, with no frame count and no
//! fence: the slot freed last is the next one handed out.
//! Two of its paths free a slot
//! while frames in flight still pick it by the index in their data (a
//! material's parameter change, the mip record's release): lists recorded
//! before the free, and for the mip record's release lists of the frame
//! being recorded at the free, recorded after it, carry the index (the same
//! section). On the console that shows nothing: at most one frame is in
//! flight, and a slot handed out again names nothing until its texture's
//! reads are complete, then complete memory. Here the slot's next view is of
//! a host texture whose bytes are copied in at the next submission, and a
//! list sent before reads the texture's piece of the heap as it was left.
//!
//! So the push waits: [`defer`] (from the detour of `desc_view_pool_free`,
//! on the title's thread) queues the slot, and it is pushed (by the
//! slot-upkeep worker after a landing, [`send_landed`], or by the submitting
//! thread where that worker does not come to it, [`send`], and at each later
//! free) when [`FRAMES`] frames have begun since and every
//! submission started by then has finished. The frames counted are the
//! title's submit thread's (`crate::frame::current`: the frame-begin items it
//! has processed), not its render thread's, and a frame's lists are all
//! submitted once the submit thread begins the next frame. While the render
//! thread records frame M, the last frame whose lists can name the slot is
//! M, and the count is M-2 at least: the render thread waits for the present
//! before the last, no more.
//! Once it has recorded M, that last frame is M+1, which the update thread
//! builds then and whose draw data may name the slot, and the count is M-1
//! at least. Either way the count rises by three before every such list is
//! submitted. Until the
//! push no view can be written in the slot: the pool does not have it. The
//! layer's own state is as before: the detour tells it at the title's call
//! that the slot is freed (`crate::descriptor` `view_slot_freeing`,
//! `view_slot_freed`), and its record reads as no view from then
//! ([`defer`] clears the word the push will overwrite with the list's link;
//! no title code reads a freed slot's record).
//!
//! The same wait keeps the host slot: a slot freed while it showed a texture
//! of `crate::texevents`' registry keeps showing it while the slot waits here
//! (`crate::texevents::freed_held`), for the lists above, which may run up to
//! the push, and a slot freed while it held a buffer view keeps that view and
//! its stride (`crate::descriptor::view_slot_freeing`). Just before the push
//! [`end_holds`] ends those holds: any slot still keeping a host resource is made
//! from its record, null, and a buffer view slot is queued for the next pass
//! (`crate::texevents::slot_returning`, `crate::descriptor::view_slot_returning`). After
//! the push the pool may give the slot to a view on any thread at once, and
//! that view's making must find the hold over. So no record is ever written
//! in a slot whose hold stands, and one clock, this module's, ends both.
//!
//! The pool has no count of its own and `desc_view_pool_alloc` returns 0
//! from an empty list, untested by its callers. More than [`LIMIT`] slots
//! waiting is taken as a fault of this module's: the oldest are pushed
//! early, their holds ended first all the same, counted and said once.
//!
//! What the push calls is the title's function as it was, which is a
//! compare-and-exchange loop on the pool's globals and may run on any
//! thread.

use std::collections::VecDeque;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::{Acquire, Relaxed, Release}, fence};

/// Frames the submit thread must have begun since a free before its stamp
/// is taken (module comment).
const FRAMES: u64 = 3;

/// Slots waiting at most. The pool holds 327,680; a driven run frees up to
/// some 2,800 a frame.
const LIMIT: usize = 65_536;

/// Slots waiting from which the submitting thread pushes the ready ones
/// itself ([`send`]), well before [`LIMIT`] has any pushed early.
const NEAR_LIMIT: usize = LIMIT - LIMIT / 4;

/// Frames past [`FRAMES`] the oldest slot may wait, ready, for the
/// slot-upkeep worker: then the submitting thread pushes the ready ones
/// itself, so that a worker that does not get to run keeps no texture of a
/// freed slot on the card.
const WORKER_FRAMES: u64 = 8;

struct Waiting {
    slot: u64,
    /// The frame of the free.
    frame: u64,
    /// The last submission started when [`FRAMES`] frames had begun since
    /// the free; 0 until then.
    stamp: u64,
}

struct Queue {
    entries: VecDeque<Waiting>,
    /// Length of the stamped prefix `entries[0..stamped]` whose entries all
    /// have `stamp != 0`; every entry at `stamped..` still has `stamp == 0`.
    /// Advancing this cursor avoids rescanning thousands of already-stamped
    /// entries on every `defer` / `send`.
    stamped: usize,
}

/// Slots whose wait is over, taken off [`Queue`].
#[derive(Debug, Default, PartialEq, Eq)]
struct Taken {
    /// The slots, oldest first.
    ready: Vec<u64>,
    /// How many of them go early, for [`LIMIT`].
    early: u64,
    /// The frames they waited, added up.
    waited_frames: u64,
}

/// What the submitting thread does about the waiting slots ([`Queue::submit`]).
#[derive(Debug, PartialEq, Eq)]
enum Submit {
    /// None can go back yet.
    Wait,
    /// Some can: the slot-upkeep worker is told.
    Tell,
    /// It pushes these itself.
    Push(Taken),
}

impl Queue {
    const fn new() -> Self {
        Self {
            entries: VecDeque::new(),
            stamped: 0,
        }
    }

    fn push(&mut self, slot: u64, frame: u64) {
        self.entries.push_back(Waiting { slot, frame, stamp: 0 });
    }

    /// Stamps newly eligible entries starting at `self.stamped`.
    fn stamp(&mut self, frame: u64, started: u64) {
        // Oldest first, so the frames and the stamps rise along the queue.
        let stamp_value = started.max(1);
        while let Some(w) = self.entries.get_mut(self.stamped) {
            if frame < w.frame.saturating_add(FRAMES) {
                break;
            }
            w.stamp = stamp_value;
            self.stamped += 1;
        }
    }

    /// Stamps what can be ([`Queue::stamp`]), then says what the submitting
    /// thread does about the entries: with the slot-upkeep worker `serving`,
    /// those whose wait is over are left to it, but for a queue near
    /// [`LIMIT`] or an oldest entry left [`WORKER_FRAMES`] too long.
    fn submit(&mut self, serving: bool, frame: u64, started: u64, finished: u64) -> Submit {
        self.stamp(frame, started);
        let Some(oldest) = self.entries.front() else { return Submit::Wait };
        let ready = oldest.stamp != 0 && finished >= oldest.stamp;
        let late = ready && frame >= oldest.frame.saturating_add(FRAMES + WORKER_FRAMES);
        if !serving || late || self.entries.len() >= NEAR_LIMIT {
            return Submit::Push(self.take_ready(frame, started, finished));
        }
        if ready { Submit::Tell } else { Submit::Wait }
    }

    /// Stamps what can be ([`Queue::stamp`]) and drains all entries whose wait
    /// is over (or that exceed `LIMIT`).
    fn take_ready(&mut self, frame: u64, started: u64, finished: u64) -> Taken {
        self.stamp(frame, started);
        let mut taken = Taken::default();
        while let Some(w) = self.entries.front() {
            let over = self.entries.len() > LIMIT;
            if !over && (w.stamp == 0 || finished < w.stamp) {
                break;
            }
            let was_stamped = w.stamp != 0;
            taken.early += u64::from(over && (!was_stamped || finished < w.stamp));
            taken.waited_frames += frame.saturating_sub(w.frame);
            taken.ready.push(w.slot);
            self.entries.pop_front();
            if was_stamped {
                self.stamped -= 1;
            }
        }
        taken
    }
}

static QUEUE: Mutex<Queue> = Mutex::new(Queue::new());
/// How many slots [`QUEUE`] holds, written under its lock, so that [`send`]
/// and a landing ([`any_waiting`]) leave the lock alone when it holds none.
static QUEUED: AtomicUsize = AtomicUsize::new(0);

/// Runs `f` on [`QUEUE`] under its lock with the clock the waits go by: the
/// frames begun, and the submissions started and finished.
fn with_queue<R>(f: impl FnOnce(&mut Queue, u64, u64, u64) -> R) -> R {
    let mut q = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
    let frame = crate::frame::current();
    // The frame is loaded before the submissions, which any thread here may
    // find moving: a stamp is to hold every one started before that frame
    // began ([`FRAMES`]).
    fence(Acquire);
    let (started, finished) = (crate::host::started(), crate::host::finished());
    let out = f(&mut q, frame, started, finished);
    // Release: pairs with the Acquire load in `any_waiting`, so a thread that
    // reads a count finds the slots under the lock.
    QUEUED.store(q.entries.len(), Release);
    out
}

/// Whether any freed slot waits for its push, with no lock taken.
pub(crate) fn any_waiting() -> bool {
    // Acquire: pairs with the Release store in `with_queue`.
    QUEUED.load(Acquire) > 0
}

/// Runs `f` while one slot waits. The caller holds
/// `crate::texevents::HOLDS_TEST_LOCK`.
#[cfg(test)]
pub(crate) fn test_waiting(f: impl FnOnce()) {
    with_queue(|q, frame, _, _| q.push(0x1000, frame));
    f();
    with_queue(|q, _, _, _| *q = Queue::new());
}

/// `desc_view_pool_free` as it was (`apps/larp` `hooks`), as an address;
/// 0 until the detour is placed.
static PUSH: AtomicUsize = AtomicUsize::new(0);

const DEFERRED: usize = 0;
const PUSHED: usize = 1;
const EARLY: usize = 2;
const WAITED_FRAMES: usize = 3;
/// Host slots made null while their slot waits here: of texture and other
/// views (must be 0: `crate::texevents::freed_held` keeps a registry
/// texture's), of buffer views (must be 0 but for the pass that lets go of
/// a replaced alias pool's memory: the host heap keeps a freed buffer
/// view's slot and stride until the push, `HostHeap::buffer_slot_freeing`).
#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
const NULLED_WAITING: usize = 4;
const COUNTS: usize = 6;
static FRAME: [AtomicU64; COUNTS] = [const { AtomicU64::new(0) }; COUNTS];
static MOST: AtomicU64 = AtomicU64::new(0);
static EARLY_SAID: AtomicU64 = AtomicU64::new(0);
/// Diagnostics: the slots in [`QUEUE`], by their record's address, for
/// [`nulled`].
#[cfg(feature = "diagnostics")]
static WAITING: Mutex<Option<std::collections::HashSet<u64>>> = Mutex::new(None);

/// Diagnostics: whether the slot at `slot` (its record's address) waits
/// here for its push.
#[cfg(feature = "diagnostics")]
pub(crate) fn waits(slot: u64) -> bool {
    WAITING.lock().unwrap_or_else(|e| e.into_inner()).as_ref().is_some_and(|w| w.contains(&slot))
}

/// The detour is placed: `push` is `desc_view_pool_free` as it was.
pub fn placed(push: usize) {
    PUSH.store(push, Relaxed);
}

/// Whether frees are held back from the title's pool: the detour is
/// placed. Until then no free is held, and no host slot is kept for one
/// (`crate::descriptor::view_slot_freeing`).
pub(crate) fn active() -> bool {
    PUSH.load(Relaxed) != 0
}

/// The title freed the view slot at `slot` (its record's address), and the
/// layer has been told: the record reads as no view from here on, and the
/// slot goes back to the title's pool when no list in flight can name it
/// (module comment). The slots that can go back now do.
pub fn defer(slot: u64) {
    // A write of the record, counted as the layer's writes are
    // (`crate::descriptor::writing`).
    {
        let _writing = crate::descriptor::writing(slot);
        // SAFETY: the slot's record, which the title gave up with this call
        // and which no thread writes until the pool hands the slot out
        // again; the push writes this word.
        unsafe { (slot as *mut u32).write_unaligned(0) };
    }
    FRAME[DEFERRED].fetch_add(1, Relaxed);
    #[cfg(feature = "diagnostics")]
    WAITING.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert_with(Default::default).insert(slot);
    let push = PUSH.load(Relaxed);
    let taken = with_queue(|q, frame, started, finished| {
        q.push(slot, frame);
        MOST.fetch_max(q.entries.len() as u64, Relaxed);
        (push != 0).then(|| q.take_ready(frame, started, finished))
    });
    if let Some(taken) = taken {
        finish_send(push, taken, end_holds);
    }
}

/// Once a submission (`Host::submit`): stamps the slots that have waited
/// their frames, and leaves the ready ones to the slot-upkeep worker
/// (`crate::descriptor` `upkeep`), which is told of them in case no landing
/// told it. Without that worker, or where it does not keep up
/// ([`Queue::submit`]), they are pushed here.
pub(crate) fn send() {
    let push = PUSH.load(Relaxed);
    if push == 0 || !any_waiting() {
        return;
    }
    let serving = crate::descriptor::slot_upkeep_serving();
    match with_queue(|q, frame, started, finished| q.submit(serving, frame, started, finished)) {
        Submit::Wait => {}
        Submit::Tell => crate::descriptor::wake_slot_upkeep_after_landing(),
        Submit::Push(taken) => {
            if serving {
                PUSHED_AT_SUBMIT.fetch_add(taken.ready.len() as u64, Relaxed);
            }
            finish_send(push, taken, end_holds);
        }
    }
}

/// Pushes the slots whose wait is over, on the slot-upkeep worker. The worker
/// clones `Arc<HostHeap>` under a brief `SHADER_HEAPS` read and releases both
/// `SHADER_HEAPS` and the slot's stripe before any host D3D12 null-view write;
/// no lock is held over the title `push` call either.
pub(crate) fn send_landed() {
    let push = PUSH.load(Relaxed);
    if push == 0 || !any_waiting() {
        return;
    }
    let taken = with_queue(|q, frame, started, finished| q.take_ready(frame, started, finished));
    finish_send(push, taken, end_holds_on_worker);
}

/// Worker-side equivalent of [`end_holds`]: reads and reserves the slot under
/// `SHADER_HEAPS` (read) + `made_locks`, then releases both before any host
/// D3D12 null-view write (with `Arc<HostHeap>` pinning the destination heap).
fn end_holds_on_worker(slot: u64) {
    let freed = crate::texevents::take_freed_hold(slot);
    crate::descriptor::clear_returning_slot_alive(slot, freed.is_some());
    drop(freed);
}

/// Slots the submitting thread pushed although the slot-upkeep worker runs
/// ([`Queue::submit`]), since the last line.
static PUSHED_AT_SUBMIT: AtomicU64 = AtomicU64::new(0);

/// [`PUSHED_AT_SUBMIT`], taken for the worker's periodic line
/// (`crate::descriptor` `upkeep`).
pub(crate) fn take_pushed_at_submit() -> u64 {
    PUSHED_AT_SUBMIT.swap(0, Relaxed)
}

/// Ends the layer's holds on the host slot of the title slot at `slot`, which
/// is about to go back to the pool.
fn end_holds(slot: u64) {
    crate::texevents::slot_returning(slot);
    crate::descriptor::view_slot_returning(slot);
}

/// Gives each of `ready` back with `push`, after `end` has ended its holds:
/// once the pool has the slot, a view written there on another thread is made
/// at once and must find no hold.
fn give_back(ready: Vec<u64>, end: impl Fn(u64), push: impl Fn(u64)) {
    for slot in ready {
        end(slot);
        push(slot);
    }
}

/// Pushes the slots `taken` off the queue with the title's function at `push`,
/// each after `end` has ended its holds. Outside the queue's lock: ending a
/// hold takes the registry's lock and makes the host slot.
fn finish_send(push: usize, taken: Taken, end: impl Fn(u64)) {
    let Taken { ready, early, waited_frames } = taken;
    if waited_frames > 0 {
        FRAME[WAITED_FRAMES].fetch_add(waited_frames, Relaxed);
    }
    if early > 0 {
        FRAME[EARLY].fetch_add(early, Relaxed);
        if EARLY_SAID.swap(1, Relaxed) == 0 {
            tracing::warn!(
                "freed view slots: more than {LIMIT} wait to go back to the title's pool; the oldest go back before \
                 their lists have finished (said once; counted in the periodic line)"
            );
        }
    }
    if ready.is_empty() {
        return;
    }
    FRAME[PUSHED].fetch_add(ready.len() as u64, Relaxed);
    #[cfg(feature = "diagnostics")]
    if let Some(w) = WAITING.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
        for &slot in &ready {
            w.remove(&slot);
        }
    }
    // SAFETY: `desc_view_pool_free(slot)` as it was, for a slot the title
    // freed and nothing has taken since; a compare-and-exchange loop on the
    // pool's list, on any thread.
    let push: extern "system" fn(u64) -> u64 = unsafe { std::mem::transmute(push) };
    give_back(ready, end, |slot| {
        push(slot);
    });
}

/// Diagnostics: the host slot of the title slot at `handle` was made null;
/// `buffer`: it held a buffer view. Counted if the slot waits here; of
/// texture and other views, counted by `what` it showed (the texture's
/// description) for the periodic line, and the first [`SAID`] since the
/// start or the title's last frame reset ([`frame_reset`]) said with `how`
/// (who made it null). What it showed, if it was so counted.
#[cfg_attr(not(feature = "diagnostics"), allow(unused_variables))]
pub(crate) fn nulled(handle: u64, buffer: bool, what: impl FnOnce() -> String, how: impl FnOnce() -> String) -> Option<String> {
    #[cfg(feature = "diagnostics")]
    if PUSH.load(Relaxed) != 0
        && WAITING.lock().unwrap_or_else(|e| e.into_inner()).as_ref().is_some_and(|w| w.contains(&handle))
    {
        FRAME[NULLED_WAITING + usize::from(buffer)].fetch_add(1, Relaxed);
        if !buffer {
            let what = what();
            if NULLED_SAID.fetch_add(1, Relaxed) < SAID {
                tracing::trace!(
                    "freed view slots: the host slot of {handle:#x} made null while the slot is held back: it showed \
                     {what}; {} (frame {})",
                    how(),
                    crate::frame::current()
                );
            }
            *NULLED_BY.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert_with(Default::default).entry(what.clone()).or_insert(0) += 1;
            return Some(what);
        }
    }
    None
}

/// The title's frame reset begins (`crate::dlss::resetting`): diagnostics
/// builds say the next [`SAID`] nulls of [`nulled`] again, those of what the
/// reset releases.
pub(crate) fn frame_reset() {
    #[cfg(feature = "diagnostics")]
    {
        NULLED_SAID.store(0, Relaxed);
        tracing::debug!("freed view slots: the title's frame reset begins (frame {})", crate::frame::current());
    }
}

/// The nulls [`nulled`] says at most, from the start and from each frame
/// reset.
#[cfg(feature = "diagnostics")]
const SAID: u64 = 200;
#[cfg(feature = "diagnostics")]
static NULLED_SAID: AtomicU64 = AtomicU64::new(0);
/// Since the last line: the nulls [`nulled`] counted of texture and other
/// views, by what the slot showed.
#[cfg(feature = "diagnostics")]
static NULLED_BY: Mutex<Option<std::collections::HashMap<String, u64>>> = Mutex::new(None);

/// The periodic line (diagnostics builds): per frame, the frees held back
/// and the slots pushed, how long they waited, those pushed early for the
/// limit (must be 0), and the host slots made null while they waited
/// ([`nulled`]), then those of texture and other views by what they showed.
pub(crate) fn line(frames: f64) {
    #[cfg(feature = "diagnostics")]
    {
        let c: [f64; COUNTS] = std::array::from_fn(|i| FRAME[i].swap(0, Relaxed) as f64);
        let waiting = QUEUE.lock().unwrap_or_else(|e| e.into_inner()).entries.len();
        if c[DEFERRED] > 0.0 || waiting > 0 {
            tracing::debug!(
                "freed view slots per frame: {:.1} held back from the title's pool, {:.1} given back (after {:.1} frames \
                 on average), {:.2} given back early for the limit of {LIMIT} waiting (expected 0); host slots made \
                 null while their slot was held back: of texture and other views {:.2} (expected 0), of buffer views \
                 {:.2} (expected 0 but after a replaced alias pool); now {waiting} wait, the most since the start {}",
                c[DEFERRED] / frames,
                c[PUSHED] / frames,
                if c[PUSHED] > 0.0 { c[WAITED_FRAMES] / c[PUSHED] } else { 0.0 },
                c[EARLY] / frames,
                c[NULLED_WAITING] / frames,
                c[NULLED_WAITING + 1] / frames,
                MOST.load(Relaxed),
            );
        }
        let by = NULLED_BY.lock().unwrap_or_else(|e| e.into_inner()).take().unwrap_or_default();
        if !by.is_empty() {
            let mut by: Vec<(String, u64)> = by.into_iter().collect();
            by.sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            let kinds = by.len();
            let most: Vec<String> = by.iter().take(16).map(|(what, n)| format!("{n} of {what}")).collect();
            tracing::debug!(
                "freed view slots: host slots of texture and other views made null while held back since the last \
                 line, by what they showed ({kinds} kinds, the 16 most): {}",
                most.join("; ")
            );
        }
    }
    #[cfg(not(feature = "diagnostics"))]
    let _ = frames;
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ref_take_ready(
        q: &mut VecDeque<Waiting>,
        frame: u64,
        started: u64,
        finished: u64,
    ) -> Taken {
        if q.is_empty() {
            return Taken::default();
        }
        for w in q.iter_mut() {
            if w.stamp != 0 {
                continue;
            }
            if frame < w.frame.saturating_add(FRAMES) {
                break;
            }
            w.stamp = started.max(1);
        }
        let mut ready = Vec::new();
        let mut early = 0u64;
        let mut waited_frames = 0u64;
        while let Some(w) = q.front() {
            let over = q.len() > LIMIT;
            if !over && (w.stamp == 0 || finished < w.stamp) {
                break;
            }
            early += u64::from(over && (w.stamp == 0 || finished < w.stamp));
            waited_frames += frame.saturating_sub(w.frame);
            ready.push(w.slot);
            q.pop_front();
        }
        Taken { ready, early, waited_frames }
    }

    #[test]
    fn queue_stamp_cursor_matches_full_scan_and_limit_eviction() {
        let mut fast = Queue::new();
        let mut reference: VecDeque<Waiting> = VecDeque::new();
        let mut slot = 0x1000u64;
        let mut frame = 1u64;
        let mut started = 1u64;
        let mut finished = 0u64;

        let check_invariant = |q: &Queue, r: &VecDeque<Waiting>| {
            assert_eq!(q.entries.len(), r.len());
            assert!(q.stamped <= q.entries.len());
            for (i, (a, b)) in q.entries.iter().zip(r.iter()).enumerate() {
                assert_eq!((a.slot, a.frame, a.stamp), (b.slot, b.frame, b.stamp));
                if i < q.stamped {
                    assert_ne!(a.stamp, 0, "prefix index {i} must be stamped");
                } else {
                    assert_eq!(a.stamp, 0, "suffix index {i} must be unstamped");
                }
            }
        };

        // Steady-state frames with staggered submissions & finishes.
        for step in 0..400u64 {
            if step % 20 == 0 {
                frame += 1;
            }
            if step % 7 == 0 {
                started += 1;
            }
            if step % 11 == 0 && finished < started {
                finished += 1;
            }
            for _ in 0..5 {
                slot += 0x20;
                fast.push(slot, frame);
                reference.push_back(Waiting { slot, frame, stamp: 0 });
                let got = fast.take_ready(frame, started, finished);
                let exp = ref_take_ready(&mut reference, frame, started, finished);
                assert_eq!(got, exp);
                check_invariant(&fast, &reference);
            }
        }

        // Drain everything.
        frame += FRAMES + 1;
        started += 1;
        finished = started;
        let got = fast.take_ready(frame, started, finished);
        let exp = ref_take_ready(&mut reference, frame, started, finished);
        assert_eq!(got, exp);
        assert!(fast.entries.is_empty());
        assert_eq!(fast.stamped, 0);

        // Exceed LIMIT while stamped == 0 (all unstamped -> early eviction must not underflow stamped).
        for _ in 0..=LIMIT + 10 {
            slot += 0x20;
            fast.push(slot, frame);
            reference.push_back(Waiting { slot, frame, stamp: 0 });
        }
        let got = fast.take_ready(frame, started, finished);
        let exp = ref_take_ready(&mut reference, frame, started, finished);
        assert_eq!(got, exp);
        assert_eq!(got.early, 11);
        assert_eq!(fast.stamped, 0);
        check_invariant(&fast, &reference);

        // Exceed LIMIT with a mix of stamped (unfinished) and unstamped entries.
        frame += FRAMES;
        started += 10;
        let got = fast.take_ready(frame, started, finished);
        let exp = ref_take_ready(&mut reference, frame, started, finished);
        assert_eq!(got, exp);
        assert_eq!(fast.stamped, LIMIT);
        for _ in 0..5 {
            slot += 0x20;
            fast.push(slot, frame);
            reference.push_back(Waiting { slot, frame, stamp: 0 });
        }
        let got = fast.take_ready(frame, started, finished);
        let exp = ref_take_ready(&mut reference, frame, started, finished);
        assert_eq!(got, exp);
        assert_eq!(got.early, 5);
        assert_eq!(fast.stamped, LIMIT - 5);
        check_invariant(&fast, &reference);
    }

    /// A queue of `n` slots freed at frame 1.
    fn freed_at_one(n: usize) -> Queue {
        let mut q = Queue::new();
        for i in 0..n {
            q.push(0x1000 + i as u64 * 0x20, 1);
        }
        q
    }

    /// With the worker running the submitting thread stamps, and tells the
    /// worker once a slot can go back; without it, the same slots are pushed
    /// there and then.
    #[test]
    fn the_submitting_thread_leaves_ready_slots_to_a_running_worker() {
        let mut q = freed_at_one(3);
        assert_eq!(q.submit(true, 1 + FRAMES - 1, 7, 7), Submit::Wait, "too few frames");
        assert_eq!(q.stamped, 0);
        assert_eq!(q.submit(true, 1 + FRAMES, 7, 6), Submit::Wait, "submission 7 is not finished");
        assert_eq!(q.stamped, 3, "stamped though the worker pushes them");
        // Submissions started since do not move the stamp.
        assert_eq!(q.submit(true, 1 + FRAMES, 9, 7), Submit::Tell);
        assert_eq!(q.entries.len(), 3, "left to the worker");
        let Submit::Push(taken) = q.submit(false, 1 + FRAMES, 9, 7) else { panic!("no worker: pushed here") };
        assert_eq!((taken.ready, taken.early), (vec![0x1000, 0x1020, 0x1040], 0));
        assert_eq!(q.submit(true, 1 + FRAMES, 9, 7), Submit::Wait, "nothing waits");
    }

    /// A worker that does not come to a ready slot loses it to the submitting
    /// thread; a slot whose lists have not finished is no reason to.
    #[test]
    fn a_ready_slot_left_too_long_is_pushed_by_the_submitting_thread() {
        let mut q = freed_at_one(2);
        let late = 1 + FRAMES + WORKER_FRAMES;
        assert_eq!(q.submit(true, late, 7, 6), Submit::Wait, "late, but its lists run");
        assert_eq!(q.submit(true, late - 1, 7, 7), Submit::Tell, "ready, and not late yet");
        let Submit::Push(taken) = q.submit(true, late, 7, 7) else { panic!("ready and late: pushed here") };
        assert_eq!((taken.ready.len(), taken.early), (2, 0));
    }

    /// Near the limit the submitting thread pushes what is ready, and past it
    /// the oldest whether ready or not, worker or no worker.
    #[test]
    fn the_limit_has_slots_pushed_early_with_a_worker_running_too() {
        let mut q = freed_at_one(NEAR_LIMIT - 1);
        assert_eq!(q.submit(true, 1, 7, 6), Submit::Wait, "below the limits");
        q.push(0x10, 1);
        let Submit::Push(near) = q.submit(true, 1, 7, 6) else { panic!("near the limit: pushed here") };
        assert_eq!(near, Taken::default(), "none is ready, none goes early");
        while q.entries.len() < LIMIT + 5 {
            q.push(0x20, 1);
        }
        let Submit::Push(past) = q.submit(true, 1, 7, 6) else { panic!("past the limit: pushed here") };
        assert_eq!((past.ready.len(), past.early), (5, 5));
        assert_eq!(past.ready[0], 0x1000, "the oldest first");
        assert_eq!(q.entries.len(), LIMIT);
    }

    /// [`any_waiting`] follows the queue, with no lock taken.
    #[test]
    fn the_count_of_waiting_slots_follows_the_queue() {
        let _waiting = crate::texevents::HOLDS_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        assert!(!any_waiting());
        test_waiting(|| {
            // (Another thread has the queue: the look ends all the same.)
            let _queue = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
            assert!(any_waiting());
        });
        assert!(!any_waiting());
    }

    /// A slot's holds have ended by the time the title's pool has it.
    #[test]
    fn each_slot_loses_its_holds_before_the_pool_has_it() {
        let told = std::cell::RefCell::new(Vec::new());
        give_back(
            vec![5, 9],
            |slot| told.borrow_mut().push(("ended", slot)),
            |slot| told.borrow_mut().push(("pushed", slot)),
        );
        assert_eq!(*told.borrow(), [("ended", 5), ("pushed", 5), ("ended", 9), ("pushed", 9)]);
    }

    /// The worker and the submitting thread take slots off one queue while a
    /// clock runs: each slot goes once, none is left, and the count of stamped
    /// ones holds.
    #[test]
    fn two_takers_have_each_slot_once() {
        const SLOTS: u64 = 4000;
        let mut q = Queue::new();
        for i in 0..SLOTS {
            // Eight a frame, so that a look at the queue finds a few ready.
            q.push(0x1000 + i * 0x20, i / 8);
        }
        let shared = Mutex::new((q, 0u64));
        let take = || {
            let mut got = Vec::new();
            loop {
                let mut shared = shared.lock().unwrap();
                let (q, clock) = &mut *shared;
                if q.entries.is_empty() {
                    return got;
                }
                *clock += 1;
                let taken = q.take_ready(*clock, *clock, clock.saturating_sub(2));
                assert_eq!(taken.early, 0);
                got.extend(taken.ready);
            }
        };
        let mut all = std::thread::scope(|s| {
            let other = s.spawn(take);
            let mut got = take();
            got.extend(other.join().unwrap());
            got
        });
        all.sort_unstable();
        assert!(all.into_iter().eq((0..SLOTS).map(|i| 0x1000 + i * 0x20)));
        assert_eq!(shared.into_inner().unwrap().0.stamped, 0);
    }

    #[test]
    #[ignore = "benchmark"]
    fn benchmark_slotfree_cursor_vs_full_scan() {
        use std::time::Instant;

        // Driven run: ~2,800 frees/frame x 3+ frames queued (~8,400 entries, first 2,800 stamped waiting on GPU finish).
        let mut fast = Queue::new();
        let mut old: VecDeque<Waiting> = VecDeque::new();
        for f in 1..=4u64 {
            for i in 0..2_800u64 {
                let s = (f << 20) + i * 32;
                fast.push(s, f);
                old.push_back(Waiting { slot: s, frame: f, stamp: 0 });
            }
        }
        // Frame 4: frame-1 entries get stamped with stamp=10 (still in flight, finished=9).
        let _ = fast.take_ready(4, 10, 9);
        let _ = ref_take_ready(&mut old, 4, 10, 9);

        let defers = 2_800u64;
        let t0 = Instant::now();
        for i in 0..defers {
            let s = (5u64 << 20) + i * 32;
            old.push_back(Waiting { slot: s, frame: 4, stamp: 0 });
            std::hint::black_box(ref_take_ready(&mut old, 4, 10, 9));
        }
        let old_dt = t0.elapsed();

        let t1 = Instant::now();
        for i in 0..defers {
            let s = (5u64 << 20) + i * 32;
            fast.push(s, 4);
            std::hint::black_box(fast.take_ready(4, 10, 9));
        }
        let new_dt = t1.elapsed();

        eprintln!(
            "{defers} defers in one frame (2,800 stamped + 8,400 queued): old(O(N^2) rescan)={:.3} ms -> new(O(1) cursor)={:.3} ms, speedup={:.1}x",
            old_dt.as_secs_f64() * 1e3,
            new_dt.as_secs_f64() * 1e3,
            old_dt.as_secs_f64() / new_dt.as_secs_f64(),
        );
    }
}
