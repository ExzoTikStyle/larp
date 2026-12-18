//! Experimental scheduling of the title's parallel recording tasks.
//!
//! Only the worker ring is reordered. The render list establishes command
//! list submission order, so only adjacent split parts are inserted there.

use std::cell::Cell;
use std::ffi::OsStr;
use std::mem::{offset_of, size_of};
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Condvar, LazyLock, Mutex, MutexGuard, OnceLock};

mod patches;
#[cfg(test)]
mod tests;

pub(super) use patches::{place, run};

const SWITCH: &str = "LARP_REA_SCHED";
const LIGHT: usize = 0x015B_4AA0;
const WATER: usize = 0x0125_8AD0;

fn enabled(value: Option<&OsStr>) -> bool {
    larp_core::switch::word_in(SWITCH, value, &["1", "0", "off", "false", "no"]) == Some("1")
}

fn supported(hash: &str, run: usize) -> bool {
    hash.eq_ignore_ascii_case("b99f876b74d4a77f03af5f878223b27bd647b5c35a79d5decd9f716504239e93")
        && run == 0x043C_38A0
}

pub(super) fn requested(hash: &str, run: usize) -> bool {
    supported(hash, run) && enabled(std::env::var_os(SWITCH).as_deref())
}

// The title starts after installation. Only the image address itself is
// shared here, including with the aligned x64 load in the call thunks.
static IMAGE: AtomicUsize = AtomicUsize::new(0);

pub(super) fn activate(base: usize) {
    IMAGE.store(base, Ordering::Relaxed);
    tracing::info!("recording threads: dynamic scheduling and lighting/water splits enabled");
}

fn image() -> usize {
    IMAGE.load(Ordering::Relaxed)
}

fn ema(old: u32, sample: u128) -> u32 {
    let us = sample.min(50_000) as u32;
    if old == 0 { us } else { (7 * old + us) / 8 }
}

/// Per-task transient-pool budget and Bit-25 go-flag read from `task + 0x28`.
///
/// Byte 0 holds the rank allowance (`subrender_rank_budget[rank]`), byte 1 holds
/// pages used, and bit 25 (`0x0200_0000`) is the retail go-flag checked in
/// `0x000049E7` to bypass budget and in flushes via `(word & 0x0E00_0000) == 0x0200_0000`
/// (`0x04E80466`, `0x043C5CB1`). Actual task retirement is byte `task + 0x20`
/// under `0x09C3D7B0`, which passes rank and pages down via `0x050BB3F0 -> 0x04DEB640`.
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
struct TaskBudget {
    reserved_left: u8,
    go_flag: bool,
}

/// Live transient-pool headroom and unreserved-budget counters read from the title.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Headroom {
    page_count: u32,
    unreserved: u32,
}

impl Headroom {
    fn min_unreserved(self, workers: usize) -> u32 {
        if self.page_count < 3 {
            return u32::MAX;
        }
        (workers as u32 / 2).max(4).min(self.page_count / 3)
    }

    fn unreserved(self) -> u32 {
        self.unreserved.min(self.page_count)
    }

    fn lookahead(self, workers: usize) -> usize {
        let min = self.min_unreserved(workers);
        let unreserved = self.unreserved();
        if unreserved <= min {
            return 0;
        }
        let healthy = min.saturating_add((workers as u32 / 2).max(2));
        let limit = if unreserved >= healthy {
            (workers * 12).max(32)
        } else {
            (workers * 3).max(16)
        };
        limit.min(CAP)
    }
}

#[derive(Clone, Copy, Default, Debug)]
struct Job {
    task: usize,
    us: u32,
    part: Part,
    reserved_left: u8,
    go_flag: bool,
    ready: bool,
}

fn split_blocked(ahead: &[Job], part: Part) -> bool {
    match part {
        Part::A2 => ahead.iter().any(|j| j.part == Part::A1),
        Part::B => ahead.iter().any(|j| matches!(j.part, Part::A1 | Part::A2)),
        Part::C => ahead
            .iter()
            .any(|j| matches!(j.part, Part::A1 | Part::A2 | Part::B)),
        Part::WaterB => ahead.iter().any(|j| j.part == Part::WaterA),
        Part::Whole | Part::A1 | Part::WaterA => false,
    }
}

// Rotating the first maximum preserves ties and the order of every job
// left behind. A null task ends the wave even in a wrapped ring.
// Hoisting from behind slot 0 is restricted to tasks with `reserved_left > 0`,
// and never overtakes a task carrying the Bit-25 go-flag.
fn promote(jobs: &mut [Job], min_us: u32, lookahead: usize) -> Option<(usize, Job)> {
    let window = jobs.len().min(lookahead);
    let Some((best, job)) = jobs[..window]
        .iter()
        .copied()
        .enumerate()
        .take_while(|(_, j)| j.task != 0)
        .filter(|(i, j)| {
            j.ready
                && j.us >= min_us
                && !j.go_flag
                && (*i == 0 || j.reserved_left > 0)
                && !split_blocked(&jobs[..*i], j.part)
                && !jobs[..*i].iter().any(|ahead| ahead.go_flag)
        })
        .max_by_key(|(i, j)| (j.us, std::cmp::Reverse(*i)))
    else {
        return None;
    };
    jobs[..=best].rotate_right(1);
    Some((best, job))
}

struct PrioritizeResult {
    added: usize,
    rotated: bool,
}

fn prioritize(
    jobs: &mut [Job],
    max_slots: usize,
    lookahead: usize,
    already_hoisted: &[usize],
    out: &mut [usize],
) -> PrioritizeResult {
    let limit = max_slots.min(out.len());
    let mut count = 0;
    let mut rotated = false;
    let mut start = usize::from(jobs.first().is_some_and(|j| j.go_flag));
    while count < limit && start < jobs.len() {
        let window = lookahead.saturating_sub(start);
        if window == 0 {
            break;
        }
        let Some((best, job)) = promote(&mut jobs[start..], HEAVY_US, window) else {
            break;
        };
        start += 1;
        if best == 0 {
            continue;
        }
        rotated = true;
        if already_hoisted.contains(&job.task) {
            continue;
        }
        out[count] = job.task;
        count += 1;
    }
    PrioritizeResult {
        added: count,
        rotated,
    }
}

fn pick(jobs: &mut [Job], lookahead: usize) -> Option<Job> {
    let head = jobs.first()?;
    if head.go_flag {
        return None;
    }
    let min = if head.ready {
        LATE_US.max(head.us.saturating_add(1))
    } else {
        1
    };
    let (best, job) = promote(jobs, min, lookahead)?;
    (best > 0).then_some(job)
}

#[derive(Clone, Copy, Default)]
#[repr(C)]
struct Phase {
    dep: usize,
    entry: usize,
    object: usize,
    arg: u32,
    id: u32,
}

const _: () = {
    assert!(size_of::<Phase>() == 32);
    assert!(offset_of!(Phase, dep) == 0);
    assert!(offset_of!(Phase, entry) == 8);
    assert!(offset_of!(Phase, object) == 16);
    assert!(offset_of!(Phase, arg) == 24);
    assert!(offset_of!(Phase, id) == 28);
};

#[derive(Default)]
#[repr(C, align(64))]
struct Extra {
    phase: Phase,
    padding: [u64; 4],
}

const _: () = {
    assert!(size_of::<Extra>() == 64);
    assert!(offset_of!(Extra, phase) == 0);
    assert!(offset_of!(Extra, padding) == 32);
};

const CAP: usize = 128;
const MAX_PHASES: usize = 121;
const HEAVY_US: u32 = 1_200;
const LATE_US: u32 = 3_000;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum Part {
    #[default]
    Whole,
    A1,
    A2,
    B,
    C,
    WaterA,
    WaterB,
}

#[derive(Default, Debug)]
struct Frame {
    lighting: usize,
    water: usize,
    extra: [usize; 4],
    water_ready: bool,
    past_46: bool,
}

impl Frame {
    fn part(&self, addr: usize) -> Part {
        match addr {
            0 => Part::Whole,
            a if a == self.lighting => Part::A1,
            a if a == self.water => Part::WaterA,
            a if a == self.extra[0] => Part::A2,
            a if a == self.extra[1] => Part::B,
            a if a == self.extra[2] => Part::C,
            a if a == self.extra[3] => Part::WaterB,
            _ => Part::Whole,
        }
    }
}

struct Ring<'a> {
    entries: &'a mut [usize; CAP],
    read: usize,
    count: usize,
    write: usize,
}

impl Ring<'_> {
    fn valid(&self) -> bool {
        self.count <= CAP
            && self.read < CAP
            && self.write < CAP
            && (self.read + self.count) % CAP == self.write
    }

    fn slot(&self, index: usize) -> usize {
        (self.read + 1 + index) % CAP
    }

    fn insert(&mut self, after: usize, parts: &[usize]) {
        for j in (after + 1..self.count).rev() {
            self.entries[self.slot(j + parts.len())] = self.entries[self.slot(j)];
        }
        for (i, &part) in parts.iter().enumerate() {
            self.entries[self.slot(after + 1 + i)] = part;
        }
        self.count += parts.len();
        self.write = (self.write + parts.len()) % CAP;
    }

    fn split(
        &mut self,
        base: usize,
        extra: &mut [Extra; 4],
        phase: impl Fn(usize) -> Phase,
        parallel: impl Fn(u32) -> bool,
    ) -> Frame {
        let mut frame = Frame::default();
        if !self.valid() || !(4..MAX_PHASES).contains(&self.count) {
            return frame;
        }
        // Lighting takes priority when the ring can fit only one split.
        for (id, entry, range) in [(1, LIGHT, 0..3), (11, WATER, 3..4)] {
            if self.count + range.len() > MAX_PHASES || !parallel(id) {
                continue;
            }
            for j in 0..self.count {
                let addr = self.entries[self.slot(j)];
                if addr == 0 || frame.extra.contains(&addr) {
                    continue;
                }
                let p = phase(addr);
                if p.id != id || p.entry.checked_sub(base) != Some(entry) {
                    continue;
                }
                if id == 1 {
                    if p.dep != 0 {
                        continue;
                    }
                    frame.lighting = addr;
                } else {
                    frame.water = addr;
                    // Only A consumes the title semaphore. B waits for A's
                    // worker to enter execute after the title cleared it.
                    frame.water_ready = p.dep == 0;
                }
                for i in range.clone() {
                    // Enter the body just past the wrapper so its prologue
                    // runs on this worker. The phase address identifies the part.
                    extra[i].phase = Phase {
                        dep: 0,
                        entry: p.entry + 16,
                        ..p
                    };
                    frame.extra[i] = std::ptr::from_mut(&mut extra[i]) as usize;
                }
                self.insert(j, &frame.extra[range]);
                break;
            }
        }
        frame
    }
}

// Separate slots prevent the short pieces from inheriting whole-phase
// timings. Other entries are hints keyed by phase ID and callback.
const BUCKETS: usize = 499;
struct Estimate {
    slot: usize,
    seed: u32,
}

fn estimate(part: Part, phase: Phase, base: usize) -> Estimate {
    let rva = phase.entry.wrapping_sub(base);
    let (index, seed) = match part {
        Part::A1 => (0, 5_000),
        Part::A2 => (1, 6_000),
        Part::B => (2, 7_500),
        Part::C => (3, 5_500),
        Part::WaterA => (4, 4_800),
        Part::WaterB => (5, 5_200),
        Part::Whole => {
            let hash = (phase.id as usize).wrapping_mul(0x9E37_79B9)
                ^ (rva >> 4).wrapping_mul(0x85EB_CA6B);
            let seed = match (rva, phase.id) {
                (LIGHT, _) => 23_000,
                (WATER, _) => 10_000,
                (0x00F0_8D20, _) => 9_500,
                (0x0111_C540, 25) => 9_200,
                (0x0111_C540, 24) => 6_200,
                (0x0111_C540, _) => 3_700,
                (0x0093_CD10, _) => 7_900,
                (0x00DC_0120, _) => 5_900,
                (0x00FD_2D80, _) => 5_700,
                (0x0047_DF60, 84) => 5_500,
                (0x0047_DF60 | 0x011C_E190, _) => 2_500,
                (0x004A_DB60, _) => 4_100,
                (0x0135_3D40, _) => 3_600,
                (0x00D3_AC60, _) => 3_400,
                (0x00C0_2530, _) => 3_000,
                (0x0130_4DD0, _) => 2_800,
                (0x0107_CBB0, _) => 2_400,
                (0x0115_44B0, _) => 2_200,
                (0x0122_D9C0, _) => 2_000,
                (0x00D0_1B10, _) => 1_900,
                (0x0065_7280, _) => 1_400,
                _ => 0,
            };
            return Estimate {
                slot: (hash >> 4) % BUCKETS,
                seed,
            };
        }
    };
    Estimate {
        slot: BUCKETS + index,
        seed,
    }
}

const MAX_HOISTED: usize = 32;
const STATS_INTERVAL: u64 = 1_500;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct StatsSnapshot {
    frames: u64,
    min_page_count: u32,
    max_page_count: u32,
    min_unreserved: u32,
    max_unreserved: u32,
    reserved_hoists: u64,
    unreserved_skips: u64,
    headroom_skips: u64,
    max_in_flight_promoted: usize,
}

#[repr(align(64))]
struct Telemetry {
    frames: AtomicU64,
    first_frame_logged: AtomicBool,
    min_page_count: AtomicU32,
    max_page_count: AtomicU32,
    min_unreserved: AtomicU32,
    max_unreserved: AtomicU32,
    reserved_hoists: AtomicU64,
    unreserved_skips: AtomicU64,
    headroom_skips: AtomicU64,
    max_in_flight_promoted: AtomicUsize,
}

impl Telemetry {
    const fn new() -> Self {
        Self {
            frames: AtomicU64::new(0),
            first_frame_logged: AtomicBool::new(false),
            min_page_count: AtomicU32::new(u32::MAX),
            max_page_count: AtomicU32::new(0),
            min_unreserved: AtomicU32::new(u32::MAX),
            max_unreserved: AtomicU32::new(0),
            reserved_hoists: AtomicU64::new(0),
            unreserved_skips: AtomicU64::new(0),
            headroom_skips: AtomicU64::new(0),
            max_in_flight_promoted: AtomicUsize::new(0),
        }
    }

    fn record_headroom(&self, headroom: Headroom) {
        if headroom.page_count == 0 {
            return;
        }
        let unreserved = headroom.unreserved();
        if headroom.page_count < self.min_page_count.load(Ordering::Relaxed) {
            self.min_page_count
                .fetch_min(headroom.page_count, Ordering::Relaxed);
        }
        if headroom.page_count > self.max_page_count.load(Ordering::Relaxed) {
            self.max_page_count
                .fetch_max(headroom.page_count, Ordering::Relaxed);
        }
        if unreserved < self.min_unreserved.load(Ordering::Relaxed) {
            self.min_unreserved.fetch_min(unreserved, Ordering::Relaxed);
        }
        if unreserved > self.max_unreserved.load(Ordering::Relaxed) {
            self.max_unreserved.fetch_max(unreserved, Ordering::Relaxed);
        }
    }

    fn record_reserved_hoists(&self, count: usize) {
        if count > 0 {
            self.reserved_hoists
                .fetch_add(count as u64, Ordering::Relaxed);
        }
    }

    fn record_unreserved_skips(&self, count: usize) {
        if count > 0 {
            self.unreserved_skips
                .fetch_add(count as u64, Ordering::Relaxed);
        }
    }

    fn record_headroom_skip(&self) {
        self.headroom_skips.fetch_add(1, Ordering::Relaxed);
    }

    fn record_promoted(&self, promoted: usize) {
        if promoted > self.max_in_flight_promoted.load(Ordering::Relaxed) {
            self.max_in_flight_promoted
                .fetch_max(promoted, Ordering::Relaxed);
        }
    }

    fn snapshot(&self, frames: u64, reset_window: bool) -> StatsSnapshot {
        let (
            min_page_raw,
            max_page_count,
            min_unres_raw,
            max_unreserved,
            reserved_hoists,
            unreserved_skips,
            headroom_skips,
            max_in_flight_promoted,
        ) = if reset_window {
            (
                self.min_page_count.swap(u32::MAX, Ordering::Relaxed),
                self.max_page_count.swap(0, Ordering::Relaxed),
                self.min_unreserved.swap(u32::MAX, Ordering::Relaxed),
                self.max_unreserved.swap(0, Ordering::Relaxed),
                self.reserved_hoists.swap(0, Ordering::Relaxed),
                self.unreserved_skips.swap(0, Ordering::Relaxed),
                self.headroom_skips.swap(0, Ordering::Relaxed),
                self.max_in_flight_promoted.swap(0, Ordering::Relaxed),
            )
        } else {
            (
                self.min_page_count.load(Ordering::Relaxed),
                self.max_page_count.load(Ordering::Relaxed),
                self.min_unreserved.load(Ordering::Relaxed),
                self.max_unreserved.load(Ordering::Relaxed),
                self.reserved_hoists.load(Ordering::Relaxed),
                self.unreserved_skips.load(Ordering::Relaxed),
                self.headroom_skips.load(Ordering::Relaxed),
                self.max_in_flight_promoted.load(Ordering::Relaxed),
            )
        };
        let (min_page_count, min_unreserved) = if max_page_count == 0 {
            (0, 0)
        } else {
            (
                if min_page_raw == u32::MAX {
                    max_page_count
                } else {
                    min_page_raw
                },
                if min_unres_raw == u32::MAX {
                    max_unreserved
                } else {
                    min_unres_raw
                },
            )
        };
        StatsSnapshot {
            frames,
            min_page_count,
            max_page_count,
            min_unreserved,
            max_unreserved,
            reserved_hoists,
            unreserved_skips,
            headroom_skips,
            max_in_flight_promoted,
        }
    }

    fn poll_report(&self) -> Option<StatsSnapshot> {
        let frames = self.frames.fetch_add(1, Ordering::Relaxed) + 1;
        let periodic = frames % STATS_INTERVAL == 0;
        let has_sample = self.max_page_count.load(Ordering::Relaxed) != 0;
        if periodic {
            if has_sample {
                self.first_frame_logged.store(true, Ordering::Relaxed);
            }
            return Some(self.snapshot(frames, true));
        }
        if has_sample
            && !self.first_frame_logged.load(Ordering::Relaxed)
            && self
                .first_frame_logged
                .compare_exchange(false, true, Ordering::Relaxed, Ordering::Relaxed)
                .is_ok()
        {
            return Some(self.snapshot(frames, false));
        }
        None
    }
}

static TELEMETRY: Telemetry = Telemetry::new();

struct State {
    frame: Frame,
    timings: [u32; BUCKETS + 6],
    pops: usize,
    promoted: usize,
    hoisted: [usize; MAX_HOISTED],
    hoisted_len: usize,
    generation: u64,
}

// Lock order is title queue, then STATE. No call into the title holds STATE.
// The render thread joins the whole batch before the next frame reset.
impl Default for State {
    fn default() -> Self {
        Self {
            frame: Frame::default(),
            timings: [0; BUCKETS + 6],
            pops: 0,
            promoted: 0,
            hoisted: [0; MAX_HOISTED],
            hoisted_len: 0,
            generation: 0,
        }
    }
}
static STATE: LazyLock<Mutex<State>> = LazyLock::new(Default::default);
static READY: Condvar = Condvar::new();
static EXTRA: LazyLock<Mutex<[Extra; 4]>> = LazyLock::new(Default::default);
// The free hook must recognize these records even outside a split frame.
static EXTRA_ADDRESSES: OnceLock<[usize; 4]> = OnceLock::new();

thread_local! {
    static PART: Cell<Part> = const { Cell::new(Part::Whole) };
    static PROMOTED: Cell<(bool, u64)> = const { Cell::new((false, 0)) };
}

fn state() -> MutexGuard<'static, State> {
    STATE.lock().unwrap_or_else(|e| e.into_inner())
}

fn reset_frame(frame: Frame, report: bool) {
    {
        state().reset_frame(frame);
    }
    if report && let Some(stats) = TELEMETRY.poll_report() {
        tracing::info!(
            "subrender schedule stats: frames={} page_count={}..{} unreserved={}..{} reserved_hoists={} unreserved_skips={} headroom_skips={} max_promoted={}",
            stats.frames,
            stats.min_page_count,
            stats.max_page_count,
            stats.min_unreserved,
            stats.max_unreserved,
            stats.reserved_hoists,
            stats.unreserved_skips,
            stats.headroom_skips,
            stats.max_in_flight_promoted,
        );
    }
}

fn is_extra(addr: usize) -> bool {
    EXTRA_ADDRESSES
        .get()
        .is_some_and(|records| records.contains(&addr))
}

fn signal(producer: Part) {
    let mut s = state();
    match producer {
        Part::A2 => s.frame.past_46 = true,
        Part::WaterA => s.frame.water_ready = true,
        _ => return,
    }
    READY.notify_all();
}

fn wait_for(producer: Part) {
    let mut s = state();
    while match producer {
        Part::A2 => !s.frame.past_46,
        Part::WaterA => !s.frame.water_ready,
        _ => false,
    } {
        s = READY.wait(s).unwrap_or_else(|e| e.into_inner());
    }
}

fn skipped_unreserved(jobs: &[Job], min_us: u32) -> impl Iterator<Item = u32> + '_ {
    let start = usize::from(jobs.first().is_some_and(|j| j.go_flag));
    let slice = &jobs[start..];
    slice
        .iter()
        .enumerate()
        .take_while(|(_, j)| j.task != 0 && !j.go_flag)
        .filter(move |(i, j)| {
            *i > 0
                && j.ready
                && j.us >= min_us
                && j.reserved_left == 0
                && !split_blocked(&slice[..*i], j.part)
        })
        .map(|(_, j)| j.us)
}

impl State {
    fn reset_frame(&mut self, frame: Frame) {
        self.frame = frame;
        self.pops = 0;
        self.promoted = 0;
        self.hoisted_len = 0;
        self.generation = self.generation.wrapping_add(1);
    }

    fn take_hoisted(&mut self, task: usize) -> bool {
        let Some(idx) = self.hoisted[..self.hoisted_len]
            .iter()
            .position(|&entry| entry == task)
        else {
            return false;
        };
        self.hoisted.copy_within(idx + 1..self.hoisted_len, idx);
        self.hoisted_len -= 1;
        true
    }

    fn retain_hoisted_in_ring(&mut self, ring: &Ring<'_>) {
        let mut kept = 0;
        for i in 0..self.hoisted_len {
            let entry = self.hoisted[i];
            let live = (0..ring.count)
                .map(|idx| ring.entries[ring.slot(idx)])
                .take_while(|&task| task != 0)
                .any(|task| task == entry);
            if live {
                self.hoisted[kept] = entry;
                kept += 1;
            }
        }
        self.hoisted_len = kept;
    }

    fn finish_promoted(&mut self, promoted: bool, generation: u64) {
        if !promoted || generation != self.generation {
            return;
        }
        self.promoted = self.promoted.saturating_sub(1);
    }

    fn job(
        &self,
        task: usize,
        addr: usize,
        phase: Phase,
        base: usize,
        budget: TaskBudget,
        dependency_ready: bool,
    ) -> Job {
        let part = self.frame.part(addr);
        let est = estimate(part, phase, base);
        let us = self.timings[est.slot];
        Job {
            task,
            us: if us == 0 { est.seed } else { us },
            part,
            reserved_left: budget.reserved_left,
            go_flag: budget.go_flag,
            ready: addr != 0
                && dependency_ready
                && (part != Part::B || self.frame.past_46)
                && (part != Part::WaterB || self.frame.water_ready),
        }
    }

    fn reorder_with(
        &mut self,
        ring: &mut Ring<'_>,
        workers: usize,
        batch: bool,
        headroom: Headroom,
        telemetry: &Telemetry,
        job: impl Fn(&Self, usize) -> Job,
    ) -> (bool, u64) {
        if batch {
            self.pops = 0;
        }
        if !ring.valid() || ring.count == 0 {
            if batch && ring.valid() {
                self.hoisted_len = 0;
            }
            return (false, self.generation);
        }
        if batch {
            self.retain_hoisted_in_ring(ring);
        }
        let head_task = ring.entries[ring.slot(0)];
        if head_task == 0 {
            return (false, self.generation);
        }
        telemetry.record_headroom(headroom);
        let head_job = job(self, head_task);
        // Keep `promoted + hoisted_len <= workers - 2` across overlapping batches
        // and late pops: `promoted` counts in-flight promoted workers and `hoisted_len`
        // counts batch-hoisted tasks still in the ring, preserving >= 2 strict FIFO
        // workers so earlier tasks always run and pass rank/pages down to later ranks.
        let max_promoted = workers.saturating_sub(2);
        let lookahead = headroom.lookahead(workers);
        if !batch {
            self.pops += 1;
            if self.take_hoisted(head_task) {
                self.promoted += 1;
                telemetry.record_promoted(self.promoted);
                return (true, self.generation);
            }
            if head_job.go_flag
                || !(2..=120).contains(&ring.count)
                || self.pops <= workers
                || self.promoted + self.hoisted_len >= max_promoted
            {
                return (false, self.generation);
            }
            if lookahead == 0 {
                telemetry.record_headroom_skip();
                return (false, self.generation);
            }
        } else {
            if !(2..=120).contains(&ring.count) {
                return (false, self.generation);
            }
            if lookahead == 0 {
                telemetry.record_headroom_skip();
                return (false, self.generation);
            }
        }

        let scan = ring.count.min(lookahead);
        let mut jobs = [Job::default(); CAP];
        let mut len = 0;
        for (i, dst) in jobs.iter_mut().take(scan).enumerate() {
            let task = ring.entries[ring.slot(i)];
            if task == 0 {
                break;
            }
            *dst = if i == 0 { head_job } else { job(self, task) };
            len += 1;
        }
        let jobs = &mut jobs[..len];
        if batch {
            let available_slots = max_promoted
                .saturating_sub(self.promoted + self.hoisted_len)
                .min(MAX_HOISTED.saturating_sub(self.hoisted_len));
            if available_slots == 0 {
                return (false, self.generation);
            }
            let unreserved_skips = skipped_unreserved(jobs, HEAVY_US).count();
            if unreserved_skips > 0 {
                telemetry.record_unreserved_skips(unreserved_skips);
            }
            let mut added = [0usize; MAX_HOISTED];
            let result = prioritize(
                jobs,
                available_slots,
                lookahead,
                &self.hoisted[..self.hoisted_len],
                &mut added[..MAX_HOISTED - self.hoisted_len],
            );
            if !result.rotated {
                return (false, self.generation);
            }
            let offset = self.hoisted_len;
            self.hoisted[offset..offset + result.added].copy_from_slice(&added[..result.added]);
            self.hoisted_len = offset + result.added;
            telemetry.record_reserved_hoists(result.added);
            for (i, job) in jobs.iter().enumerate() {
                ring.entries[ring.slot(i)] = job.task;
            }
            return (false, self.generation);
        }

        let late_min = if head_job.ready {
            LATE_US.max(head_job.us.saturating_add(1))
        } else {
            1
        };
        let skipped_unres_us = skipped_unreserved(jobs, late_min).max();
        let picked = pick(jobs, lookahead);
        if let Some(unres_us) = skipped_unres_us
            && picked.is_none_or(|p| unres_us > p.us)
        {
            telemetry.record_unreserved_skips(1);
        }
        let Some(picked) = picked else {
            return (false, self.generation);
        };
        for (i, job) in jobs.iter().enumerate() {
            ring.entries[ring.slot(i)] = job.task;
        }
        let was_hoisted = self.take_hoisted(picked.task);
        self.promoted += 1;
        telemetry.record_promoted(self.promoted);
        if !was_hoisted {
            telemetry.record_reserved_hoists(1);
        }
        (true, self.generation)
    }

    fn reorder(
        &mut self,
        ring: &mut Ring<'_>,
        workers: usize,
        batch: bool,
        headroom: Headroom,
        job: impl Fn(&Self, usize) -> Job,
    ) -> (bool, u64) {
        self.reorder_with(ring, workers, batch, headroom, &TELEMETRY, job)
    }
}
