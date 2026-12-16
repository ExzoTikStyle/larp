//! Experimental scheduling of the title's parallel recording tasks.
//!
//! Only the worker ring is reordered. The render list establishes command
//! list submission order, so only adjacent split parts are inserted there.

use std::cell::Cell;
use std::ffi::OsStr;
use std::mem::{offset_of, size_of};
use std::sync::atomic::{AtomicI32, AtomicUsize, Ordering};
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

#[derive(Clone, Copy, Default, Debug)]
struct Job {
    task: usize,
    us: u32,
    ready: bool,
}

// Rotating the first maximum preserves ties and the order of every job
// left behind. A null task ends the wave even in a wrapped ring.
fn promote(jobs: &mut [Job], min_us: u32) -> bool {
    let Some((best, _)) = jobs
        .iter()
        .enumerate()
        .take_while(|(_, j)| j.task != 0)
        .filter(|(_, j)| j.ready && j.us >= min_us)
        .max_by_key(|(i, j)| (j.us, std::cmp::Reverse(*i)))
    else {
        return false;
    };
    jobs[..=best].rotate_right(1);
    true
}

fn prioritize(jobs: &mut [Job], workers: usize) {
    const HEAVY_US: u32 = 1_200;
    for start in 0..workers.saturating_sub(2).min(jobs.len()) {
        if !promote(&mut jobs[start..], HEAVY_US) {
            break;
        }
    }
}

fn pick(jobs: &mut [Job]) -> bool {
    const LATE_US: u32 = 3_000;
    let Some(head) = jobs.first() else {
        return false;
    };
    let min = if head.ready {
        LATE_US.max(head.us.saturating_add(1))
    } else {
        1
    };
    promote(jobs, min)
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

struct State {
    frame: Frame,
    timings: [u32; BUCKETS + 6],
    pops: usize,
    promoted: usize,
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
    static PROMOTED: Cell<bool> = const { Cell::new(false) };
}

fn state() -> MutexGuard<'static, State> {
    STATE.lock().unwrap_or_else(|e| e.into_inner())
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

impl State {
    fn job(
        &self,
        task: usize,
        addr: usize,
        phase: Phase,
        base: usize,
        dependency_ready: bool,
    ) -> Job {
        let part = self.frame.part(addr);
        let est = estimate(part, phase, base);
        let us = self.timings[est.slot];
        Job {
            task,
            us: if us == 0 { est.seed } else { us },
            ready: addr != 0
                && dependency_ready
                && (part != Part::WaterB || self.frame.water_ready),
        }
    }

    fn reorder(
        &mut self,
        ring: &mut Ring<'_>,
        workers: usize,
        batch: bool,
        job: impl Fn(&Self, usize) -> Job,
    ) -> bool {
        if batch {
            self.pops = 0;
            self.promoted = 0;
        }
        if !ring.valid() || !(2..=120).contains(&ring.count) {
            return false;
        }
        if !batch {
            self.pops += 1;
            if self.pops <= workers || self.promoted >= workers.saturating_sub(2) {
                return false;
            }
        }
        let mut jobs = [Job::default(); CAP];
        let mut len = 0;
        for (i, dst) in jobs.iter_mut().take(ring.count).enumerate() {
            let task = ring.entries[ring.slot(i)];
            if task == 0 {
                break;
            }
            *dst = job(self, task);
            len += 1;
        }
        let jobs = &mut jobs[..len];
        if batch {
            prioritize(jobs, workers);
        } else if pick(jobs) {
            self.promoted += 1;
        } else {
            return false;
        }
        for (i, job) in jobs.iter().enumerate() {
            ring.entries[ring.slot(i)] = job.task;
        }
        !batch
    }
}
