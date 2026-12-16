//! Local zone accounting. Only cold registration, an epoch change and thread
//! exit publish CPU data. A present holds back the last frame for workers.
#![forbid(unsafe_code)]

use super::Location;
use std::cell::RefCell;
use std::collections::{BTreeMap, HashMap};
use std::fmt::Write as _;
use std::path::PathBuf;
use std::sync::atomic::{
    AtomicU8, AtomicU64,
    Ordering::{Acquire, Relaxed, Release},
};
use std::sync::mpsc::{self, TrySendError};
use std::sync::{Arc, LazyLock, Mutex, Once};
use std::time::{Duration, Instant};

const MAX_STATIC_ZONES: usize = 4096;
const MAX_DYNAMIC_ZONES: usize = 2048;
const LOCAL_NAMES: usize = 512;
const OTHER_STATIC: u32 = 0;
const OTHER_DYNAMIC: u32 = 1;
const SLOTS: usize = MAX_STATIC_ZONES + MAX_DYNAMIC_ZONES + 2;
const REPORT_INTERVAL: Duration = Duration::from_secs(5);
const EXIT_BUDGET: Duration = Duration::from_millis(250);

#[derive(Debug, PartialEq)]
enum Mode {
    Off,
    SummaryOnly,
    File(PathBuf),
}

fn parse_zone_trace(raw: Option<&str>) -> Mode {
    let value = raw.unwrap_or_default().trim();
    let value = value
        .strip_prefix('"')
        .and_then(|s| s.strip_suffix('"'))
        .unwrap_or(value)
        .trim();
    if ["", "0", "no", "false", "off"]
        .iter()
        .any(|w| value.eq_ignore_ascii_case(w))
    {
        Mode::Off
    } else if super::on_word(value) {
        Mode::SummaryOnly
    } else {
        Mode::File(value.into())
    }
}

// These are only hints/counters. All shared data is published by mutexes.
static STATE: AtomicU8 = AtomicU8::new(UNINIT);
const UNINIT: u8 = 0;
const OFF: u8 = 1;
const ACTIVE: u8 = 2;
const STOPPED: u8 = 3;
static FRAME_EPOCH: AtomicU64 = AtomicU64::new(1);
static DROPPED_FRAMES: AtomicU64 = AtomicU64::new(0);
static NEXT_TID: AtomicU64 = AtomicU64::new(1);
enum RunState {
    Active(Box<Run>),
    Closing(mpsc::Receiver<()>),
}

static RUN: Mutex<Option<RunState>> = Mutex::new(None);
static REGISTRY: LazyLock<Mutex<Registry>> = LazyLock::new(|| Mutex::new(Registry::new()));

#[inline(always)]
pub(super) fn is_enabled() -> bool {
    match STATE.load(Relaxed) {
        UNINIT => init() == ACTIVE,
        state => state == ACTIVE,
    }
}

#[inline(always)]
pub(super) fn card_zones_latched() -> bool {
    let state = match STATE.load(Relaxed) {
        UNINIT => init(),
        state => state,
    };
    matches!(state, ACTIVE | STOPPED)
}

#[cold]
fn init() -> u8 {
    static INIT: Once = Once::new();
    INIT.call_once(|| {
        let mode = parse_zone_trace(std::env::var("LARP_ZONE_TRACE").ok().as_deref());
        if mode != Mode::Off
            && let Some(output) = Output::start(mode)
        {
            *RUN.lock().unwrap_or_else(|e| e.into_inner()) =
                Some(RunState::Active(Box::new(Run::new(output))));
            STATE.store(ACTIVE, Relaxed);
        } else {
            STATE.store(OFF, Relaxed);
        }
    });
    STATE.load(Relaxed)
}

#[derive(Clone, PartialEq, Eq, PartialOrd, Ord)]
struct Site {
    name: Arc<str>,
    file: &'static str,
    line: u32,
}

impl Site {
    fn named(name: &str) -> Self {
        Self {
            name: name.into(),
            file: "",
            line: 0,
        }
    }
}

struct Registry {
    sites: Vec<Site>,
    names: HashMap<Arc<str>, u32>,
    threads: Vec<Arc<ThreadSlot>>,
    queues: Vec<Arc<Queue>>,
    plots: BTreeMap<&'static str, f64>,
}

impl Registry {
    fn new() -> Self {
        Self {
            sites: vec![
                Site::named("(other static zones)"),
                Site::named("(other named zones)"),
            ],
            names: HashMap::new(),
            threads: Vec::new(),
            queues: Vec::new(),
            plots: BTreeMap::new(),
        }
    }

    fn register(&mut self, loc: &Location) -> u32 {
        // Recheck under the mutex: two threads can reach a new site together.
        let id = loc.id.load(Relaxed);
        if id != 0 {
            return id - 1;
        }
        let index = if self.sites.len() - self.names.len() - 2 < MAX_STATIC_ZONES {
            let index = self.sites.len() as u32;
            self.sites.push(Site {
                name: loc.name.into(),
                file: loc.file,
                line: loc.line,
            });
            index
        } else {
            OTHER_STATIC
        };
        // Release pairs with at's Acquire; the ID is stable for the whole run.
        loc.id.store(index + 1, Release);
        index
    }

    fn intern(&mut self, name: &str) -> u32 {
        if let Some(&id) = self.names.get(name) {
            return id;
        }
        if self.names.len() == MAX_DYNAMIC_ZONES {
            return OTHER_DYNAMIC;
        }
        let id = self.sites.len() as u32;
        let site = Site::named(name);
        self.names.insert(site.name.clone(), id);
        self.sites.push(site);
        id
    }
}

#[derive(Clone, Copy, Default, Debug, PartialEq)]
struct ZoneAcc {
    calls: u64,
    total_ns: u64,
    self_ns: u64,
    max_ns: u64,
}

impl ZoneAcc {
    fn add(&mut self, elapsed: u64, child_ns: u64) {
        self.merge(Self {
            calls: 1,
            total_ns: elapsed,
            self_ns: elapsed.saturating_sub(child_ns),
            max_ns: elapsed,
        });
    }

    fn merge(&mut self, other: Self) {
        self.calls = self.calls.saturating_add(other.calls);
        self.total_ns = self.total_ns.saturating_add(other.total_ns);
        self.self_ns = self.self_ns.saturating_add(other.self_ns);
        self.max_ns = self.max_ns.max(other.max_ns);
    }
}

struct OpenFrame {
    zone_id: u32,
    start: Instant,
    child_ns: u64,
}

struct Delta {
    epoch: u64,
    id: u32,
    acc: ZoneAcc,
}

struct Inbox {
    name: Arc<str>,
    deltas: Vec<Delta>,
    exited: bool,
}

struct ThreadSlot {
    tid: u64,
    inbox: Mutex<Inbox>,
}

struct TlsRecorder {
    slot: Arc<ThreadSlot>,
    stack: Vec<OpenFrame>,
    cur: Vec<ZoneAcc>,
    touched: Vec<u32>,
    names: HashMap<String, u32>,
    local_epoch: u64,
    named: bool,
}

thread_local! {
    static TLS: RefCell<Option<TlsRecorder>> = const { RefCell::new(None) };
}

impl TlsRecorder {
    fn new() -> Self {
        let thread = std::thread::current();
        let name = thread.name().map(Arc::from).unwrap_or_else(|| {
            let id = format!("{:?}", thread.id());
            format!(
                "thread-{}",
                id.trim_start_matches("ThreadId(").trim_end_matches(')')
            )
            .into()
        });
        let slot = Arc::new(ThreadSlot {
            tid: NEXT_TID.fetch_add(1, Relaxed),
            inbox: Mutex::new(Inbox {
                name,
                deltas: Vec::new(),
                exited: false,
            }),
        });
        REGISTRY
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .threads
            .push(slot.clone());
        Self {
            slot,
            stack: Vec::with_capacity(64),
            cur: vec![ZoneAcc::default(); SLOTS],
            touched: Vec::with_capacity(SLOTS),
            names: HashMap::new(),
            local_epoch: FRAME_EPOCH.load(Relaxed),
            named: thread.name().is_some(),
        }
    }

    fn name_id(&mut self, name: &str) -> u32 {
        if let Some(&id) = self.names.get(name) {
            return id;
        }
        let id = REGISTRY
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .intern(name);
        if self.names.len() < LOCAL_NAMES {
            self.names.insert(name.to_owned(), id);
        }
        id
    }

    fn push(&mut self, zone_id: u32) -> Guard {
        self.stack.push(OpenFrame {
            zone_id,
            start: Instant::now(),
            child_ns: 0,
        });
        Guard(std::marker::PhantomData)
    }

    fn pop(&mut self, now: Instant, epoch: u64) {
        let Some(open) = self.stack.pop() else { return };
        let elapsed = now
            .saturating_duration_since(open.start)
            .as_nanos()
            .min(u64::MAX as u128) as u64;
        if let Some(parent) = self.stack.last_mut() {
            parent.child_ns = parent.child_ns.saturating_add(elapsed);
        }
        // Charge whole spans to the epoch in which they finish.
        if self.local_epoch != epoch {
            self.publish(false);
            self.local_epoch = epoch;
        }
        let acc = &mut self.cur[open.zone_id as usize];
        if acc.calls == 0 {
            self.touched.push(open.zone_id);
        }
        acc.add(elapsed, open.child_ns);
    }

    fn drain(&mut self, inbox: &mut Inbox) {
        inbox.deltas.extend(self.touched.drain(..).map(|id| Delta {
            epoch: self.local_epoch,
            id,
            acc: std::mem::take(&mut self.cur[id as usize]),
        }));
    }

    fn publish(&mut self, exited: bool) {
        if !exited && self.touched.is_empty() {
            return;
        }
        let slot = self.slot.clone();
        let mut inbox = slot.inbox.lock().unwrap_or_else(|e| e.into_inner());
        self.drain(&mut inbox);
        inbox.exited = exited;
    }
}

impl Drop for TlsRecorder {
    fn drop(&mut self) {
        self.publish(true);
    }
}

// Keep guards on the owning thread. TLS teardown and callbacks that re-enter
// instrumentation while it is borrowed must never panic.
pub(super) struct Guard(std::marker::PhantomData<std::rc::Rc<()>>);

impl Drop for Guard {
    #[inline(never)]
    fn drop(&mut self) {
        let now = Instant::now();
        let _ = TLS.try_with(|cell| {
            if let Ok(mut tls) = cell.try_borrow_mut()
                && let Some(tls) = tls.as_mut()
            {
                tls.pop(now, FRAME_EPOCH.load(Relaxed));
            }
        });
    }
}

#[inline]
fn local<T>(f: impl FnOnce(&mut TlsRecorder) -> T) -> Option<T> {
    TLS.try_with(|cell| {
        let mut tls = cell.try_borrow_mut().ok()?;
        Some(f(tls.get_or_insert_with(TlsRecorder::new)))
    })
    .ok()
    .flatten()
}

// Keep registration, TLS access and stack growth out of disabled call sites.
#[inline(never)]
pub(super) fn at(loc: &'static Location) -> Option<Guard> {
    // Acquire pairs with register's Release. Hot sites never touch the registry.
    let id = loc.id.load(Acquire);
    let index = if id != 0 {
        id - 1
    } else {
        REGISTRY
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .register(loc)
    };
    local(|tls| tls.push(index))
}

#[inline(never)]
pub(super) fn named(name: &str) -> Option<Guard> {
    local(|tls| {
        let id = tls.name_id(name);
        tls.push(id)
    })
}

pub(super) fn thread_name(name: &str) {
    local(|tls| {
        tls.slot
            .inbox
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .name = name.into();
        tls.named = true;
    });
}

#[cfg(not(feature = "tracy"))]
pub(super) fn title_thread_name(name: &str) {
    if local(|tls| !tls.named) == Some(true) {
        thread_name(name);
    }
}

pub(super) fn plot(name: &'static str, value: f64) {
    if value.is_finite() {
        REGISTRY
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .plots
            .insert(name, value);
    }
}

// Completed queue timestamps arrive in batches on the landing thread. Keep
// their clock and nesting independent of CPU zones and the other queue.
pub(super) struct Gpu {
    queue: Arc<Queue>,
    tick_ns: f64,
}

struct Queue {
    name: Arc<str>,
    data: Mutex<QueueData>,
}

#[derive(Default)]
struct QueueData {
    stack: Vec<GpuSpan>,
    // Hold one root tree's finished spans until the root closes cleanly so a
    // nonmonotonic or overlapping sibling cannot poison finished totals.
    batch: Vec<CompletedGpuSpan>,
    batch_invalid: bool,
    finished: BTreeMap<Arc<str>, ZoneAcc>,
    rejected_gpu_spans: u64,
}

struct GpuSpan {
    name: Arc<str>,
    start_tick: i64,
    child_ticks: u64,
    last_child_end: Option<i64>,
}

struct CompletedGpuSpan {
    name: Arc<str>,
    total_ns: u64,
    child_ns: u64,
}

fn ticks_to_ns(ticks: u64, tick_ns: f64) -> u64 {
    (ticks as f64 * tick_ns).round() as u64
}

impl Gpu {
    pub(super) fn new(name: &str, tick_ns: f32) -> Self {
        let queue = Arc::new(Queue {
            name: name.into(),
            data: Mutex::default(),
        });
        REGISTRY
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .queues
            .push(queue.clone());
        Self {
            queue,
            tick_ns: tick_ns.into(),
        }
    }

    pub(super) fn begin(&self, name: &str, at: i64) {
        let mut data = self.queue.data.lock().unwrap_or_else(|e| e.into_inner());
        if !(self.tick_ns > 0.0 && self.tick_ns.is_finite()) {
            data.batch_invalid = true;
        }
        if let Some(parent) = data.stack.last()
            && (at < parent.start_tick || parent.last_child_end.is_some_and(|prev| at < prev))
        {
            data.batch_invalid = true;
        }
        let name = data
            .finished
            .get_key_value(name)
            .map_or_else(|| Arc::from(name), |(key, _)| key.clone());
        data.stack.push(GpuSpan {
            name,
            start_tick: at,
            child_ticks: 0,
            last_child_end: None,
        });
    }

    pub(super) fn end(&self, at: i64) {
        let mut data = self.queue.data.lock().unwrap_or_else(|e| e.into_inner());
        let Some(span) = data.stack.pop() else {
            data.rejected_gpu_spans = data.rejected_gpu_spans.saturating_add(1);
            return;
        };
        let tick_ok = self.tick_ns > 0.0 && self.tick_ns.is_finite();
        let (span_ok, elapsed_ticks) = if at >= span.start_tick {
            (
                span.last_child_end.is_none_or(|end| end <= at),
                at.abs_diff(span.start_tick),
            )
        } else {
            (false, 0)
        };
        let children_ok = span.child_ticks <= elapsed_ticks;
        let parent_ok = data.stack.last().is_none_or(|parent| {
            at >= parent.start_tick && parent.last_child_end.is_none_or(|prev| at >= prev)
        });
        if !(tick_ok && span_ok && children_ok && parent_ok) {
            data.batch_invalid = true;
        }
        if let Some(parent) = data.stack.last_mut() {
            parent.child_ticks = parent.child_ticks.saturating_add(elapsed_ticks);
            parent.last_child_end = Some(parent.last_child_end.map_or(at, |prev| prev.max(at)));
        }
        let (total_ns, child_ns) = if tick_ok && span_ok && children_ok {
            (
                ticks_to_ns(elapsed_ticks, self.tick_ns),
                ticks_to_ns(span.child_ticks, self.tick_ns),
            )
        } else {
            (0, 0)
        };
        data.batch.push(CompletedGpuSpan {
            name: span.name,
            total_ns,
            child_ns,
        });
        if data.stack.is_empty() {
            if data.batch_invalid {
                data.rejected_gpu_spans = data
                    .rejected_gpu_spans
                    .saturating_add(data.batch.len() as u64);
                data.batch.clear();
                data.batch_invalid = false;
            } else {
                let QueueData {
                    batch, finished, ..
                } = &mut *data;
                for completed in batch.drain(..) {
                    finished
                        .entry(completed.name)
                        .or_default()
                        .add(completed.total_ns, completed.child_ns);
                }
            }
        }
    }
}

type CpuAtoms = BTreeMap<(Site, u64), ZoneAcc>;
type GpuAtoms = BTreeMap<(Site, Arc<str>), ZoneAcc>;

#[derive(Default)]
struct Frame {
    thread_names: BTreeMap<u64, Arc<str>>,
    cpu: CpuAtoms,
    gpu: GpuAtoms,
    plots: BTreeMap<&'static str, f64>,
}

#[derive(Default)]
struct Plot {
    count: u64,
    avg: f64,
    min: f64,
    max: f64,
}

impl Plot {
    fn sample(&mut self, value: f64) {
        if self.count == 0 {
            self.min = value;
            self.max = value;
        }
        self.count += 1;
        self.min = self.min.min(value);
        self.max = self.max.max(value);
        let n = self.count as f64;
        if value.is_sign_positive() == self.avg.is_sign_positive() {
            self.avg += (value - self.avg) / n;
        } else {
            // Opposite signs could overflow the subtraction above.
            self.avg = self.avg * ((n - 1.0) / n) + value / n;
        }
    }
}

#[derive(Default)]
struct Summary {
    frames: u64,
    late_deltas: u64,
    static_overflow: u64,
    dynamic_overflow: u64,
    rejected_gpu_spans: u64,
    thread_names: BTreeMap<u64, Arc<str>>,
    cpu: CpuAtoms,
    gpu: GpuAtoms,
    plots: BTreeMap<&'static str, Plot>,
}

#[derive(Default)]
struct Capture {
    summary: Summary,
    pending: BTreeMap<u64, Frame>,
    emitted: u64,
}

impl Capture {
    fn cpu(&mut self, site: &Site, tid: u64, thread: &Arc<str>, delta: Delta) {
        let key = (site.clone(), tid);
        let summary = &mut self.summary;
        summary.thread_names.insert(tid, thread.clone());
        summary.cpu.entry(key.clone()).or_default().merge(delta.acc);
        if delta.id == OTHER_DYNAMIC {
            summary.dynamic_overflow += delta.acc.calls;
        }
        if delta.id == OTHER_STATIC {
            summary.static_overflow += delta.acc.calls;
        }
        if delta.epoch <= self.emitted {
            summary.late_deltas += 1;
        } else {
            let frame = self.pending.entry(delta.epoch).or_default();
            frame.thread_names.insert(tid, thread.clone());
            frame.cpu.entry(key).or_default().merge(delta.acc);
        }
    }

    // Lock order: RUN, REGISTRY, then one inbox or queue. Workers never
    // acquire another lock with their inbox held. The writer does the
    // last collection, so shutdown itself never waits on these locks.
    fn collect(&mut self, reg: &mut Registry, epoch: u64) {
        reg.threads.retain(|slot| {
            let mut inbox = slot.inbox.lock().unwrap_or_else(|e| e.into_inner());
            let Inbox {
                name,
                deltas,
                exited,
            } = &mut *inbox;
            let tid = slot.tid;
            self.summary.thread_names.insert(tid, name.clone());
            for delta in deltas.drain(..) {
                self.cpu(&reg.sites[delta.id as usize], tid, name, delta);
            }
            !*exited
        });
        let frame = self.pending.entry(epoch).or_default();
        reg.queues.retain(|queue| {
            let mut data = queue.data.lock().unwrap_or_else(|e| e.into_inner());
            self.summary.rejected_gpu_spans = self
                .summary
                .rejected_gpu_spans
                .saturating_add(data.rejected_gpu_spans);
            data.rejected_gpu_spans = 0;
            for (name, acc) in std::mem::take(&mut data.finished) {
                let key = (
                    Site {
                        name,
                        file: "",
                        line: 0,
                    },
                    queue.name.clone(),
                );
                self.summary.gpu.entry(key.clone()).or_default().merge(acc);
                frame.gpu.entry(key).or_default().merge(acc);
            }
            Arc::strong_count(queue) > 1
        });
        frame.plots = std::mem::take(&mut reg.plots);
        for (&name, &value) in &frame.plots {
            self.summary.plots.entry(name).or_default().sample(value);
        }
    }

    fn finish(&mut self, through: u64, output: &Output) {
        while let Some((&epoch, _)) = self.pending.first_key_value() {
            if epoch > through {
                break;
            }
            if let Some((_, frame)) = self.pending.pop_first()
                && output.file
            {
                output.frame(frame.json(epoch));
            }
        }
        self.emitted = through;
    }
}

struct Run {
    capture: Capture,
    output: Output,
    reported: Instant,
}

impl Run {
    fn new(output: Output) -> Self {
        Self {
            capture: Capture::default(),
            output,
            reported: Instant::now(),
        }
    }
}

pub(super) fn frame_mark() {
    if STATE.load(Relaxed) != ACTIVE {
        return;
    }
    let mut run = RUN.lock().unwrap_or_else(|e| e.into_inner());
    if STATE.load(Relaxed) != ACTIVE {
        return;
    }
    let Some(RunState::Active(run)) = run.as_mut() else { return };
    let epoch = FRAME_EPOCH.fetch_add(1, Relaxed);
    // Present itself can span the mark. Publish closed children now, even
    // if this is the last present on this thread.
    let _ = TLS.try_with(|cell| {
        if let Ok(mut tls) = cell.try_borrow_mut()
            && let Some(tls) = tls.as_mut()
        {
            tls.publish(false);
            tls.local_epoch = epoch + 1;
        }
    });
    let capture = &mut run.capture;
    capture.collect(
        &mut REGISTRY.lock().unwrap_or_else(|e| e.into_inner()),
        epoch,
    );
    capture.summary.frames = epoch;
    capture.finish(epoch - 1, &run.output);
    if !run.output.file && run.reported.elapsed() >= REPORT_INTERVAL {
        let _ = run.output.lines.try_send(capture.summary.json());
        run.reported = Instant::now();
    }
}

pub(super) fn flush() {
    flush_with_budget(EXIT_BUDGET);
}

fn wait_done(done: mpsc::Receiver<()>, started: Instant, budget: Duration) {
    if matches!(
        done.recv_timeout(budget.saturating_sub(started.elapsed())),
        Err(mpsc::RecvTimeoutError::Timeout)
    ) {
        // Keep unfinished shutdown retryable when the writer misses its budget.
        let mut guard = RUN.lock().unwrap_or_else(|e| e.into_inner());
        if guard.is_none() {
            *guard = Some(RunState::Closing(done));
        }
    }
}

pub(super) fn flush_with_budget(budget: Duration) {
    // Latch into STOPPED so recording stops while card_zones_on() stays true
    // until all in-flight GPU query heaps and layers have drained.
    match STATE.compare_exchange(ACTIVE, STOPPED, Relaxed, Relaxed) {
        Ok(_) | Err(STOPPED) => {}
        Err(_) => return,
    }
    let started = Instant::now();
    // An orderly hook may run on a console control thread while a present
    // is in progress. Never block on a title-owned lock.
    let state = loop {
        match RUN.try_lock() {
            Ok(mut run) => {
                let Some(state) = run.take() else { return };
                break state;
            }
            Err(std::sync::TryLockError::Poisoned(poisoned)) => {
                let Some(state) = poisoned.into_inner().take() else {
                    return;
                };
                break state;
            }
            Err(std::sync::TryLockError::WouldBlock) => {
                if started.elapsed() >= budget {
                    return;
                }
                std::thread::yield_now();
            }
        }
    };
    match state {
        RunState::Active(run) => {
            let _ = TLS.try_with(|cell| {
                if let Ok(mut tls) = cell.try_borrow_mut()
                    && let Some(tls) = tls.as_mut()
                {
                    let slot = tls.slot.clone();
                    if let Ok(mut inbox) = slot.inbox.try_lock() {
                        tls.drain(&mut inbox);
                    }
                }
            });
            let done = run.output.begin_close(run.capture);
            wait_done(done, started, budget);
        }
        RunState::Closing(done) => wait_done(done, started, budget),
    }
}

struct Output {
    file: bool,
    lines: mpsc::SyncSender<String>,
    final_capture: mpsc::SyncSender<Capture>,
    done: mpsc::Receiver<()>,
}

fn log_writer_error(err: &std::io::Error) {
    static SAID: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    if !SAID.swap(true, Relaxed) {
        eprintln!("zone trace: output failed ({err}), check LARP_ZONE_TRACE and free space (said once)");
    }
}

fn write_trace<W: std::io::Write>(
    mut sink: Option<W>,
    lines: &mpsc::Receiver<String>,
    last: &mpsc::Receiver<Capture>,
) -> std::io::Result<()> {
    let is_file = sink.is_some();
    let mut emit = |line: String| -> std::io::Result<()> {
        if let Some(file) = &mut sink {
            writeln!(file, "{line}")?;
        } else {
            eprintln!("zone trace: {line}");
        }
        Ok(())
    };
    for line in lines.iter() {
        emit(line)?;
    }
    if let Ok(mut capture) = last.recv() {
        capture.collect(
            &mut REGISTRY.lock().unwrap_or_else(|e| e.into_inner()),
            FRAME_EPOCH.load(Relaxed),
        );
        // A partial tail contributes to totals but is not a presented frame.
        if is_file {
            for (epoch, frame) in capture.pending.range(..=capture.summary.frames) {
                emit(frame.json(*epoch))?;
            }
        }
        emit(capture.summary.json())?;
    }
    if let Some(file) = &mut sink {
        file.flush()?;
    }
    Ok(())
}

impl Output {
    fn start(mode: Mode) -> Option<Self> {
        let sink = match mode {
            Mode::Off => return None,
            Mode::SummaryOnly => None,
            Mode::File(path) => match std::fs::File::create(&path) {
                Ok(file) => Some(file),
                Err(err) => {
                    static SAID: std::sync::atomic::AtomicBool =
                        std::sync::atomic::AtomicBool::new(false);
                    if !SAID.swap(true, Relaxed) {
                        eprintln!(
                            "zone trace: could not open {} ({err}), tracing disabled (said once)",
                            path.display()
                        );
                    }
                    return None;
                }
            },
        };
        Self::start_with_sink(sink)
    }

    fn start_with_sink<W: std::io::Write + Send + 'static>(sink: Option<W>) -> Option<Self> {
        let file = sink.is_some();
        let (lines, rx) = mpsc::sync_channel::<String>(256);
        // Reserve a separate slot for the summary even if all frames are backed up.
        let (final_capture, last) = mpsc::sync_channel(1);
        let (finished, done) = mpsc::sync_channel(1);
        let writer = std::thread::Builder::new().name("larp-zone-trace".into()).spawn(move || {
            if let Err(err) = write_trace(sink, &rx, &last) {
                // Move ACTIVE -> STOPPED before dropping rx so producers stop immediately
                // without hitting Disconnected or incrementing dropped_frames.
                let _ = STATE.compare_exchange(ACTIVE, STOPPED, Relaxed, Relaxed);
                log_writer_error(&err);
            }
            drop(rx);
            drop(last);
            let _ = finished.try_send(());
        });
        if let Err(err) = writer {
            eprintln!("zone trace: could not start writer ({err}), tracing disabled (said once)");
            return None;
        }
        Some(Self {
            file,
            lines,
            final_capture,
            done,
        })
    }

    fn frame(&self, line: String) {
        if let Err(TrySendError::Full(_) | TrySendError::Disconnected(_)) =
            self.lines.try_send(line)
        {
            DROPPED_FRAMES.fetch_add(1, Relaxed);
        }
    }

    fn begin_close(self, capture: Capture) -> mpsc::Receiver<()> {
        let _ = self.final_capture.try_send(capture);
        drop(self.lines);
        self.done
    }
}

fn string(out: &mut String, s: &str) {
    out.push('"');
    for c in s.chars() {
        match c {
            '"' | '\\' => {
                out.push('\\');
                out.push(c);
            }
            '\0'..='\u{1f}' => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            _ => out.push(c),
        }
    }
    out.push('"');
}

fn write_atom_tail(out: &mut String, site: &Site, a: ZoneAcc) {
    out.push_str(",\"name\":");
    string(out, &site.name);
    if !site.file.is_empty() {
        out.push_str(",\"file\":");
        string(out, site.file);
        let _ = write!(out, ",\"line\":{}", site.line);
    }
    let _ = write!(
        out,
        ",\"calls\":{},\"total_ns\":{},\"self_ns\":{},\"max_ns\":{}}}",
        a.calls, a.total_ns, a.self_ns, a.max_ns
    );
}

fn cpu_atoms(out: &mut String, values: &CpuAtoms, thread_names: &BTreeMap<u64, Arc<str>>) {
    let mut sorted: Vec<_> = values.iter().collect();
    // Stable sort preserves site and tid order for equal self times.
    sorted.sort_by_key(|(_, a)| std::cmp::Reverse(a.self_ns));
    out.push('[');
    for (i, ((site, tid), a)) in sorted.into_iter().enumerate() {
        if i != 0 {
            out.push(',');
        }
        let owner = thread_names.get(tid).map_or("", |name| &**name);
        let _ = write!(out, "{{\"tid\":{tid},\"thread\":");
        string(out, owner);
        write_atom_tail(out, site, *a);
    }
    out.push(']');
}

fn gpu_atoms(out: &mut String, values: &GpuAtoms) {
    let mut sorted: Vec<_> = values.iter().collect();
    // Stable sort preserves site/name and lane order for equal self times.
    sorted.sort_by_key(|(_, a)| std::cmp::Reverse(a.self_ns));
    out.push('[');
    for (i, ((site, owner), a)) in sorted.into_iter().enumerate() {
        if i != 0 {
            out.push(',');
        }
        out.push_str("{\"queue\":");
        string(out, owner);
        write_atom_tail(out, site, *a);
    }
    out.push(']');
}

fn breakdown(
    out: &mut String,
    cpu: &CpuAtoms,
    thread_names: &BTreeMap<u64, Arc<str>>,
    gpu: &GpuAtoms,
) {
    out.push_str(",\"cpu\":");
    cpu_atoms(out, cpu, thread_names);
    out.push_str(",\"gpu\":");
    gpu_atoms(out, gpu);
    out.push_str(",\"plots\":{");
}

impl Frame {
    fn json(&self, epoch: u64) -> String {
        let mut out = format!("{{\"kind\":\"frame\",\"frame\":{epoch}");
        breakdown(&mut out, &self.cpu, &self.thread_names, &self.gpu);
        for (i, (name, value)) in self.plots.iter().enumerate() {
            if i != 0 {
                out.push(',');
            }
            string(&mut out, name);
            let _ = write!(out, ":{value}");
        }
        out.push_str("}}");
        out
    }
}

impl Summary {
    fn json(&self) -> String {
        let mut out = format!(
            "{{\"kind\":\"summary\",\"frames\":{},\"dropped_frames\":{},\"late_deltas\":{},\"dynamic_overflow\":{},\"static_overflow\":{},\"rejected_gpu_spans\":{}",
            self.frames,
            DROPPED_FRAMES.load(Relaxed),
            self.late_deltas,
            self.dynamic_overflow,
            self.static_overflow,
            self.rejected_gpu_spans
        );
        breakdown(&mut out, &self.cpu, &self.thread_names, &self.gpu);
        for (i, (name, plot)) in self.plots.iter().enumerate() {
            if i != 0 {
                out.push(',');
            }
            string(&mut out, name);
            let _ = write!(
                out,
                ":{{\"min\":{},\"avg\":{},\"max\":{}}}",
                plot.min, plot.avg, plot.max
            );
        }
        out.push_str("}}");
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::process::Command;

    #[test]
    fn switch_words_and_quoted_paths() {
        assert_eq!(parse_zone_trace(None), Mode::Off);
        for word in ["", "0", " NO ", "falsE", " \"OFF\" ", "\"  \""] {
            assert_eq!(parse_zone_trace(Some(word)), Mode::Off);
        }
        for word in ["1", " ON ", " TrUe", "\"Yes\""] {
            assert_eq!(parse_zone_trace(Some(word)), Mode::SummaryOnly);
        }
        for (raw, file) in [
            (" \" run 1.jsonl \" ", "run 1.jsonl"),
            ("\"\"no\"\"", "\"no\""),
            ("2", "2"),
        ] {
            assert_eq!(parse_zone_trace(Some(raw)), Mode::File(file.into()));
        }
    }

    #[test]
    fn names_stay_bounded_and_keep_old_ids() {
        let mut reg = Registry::new();
        let first = reg.intern("0");
        for i in 1..MAX_DYNAMIC_ZONES {
            assert_ne!(reg.intern(&i.to_string()), OTHER_DYNAMIC);
        }
        assert_eq!(reg.intern("overflow"), OTHER_DYNAMIC);
        assert_eq!(reg.intern("0"), first);
        assert_eq!(reg.names.len(), MAX_DYNAMIC_ZONES);
    }

    #[test]
    fn missed_epoch_is_summary_only_and_overflow_counts_calls() {
        let mut capture = Capture {
            emitted: 2,
            ..Capture::default()
        };
        let mut acc = ZoneAcc::default();
        acc.add(17, 7);
        acc.add(12, 14);
        let site = Site::named("overflow");
        for epoch in [1, 3] {
            capture.cpu(
                &site,
                1,
                &"thread".into(),
                Delta {
                    epoch,
                    id: OTHER_DYNAMIC,
                    acc,
                },
            );
        }
        assert_eq!(capture.pending.keys().copied().collect::<Vec<_>>(), [3]);
        assert_eq!(capture.summary.late_deltas, 1);
        assert_eq!(capture.summary.dynamic_overflow, 4);
        assert_eq!(
            capture.summary.cpu.values().next(),
            Some(&ZoneAcc {
                calls: 4,
                total_ns: 58,
                self_ns: 20,
                max_ns: 17,
            })
        );
    }

    #[test]
    fn plots_and_control_characters() {
        let mut plot = Plot::default();
        for n in [2., 4., 9.] {
            plot.sample(n);
        }
        assert_eq!((plot.min, plot.avg, plot.max), (2., 5., 9.));
        let mut out = String::new();
        string(&mut out, "λ\"\\\r\n\0");
        assert_eq!(out, r#""λ\"\\\u000d\u000a\u0000""#);
    }

    // Only the child uses global recorder state. Keep its file on request
    // for a round trip through tools/frame-report/zone_trace.py.
    #[test]
    fn trace_round_trip() {
        if let Ok(mode) = std::env::var("ZONE_TEST_CHILD") {
            match mode.as_str() {
                "off" => {
                    assert!(!crate::connected());
                    assert_eq!(crate::card_zones_on(), cfg!(feature = "tracy"));
                    assert!(!crate::zone!("disabled").on());
                    let value = std::cell::Cell::new(0);
                    crate::plot!("unused", {
                        value.set(1);
                        1
                    });
                    assert_eq!(value.get(), 0);
                    assert!(RUN.lock().unwrap().is_none());
                }
                "summary" => {
                    drop(crate::zone!("summary sample"));
                    crate::frame_mark();
                    flush_with_budget(Duration::from_secs(5));
                }
                "flush_latch" => {
                    assert!(crate::connected());
                    assert!(crate::card_zones_on());
                    assert!(card_zones_latched());
                    drop(crate::zone!("latch sample"));
                    crate::frame_mark();
                    flush_with_budget(Duration::from_secs(5));
                    assert!(!crate::connected());
                    assert!(!is_enabled());
                    assert!(card_zones_latched());
                    assert!(crate::card_zones_on());
                }
                "invalid_path" => {
                    assert!(!crate::connected());
                    assert!(!is_enabled());
                    assert!(!card_zones_latched());
                    assert_eq!(crate::card_zones_on(), cfg!(feature = "tracy"));
                }
                "writer_error" => {
                    struct FailingSink {
                        fail_after_bytes: usize,
                        written: usize,
                        failed_tx: Option<mpsc::SyncSender<()>>,
                    }
                    impl std::io::Write for FailingSink {
                        fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
                            if self.written >= self.fail_after_bytes {
                                if let Some(tx) = self.failed_tx.take() {
                                    let _ = tx.try_send(());
                                }
                                return Err(std::io::Error::other("simulated disk full"));
                            }
                            self.written = self.written.saturating_add(buf.len());
                            Ok(buf.len())
                        }
                        fn flush(&mut self) -> std::io::Result<()> {
                            Ok(())
                        }
                    }

                    let (failed_tx, failed_rx) = mpsc::sync_channel(1);
                    let output = Output::start_with_sink(Some(FailingSink {
                        fail_after_bytes: 1,
                        written: 0,
                        failed_tx: Some(failed_tx),
                    }))
                    .unwrap();
                    *RUN.lock().unwrap() = Some(RunState::Active(Box::new(Run::new(output))));
                    STATE.store(ACTIVE, Relaxed);
                    assert!(crate::connected() && crate::card_zones_on());

                    drop(crate::zone!("before write failure"));
                    crate::frame_mark();
                    crate::frame_mark();
                    crate::frame_mark();
                    failed_rx.recv_timeout(Duration::from_secs(5)).unwrap();
                    let deadline = Instant::now() + Duration::from_secs(5);
                    while STATE.load(Relaxed) == ACTIVE && Instant::now() < deadline {
                        std::thread::yield_now();
                    }
                    assert_eq!(STATE.load(Relaxed), STOPPED);
                    assert!(!is_enabled());
                    assert!(!crate::connected());
                    assert!(card_zones_latched());
                    assert!(crate::card_zones_on());

                    let dropped_before = DROPPED_FRAMES.load(Relaxed);
                    for _ in 0..300 {
                        drop(crate::zone!("after write failure"));
                        crate::frame_mark();
                    }
                    assert_eq!(DROPPED_FRAMES.load(Relaxed), dropped_before);
                    flush_with_budget(Duration::from_secs(5));
                    assert!(!crate::connected());
                    assert!(card_zones_latched());
                }
                "stopped_card_row" => {
                    assert!(crate::connected() && crate::card_zones_on());
                    let row = crate::CardRow::new("graphics", 0, 1.0)
                        .expect("CardRow created while active");
                    row.begin("before", 10);
                    row.end(20);
                    let local = row.local.as_ref().expect("local Gpu attached");
                    {
                        let mut data = local.queue.data.lock().unwrap();
                        assert!(data.finished.contains_key("before"));
                        data.finished.clear();
                    }
                    flush_with_budget(Duration::from_secs(5));
                    assert!(!crate::recording());
                    assert!(!crate::connected());
                    assert!(card_zones_latched());
                    assert!(crate::card_zones_on());

                    row.begin("after", 30);
                    row.end(40);
                    let data = local.queue.data.lock().unwrap();
                    assert!(
                        data.finished.is_empty()
                            && data.stack.is_empty()
                            && data.batch.is_empty()
                            && data.rejected_gpu_spans == 0,
                        "existing CardRow must ignore local writes after STOPPED"
                    );
                }
                "retry_flush_after_budget" | "retry_flush_after_writer_timeout" => {
                    struct TestSink {
                        buf: Arc<Mutex<Vec<u8>>>,
                        flushed: Arc<std::sync::atomic::AtomicBool>,
                        on_first_write: Option<(mpsc::SyncSender<()>, mpsc::Receiver<()>)>,
                        exited_tx: Option<mpsc::SyncSender<()>>,
                    }
                    impl std::io::Write for TestSink {
                        fn write(&mut self, data: &[u8]) -> std::io::Result<usize> {
                            if let Some((started_tx, allow_rx)) = self.on_first_write.take() {
                                let _ = started_tx.send(());
                                let _ = allow_rx.recv();
                            }
                            self.buf.lock().unwrap().extend_from_slice(data);
                            Ok(data.len())
                        }
                        fn flush(&mut self) -> std::io::Result<()> {
                            self.flushed.store(true, Release);
                            Ok(())
                        }
                    }
                    impl Drop for TestSink {
                        fn drop(&mut self) {
                            if let Some(tx) = self.exited_tx.take() {
                                let _ = tx.try_send(());
                            }
                        }
                    }

                    let buf = Arc::new(Mutex::new(Vec::new()));
                    let flushed = Arc::new(std::sync::atomic::AtomicBool::new(false));
                    let (exited_tx, exited_rx) = mpsc::sync_channel(1);
                    let blocking = mode == "retry_flush_after_writer_timeout";
                    let (started_tx, started_rx) = mpsc::sync_channel(1);
                    let (allow_tx, allow_rx) = mpsc::sync_channel(1);
                    let output = Output::start_with_sink(Some(TestSink {
                        buf: buf.clone(),
                        flushed: flushed.clone(),
                        on_first_write: blocking.then_some((started_tx, allow_rx)),
                        exited_tx: Some(exited_tx),
                    }))
                    .unwrap();
                    *RUN.lock().unwrap() = Some(RunState::Active(Box::new(Run::new(output))));
                    STATE.store(ACTIVE, Relaxed);

                    let zone_name = if blocking {
                        drop(crate::zone!("writer timeout sample"));
                        "writer timeout sample"
                    } else {
                        drop(crate::zone!("retry flush sample"));
                        "retry flush sample"
                    };
                    crate::frame_mark();

                    if blocking {
                        flush_with_budget(Duration::from_millis(1));
                        assert_eq!(STATE.load(Relaxed), STOPPED);
                        started_rx.recv_timeout(Duration::from_secs(5)).unwrap();
                        assert!(matches!(
                            RUN.lock().unwrap().as_ref(),
                            Some(RunState::Closing(_))
                        ));
                        assert!(exited_rx.try_recv().is_err());
                        allow_tx.send(()).unwrap();
                    } else {
                        let (locked_tx, locked_rx) = mpsc::sync_channel(1);
                        let (release_tx, release_rx) = mpsc::sync_channel(1);
                        let holder = std::thread::spawn(move || {
                            let guard = RUN.lock().unwrap();
                            locked_tx.send(()).unwrap();
                            release_rx.recv().unwrap();
                            drop(guard);
                        });

                        locked_rx.recv_timeout(Duration::from_secs(5)).unwrap();
                        flush_with_budget(Duration::from_millis(1));
                        assert_eq!(STATE.load(Relaxed), STOPPED);
                        assert!(!is_enabled());
                        assert!(!crate::connected());
                        assert!(card_zones_latched());
                        assert!(crate::card_zones_on());
                        assert!(exited_rx.try_recv().is_err());

                        release_tx.send(()).unwrap();
                        holder.join().unwrap();
                        assert!(matches!(
                            RUN.lock().unwrap().as_ref(),
                            Some(RunState::Active(_))
                        ));
                    }

                    flush_with_budget(Duration::from_secs(5));
                    assert!(RUN.lock().unwrap().is_none());
                    assert!(exited_rx.recv_timeout(Duration::from_secs(5)).is_ok());
                    assert!(flushed.load(Acquire));

                    let text = String::from_utf8(buf.lock().unwrap().clone()).unwrap();
                    let lines: Vec<_> = text.lines().collect();
                    assert_eq!(lines.len(), 2, "unexpected lines: {text:?}");
                    assert!(lines[0].starts_with(r#"{"kind":"frame","frame":1,"#));
                    assert!(lines[1].starts_with(r#"{"kind":"summary","frames":1,"#));
                    assert!(lines[1].contains(zone_name));

                    flush_with_budget(Duration::from_secs(5));
                    assert!(card_zones_latched());
                }
                "file" => record_sample(),
                _ => panic!("unexpected child mode"),
            }
            return;
        }
        let child = |mode: &str, value: &std::ffi::OsStr| {
            let result = Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "recorder::tests::trace_round_trip",
                    "--nocapture",
                ])
                .env("ZONE_TEST_CHILD", mode)
                .env("LARP_ZONE_TRACE", value)
                .env("LARP_TRACY_FINE", " YeS ")
                .output()
                .unwrap();
            assert!(
                result.status.success()
                    && String::from_utf8_lossy(&result.stdout).contains("1 passed"),
                "child failed: {result:?}"
            );
            result.stderr
        };
        child("off", " 0 ".as_ref());
        child("flush_latch", "yes".as_ref());
        let missing_parent = std::env::temp_dir()
            .join(format!("larp-zone-missing-{}", std::process::id()))
            .join("trace.jsonl");
        child("invalid_path", missing_parent.as_os_str());
        child("writer_error", " 0 ".as_ref());
        child("stopped_card_row", "yes".as_ref());
        child("retry_flush_after_budget", " 0 ".as_ref());
        child("retry_flush_after_writer_timeout", " 0 ".as_ref());
        let stderr = child("summary", "yes".as_ref());
        assert!(String::from_utf8_lossy(&stderr).contains("summary sample"));
        let keep = std::env::var_os("ZONE_TEST_OUTPUT");
        let file = keep.as_ref().map(PathBuf::from).unwrap_or_else(|| {
            std::env::temp_dir().join(format!("larp-zone-test-{}.jsonl", std::process::id()))
        });
        child("file", file.as_os_str());
        let data = std::fs::read_to_string(&file).unwrap();
        if keep.is_none() {
            std::fs::remove_file(file).unwrap();
        }
        assert!(!data.contains('\r'));
        let lines: Vec<_> = data.lines().collect();
        assert_eq!(lines.len(), 3);
        assert!(lines[0].starts_with(r#"{"kind":"frame","frame":1,"#));
        assert!(lines[0].contains("worker") && lines[0].contains("draws"));
        assert_eq!(lines[0].matches(r#""thread":"title: records lists""#).count(), 2);
        assert!(!lines[0].contains("tail"));
        assert!(lines[1].starts_with(r#"{"kind":"frame","frame":2,"#));
        assert!(lines[2].starts_with(r#"{"kind":"summary","frames":2,"#));
        assert!(lines[2].contains("tail") && lines[2].contains("late worker"));
        assert!(lines[2].contains(r#""late_deltas":1"#));
        assert!(lines[2].contains(r#""rejected_gpu_spans":0"#));
    }

    fn record_sample() {
        assert!(crate::card_zones_on() && crate::connected() && crate::fine());
        crate::thread_name("main");
        let (ready, wait) = mpsc::channel();
        let (resume, go) = mpsc::channel();
        let worker = std::thread::spawn(move || {
            crate::thread_name("late worker");
            drop(crate::Zone::named("late"));
            ready.send(()).unwrap();
            go.recv_timeout(Duration::from_secs(30)).unwrap();
        });
        wait.recv_timeout(Duration::from_secs(30)).unwrap();
        std::thread::spawn(|| {
            crate::thread_name("worker");
            let _zone = crate::zone!("job");
        })
        .join()
        .unwrap();
        for _ in 0..2 {
            std::thread::spawn(|| {
                crate::thread_name("title: records lists");
                let _zone = crate::zone!("record");
            })
            .join()
            .unwrap();
        }

        // Supply clock readings to the real CPU stack for an exact 30/20 ns split.
        local(|tls| {
            let outer = tls.name_id("outer");
            let inner = tls.name_id("inner");
            let start = Instant::now();
            let epoch = tls.local_epoch;
            for (zone_id, offset) in [(outer, 0), (inner, 5)] {
                tls.stack.push(OpenFrame {
                    zone_id,
                    start: start + Duration::from_nanos(offset),
                    child_ns: 0,
                });
            }
            tls.pop(start + Duration::from_nanos(15), epoch);
            tls.pop(start + Duration::from_nanos(30), epoch);
            assert_eq!(
                tls.cur[outer as usize],
                ZoneAcc {
                    calls: 1,
                    total_ns: 30,
                    self_ns: 20,
                    max_ns: 30
                }
            );
            assert_eq!(tls.cur[inner as usize].self_ns, 10);
        })
        .unwrap();
        let gpu = crate::CardRow::new("graphics", 0, 2.5).unwrap();
        gpu.begin("phase", 10);
        gpu.begin("draw", 12);
        gpu.end(16);
        gpu.end(22);
        drop(crate::zone_fine!("fine"));
        drop(crate::Zone::named("quoted \"λ\"\r\n"));
        crate::plot!("draws", 4);
        crate::plot!("frame ms", 36.0);
        crate::frame_mark();
        {
            let run = RUN.lock().unwrap();
            let Some(RunState::Active(run)) = run.as_ref() else {
                panic!("expected active run");
            };
            let capture = &run.capture;
            assert_eq!(capture.emitted, 0);
            let phase = capture.pending[&1]
                .gpu
                .iter()
                .find(|((s, _), _)| &*s.name == "phase")
                .unwrap()
                .1;
            assert_eq!((phase.total_ns, phase.self_ns), (30, 20));
        }
        assert_eq!(REGISTRY.lock().unwrap().threads.len(), 2);
        crate::plot!("frame ms", 24.0);
        crate::frame_mark();
        let emitted = match RUN.lock().unwrap().as_ref() {
            Some(RunState::Active(run)) => run.capture.emitted,
            _ => panic!("expected active run"),
        };
        assert_eq!(emitted, 1);
        resume.send(()).unwrap();
        worker.join().unwrap();
        drop(crate::zone!("tail"));
        flush_with_budget(Duration::from_secs(5));
        crate::flush();
        assert!(!is_enabled());
        assert!(card_zones_latched());

        // With the consumer stalled the pending line must remain intact.
        let (lines, rx) = mpsc::sync_channel(1);
        let output = Output {
            lines,
            file: true,
            final_capture: mpsc::sync_channel(1).0,
            done: mpsc::sync_channel(1).1,
        };
        output.frame("first".into());
        output.frame("second".into());
        assert_eq!(DROPPED_FRAMES.load(Relaxed), 1);
        assert_eq!(rx.try_recv().unwrap(), "first");
    }

    #[test]
    fn gpu_span_validation_accepts_adjacent_and_rejects_corrupt_batches() {
        let mut reg = Registry::new();
        let make_queue = |reg: &mut Registry, name: &str, tick_ns: f32| {
            let queue = Arc::new(Queue {
                name: name.into(),
                data: Mutex::default(),
            });
            reg.queues.push(queue.clone());
            Gpu {
                queue,
                tick_ns: tick_ns.into(),
            }
        };

        let valid = make_queue(&mut reg, "valid", 2.0);
        valid.begin("root", 10);
        valid.begin("first", 10);
        valid.end(20);
        valid.begin("second", 20);
        valid.end(30);
        valid.end(30);
        {
            let data = valid.queue.data.lock().unwrap();
            assert_eq!(
                data.finished["root"],
                ZoneAcc {
                    calls: 1,
                    total_ns: 40,
                    self_ns: 0,
                    max_ns: 40
                }
            );
            assert_eq!(
                data.finished["first"],
                ZoneAcc {
                    calls: 1,
                    total_ns: 20,
                    self_ns: 20,
                    max_ns: 20
                }
            );
            assert_eq!(
                data.finished["second"],
                ZoneAcc {
                    calls: 1,
                    total_ns: 20,
                    self_ns: 20,
                    max_ns: 20
                }
            );
            assert_eq!(data.rejected_gpu_spans, 0);
        }

        let reversed = make_queue(&mut reg, "reversed", 2.0);
        reversed.begin("rev", 20);
        reversed.end(10);
        {
            let data = reversed.queue.data.lock().unwrap();
            assert!(data.finished.is_empty());
            assert_eq!(data.rejected_gpu_spans, 1);
        }

        let overlapping = make_queue(&mut reg, "overlapping", 2.0);
        overlapping.begin("root", 10);
        overlapping.begin("c1", 10);
        overlapping.end(20);
        overlapping.begin("c2", 15);
        overlapping.end(25);
        overlapping.end(25);
        {
            let data = overlapping.queue.data.lock().unwrap();
            assert!(data.finished.is_empty());
            assert_eq!(data.rejected_gpu_spans, 3);
        }

        let child_past_parent = make_queue(&mut reg, "past_parent", 2.0);
        child_past_parent.begin("root", 10);
        child_past_parent.begin("child", 12);
        child_past_parent.end(25);
        child_past_parent.end(20);
        {
            let data = child_past_parent.queue.data.lock().unwrap();
            assert!(data.finished.is_empty());
            assert_eq!(data.rejected_gpu_spans, 2);
        }

        let bad_tick = make_queue(&mut reg, "bad_tick", 0.0);
        bad_tick.begin("root", 10);
        bad_tick.end(20);
        {
            let data = bad_tick.queue.data.lock().unwrap();
            assert!(data.finished.is_empty());
            assert_eq!(data.rejected_gpu_spans, 1);
        }

        let mut capture = Capture::default();
        capture.collect(&mut reg, 1);
        assert_eq!(capture.summary.rejected_gpu_spans, 7);
        assert!(capture.summary.json().contains(r#""rejected_gpu_spans":7"#));
    }

    #[test]
    fn same_name_threads_keep_distinct_tids_and_renames_stay_unified() {
        let mut reg = Registry::new();
        let site = Site::named("record");
        let mut capture = Capture::default();
        capture.cpu(&site, 10, &"title: records lists".into(), Delta {
            epoch: 1,
            id: OTHER_DYNAMIC,
            acc: ZoneAcc { calls: 1, total_ns: 100, self_ns: 100, max_ns: 100 },
        });
        capture.cpu(&site, 11, &"title: records lists".into(), Delta {
            epoch: 1,
            id: OTHER_DYNAMIC,
            acc: ZoneAcc { calls: 2, total_ns: 200, self_ns: 200, max_ns: 120 },
        });
        capture.cpu(&site, 10, &"renamed worker".into(), Delta {
            epoch: 2,
            id: OTHER_DYNAMIC,
            acc: ZoneAcc { calls: 1, total_ns: 50, self_ns: 50, max_ns: 50 },
        });
        let _ = &mut reg;
        assert_eq!(capture.summary.cpu.len(), 2);
        assert_eq!(capture.summary.cpu[&(site.clone(), 10)].calls, 2);
        assert_eq!(capture.summary.cpu[&(site.clone(), 11)].calls, 2);
        let json = capture.summary.json();
        assert!(json.contains(r#""tid":10,"thread":"renamed worker""#));
        assert!(json.contains(r#""tid":11,"thread":"title: records lists""#));
        let frame1 = capture.pending[&1].json(1);
        assert!(frame1.contains(r#""tid":10,"thread":"title: records lists""#));
        assert!(frame1.contains(r#""tid":11,"thread":"title: records lists""#));
    }
}
