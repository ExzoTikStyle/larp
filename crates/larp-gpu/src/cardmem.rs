//! The card's memory as one budget for the whole layer: what the system
//! allows, what the layer aims to stay under, and what each pool may be
//! asked to give up for it.
//!
//! The system accounts a budget of the card's own memory to the process and
//! does not refuse what goes past it: it moves the excess to the PC's
//! memory, the card then reads it from there, and frames take seconds until
//! the device is removed (two release runs on a card with a budget of
//! 7.1 GB, as a Series S: 11.8 and 13.6 GB in use at the removal). Nothing
//! of the title's sizes itself by the host's card (its budgets are constants
//! by console), so the bound is the layer's to keep. `crate::hostmem` is
//! the account of what each pool holds; this module is what is done with it.
//!
//! **The figures.** The system's budget and use ([`figures`]) are asked once
//! a frame and held: every reader in a frame goes by the same figures, and
//! a copy made on a title thread costs no call into the system. The launch
//! may name a lower budget (`larp run --card-budget`, [`ask`]): for a
//! card other programs share, and for a run on a large card that is to
//! behave as a small one.
//!
//! **The target** is the budget less a margin ([`Figures::target`]): the
//! system's budget moves by hundreds of MB while a title runs, and what no
//! pool names (the runtime's and the driver's own) grows with it. The layer
//! aims to keep the use at or under the target.
//!
//! **The classes.** A pool is of one class ([`Class`]), which says what is
//! done with it when the use nears the target, in this order:
//! - a cache is dropped (the kept mip textures, `crate::mips` `Store::trim`;
//!   free space of the layer's heaps);
//! - what can be placed in the PC's memory instead is placed there
//!   ([`reserve_committed_card_copy`], asked when a copy is made);
//! - the title's own demand is left to the title, which bounds it by its
//!   stream budget: that budget stepped down while the world ran had the
//!   title retry refused loads tens of thousands of times a frame and shed
//!   slowly, so nothing here moves it; the player can ask for coarser
//!   streamed textures (the texture detail, [`ask_texture_drop`]), and the
//!   streaming pressure ([`Pressure`]) thins far textures first while the
//!   pool refuses or the card is past its target, which the title then
//!   streams by its own level choice;
//! - the rest is required and is never refused.
//!
//! What was given up is counted in every build and said with the account's
//! line ([`line`]).

use std::sync::Mutex;
use std::sync::atomic::{
    AtomicU64,
    Ordering::{AcqRel, Acquire, Relaxed},
};
use std::time::{Duration, Instant};

use crate::hostmem::Pool;

/// What may be done with a pool's memory when the use nears the target
/// (module comment), in the order it is done.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(usize)]
pub(crate) enum Class {
    /// Held to save work, made again from what the title or the layer still
    /// has: dropped first.
    Cache = 0,
    /// On the card for speed, with a variant in the PC's memory.
    Placeable,
    /// What the title streams, bounded by its own stream budget.
    TitleDemand,
    /// What the title's frame cannot do without.
    Required,
}

/// Every class, in [`Class`]'s order, with its name in the line.
pub(crate) const CLASSES: [(Class, &str); 4] = [
    (Class::Cache, "cache"),
    (Class::Placeable, "placeable"),
    (Class::TitleDemand, "the title's streaming"),
    (Class::Required, "required"),
];

/// The class of `pool`'s memory on the card. The streamed textures are two
/// classes in one pool: the kept ones are a cache, counted apart by the
/// caller (`crate::mips::kept_bytes`).
pub(crate) fn class(pool: Pool) -> Class {
    match pool {
        Pool::Streamed | Pool::Geometry => Class::TitleDemand,
        Pool::Copies | Pool::Bind => Class::Placeable,
        Pool::Textures
        | Pool::FedHeap
        | Pool::RayTracing
        | Pool::FrameGen
        | Pool::Sharpen
        | Pool::RayReconstruction
        | Pool::Upload
        | Pool::ReadBack
        | Pool::Diagnostics
        | Pool::AliasPool => Class::Required,
    }
}

/// The budget the launch asked for, in bytes; 0: the system's.
static ASKED: AtomicU64 = AtomicU64::new(0);

/// The launch names a budget of the card's memory (`larp run
/// --card-budget`), in bytes: it takes the place of the system's where it
/// is lower. Call before the title runs.
pub fn ask(budget: Option<u64>) {
    ASKED.store(budget.unwrap_or(0), Relaxed);
    if let Some(b) = budget {
        tracing::info!("card memory: budget {} MB (--card-budget); the lower of it and the system's holds", b >> 20);
    }
}

/// The card's memory as the layer goes by it, in bytes.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Figures {
    /// The budget: the system's, or the launch's where that is lower.
    pub(crate) budget: u64,
    /// The system's own budget.
    pub(crate) system: u64,
    /// The card's own memory in use, by the system's count.
    pub(crate) used: u64,
}

/// One DXGI sample. Keep the local budget used by the pager separate from
/// the shared segment, which can include ordinary uploads as well as evictions.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Snapshot {
    /// The local segment, with the launch budget applied.
    pub(crate) local: Figures,
    /// DXGI's budget for system memory shared with the card, in bytes.
    pub(crate) non_local_budget: u64,
    /// Bytes in use in the same segment at this look.
    pub(crate) non_local_used: u64,
    non_local_tight: bool,
    discrete: bool,
}

impl Snapshot {
    pub(crate) fn from_video_memory(
        [system, used, non_local_budget, non_local_used]: [u64; 4],
        asked: u64,
        uma: Option<bool>,
    ) -> Self {
        let discrete = uma == Some(false);
        Self {
            local: Figures {
                budget: if asked == 0 { system } else { system.min(asked) },
                system,
                used,
            },
            non_local_budget,
            non_local_used,
            non_local_tight: is_non_local_tight(discrete, non_local_budget, non_local_used),
            discrete,
        }
    }

    /// Spill cap when `used` and optional `pending_pc` bytes push a discrete
    /// adapter's shared memory into the last 5%.
    pub(crate) fn spill_cap_with_pending(self, used: u64, pending_pc: u64) -> Option<u64> {
        let threshold = self.local.budget - self.local.budget / 4;
        let non_local_used = self.non_local_used.saturating_add(pending_pc);
        let tight = self.non_local_tight
            || is_non_local_tight(self.discrete, self.non_local_budget, non_local_used);
        (tight && self.local.budget != 0 && used >= threshold).then_some(threshold)
    }

    fn spill_cap(self, used: u64) -> Option<u64> {
        self.spill_cap_with_pending(used, 0)
    }

    fn spill_pressure(self) -> bool {
        self.spill_cap(self.local.used).is_some()
    }

    fn under_pressure(self) -> bool {
        self.local.over_target() || self.spill_pressure()
    }

    // Refusing a copy can send it to the already tight shared segment.
    // Let one request cross 75% within the normal 80% limit.
    pub(crate) fn placement_cap_with_pending(self, used_before_request: u64, pending_pc: u64) -> u64 {
        self.spill_cap_with_pending(used_before_request, pending_pc)
            .unwrap_or_else(|| self.local.budget / 10 * 8)
    }
}

fn is_non_local_tight(discrete: bool, non_local_budget: u64, non_local_used: u64) -> bool {
    // UMA may report the same RAM in both segments. Only a known
    // discrete adapter can supply a second pressure signal.
    discrete
        && non_local_budget != 0
        && non_local_used >= non_local_budget - non_local_budget / NON_LOCAL_MARGIN_DIVISOR
}

/// Treat the last 5% of the shared budget as headroom for required uploads.
const NON_LOCAL_MARGIN_DIVISOR: u64 = 20;

impl Figures {
    // A zero budget gives no pressure signal. Placement still honors the limit.
    fn over_target(self) -> bool {
        self.budget != 0 && self.used > self.target()
    }

    /// Whether local card memory use has exceeded the active budget
    /// (`budget != 0 && used > budget`).
    pub(crate) fn over_budget(&self) -> bool {
        self.budget != 0 && self.used > self.budget
    }

    /// What the layer aims to stay under: the budget less a thirty-second
    /// of it, at least [`MARGIN_LEAST`].
    pub(crate) fn target(&self) -> u64 {
        self.budget.saturating_sub((self.budget / 32).max(MARGIN_LEAST))
    }

    /// The free space the streamed textures' heaps are held at while the
    /// use is near the target (`crate::mips` `Store::trim`): what the
    /// textures of the next frames take with no heap made. A sixteenth of
    /// the budget, between [`RESERVE_LEAST`] and [`RESERVE_MOST`].
    pub(crate) fn reserve(&self) -> u64 {
        (self.budget / 16).clamp(RESERVE_LEAST, RESERVE_MOST)
    }
}

/// The least margin between the budget and the target. (A sixteenth of the
/// budget, at least 256 MB, held a 6 GB card at 4.7-4.8 GB of a budget of
/// 5226 MB that never moved, with streamed textures thinned for want of
/// room.)
const MARGIN_LEAST: u64 = 160 << 20;
/// The bounds of [`Figures::reserve`].
const RESERVE_LEAST: u64 = 256 << 20;
const RESERVE_MOST: u64 = 1 << 30;

/// How long figures are held when no frame begins (a load).
const HELD: Duration = Duration::from_millis(50);

/// The last look at the system: the frame and the time of it, what it
/// gave, and the bytes of the streamed textures' heaps then.
#[derive(Clone, Copy, Default)]
struct Look {
    frame: u64,
    at: Option<Instant>,
    figures: Option<Snapshot>,
    heaps: u64,
    placed_look: u64,
    room_look: u64,
    sample_gen: u64,
}

static LOOK: Mutex<Look> = Mutex::new(Look {
    frame: 0,
    at: None,
    figures: None,
    heaps: 0,
    placed_look: 0,
    room_look: 0,
    sample_gen: 0,
});

/// The card's room under the target at the last look, with the count of
/// looks it is from, in one word ([`room`]): the count in the high 32 bits,
/// the room in the low 32 in [`ROOM_UNIT`]s, [`NO_FIGURES`] where the system
/// reports none. One word, so a reader never pairs one look's count with
/// another look's room: two words, however ordered, let a reader take the
/// count of one look and the room of the next. Before a look: count 0, no
/// figures.
static ROOM_LOOK: AtomicU64 = AtomicU64::new(NO_FIGURES as u64);
/// The room's unit in [`ROOM_LOOK`]: the pager's own (it counts its use in
/// 64 KiB). A room is rounded down to it, never up past what the look gave.
const ROOM_UNIT: u64 = 64 << 10;
const NO_FIGURES: u32 = u32::MAX;

/// A look that gave `room` (`None`: no figures), published in `word` in one
/// store with the next count of looks (wrapping at 32 bits; a count is only
/// compared with another for change). Returns the count just published.
fn publish_room(word: &AtomicU64, room: Option<u64>) -> u64 {
    let units = room.map_or(NO_FIGURES, |r| (r / ROOM_UNIT).min(u64::from(NO_FIGURES - 1)) as u32);
    let mut count = 0;
    // Release pairs with read_room's Acquire load of the count and room.
    let _ = word.fetch_update(std::sync::atomic::Ordering::Release, Relaxed, |w| {
        count = (w >> 32).wrapping_add(1) & 0xFFFF_FFFF;
        Some(count << 32 | u64::from(units))
    });
    count
}

/// The count of looks and the room (`None`: no figures) in `word`, both of
/// one look ([`publish_room`]).
fn read_room(word: &AtomicU64) -> (u64, Option<u64>) {
    let w = word.load(std::sync::atomic::Ordering::Acquire);
    let units = w as u32;
    (w >> 32, (units != NO_FIGURES).then(|| u64::from(units) * ROOM_UNIT))
}

/// The card's room under the target as of the last look ([`ROOM_LOOK`]),
/// `None` where the system reports no figures, with the count of looks it
/// is from: without a look, for a caller under a lock of the title's, which
/// a look (this module's lock, the system's figures, the heaps' count)
/// must not be taken under (`crate::pager`'s loan). The room is the card's
/// free memory under the target past everything on it now, whoever's.
pub(crate) fn room() -> (u64, Option<u64>) {
    read_room(&ROOM_LOOK)
}

/// A look at the card that gave `room` (`None`: no figures), for tests.
#[cfg(test)]
pub(crate) fn set_room(room: Option<u64>) {
    publish_room(&ROOM_LOOK, room);
}

/// The frame's look state (sample, heap bytes, and look generations).
/// The system is asked at the first call of a frame
/// (and after [`HELD`] where none begins). `figures` is `None` when the
/// system reports none or no host is made yet (the frame line's telemetry
/// asks too, and must not make one).
fn look_state() -> Look {
    // Before the look is kept: a later caller with a host gets its own.
    let Some(host) = crate::host::host_if_initialized() else {
        return Look {
            placed_look: (PLACED_SINCE.load_acquire() >> PLACED_UNITS_BITS) & PLACED_LOOK_MASK,
            sample_gen: crate::admission::sample_gen(),
            ..Look::default()
        };
    };
    let frame = crate::frame::current();
    let mut l = LOOK.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    if l.at.is_some_and(|at| l.frame == frame && at.elapsed() < HELD) {
        return *l;
    }
    let asked = ASKED.load(Relaxed);
    // Close the old generation *before* sampling. A placement completed
    // during video_memory() may be absent from that sample. Carry its
    // charge until the next look. LOOK keeps new snapshots behind the read.
    l.placed_look = reset_placed_word(&PLACED_SINCE);
    let sample = crate::admission::begin_sample();
    let video_memory = host.video_memory();
    let sample_gen = sample.finish(video_memory.is_some());
    l.figures = video_memory.map(|v| Snapshot::from_video_memory(v, asked, host.uma_classification()));
    l.heaps = crate::texheap::bytes().map_or(0, |[heaps, _]| heaps);
    let pending_card = crate::admission::pending_bytes(crate::hostmem::Place::Card);
    l.room_look = publish_room(
        &ROOM_LOOK,
        l.figures.map(|s| s.local.target().saturating_sub(s.local.used.saturating_add(pending_card))),
    );
    l.sample_gen = sample_gen;
    (l.frame, l.at) = (frame, Some(Instant::now()));
    add(LOOKS, 1);
    if l.figures.is_some_and(|s| s.local.over_target()) {
        add(LOOKS_OVER, 1);
    }
    let reading = *l;
    drop(l);
    crate::texheap::keep_empty(spare_bytes(reading.figures, crate::texheap::empty_bytes()));
    reading
}

/// The most bytes of empty heaps the streamed textures' pools keep
/// together, however much room the card has.
pub(crate) const SPARE_MOST: u64 = 1 << 30;
/// The bytes of empty heaps the pools keep together however tight the card
/// is: the two heaps emptied last.
pub(crate) const SPARE_LEAST: u64 = 2 * crate::texheap::BLOCK;

/// The ceiling in bytes for empty heaps across the streamed texture pools:
/// half the room under the target, between [`SPARE_LEAST`] and [`SPARE_MOST`].
/// With no figures, use [`SPARE_LEAST`]. Exclude the `kept` empty heaps
/// from normal use so they do not shrink their own allowance. The other
/// half of the room is for textures to come.
///
/// With shared memory tight, the ceiling drops directly to the minimum
/// at 75% sampled local use (including kept heaps). Below that point the
/// normal allowance still applies. [`crate::texheap::keep_empty`] records
/// the ceiling on every adapter and enforces it only on Intel.
pub(crate) fn spare_bytes(figures: Option<Snapshot>, kept: u64) -> u64 {
    let room = figures.map_or(0, |s| {
        if s.spill_pressure() {
            return 0;
        }
        let f = s.local;
        f.target().saturating_sub(f.used.saturating_sub(kept))
    });
    (room / 2).clamp(SPARE_LEAST, SPARE_MOST)
}

/// Both DXGI segments from the same look, if the system reported them.
pub(crate) fn snapshot() -> Option<Snapshot> {
    look_state().figures
}

/// The card's memory as the layer goes by it this frame; `None`: the
/// system reports no figures.
pub(crate) fn figures() -> Option<Figures> {
    snapshot().map(|s| s.local)
}

/// The card's free memory under the target this frame, in bytes: what an
/// optional feature may still take. `None` where that is not known (the
/// system reports no figures, or a budget of 0): no sign of a full card,
/// which is `Some(0)`. Takes the frame's look, so not under a lock of the
/// title's, where [`room`] is the one to read.
pub(crate) fn headroom() -> Option<u64> {
    headroom_of(figures())
}

fn headroom_of(figures: Option<Figures>) -> Option<u64> {
    figures.filter(|f| f.budget != 0).map(|f| f.target().saturating_sub(f.used))
}

fn figures_with_looks() -> (Option<Snapshot>, u64, u64) {
    let l = look_state();
    (l.figures, l.placed_look, l.sample_gen)
}

/// The figures and the count published by the same look in [`room`], even
/// when the system stopped reporting a budget.
pub(crate) fn figures_with_room_look() -> (Option<Figures>, u64) {
    let l = look_state();
    (l.figures.map(|s| s.local), l.room_look)
}

/// Last available sample for logging. Calling look here could refresh the
/// budget and reset the allocation counters just to produce a report.
pub(crate) fn last_figures() -> Option<Figures> {
    LOOK.try_lock().ok()?.figures.map(|s| s.local)
}

/// The texture detail the player asked for (`larp_game` `settings.rs`
/// `Target::TextureDetail`): how many levels below the title's choice every
/// streamed texture is asked for, 0 to 2. The title's own band choice is
/// replaced whole by one that takes this many bands off its answer
/// (`apps/larp` `hooks.rs` `stream_band`); the title then drops the
/// levels through its own jobs and sets its own views. Textures loaded
/// whole with their resource have no bands and keep every level.
static TEXTURE_DROP: AtomicU64 = AtomicU64::new(0);

/// Whether the title's band choice is the layer's (`stream_band` placed).
static TEXTURE_DROP_PLACED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// The player's texture detail: `levels` below the title's choice.
pub fn ask_texture_drop(levels: u32) {
    let levels = levels.min(MOST_TEXTURE_DROP);
    if TEXTURE_DROP.swap(u64::from(levels), Relaxed) != u64::from(levels) {
        tracing::info!("card memory: streamed textures {levels} levels below the title's choice");
    }
}

/// The most levels [`ask_texture_drop`] takes: the bands are four, and the
/// coarsest stays.
const MOST_TEXTURE_DROP: u32 = 2;

/// The levels below the title's choice; read at every band the title
/// chooses.
pub fn texture_drop() -> u32 {
    TEXTURE_DROP.load(Relaxed) as u32
}

/// The levels below the title's choice for a texture the title put in
/// `band` (0 the coarsest, 3 the finest and nearest): the player's texture
/// detail, or the streaming pressure's where that asks for more
/// ([`Pressure`]). Called at every band the title chooses; the pressure is
/// stepped by the frame ([`pressure_tick`]), not here: the title chooses
/// bands only when it looks at a texture again, which may be seldom.
pub fn band_drop(band: u32) -> u32 {
    BAND_CALLS.fetch_add(1, Relaxed);
    texture_drop().max(adaptive_drop(PRESSURE_LEVEL.load(Relaxed) as u32, band))
}

/// Bands chosen since the start, for the pressure's periodic line.
static BAND_CALLS: AtomicU64 = AtomicU64::new(0);

/// The levels the streaming pressure `level` takes off a texture in `band`:
/// the farthest bands first, the nearest last, so what is in front of the
/// camera keeps its detail longest.
///
/// | level | bands 0-1 (far) | band 2 | band 3 (near) |
/// |-------|-----------------|--------|---------------|
/// | 0     | 0               | 0      | 0             |
/// | 1     | 1               | 0      | 0             |
/// | 2     | 1               | 1      | 0             |
/// | 3     | 2               | 1      | 1             |
/// | 4     | 2               | 2      | 2             |
pub(crate) fn adaptive_drop(level: u32, band: u32) -> u32 {
    let far = band <= 1;
    match level {
        0 => 0,
        1 => u32::from(far),
        2 => u32::from(band <= 2),
        3 => 1 + u32::from(far),
        _ => MOST_TEXTURE_DROP,
    }
}

/// The streaming pressure: how far the streamed textures are thinned below
/// the title's choice, by distance ([`adaptive_drop`]), so the title's
/// streamed pool and the card hold what is near and needed now.
///
/// The title's streaming is sized for a console's memory. On a small card
/// its pool fills, and the title then retries the loads refused at the
/// pool's budget without end: tens of millions of refusals a minute, each
/// under its pager's lock, the CPU spent on them and the refused models
/// (roads, faces) and their lighting left out. Thinning far textures
/// gives that room back to what is near, which the title then streams by its
/// own jobs; its own priorities and prefetch by motion stay its own.
///
/// Stepped once a frame: up one level after [`RAISE_FRAMES`] frames in a row
/// with refusals at the pool's budget, local use past the target or both
/// memory segments tight;
/// down one after a calm of [`LOWER_FRAMES`] frames (no refusals, local use
/// under its target and no combined segment pressure; the title keeps its pool
/// full as a cache, so a full pool that takes what it asks is calm), the calm
/// asked for doubling each time a lowering is undone soon after
/// ([`BOUNCE_FRAMES`]), up to [`MOST_BOUNCES`] doublings. A card with room
/// stays at level 0: nothing changes there.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Pressure {
    pub(crate) level: u32,
    /// Frames in a row under pressure, and calm.
    hot: u32,
    calm: u32,
    /// Lowerings undone soon after, which lengthen the calm asked for.
    bounces: u32,
    /// Frames since the last lowering (saturating).
    since_lower: u32,
}

/// One frame's figures for [`Pressure::step`].
#[derive(Debug, Clone, Copy)]
pub(crate) struct Sample {
    /// Hand-outs refused at the pool's budget or for room since the last step.
    pub(crate) refused: u64,
    /// Local use is past the target or both memory segments are tight.
    pub(crate) card_over: bool,
}

pub(crate) const MOST_PRESSURE: u32 = 4;
/// The most the card past its target raises the pressure to (far and middle
/// bands thinned, the nearest whole).
pub(crate) const CARD_OVER_MOST: u32 = 2;
const RAISE_FRAMES: u32 = 8;
const LOWER_FRAMES: u32 = 450;
const BOUNCE_FRAMES: u32 = 300;
const MOST_BOUNCES: u32 = 3;

impl Default for Pressure {
    fn default() -> Self {
        Self::NEW
    }
}

impl Pressure {
    /// At level 0, with no lowering behind it.
    const NEW: Pressure = Pressure { level: 0, hot: 0, calm: 0, bounces: 0, since_lower: u32::MAX };

    /// Steps by one frame's figures; the new level if it changed.
    pub(crate) fn step(&mut self, s: Sample) -> Option<u32> {
        self.since_lower = self.since_lower.saturating_add(1);
        // The card past its target raises only to CARD_OVER_MOST and holds
        // there: much of its use is no streamed texture's (the runtime's,
        // the title's targets and geometry), and thinning the near ones for
        // it would leave them blurred for good. Refusals raise to the top.
        let card_pressed = s.card_over && self.level < CARD_OVER_MOST;
        let pressed = s.refused > 0 || card_pressed;
        if pressed {
            self.calm = 0;
            self.hot += 1;
            if self.hot >= RAISE_FRAMES && self.level < MOST_PRESSURE {
                self.hot = 0;
                if self.since_lower <= BOUNCE_FRAMES {
                    self.bounces = (self.bounces + 1).min(MOST_BOUNCES);
                }
                self.level += 1;
                return Some(self.level);
            }
            return None;
        }
        self.hot = 0;
        if s.card_over && self.level <= CARD_OVER_MOST {
            // The card past its target holds what it raised to.
            self.calm = 0;
            return None;
        }
        self.calm += 1;
        if self.level > 0 && self.calm >= LOWER_FRAMES << self.bounces {
            self.calm = 0;
            self.level -= 1;
            self.since_lower = 0;
            if self.level == 0 {
                self.bounces = self.bounces.saturating_sub(1);
            }
            return Some(self.level);
        }
        None
    }
}

/// [`Pressure::level`], read at every band.
static PRESSURE_LEVEL: AtomicU64 = AtomicU64::new(0);
/// The frame the pressure was last stepped in.
static PRESSURE_FRAME: AtomicU64 = AtomicU64::new(u64::MAX);
/// The pressure and the refusal count at its last step.
static PRESSURE: Mutex<(Pressure, u64)> = Mutex::new((Pressure::NEW, 0));

/// Steps the pressure once for the title's frame `frame`; called as the
/// frame begins (`crate::frame`). A second call for the same frame does
/// nothing.
pub(crate) fn pressure_tick(frame: u64) {
    let last = PRESSURE_FRAME.load(Relaxed);
    if last == frame || PRESSURE_FRAME.compare_exchange(last, frame, Relaxed, Relaxed).is_err() {
        return;
    }
    let Some((refused_total, used, budget)) = crate::pager::pressure_sample() else { return };
    let Ok(mut g) = PRESSURE.try_lock() else { return };
    let (p, seen) = &mut *g;
    let refused = refused_total.saturating_sub(*seen);
    *seen = refused_total;
    let card_over = snapshot().is_some_and(Snapshot::under_pressure);
    if frame % 600 == 0 {
        tracing::debug!(
            level = p.level,
            pool_mb = used >> 20,
            budget_mb = budget >> 20,
            refused,
            card_over,
            bands = BAND_CALLS.load(Relaxed),
            "streaming pressure"
        );
    }
    if let Some(level) = p.step(Sample { refused, card_over }) {
        PRESSURE_LEVEL.store(u64::from(level), Relaxed);
        tracing::info!(
            level,
            pool_mb = used >> 20,
            budget_mb = budget >> 20,
            refused,
            card_over,
            "streaming pressure: far streamed textures thinned to level {level} of {MOST_PRESSURE} (0: as the title \
             chooses); the nearest keep their detail longest"
        );
    }
}

/// The streaming pressure's level now, for the menu and the panel.
pub fn pressure_level() -> u32 {
    PRESSURE_LEVEL.load(Relaxed) as u32
}

/// The title's band choice is the layer's: [`ask_texture_drop`] reaches it.
pub fn texture_drop_placed() {
    TEXTURE_DROP_PLACED.store(true, Relaxed);
}

/// The texture detail's line for the menu: empty when it takes effect.
pub fn texture_drop_status() -> String {
    if TEXTURE_DROP_PLACED.load(Relaxed) {
        String::new()
    } else {
        larp_core::i18n::text("status.texture_drop_inactive").to_owned()
    }
}

/// Whether the streamed textures' heaps may grow by `bytes`: the use, with
/// what those heaps grew by and any pre-driver committed card allocations
/// since the frame's look, stays at or under the target. With no figures, they
/// may.
pub(crate) fn may_grow(bytes: u64) -> bool {
    let l = look_state();
    let Some(snapshot) = l.figures else { return true };
    let grown = crate::texheap::bytes().map_or(0, |[heaps, _]| heaps.saturating_sub(l.heaps));
    let pending_card = crate::admission::pending_bytes(crate::hostmem::Place::Card);
    let allowed = may_grow_at(snapshot.local, grown, pending_card, bytes);
    count_growth_refusal(&COUNT, bytes, allowed);
    allowed
}

fn may_grow_at(f: Figures, grown: u64, pending_card: u64, bytes: u64) -> bool {
    f.used
        .checked_add(grown)
        .and_then(|u| u.checked_add(pending_card))
        .and_then(|u| u.checked_add(bytes))
        .is_some_and(|total| total <= f.target())
}

fn current_placed_bytes(placed: &impl PlacedWord, expected_look: u64) -> Option<u64> {
    let placed_word = placed.load_acquire();
    let live_look = (placed_word >> PLACED_UNITS_BITS) & PLACED_LOOK_MASK;
    (live_look == (expected_look & PLACED_LOOK_MASK))
        .then_some((placed_word & PLACED_UNITS_MASK).saturating_mul(PLACED_UNIT))
}

/// Reserves the 64 KiB-aligned committed footprint for `size` bytes on
/// `Place::Card` before driver creation, retrying across concurrent look
/// refreshes (`StaleLook`). Dropping without `commit()` rolls back the bytes.
pub(crate) fn reserve_committed_card(size: u64) -> Option<crate::admission::Reservation<'static>> {
    let bytes = crate::admission::committed_buffer_bytes(size)?;
    reserve_committed_card_with(crate::admission::tracker(), &PLACED_SINCE, figures_with_looks, bytes)
}

fn reserve_committed_card_with<'a, W: PlacedWord>(
    tracker: &'a crate::admission::Tracker,
    placed: &W,
    mut snapshot: impl FnMut() -> (Option<Snapshot>, u64, u64),
    bytes: u64,
) -> Option<crate::admission::Reservation<'a>> {
    for _ in 0..8 {
        let (figures, expected_look, expected_sample_gen) = snapshot();
        let Some(placed_bytes) = current_placed_bytes(placed, expected_look) else {
            continue;
        };
        match tracker.try_reserve_card(expected_sample_gen, figures, placed_bytes, bytes) {
            crate::admission::ReserveAttempt::Reserved(res) => return Some(res),
            crate::admission::ReserveAttempt::OverBudget => return None,
            crate::admission::ReserveAttempt::StaleLook => {}
        }
    }
    None
}

/// Reserves both the committed pre-driver footprint (`admission::Tracker`) and
/// the combined cold copy cap (`COPY_BYTES`) for a cold placeable copy of
/// `size` bytes, respecting pressure and pending non-local spill headroom.
pub(crate) fn reserve_committed_card_copy(
    size: u64,
) -> Option<(crate::admission::Reservation<'static>, CopyCharge<'static>)> {
    let aligned_bytes = crate::admission::committed_buffer_bytes(size)?;
    reserve_committed_card_copy_with(
        crate::admission::tracker(),
        &PLACED_SINCE,
        &COPY_BYTES,
        figures_with_looks,
        aligned_bytes,
        size,
        pressure_level(),
    )
}

fn reserve_committed_card_copy_with<'a, W: PlacedWord>(
    tracker: &'a crate::admission::Tracker,
    placed: &W,
    copies: &'a W,
    mut snapshot: impl FnMut() -> (Option<Snapshot>, u64, u64),
    aligned_bytes: u64,
    copy_bytes: u64,
    pressure: u32,
) -> Option<(crate::admission::Reservation<'a>, CopyCharge<'a, W>)> {
    if pressure >= MOST_PRESSURE {
        return None;
    }
    for _ in 0..8 {
        let (figures, expected_look, expected_sample_gen) = snapshot();
        if figures.is_some_and(|s| copies_blocked_at(s.local, pressure)) {
            return None;
        }
        let max = crate::shadow::COPIES_PLACEABLE_MOST;
        let cap = figures.map_or(max, |s| copies_placeable_cap_for(s.local, max));
        let Some(placed_bytes) = current_placed_bytes(placed, expected_look) else {
            continue;
        };
        let charge = charge_copy(copies, copy_bytes, cap)?;
        match tracker.try_reserve_card_with(
            expected_sample_gen,
            figures,
            placed_bytes,
            aligned_bytes,
            |f, used_before, pending_pc, req| fits_cold_at_used(f, used_before, pending_pc, req, pressure),
        ) {
            crate::admission::ReserveAttempt::Reserved(res) => return Some((res, charge)),
            crate::admission::ReserveAttempt::OverBudget => return None,
            crate::admission::ReserveAttempt::StaleLook => {}
        }
    }
    None
}

/// Reserves both the committed pre-driver footprint (`admission::Tracker`) and
/// the in-flight hot shader-write budget (`HOT_INFLIGHT_BYTES` + `shadow::CARDED`)
/// for a hot card copy of `size` bytes, without double-charging `PLACED_SINCE`.
pub(crate) fn reserve_committed_card_hot(
    size: u64,
) -> Option<(HotPlaceReservation<'static>, crate::admission::Reservation<'static>)> {
    let aligned_bytes = crate::admission::committed_buffer_bytes(size)?;
    reserve_committed_card_hot_with_keep(
        crate::admission::tracker(),
        &PLACED_SINCE,
        &HOT_INFLIGHT_BYTES,
        figures_with_looks,
        aligned_bytes,
        size,
        crate::shadow::hot_card_bytes_into,
    )
}

fn reserve_committed_card_hot_with_keep<'a, W: PlacedWord, H: HotInflightLock, T>(
    tracker: &'a crate::admission::Tracker,
    placed: &'a W,
    hot_inflight: &'a H,
    mut snapshot: impl FnMut() -> (Option<Snapshot>, u64, u64),
    aligned_bytes: u64,
    hot_bytes_req: u64,
    mut hot_bytes: impl FnMut(&mut Vec<T>) -> u64,
) -> Option<(HotPlaceReservation<'a, W, H>, crate::admission::Reservation<'a>)> {
    for _ in 0..8 {
        let (figures, expected_look, expected_sample_gen) = snapshot();
        let Some(placed_bytes) = current_placed_bytes(placed, expected_look) else {
            continue;
        };
        let admission_res = match tracker.try_reserve_card_with(
            expected_sample_gen,
            figures,
            placed_bytes,
            aligned_bytes,
            |f, used_before, _pending_pc, req| fits_hot_at_used(f.local, used_before, req),
        ) {
            crate::admission::ReserveAttempt::Reserved(res) => res,
            crate::admission::ReserveAttempt::OverBudget => return None,
            crate::admission::ReserveAttempt::StaleLook => continue,
        };
        let budget = figures.map_or(0, |s| s.local.budget);
        let mut guard = HotPlaceReservation {
            #[cfg(test)]
            placed,
            #[cfg(test)]
            place: None,
            #[cfg(not(test))]
            _placed: std::marker::PhantomData,
            hot_inflight,
            bytes: 0,
        };
        // Declared strictly before acquiring `hot_inflight` (and after `guard`
        // and `admission_res` are bound so `keep_alive` drops first) so any
        // `Arc<T>` upgraded inside `hot_bytes` drops strictly after BOTH
        // `CARDED` and `HOT_INFLIGHT_BYTES` unlock, even on unwind.
        let mut keep_alive: Vec<T> = Vec::new();
        let admitted = hot_inflight.lock_inflight(|inflight| {
            let Some(new_inflight) = inflight.checked_add(hot_bytes_req) else {
                return false;
            };
            let committed_hot = hot_bytes(&mut keep_alive);
            if fits_hot_cap(budget, committed_hot, new_inflight) {
                *inflight = new_inflight;
                true
            } else {
                false
            }
        });
        if admitted {
            guard.bytes = hot_bytes_req;
            return Some((guard, admission_res));
        }
        return None;
    }
    None
}

/// Minimum and maximum card-memory budget reserved for copies with recent
/// shader-write declarations so GPU-side piece comparison remains active
/// between [`Figures::target`] and `budget` while `used <= budget`.
pub(crate) const CARD_HOT_LEAST: u64 = 256 << 20;
pub(crate) const CARD_HOT_MOST: u64 = 768 << 20;

/// Scaled hot shader-write copy budget for `budget` bytes: a sixteenth of
/// `budget` clamped to [`CARD_HOT_LEAST`]..=[`CARD_HOT_MOST`], or
/// [`CARD_HOT_MOST`] when `budget == 0`.
pub(crate) fn hot_copy_cap(budget: u64) -> u64 {
    if budget == 0 {
        CARD_HOT_MOST
    } else {
        (budget / 16).clamp(CARD_HOT_LEAST, CARD_HOT_MOST)
    }
}

/// Maximum bytes of hot shader-write copies kept on the card under `f`:
/// [`hot_copy_cap`] while `used <= budget`, `0` once over budget.
pub(crate) fn hot_copy_limit_for(f: Option<Figures>) -> u64 {
    match f {
        Some(f) if f.over_budget() => 0,
        Some(f) => hot_copy_cap(f.budget),
        None => CARD_HOT_MOST,
    }
}

/// Current byte limit for hot shader-write copies kept on the card.
pub(crate) fn hot_copy_limit() -> u64 {
    hot_copy_limit_for(figures())
}

/// Whether placing new cold card-backed or mapped copies of title memory is
/// blocked by card memory pressure (`used > budget` or `pressure >= MOST_PRESSURE`).
pub(crate) fn copies_blocked_at(f: Figures, pressure: u32) -> bool {
    f.over_budget() || pressure >= MOST_PRESSURE
}

/// Dynamic ceiling for card-mirrored buffer copies (`CARD_MOST` at most,
/// scaled to a quarter of `f.target()` on smaller budgets).
pub(crate) fn copies_card_cap_for(f: Figures, max_bytes: u64) -> u64 {
    if f.budget == 0 { max_bytes } else { (f.target() / 4).min(max_bytes) }
}

/// Current dynamic ceiling for card-mirrored buffer copies.
pub(crate) fn copies_card_cap(max_bytes: u64) -> u64 {
    figures().map_or(max_bytes, |f| copies_card_cap_for(f, max_bytes))
}

/// Dynamic ceiling for mapped loose windows (`WINDOW_MAPPED_MOST` at most,
/// scaled to 30% of `f.target()` on smaller budgets so 16+ GiB cards saturate
/// at `WINDOW_MAPPED_MOST`).
pub(crate) fn copies_mapped_cap_for(f: Figures, max_bytes: u64) -> u64 {
    if f.budget == 0 { max_bytes } else { (f.target() / 10 * 3).min(max_bytes) }
}

/// Current dynamic ceiling for mapped loose windows.
pub(crate) fn copies_mapped_cap(max_bytes: u64) -> u64 {
    figures().map_or(max_bytes, |f| copies_mapped_cap_for(f, max_bytes))
}

/// Combined dynamic ceiling for placeable `Pool::Copies` allocations
/// (card-mirrored buffers plus mapped windows), 40% of `f.target()` at most.
pub(crate) fn copies_placeable_cap_for(f: Figures, max_bytes: u64) -> u64 {
    if f.budget == 0 { max_bytes } else { (f.target() / 10 * 4).min(max_bytes) }
}

/// Target bytes of placeable card/mapped copies to shed back to PC memory in
/// `Host::sweep()`, or `0` when the card is not under copy-shedding pressure.
pub(crate) fn copies_shed_target_for(f: Option<Figures>, pressure: u32) -> u64 {
    const SHED_MIN: u64 = 64 << 20;
    const SHED_MAX: u64 = 512 << 20;
    if let Some(excess) = f.filter(|f| f.budget != 0 && f.used > f.target()).map(|f| f.used - f.target()) {
        excess.clamp(SHED_MIN, SHED_MAX)
    } else if pressure >= CARD_OVER_MOST {
        SHED_MIN
    } else {
        0
    }
}

/// Current byte target for shedding cold placeable card/mapped copies.
pub(crate) fn copies_shed_target() -> u64 {
    copies_shed_target_for(figures(), pressure_level())
}

/// Whether a cold placeable copy of `bytes` may be placed in card memory under
/// `s`, `placed`, `pressure`, and `placeable_bytes`.
#[cfg(test)]
fn may_place_at(
    s: Snapshot,
    placed: u64,
    bytes: u64,
    pressure: u32,
    placeable_bytes: u64,
) -> bool {
    fits_cold_budget(s, placed, bytes, pressure)
        && placeable_bytes.saturating_add(bytes)
            <= copies_placeable_cap_for(s.local, crate::shadow::COPIES_PLACEABLE_MOST)
}

fn fits_cold_at_used(s: Snapshot, used_before: u64, pending_pc: u64, bytes: u64, pressure: u32) -> bool {
    if copies_blocked_at(s.local, pressure) {
        return false;
    }
    used_before
        .checked_add(bytes)
        .is_some_and(|total| total <= s.placement_cap_with_pending(used_before, pending_pc))
}

#[cfg(test)]
fn fits_cold_budget(s: Snapshot, placed: u64, bytes: u64, pressure: u32) -> bool {
    let Some(used_before) = s.local.used.checked_add(placed) else {
        return false;
    };
    fits_cold_at_used(s, used_before, 0, bytes, pressure)
}

fn fits_hot_at_used(f: Figures, used_before: u64, bytes: u64) -> bool {
    !f.over_budget()
        && (f.budget == 0
            || used_before
                .checked_add(bytes)
                .is_some_and(|total| total <= f.budget))
}

#[cfg(test)]
fn fits_hot_budget(f: Figures, placed: u64, bytes: u64) -> bool {
    let Some(used_before) = f.used.checked_add(placed) else {
        return false;
    };
    fits_hot_at_used(f, used_before, bytes)
}

fn fits_hot_cap(budget: u64, committed_hot: u64, new_inflight: u64) -> bool {
    committed_hot
        .checked_add(new_inflight)
        .is_some_and(|total| total <= hot_copy_cap(budget))
}

/// Whether a hot shader-write copy of `bytes` may be placed on the card under
/// `f`, `placed`, and `hot_bytes`: strictly requires `used <= budget` and
/// `used + placed + bytes <= budget` when `budget != 0`, and
/// `hot_bytes + bytes <= hot_copy_cap(f.budget)`.
#[cfg(test)]
pub(crate) fn may_place_hot_at(f: Figures, placed: u64, bytes: u64, hot_bytes: u64) -> bool {
    fits_hot_budget(f, placed, bytes) && fits_hot_cap(f.budget, hot_bytes, bytes)
}

// A single admission point for card mirrors and mapped windows. The charge
// covers allocation, publication and retirement without a handoff gap.
static COPY_BYTES: AtomicU64 = AtomicU64::new(0);

/// Live or in-progress copy bytes counted against cold placement.
pub(crate) struct CopyCharge<'a, W: PlacedWord = AtomicU64> {
    counter: &'a W,
    bytes: u64,
}

impl<W: PlacedWord> Drop for CopyCharge<'_, W> {
    fn drop(&mut self) {
        let _ = self.counter.update(|n| n.checked_sub(self.bytes));
    }
}

fn charge_copy<W: PlacedWord>(counter: &W, bytes: u64, cap: u64) -> Option<CopyCharge<'_, W>> {
    counter.update(|n| n.checked_add(bytes).filter(|&next| next <= cap)).ok()?;
    Some(CopyCharge { counter, bytes })
}

/// Hot copies bypass the dynamic cold limit but count against subsequent
/// cold admissions, just as a live card mirror does.
pub(crate) fn charge_hot_copy(bytes: u64) -> Option<CopyCharge<'static>> {
    charge_copy(&COPY_BYTES, bytes, crate::shadow::COPIES_PLACEABLE_MOST)
}

#[cfg(test)]
fn reserve_copy_with<'a, W: PlacedWord>(
    placed: &W,
    copies: &'a W,
    mut snapshot: impl FnMut() -> (Option<Snapshot>, u64),
    bytes: u64,
    pressure: u32,
) -> Option<(PlaceReservation, CopyCharge<'a, W>)> {
    if pressure >= MOST_PRESSURE {
        return None;
    }
    for _ in 0..8 {
        let (figures, look) = snapshot();
        let max = crate::shadow::COPIES_PLACEABLE_MOST;
        let cap = figures.map_or(max, |s| copies_placeable_cap_for(s.local, max));
        let charge = charge_copy(copies, bytes, cap)?;
        match try_reserve_for_look_with(
            placed,
            look,
            figures,
            bytes,
            &|s, before, req| fits_cold_budget(s, before, req, pressure),
        ) {
            ReserveAttempt::Reserved(place) => return Some((place, charge)),
            ReserveAttempt::OverBudget => return None,
            ReserveAttempt::StaleLook => continue,
        }
    }
    None
}

#[cfg(test)]
pub(crate) fn reserve_place_hot_for_test<'a>(
    placed: &'a AtomicU64,
    hot_inflight: &'a Mutex<u64>,
    budget: u64,
    used: u64,
    bytes: u64,
    hot_bytes: impl Fn() -> u64,
) -> Option<HotPlaceReservation<'a>> {
    let sample = Snapshot {
        local: Figures {
            system: budget,
            budget,
            used,
        },
        non_local_budget: 0,
        non_local_used: 0,
        non_local_tight: false,
        discrete: false,
    };
    reserve_place_hot_with(placed, hot_inflight, || (Some(sample), 0), bytes, hot_bytes)
}

#[cfg(test)]
fn reserve_place_hot_with<'a, W: PlacedWord, H: HotInflightLock>(
    placed: &'a W,
    hot_inflight: &'a H,
    snapshot: impl FnMut() -> (Option<Snapshot>, u64),
    bytes: u64,
    mut hot_bytes: impl FnMut() -> u64,
) -> Option<HotPlaceReservation<'a, W, H>> {
    reserve_place_hot_with_keep(placed, hot_inflight, snapshot, bytes, move |_: &mut Vec<()>| {
        hot_bytes()
    })
}

#[cfg(test)]
fn reserve_place_hot_with_keep<'a, W: PlacedWord, H: HotInflightLock, T>(
    placed: &'a W,
    hot_inflight: &'a H,
    mut snapshot: impl FnMut() -> (Option<Snapshot>, u64),
    bytes: u64,
    mut hot_bytes: impl FnMut(&mut Vec<T>) -> u64,
) -> Option<HotPlaceReservation<'a, W, H>> {
    for _ in 0..8 {
        let (figures, expected_look) = snapshot();
        let place = match try_reserve_for_look_with(
            placed,
            expected_look,
            figures,
            bytes,
            &|s, placed_before, req| fits_hot_budget(s.local, placed_before, req),
        ) {
            ReserveAttempt::Reserved(place) => place,
            ReserveAttempt::OverBudget => return None,
            ReserveAttempt::StaleLook => continue,
        };
        let budget = figures.map_or(0, |s| s.local.budget);
        let mut guard = HotPlaceReservation {
            placed,
            place: Some(place),
            hot_inflight,
            bytes: 0,
        };
        // Declared strictly before acquiring `hot_inflight` (and after `guard` so
        // `keep_alive` drops first) so any `Arc<T>` upgraded inside `hot_bytes`
        // drops strictly after BOTH `CARDED` and `HOT_INFLIGHT_BYTES` unlock, even on unwind.
        let mut keep_alive: Vec<T> = Vec::new();
        // Serialize hot-cap admission against concurrent hot reservations,
        // commits, and rollbacks under `hot_inflight` (leaf lock order:
        // `HOT_INFLIGHT_BYTES` -> `CARDED`, never nested with `LOOK`,
        // `BUFFERS`, or `PLACED_SINCE`'s CAS loop, and never held across
        // D3D12 allocation or last-owner `Arc<Shadow>` COM `Release`). Reading
        // `hot_bytes` while holding `hot_inflight` prevents an ABA overshoot
        // where a concurrent caller reserves, registers in `CARDED`, and
        // commits back to zero in-flight between sampling and reserving.
        let admitted = hot_inflight.lock_inflight(|inflight| {
            let Some(new_inflight) = inflight.checked_add(bytes) else {
                return false;
            };
            let committed_hot = hot_bytes(&mut keep_alive);
            if fits_hot_cap(budget, committed_hot, new_inflight) {
                *inflight = new_inflight;
                true
            } else {
                false
            }
        });
        if admitted {
            guard.bytes = bytes;
            return Some(guard);
        }
        // Hot cap refused: dropping `guard` refunds `placed` before returning.
        return None;
    }
    None
}

#[cfg(test)]
enum ReserveAttempt {
    Reserved(PlaceReservation),
    OverBudget,
    StaleLook,
}

#[cfg(test)]
fn try_reserve_for_look_with(
    placed: &impl PlacedWord,
    expected_look: u64,
    figures: Option<Snapshot>,
    bytes: u64,
    allow: &impl Fn(Snapshot, u64, u64) -> bool,
) -> ReserveAttempt {
    let expected_look = expected_look & PLACED_LOOK_MASK;
    let units = bytes.div_ceil(PLACED_UNIT);
    if units > PLACED_UNITS_MASK {
        return ReserveAttempt::OverBudget;
    }
    let mut saw_stale = false;
    let updated = placed.update(|cur| {
        let look = (cur >> PLACED_UNITS_BITS) & PLACED_LOOK_MASK;
        if look != expected_look {
            saw_stale = true;
            return None;
        }
        saw_stale = false;
        let cur_units = cur & PLACED_UNITS_MASK;
        let Some(new_units) = cur_units
            .checked_add(units)
            .filter(|&u| u <= PLACED_UNITS_MASK)
        else {
            return None;
        };
        let placed_before = cur_units.saturating_mul(PLACED_UNIT);
        let req_bytes = units.saturating_mul(PLACED_UNIT);
        // Even a look without figures can be followed by one with a budget
        // while this allocation is still outstanding. Pending is a subset
        // of total, so the bound on new_units protects both fields.
        if figures.is_some_and(|f| !allow(f, placed_before, req_bytes)) {
            return None;
        }
        Some((cur & !PLACED_UNITS_MASK) + (units << PENDING_SHIFT) + new_units)
    });
    match updated {
        Ok(_) => ReserveAttempt::Reserved(PlaceReservation {
            look: expected_look,
            units,
        }),
        Err(_) if saw_stale => ReserveAttempt::StaleLook,
        Err(_) => ReserveAttempt::OverBudget,
    }
}

#[cfg(test)]
fn reserve_place_with<W: PlacedWord>(
    placed: &W,
    snapshot: impl FnMut() -> (Option<Snapshot>, u64),
    bytes: u64,
) -> Option<PlaceReservation> {
    reserve_place_with_pending(placed, snapshot, || (0, 0), bytes)
}

#[cfg(test)]
fn reserve_place_with_pending<W: PlacedWord>(
    placed: &W,
    mut snapshot: impl FnMut() -> (Option<Snapshot>, u64),
    mut pending: impl FnMut() -> (u64, u64),
    bytes: u64,
) -> Option<PlaceReservation> {
    for _ in 0..8 {
        let (figures, expected_look) = snapshot();
        let (pending_card, pending_pc) = pending();
        let allow = |f: Snapshot, placed_before, req| {
            let Some(used_before_request) = f
                .local
                .used
                .checked_add(pending_card)
                .and_then(|u| u.checked_add(placed_before))
            else {
                return false;
            };
            used_before_request
                .checked_add(req)
                .is_some_and(|total| total <= f.placement_cap_with_pending(used_before_request, pending_pc))
        };
        match try_reserve_for_look_with(placed, expected_look, figures, bytes, &allow) {
            ReserveAttempt::Reserved(res) => return Some(res),
            ReserveAttempt::OverBudget => return None,
            ReserveAttempt::StaleLook => {}
        }
    }
    None
}

// A successful allocation stays in the total until the next sample. Failure
// removes both charges. Neither operation depends on the generation: reset
// carries the pending subset forward, even through generation wrap. Each
// operation consumes a unique ticket, so neither field can borrow from the next.
#[cfg(test)]
fn commit_place_word(placed: &impl PlacedWord, res: PlaceReservation) {
    let _ = placed.update(|cur| cur.checked_sub(res.units << PENDING_SHIFT));
}

#[cfg(test)]
fn release_place_word(placed: &impl PlacedWord, res: PlaceReservation) {
    let _ = placed.update(|cur| cur.checked_sub((res.units << PENDING_SHIFT) | res.units));
}

/// Whether the host copies of the title's alias pool share memory as the
/// title's resources share pages (`crate::poolheap`), as far as is known
/// now: on a UMA host (its card memory is the system's), on a card whose
/// budget is under [`share_under`], on native Windows when live commit
/// headroom (`limit - used`, excluding growable page files) is under
/// [`SHARE_COMMIT_UNDER`], and from the first placement of the pool whose
/// members need it ([`share_pool_of`]). Sharing saves memory and nothing
/// else, so a host with room keeps a host copy of its own for each
/// resource. `LARP_ALIAS_SHARE=1` or `0` (also `true`/`on`/`yes` or
/// `false`/`off`/`no`) says it for the run, whatever the card.
pub(crate) fn share_pool() -> bool {
    share_pool_why().is_some()
}

/// As [`share_pool`], with the reason.
pub(crate) fn share_pool_why() -> Option<&'static str> {
    by_card().or_else(|| BY_NEED.get().copied())
}

#[cfg(test)]
static TEST_COMMIT_HEADROOM: AtomicU64 = AtomicU64::new(u64::MAX);

/// Scoped live-commit headroom override for isolated hardware tests.
#[cfg(test)]
#[must_use = "the override stays active only while the guard is held"]
pub(crate) struct TestCommitHeadroom(u64);

#[cfg(test)]
pub(crate) fn test_commit_headroom(headroom: u64) -> TestCommitHeadroom {
    debug_assert_ne!(headroom, u64::MAX, "u64::MAX is reserved as the unset sentinel");
    TestCommitHeadroom(TEST_COMMIT_HEADROOM.swap(headroom, Relaxed))
}

#[cfg(test)]
impl Drop for TestCommitHeadroom {
    fn drop(&mut self) {
        TEST_COMMIT_HEADROOM.store(self.0, Relaxed);
    }
}

/// Live Windows commit headroom (`limit - used`), excluding growable page
/// files: WDDM backs D3D12 allocations against system commit, so reclaiming
/// commit before live headroom collapses avoids `pagefile.sys` expansion and
/// working-set trimming.
fn live_commit_headroom() -> Option<u64> {
    #[cfg(test)]
    {
        let sample = TEST_COMMIT_HEADROOM.load(Relaxed);
        if sample != u64::MAX {
            return Some(sample);
        }
    }
    larp_core::commit::system_commit().map(|c| c.limit.saturating_sub(c.used))
}

/// Compare both sides in bytes times percent without rounding or overflowing.
fn over_share_pct(bytes: u64, of: u64, pct: u64) -> bool {
    u128::from(bytes) * 100 > u128::from(of) * u128::from(pct)
}

/// Why the pool shares by the card or host commit headroom alone
/// ([`share_decision`]), if it does.
fn by_card() -> Option<&'static str> {
    // By the first figures there are, and then for the run: the budget
    // moves while the title runs, and a pool laid out is not taken apart.
    static DECIDED: std::sync::OnceLock<Option<&str>> = std::sync::OnceLock::new();
    if let Some(&why) = DECIDED.get() {
        return why;
    }
    let asked = share_asked();
    // The look at the system is taken only when nothing above it decides.
    let uma = asked.is_none() && crate::host::is_uma_if_ready();
    let wine = crate::host::on_wine();
    let budget = if asked.is_none() && !uma { figures().map(|f| f.budget) } else { None };
    let commit_headroom = if asked.is_none() && !uma && !wine && budget.is_some() {
        live_commit_headroom()
    } else {
        None
    };
    let decision = share_decision(asked, uma, budget, wine, commit_headroom)?;
    *DECIDED.get_or_init(|| {
        match decision.source {
            ShareSource::Override => tracing::info!(
                "alias pool: host memory sharing {} (LARP_ALIAS_SHARE set)",
                if decision.share { "on" } else { "off" }
            ),
            ShareSource::Uma => {
                tracing::info!("alias pool: host memory sharing on (UMA host); LARP_ALIAS_SHARE=0 turns it off");
            }
            ShareSource::CommitHeadroom { headroom, threshold } => tracing::info!(
                "alias pool: host memory sharing on (live commit headroom {} MiB, threshold {} GiB, card budget {} MiB); \
                 LARP_ALIAS_SHARE=0 turns it off",
                headroom >> 20,
                threshold >> 30,
                budget.unwrap_or(0) >> 20,
            ),
            ShareSource::Budget { budget, threshold } => tracing::info!(
                "alias pool: host memory sharing {} (card budget {} MiB, threshold {} MiB, wine {}{}){}; \
                 LARP_ALIAS_SHARE=1 or 0 sets it",
                if decision.share { "on" } else { "off" },
                budget >> 20,
                threshold >> 20,
                wine,
                commit_headroom.map_or(String::new(), |h| format!(", live commit headroom {} MiB", h >> 20)),
                // Whether a pool of any size would share here by its need:
                // the line of its layout then says the opposite of "off".
                if !decision.share {
                    let by_budget = shares_by_need(may_share_by_need(), Some(budget), u64::MAX, false, None).is_some();
                    let by_commit = may_share_by_commit();
                    let mut rule = String::new();
                    if by_budget {
                        rule.push_str(&format!("; shares above {SHARE_OVER}% of the card budget"));
                    }
                    if by_commit {
                        rule.push_str(&format!(
                            "; shares below {} GiB of live commit headroom or above {SHARE_COMMIT_OVER}% of that headroom",
                            SHARE_COMMIT_UNDER >> 30
                        ));
                    }
                    rule
                } else {
                    String::new()
                }
            ),
        }
        decision.share.then(|| decision.source.why())
    })
}

/// What `LARP_ALIAS_SHARE` says, if anything.
fn share_asked() -> Option<bool> {
    static ASKED: std::sync::LazyLock<Option<bool>> =
        std::sync::LazyLock::new(|| parse_alias_share_override(std::env::var_os("LARP_ALIAS_SHARE").as_deref()));
    *ASKED
}

/// Whether [`share_pool`] may still become true by what a placement of the
/// pool needs ([`share_pool_of`]): only there is a placement's need worked
/// out before its members get memory of their own. A discrete NVIDIA card's
/// on Windows' own driver: no other was measured sharing above
/// [`share_under`]. Not before there are figures to go by.
pub(crate) fn may_share_by_need() -> bool {
    // Asked for every member placed while the pool does not share; the
    // card is the same one for the run.
    static NVIDIA: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    share_asked().is_none()
        && figures().is_some()
        && !crate::host::on_wine()
        && crate::host::host().is_some_and(|h| *NVIDIA.get_or_init(|| h.is_discrete_nvidia()))
}

/// Whether [`share_pool`] may still become true at pool layout time based on
/// live Windows commit headroom ([`share_pool_of`]): native Windows with
/// `LARP_ALIAS_SHARE` unset.
pub(crate) fn may_share_by_commit() -> bool {
    share_asked().is_none() && !crate::host::on_wine()
}

/// Whether the members of a placement of the pool share memory, whose host
/// copies come to `own` bytes with memory of their own each: the reason, if
/// they do. Asked once for a placement, before any host copy of it is made.
/// Once one shares, every later one does. `budget`: the card's
/// ([`figures`]), as the caller read it for the line it logs, so the line
/// and the decision go by one figure.
pub(crate) fn share_pool_of(own: u64, budget: Option<u64>) -> Option<&'static str> {
    share_pool_why().or_else(|| {
        let by_need = may_share_by_need();
        let by_commit = may_share_by_commit();
        let commit_headroom = by_commit.then(live_commit_headroom).flatten();
        let why = shares_by_need(by_need, budget, own, by_commit, commit_headroom)?;
        Some(*BY_NEED.get_or_init(|| {
            if let Some(headroom) = commit_headroom
                && shares_by_need(false, None, own, by_commit, Some(headroom)).is_some()
            {
                tracing::info!(
                    "alias pool: host memory sharing on by layout need (pool {} MiB, live commit headroom {} MiB, \
                     thresholds {} GiB and {SHARE_COMMIT_OVER}%): {why}",
                    own >> 20,
                    headroom >> 20,
                    SHARE_COMMIT_UNDER >> 30,
                );
            }
            why
        }))
    })
}

/// Set by the first placement of the pool that shares by its need
/// ([`share_pool_of`]).
static BY_NEED: std::sync::OnceLock<&'static str> = std::sync::OnceLock::new();

/// [`share_pool_of`]'s rule past the card's own ([`share_decision`]): why a
/// pool shares whose members come to `own` bytes with memory of their own
/// each, on a card with `budget` and live Windows commit `commit_headroom`.
///
/// - `by_commit`: native Windows with `LARP_ALIAS_SHARE` unset
///   ([`may_share_by_commit`]); shares at any card budget when live commit
///   headroom (`limit - used`, excluding growable page files) is under
///   [`SHARE_COMMIT_UNDER`] or `own` exceeds [`SHARE_COMMIT_OVER`]% of live headroom.
/// - `by_need`: a discrete NVIDIA card on Windows ([`may_share_by_need`]),
///   checked only under [`SHARE_BY_NEED_UNDER`].
fn shares_by_need(
    by_need: bool,
    budget: Option<u64>,
    own: u64,
    by_commit: bool,
    commit_headroom: Option<u64>,
) -> Option<&'static str> {
    if by_commit && let Some(headroom) = commit_headroom {
        if headroom < SHARE_COMMIT_UNDER {
            return Some(ShareSource::CommitHeadroom { headroom, threshold: SHARE_COMMIT_UNDER }.why());
        }
        if over_share_pct(own, headroom, SHARE_COMMIT_OVER) {
            return Some("separate allocations would take over 50% of live system commit headroom");
        }
    }
    if by_need
        && let Some(budget) = budget
        && budget < SHARE_BY_NEED_UNDER
        && over_share_pct(own, budget, SHARE_OVER)
    {
        return Some("memory of their own each would take too much of the card's budget");
    }
    None
}

/// What decided [`share_pool`], for the log line.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ShareSource {
    /// `LARP_ALIAS_SHARE`.
    Override,
    /// The host is UMA.
    Uma,
    /// The card's budget against the threshold, both in bytes.
    Budget { budget: u64, threshold: u64 },
    /// Live Windows commit headroom (`limit - used`) under the threshold, both in bytes.
    CommitHeadroom { headroom: u64, threshold: u64 },
}

impl ShareSource {
    /// The reason in words, for the line of the pool's layout
    /// (`crate::poolheap`).
    fn why(self) -> &'static str {
        match self {
            ShareSource::Override => "LARP_ALIAS_SHARE",
            ShareSource::Uma => "the card's memory is the system's",
            ShareSource::Budget { threshold: SHARE_UNDER_WINE, .. } => "the card's budget is under 16 GB",
            ShareSource::Budget { .. } => "the card's budget is under 10 GB",
            ShareSource::CommitHeadroom { .. } => "live system commit headroom is under 3 GiB",
        }
    }
}

/// [`share_pool`]'s answer and what decided it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ShareDecision {
    share: bool,
    source: ShareSource,
}

/// [`share_pool`]'s rule, in the order it applies: the override, then a UMA
/// host, then the card's `budget` against [`share_under`], then on native
/// Windows live commit headroom (`limit - used`, excluding growable page
/// files) against [`SHARE_COMMIT_UNDER`]. `None` when only the budget or
/// commit headroom could decide and there are no figures yet.
fn share_decision(
    asked: Option<bool>,
    uma: bool,
    budget: Option<u64>,
    wine: bool,
    commit_headroom: Option<u64>,
) -> Option<ShareDecision> {
    if let Some(share) = asked {
        return Some(ShareDecision { share, source: ShareSource::Override });
    }
    if uma {
        return Some(ShareDecision { share: true, source: ShareSource::Uma });
    }
    let budget = budget?;
    let threshold = share_under(wine);
    if budget < threshold {
        return Some(ShareDecision { share: true, source: ShareSource::Budget { budget, threshold } });
    }
    if !wine
        && let Some(headroom) = commit_headroom
        && headroom < SHARE_COMMIT_UNDER
    {
        return Some(ShareDecision {
            share: true,
            source: ShareSource::CommitHeadroom { headroom, threshold: SHARE_COMMIT_UNDER },
        });
    }
    Some(ShareDecision { share: false, source: ShareSource::Budget { budget, threshold } })
}

/// Whether the small host copies are packed into heaps they share
/// (`crate::copyheaps`): on an AMD card whose budget is under
/// [`SHARE_UNDER`], on Windows ([`packs_on`]), where a committed buffer of
/// 64 KiB takes 256 KiB. Packing saves memory and nothing else, so other
/// cards make each copy committed. `LARP_PACK_COPIES=1` or `0` says it for
/// the run, whatever the card.
pub(crate) fn pack_copies() -> bool {
    static ASKED: std::sync::LazyLock<Option<bool>> =
        std::sync::LazyLock::new(|| pack_copies_asked(std::env::var("LARP_PACK_COPIES").ok().as_deref()));
    // By the first figures there are, and then for the run, as
    // [`share_pool`].
    static BY_CARD: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    ASKED.unwrap_or_else(|| match BY_CARD.get() {
        Some(&pack) => pack,
        None => figures().is_some_and(|f| {
            *BY_CARD.get_or_init(|| {
                packs_on(crate::host::host().is_some_and(|h| h.is_amd()), crate::host::on_wine(), f.budget)
            })
        }),
    })
}

/// What `LARP_PACK_COPIES`'s value `value` asks for: `1` packs, `0` does
/// not, and anything else (unset or not text included) leaves it to the
/// card. The spaces around the word are gone first: cmd keeps the one after
/// `set LARP_PACK_COPIES=1 && ...`, which would otherwise read as the card's
/// rule. No other word is taken, as before (`on` included).
fn pack_copies_asked(value: Option<&str>) -> Option<bool> {
    match value.map(str::trim) {
        Some("1") => Some(true),
        Some("0") => Some(false),
        _ => None,
    }
}

/// [`pack_copies`]' rule by the card: an AMD card's, with a budget under
/// [`SHARE_UNDER`], on Windows' own driver. Under Wine the calls go to
/// vkd3d-proton, whose small committed buffers were not measured, so there
/// each copy stays committed (`LARP_PACK_COPIES=1` still packs them).
fn packs_on(amd: bool, wine: bool, budget: u64) -> bool {
    amd && !wine && budget < SHARE_UNDER
}

/// Parses `LARP_ALIAS_SHARE` using the shared switch words (case-insensitive,
/// surrounding whitespace ignored). Blank or unrecognised values return `None`
/// so the automatic budget rule applies ([`share_under`]).
fn parse_alias_share_override(value: Option<&std::ffi::OsStr>) -> Option<bool> {
    match larp_core::switch::word_in("LARP_ALIAS_SHARE", value, &["1", "true", "on", "yes", "0", "false", "off", "no"]) {
        Some("1" | "true" | "on" | "yes") => Some(true),
        Some("0" | "false" | "off" | "no") => Some(false),
        _ => None,
    }
}

/// The budget under which the AMD card's small host copies are packed
/// ([`pack_copies`]) and, on native Windows, the alias pool's host copies
/// share memory ([`share_pool`]): as a Series S, with a host copy each, the
/// layer held 9.4 to 9.7 GB on the card. (The system's budget is under the
/// card's size: a card of 10 GB has about 9.)
const SHARE_UNDER: u64 = 10 << 30;

/// The budget under which the alias pool's host copies share memory under
/// Wine ([`share_pool`]). Native Windows keeps [`SHARE_UNDER`]. A budget is
/// under its card's size, so a card of 16 GB is under this line and shares.
const SHARE_UNDER_WINE: u64 = 16 << 30;

/// The percentage of the budget past which the members of the alias pool
/// share memory on a larger card ([`shares_by_need`]). What they come to
/// follows the sizes the title renders at: as a Series X about half of a
/// 12 GB card's budget at native 4K and three tenths of it at 1440p, where a
/// session without sharing went over the budget; an estimated 1.8 GB as a
/// Series S at 1080p. The line of the pool's layout (`crate::poolheap`)
/// says the figure for a run. At 1440p with DLSS the pool still takes
/// 2774 MiB of an 11229 MiB budget, just below a quarter. A fifth includes
/// that pool but leaves the smaller Series S pool alone.
const SHARE_OVER: u64 = 20;

/// Live Windows commit headroom (`limit - used`, excluding growable page
/// files) under which native Windows shares the alias pool's host copies
/// ([`share_decision`], [`shares_by_need`]), even on a high-VRAM card whose
/// budget is at or above [`SHARE_BY_NEED_UNDER`].
const SHARE_COMMIT_UNDER: u64 = 3 << 30;

/// Share if separate allocations would consume more than this percentage
/// of remaining system commit, independent of the card's budget.
const SHARE_COMMIT_OVER: u64 = 50;

/// The budget from which the alias pool no longer shares by its card-budget
/// share alone ([`shares_by_need`]). A budget is under its card's size, so a
/// card of 16 GB is under this line and one of 20 GB or more is not. Sharing
/// by card budget need was measured at budgets of 11 to 12 GB. On a card of
/// 24 GB the pool at native 4K as a Series X comes to about a quarter of the
/// budget. By [`SHARE_OVER`] against card budget alone it would share on a
/// card with room to spare; tight Windows commit headroom still shares via
/// [`SHARE_COMMIT_UNDER`] and [`SHARE_COMMIT_OVER`] against live commit headroom.
const SHARE_BY_NEED_UNDER: u64 = 16 << 30;

/// The budget under which the alias pool's host copies share memory.
fn share_under(wine: bool) -> u64 {
    if wine { SHARE_UNDER_WINE } else { SHARE_UNDER }
}

pub(crate) const PLACED_UNIT: u64 = 4096;
// Two 22-bit counts in 4 KiB units (just under 16 GiB per look), then
// the 20-bit generation. Requests beyond the counters fall back to RAM.
const PENDING_SHIFT: u32 = 22;
const PLACED_UNITS_BITS: u32 = 2 * PENDING_SHIFT;
pub(crate) const PLACED_UNITS_MASK: u64 = (1 << PENDING_SHIFT) - 1;
const PLACED_LOOK_BITS: u32 = 64 - PLACED_UNITS_BITS;
const PLACED_LOOK_MASK: u64 = (1 << PLACED_LOOK_BITS) - 1;

pub(crate) trait PlacedWord {
    fn load_acquire(&self) -> u64;
    fn update(&self, f: impl FnMut(u64) -> Option<u64>) -> Result<u64, u64>;
}

impl PlacedWord for AtomicU64 {
    fn load_acquire(&self) -> u64 {
        self.load(Acquire)
    }

    fn update(&self, f: impl FnMut(u64) -> Option<u64>) -> Result<u64, u64> {
        self.fetch_update(AcqRel, Acquire, f)
    }
}

/// Leaf mutex abstraction over in-flight hot card-copy bytes so `loom` can
/// exhaustively model admission/commit/rollback interleavings alongside
/// `std::sync::Mutex<u64>`.
pub(crate) trait HotInflightLock {
    fn lock_inflight<R>(&self, f: impl FnOnce(&mut u64) -> R) -> R;
}

impl HotInflightLock for Mutex<u64> {
    fn lock_inflight<R>(&self, f: impl FnOnce(&mut u64) -> R) -> R {
        let mut inflight = self.lock().unwrap_or_else(|e| e.into_inner());
        f(&mut inflight)
    }
}

/// A pending placement carried forward until committed or refunded.
#[cfg(test)]
#[derive(Debug)]
struct PlaceReservation {
    look: u64,
    units: u64,
}

/// Generation-aware RAII rollback guard for a hot card-copy reservation.
///
/// Holds the in-flight hot byte claim against [`HOT_INFLIGHT_BYTES`] until the
/// copy wins publication and is registered in `shadow::CARDED`
/// ([`HotPlaceReservation::commit_hot`]).
///
/// Dropping an uncommitted reservation — on allocation failure, panic
/// unwinding, or losing the `shadow::lookup` publication race — refunds the
/// in-flight hot bytes.
#[derive(Debug)]
pub(crate) struct HotPlaceReservation<
    'a,
    W: PlacedWord = AtomicU64,
    H: HotInflightLock = Mutex<u64>,
> {
    #[cfg(test)]
    placed: &'a W,
    #[cfg(test)]
    place: Option<PlaceReservation>,
    #[cfg(not(test))]
    _placed: std::marker::PhantomData<&'a W>,
    hot_inflight: &'a H,
    bytes: u64,
}

impl<W: PlacedWord, H: HotInflightLock> HotPlaceReservation<'_, W, H> {
    /// Commits the hot reservation after winning publication and registering
    /// the copy in `shadow::CARDED`.
    ///
    /// Releases the in-flight hot byte claim (now represented in `CARDED`).
    pub(crate) fn commit_hot(self) {
        #[cfg(test)]
        {
            let mut this = self;
            if let Some(place) = this.place.take() {
                commit_place_word(this.placed, place);
            }
        }
        // Drop returns the in-flight bytes on both commit and rollback.
    }
}

impl<W: PlacedWord, H: HotInflightLock> Drop for HotPlaceReservation<'_, W, H> {
    fn drop(&mut self) {
        #[cfg(test)]
        if let Some(place) = self.place.take() {
            release_place_word(self.placed, place);
        }
        if self.bytes != 0 {
            self.hot_inflight.lock_inflight(|inflight| {
                *inflight = inflight.saturating_sub(self.bytes);
            });
        }
    }
}

/// From high to low: generation, pending units and total units charged.
static PLACED_SINCE: AtomicU64 = AtomicU64::new(0);

/// Bytes of hot shader-write card copies currently reserved by
/// [`reserve_committed_card_hot`] and not yet committed after `shadow::CARDED`
/// registration. Serializes hot-cap admission with commits and rollbacks
/// (leaf lock order: `HOT_INFLIGHT_BYTES` -> `shadow::CARDED`).
static HOT_INFLIGHT_BYTES: Mutex<u64> = Mutex::new(0);

fn reset_placed_word(placed: &impl PlacedWord) -> u64 {
    let mut next_look = 0;
    let _ = placed.update(|cur| {
        next_look = ((cur >> PLACED_UNITS_BITS).wrapping_add(1)) & PLACED_LOOK_MASK;
        let pending = (cur >> PENDING_SHIFT) & PLACED_UNITS_MASK;
        Some((next_look << PLACED_UNITS_BITS) | (pending << PENDING_SHIFT) | pending)
    });
    next_look
}

// What was given up and what went past the target, since the last line.
const LOOKS: usize = 0;
const LOOKS_OVER: usize = 1;
/// Kept textures dropped for the target, and their bytes ([`KeptDrop`]).
const KEPT_DROPPED: usize = 2;
const KEPT_DROPPED_BYTES: usize = 3;
/// Textures placed in a heap made past the target (no room in the heaps
/// there were), and textures larger than a heap, given one of their own.
const PAST_TARGET: usize = 4;
pub(crate) const OWN_HEAP: usize = 5;
/// Streamed textures placed; those of them placed on 4 KiB, and the bytes
/// that took less than the default alignment would have
/// (`crate::texheap`).
pub(crate) const PLACED: usize = 6;
pub(crate) const PLACED_SMALL: usize = 7;
pub(crate) const PLACED_SMALL_SAVED: usize = 8;
/// Kept textures dropped because the kept side was over its own ceiling,
/// and their bytes ([`KeptDrop`]).
const KEPT_CEILING: usize = 9;
const KEPT_CEILING_BYTES: usize = 10;
const DRAIN_REJECTED: usize = 11;
const DRIVER_REFUSED: usize = 12;
/// Texture-heap growth requests refused by the card budget, and their bytes.
const TEXHEAP_GROWTH_REFUSED: usize = 13;
const TEXHEAP_GROWTH_REFUSED_BYTES: usize = 14;
const COUNTS: usize = 15;

/// A failed attempt, separate from a skipped candidate or a cache hit.
#[derive(Clone, Copy)]
pub(crate) enum Refusal {
    /// A placement needed growth after finding no space in existing heaps.
    NoFit,
    /// The heap no longer matched its snapshot.
    Rejected,
    /// The host refused the texture or its placement metadata.
    Driver,
}

impl Refusal {
    fn index(self) -> usize {
        match self {
            Self::NoFit => PAST_TARGET,
            Self::Rejected => DRAIN_REJECTED,
            Self::Driver => DRIVER_REFUSED,
        }
    }

    /// Records refusals of this kind for the next memory line.
    pub(crate) fn record(self, count: u64) {
        add(self.index(), count);
    }
}

static COUNT: [AtomicU64; COUNTS] = [const { AtomicU64::new(0) }; COUNTS];

/// Counts `n` of `what` (one of the constants above).
pub(crate) fn add(what: usize, n: u64) {
    COUNT[what].fetch_add(n, Relaxed);
}

fn format_staging_placements(
    [card_mapped, upload_fallback, upload_over_budget]: [u64; 3],
) -> String {
    format!(
        "; staging placed: {card_mapped} card-mapped, {upload_fallback} upload fallback, {upload_over_budget} upload \
         over-budget"
    )
}

fn format_no_figures_line(staging: [u64; 3]) -> String {
    format!(
        "; the card's budget: the system reports no figures, so nothing is bounded{}",
        format_staging_placements(staging)
    )
}

/// Why a kept texture (`crate::mips` `Store::trim`) left the store: each
/// reason has its own counts on the line, so drops for the card's target
/// are told apart from the kept side's own trimming.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum KeptDrop {
    /// The streamed textures' heaps needed the free space the card's target
    /// asks for.
    Target,
    /// The kept side was over its ceiling, whatever the card's use.
    Ceiling,
}

impl KeptDrop {
    /// Its count of textures and its count of their bytes.
    fn counts(self) -> [usize; 2] {
        match self {
            KeptDrop::Target => [KEPT_DROPPED, KEPT_DROPPED_BYTES],
            KeptDrop::Ceiling => [KEPT_CEILING, KEPT_CEILING_BYTES],
        }
    }
}

/// Counts a kept texture of `bytes` dropped for `why`.
pub(crate) fn kept_dropped(why: KeptDrop, bytes: u64) {
    count_kept_drop(&COUNT, why, bytes);
}

/// [`kept_dropped`] into the counts `count`.
fn count_kept_drop(count: &[AtomicU64; COUNTS], why: KeptDrop, bytes: u64) {
    let [textures, of_bytes] = why.counts();
    count[textures].fetch_add(1, Relaxed);
    count[of_bytes].fetch_add(bytes, Relaxed);
}

/// Counts texture-heap growth requests refused by the card budget.
fn count_growth_refusal(count: &[AtomicU64; COUNTS], bytes: u64, allowed: bool) {
    if !allowed {
        count[TEXHEAP_GROWTH_REFUSED].fetch_add(1, Relaxed);
        count[TEXHEAP_GROWTH_REFUSED_BYTES].fetch_add(bytes, Relaxed);
    }
}

/// The budget's part of the account's line (`crate::hostmem` `line`), with
/// `kept` bytes of kept textures and the account `a`; the counts are since
/// the last call.
pub(crate) fn line(a: &crate::hostmem::Account, kept: u64) -> String {
    let c: [u64; COUNTS] = std::array::from_fn(|i| COUNT[i].swap(0, Relaxed));
    let staging = crate::staging::take_placement_counts();
    let mb = |b: u64| b >> 20;
    let Some(snapshot) = snapshot() else {
        return format_no_figures_line(staging);
    };
    let f = snapshot.local;
    let mut by = [0u64; CLASSES.len()];
    for (pool, bytes) in a.largest(crate::hostmem::Place::Card) {
        by[class(pool) as usize] += bytes;
    }
    // The kept textures are the streamed pool's cache; the heaps' free
    // space is nobody's.
    let kept = kept.min(by[Class::TitleDemand as usize]);
    by[Class::TitleDemand as usize] -= kept;
    by[Class::Cache as usize] += kept + a.free[crate::hostmem::Place::Card as usize];
    let named: u64 = by.iter().sum();
    by[Class::Required as usize] += f.used.saturating_sub(named);
    let classes = CLASSES.iter().map(|&(class, name)| format!("{name} {}", mb(by[class as usize]))).collect::<Vec<_>>().join(", ");
    let heaps = crate::texheap::blocks().zip(crate::texheap::empty_since_line()).map_or(
        String::new(),
        |([blocks, pooled, all, spare], [most, ceiling, oldest])| {
            format!(
                "; the streamed textures' heaps: {blocks} of {} MB, {spare} of them empty and kept (the oldest for {} s; \
                 at most {} MB of empty heaps at a look since the last line, under a ceiling of {} MB now), {} MB in \
                 heaps of one texture",
                mb(crate::texheap::block()),
                oldest / 1000,
                mb(most),
                mb(ceiling),
                mb(all.saturating_sub(pooled))
            )
        },
    );
    format_budget_line(snapshot, &classes, &heaps, c, staging)
}

fn format_budget_line(
    snapshot: Snapshot,
    classes: &str,
    heaps: &str,
    c: [u64; COUNTS],
    staging: [u64; 3],
) -> String {
    let f = snapshot.local;
    let mb = |b: u64| b >> 20;
    let staging_text = format_staging_placements(staging);
    format!(
        "; the card's budget: target {} of a budget of {}{}, the use {} it by {}; by class: {classes} (what no pool names \
         is with the required){heaps}; {}{staging_text}; non-local memory: {} MB in use of {} MB",
        mb(f.target()),
        mb(f.budget),
        if f.budget < f.system {
            " (--card-budget)"
        } else {
            ""
        },
        if f.used > f.target() { "over" } else { "under" },
        mb(f.used.abs_diff(f.target())),
        since_line(&c),
        mb(snapshot.non_local_used),
        mb(snapshot.non_local_budget),
    )
}

/// The counts `c` of [`line`], taken since the last line.
fn since_line(c: &[u64; COUNTS]) -> String {
    let mb = |b: u64| b >> 20;
    format!(
        "since the last line: {} of {} looks over the target, {} kept textures dropped for it ({} MB) and {} for the \
         kept side's ceiling ({} MB), {} textures placed in a heap made past the target, {} given a heap of their own; \
         of {} streamed textures placed {} on 4 KiB, {} MB less than at 64 KiB; {} heap drains rejected, \
         {} host texture requests refused; {} texture-heap growth requests refused ({} MB requested)",
        c[LOOKS_OVER],
        c[LOOKS],
        c[KEPT_DROPPED],
        mb(c[KEPT_DROPPED_BYTES]),
        c[KEPT_CEILING],
        mb(c[KEPT_CEILING_BYTES]),
        c[PAST_TARGET],
        c[OWN_HEAP],
        c[PLACED],
        c[PLACED_SMALL],
        mb(c[PLACED_SMALL_SAVED]),
        c[DRAIN_REJECTED],
        c[DRIVER_REFUSED],
        c[TEXHEAP_GROWTH_REFUSED],
        mb(c[TEXHEAP_GROWTH_REFUSED_BYTES]),
    )
}

#[cfg(test)]
mod tests {
    use std::ffi::OsStr;
    use std::sync::atomic::{AtomicBool, AtomicUsize};

    use super::*;

    impl PlacedWord for loom::sync::atomic::AtomicU64 {
        fn load_acquire(&self) -> u64 {
            self.load(loom::sync::atomic::Ordering::Acquire)
        }

        fn update(&self, f: impl FnMut(u64) -> Option<u64>) -> Result<u64, u64> {
            self.fetch_update(
                loom::sync::atomic::Ordering::AcqRel,
                loom::sync::atomic::Ordering::Acquire,
                f,
            )
        }
    }

    impl HotInflightLock for loom::sync::Mutex<u64> {
        fn lock_inflight<R>(&self, f: impl FnOnce(&mut u64) -> R) -> R {
            let mut inflight = self.lock().unwrap_or_else(|e| e.into_inner());
            f(&mut inflight)
        }
    }

    /// Figures that are not there, or with no budget, are no full card.
    #[test]
    fn headroom_tells_an_unknown_budget_from_a_full_card() {
        let at = |budget, used| Some(Figures { budget, system: budget, used });
        assert_eq!(headroom_of(None), None, "no figures");
        assert_eq!(headroom_of(at(0, 0)), None, "no budget reported");
        assert_eq!(headroom_of(at(0, 5 * GB)), None, "no budget reported, with a use");
        // A budget of 10 GB keeps a thirty-second, 320 MB, free.
        assert_eq!(headroom_of(at(10 * GB, 6 * GB)), Some(4 * GB - 320 * MB));
        assert_eq!(headroom_of(at(10 * GB, 10 * GB - 320 * MB)), Some(0), "at the target");
        assert_eq!(headroom_of(at(10 * GB, 12 * GB)), Some(0), "past the budget");
    }

    #[test]
    fn non_local_sample_preserves_both_segments_and_only_caps_local_memory() {
        let s = Snapshot::from_video_memory([12 * GB, 6 * GB, 10 * GB, 9 * GB], 8 * GB, Some(false));
        assert_eq!((s.local.system, s.local.budget, s.local.used), (12 * GB, 8 * GB, 6 * GB));
        assert_eq!((s.non_local_budget, s.non_local_used), (10 * GB, 9 * GB));
        assert_eq!(s.local.target(), 7936 * MB);
        let counts = [17, 4, 5, 6 * MB, 7, 8, 19, 10, 11 * MB, 12, 13 * MB, 14, 15, 16, 17 * MB];
        assert_eq!(
            format_budget_line(s, "cache 0", "; heaps", counts, [3, 1, 2]),
            "; the card's budget: target 7936 of a budget of 8192 (--card-budget), the use under it by 1792; \
             by class: cache 0 (what no pool names is with the required); heaps; since the last line: \
             4 of 17 looks over the target, 5 kept textures dropped for it (6 MB) and 12 for the kept side's \
             ceiling (13 MB), 7 textures placed in a heap made past the target, 8 given a heap of their own; \
             of 19 streamed textures placed 10 on 4 KiB, 11 MB less than at 64 KiB; 14 heap drains rejected, \
             15 host texture requests refused; 16 texture-heap growth requests refused (17 MB requested); staging placed: 3 card-mapped, \
             1 upload fallback, 2 upload over-budget; non-local memory: 9216 MB in use of 10240 MB"
        );
    }

    #[test]
    fn zero_local_budget_does_not_thin_textures_without_refusals() {
        let s = Snapshot::from_video_memory([0, 4 * GB, GB, GB], 0, Some(false));
        let sample = Sample { card_over: s.under_pressure(), ..CALM };
        let mut p = Pressure::default();
        assert!(run(&mut p, sample, RAISE_FRAMES * 2).is_empty());
        assert_eq!(run(&mut p, PRESSED, RAISE_FRAMES), [1]);
        assert!(local_sample(4 * GB, 4 * GB).under_pressure());
    }

    #[test]
    fn local_use_past_the_target_alone_applies_pressure() {
        assert!(!local_sample(8 * GB, 7936 * MB).under_pressure());
        assert!(local_sample(8 * GB, 7936 * MB + 1).under_pressure());
    }

    #[test]
    fn tight_shared_memory_allows_one_placement_across_three_quarters() {
        let s = Snapshot::from_video_memory([8 * GB, 5632 * MB, 1000 * MB, 950 * MB], 0, Some(false));
        let placed = AtomicU64::new(0);
        let reserve = |bytes| reserve_place_with(&placed, || (Some(s), 0), bytes);
        assert!(reserve(GB).is_none(), "6.5 GiB exceeds the normal 80% limit");
        assert!(reserve(640 * MB).is_some(), "6.125 GiB fits under 80%");
        assert!(reserve(1).is_none(), "the previous reservation already crossed 75%");
    }

    #[test]
    fn one_byte_below_three_quarters_keeps_normal_room_with_tight_shared_memory() {
        // A fractional threshold starts at the first whole byte at or above 75%.
        for (budget, used) in [(8 * GB, 6 * GB - 1), (8 * GB + 1, 6 * GB)] {
            let s = Snapshot::from_video_memory([budget, used, GB, GB], 0, Some(false));
            assert!(!s.spill_pressure());
            assert_eq!(spare_bytes(Some(s), 0), 896 * MB);
            let placed = AtomicU64::new(0);
            assert!(reserve_place_with(&placed, || (Some(s), 0), 1).is_some());
            assert!(reserve_place_with(&placed, || (Some(s), 0), 1).is_none());
        }
    }

    #[test]
    fn non_local_pressure_limits_idle_heaps_and_optional_placements() {
        for shared in [950 * MB, 1000 * MB, u64::MAX] {
            let s = Snapshot::from_video_memory([8 * GB, 6 * GB, 1000 * MB, shared], 0, Some(false));
            let sample = Sample { card_over: s.under_pressure(), ..CALM };
            let mut p = Pressure::default();
            assert_eq!(run(&mut p, sample, RAISE_FRAMES * 3), [1, 2]);
            assert_eq!(run(&mut p, CALM, LOWER_FRAMES), [1]);
            assert_eq!(spare_bytes(Some(s), 512 * MB), SPARE_LEAST);
            let placed = AtomicU64::new(0);
            assert!(reserve_place_with(&placed, || (Some(s), 0), 32 * MB).is_none());
            assert_eq!(placed.load(Relaxed), 0);
        }
    }

    #[test]
    fn non_local_limit_counts_reservations_between_looks_and_recovers() {
        let placed = AtomicU64::new(0);
        let sample = |shared| Snapshot::from_video_memory([8 * GB, 6 * GB - 32 * MB, GB, shared], 0, Some(false));
        let tight = sample(GB);
        let held = reserve_place_with(&placed, || (Some(tight), 0), 32 * MB).expect("fits up to 75%");
        assert!(reserve_place_with(&placed, || (Some(tight), 0), 1).is_none());
        release_place_word(&placed, held);
        assert!(reserve_place_with(&placed, || (Some(tight), 0), 1).is_some());
        let next = reset_placed_word(&placed);
        assert!(reserve_place_with(&placed, || (Some(sample(0)), next), 64 * MB).is_some());
    }

    #[test]
    fn non_local_usage_alone_does_not_constrain_a_card_with_room_or_uma() {
        for (used, budget, shared, uma) in [
            (6 * GB, 1000 * MB, 950 * MB - 1, Some(false)),
            (6 * GB, 0, u64::MAX, Some(false)),
            (6 * GB, 1000 * MB, 1100 * MB, Some(true)),
            (6 * GB, 1000 * MB, 1100 * MB, None),
            (4 * GB, 1000 * MB, 1100 * MB, Some(false)),
        ] {
            let s = Snapshot::from_video_memory([8 * GB, used, budget, shared], 0, uma);
            assert!(!s.under_pressure(), "{s:?}");
            assert_eq!(spare_bytes(Some(s), 0), spare_bytes(figures(8 * GB, used), 0));
            let placed = AtomicU64::new(0);
            assert!(reserve_place_with(&placed, || (Some(s), 0), 32 * MB).is_some(), "{s:?}");
        }
    }

    #[test]
    fn failed_place_reservation_refunds_budget_within_same_look() {
        let placed = AtomicU64::new(0);
        let budget = 8u64 << 30;
        let cap = budget / 10 * 8;
        let figures = Some(local_sample(budget, cap - (40 << 20)));

        let res_32 = reserve_place_with(&placed, || (figures, 0), 32 << 20)
            .expect("32 MiB fits under 40 MiB headroom");
        assert!(
            reserve_place_with(&placed, || (figures, 0), 16 << 20).is_none(),
            "held 32 MiB reservation must block another 16 MiB within 40 MiB headroom"
        );

        release_place_word(&placed, res_32);

        let res_16a = reserve_place_with(&placed, || (figures, 0), 16 << 20)
            .expect("releasing failed 32 MiB reservation must unblock 16 MiB");
        let res_16b = reserve_place_with(&placed, || (figures, 0), 16 << 20)
            .expect("second 16 MiB fits under 40 MiB headroom");
        assert!(reserve_place_with(&placed, || (figures, 0), 16 << 20).is_none());
        release_place_word(&placed, res_16a);
        release_place_word(&placed, res_16b);
        assert_eq!(placed.load(Relaxed) & PLACED_UNITS_MASK, 0);
    }

    #[test]
    fn stale_place_reservation_after_reset_does_not_refund_new_look() {
        let placed = AtomicU64::new(0);
        let budget = 8u64 << 30;
        let cap = budget / 10 * 8;
        let figures = Some(local_sample(budget, cap - (40 << 20)));

        let stale =
            reserve_place_with(&placed, || (figures, 0), 32 << 20).expect("32 MiB fits in look 0");
        let look1 = reset_placed_word(&placed);
        assert_eq!(look1, 1);

        assert!(reserve_place_with(&placed, || (figures, look1), 16 << 20).is_none());
        let current = reserve_place_with(&placed, || (figures, look1), 8 << 20)
            .expect("8 MiB fits alongside the outstanding 32 MiB");
        release_place_word(&placed, stale);

        assert_eq!(
            placed.load(Relaxed) & PLACED_UNITS_MASK,
            (8 << 20) / PLACED_UNIT,
            "stale release from look 0 must not refund or underflow look 1"
        );
        assert!(
            reserve_place_with(&placed, || (figures, look1), 33 << 20).is_none(),
            "look 1 must retain its 8 MiB reservation after stale release"
        );

        release_place_word(&placed, current);
        assert_eq!(placed.load(Relaxed) & PLACED_UNITS_MASK, 0);
    }

    #[test]
    fn full_pending_counter_never_carries_into_the_generation() {
        let placed = AtomicU64::new(0);
        let max = PLACED_UNITS_MASK * PLACED_UNIT;
        let all = reserve_place_with(&placed, || (None, 0), max).expect("counter limit fits");
        assert!(reserve_place_with(&placed, || (None, 0), 1).is_none());
        let look = reset_placed_word(&placed);
        assert_eq!(look, 1);
        assert!(reserve_place_with(&placed, || (None, look), 1).is_none());
        release_place_word(&placed, all);
        assert_eq!(placed.load(Relaxed), look << PLACED_UNITS_BITS);
        assert!(reserve_place_with(&placed, || (None, look), max + 1).is_none());
        assert!(reserve_place_with(&placed, || (None, look), max).is_some());
    }

    #[test]
    fn reserve_place_without_figures_tracks_pending_until_the_next_sample() {
        let placed = AtomicU64::new(0);
        let res = reserve_place_with(&placed, || (None, 0), 32 << 20)
            .expect("no-figures path permits placement");
        let next = reset_placed_word(&placed);
        let tight = local_sample(8 * GB, 8 * GB / 10 * 8 - 32 * MB);
        assert!(reserve_place_with(&placed, || (Some(tight), next), 1).is_none());
        release_place_word(&placed, res);
        assert_eq!(placed.load(Relaxed), next << PLACED_UNITS_BITS);
        assert!(reserve_place_with(&placed, || (Some(tight), next), 32 * MB).is_some());
    }

    #[test]
    fn no_figures_line_reports_staging_placements() {
        let line = format_no_figures_line([3, 1, 2]);
        assert!(
            line.contains(
                "; staging placed: 3 card-mapped, 1 upload fallback, 2 upload over-budget"
            ),
            "{line}"
        );
    }

    #[test]
    fn loom_stale_figures_cannot_reserve_against_tighter_new_look() {
        loom::model(|| {
            use loom::sync::{Arc, Mutex, atomic::AtomicU64};
            use loom::thread;

            let budget = 8u64 << 30;
            let cap = budget / 10 * 8;
            let loose = local_sample(budget, cap - (40 << 20));
            let tight = local_sample(budget, cap - (8 << 20));
            let placed = Arc::new(AtomicU64::new(0));
            let state = Arc::new(Mutex::new((Some(loose), 0u64)));

            let placed_ref = Arc::clone(&placed);
            let state_ref = Arc::clone(&state);
            let refresher = thread::spawn(move || {
                let mut guard = state_ref.lock().unwrap();
                let new_look = reset_placed_word(&*placed_ref);
                *guard = (Some(tight), new_look);
            });

            let placed_res = Arc::clone(&placed);
            let state_res = Arc::clone(&state);
            let reserver = thread::spawn(move || {
                reserve_place_with(&*placed_res, || *state_res.lock().unwrap(), 32 << 20)
            });

            refresher.join().expect("refresher");
            let got = reserver.join().expect("reserver");
            if let Some(res) = got {
                assert_eq!(
                    res.look, 0,
                    "stale 40 MiB snapshot must never reserve 32 MiB against tighter look 1"
                );
            }
        });
    }

    #[test]
    fn loom_stale_release_does_not_corrupt_new_look_reservation() {
        loom::model(|| {
            use loom::sync::{Arc, Mutex, atomic::AtomicU64};
            use loom::thread;

            let budget = 8u64 << 30;
            let cap = budget / 10 * 8;
            let loose = local_sample(budget, cap - (48 << 20));
            let placed = Arc::new(AtomicU64::new(0));
            let state = Arc::new(Mutex::new((Some(loose), 0u64)));
            let look0_res = reserve_place_with(&*placed, || (Some(loose), 0), 32 << 20)
                .expect("look 0 reservation fits");

            let placed_rel = Arc::clone(&placed);
            let releaser = thread::spawn(move || release_place_word(&*placed_rel, look0_res));

            let placed_ref = Arc::clone(&placed);
            let state_ref = Arc::clone(&state);
            let refresher = thread::spawn(move || {
                let new_look = {
                    let mut guard = state_ref.lock().unwrap();
                    let next = reset_placed_word(&*placed_ref);
                    *guard = (Some(loose), next);
                    next
                };
                reserve_place_with(&*placed_ref, || (Some(loose), new_look), 16 << 20)
                    .expect("16 MiB fits in look 1")
            });

            releaser.join().expect("releaser");
            let look1_res = refresher.join().expect("refresher");
            assert_eq!(look1_res.look, 1);
            assert_eq!(
                placed.load_acquire() & PLACED_UNITS_MASK,
                (16 << 20) / PLACED_UNIT,
                "stale look 0 release must never reduce look 1 reserved units"
            );
        });
    }

    #[test]
    fn a_look_is_read_with_its_own_room() {
        let word = AtomicU64::new(NO_FIGURES as u64);
        assert_eq!(read_room(&word), (0, None));
        assert_eq!(publish_room(&word, Some(300 << 20)), 1);
        assert_eq!(read_room(&word), (1, Some(300 << 20)));
        // Rounded down to the pager's 64 KiB, never up past what was seen.
        publish_room(&word, Some((1 << 20) + 1));
        assert_eq!(read_room(&word), (2, Some(1 << 20)));
        assert_eq!(publish_room(&word, None), 3);
        assert_eq!(read_room(&word), (3, None));
        // More room than the word holds: the most it holds, still a room.
        publish_room(&word, Some(u64::MAX));
        assert_eq!(read_room(&word), (4, Some(u64::from(NO_FIGURES - 1) * ROOM_UNIT)));
        // The count wraps at 32 bits.
        word.store((0xFFFF_FFFF << 32) | u64::from(NO_FIGURES), Relaxed);
        assert_eq!(publish_room(&word, Some(ROOM_UNIT)), 0);
        assert_eq!(read_room(&word), (0, Some(ROOM_UNIT)));
    }

    #[test]
    fn compaction_refusals_do_not_inflate_no_room() {
        let mut counts = [0; COUNTS];
        for (reason, n) in [(Refusal::Rejected, 2), (Refusal::Driver, 3), (Refusal::NoFit, 1)] {
            counts[reason.index()] += n;
        }
        assert_eq!(counts[PAST_TARGET], 1);
        assert_eq!(counts[DRAIN_REJECTED], 2);
        assert_eq!(counts[DRIVER_REFUSED], 3);
    }

    /// A kept texture dropped for the card's target and those dropped for
    /// the kept side's own ceiling land in counts of their own, of sizes
    /// that differ per reason, so one counted under the other shows.
    #[test]
    fn kept_drops_are_counted_by_their_reason() {
        let count: [AtomicU64; COUNTS] = std::array::from_fn(|_| AtomicU64::new(0));
        count_kept_drop(&count, KeptDrop::Target, 5 << 20);
        count_kept_drop(&count, KeptDrop::Ceiling, 3 << 20);
        count_kept_drop(&count, KeptDrop::Ceiling, 4 << 20);
        let c: [u64; COUNTS] = std::array::from_fn(|i| count[i].load(Relaxed));
        let mut want = [0u64; COUNTS];
        want[KEPT_DROPPED] = 1;
        want[KEPT_DROPPED_BYTES] = 5 << 20;
        want[KEPT_CEILING] = 2;
        want[KEPT_CEILING_BYTES] = 7 << 20;
        assert_eq!(c, want);
    }

    #[test]
    fn texture_heap_growth_refusals_count_only_denied_requests() {
        let count: [AtomicU64; COUNTS] = std::array::from_fn(|_| AtomicU64::new(0));
        count_growth_refusal(&count, 2 << 20, true);
        count_growth_refusal(&count, 3 << 20, false);
        assert_eq!(count[TEXHEAP_GROWTH_REFUSED].load(Relaxed), 1);
        assert_eq!(count[TEXHEAP_GROWTH_REFUSED_BYTES].load(Relaxed), 3 << 20);
    }

    /// The line says the target's drops "for it" and the ceiling's apart,
    /// each with its own MB, among counts that all differ.
    #[test]
    fn the_line_says_the_targets_and_the_ceilings_drops_apart() {
        let mut c: [u64; COUNTS] = std::array::from_fn(|i| 100 + i as u64);
        c[KEPT_DROPPED] = 2;
        c[KEPT_DROPPED_BYTES] = 11 << 20;
        c[KEPT_CEILING] = 7;
        c[KEPT_CEILING_BYTES] = 13 << 20;
        c[TEXHEAP_GROWTH_REFUSED] = 17;
        c[TEXHEAP_GROWTH_REFUSED_BYTES] = 19 << 20;
        let text = since_line(&c);
        assert!(
            text.contains("2 kept textures dropped for it (11 MB) and 7 for the kept side's ceiling (13 MB), "),
            "{text}"
        );
        assert!(text.contains("17 texture-heap growth requests refused (19 MB requested)"), "{text}");
        assert!(text.starts_with("since the last line: 101 of 100 looks over the target, "), "{text}");
    }

    /// The room of the look with `count`, for the race test: a function of
    /// the count, so a read that pairs one look's count with another's room
    /// shows.
    fn room_of(count: u64) -> u64 {
        (count % 4093 + 1) * ROOM_UNIT
    }

    /// Review on #2203: a reader must never take one look's count with
    /// another look's room. A writer publishes looks whose room is a
    /// function of their count while readers on other threads check every
    /// read against it; one word leaves no state between a look's room and
    /// its count for a reader to fall into.
    #[test]
    fn a_reader_never_pairs_one_looks_count_with_anothers_room() {
        static WORD: AtomicU64 = AtomicU64::new(NO_FIGURES as u64);
        static READING: AtomicUsize = AtomicUsize::new(0);
        static DONE: AtomicBool = AtomicBool::new(false);
        let readers: Vec<_> = (0..3)
            .map(|_| {
                std::thread::spawn(|| {
                    let (mut reads, mut last) = (0u64, 0u64);
                    loop {
                        let (count, room) = read_room(&WORD);
                        reads += 1;
                        if reads == 1 {
                            READING.fetch_add(1, Relaxed);
                        }
                        if count == 0 {
                            assert_eq!(room, None, "before the first look");
                        } else {
                            assert_eq!(room, Some(room_of(count)), "look {count} read with another look's room");
                        }
                        assert!(count >= last, "a look read before one already read");
                        last = count;
                        if DONE.load(Relaxed) {
                            break reads;
                        }
                    }
                })
            })
            .collect();
        // The looks start once every reader has read: on a loaded machine the
        // writer could otherwise publish them all before any reader ran.
        while READING.load(Relaxed) < readers.len() {
            std::thread::yield_now();
        }
        for count in 1..=200_000 {
            publish_room(&WORD, Some(room_of(count)));
        }
        DONE.store(true, Relaxed);
        let reads: u64 = readers.into_iter().map(|r| r.join().expect("a reader held")).sum();
        assert!(reads > 0);
        assert_eq!(read_room(&WORD), (200_000, Some(room_of(200_000))));
    }

    #[test]
    fn copies_are_packed_only_on_an_amd_card_short_of_memory() {
        let gb = |n: u64| n << 30;
        // An 8 GB AMD card (a budget of about 6.5 to 7.4 GB): packed.
        assert!(packs_on(true, false, gb(6) + (512 << 20)));
        assert!(packs_on(true, false, gb(10) - 1));
        // A larger AMD card, and any other vendor's: as before.
        assert!(!packs_on(true, false, gb(10)));
        assert!(!packs_on(true, false, gb(15)));
        assert!(!packs_on(false, false, gb(6)));
        assert!(!packs_on(false, false, gb(23)));
    }

    #[test]
    fn copies_are_not_packed_by_default_under_wine() {
        let gb = |n: u64| n << 30;
        // The same 8 GB AMD card under vkd3d-proton: not measured there, so
        // as before.
        assert!(!packs_on(true, true, gb(6) + (512 << 20)));
        assert!(!packs_on(true, true, gb(10) - 1));
        assert!(!packs_on(false, true, gb(6)));
    }

    #[test]
    fn pack_copies_asked_is_trimmed_one_or_zero_only() {
        // `1` and `0`, the spaces around them gone (cmd keeps the trailing
        // one after `set LARP_PACK_COPIES=1 && ...`).
        for (value, asked) in [("1", true), ("1 ", true), (" 1 ", true), ("0", false), ("0 ", false), (" 0", false)] {
            assert_eq!(pack_copies_asked(Some(value)), Some(asked), "{value:?}");
        }
        // Nothing else is taken: the card's rule decides, as before.
        for value in [None, Some(""), Some("   "), Some("on"), Some("true"), Some("2"), Some("11")] {
            assert_eq!(pack_copies_asked(value), None, "{value:?}");
        }
    }

    #[test]
    fn alias_share_override_accepts_switch_words_and_whitespace() {
        for on in ["1", "true", "TRUE", "on", " yes ", " 1 "] {
            assert_eq!(parse_alias_share_override(Some(OsStr::new(on))), Some(true), "{on:?}");
        }
        for off in ["0", "false", "FALSE", "off", " no ", " 0 "] {
            assert_eq!(parse_alias_share_override(Some(OsStr::new(off))), Some(false), "{off:?}");
        }
        for auto in [None, Some(""), Some("   "), Some("auto"), Some("maybe")] {
            assert_eq!(parse_alias_share_override(auto.map(OsStr::new)), None, "{auto:?}");
        }
    }

    /// What [`share_decision`] answers for a card's budget with healthy commit headroom.
    fn shares(asked: Option<bool>, uma: bool, budget: Option<u64>, wine: bool) -> Option<bool> {
        share_decision(asked, uma, budget, wine, Some(32 << 30)).map(|d| d.share)
    }

    #[test]
    fn alias_pool_shares_below_16_gib_under_wine_and_below_10_gib_natively() {
        let gib = |n: u64| n << 30;
        // Wine: a 12 GiB card (a budget near 10.3 GB, then a full 12) shares.
        assert_eq!(shares(None, false, Some(gib(10) + (300 << 20)), true), Some(true));
        assert_eq!(shares(None, false, Some(gib(12)), true), Some(true));
        assert_eq!(shares(None, false, Some(gib(16) - 1), true), Some(true));
        // Wine: a 16 GB card's budget is under its size (about 15 GiB): shares.
        assert_eq!(shares(None, false, Some(gib(15) + (512 << 20)), true), Some(true));
        // Wine: a budget of 16 GiB and larger does not (a 24 GB card).
        assert_eq!(shares(None, false, Some(gib(16)), true), Some(false));
        assert_eq!(shares(None, false, Some(gib(24)), true), Some(false));
        // Native with healthy commit headroom: 12 GiB does not; the 10 GiB line is as it was.
        assert_eq!(shares(None, false, Some(gib(12)), false), Some(false));
        assert_eq!(shares(None, false, Some(gib(10)), false), Some(false));
        assert_eq!(shares(None, false, Some(gib(10) - 1), false), Some(true));
        assert_eq!(shares(None, false, Some(gib(8)), false), Some(true));
        // No figures and nothing else to go by: undecided.
        assert_eq!(shares(None, false, None, true), None);
        assert_eq!(shares(None, false, None, false), None);
        assert_eq!(share_decision(None, false, None, false, Some(gib(4))), None);
    }

    #[test]
    fn alias_pool_shares_natively_when_live_commit_headroom_is_under_3_gib() {
        let gib = |n: u64| n << 30;
        assert_eq!(SHARE_COMMIT_UNDER, gib(3));
        for budget in [gib(12), gib(16), gib(24)] {
            let under = share_decision(None, false, Some(budget), false, Some(SHARE_COMMIT_UNDER - 1));
            assert_eq!(
                under,
                Some(ShareDecision {
                    share: true,
                    source: ShareSource::CommitHeadroom {
                        headroom: SHARE_COMMIT_UNDER - 1,
                        threshold: SHARE_COMMIT_UNDER,
                    },
                }),
                "budget {budget}"
            );
            let at = share_decision(None, false, Some(budget), false, Some(SHARE_COMMIT_UNDER));
            assert_eq!(
                at,
                Some(ShareDecision {
                    share: false,
                    source: ShareSource::Budget { budget, threshold: SHARE_UNDER },
                }),
                "budget {budget}"
            );
            // Missing commit reading falls back to card budget alone.
            let unknown = share_decision(None, false, Some(budget), false, None);
            assert_eq!(unknown.map(|d| d.share), Some(false), "budget {budget}");
        }
        // Under 10 GiB card budget still reports the card-budget reason even when commit headroom is low.
        assert_eq!(
            share_decision(None, false, Some(gib(8)), false, Some(gib(2))),
            Some(ShareDecision {
                share: true,
                source: ShareSource::Budget { budget: gib(8), threshold: SHARE_UNDER },
            })
        );
        // Wine ignores Windows live commit headroom completely.
        assert_eq!(
            share_decision(None, false, Some(gib(24)), true, Some(gib(1))),
            Some(ShareDecision {
                share: false,
                source: ShareSource::Budget { budget: gib(24), threshold: SHARE_UNDER_WINE },
            })
        );
        assert_eq!(
            share_decision(None, false, Some(gib(12)), true, Some(gib(1))),
            Some(ShareDecision {
                share: true,
                source: ShareSource::Budget { budget: gib(12), threshold: SHARE_UNDER_WINE },
            })
        );
    }

    #[test]
    fn alias_pool_override_wins_both_ways_and_uma_always_shares() {
        let gib = |n: u64| n << 30;
        for wine in [false, true] {
            for commit in [None, Some(0), Some(gib(4)), Some(gib(32))] {
                for budget in [None, Some(gib(8)), Some(gib(12)), Some(gib(24))] {
                    // Asked on or off, whatever the card, the host, commit headroom, or the figures.
                    assert_eq!(
                        share_decision(Some(true), false, budget, wine, commit).map(|d| d.share),
                        Some(true),
                        "{wine} {budget:?} {commit:?}"
                    );
                    assert_eq!(
                        share_decision(Some(false), false, budget, wine, commit).map(|d| d.share),
                        Some(false),
                        "{wine} {budget:?} {commit:?}"
                    );
                    assert_eq!(
                        share_decision(Some(false), true, budget, wine, commit).map(|d| d.share),
                        Some(false),
                        "{wine} {budget:?} {commit:?}"
                    );
                    // A UMA host shares, with or without figures, however large.
                    assert_eq!(
                        share_decision(None, true, budget, wine, commit),
                        Some(ShareDecision { share: true, source: ShareSource::Uma }),
                        "{wine} {budget:?} {commit:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn alias_pool_decision_names_what_decided_it() {
        let gib = |n: u64| n << 30;
        let source = |asked, uma, budget, wine, commit| share_decision(asked, uma, budget, wine, commit).map(|d| d.source);
        assert_eq!(source(Some(true), true, Some(gib(8)), true, Some(gib(1))), Some(ShareSource::Override));
        assert_eq!(source(None, true, Some(gib(24)), false, Some(gib(1))), Some(ShareSource::Uma));
        assert_eq!(
            source(None, false, Some(gib(12)), true, Some(gib(1))),
            Some(ShareSource::Budget { budget: gib(12), threshold: gib(16) })
        );
        assert_eq!(
            source(None, false, Some(gib(12)), false, Some(gib(16))),
            Some(ShareSource::Budget { budget: gib(12), threshold: gib(10) })
        );
        assert_eq!(
            source(None, false, Some(gib(24)), false, Some(gib(2))),
            Some(ShareSource::CommitHeadroom { headroom: gib(2), threshold: gib(3) })
        );
    }

    #[test]
    fn a_series_x_pool_at_1440p_with_dlss_shares_above_one_fifth_of_the_budget() {
        let mib = |n: u64| n << 20;
        // 639 members on a 12 GB RTX 4070 SUPER, 1968x1104 upscaled to 2560x1440.
        assert!(shares_by_need(true, Some(mib(11229)), mib(2774), false, None).is_some());
        assert!(shares_by_need(true, Some(mib(12000)), mib(2400), false, None).is_none());
        assert!(shares_by_need(true, Some(mib(12000)), mib(2400) + 1, false, None).is_some());
        assert!(shares_by_need(true, Some(mib(15200)), mib(2774), false, None).is_none());
        assert!(shares_by_need(false, Some(mib(11229)), mib(2774), false, None).is_none());
    }

    #[test]
    fn a_larger_card_shares_its_pool_only_where_the_pool_takes_much_of_it() {
        let mb = |n: u64| n << 20;
        // A 12 GB NVIDIA card on Windows: at native 4K and at 1440p as a
        // Series X, whatever the budget at the first placement, and at
        // 1080p as a Series S.
        assert!(shares_by_need(true, Some(mb(11323)), mb(5500), false, None).is_some());
        assert!(shares_by_need(true, Some(mb(11323)), mb(3400), false, None).is_some());
        assert!(shares_by_need(true, Some(mb(12200)), mb(3400), false, None).is_some());
        assert!(shares_by_need(true, Some(mb(11323)), mb(1800), false, None).is_none());
        // One of 24 GB has room for the pool at native 4K, on either side of
        // the quarter of its budget that pool comes to (when commit headroom is ample).
        assert!(shares_by_need(true, Some(mb(23400)), mb(5855), true, Some(32 << 30)).is_none());
        assert!(shares_by_need(true, Some(mb(23500)), mb(5855), true, Some(32 << 30)).is_none());
        // A card of 16 GB is under the line the card-budget rule stops at; from
        // that line on, card budget alone does not trigger sharing.
        assert!(shares_by_need(true, Some(mb(15200)), mb(5855), false, None).is_some());
        assert!(shares_by_need(true, Some(mb(16383)), mb(5855), false, None).is_some());
        assert!(shares_by_need(true, Some(mb(16384)), mb(5855), false, None).is_none());
        assert!(shares_by_need(true, Some(mb(16384)), u64::MAX, false, None).is_none());
        // Another vendor's card, or Wine: card-budget rule alone does not trigger.
        assert!(shares_by_need(false, Some(mb(11323)), mb(5500), false, None).is_none());
        assert!(shares_by_need(false, Some(mb(15500)), mb(15000), false, None).is_none());
    }

    #[test]
    fn a_24_gib_card_keeps_a_2_4_gib_pool_separate_with_5_3_gib_of_commit_left() {
        let budget = Some(24 * GB);
        let headroom = Some(53 * GB / 10);
        assert_eq!(share_decision(None, false, budget, false, headroom).map(|d| d.share), Some(false));
        assert_eq!(shares_by_need(true, budget, 24 * GB / 10, true, headroom), None);
    }

    #[test]
    fn high_vram_native_windows_pool_shares_when_live_commit_headroom_is_tight() {
        for by_need in [false, true] {
            for budget in [None, Some(16 * GB), Some(24 * GB)] {
                let reason = |own, left| shares_by_need(by_need, budget, own, true, left);
                // Small enough that only the absolute threshold can decide.
                assert_eq!(reason(GB, Some(3 * GB - 1)), Some("live system commit headroom is under 3 GiB"));
                assert_eq!(reason(GB, Some(3 * GB)), None);
                assert_eq!(reason(2 * GB, Some(4 * GB)), None);
                assert_eq!(
                    reason(2 * GB + 1, Some(4 * GB)),
                    Some("separate allocations would take over 50% of live system commit headroom")
                );
                assert_eq!(reason(5500 * MB, Some(24 * GB)), None);
                assert_eq!(reason(5500 * MB, None), None);
            }
        }
        // Wine or LARP_ALIAS_SHARE=0 never shares via commit headroom.
        assert_eq!(shares_by_need(false, Some(24 * GB), 5500 * MB, false, Some(0)), None);
        assert_eq!(shares_by_need(false, Some(24 * GB), u64::MAX, false, Some(GB)), None);
        for pct in [SHARE_OVER, SHARE_COMMIT_OVER] {
            assert!(over_share_pct(u64::MAX, u64::MAX, pct));
            assert!(!over_share_pct(0, 0, pct));
        }
    }

    #[test]
    fn a_sharing_decision_gives_its_reason_in_words() {
        let gib = |n: u64| n << 30;
        let why = |asked, uma, budget, wine, commit| {
            share_decision(asked, uma, budget, wine, commit).filter(|d| d.share).map(|d| d.source.why())
        };
        assert_eq!(why(Some(true), false, None, false, None), Some("LARP_ALIAS_SHARE"));
        assert_eq!(why(None, true, None, false, None), Some("the card's memory is the system's"));
        assert_eq!(why(None, false, Some(gib(8)), false, Some(gib(32))), Some("the card's budget is under 10 GB"));
        assert_eq!(why(None, false, Some(gib(12)), true, Some(gib(4))), Some("the card's budget is under 16 GB"));
        assert_eq!(
            why(None, false, Some(gib(24)), false, Some(gib(2))),
            Some("live system commit headroom is under 3 GiB")
        );
        // No reason where it does not share: the need of a placement may give one.
        assert_eq!(why(None, false, Some(gib(12)), false, Some(gib(16))), None);
        assert_eq!(why(Some(false), true, Some(gib(8)), true, Some(0)), None);
    }

    const PRESSED: Sample = Sample { refused: 1000, card_over: false };
    const CALM: Sample = Sample { refused: 0, card_over: false };

    fn run(p: &mut Pressure, s: Sample, frames: u32) -> Vec<u32> {
        (0..frames).filter_map(|_| p.step(s)).collect()
    }

    #[test]
    fn far_bands_are_thinned_first_and_the_nearest_last() {
        for level in 0..=MOST_PRESSURE {
            for band in 0..3 {
                assert!(adaptive_drop(level, band) >= adaptive_drop(level, band + 1), "level {level} band {band}");
            }
            if level < MOST_PRESSURE {
                for band in 0..=3 {
                    assert!(adaptive_drop(level, band) <= adaptive_drop(level + 1, band));
                }
            }
        }
        assert_eq!((0..=3).map(|b| adaptive_drop(0, b)).collect::<Vec<_>>(), [0, 0, 0, 0]);
        assert_eq!((0..=3).map(|b| adaptive_drop(1, b)).collect::<Vec<_>>(), [1, 1, 0, 0]);
        assert_eq!((0..=3).map(|b| adaptive_drop(MOST_PRESSURE, b)).collect::<Vec<_>>(), [2, 2, 2, 2]);
    }

    #[test]
    fn a_card_with_room_is_never_thinned() {
        let mut p = Pressure::default();
        assert!(run(&mut p, CALM, 10_000).is_empty());
        assert_eq!(p.level, 0);
    }

    #[test]
    fn refusals_raise_fast_and_calm_lowers_slowly() {
        let mut p = Pressure::default();
        assert_eq!(run(&mut p, PRESSED, RAISE_FRAMES * MOST_PRESSURE), [1, 2, 3, 4]);
        // Held at the most.
        assert!(run(&mut p, PRESSED, 1000).is_empty());
        assert_eq!(run(&mut p, CALM, LOWER_FRAMES - 1), Vec::<u32>::new());
        assert_eq!(run(&mut p, CALM, 1), [3]);
        // The card past its target presses as refusals do.
        let mut q = Pressure::default();
        assert_eq!(run(&mut q, Sample { refused: 0, card_over: true }, RAISE_FRAMES), [1]);
    }

    #[test]
    fn calm_lowers_one_level_per_calm_down_to_zero() {
        let mut p = Pressure::default();
        assert_eq!(run(&mut p, PRESSED, RAISE_FRAMES * MOST_PRESSURE), [1, 2, 3, 4]);
        for level in (0..MOST_PRESSURE).rev() {
            assert!(run(&mut p, CALM, LOWER_FRAMES - 1).is_empty(), "lowered early to {}", p.level);
            assert_eq!(run(&mut p, CALM, 1), [level]);
        }
        assert!(run(&mut p, CALM, 10_000).is_empty());
        assert_eq!(p.level, 0);
    }

    #[test]
    fn a_small_cards_target_leaves_a_thirty_second_of_its_budget() {
        let f = |budget: u64| Figures { budget, system: budget, used: 0 };
        // A 6 GB laptop's budget: 5226 MB, the target 163 MB under it.
        assert_eq!(f(5226 << 20).target() >> 20, 5226 - 5226 / 32 - 1);
        // A small budget keeps the least margin.
        assert_eq!(f(4096 << 20).target(), (4096 - 160) << 20);
        // A large one a thirty-second.
        assert_eq!(f(16 << 30).target(), (16 << 30) - (512 << 20));
    }

    #[test]
    fn the_card_past_its_target_thins_far_bands_only_and_holds() {
        const OVER: Sample = Sample { refused: 0, card_over: true };
        let mut p = Pressure::default();
        // Raised to the card's most and held there, however long.
        assert_eq!(run(&mut p, OVER, 100_000), (1..=CARD_OVER_MOST).collect::<Vec<_>>());
        // Refusals raise past it; the card past its target alone then
        // lowers back to its most, not below.
        let hot = Sample { refused: 5, card_over: true };
        assert_eq!(run(&mut p, hot, RAISE_FRAMES * 2), [3, 4]);
        let levels = run(&mut p, OVER, 1_000_000);
        assert_eq!(levels.last(), Some(&CARD_OVER_MOST));
        assert!(levels.iter().all(|&l| l >= CARD_OVER_MOST));
    }

    #[test]
    fn a_lowering_undone_soon_after_asks_for_a_longer_calm() {
        let mut p = Pressure::default();
        run(&mut p, PRESSED, RAISE_FRAMES * 2);
        assert_eq!(p.level, 2);
        assert_eq!(run(&mut p, CALM, LOWER_FRAMES), [1]);
        // Pressed again at once: a bounce.
        assert_eq!(run(&mut p, PRESSED, RAISE_FRAMES), [2]);
        assert_eq!(p.bounces, 1);
        assert!(run(&mut p, CALM, LOWER_FRAMES * 2 - 1).is_empty());
        assert_eq!(run(&mut p, CALM, 1), [1]);
        // Bounces are bounded.
        for _ in 0..10 {
            run(&mut p, PRESSED, RAISE_FRAMES);
            run(&mut p, CALM, LOWER_FRAMES << MOST_BOUNCES);
        }
        assert!(p.bounces <= MOST_BOUNCES);
    }

    use super::{Figures, SPARE_LEAST, SPARE_MOST, spare_bytes};

    const GB: u64 = 1 << 30;
    const MB: u64 = 1 << 20;

    fn local_sample(budget: u64, used: u64) -> Snapshot {
        Snapshot::from_video_memory([budget, used, 0, 0], 0, Some(false))
    }

    fn figures(budget: u64, used: u64) -> Option<Snapshot> {
        Some(local_sample(budget, used))
    }

    fn target(budget: u64) -> u64 {
        local_sample(budget, 0).local.target()
    }

    #[test]
    fn the_ceiling_is_half_the_room_on_cards_of_4_8_and_16_gib() {
        // The room is the target (the budget less a thirty-second of it, at least 160 MB) less
        // what is in use: 3936, 7936 and 15872 MB, less 3, 6 and 14 GB.
        assert_eq!(spare_bytes(figures(4 * GB, 3 * GB), 0), 432 * MB);
        assert_eq!(spare_bytes(figures(8 * GB, 6 * GB), 0), 896 * MB);
        assert_eq!(spare_bytes(figures(16 * GB, 14 * GB), 0), 768 * MB);
    }

    #[test]
    fn the_ceiling_never_passes_its_most_in_bytes() {
        assert_eq!(spare_bytes(figures(16 * GB, 8 * GB), 0), SPARE_MOST);
        assert_eq!(spare_bytes(figures(16 * GB, 0), 0), SPARE_MOST);
    }

    #[test]
    fn the_ceiling_drops_to_its_least_at_the_target_and_past_it() {
        for budget in [4 * GB, 8 * GB, 16 * GB] {
            for used in [target(budget), target(budget) + 1, budget, 2 * budget] {
                assert_eq!(
                    spare_bytes(figures(budget, used), 0),
                    SPARE_LEAST,
                    "{} GiB card, {} MB in use",
                    budget / GB,
                    used / MB
                );
            }
        }
    }

    #[test]
    fn the_ceiling_is_its_least_with_no_figures() {
        assert_eq!(spare_bytes(None, 0), SPARE_LEAST);
        assert_eq!(spare_bytes(None, 4 * GB), SPARE_LEAST);
    }

    /// Over every use from none to the budget, on cards of 4, 8 and 16 GiB,
    /// the ceiling stays in bytes between its least and its most and never
    /// passes half the room above its least.
    #[test]
    fn the_ceiling_is_bounded_in_bytes_for_every_use() {
        for budget in [4 * GB, 8 * GB, 16 * GB] {
            for used in (0..=budget).step_by(32 << 20) {
                let most = spare_bytes(figures(budget, used), 0);
                let half_room = target(budget).saturating_sub(used) / 2;
                assert!(
                    (SPARE_LEAST..=SPARE_MOST).contains(&most)
                        && most <= half_room.max(SPARE_LEAST),
                    "{} GiB card, {} MB in use: {} MB",
                    budget / GB,
                    used / MB,
                    most / MB
                );
            }
        }
    }

    #[test]
    fn the_heaps_kept_do_not_shrink_their_own_ceiling() {
        let without = spare_bytes(figures(8 * GB, 6 * GB), 0);
        assert_eq!(
            spare_bytes(figures(8 * GB, 6 * GB + without), without),
            without
        );
    }

    /// With the heaps kept at the ceiling, the use stays under the target
    /// wherever half the room is more than the least.
    #[test]
    fn heaps_kept_at_the_ceiling_leave_the_use_under_the_target() {
        for budget in [4 * GB, 8 * GB, 16 * GB] {
            for other in (0..=target(budget)).step_by(32 << 20) {
                let kept = spare_bytes(figures(budget, other), 0);
                if (target(budget) - other) / 2 >= SPARE_LEAST {
                    assert!(
                        other + kept <= target(budget),
                        "{} GiB card, {} MB in use besides the heaps",
                        budget / GB,
                        other / MB
                    );
                }
            }
        }
    }

    #[test]
    fn committed_fallback_in_flight_across_look_refresh_cannot_overshoot_budget() {
        let tracker = crate::admission::Tracker::new();
        let s = local_sample(10 * GB, 8 * GB - 80 * MB);
        let placed = AtomicU64::new(0);

        let guard = tracker.begin_sample();
        let gen0 = guard.finish(true);
        let look0 = reset_placed_word(&placed);

        let in_flight = reserve_committed_card_with(&tracker, &placed, || (Some(s), look0, gen0), 64 * MB)
            .expect("first 64 MiB fits within 80 MiB room");

        // Refresh runs while the committed fallback is still in flight (not yet in DXGI used).
        let gen1 = tracker.begin_sample().finish(true);
        let look1 = reset_placed_word(&placed);

        let second = reserve_committed_card_with(&tracker, &placed, || (Some(s), look1, gen1), 32 * MB);
        assert!(
            second.is_none(),
            "second 32 MiB must not overshoot 8 GiB cap while 64 MiB is in flight across refresh"
        );

        let optional_placed =
            reserve_place_with_pending(&placed, || (Some(s), look1), || tracker.pending_pair(), 32 * MB);
        assert!(
            optional_placed.is_none(),
            "placed reservation must also see pre-driver committed bytes across refresh"
        );

        // Failing driver creation releases exact 64 MiB so 32 MiB fits cleanly afterward.
        drop(in_flight);
        assert!(
            reserve_committed_card_with(&tracker, &placed, || (Some(s), look1, gen1), 32 * MB).is_some()
        );
    }

    #[test]
    fn may_grow_at_accounts_pending_card_and_fails_closed_on_overflow() {
        let f = Figures { budget: 10 * GB, system: 10 * GB, used: 9 * GB };
        let target = f.target();
        let room = target - f.used;
        assert!(may_grow_at(f, room / 2, room / 2, 0));
        assert!(!may_grow_at(f, room / 2, room / 2, 1));
        assert!(!may_grow_at(f, u64::MAX, 0, 1));
        assert!(!may_grow_at(f, 0, u64::MAX, 1));
        assert!(!may_grow_at(f, 0, 0, u64::MAX));
    }

    #[test]
    fn reserve_place_with_pending_respects_committed_card_and_pc_spill() {
        let s = Snapshot::from_video_memory([8 * GB, 6 * GB, 1000 * MB, 900 * MB], 0, Some(false));
        let placed = AtomicU64::new(0);
        assert!(
            reserve_place_with_pending(&placed, || (Some(s), 0), || (0, 50 * MB), 32 * MB).is_none(),
            "50 MiB pending PC bytes make shared segment tight and block placement past 75%"
        );
        assert_eq!(placed.load(Relaxed), 0);
    }

    #[test]
    fn committed_card_copy_respects_copy_cap_pressure_and_pending_spill() {
        let tracker = crate::admission::Tracker::new();
        let placed = AtomicU64::new(0);
        let s = Snapshot::from_video_memory([8 * GB, 6 * GB, 1000 * MB, 900 * MB], 0, Some(false));
        let cap = copies_placeable_cap_for(s.local, crate::shadow::COPIES_PLACEABLE_MOST);
        let copies = AtomicU64::new(cap - 64 * MB);

        // 1. Pressure >= MOST_PRESSURE refuses immediately without touching copies or tracker.
        assert!(
            reserve_committed_card_copy_with(
                &tracker,
                &placed,
                &copies,
                || (Some(s), 0, 0),
                64 * MB,
                64 * MB,
                MOST_PRESSURE,
            )
            .is_none()
        );
        assert_eq!(copies.load(Relaxed), cap - 64 * MB);
        assert_eq!(tracker.pending_bytes(crate::hostmem::Place::Card), 0);

        // 2. Stale sample_gen / OverBudget both refund `copies`.
        let pc_pending = tracker
            .begin_committed_buffer(crate::hostmem::Place::Pc, 50 * MB)
            .expect("pc pending reserves");
        let mut stale = true;
        assert!(
            reserve_committed_card_copy_with(
                &tracker,
                &placed,
                &copies,
                || {
                    let was_stale = std::mem::take(&mut stale);
                    (Some(s), 0, if was_stale { 99 } else { 0 })
                },
                32 * MB,
                32 * MB,
                0,
            )
            .is_none(),
            "50 MiB pending PC makes shared segment tight at 75% and blocks copy past 75%"
        );
        assert_eq!(copies.load(Relaxed), cap - 64 * MB);
        assert_eq!(tracker.pending_bytes(crate::hostmem::Place::Card), 0);
        drop(pc_pending);

        // 3. Admits up to copy cap, keeps placed_since untouched (no double charge), and refunds on drop.
        let (res, charge) = reserve_committed_card_copy_with(
            &tracker,
            &placed,
            &copies,
            || (Some(s), 0, 0),
            64 * MB,
            64 * MB,
            0,
        )
        .expect("64 MiB fits under copy cap and 80% placement cap");
        assert_eq!(placed.load(Relaxed) & PLACED_UNITS_MASK, 0);
        assert_eq!(copies.load(Relaxed), cap);
        assert_eq!(tracker.pending_bytes(crate::hostmem::Place::Card), 64 * MB);
        assert!(
            reserve_committed_card_copy_with(
                &tracker,
                &placed,
                &copies,
                || (Some(s), 0, 0),
                1,
                1,
                0,
            )
            .is_none()
        );
        drop((res, charge));
        assert_eq!(copies.load(Relaxed), cap - 64 * MB);
        assert_eq!(tracker.pending_bytes(crate::hostmem::Place::Card), 0);
    }

    #[test]
    fn committed_card_hot_respects_pending_card_and_rolls_back_both_guards() {
        use std::sync::atomic::Ordering::SeqCst;
        use std::sync::{Arc, Mutex, TryLockError, Weak};

        struct Probe {
            hot_inflight: Arc<Mutex<u64>>,
            carded: Arc<Mutex<Vec<Weak<Probe>>>>,
            drops: Arc<AtomicUsize>,
            saw_lock_held: Arc<AtomicBool>,
        }

        impl Drop for Probe {
            fn drop(&mut self) {
                if matches!(self.hot_inflight.try_lock(), Err(TryLockError::WouldBlock))
                    || matches!(self.carded.try_lock(), Err(TryLockError::WouldBlock))
                {
                    self.saw_lock_held.store(true, SeqCst);
                }
                self.drops.fetch_add(1, SeqCst);
            }
        }

        let tracker = crate::admission::Tracker::new();
        let placed = AtomicU64::new(0);
        let hot_inflight = Arc::new(Mutex::new(0u64));
        let carded: Arc<Mutex<Vec<Weak<Probe>>>> = Arc::new(Mutex::new(Vec::new()));
        let drops = Arc::new(AtomicUsize::new(0));
        let saw_lock_held = Arc::new(AtomicBool::new(false));
        let budget = 8 * GB;
        let s = local_sample(budget, budget - 96 * MB);

        // 1. In-flight fallback in `admission::Tracker` constrains hot admission under `budget`.
        let fallback = tracker
            .begin_committed_buffer(crate::hostmem::Place::Card, 64 * MB)
            .expect("64 MiB card fallback");
        assert!(
            reserve_committed_card_hot_with_keep(
                &tracker,
                &placed,
                &*hot_inflight,
                || (Some(s), 0, 0),
                64 * MB,
                64 * MB,
                |_: &mut Vec<()>| 0,
            )
            .is_none(),
            "64 MiB fallback + 64 MiB hot would overshoot 96 MiB remaining below budget"
        );
        assert_eq!(tracker.pending_bytes(crate::hostmem::Place::Card), 64 * MB);
        assert_eq!(*hot_inflight.lock().unwrap(), 0);
        drop(fallback);

        // 2. Cap refusal drops `keep_alive` off both locks and rolls back `tracker` + `hot_inflight`.
        let cap8 = hot_copy_cap(budget);
        let probe = Arc::new(Probe {
            hot_inflight: Arc::clone(&hot_inflight),
            carded: Arc::clone(&carded),
            drops: Arc::clone(&drops),
            saw_lock_held: Arc::clone(&saw_lock_held),
        });
        *carded.lock().unwrap() = vec![Arc::downgrade(&probe)];
        let mut ext = Some(probe);
        assert!(
            reserve_committed_card_hot_with_keep(
                &tracker,
                &placed,
                &*hot_inflight,
                || (Some(s), 0, 0),
                64 * MB,
                64 * MB,
                |keep_alive| {
                    crate::shadow::collect_hot_card_bytes(&carded, keep_alive, |_| {
                        ext.take();
                        cap8
                    })
                },
            )
            .is_none()
        );
        assert_eq!(drops.load(SeqCst), 1);
        assert!(!saw_lock_held.load(SeqCst));
        assert_eq!(tracker.pending_bytes(crate::hostmem::Place::Card), 0);
        assert_eq!(*hot_inflight.lock().unwrap(), 0);
        assert_eq!(placed.load(Relaxed) & PLACED_UNITS_MASK, 0);

        // 3. Unwind during `hot_bytes` unlocks both mutexes, drops `keep_alive`, and rolls back `tracker`.
        let probe2 = Arc::new(Probe {
            hot_inflight: Arc::clone(&hot_inflight),
            carded: Arc::clone(&carded),
            drops: Arc::clone(&drops),
            saw_lock_held: Arc::clone(&saw_lock_held),
        });
        *carded.lock().unwrap() = vec![Arc::downgrade(&probe2)];
        let mut ext2 = Some(probe2);
        let unwound = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _ = reserve_committed_card_hot_with_keep(
                &tracker,
                &placed,
                &*hot_inflight,
                || (Some(s), 0, 0),
                64 * MB,
                64 * MB,
                |keep_alive| {
                    crate::shadow::collect_hot_card_bytes(&carded, keep_alive, |_| {
                        ext2.take();
                        panic!("simulated panic in hot_bytes")
                    })
                },
            );
        }));
        assert!(unwound.is_err());
        assert_eq!(drops.load(SeqCst), 2);
        assert!(!saw_lock_held.load(SeqCst));
        assert_eq!(tracker.pending_bytes(crate::hostmem::Place::Card), 0);
    }

    #[test]
    fn hot_copy_cap_scales_with_budget_between_least_and_most() {
        assert_eq!(CARD_HOT_LEAST, 256 << 20);
        assert_eq!(CARD_HOT_MOST, 768 << 20);
        // 4 GiB card clamps to CARD_HOT_LEAST (256 MiB).
        assert_eq!(hot_copy_cap(4 * GB), CARD_HOT_LEAST);
        // 8 GiB card scales cleanly to 512 MiB (budget / 16).
        assert_eq!(hot_copy_cap(8 * GB), 512 << 20);
        // 12 GiB card scales to 768 MiB (budget / 16 == CARD_HOT_MOST).
        assert_eq!(hot_copy_cap(12 * GB), CARD_HOT_MOST);
        // 16–32 GiB cards saturate at CARD_HOT_MOST (768 MiB).
        assert_eq!(hot_copy_cap(16 * GB), CARD_HOT_MOST);
        assert_eq!(hot_copy_cap(24 * GB), CARD_HOT_MOST);
        assert_eq!(hot_copy_cap(32 * GB), CARD_HOT_MOST);
        // Unknown (0) budget falls back to CARD_HOT_MOST.
        assert_eq!(hot_copy_cap(0), CARD_HOT_MOST);
    }

    #[test]
    fn may_place_hot_at_permits_between_target_and_budget_and_never_exceeds_budget() {
        let f8 = Figures { budget: 8 * GB, system: 8 * GB, used: 0 };
        let cap8 = hot_copy_cap(8 * GB);
        assert_eq!(cap8, 512 << 20);
        let over_target = Figures { used: f8.target() + (16 << 20), ..f8 };
        let over_target_snap = local_sample(f8.budget, over_target.used);

        // Cold placement is blocked past 80% / target, while hot placement is permitted
        // between target() and budget up to hot_copy_cap(budget) when used + placed + bytes <= budget.
        assert!(!may_place_at(over_target_snap, 0, 64 * MB, 0, 0));
        assert!(may_place_hot_at(over_target, 0, 64 * MB, 0));
        assert!(may_place_hot_at(over_target, 0, 64 * MB, cap8 - 64 * MB));
        // Refuses once hot_used + bytes > hot_copy_cap or hot_used >= hot_copy_cap.
        assert!(!may_place_hot_at(over_target, 0, 64 * MB + 1, cap8 - 64 * MB));
        assert!(!may_place_hot_at(over_target, 0, 1, cap8));

        // Hard invariant: NEVER exceed adapter budget (used + placed + bytes <= budget).
        let near_budget = Figures { used: f8.budget - 32 * MB, ..f8 };
        assert!(may_place_hot_at(near_budget, 0, 32 * MB, 0));
        assert!(!may_place_hot_at(near_budget, 0, 32 * MB + 1, 0));
        assert!(!may_place_hot_at(near_budget, 16 * MB, 32 * MB, 0));

        let at_budget = Figures { used: f8.budget, ..f8 };
        assert!(!may_place_hot_at(at_budget, 0, 64 * MB, 0));
        assert!(!may_place_hot_at(at_budget, 0, 1, 0));

        let over_budget = Figures { used: f8.budget + 1, ..f8 };
        assert!(!may_place_hot_at(over_budget, 0, 1, 0));
        assert!(!may_place_hot_at(over_budget, 0, 0, 0));

        // Overflow safety.
        assert!(!may_place_hot_at(over_target, u64::MAX, 1, 0));
        assert!(!may_place_hot_at(over_target, 0, 1, u64::MAX));

        // hot_copy_limit_for enforces 0 when over budget, scaled cap when <= budget.
        assert_eq!(hot_copy_limit_for(Some(over_target)), cap8);
        assert_eq!(hot_copy_limit_for(Some(at_budget)), cap8);
        assert_eq!(hot_copy_limit_for(Some(over_budget)), 0);
        assert_eq!(hot_copy_limit_for(None), CARD_HOT_MOST);
        assert_eq!(hot_copy_limit_for(Some(Figures { budget: 0, system: 0, used: GB })), CARD_HOT_MOST);
    }

    #[test]
    fn large_gpu_under_target_matches_baseline_cold_placement_and_no_shed() {
        let card_most = 1024 * MB;
        let mapped_most = 4096 * MB;
        let placeable_most = card_most + mapped_most;

        for budget in [15 * GB + 256 * MB, 16 * GB, 24 * GB, 32 * GB] {
            let f = Figures { budget, system: budget, used: budget / 2 };
            let s = local_sample(budget, f.used);
            assert_eq!(copies_card_cap_for(f, card_most), card_most);
            assert_eq!(copies_mapped_cap_for(f, mapped_most), mapped_most);
            assert_eq!(copies_placeable_cap_for(f, placeable_most), placeable_most);
            assert_eq!(copies_shed_target_for(Some(f), 0), 0);
            assert!(may_place_at(s, 0, 64 * MB, 0, placeable_most - 64 * MB));
            // Exact 80% placement cap parity with 390b460b when used <= target().
            let cap80 = budget / 10 * 8;
            let at_80 = local_sample(budget, cap80 - 64 * MB);
            assert!(may_place_at(at_80, 0, 64 * MB, 0, 0));
            assert!(!may_place_at(at_80, 0, 64 * MB + 1, 0, 0));
        }
    }

    #[test]
    fn cold_copies_pressure_caps_and_shed_target_behave_cleanly_on_small_cards() {
        let small = Figures { budget: 4 * GB, system: 4 * GB, used: 0 };
        let card_most = 1024 * MB;
        let mapped_most = 4096 * MB;
        let placeable_most = card_most + mapped_most;

        assert_eq!(copies_card_cap_for(small, card_most), small.target() / 4);
        assert_eq!(copies_mapped_cap_for(small, mapped_most), small.target() / 10 * 3);
        assert_eq!(copies_placeable_cap_for(small, placeable_most), small.target() / 10 * 4);
        assert!(copies_card_cap_for(small, card_most) < card_most);
        assert!(copies_mapped_cap_for(small, mapped_most) < mapped_most);
        assert!(copies_placeable_cap_for(small, placeable_most) < placeable_most);

        let cap = copies_placeable_cap_for(small, placeable_most);
        let small_snap = local_sample(4 * GB, 0);
        assert!(may_place_at(small_snap, 0, 64 * MB, 0, cap - 64 * MB));
        assert!(!may_place_at(small_snap, 0, 64 * MB + 1, 0, cap - 64 * MB));

        // copies_blocked_at blocks past budget or at MOST_PRESSURE.
        let f8 = Figures { budget: 8 * GB, system: 8 * GB, used: 0 };
        assert!(!copies_blocked_at(Figures { used: f8.target(), ..f8 }, 0));
        assert!(!copies_blocked_at(Figures { used: f8.budget, ..f8 }, CARD_OVER_MOST));
        assert!(copies_blocked_at(Figures { used: f8.budget + 1, ..f8 }, 0));
        assert!(copies_blocked_at(f8, MOST_PRESSURE));

        // Shed target scales with overrun past target and pressure >= CARD_OVER_MOST.
        assert_eq!(copies_shed_target_for(Some(Figures { used: f8.target(), ..f8 }), 0), 0);
        assert_eq!(copies_shed_target_for(Some(Figures { used: f8.target(), ..f8 }), CARD_OVER_MOST), 64 * MB);
        assert_eq!(copies_shed_target_for(Some(Figures { used: f8.target() + 16 * MB, ..f8 }), 0), 64 * MB);
        assert_eq!(copies_shed_target_for(Some(Figures { used: f8.target() + 200 * MB, ..f8 }), 0), 200 * MB);
        assert_eq!(copies_shed_target_for(Some(Figures { used: f8.target() + 900 * MB, ..f8 }), 0), 512 * MB);
        assert_eq!(copies_shed_target_for(None, CARD_OVER_MOST), 64 * MB);
        assert_eq!(copies_shed_target_for(None, 0), 0);
    }

    #[test]
    fn hot_reservation_tracks_placed_bytes_and_refunds_on_release() {
        let placed = AtomicU64::new(0);
        let hot_inflight = Mutex::new(0u64);
        let budget = 8 * GB;
        let s = local_sample(budget, budget - 96 * MB);
        let reserve_hot = |bytes, hot_bytes| {
            reserve_place_hot_with(&placed, &hot_inflight, || (Some(s), 0), bytes, || hot_bytes)
        };

        let r1 = reserve_hot(64 * MB, 0).expect("64 MiB fits within 96 MiB remaining below budget");
        assert_eq!(*hot_inflight.lock().unwrap(), 64 * MB);
        // Second 64 MiB would push used + placed + bytes over budget -> refused without leaking hot_inflight.
        assert!(reserve_hot(64 * MB, 0).is_none());
        assert_eq!(*hot_inflight.lock().unwrap(), 64 * MB);
        // 32 MiB fits right up to budget.
        let r2 = reserve_hot(32 * MB, 0).expect("32 MiB hits budget exactly");
        assert_eq!(*hot_inflight.lock().unwrap(), 96 * MB);
        assert!(reserve_hot(4096, 0).is_none());
        assert_eq!(*hot_inflight.lock().unwrap(), 96 * MB);

        drop(r1);
        drop(r2);
        assert_eq!(placed.load(Relaxed) & PLACED_UNITS_MASK, 0);
        assert_eq!(*hot_inflight.lock().unwrap(), 0);
    }

    #[test]
    fn hot_reservation_serializes_cap_check_and_retries_stale_look() {
        use std::sync::atomic::AtomicUsize;

        // 1. Cap refusal refunds `placed` and preserves any existing `hot_inflight`.
        let placed = AtomicU64::new(0);
        let hot_inflight = Mutex::new(0u64);
        let budget = 8 * GB;
        let cap8 = hot_copy_cap(budget);
        let s = local_sample(budget, budget - 128 * MB);
        let held = reserve_place_hot_with(&placed, &hot_inflight, || (Some(s), 0), 32 * MB, || 0)
            .expect("32 MiB fits");
        assert_eq!(*hot_inflight.lock().unwrap(), 32 * MB);

        let calls = AtomicUsize::new(0);
        let res = reserve_place_hot_with(&placed, &hot_inflight, || (Some(s), 0), 64 * MB, || {
            calls.fetch_add(1, Relaxed);
            cap8 - 64 * MB
        });
        assert!(
            res.is_none(),
            "committed (cap - 64 MiB) + inflight (32 MiB) + req (64 MiB) must refuse and refund placed"
        );
        assert_eq!(calls.load(Relaxed), 1);
        assert_eq!(
            placed.load(Relaxed) & PLACED_UNITS_MASK,
            (32 * MB) / PLACED_UNIT,
            "refused hot reservation must refund its own placed units without touching held"
        );
        assert_eq!(*hot_inflight.lock().unwrap(), 32 * MB);
        drop(held);
        assert_eq!(placed.load(Relaxed) & PLACED_UNITS_MASK, 0);
        assert_eq!(*hot_inflight.lock().unwrap(), 0);

        // 2. Outer stale-look retry on the no-figures path: attempt 1 sees
        //    stale look 0 (retries without locking hot_inflight / hot_bytes),
        //    attempt 2 sees live look 1 with hot_bytes = CARD_HOT_MOST -> must refuse cleanly.
        let placed_nf = AtomicU64::new(1 << PLACED_UNITS_BITS);
        let hot_inflight_nf = Mutex::new(0u64);
        let mut snap_calls = 0usize;
        let hot_calls = AtomicUsize::new(0);
        let res_nf = reserve_place_hot_with(
            &placed_nf,
            &hot_inflight_nf,
            || {
                let look = if snap_calls == 0 { 0 } else { 1 };
                snap_calls += 1;
                (None, look)
            },
            64 * MB,
            || {
                hot_calls.fetch_add(1, Relaxed);
                CARD_HOT_MOST
            },
        );
        assert!(res_nf.is_none(), "stale-look retry must refuse at CARD_HOT_MOST");
        assert_eq!(snap_calls, 2);
        assert_eq!(hot_calls.load(Relaxed), 1);
        assert_eq!(*hot_inflight_nf.lock().unwrap(), 0);
    }

    #[test]
    fn hot_reservation_unwind_and_stale_look_rollback_refund_both_counters() {
        let placed = AtomicU64::new(0);
        let hot_inflight = Mutex::new(0u64);
        let budget = 8 * GB;
        let s = local_sample(budget, budget - 96 * MB);

        // 1. Panic unwind while holding an uncommitted `HotPlaceReservation`
        //    must refund BOTH `PLACED_SINCE` and `HOT_INFLIGHT_BYTES`.
        let res = reserve_place_hot_with(&placed, &hot_inflight, || (Some(s), 0), 64 * MB, || 0)
            .expect("64 MiB fits");
        assert_eq!(placed.load(Acquire) & PLACED_UNITS_MASK, (64 * MB) / PLACED_UNIT);
        assert_eq!(*hot_inflight.lock().unwrap(), 64 * MB);

        let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || {
            let _guard = res;
            panic!("simulated allocation/publication unwind");
        }));
        assert!(panicked.is_err());
        assert_eq!(
            placed.load(Acquire) & PLACED_UNITS_MASK,
            0,
            "unwind must refund PLACED_SINCE"
        );
        assert_eq!(
            *hot_inflight.lock().unwrap(),
            0,
            "unwind must refund HOT_INFLIGHT_BYTES"
        );

        // Subsequent 64 MiB reservation succeeds cleanly after rollback.
        let r_after = reserve_place_hot_with(&placed, &hot_inflight, || (Some(s), 0), 64 * MB, || 0)
            .expect("64 MiB must fit again after unwind rollback");

        // 2. Generation-aware rollback: if the look advances and look 1 reserves
        //    32 MiB before the stale look 0 reservation unwinds/drops, look 1's
        //    PLACED_SINCE units remain intact while look 0's HOT_INFLIGHT_BYTES
        //    claim is still refunded.
        let look1 = reset_placed_word(&placed);
        let r_look1 = reserve_place_hot_with(&placed, &hot_inflight, || (Some(s), look1), 32 * MB, || 0)
            .expect("32 MiB fits in look 1");
        assert_eq!(placed.load(Acquire) & PLACED_UNITS_MASK, (96 * MB) / PLACED_UNIT);
        assert_eq!(*hot_inflight.lock().unwrap(), 96 * MB);

        let stale_panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || {
            let _stale_guard = r_after;
            panic!("simulated stale-look unwind");
        }));
        assert!(stale_panicked.is_err());
        assert_eq!(
            placed.load(Acquire) & PLACED_UNITS_MASK,
            (32 * MB) / PLACED_UNIT,
            "stale look 0 unwind must not subtract look 1 PLACED_SINCE units"
        );
        assert_eq!(
            *hot_inflight.lock().unwrap(),
            32 * MB,
            "stale look 0 unwind must still refund its HOT_INFLIGHT_BYTES claim"
        );

        r_look1.commit_hot();
        assert_eq!(
            placed.load(Acquire) & PLACED_UNITS_MASK,
            (32 * MB) / PLACED_UNIT,
            "commit_hot keeps look 1 PLACED_SINCE units active"
        );
        assert_eq!(*hot_inflight.lock().unwrap(), 0, "commit_hot releases HOT_INFLIGHT_BYTES");
    }

    #[test]
    fn concurrent_hot_reservations_cannot_overshoot_hot_copy_cap() {
        use std::sync::{Arc, Barrier};
        use std::thread;

        let budget = 8 * GB;
        let cap8 = hot_copy_cap(budget);
        assert_eq!(cap8, 512 * MB);
        // 512 MiB headroom below total budget (enough for two 64 MiB copies),
        // but 448 MiB already hot in CARDED leaves only 64 MiB under hot_copy_cap.
        let s = local_sample(budget, budget - 512 * MB);

        // Run multiple rounds where BOTH callers start from zero inflight and
        // immediately execute the unrestricted handoff (`CARDED` push ->
        // `commit_hot`, returning inflight to 0), directly stressing the ABA
        // interleaving against `hot_copy_cap`.
        for round in 0..32 {
            let placed = Arc::new(AtomicU64::new(0));
            let hot_inflight = Arc::new(Mutex::new(0u64));
            let carded_hot = Arc::new(Mutex::new(448 * MB));
            let start_barrier = Arc::new(Barrier::new(2));

            let winners: usize = thread::scope(|scope| {
                let mut handles = Vec::new();
                for _ in 0..2 {
                    let placed = &*placed;
                    let hot_inflight = &*hot_inflight;
                    let carded_hot = &*carded_hot;
                    let start_barrier = &*start_barrier;
                    handles.push(scope.spawn(move || {
                        start_barrier.wait();
                        let Some(res) = reserve_place_hot_with(
                            placed,
                            hot_inflight,
                            || (Some(s), 0),
                            64 * MB,
                            || *carded_hot.lock().unwrap(),
                        ) else {
                            return false;
                        };
                        // Unrestricted production handoff: register in CARDED, then commit_hot().
                        *carded_hot.lock().unwrap() += 64 * MB;
                        res.commit_hot();
                        true
                    }));
                }
                handles
                    .into_iter()
                    .map(|h| usize::from(h.join().expect("thread")))
                    .sum()
            });

            assert_eq!(
                winners, 1,
                "round {round}: at most one 64 MiB hot reservation may succeed from 448 MiB under 512 MiB cap"
            );
            assert_eq!(
                *carded_hot.lock().unwrap(),
                512 * MB,
                "round {round}: committed hot bytes must never overshoot 512 MiB cap"
            );
            assert_eq!(
                *hot_inflight.lock().unwrap(),
                0,
                "round {round}: inflight bytes must return to 0 after commit"
            );
            assert_eq!(
                placed.load(Acquire) & PLACED_UNITS_MASK,
                (64 * MB) / PLACED_UNIT,
                "round {round}: refused caller must refund its placed reservation"
            );
        }

        // Rollback path: dropping an uncommitted reservation refunds BOTH counters
        // and allows a subsequent 64 MiB reservation; after commit_hot, further
        // 64 MiB reservations are refused while placed stays at 64 MiB.
        let placed = AtomicU64::new(0);
        let hot_inflight = Mutex::new(0u64);
        let carded_hot = Mutex::new(448 * MB);
        let res = reserve_place_hot_with(&placed, &hot_inflight, || (Some(s), 0), 64 * MB, || {
            *carded_hot.lock().unwrap()
        })
        .expect("64 MiB fits");
        drop(res);
        assert_eq!(placed.load(Acquire) & PLACED_UNITS_MASK, 0);
        assert_eq!(*hot_inflight.lock().unwrap(), 0);

        let res = reserve_place_hot_with(&placed, &hot_inflight, || (Some(s), 0), 64 * MB, || {
            *carded_hot.lock().unwrap()
        })
        .expect("64 MiB must fit again after rollback refund");
        assert_eq!(*hot_inflight.lock().unwrap(), 64 * MB);
        *carded_hot.lock().unwrap() += 64 * MB;
        res.commit_hot();
        assert_eq!(*hot_inflight.lock().unwrap(), 0);
        assert_eq!(*carded_hot.lock().unwrap(), 512 * MB);
        assert!(
            reserve_place_hot_with(&placed, &hot_inflight, || (Some(s), 0), 64 * MB, || {
                *carded_hot.lock().unwrap()
            })
            .is_none(),
            "once registered in CARDED at 512 MiB cap, further hot reservations must be refused"
        );
        assert_eq!(placed.load(Acquire) & PLACED_UNITS_MASK, (64 * MB) / PLACED_UNIT);
        assert_eq!(*hot_inflight.lock().unwrap(), 0);
    }

    #[test]
    fn loom_hot_pending_survives_generation_wrap_and_commit_until_sampled() {
        loom::model(|| {
            use loom::sync::{Arc, Mutex, atomic::AtomicU64};
            use loom::thread;

            let budget = 8 * GB;
            let s = local_sample(budget, budget - 64 * MB);
            let placed = Arc::new(AtomicU64::new(PLACED_LOOK_MASK << PLACED_UNITS_BITS));
            let inflight = Arc::new(Mutex::new(0));
            let held = reserve_place_hot_with(
                &*placed, &*inflight, || (Some(s), PLACED_LOOK_MASK), 64 * MB, || 0,
            ).expect("first allocation fits");
            let look = reset_placed_word(&*placed);
            assert_eq!(look, 0, "generation wrapped while allocation was pending");
            let p = placed.clone();
            let h = inflight.clone();
            let rival = thread::spawn(move || {
                reserve_place_hot_with(&*p, &*h, || (Some(s), look), 1, || 0).is_some()
            });
            held.commit_hot();
            assert!(!rival.join().unwrap(), "the sample cannot include the outstanding allocation");
            assert_eq!(*inflight.lock().unwrap(), 0);
            assert_eq!(placed.load_acquire(), 64 * MB / PLACED_UNIT);
            let next = reset_placed_word(&*placed);
            assert!(reserve_place_hot_with(&*placed, &*inflight, || (Some(s), next), 64 * MB, || 0).is_some());
        });
    }

    #[test]
    fn loom_cold_card_and_mapped_window_compete_for_one_copy_charge() {
        loom::model(|| {
            use loom::sync::{Arc, atomic::AtomicU64, mpsc};
            use loom::thread;

            let s = local_sample(8 * GB, 0);
            let cap = copies_placeable_cap_for(s.local, crate::shadow::COPIES_PLACEABLE_MOST);
            let base = cap - 64 * MB;
            let copies = Arc::new(AtomicU64::new(base));
            let placed = Arc::new(AtomicU64::new(0));
            let p = placed.clone();
            let c = copies.clone();
            // Neither charge can be returned until both callers have tried.
            let (done, wait) = mpsc::channel();
            let card = thread::spawn(move || {
                let result = reserve_copy_with(&*p, &*c, || (Some(s), 0), 64 * MB, 0);
                wait.recv().unwrap();
                if let Some((res, _charge)) = result {
                    release_place_word(&*p, res);
                    true
                } else {
                    false
                }
            });
            let window = reserve_copy_with(&*placed, &*copies, || (Some(s), 0), 64 * MB, 0);
            done.send(()).unwrap();
            assert_ne!(card.join().unwrap(), window.is_some(), "exactly one copy fits");
            if let Some((res, _charge)) = window {
                release_place_word(&*placed, res);
            }
            assert_eq!(placed.load_acquire(), 0);
            assert_eq!(copies.load_acquire(), base);
        });
    }

    #[test]
    fn cold_copy_refunds_failed_and_stale_admissions_and_counts_live_hot_copies() {
        let placed = AtomicU64::new(0);
        let s = local_sample(8 * GB, 0);
        let cap = copies_placeable_cap_for(s.local, crate::shadow::COPIES_PLACEABLE_MOST);
        let copies = AtomicU64::new(cap - 64 * MB);
        let hot = charge_copy(&copies, 64 * MB, crate::shadow::COPIES_PLACEABLE_MOST).unwrap();
        assert!(reserve_copy_with(&placed, &copies, || (Some(s), 0), 1, 0).is_none());
        drop(hot);
        let full = local_sample(8 * GB, 8 * GB);
        assert!(reserve_copy_with(&placed, &copies, || (Some(full), 0), 64 * MB, 0).is_none());
        let look = reset_placed_word(&placed);
        let mut stale = true;
        let (res, live) = reserve_copy_with(&placed, &copies, || {
            let old = std::mem::take(&mut stale);
            (Some(s), if old { 0 } else { look })
        }, 64 * MB, 0).expect("failed and stale attempts both refunded their charge");
        commit_place_word(&placed, res);
        let next = reset_placed_word(&placed);
        assert!(reserve_copy_with(&placed, &copies, || (Some(s), next), 1, 0).is_none());
        drop(live);
        assert_eq!(copies.load(Relaxed), cap - 64 * MB);
    }

    #[test]
    fn loom_hot_reservation_handoff_never_overshoots_hot_copy_cap() {
        loom::model(|| {
            use loom::sync::{Arc, Mutex, atomic::AtomicU64};
            use loom::thread;

            let budget = 8 * GB;
            let s = local_sample(budget, budget - 512 * MB);
            let placed = Arc::new(AtomicU64::new(0));
            let hot_inflight = Arc::new(Mutex::new(0u64));
            let carded_hot = Arc::new(Mutex::new(448 * MB));

            // Both callers start from zero inflight and perform unrestricted
            // reserve -> CARDED push -> commit_hot() (inflight returns to 0),
            // covering the exact ABA interleaving under exhaustive Loom exploration.
            let p1 = Arc::clone(&placed);
            let h1 = Arc::clone(&hot_inflight);
            let c1 = Arc::clone(&carded_hot);
            let t1 = thread::spawn(move || {
                let Some(res) = reserve_place_hot_with(
                    &*p1,
                    &*h1,
                    || (Some(s), 0),
                    64 * MB,
                    || *c1.lock().unwrap(),
                ) else {
                    return false;
                };
                *c1.lock().unwrap() += 64 * MB;
                res.commit_hot();
                true
            });

            let p2 = Arc::clone(&placed);
            let h2 = Arc::clone(&hot_inflight);
            let c2 = Arc::clone(&carded_hot);
            let t2 = thread::spawn(move || {
                let Some(res) = reserve_place_hot_with(
                    &*p2,
                    &*h2,
                    || (Some(s), 0),
                    64 * MB,
                    || *c2.lock().unwrap(),
                ) else {
                    return false;
                };
                *c2.lock().unwrap() += 64 * MB;
                res.commit_hot();
                true
            });

            let won1 = t1.join().expect("t1");
            let won2 = t2.join().expect("t2");
            assert_eq!(
                usize::from(won1) + usize::from(won2),
                1,
                "concurrent hot reservations from zero inflight must never overshoot hot_copy_cap"
            );
            assert_eq!(*carded_hot.lock().unwrap(), 512 * MB);
            assert_eq!(*hot_inflight.lock().unwrap(), 0);
            assert_eq!(placed.load_acquire() & PLACED_UNITS_MASK, (64 * MB) / PLACED_UNIT);
        });
    }

    #[test]
    fn hot_reservation_drops_upgraded_carded_entries_after_both_locks_release() {
        use std::cell::RefCell;
        use std::sync::atomic::Ordering::SeqCst;
        use std::sync::{Arc, Mutex, TryLockError, Weak};

        struct DropLockProbe {
            size: u64,
            hot_inflight: Arc<Mutex<u64>>,
            carded: Arc<Mutex<Vec<Weak<DropLockProbe>>>>,
            drops: Arc<AtomicUsize>,
            saw_lock_held: Arc<AtomicBool>,
        }

        impl Drop for DropLockProbe {
            fn drop(&mut self) {
                if matches!(self.hot_inflight.try_lock(), Err(TryLockError::WouldBlock))
                    || matches!(self.carded.try_lock(), Err(TryLockError::WouldBlock))
                {
                    self.saw_lock_held.store(true, SeqCst);
                }
                self.drops.fetch_add(1, SeqCst);
            }
        }

        let budget = 8 * GB;
        let s = local_sample(budget, budget - 512 * MB);
        let placed = AtomicU64::new(0);
        let hot_inflight = Arc::new(Mutex::new(0u64));
        let carded: Arc<Mutex<Vec<Weak<DropLockProbe>>>> = Arc::new(Mutex::new(Vec::new()));
        let drops = Arc::new(AtomicUsize::new(0));
        let saw_lock_held = Arc::new(AtomicBool::new(false));

        let make_probe = |size| {
            Arc::new(DropLockProbe {
                size,
                hot_inflight: Arc::clone(&hot_inflight),
                carded: Arc::clone(&carded),
                drops: Arc::clone(&drops),
                saw_lock_held: Arc::clone(&saw_lock_held),
            })
        };

        // Positive controls: dropping while either `hot_inflight` or `carded` is
        // locked must trip `saw_lock_held` (WouldBlock).
        {
            let ctrl_flag = Arc::new(AtomicBool::new(false));
            let ctrl_drops = Arc::new(AtomicUsize::new(0));
            let _h_guard = hot_inflight.lock().unwrap();
            drop(DropLockProbe {
                size: 0,
                hot_inflight: Arc::clone(&hot_inflight),
                carded: Arc::clone(&carded),
                drops: Arc::clone(&ctrl_drops),
                saw_lock_held: Arc::clone(&ctrl_flag),
            });
            assert_eq!(ctrl_drops.load(SeqCst), 1);
            assert!(
                ctrl_flag.load(SeqCst),
                "positive control must detect Drop under hot_inflight lock"
            );
        }
        {
            let ctrl_flag = Arc::new(AtomicBool::new(false));
            let ctrl_drops = Arc::new(AtomicUsize::new(0));
            let _c_guard = carded.lock().unwrap();
            drop(DropLockProbe {
                size: 0,
                hot_inflight: Arc::clone(&hot_inflight),
                carded: Arc::clone(&carded),
                drops: Arc::clone(&ctrl_drops),
                saw_lock_held: Arc::clone(&ctrl_flag),
            });
            assert_eq!(ctrl_drops.load(SeqCst), 1);
            assert!(
                ctrl_flag.load(SeqCst),
                "positive control must detect Drop under carded lock"
            );
        }

        // 1. Admitted path with both a hot copy and a cold/0-byte copy whose last
        //    external owners are removed/retired while `carded` and `hot_inflight`
        //    are held: upgraded `Arc`s stay alive in `keep_alive` until BOTH unlock.
        let live_hot = make_probe(64 * MB);
        let live_cold = make_probe(0);
        *carded.lock().unwrap() = vec![Arc::downgrade(&live_hot), Arc::downgrade(&live_cold)];
        let external = RefCell::new(vec![live_hot, live_cold]);

        let res = reserve_place_hot_with_keep(
            &placed,
            &*hot_inflight,
            || (Some(s), 0),
            64 * MB,
            |keep_alive| {
                let sum = crate::shadow::collect_hot_card_bytes(&carded, keep_alive, |probe| {
                    // Simulate a concurrent unregister + immediate retire on
                    // another thread dropping the external strong ref AFTER
                    // `collect_hot_card_bytes` already upgraded this entry's `Weak`.
                    external
                        .borrow_mut()
                        .retain(|p| !std::ptr::eq(Arc::as_ptr(p), std::ptr::from_ref(probe)));
                    probe.size
                });
                assert_eq!(
                    drops.load(SeqCst),
                    0,
                    "upgraded entries must stay alive until after both CARDED and HOT_INFLIGHT_BYTES unlock"
                );
                sum
            },
        )
        .expect("64 MiB admitted when committed hot = 64 MiB and cap = 512 MiB");
        assert_eq!(drops.load(SeqCst), 2, "both upgraded probes must drop after keep_alive clears");
        assert!(
            !saw_lock_held.load(SeqCst),
            "last-owner Drop must observe both CARDED and HOT_INFLIGHT_BYTES unlocked (admitted path)"
        );
        res.commit_hot();
        assert_eq!(*hot_inflight.lock().unwrap(), 0);
        let _ = reset_placed_word(&placed);

        // 2. Refused path at 512 MiB cap: upgraded last-owner probe drops strictly
        //    off both locks, and both `placed` + `hot_inflight` refund cleanly.
        let full_probe = make_probe(512 * MB);
        *carded.lock().unwrap() = vec![Arc::downgrade(&full_probe)];
        external.borrow_mut().push(full_probe);

        let refused = reserve_place_hot_with_keep(
            &placed,
            &*hot_inflight,
            || (Some(s), placed.load_acquire() >> PLACED_UNITS_BITS),
            64 * MB,
            |keep_alive| {
                crate::shadow::collect_hot_card_bytes(&carded, keep_alive, |probe| {
                    external.borrow_mut().clear();
                    probe.size
                })
            },
        );
        assert!(refused.is_none());
        assert_eq!(drops.load(SeqCst), 3);
        assert!(
            !saw_lock_held.load(SeqCst),
            "last-owner Drop must observe both locks unlocked (refused path)"
        );
        assert_eq!(placed.load_acquire() & PLACED_UNITS_MASK, 0);
        assert_eq!(*hot_inflight.lock().unwrap(), 0);

        // 3. Unwind path: if `hot_bytes` panics after upgrading a last-owner
        //    entry, both mutexes unwind and unlock BEFORE `keep_alive` drops
        //    the probe and BEFORE `HotPlaceReservation` refunds `placed`.
        let unwind_probe = make_probe(64 * MB);
        *carded.lock().unwrap() = vec![Arc::downgrade(&unwind_probe)];
        external.borrow_mut().push(unwind_probe);
        let res_unwind = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _ = reserve_place_hot_with_keep(
                &placed,
                &*hot_inflight,
                || (Some(s), placed.load_acquire() >> PLACED_UNITS_BITS),
                64 * MB,
                |keep_alive| {
                    crate::shadow::collect_hot_card_bytes(&carded, keep_alive, |_probe| {
                        external.borrow_mut().clear();
                        panic!("simulated panic after upgrading last-owner Weak")
                    })
                },
            );
        }));
        assert!(res_unwind.is_err());
        assert!(hot_inflight.is_poisoned());
        assert!(carded.is_poisoned());
        assert_eq!(drops.load(SeqCst), 4);
        assert!(
            !saw_lock_held.load(SeqCst),
            "last-owner Drop on unwind must observe both locks unlocked (not WouldBlock)"
        );
        assert_eq!(
            placed.load_acquire() & PLACED_UNITS_MASK,
            0,
            "HotPlaceReservation guard must also refund PLACED_SINCE on unwind inside hot_bytes"
        );
    }
}
