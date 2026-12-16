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
//!   ([`may_place`], asked when a copy is made);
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
}

impl Snapshot {
    fn from_video_memory(
        [system, used, non_local_budget, non_local_used]: [u64; 4],
        asked: u64,
        uma: Option<bool>,
    ) -> Self {
        Self {
            local: Figures {
                budget: if asked == 0 { system } else { system.min(asked) },
                system,
                used,
            },
            non_local_budget,
            non_local_used,
            // UMA may report the same RAM in both segments. Only a known
            // discrete adapter can supply a second pressure signal.
            non_local_tight: uma == Some(false)
                && non_local_budget != 0
                && non_local_used >= non_local_budget - non_local_budget / NON_LOCAL_MARGIN_DIVISOR,
        }
    }

    fn spill_cap(self, used: u64) -> Option<u64> {
        let threshold = self.local.budget - self.local.budget / 4;
        (self.non_local_tight && self.local.budget != 0 && used >= threshold).then_some(threshold)
    }

    fn spill_pressure(self) -> bool {
        self.spill_cap(self.local.used).is_some()
    }

    fn under_pressure(self) -> bool {
        self.local.over_target() || self.spill_pressure()
    }

    // Refusing a copy can send it to the already tight shared segment.
    // Let one request cross 75% within the normal 80% limit.
    fn placement_cap(self, used_before_request: u64) -> u64 {
        self.spill_cap(used_before_request).unwrap_or_else(|| self.local.budget / 10 * 8)
    }
}

/// Treat the last 5% of the shared budget as headroom for required uploads.
const NON_LOCAL_MARGIN_DIVISOR: u64 = 20;

impl Figures {
    // A zero budget gives no pressure signal. Placement still honors the limit.
    fn over_target(self) -> bool {
        self.budget != 0 && self.used > self.target()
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
}

static LOOK: Mutex<Look> = Mutex::new(Look {
    frame: 0,
    at: None,
    figures: None,
    heaps: 0,
    placed_look: 0,
    room_look: 0,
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
            ..Look::default()
        };
    };
    let frame = crate::frame::current();
    let mut l = LOOK.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    if l.at.is_some_and(|at| l.frame == frame && at.elapsed() < HELD) {
        return *l;
    }
    let asked = ASKED.load(Relaxed);
    l.figures = host.video_memory().map(|v| Snapshot::from_video_memory(v, asked, host.uma_classification()));
    l.heaps = crate::texheap::bytes().map_or(0, |[heaps, _]| heaps);
    l.room_look = publish_room(&ROOM_LOOK, l.figures.map(|s| s.local.target().saturating_sub(s.local.used)));
    l.placed_look = reset_placed_word(&PLACED_SINCE);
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

fn figures_with_look() -> (Option<Snapshot>, u64) {
    let l = look_state();
    (l.figures, l.placed_look)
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
const CARD_OVER_MOST: u32 = 2;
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
/// what those heaps grew by since the frame's look, stays at or under the
/// target. With no figures, they may.
pub(crate) fn may_grow(bytes: u64) -> bool {
    let l = look_state();
    let Some(snapshot) = l.figures else { return true };
    let f = snapshot.local;
    let grown = crate::texheap::bytes().map_or(0, |[heaps, _]| heaps.saturating_sub(l.heaps));
    f.used + grown + bytes <= f.target()
}

/// Reserves `bytes` against the card-memory placement budget and returns a
/// token to release with [`release_place`] if placing on card memory fails.
///
/// With no figures, returns a zero-unit reservation so placement may proceed.
pub(crate) fn reserve_place(bytes: u64) -> Option<PlaceReservation> {
    reserve_place_with(&PLACED_SINCE, figures_with_look, bytes)
}

/// Releases an unused placement reservation back into [`PLACED_SINCE`] if the
/// look active when it was reserved is still current.
pub(crate) fn release_place(res: PlaceReservation) {
    release_place_word(&PLACED_SINCE, res);
}

enum ReserveAttempt {
    Reserved(PlaceReservation),
    OverBudget,
    StaleLook,
}

fn try_reserve_for_look(
    placed: &impl PlacedWord,
    expected_look: u64,
    figures: Option<Snapshot>,
    bytes: u64,
) -> ReserveAttempt {
    let expected_look = expected_look & PLACED_LOOK_MASK;
    let Some(f) = figures else {
        let live_look = (placed.load_acquire() >> PLACED_UNITS_BITS) & PLACED_LOOK_MASK;
        return if live_look == expected_look {
            ReserveAttempt::Reserved(PlaceReservation {
                look: expected_look,
                units: 0,
            })
        } else {
            ReserveAttempt::StaleLook
        };
    };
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
        let used_before_request = f.local.used.saturating_add(cur_units.saturating_mul(PLACED_UNIT));
        let total = used_before_request.saturating_add(units.saturating_mul(PLACED_UNIT));
        (total <= f.placement_cap(used_before_request)).then_some((look << PLACED_UNITS_BITS) | new_units)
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

fn reserve_place_with<W: PlacedWord>(
    placed: &W,
    mut snapshot: impl FnMut() -> (Option<Snapshot>, u64),
    bytes: u64,
) -> Option<PlaceReservation> {
    for _ in 0..8 {
        let (figures, expected_look) = snapshot();
        match try_reserve_for_look(placed, expected_look, figures, bytes) {
            ReserveAttempt::Reserved(res) => return Some(res),
            ReserveAttempt::OverBudget => return None,
            ReserveAttempt::StaleLook => {}
        }
    }
    None
}

fn release_place_word(placed: &impl PlacedWord, res: PlaceReservation) {
    if res.units == 0 {
        return;
    }
    let _ = placed.update(|cur| {
        let look = (cur >> PLACED_UNITS_BITS) & PLACED_LOOK_MASK;
        if look != res.look {
            return None;
        }
        let cur_units = cur & PLACED_UNITS_MASK;
        let new_units = cur_units.saturating_sub(res.units);
        Some((look << PLACED_UNITS_BITS) | new_units)
    });
}

/// Whether a copy of title memory of `bytes` may be made in the card's
/// memory instead of the PC's (`crate::shadow`): with it the use stays
/// at or below four fifths of the budget. With little shared memory left
/// on a discrete card, stop accepting copies once prior use reaches three
/// quarters. Copies are made as the world loads, before its textures
/// and targets are on the card: the fifth is theirs.
/// With no figures, it may. What was allowed since the frame's look is
/// counted with the use: a load makes many copies between two looks.
pub(crate) fn may_place(bytes: u64) -> bool {
    reserve_place(bytes).is_some()
}

/// Whether the host copies of the title's alias pool share memory as the
/// title's resources share pages (`crate::poolheap`), as far as is known
/// now: on a UMA host (its card memory is the system's), on a card whose
/// budget is under [`share_under`], and from the first placement of the pool
/// whose members need it ([`share_pool_of`]). Sharing saves memory and
/// nothing else, so a card with room keeps a host copy of its own for each
/// resource. `LARP_ALIAS_SHARE=1` or `0` (also `true`/`on`/`yes` or
/// `false`/`off`/`no`) says it for the run, whatever the card.
pub(crate) fn share_pool() -> bool {
    share_pool_why().is_some()
}

/// As [`share_pool`], with the reason.
pub(crate) fn share_pool_why() -> Option<&'static str> {
    by_card().or_else(|| BY_NEED.get().copied())
}

/// Why the pool shares by the card alone ([`share_decision`]), if it does.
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
    let budget = if asked.is_none() && !uma { figures().map(|f| f.budget) } else { None };
    let decision = share_decision(asked, uma, budget, crate::host::on_wine())?;
    *DECIDED.get_or_init(|| {
        match decision.source {
            ShareSource::Override => tracing::info!(
                "alias pool: host memory sharing {} (LARP_ALIAS_SHARE set)",
                if decision.share { "on" } else { "off" }
            ),
            ShareSource::Uma => {
                tracing::info!("alias pool: host memory sharing on (UMA host); LARP_ALIAS_SHARE=0 turns it off");
            }
            ShareSource::Budget { budget, threshold } => tracing::info!(
                "alias pool: host memory sharing {} (card budget {} MB, threshold {} MB, wine {}){}; \
                 LARP_ALIAS_SHARE=1 or 0 sets it",
                if decision.share { "on" } else { "off" },
                budget >> 20,
                threshold >> 20,
                crate::host::on_wine(),
                // Whether a pool of any size would share here by its need:
                // the line of its layout then says the opposite of "off".
                if !decision.share && shares_by_need(may_share_by_need(), budget, u64::MAX).is_some() {
                    format!("; a pool whose members would take over {SHARE_OVER}% of that budget still shares")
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

/// Whether the members of a placement of the pool share memory, whose host
/// copies come to `own` bytes with memory of their own each: the reason, if
/// they do. Asked once for a placement, before any host copy of it is made.
/// Once one shares, every later one does. `budget`: the card's
/// ([`figures`]), as the caller read it for the line it logs, so the line
/// and the decision go by one figure.
pub(crate) fn share_pool_of(own: u64, budget: Option<u64>) -> Option<&'static str> {
    share_pool_why().or_else(|| {
        let why = shares_by_need(may_share_by_need(), budget?, own)?;
        Some(*BY_NEED.get_or_init(|| why))
    })
}

/// Set by the first placement of the pool that shares by its need
/// ([`share_pool_of`]).
static BY_NEED: std::sync::OnceLock<&'static str> = std::sync::OnceLock::new();

/// [`share_pool_of`]'s rule past the card's own ([`share_decision`]): why a
/// pool shares whose members come to `own` bytes with memory of their own
/// each, on a card with `budget`. `by_need`: the card is one whose pool
/// shares by what it needs ([`may_share_by_need`]). Only under
/// [`SHARE_BY_NEED_UNDER`]: a card above it has room for the pool.
fn shares_by_need(by_need: bool, budget: u64, own: u64) -> Option<&'static str> {
    (by_need && budget < SHARE_BY_NEED_UNDER && own > budget * SHARE_OVER / 100)
        .then_some("memory of their own each would take too much of the card's budget")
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
/// host, then the card's `budget` against [`share_under`]. `None` when only
/// the budget could decide and there are no figures yet.
fn share_decision(asked: Option<bool>, uma: bool, budget: Option<u64>, wine: bool) -> Option<ShareDecision> {
    if let Some(share) = asked {
        return Some(ShareDecision { share, source: ShareSource::Override });
    }
    if uma {
        return Some(ShareDecision { share: true, source: ShareSource::Uma });
    }
    let budget = budget?;
    let threshold = share_under(wine);
    Some(ShareDecision { share: budget < threshold, source: ShareSource::Budget { budget, threshold } })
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

/// The budget from which the alias pool no longer shares by what it needs
/// ([`shares_by_need`]). A budget is under its card's size, so a card of
/// 16 GB is under this line and one of 20 GB or more is not. Sharing by need
/// was measured at budgets of 11 to 12 GB. On a card of 24 GB the pool at
/// native 4K as a Series X comes to about a quarter of the budget.
/// By [`SHARE_OVER`] alone it would share on a card with room to spare.
const SHARE_BY_NEED_UNDER: u64 = 16 << 30;

/// The budget under which the alias pool's host copies share memory.
fn share_under(wine: bool) -> u64 {
    if wine { SHARE_UNDER_WINE } else { SHARE_UNDER }
}

const PLACED_UNIT: u64 = 4096;
const PLACED_UNITS_BITS: u32 = 40;
const PLACED_UNITS_MASK: u64 = (1 << PLACED_UNITS_BITS) - 1;
const PLACED_LOOK_BITS: u32 = 64 - PLACED_UNITS_BITS;
const PLACED_LOOK_MASK: u64 = (1 << PLACED_LOOK_BITS) - 1;

trait PlacedWord {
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

/// An active budget reservation from [`reserve_place`], tied to the look
/// active when it was issued so stale releases after a fresh look are no-ops.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PlaceReservation {
    look: u64,
    units: u64,
}

/// The current look generation (upper 24 bits) and [`PLACED_UNIT`]s reserved
/// since the last look at the system (lower 40 bits).
static PLACED_SINCE: AtomicU64 = AtomicU64::new(0);

fn reset_placed_word(placed: &impl PlacedWord) -> u64 {
    let mut next_look = 0;
    let _ = placed.update(|cur| {
        next_look = ((cur >> PLACED_UNITS_BITS).wrapping_add(1)) & PLACED_LOOK_MASK;
        Some(next_look << PLACED_UNITS_BITS)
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
pub(crate) const PAST_TARGET: usize = 4;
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
const COUNTS: usize = 11;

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
         of {} streamed textures placed {} on 4 KiB, {} MB less than at 64 KiB",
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
        let counts = [17, 4, 5, 6 * MB, 7, 8, 19, 10, 11 * MB, 12, 13 * MB];
        assert_eq!(
            format_budget_line(s, "cache 0", "; heaps", counts, [3, 1, 2]),
            "; the card's budget: target 7936 of a budget of 8192 (--card-budget), the use under it by 1792; \
             by class: cache 0 (what no pool names is with the required); heaps; since the last line: \
             4 of 17 looks over the target, 5 kept textures dropped for it (6 MB) and 12 for the kept side's \
             ceiling (13 MB), 7 textures placed in a heap made past the target, 8 given a heap of their own; \
             of 19 streamed textures placed 10 on 4 KiB, 11 MB less than at 64 KiB; staging placed: 3 card-mapped, \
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

        let current = reserve_place_with(&placed, || (figures, look1), 16 << 20)
            .expect("16 MiB fits in look 1");
        release_place_word(&placed, stale);

        assert_eq!(
            placed.load(Relaxed) & PLACED_UNITS_MASK,
            (16 << 20) / PLACED_UNIT,
            "stale release from look 0 must not refund or underflow look 1"
        );
        assert!(
            reserve_place_with(&placed, || (figures, look1), 32 << 20).is_none(),
            "look 1 must retain its 16 MiB reservation after stale release"
        );

        release_place_word(&placed, current);
        assert_eq!(placed.load(Relaxed) & PLACED_UNITS_MASK, 0);
    }

    #[test]
    fn reserve_place_without_figures_allows_placement_and_ignores_release() {
        let placed = AtomicU64::new(0);
        let res = reserve_place_with(&placed, || (None, 0), 32 << 20)
            .expect("no-figures path permits placement");
        assert_eq!(res, PlaceReservation { look: 0, units: 0 });
        assert_eq!(placed.load(Relaxed), 0);
        release_place_word(&placed, res);
        assert_eq!(placed.load(Relaxed), 0);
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
            let loose = local_sample(budget, cap - (40 << 20));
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

    /// The line says the target's drops "for it" and the ceiling's apart,
    /// each with its own MB, among counts that all differ.
    #[test]
    fn the_line_says_the_targets_and_the_ceilings_drops_apart() {
        let mut c: [u64; COUNTS] = std::array::from_fn(|i| 100 + i as u64);
        c[KEPT_DROPPED] = 2;
        c[KEPT_DROPPED_BYTES] = 11 << 20;
        c[KEPT_CEILING] = 7;
        c[KEPT_CEILING_BYTES] = 13 << 20;
        let text = since_line(&c);
        assert!(
            text.contains("2 kept textures dropped for it (11 MB) and 7 for the kept side's ceiling (13 MB), "),
            "{text}"
        );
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

    /// What [`share_decision`] answers for a card's budget.
    fn shares(asked: Option<bool>, uma: bool, budget: Option<u64>, wine: bool) -> Option<bool> {
        share_decision(asked, uma, budget, wine).map(|d| d.share)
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
        // Native: 12 GiB does not; the 10 GiB line is as it was.
        assert_eq!(shares(None, false, Some(gib(12)), false), Some(false));
        assert_eq!(shares(None, false, Some(gib(10)), false), Some(false));
        assert_eq!(shares(None, false, Some(gib(10) - 1), false), Some(true));
        assert_eq!(shares(None, false, Some(gib(8)), false), Some(true));
        // No figures and nothing else to go by: undecided.
        assert_eq!(shares(None, false, None, true), None);
        assert_eq!(shares(None, false, None, false), None);
    }

    #[test]
    fn alias_pool_override_wins_both_ways_and_uma_always_shares() {
        let gib = |n: u64| n << 30;
        for wine in [false, true] {
            for budget in [None, Some(gib(8)), Some(gib(12)), Some(gib(24))] {
                // Asked on or off, whatever the card, the host or the figures.
                assert_eq!(shares(Some(true), false, budget, wine), Some(true), "{wine} {budget:?}");
                assert_eq!(shares(Some(false), false, budget, wine), Some(false), "{wine} {budget:?}");
                assert_eq!(shares(Some(false), true, budget, wine), Some(false), "{wine} {budget:?}");
                // A UMA host shares, with or without figures, however large.
                assert_eq!(shares(None, true, budget, wine), Some(true), "{wine} {budget:?}");
            }
        }
    }

    #[test]
    fn alias_pool_decision_names_what_decided_it() {
        let gib = |n: u64| n << 30;
        let source = |asked, uma, budget, wine| share_decision(asked, uma, budget, wine).map(|d| d.source);
        assert_eq!(source(Some(true), true, Some(gib(8)), true), Some(ShareSource::Override));
        assert_eq!(source(None, true, Some(gib(24)), false), Some(ShareSource::Uma));
        assert_eq!(
            source(None, false, Some(gib(12)), true),
            Some(ShareSource::Budget { budget: gib(12), threshold: gib(16) })
        );
        assert_eq!(
            source(None, false, Some(gib(12)), false),
            Some(ShareSource::Budget { budget: gib(12), threshold: gib(10) })
        );
    }

    #[test]
    fn a_series_x_pool_at_1440p_with_dlss_shares_above_one_fifth_of_the_budget() {
        let mib = |n: u64| n << 20;
        // 639 members on a 12 GB RTX 4070 SUPER, 1968x1104 upscaled to 2560x1440.
        assert!(shares_by_need(true, mib(11229), mib(2774)).is_some());
        assert!(shares_by_need(true, mib(12000), mib(2400)).is_none());
        assert!(shares_by_need(true, mib(12000), mib(2400) + 1).is_some());
        assert!(shares_by_need(true, mib(15200), mib(2774)).is_none());
        assert!(shares_by_need(false, mib(11229), mib(2774)).is_none());
    }

    #[test]
    fn a_larger_card_shares_its_pool_only_where_the_pool_takes_much_of_it() {
        let mb = |n: u64| n << 20;
        // A 12 GB NVIDIA card on Windows: at native 4K and at 1440p as a
        // Series X, whatever the budget at the first placement, and at
        // 1080p as a Series S.
        assert!(shares_by_need(true, mb(11323), mb(5500)).is_some());
        assert!(shares_by_need(true, mb(11323), mb(3400)).is_some());
        assert!(shares_by_need(true, mb(12200), mb(3400)).is_some());
        assert!(shares_by_need(true, mb(11323), mb(1800)).is_none());
        // One of 24 GB has room for the pool at native 4K, on either side of
        // the quarter of its budget that pool comes to.
        assert!(shares_by_need(true, mb(23400), mb(5855)).is_none());
        assert!(shares_by_need(true, mb(23500), mb(5855)).is_none());
        // A card of 16 GB is under the line the rule stops at; from that
        // line on, no pool shares by its need.
        assert!(shares_by_need(true, mb(15200), mb(5855)).is_some());
        assert!(shares_by_need(true, mb(16383), mb(5855)).is_some());
        assert!(shares_by_need(true, mb(16384), mb(5855)).is_none());
        assert!(shares_by_need(true, mb(16384), u64::MAX).is_none());
        // Another vendor's card, or Wine: as before, by the budget alone.
        assert!(shares_by_need(false, mb(11323), mb(5500)).is_none());
        assert!(shares_by_need(false, mb(15500), mb(15000)).is_none());
    }

    #[test]
    fn a_sharing_decision_gives_its_reason_in_words() {
        let gib = |n: u64| n << 30;
        let why = |asked, uma, budget, wine| {
            share_decision(asked, uma, budget, wine).filter(|d| d.share).map(|d| d.source.why())
        };
        assert_eq!(why(Some(true), false, None, false), Some("LARP_ALIAS_SHARE"));
        assert_eq!(why(None, true, None, false), Some("the card's memory is the system's"));
        assert_eq!(why(None, false, Some(gib(8)), false), Some("the card's budget is under 10 GB"));
        assert_eq!(why(None, false, Some(gib(12)), true), Some("the card's budget is under 16 GB"));
        // No reason where it does not share: the need of a placement may give one.
        assert_eq!(why(None, false, Some(gib(12)), false), None);
        assert_eq!(why(Some(false), true, Some(gib(8)), true), None);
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
}
