//! Host pipelines are made by workers, from the start on: every pipeline
//! the list of an earlier run names ([`listed`], `super::created`) and
//! every one the title creates is queued at once. With the render-phase
//! barrier installed the menu can take input during warmup, with the count
//! across the top of the picture ([`progress`]). Translating a shader and
//! the host driver's compile take from milliseconds to seconds each, and
//! the title draws with any of its 84,000 pipelines with no word before:
//! made at the first draw, each held the title's thread for its making
//! (one run: 1,050 first uses in 19 minutes of driving, 809 made by
//! title threads).
//!
//! A draw or dispatch whose pipeline is still not made (a first run has no
//! list, and the title creates its second batch 23 s before its world)
//! asks for it ahead of the queue and waits ([`ready`]).
//!
//! By default, a graphics pipeline made before any draw asked for it is released as
//! soon as it is made ([`Pending::make`]): what its making leaves is its
//! cached blob on disk (`super::blobs`), compiled if the host had none or
//! refused the one it had, and the first draw with it makes it again from
//! that blob, in milliseconds, on the thread that asks ([`claim`]). Kept
//! alive, each of the 95,000 held its own cache of the driver's code and
//! its SPIR-V in the host's memory for the whole run (11.7 GB resident in
//! one run, the size of the blobs on disk), for the few thousand a
//! session draws with. Set `keep_graphics_pipelines = on` or
//! `LARP_KEEP_GRAPHICS_PIPELINES=1` to retain those pipelines through first use.
//!
//! A compute pipeline is kept from its making on, as the title holds its
//! own: it creates each of its few thousand before its world. They are the
//! slowest to make again from a blob, a thread that dispatches with one not
//! made makes it itself, and a dispatch dropped meanwhile loses what later
//! passes and frames read ([`Pending::lasting`]).

use std::cell::RefCell;
use std::collections::{BTreeSet, HashMap, HashSet, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::time::{Duration, Instant};

use blake3::hazmat::{ChainingValue, HasherExt, Mode, left_subtree_len, merge_subtrees_non_root, merge_subtrees_root};

#[cfg(all(windows, target_arch = "x86_64"))]
use crate::affinity;

use super::Shader;
use super::host::{GraphicsState, HostPipeline};

/// Sentinel for [`Pending::dropped_frame`] when no budgeted wait has missed yet.
const NO_DROPPED_FRAME: u64 = u64::MAX;

/// What a host pipeline is made from, and the host pipeline once made.
pub(crate) struct Pending {
    shaders: Vec<Arc<Shader>>,
    pub(crate) graphics: Option<Arc<GraphicsState>>,
    queue_state: AtomicU8,
    /// The worker making it now, as its index plus one; 0 while no worker
    /// is ([`Queue::pop`] sets it, the worker clears it when done): whose
    /// priority a thread that waits for it raises ([`boost_maker`]).
    maker: AtomicU32,
    made: OnceLock<Option<HostPipeline>>,
    /// What identifies it across runs (shader containers and state).
    key: String,
    /// The frame a draw or dispatch first asked for it in ([`first_ask`]).
    asked: AtomicU64,
    /// It was made with nothing asking for it and released
    /// ([`Pending::make`]): the title's creation of it queues it no more
    /// ([`queue`]), the first draw or dispatch with it does.
    warmed: AtomicBool,
    /// Owns a world-load retention place. Set and cleared under QUEUE.
    world: AtomicBool,
    /// Draws and dispatches dropped while it was being made: how many, the
    /// first and the last frame ([`note_dropped`]).
    #[cfg(feature = "diagnostics")]
    dropped: Mutex<Option<(u64, u64, u64)>>,
    /// Latest title frame in which a budgeted wait (`LARP_PIPELINE_WAIT_MS`)
    /// dropped a draw with this pipeline (`NO_DROPPED_FRAME` while never
    /// dropped). Tracking the latest missed frame instead of a boolean
    /// prevents same-frame repeats (including zero-budget returns and
    /// out-of-order concurrent misses) from escalating into an unbounded
    /// `wait_for` / inline `claim()` while a worker is building the PSO, while
    /// preserving strictly-later-frame full-wait protection (#335).
    dropped_frame: AtomicU64,
    /// A title thread waited for it ([`waiting_for`]): its creation counts
    /// towards the in-play split, whichever thread made it
    /// ([`super::blobs::in_play`]).
    waited: AtomicBool,
    /// The quad mask variant of this one's pipeline ([`Pending::quad_of`]),
    /// made with its graphics state.
    base: Option<Arc<Pending>>,
    /// How many of its shaders no pipeline queued before it had, for the
    /// progress bar ([`progress_filled`]): added to when it is queued
    /// ([`Queue::push`]), taken when it is made ([`finished`]). Added to, not
    /// set: released and asked for again, it can be queued anew before the
    /// worker that made it counts it.
    new_shaders: AtomicU64,
}

// SAFETY: D3D12 objects are free-threaded; the graphics state (whose input
// elements point into its own names) is only read after creation.
unsafe impl Send for Pending {}
// SAFETY: as above.
unsafe impl Sync for Pending {}

impl Pending {
    pub(crate) fn new(shaders: Vec<Arc<Shader>>, graphics: Option<Arc<GraphicsState>>) -> Pending {
        let described = graphics.as_deref().map(GraphicsState::describe);
        let key = key_of_described(
            shaders.iter().map(|s| (s.stage, s.hash.as_str())),
            described.as_deref().unwrap_or(""),
        );
        Self::with_key(shaders, graphics, key)
    }

    /// [`Pending::new`] with the state's description already formatted
    /// (`None` without a state): the same key, hashed through `described`'s
    /// cache ([`Described::key`]).
    pub(crate) fn new_described(
        shaders: Vec<Arc<Shader>>,
        graphics: Option<Arc<GraphicsState>>,
        described: Option<&Described>,
    ) -> Pending {
        let named = shaders.iter().map(|s| (s.stage, s.hash.as_str()));
        let key = match described {
            Some(described) => described.key(named),
            None => key_of_described(named, ""),
        };
        Self::with_key(shaders, graphics, key)
    }

    fn with_key(shaders: Vec<Arc<Shader>>, graphics: Option<Arc<GraphicsState>>, key: String) -> Pending {
        Pending {
            shaders,
            graphics,
            queue_state: AtomicU8::new(NOT_QUEUED),
            maker: AtomicU32::new(0),
            made: OnceLock::new(),
            key,
            asked: AtomicU64::new(u64::MAX),
            warmed: AtomicBool::new(false),
            world: AtomicBool::new(false),
            #[cfg(feature = "diagnostics")]
            dropped: Mutex::new(None),
            dropped_frame: AtomicU64::new(NO_DROPPED_FRAME),
            waited: AtomicBool::new(false),
            base: None,
            new_shaders: AtomicU64::new(0),
        }
    }

    /// What the quad mask variant of `base`'s host pipeline is made from
    /// (`super::quad_pipeline`): the same shaders and graphics state, and a key
    /// of its own.
    pub(crate) fn quad_of(base: &Arc<Pending>) -> Pending {
        Pending {
            shaders: base.shaders.clone(),
            graphics: None,
            queue_state: AtomicU8::new(NOT_QUEUED),
            maker: AtomicU32::new(0),
            made: OnceLock::new(),
            key: quad_key(&base.key),
            asked: AtomicU64::new(u64::MAX),
            warmed: AtomicBool::new(false),
            world: AtomicBool::new(false),
            #[cfg(feature = "diagnostics")]
            dropped: Mutex::new(None),
            dropped_frame: AtomicU64::new(NO_DROPPED_FRAME),
            waited: AtomicBool::new(false),
            base: Some(base.clone()),
            new_shaders: AtomicU64::new(0),
        }
    }

    /// What identifies it across runs ([`key_of`]).
    pub(crate) fn key(&self) -> &str {
        &self.key
    }

    /// Makes the host pipeline, and keeps it if it is a compute pipeline,
    /// if a draw has asked for it or if it cannot be made (which is kept
    /// as the answer); a graphics pipeline nothing has asked for is
    /// released, its blob on disk, and stands as not queued again. That
    /// choice is made under the queue's lock, where a first ask queues it
    /// ([`start`]): an ask before the choice is seen by it, and one after
    /// finds the pipeline not queued.
    fn make(&self, worker_cpu: Option<usize>) {
        self.catch_make(|| self.make_inner(worker_cpu));
    }

    /// A translator panic must not kill a worker or leave WAITING permanently elevated.
    /// The caller still accounts for this pipeline after this returns.
    fn catch_make(&self, make: impl FnOnce()) {
        if std::panic::catch_unwind(std::panic::AssertUnwindSafe(make)).is_ok() {
            return;
        }
        self.publish(None);
        let unavailable = matches!(self.made.get(), Some(None));
        let (lock, done) = &DONE;
        let _held = lock.lock().unwrap_or_else(|e| e.into_inner());
        done.notify_all();
        tracing::error!(pipeline = %self.key, unavailable, "pipeline: making panicked");
    }

    fn make_inner(&self, worker_cpu: Option<usize>) {
        if self.made.get().is_some() {
            return;
        }
        // The driver's compiler crashed on this pipeline before: never made,
        // without waking a worker. Ported from RedHex, from eikkapine/jaxe
        // amd 09023980 (larp #208: amdxc64.dll+0x861b9f).
        if is_bad_key(&self.key) {
            SKIPPED_BAD.fetch_add(1, Ordering::Relaxed);
            tracing::warn!(pipeline = %self.key, shaders = ?self.shaders, "pipeline: not made, the driver's compiler crashed on it before (LARP_WARM_BAD=0: the list is unread)");
            self.publish(None);
            let (lock, done) = &DONE;
            let _held = lock.lock().unwrap_or_else(|e| e.into_inner());
            done.notify_all();
            return;
        }
        if let Some(why) = left_out(&self.shaders) {
            tracing::info!(pipeline = %self.key, reason = why, "pipeline: left out");
            self.publish(None);
            let (lock, done) = &DONE;
            let _held = lock.lock().unwrap_or_else(|e| e.into_inner());
            done.notify_all();
            return;
        }
        let host = || {
            // A released manifest hit skips this closure. A draw can ask
            // during lookup, so check urgency again just before host work.
            #[cfg(all(windows, target_arch = "x86_64"))]
            let _affinity = worker_cpu.and_then(|cpu| {
                affinity::pin(cpu, warming_up(), self.asked.load(Ordering::Relaxed))
            });
            match &self.base {
                None => HostPipeline::new(&self.shaders, self.graphics.as_deref(), false),
                Some(base) => {
                    let made = HostPipeline::new(&self.shaders, base.graphics.as_deref(), true);
                    if let Some(p) = &made {
                        tracing::debug!(shaders = ?self.shaders, pixel_stage_added = p.quad_stage, "quad mask variant: made");
                        #[cfg(feature = "diagnostics")]
                        crate::draw::quad_variant_made(p.quad_stage);
                    }
                    made
                }
            }
        };
        self.make_with(host);
    }

    fn make_with(&self, host: impl Fn() -> Option<HostPipeline> + Copy) {
        // A graphics pipeline nothing has asked for is made only for its
        // blob (released below), so not at all when its blob is there
        // already (`super::blobs::unless_on_disk`): at a start after the
        // first, the listed ones were all read and created from their blobs
        // and released again, 102,687 in 43 to 47 s of the menu's hold
        // (two runs: 17 GB of blobs read). A draw asking for it
        // since makes it now; one asking later finds it released.
        // In resident mode an existing blob must still become a live D3D12
        // object during warmup, including for a quad-mask variant. Graphics
        // pipelines that draws asked for in earlier runs (`drawn-pipelines.txt`)
        // are also kept resident unless opted out or Windows commit headroom is low.
        let compute = self.computes();
        let keep_drawn = !compute && keep_drawn_pipeline(&self.key);
        // Loading draw history for the first time can publish a commit pause.
        let commit_low = DRAWN_COMMIT_LOW.load(Ordering::Relaxed);
        // A quad mask variant is kept once made, under the same commit
        // guard as the drawn ones: the runs list a few hundred
        // (`super::created::note_quad`) and make them while the title is
        // held; released there, each was made again at its first draw, and
        // drawn whole with its base pipeline until then ([`ready`]), which
        // shows (dithered clouds flickering).
        let keep_quad = !compute && keeps_quad_variant(self.base.is_some(), commit_low);
        // One the title created during its world's load (`LARP_KEEP_WORLD_LOAD`)
        // is made and kept too, as if a draw had asked for it, under the same
        // commit guard as the drawn ones and the quad mask variants.
        let world = !compute && kept_under_commit_guard(self.world.load(Ordering::Relaxed), commit_low);
        let always_keep = if compute {
            keep_compute(&self.key)
        } else {
            keep_graphics_pipelines()
        };
        let guarded = keep_drawn || keep_quad || world;
        let keep_resident = always_keep || kept_under_commit_guard(guarded, commit_low);
        let warming = self.needs_blob_only(keep_resident);
        // Counted in play when a title thread waited for it ([`waiting_for`]).
        let waited = || self.waited.load(Ordering::Relaxed);
        // A pipeline made only for its blob, whose blob the warm manifest
        // names and is on disk, is passed over without being described
        // (`super::manifest`): no translation, no root signature.
        let graphics = self
            .base
            .as_ref()
            .map_or(self.graphics.as_deref(), |base| base.graphics.as_deref());
        let uses_rect_gs = graphics.is_some_and(|g| g.uses_rect_gs());
        let manifest_mode = super::manifest::mode();
        let scope_cell = std::cell::OnceCell::new();
        let get_scope = || *scope_cell.get_or_init(|| super::manifest::entry_scope(&self.shaders, uses_rect_gs));
        let expected = if warming && manifest_mode != super::manifest::Mode::Off {
            super::manifest::expected_with(&self.key, get_scope)
        } else {
            None
        };
        let decision = super::manifest::warm_decision(
            manifest_mode,
            warming,
            expected.is_some(),
            expected.as_deref().is_some_and(super::blobs::on_disk),
        );
        let skip = decision == super::manifest::Warm::Skip;
        let warmed = warm_or_make(
            skip,
            || {
                forget_described();
                let (made, passed) = super::blobs::in_play(waited, || super::blobs::unless_on_disk(warming, host));
                let name = super::blobs::take_last_name();
                let checked = match (decision, expected.as_deref()) {
                    (super::manifest::Warm::Verify, Some(expected)) => {
                        super::manifest::verified(&self.key, expected, name.as_deref())
                    }
                    _ => true,
                };
                if made.is_some() || passed {
                    super::manifest::note_with(&self.key, get_scope, name, super::samplers::take_run_own());
                } else if !checked {
                    super::manifest::forget(&self.key);
                }
                (made, passed)
            },
            || self.release_if_unasked(keep_resident),
            || {
                forget_described();
                let made = super::blobs::in_play(waited, host);
                if made.is_some() {
                    let name = super::blobs::take_last_name();
                    super::manifest::note_with(&self.key, get_scope, name, super::samplers::take_run_own());
                }
                made
            },
        );
        // Passed over and released: only now is it not made.
        let (passed_over, skipped) = passed_over_counted(skip, warmed.is_none());
        if passed_over {
            super::blobs::PASSED_OVER.fetch_add(1, Ordering::Relaxed);
        }
        if skipped {
            super::manifest::SKIPPED.fetch_add(1, Ordering::Relaxed);
        }
        let Some(made) = warmed else {
            let (lock, done) = &DONE;
            let _held = lock.lock().unwrap_or_else(|e| e.into_inner());
            done.notify_all();
            return;
        };
        // A worker or the progress thread can pause retention while the driver builds.
        // Check world retention under QUEUE even if it qualified for this sample:
        // a creation or commit pause can arrive between sampling and release.
        let keep_finished = always_keep
            || (made.is_some()
                && retain_built_graphics(
                    keep_drawn || keep_quad || self.world.load(Ordering::Relaxed),
                    &GUARDED_BUILDS,
                    &DRAWN_COMMIT_LOW,
                    refresh_drawn_commit_guard,
                )
                && (keep_drawn || keep_quad));
        if made.is_none() || !self.release_if_unasked(keep_finished) {
            let kept = if compute { &KEPT_COMPUTE } else { &KEPT_FOR_DRAWS };
            kept.fetch_add(u64::from(made.is_some()), Ordering::Relaxed);
            self.publish(made);
        } else {
            RELEASED.fetch_add(1, Ordering::Relaxed);
            // On an Intel card under Windows the pipeline nobody took goes once the
            // submissions running now have finished (the fork cnf-larp-arc-b580's
            // `ed0a635e`, #2246); on every other host here, as before.
            if crate::host::is_intel() {
                crate::host::retire(made);
            } else {
                drop(made);
            }
        }
        {
            let (lock, done) = &DONE;
            let _held = lock.lock().unwrap_or_else(|e| e.into_inner());
            done.notify_all();
        }
        #[cfg(feature = "diagnostics")]
        if let Some((count, first, last)) = self.dropped.lock().unwrap_or_else(|e| e.into_inner()).take() {
            tracing::debug!(
                count,
                first,
                last,
                shaders = %self.named(),
                "pipeline: made after draws or dispatches with it were dropped while it was being made"
            );
        }
    }

    fn publish(&self, made: Option<HostPipeline>) {
        let available = made.is_some();
        if self.made.set(made).is_err() || self.computes() {
            return;
        }
        // New admissions now see the terminal result. Finish accounting for any
        // admission that saw an unfinished pipeline while it held QUEUE.
        let queue = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
        if !available {
            queue.return_world_place(self);
        } else if self.world.load(Ordering::Relaxed) {
            WORLD_LOAD_KEPT.fetch_add(1, Ordering::Relaxed);
        }
    }

    /// Leaves a disk-warmed pipeline available to be queued again. Draws and
    /// world-load creations racing the warmup observe the decision under QUEUE.
    pub(super) fn release_if_unasked(&self, keep_resident: bool) -> bool {
        if keep_resident {
            return false;
        }
        let queue = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
        if self.asked.load(Ordering::Relaxed) != u64::MAX
            || kept_under_commit_guard(self.world.load(Ordering::Relaxed), DRAWN_COMMIT_LOW.load(Ordering::Relaxed))
        {
            return false;
        }
        queue.return_world_place(self);
        self.warmed.store(true, Ordering::Relaxed);
        self.queue_state.store(NOT_QUEUED, Ordering::Relaxed);
        true
    }

    pub(super) fn needs_blob_only(&self, keep_resident: bool) -> bool {
        !keep_resident && self.asked.load(Ordering::Relaxed) == u64::MAX
    }

    /// Whether it is a compute pipeline.
    fn computes(&self) -> bool {
        matches!(self.shaders.as_slice(), [only] if only.stage == "compute")
    }

    /// What the host driver compiles for it, one key per shader ([`Queue::pop`]):
    /// the shared container (never freed), and the low bit for a quad mask
    /// variant's pixel stage, which is a program of its own.
    fn stage_keys(&self) -> impl Iterator<Item = usize> + '_ {
        let quad = self.base.is_some();
        self.shaders
            .iter()
            .map(move |s| Arc::as_ptr(s) as usize | usize::from(quad && s.stage == "pixel"))
    }


    /// Whether what a draw or dispatch with it would have written can be
    /// lost for good when it is dropped ([`wait_lasting`]): a dispatch's
    /// results are read by later passes and frames, and the title's
    /// decoration bake draws its characters' skin once, while it loads.
    fn lasting(&self) -> bool {
        self.computes()
            || self.shaders.iter().any(|s| crate::draw::BAKE_PIXEL_SHADERS.contains(&s.hash.as_str()))
    }

    /// Its shaders with the title's names for them, from their containers
    /// (diagnostics).
    #[cfg(feature = "diagnostics")]
    fn named(&self) -> String {
        let named: Vec<String> = self
            .shaders
            .iter()
            .map(|s| {
                format!(
                    "{} {} {}",
                    s.stage,
                    s.hash,
                    super::entry_name(&s.container).unwrap_or("?"),
                )
            })
            .collect();
        named.join(", ")
    }
}

/// What identifies a title pipeline across runs: its shaders, by stage and
/// container hash, and a preformatted `GraphicsState::describe()` string.
pub(crate) fn key_of_described<'a>(
    shaders: impl Iterator<Item = (&'a str, &'a str)>,
    described: &str,
) -> String {
    let mut key = blake3::Hasher::new();
    for (stage, hash) in shaders {
        key.update(stage.as_bytes());
        key.update(hash.as_bytes());
    }
    key.update(described.as_bytes());
    key.finalize().to_hex()[..32].to_owned()
}

/// A `GraphicsState::describe()` text many pipelines share, with what of
/// [`key_of_described`]'s hash the text alone decides.
///
/// The key hashes the shaders' names and then the text. BLAKE3 hashes its
/// input as a tree of 1024-byte chunks, so every chunk but the first holds
/// text only, and what it and the subtrees above it hash to depends on the
/// text and on how many bytes of names precede it, not on the names. Those
/// subtree values are kept per length of names; a key then hashes its first
/// chunk and joins it with them. The keys are the ones `key_of_described`
/// gives, byte for byte.
pub(crate) struct Described {
    text: String,
    /// By length of the names before the text: the chaining values of the
    /// right subtrees on the way from the root to the first chunk, root first.
    tails: RefCell<Vec<(usize, Vec<ChainingValue>)>>,
}

impl Described {
    pub(crate) fn new(text: String) -> Described {
        Described { text, tails: RefCell::new(Vec::new()) }
    }

    /// [`key_of_described`] of `shaders` and this text.
    pub(crate) fn key<'a>(&self, shaders: impl Iterator<Item = (&'a str, &'a str)> + Clone) -> String {
        let text = self.text.as_bytes();
        let names: usize = shaders.clone().map(|(stage, hash)| stage.len() + hash.len()).sum();
        // One chunk in all, or names that fill the first: nothing to share.
        if names >= blake3::CHUNK_LEN || names + text.len() <= blake3::CHUNK_LEN {
            return key_of_described(shaders, &self.text);
        }
        let mut tails = self.tails.borrow_mut();
        let at = tails.iter().position(|(n, _)| *n == names).unwrap_or_else(|| {
            tails.push((names, right_subtrees(names, text)));
            tails.len() - 1
        });
        let mut first = blake3::Hasher::new();
        for (stage, hash) in shaders {
            first.update(stage.as_bytes());
            first.update(hash.as_bytes());
        }
        first.update(&text[..blake3::CHUNK_LEN - names]);
        let mut left = first.finalize_non_root();
        let (root, below) = tails[at].1.split_first().expect("more than one chunk");
        for right in below.iter().rev() {
            left = merge_subtrees_non_root(&left, right, Mode::Hash);
        }
        merge_subtrees_root(&left, root, Mode::Hash).to_hex()[..32].to_owned()
    }
}

/// For an input of `names` bytes and then `text`, longer than one chunk: the
/// chaining value of each right subtree met going from the root down to the
/// first chunk, root first. None of them holds a byte of the names.
fn right_subtrees(names: usize, text: &[u8]) -> Vec<ChainingValue> {
    let mut rights = Vec::new();
    let mut len = names + text.len();
    while len > blake3::CHUNK_LEN {
        let left = left_subtree_len(len as u64) as usize;
        let mut right = blake3::Hasher::new();
        right.set_input_offset(left as u64);
        right.update(&text[left - names..len - names]);
        rights.push(right.finalize_non_root());
        len = left;
    }
    rights
}

/// What identifies a title pipeline across runs: its shaders, by stage and
/// container hash, and all its graphics state holds.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn key_of<'a>(shaders: impl Iterator<Item = (&'a str, &'a str)>, graphics: Option<&GraphicsState>) -> String {
    let described = graphics.map(GraphicsState::describe);
    key_of_described(shaders, described.as_deref().unwrap_or(""))
}

/// A draw or dispatch with `p` was dropped while it was being made
/// (diagnostics): its first such drop is said at once, with the shaders'
/// names; how many there were, and in which frames, when it is made. (The
/// frame lines' counts of drops by reason cover one second in five.)
#[cfg(feature = "diagnostics")]
pub(crate) fn note_dropped(p: &Pending) {
    let frame = crate::frame::current();
    let mut dropped = p.dropped.lock().unwrap_or_else(|e| e.into_inner());
    if let Some((count, _, last)) = dropped.as_mut() {
        *count += 1;
        *last = frame;
        return;
    }
    *dropped = Some((1, frame, frame));
    drop(dropped);
    tracing::debug!(
        frame,
        lasting = p.lasting(),
        shaders = %p.named(),
        "pipeline: a draw or dispatch dropped while it is being made (the first with this pipeline)"
    );
}

/// Why a pipeline has no host pipeline (diagnostics): its shaders that do
/// not translate, else "refused" or "being made"; `None` if it has one.
#[cfg(feature = "diagnostics")]
pub(crate) fn missing(p: &Pending) -> Option<String> {
    match p.made.get() {
        Some(Some(_)) => None,
        None => Some("being made".into()),
        Some(None) => {
            let failed: Vec<String> = p
                .shaders
                .iter()
                .filter(|s| matches!(s.translated.get(), Some(None)))
                .map(|s| format!("{} {}", s.stage, s.hash))
                .collect();
            Some(if failed.is_empty() {
                format!("refused {:?}", p.shaders)
            } else {
                failed.join(" + ")
            })
        }
    }
}

static KEEP_GRAPHICS_PIPELINES: OnceLock<bool> = OnceLock::new();

// The resident gameplay run reached about 65 GiB of process private commit.
// Warn about comparable workloads at startup without imposing a hard limit.
const STARTUP_COMMIT_HEADROOM_BYTES: u64 = 64 << 30;
const LOW_COMMIT_HEADROOM_BYTES: u64 = 8 << 30;
/// Stop retaining additional previously-drawn graphics pipelines once Windows
/// commit headroom drops below 4 GiB so 16-32 GiB PCs cannot OOM.
const DRAWN_LOW_COMMIT_HEADROOM_BYTES: u64 = 4 << 30;
/// Resume that retention once the headroom is back to 6 GiB or more: 2 GiB
/// above the floor, so a reading near it does not switch the pause on and
/// off every sample (#2446).
const DRAWN_RESUME_COMMIT_HEADROOM_BYTES: u64 = 6 << 30;
const DRAWN_COMMIT_CHECK_STRIDE: u64 = 64;
const COMMIT_SAMPLE_INTERVAL: Duration = Duration::from_secs(30);
/// How often the progress thread reads the system's commit for
/// `crate::commit_pressure` when enabled (`LARP_COMMIT_PRESSURE`, off by
/// default under Wine), whatever the retention settings: one
/// `GlobalMemoryStatusEx` call on that thread, the page files' growth kept
/// for [`COMMIT_SAMPLE_INTERVAL`] as for the guard.
const PRESSURE_SAMPLE_INTERVAL: Duration = Duration::from_secs(5);

static GUARDED_BUILDS: AtomicU64 = AtomicU64::new(0);
static DRAWN_COMMIT_LOW: AtomicBool = AtomicBool::new(false);
static DRAWN_COMMIT_WARNED: AtomicBool = AtomicBool::new(false);
/// Set when the commit guard pauses retention, and again on each 30-second
/// progress-thread guard sample while the guard stays paused
/// ([`apply_drawn_commit_guard`]): the progress thread then lets go of the
/// translations' host code (`super::evict_dxil`). Not done where the pause is
/// seen, which can be the title's thread creating a pipeline
/// ([`world_load_admits`]) or a worker under [`GUARD_REFRESH`]. Relaxed: a
/// request only, it publishes no data.
static DXIL_EVICTION_ASKED: AtomicBool = AtomicBool::new(false);

fn parse_keep_drawn_pipelines(value: Option<&str>) -> bool {
    !value.is_some_and(|v| {
        matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no")
    })
}

fn keep_drawn_pipelines_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        // The same reading as the preload run's own check (`preload_asked`),
        // so `LARP_PRELOAD=0 ` (cmd keeps the space) is a normal run here too.
        let preload = preload_asked(std::env::var("LARP_PRELOAD").ok().as_deref());
        !preload && parse_keep_drawn_pipelines(std::env::var("LARP_KEEP_DRAWN_PIPELINES").ok().as_deref())
    })
}

fn drawn_commit_headroom_low(headroom_bytes: u64) -> bool {
    headroom_bytes < DRAWN_LOW_COMMIT_HEADROOM_BYTES
}

/// Count only candidates subject to the commit guard. An ordinary draw on every
/// stride boundary of the overall graphics counter used to suppress every sample.
fn retain_built_graphics(
    guarded: bool,
    builds: &AtomicU64,
    low: &AtomicBool,
    refresh: impl FnOnce(),
) -> bool {
    if !guarded || low.load(Ordering::Relaxed) {
        return false;
    }
    let previous = builds.fetch_add(1, Ordering::Relaxed);
    if previous % DRAWN_COMMIT_CHECK_STRIDE == DRAWN_COMMIT_CHECK_STRIDE - 1 {
        refresh();
    }
    !low.load(Ordering::Relaxed)
}

/// Whether the progress thread samples the system commit: for the
/// warnings of full graphics retention, for drawn-pipeline retention's
/// guard, and while the guard is paused whatever the settings (a quad mask
/// variant's worker pauses it with both off, and only a sample resumes it).
fn commit_sample_wanted(keep_graphics: bool, keep_drawn: bool, paused: bool) -> bool {
    keep_graphics || keep_drawn || paused
}

/// Whether the drawn-pipeline retention is paused after a reading of
/// `headroom_bytes`, given whether it was (`paused`): it pauses below the
/// floor, and resumes only from [`DRAWN_RESUME_COMMIT_HEADROOM_BYTES`] up.
/// A pause used to last the rest of the run, so one low reading (a browser
/// opening, or a page file Windows had not grown yet) stopped retention for
/// the whole session (#2446).
fn drawn_commit_paused(paused: bool, headroom_bytes: u64) -> bool {
    match paused {
        true => headroom_bytes < DRAWN_RESUME_COMMIT_HEADROOM_BYTES,
        false => drawn_commit_headroom_low(headroom_bytes),
    }
}

/// Reads the system commit and pauses or resumes the drawn-pipeline and
/// quad mask variant retention ([`drawn_commit_paused`]).
fn refresh_drawn_commit_guard() {
    // One refresh at a time, the sample taken under the lock: two callers
    // (workers, the progress thread) could otherwise store readings of
    // different moments out of order, and an older one clear a newer pause.
    let _one = GUARD_REFRESH.lock().unwrap_or_else(|e| e.into_inner());
    let Some(commit) = SystemCommit::sample() else {
        return;
    };
    apply_drawn_commit_guard(&commit, false);
}

/// Serializes [`refresh_drawn_commit_guard`].
static GUARD_REFRESH: Mutex<()> = Mutex::new(());

/// Applies `headroom_bytes` to the drawn-pipeline commit guard (`low`),
/// setting `evict_asked` on a rising pause edge and, when `retry_while_paused`
/// is set (the progress thread's 30-second sample), also when the guard
/// remains paused. Returns `Some(paused)` only when the guard state changed.
fn update_drawn_commit_guard_state(
    headroom_bytes: u64,
    low: &AtomicBool,
    evict_asked: &AtomicBool,
    retry_while_paused: bool,
) -> Option<bool> {
    let was = low.load(Ordering::Relaxed);
    let paused = drawn_commit_paused(was, headroom_bytes);
    if paused == was {
        if paused && retry_while_paused {
            evict_asked.store(true, Ordering::Relaxed);
        }
        return None;
    }
    low.store(paused, Ordering::Relaxed);
    if paused {
        evict_asked.store(true, Ordering::Relaxed);
    }
    Some(paused)
}

/// The pause or resume [`drawn_commit_paused`] gives for `commit`, said in
/// the log when it changes. Called with [`GUARD_REFRESH`] held.
fn apply_drawn_commit_guard(commit: &SystemCommit, retry_while_paused: bool) {
    let Some(paused) = update_drawn_commit_guard_state(
        commit.headroom(),
        &DRAWN_COMMIT_LOW,
        &DXIL_EVICTION_ASKED,
        retry_while_paused,
    ) else {
        return;
    };
    if paused && !DRAWN_COMMIT_WARNED.swap(true, Ordering::Relaxed) {
        tracing::warn!(
            used_mib = commit.used >> 20,
            limit_mib = commit.limit >> 20,
            page_file_can_grow_mib = commit.growable() >> 20,
            headroom_mib = commit.headroom() >> 20,
            floor_mib = DRAWN_LOW_COMMIT_HEADROOM_BYTES >> 20,
            resume_mib = DRAWN_RESUME_COMMIT_HEADROOM_BYTES >> 20,
            "pipelines: Windows commit headroom fell below 4 GiB; pausing drawn-pipeline and quad mask variant retention to avoid OOM until it is back to 6 GiB"
        );
    } else {
        tracing::info!(
            used_mib = commit.used >> 20,
            limit_mib = commit.limit >> 20,
            headroom_mib = commit.headroom() >> 20,
            "pipelines: drawn-pipeline and quad mask variant retention {}",
            if paused {
                "paused again (Windows commit headroom below 4 GiB)"
            } else {
                "resumed (Windows commit headroom back to 6 GiB or more)"
            }
        );
    }
}

/// Moves `crate::commit_pressure`'s level by `commit`. Called from the
/// progress thread alone, so the readings it is given are in order, and
/// with no lock held: a rise of the level takes the mip handles' lock
/// (`crate::mips::trim_kept`).
fn note_commit_pressure(commit: &SystemCommit) {
    crate::commit_pressure::note(crate::commit_pressure::Reading {
        used: commit.used,
        limit: commit.limit,
        growth: commit.growable(),
        headroom: commit.headroom(),
    });
}

/// The keys of the graphics pipelines draws of earlier runs asked for
/// (`super::created::drawn`), read once, the commit guard sampled first.
fn drawn_set() -> &'static HashSet<String> {
    static DRAWN: OnceLock<HashSet<String>> = OnceLock::new();
    DRAWN.get_or_init(|| {
        refresh_drawn_commit_guard();
        let drawn = super::created::drawn();
        tracing::info!(
            count = drawn.len(),
            paused_by_commit_guard = DRAWN_COMMIT_LOW.load(Ordering::Relaxed),
            "pipelines: graphics pipelines draws asked for in earlier runs are kept resident (LARP_KEEP_DRAWN_PIPELINES=0 to disable)"
        );
        drawn
    })
}

fn drawn_before(key: &str) -> bool {
    drawn_set().contains(key)
}

/// The host pipeline [`Pending::make`] ends with for a pipeline, or `None`
/// if it was passed over for its blob and released ([`Pending::release_if_unasked`]).
///
/// `skip`: the warm manifest passes it over (`super::manifest::Warm::Skip`)
/// without describing it; otherwise `describe` makes it, loads it or passes
/// it over for its blob on disk (`super::blobs::unless_on_disk`), returning
/// what it made and whether it passed it over. Passed over either way, it is
/// released only if nothing asked for it meanwhile: the warming decision was
/// taken before (`Pending::needs_blob_only`), and a draw that asked since
/// then, under the queue's lock, makes `release` refuse, so the pipeline is
/// made here (`host`) rather than left unmade for a draw waiting for it.
fn warm_or_make<T>(
    skip: bool,
    describe: impl FnOnce() -> (Option<T>, bool),
    release: impl FnOnce() -> bool,
    host: impl FnOnce() -> Option<T>,
) -> Option<Option<T>> {
    let (made, passed) = if skip { (None, true) } else { describe() };
    if !passed {
        return Some(made);
    }
    if release() {
        return None;
    }
    Some(host())
}

/// Which counters a pipeline [`warm_or_make`] passed over adds to:
/// `super::blobs::PASSED_OVER`, and `super::manifest::SKIPPED` when the warm
/// manifest passed it over (`skip`). Neither unless it was `released`: one a
/// draw asked for meanwhile is made after all, and is counted as made.
fn passed_over_counted(skip: bool, released: bool) -> (bool, bool) {
    (released, released && skip)
}

/// Forgets what this thread's last description left for the warm manifest
/// (`super::blobs::take_last_name`, `super::samplers::take_run_own`), before
/// [`Pending::make`] describes a pipeline: what it notes is that pipeline's.
fn forget_described() {
    let _ = super::blobs::take_last_name();
    let _ = super::samplers::take_run_own();
}

/// Whether a quad mask variant is kept resident once made: yes, unless the
/// Windows commit headroom fell below the drawn-pipeline floor
/// ([`refresh_drawn_commit_guard`]), which pauses this retention as it does
/// the drawn pipelines'.
fn keeps_quad_variant(is_quad_variant: bool, commit_low: bool) -> bool {
    kept_under_commit_guard(is_quad_variant, commit_low)
}

/// Whether a pipeline `wanted` resident is kept: not while the Windows
/// commit headroom is below the drawn-pipeline floor
/// ([`refresh_drawn_commit_guard`]). The one guard of the quad mask variants
/// ([`keeps_quad_variant`]) and of the world's load (`LARP_KEEP_WORLD_LOAD`,
/// [`world_load_may_mark`]).
fn kept_under_commit_guard(wanted: bool, commit_low: bool) -> bool {
    wanted && !commit_low
}

fn keep_drawn_pipeline(key: &str) -> bool {
    keep_drawn_pipelines_enabled() && !DRAWN_COMMIT_LOW.load(Ordering::Relaxed) && drawn_before(key)
}

/// Sets the startup policy before any host pipelines are created.
pub fn configure_graphics_pipeline_residency(keep: bool) {
    if KEEP_GRAPHICS_PIPELINES.set(keep).is_ok() {
        tracing::info!(keep_graphics_pipelines = keep, "pipelines: graphics pipeline residency");
        if keep {
            if let Some(commit) = SystemCommit::sample() {
                commit.report(STARTUP_COMMIT_HEADROOM_BYTES, "startup");
            } else {
                tracing::warn!("resident graphics pipelines: could not read Windows system commit");
            }
        }
    }
}

fn keep_graphics_pipelines() -> bool {
    KEEP_GRAPHICS_PIPELINES.get().copied().unwrap_or(false)
}

/// The pipeline worker count asked for in the settings file's `[layer]`
/// `preload_threads`, set once at startup (`larp run` reads it there, as it
/// reads `keep_graphics_pipelines`). `LARP_PRELOAD_THREADS` (or
/// `LARP_PRELOAD_CPU`) still wins over it in [`worker_count`].
static PRELOAD_THREADS: OnceLock<Option<String>> = OnceLock::new();

/// Sets the settings file's pipeline worker count before any host pipelines
/// are created, as [`configure_graphics_pipeline_residency`] sets residency.
pub fn configure_preload_threads(value: Option<String>) {
    let _ = PRELOAD_THREADS.set(value);
}

fn configured_preload_threads() -> Option<&'static str> {
    PRELOAD_THREADS.get().and_then(|v| v.as_deref())
}

struct SystemCommit {
    used: u64,
    limit: u64,
    /// The commit limit the page files can grow to: the limit and what
    /// they can still grow ([`commit_ceiling_cached`]), read at one moment.
    /// Windows extends a page file below its maximum on demand, so part of
    /// it is commit the limit does not show yet (#2446); and as a file
    /// grows, the limit takes what the growth gives up, so the sum stays
    /// what it was and an older reading of it holds against a fresh limit.
    ceiling: u64,
}

/// [`SystemCommit::ceiling`], `limit` (read now) and what the page files
/// can still grow added, read at most once every [`COMMIT_SAMPLE_INTERVAL`]:
/// the guard is refreshed from pipeline workers every
/// [`DRAWN_COMMIT_CHECK_STRIDE`] pipelines kept, and the page files' query
/// with a free-space query per drive is not for every one of those. The
/// sum, not the growth, is kept: a page file that grows after the reading
/// moves commit from the growth to the limit, and a kept growth added to the
/// fresh limit would count it twice.
///
/// The growth counted leaves each drive
/// [`larp_core::commit::PAGE_FILE_DRIVE_RESERVE`] free
/// (`larp_core::commit::page_file_growth`): Windows does not extend
/// `pagefile.sys` down to the last byte of a volume, while a smaller
/// reserve than the DirectStorage store's 10 GiB keeps healthy drives from
/// losing a world-load tier. None is counted if the page files cannot be
/// read (including under Wine, where class 144 is unimplemented): the
/// reading without growth, the safe side.
fn commit_ceiling_cached(limit: u64) -> u64 {
    static LAST: Mutex<Option<(Instant, u64)>> = Mutex::new(None);
    cached(&LAST, Instant::now(), COMMIT_SAMPLE_INTERVAL, || {
        limit.saturating_add(larp_core::commit::page_file_growth(
            larp_core::commit::PAGE_FILE_DRIVE_RESERVE,
        ))
    })
}

/// The value in `cell` if it was read less than `every` before `now`, else
/// `read()`, kept with `now`. Readers that find it due at once wait on the
/// lock and take the one fresh reading.
fn cached<T: Copy>(
    cell: &Mutex<Option<(Instant, T)>>,
    now: Instant,
    every: Duration,
    read: impl FnOnce() -> T,
) -> T {
    let mut last = cell.lock().unwrap_or_else(|e| e.into_inner());
    match *last {
        Some((at, value)) if now.saturating_duration_since(at) < every => value,
        _ => {
            let value = read();
            *last = Some((now, value));
            value
        }
    }
}

/// The process's peak committed private memory and peak working set, for
/// the startup phase line: two counters, no walk of the working set. `None`
/// where the system does not report them.
fn peak_memory() -> Option<(u64, u64)> {
    use windows_sys::Win32::System::ProcessStatus::{K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let mut c = PROCESS_MEMORY_COUNTERS {
        cb: size_of::<PROCESS_MEMORY_COUNTERS>() as u32,
        ..Default::default()
    };
    // SAFETY: our own process and a sized structure.
    let filled = unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut c, c.cb) } != 0;
    filled.then_some((c.PeakPagefileUsage as u64, c.PeakWorkingSetSize as u64))
}

impl SystemCommit {
    fn sample() -> Option<Self> {
        let (used, limit) = crate::host::system_commit()?;
        Some(Self {
            used,
            limit,
            ceiling: commit_ceiling_cached(limit),
        })
    }

    /// What the page files can still grow by, as of [`Self::ceiling`].
    fn growable(&self) -> u64 {
        self.ceiling.saturating_sub(self.limit)
    }

    /// The commit still to be had: up to the limit the page files can grow
    /// to (Windows grows them as commit nears the limit); never less than
    /// up to the limit now.
    fn headroom(&self) -> u64 {
        self.ceiling.max(self.limit).saturating_sub(self.used)
    }

    fn report(&self, threshold: u64, phase: &str) {
        let used_mib = self.used >> 20;
        let limit_mib = self.limit >> 20;
        let page_file_can_grow_mib = self.growable() >> 20;
        let headroom_mib = self.headroom() >> 20;
        if self.headroom() < threshold {
            tracing::warn!(
                phase,
                used_mib,
                limit_mib,
                page_file_can_grow_mib,
                headroom_mib,
                warning_below_mib = threshold >> 20,
                "resident graphics pipelines: Windows commit headroom is low. Close other apps, check the Windows page file, or disable pipeline retention and restart."
            );
        } else {
            tracing::info!(
                phase,
                used_mib,
                limit_mib,
                page_file_can_grow_mib,
                headroom_mib,
                "resident graphics pipelines: Windows system commit"
            );
        }
    }
}

/// Graphics pipelines kept for draws, including those retained at warmup, compute
/// pipelines kept resident (all by default; previously dispatched with
/// `LARP_KEEP_COMPUTE=dispatched`), and pipelines released as soon as made
/// because nothing had asked ([`Pending::make`]).
static KEPT_FOR_DRAWS: AtomicU64 = AtomicU64::new(0);
static KEPT_COMPUTE: AtomicU64 = AtomicU64::new(0);
static RELEASED: AtomicU64 = AtomicU64::new(0);

/// Signalled whenever a worker has made a pipeline.
static DONE: (Mutex<()>, Condvar) = (Mutex::new(()), Condvar::new());

/// Waiting allowed per title frame, over all threads.
const WAIT_BUDGET: Duration = Duration::from_millis(500);

/// Pipelines queued and not made yet.
static WAITING: AtomicU64 = AtomicU64::new(0);

/// Pipelines queued and not made yet (for the frame line).
pub(crate) fn waiting() -> u64 {
    WAITING.load(Ordering::Relaxed)
}

/// Non-blocking peek of `p`'s host pipeline: returns `Some` only if already
/// made, without queuing, waiting, or updating drop state.
pub(crate) fn peek(p: &Pending) -> Option<&HostPipeline> {
    p.made.get()?.as_ref()
}

// Select the unbudgeted first-use wait only for a base culling pipeline.
fn run_first_use_wait(
    pending: &Pending,
    wait_for: impl FnOnce(),
    budgeted_wait: impl FnOnce(),
) {
    // Derive the base/quad relationship here so tests exercise the same decision
    // that `ready` makes, rather than passing a precomputed boolean.
    if pending.base.is_none() && super::requires_cull_wait(&pending.shaders) {
        wait_for();
    } else {
        budgeted_wait();
    }
}

/// The host pipeline if it is made (or is made within the frame's budget);
/// queues it on first use.
pub(crate) fn ready(p: &Arc<Pending>) -> Option<&HostPipeline> {
    let frame = crate::frame::current();
    if p.asked.load(Ordering::Relaxed) == u64::MAX
        && p.asked.compare_exchange(u64::MAX, frame, Ordering::Relaxed, Ordering::Relaxed).is_ok()
    {
        if let Some(base) = &p.base {
            // The next start makes the variant with its pipeline ([`listed`]).
            super::created::note_quad(&base.key);
        }
        if !p.computes() {
            // The next start keeps it resident once made ([`drawn_before`]).
            super::created::note_drawn(&p.key);
        } else {
            // The next start keeps it resident under `LARP_KEEP_COMPUTE=dispatched` ([`keep_compute`]).
            super::created::note_dispatched(&p.key);
        }
    }
    if p.made.get().is_none() {
        start(p, REQUESTED);
        // Each wait below marks it waited for only once it actually waits
        // ([`waiting_for`]): a frame's budget used up returns without.
        // When worker spawning failed (`!workers()`), `start` already built `p`
        // synchronously; re-check before applying any budget/wait path.
        if p.made.get().is_none() {
            run_first_use_wait(
                p,
                || {
                    // The title's indirect draws consume this chain's counters; stale
                    // results from a prior frame make visibility flicker.
                    wait_for(p, frame);
                },
                || {
                    match run_budgeted_wait(
                        p.lasting(),
                        p.base.is_some(),
                        &p.dropped_frame,
                        frame,
                        pipeline_wait_budget(),
                        quad_variant_waits(),
                        |budget| wait_budgeted(p, frame, budget),
                        || p.made.get().is_some(),
                    ) {
                        BudgetedWait::SkipQuadVariant => {
                            // `quad_mask` variant: `draw::State::quad_pipeline` seamlessly falls
                            // back to the already-compiled `base` pipeline while workers compile
                            // this variant in the background. Spend 0 ms of the frame's wait
                            // budget so normal pipelines keep the full budget.
                        }
                        BudgetedWait::SkipInFlight => {
                            // Already queued and dropped earlier in this frame: return `None`
                            // immediately (0 us) without spending more frame budget or
                            // escalating into a same-frame `wait_for` / inline `claim()`.
                        }
                        BudgetedWait::Wait(_) => {
                            // `run_budgeted_wait` already ran `wait_budgeted` and recorded
                            // `dropped_frame` if `p.made` is still empty.
                        }
                        BudgetedWait::DefaultPath => {
                            if waits_for_all() {
                                wait_for(p, frame);
                            } else {
                                wait(p, frame);
                                if p.made.get().is_none() && p.lasting() && p.asked.load(Ordering::Relaxed) == frame {
                                    wait_lasting(p, frame);
                                }
                            }
                        }
                    }
                },
            );
        }
    }
    p.made.get()?.as_ref()
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BudgetedWait {
    SkipQuadVariant,
    SkipInFlight,
    Wait(Duration),
    DefaultPath,
}

/// Wait policy for pipelines not yet ready in [`ready`]:
///
/// - `lasting` pipelines (compute + `BAKE_PIXEL_SHADERS`, including lasting
///   quad mask variants) always use `DefaultPath`.
/// - Non-lasting quad mask variants are never waited for unless
///   `LARP_QUAD_VARIANT_WAIT=1` ([`quad_variant_waits`], #1640) — and even then
///   skip the budget under `LARP_PIPELINE_WAIT_MS` (#1277) because
///   `draw::State::quad_pipeline` falls back to the base pipeline.
/// - Without `LARP_PIPELINE_WAIT_MS` (unset or `0`), all other pipelines use
///   `DefaultPath`.
/// - Under `LARP_PIPELINE_WAIT_MS > 0`:
///   - First miss (`dropped_frame == NO_DROPPED_FRAME`) spends up to `budget`
///     so fast PSOs still complete in-frame.
///   - Same-frame repeats (`frame <= dropped_frame`, also covering any earlier
///     concurrent frame when a newer frame already missed) take `SkipInFlight`
///     instead of escalating to same-frame `wait_for` / inline `claim()`.
///   - Strictly later frames (`frame > dropped_frame`) fall back to
///     `DefaultPath` to preserve Issue #335 cross-frame protection for unknown
///     one-time passes.
fn budgeted_wait(
    lasting: bool,
    is_quad_variant: bool,
    dropped_frame: u64,
    frame: u64,
    budget: Option<Duration>,
    quad_variant_waits: bool,
) -> BudgetedWait {
    if lasting {
        return BudgetedWait::DefaultPath;
    }
    if is_quad_variant && !quad_variant_waits {
        return BudgetedWait::SkipQuadVariant;
    }
    match budget {
        Some(_) if is_quad_variant => BudgetedWait::SkipQuadVariant,
        Some(d) if dropped_frame == NO_DROPPED_FRAME => BudgetedWait::Wait(d),
        Some(_) if frame <= dropped_frame => BudgetedWait::SkipInFlight,
        _ => BudgetedWait::DefaultPath,
    }
}

/// Whether a draw waits for its quad mask variant (`Pending::quad_of`)
/// being made, `LARP_QUAD_VARIANT_WAIT=1` (the earlier behaviour). By
/// default it does not: a variant not made yet is made on the thread that
/// waits for it, the title's, a graphics compile of up to 2.7 s in one run
/// at sea with the whole frame held. Drawn with its base pipeline meanwhile,
/// the draw covers the pixels the mask would leave out, for the frames until
/// the workers have made the variant.
fn quad_variant_waits() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = parse_quad_variant_wait(std::env::var("LARP_QUAD_VARIANT_WAIT").ok().as_deref());
        if on {
            tracing::info!("pipelines: draws wait for their quad mask variant being made (LARP_QUAD_VARIANT_WAIT)");
        }
        on
    })
}

/// Records the latest frame in which a pipeline missed its budgeted wait.
/// Uses a monotonic CAS (`fetch_update`) from `NO_DROPPED_FRAME` to the
/// highest missed frame so out-of-order concurrent misses cannot regress the
/// marker to an earlier frame and re-expose a later already-dropped frame to
/// same-frame `DefaultPath` escalation. Because [`budgeted_wait`] only returns
/// `Wait` while `dropped_frame == NO_DROPPED_FRAME`, only threads already
/// inside a budgeted wait before the first miss publishes can call this; once
/// those in-flight misses settle at `F_max`, every strictly later frame
/// (`frame > F_max`) escalates to `DefaultPath` (#335).
fn record_budget_miss(dropped_frame: &AtomicU64, frame: u64) {
    // Clamp below the sentinel so a pathological `u64::MAX` frame can never
    // re-open `BudgetedWait::Wait`.
    let recorded = frame.min(NO_DROPPED_FRAME - 1);
    let _ = dropped_frame.fetch_update(Ordering::AcqRel, Ordering::Acquire, |cur| {
        if cur == NO_DROPPED_FRAME || recorded > cur {
            Some(recorded)
        } else {
            None
        }
    });
}

/// Evaluates [`budgeted_wait`] against a pipeline's `dropped_frame` atomic,
/// invokes `wait_fn` on `BudgetedWait::Wait`, and records the miss via
/// [`record_budget_miss`] if `is_ready()` is still false afterward.
fn run_budgeted_wait(
    lasting: bool,
    is_quad_variant: bool,
    dropped_frame: &AtomicU64,
    frame: u64,
    budget: Option<Duration>,
    quad_variant_waits: bool,
    wait_fn: impl FnOnce(Duration),
    is_ready: impl FnOnce() -> bool,
) -> BudgetedWait {
    let action = budgeted_wait(
        lasting,
        is_quad_variant,
        dropped_frame.load(Ordering::Acquire),
        frame,
        budget,
        quad_variant_waits,
    );
    if let BudgetedWait::Wait(d) = action {
        wait_fn(d);
        if !is_ready() {
            record_budget_miss(dropped_frame, frame);
        }
    }
    action
}

/// The value of `LARP_QUAD_VARIANT_WAIT`: on only for `1`, the spaces around
/// it gone (cmd keeps the space after `set LARP_QUAD_VARIANT_WAIT=1 && ...`,
/// which kept it off). Unset, or not text, is off, as before.
fn parse_quad_variant_wait(value: Option<&str>) -> bool {
    value.is_some_and(|v| v.trim() == "1")
}

fn parse_wait_budget(raw: Option<&str>) -> Option<Duration> {
    let ms = raw?.trim().parse::<u64>().ok()?;
    (ms > 0).then(|| Duration::from_millis(ms))
}

/// `LARP_PIPELINE_WAIT_MS` with the default for a Battlemage card: unset, 8 ms there
/// (#5055, for #4685's multi-second freezes on a B580) and none elsewhere; a value set wins,
/// `0` the unbounded wait.
fn parse_wait_budget_for(raw: Option<&str>, battlemage: bool) -> Option<Duration> {
    match raw.map(str::trim) {
        Some(v) if !v.is_empty() => parse_wait_budget(Some(v)),
        _ => battlemage.then_some(Duration::from_millis(8)),
    }
}

/// Per-frame wait budget (`LARP_PIPELINE_WAIT_MS=<ms>`) for non-lasting graphics pipelines:
/// 8 ms by default on an Intel Battlemage card under Windows ([`parse_wait_budget_for`]),
/// opt-in elsewhere. Unset or 0 elsewhere keeps the default wait path.
fn pipeline_wait_budget() -> Option<Duration> {
    static BUDGET: OnceLock<Option<Duration>> = OnceLock::new();
    *BUDGET.get_or_init(|| {
        let budget = parse_wait_budget_for(
            std::env::var("LARP_PIPELINE_WAIT_MS").ok().as_deref(),
            crate::host::is_intel_battlemage(),
        );
        if let Some(d) = budget {
            tracing::info!(
                budget_ms = d.as_millis() as u64,
                "pipelines: graphics pipelines use opt-in per-frame wait budget (LARP_PIPELINE_WAIT_MS)"
            );
        }
        budget
    })
}

/// How compute pipelines are retained after being made (`LARP_KEEP_COMPUTE`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum KeepCompute {
    /// Keep every compute pipeline resident once made (the default).
    All,
    /// Keep only compute pipelines dispatched in earlier runs (`created::dispatched`).
    Dispatched,
}

/// The words `LARP_KEEP_COMPUTE` takes.
const KEEP_COMPUTE_WORDS: [&str; 2] = ["all", "dispatched"];

/// Parses `LARP_KEEP_COMPUTE`: `dispatched` selects selective retention;
/// unset, empty, `all`, or any unknown value (with a warning via
/// `larp_core::switch::word_in`) keeps every compute pipeline.
fn parse_keep_compute(value: Option<&std::ffi::OsStr>) -> KeepCompute {
    match larp_core::switch::word_in("LARP_KEEP_COMPUTE", value, &KEEP_COMPUTE_WORDS) {
        Some("dispatched") => KeepCompute::Dispatched,
        _ => KeepCompute::All,
    }
}

/// Whether a compute pipeline with `key` is kept resident once made, given the
/// parsed `LARP_KEEP_COMPUTE` mode, whether dispatches wait in full
/// ([`waits_for_all`]), and the keys of compute pipelines dispatched in earlier
/// runs (`listed`).
///
/// Falls back to keeping every compute pipeline when `mode` is `All`, when
/// full waits are disabled, or when `listed` is empty (first run, or missing,
/// unreadable, or corrupt history).
fn keep_compute_for(mode: KeepCompute, waits_for_all: bool, listed: &HashSet<String>, key: &str) -> bool {
    match mode {
        KeepCompute::All => true,
        KeepCompute::Dispatched => !waits_for_all || listed.is_empty() || listed.contains(key),
    }
}

/// Whether a compute pipeline is kept from its making on. Every one, unless
/// `LARP_KEEP_COMPUTE=dispatched`: then only the ones dispatches of earlier
/// runs asked for (`created::dispatched`), every one while none is listed, and
/// only while a dispatch waits for a pipeline being made ([`waits_for_all`]).
/// The rest are made for their blob and released, or passed over where the blob
/// is on disk; a dispatch that asks for one waits while it is made again from
/// its blob (dispatches are [`Pending::lasting`]) and lists it for the next
/// start.
fn keep_compute(key: &str) -> bool {
    static MODE: OnceLock<KeepCompute> = OnceLock::new();
    static LISTED: OnceLock<HashSet<String>> = OnceLock::new();
    let mode = *MODE.get_or_init(|| {
        let mode = parse_keep_compute(std::env::var_os("LARP_KEEP_COMPUTE").as_deref());
        if mode == KeepCompute::Dispatched {
            tracing::info!(
                waits = waits_for_all(),
                "pipelines: only compute pipelines dispatched in earlier runs are kept once made, while dispatches wait \
                 for theirs (LARP_KEEP_COMPUTE=dispatched)"
            );
        }
        mode
    });
    if mode == KeepCompute::All || !waits_for_all() {
        return true;
    }
    let listed = LISTED.get_or_init(|| {
        let listed = super::created::dispatched();
        tracing::info!(
            count = listed.len(),
            "pipelines: compute pipelines dispatched in earlier runs (LARP_KEEP_COMPUTE)"
        );
        listed
    });
    keep_compute_for(mode, true, listed, key)
}

/// Whether a draw or dispatch whose pipeline is being made waits for it,
/// however long that takes: nothing is dropped for a pipeline that is
/// being made. On where the title's watchdog can be fed
/// ([`feed_watchdog_at`]: this build of the title); otherwise the frame's
/// budget ([`wait`]) and the waits past it ([`wait_lasting`]).
///
/// Two cold runs dropped the first frames of work the title
/// sets up once and then carries from frame to frame (hair strands, the
/// sky's and the lights' caches), and stayed wrong minutes after every
/// pipeline was made (hair broken, the scene darker); a warm run,
/// same build, dropped almost nothing and was right. A warm run's late
/// pipeline is rare (18 first drops in all of it) and costs one load or
/// compile (a tenth of a second mostly; graphics ones are made on the
/// waiting thread), so it is waited for too.
///
/// Read once: the runner tells the heartbeat ([`feed_watchdog_at`]) after
/// loading the title's image and before the title runs, so no draw or
/// dispatch reads it before. Told after a first read, the waits would stay
/// those of a build whose watchdog is not fed.
fn waits_for_all() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = HEARTBEAT.load(Ordering::Relaxed) != 0;
        tracing::info!(
            on,
            "pipelines: draws and dispatches wait for every pipeline being made, however long (where the title's \
             watchdog is fed)"
        );
        on
    })
}

/// The title's watchdog heartbeat (0: not known for this build).
static HEARTBEAT: AtomicUsize = AtomicUsize::new(0);

/// The title's watchdog heartbeat is at `at` (`larp_loader::watchdog_heartbeat`).
pub(crate) fn feed_watchdog_at(at: usize) {
    HEARTBEAT.store(at, Ordering::Relaxed);
    feeder();
}

/// Whether the watchdog is fed for the whole run and not only while a title
/// thread waits for a pipeline: with GPU-based validation on
/// (`LARP_D3D12_GBV` with the debug layer; [`crate::host::d3d12_gbv_on`]). Validation
/// patches every shader, a pipeline's first use then takes a third of a
/// second to a second with no title thread in [`wait_for`], and the
/// world's first frame outlasts the watchdog's 30 seconds (one run
/// was ended by the watchdog). A frame's time under validation
/// says nothing the watchdog should judge.
fn feeds_always() -> bool {
    crate::host::d3d12_gbv_on()
}

/// Title threads waiting in [`wait_for`] now.
static IN_WAIT: AtomicU64 = AtomicU64::new(0);

/// A stretch of time in which title threads waited for pipelines
/// ([`wait_for`]), from the first wait to the last one's end with less
/// than a second between waits.
struct Episode {
    began: Instant,
    frame: u64,
    /// Library loads and compiles so far when it began, and those made by
    /// title threads ([`MADE_HERE`]).
    made: u64,
    here: u64,
    waits: u64,
    longest: Duration,
    /// When the last wait ended (`None` while one is under way).
    ended: Option<Instant>,
    /// When it was last said while under way ([`tell_episode`]).
    told: Option<Instant>,
}

static EPISODE: Mutex<Option<Episode>> = Mutex::new(None);

/// Library loads and compiles so far.
fn made_so_far() -> u64 {
    super::blobs::MADE.load(Ordering::Relaxed) + super::blobs::LOADED.load(Ordering::Relaxed)
}

/// Episodes under a second, and their milliseconds (said in the
/// "host pipelines: all made" line).
static SHORT: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// A title thread's waits for a pipeline a draw or dispatch needs
/// ([`ready`]), for the stats line ([`since_report`]): in full
/// ([`wait_for`], the default) or within a frame's budget ([`wait`],
/// [`wait_budgeted`], [`wait_lasting`]). Those under way, of them those
/// making the pipeline themselves ([`make_here`] runs only in these waits),
/// and those ended since the last report with their microseconds and the
/// longest one's. Each title thread's wait is one: several threads waiting
/// for the same pipeline are several waits and their times add up (each
/// thread stood still that long). All of it moves under one lock
/// ([`WAITS`]), so a report takes each wait whole: under way, or ended with
/// its time, never its count in one line and its time in the next.
///
/// The counters beside these that are read without a lock stay as they
/// are ([`IN_WAIT`], [`HERE_NOW`], [`BLOCKED_US`]): the watchdog's feeder
/// reads `IN_WAIT` every half second ([`feeder`]), the first and last
/// waiter begin and end an episode by it, and [`making_now`] and
/// [`blocked_ms`] serve other lines; none of them should wait on this lock.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Waits {
    under_way: u64,
    making: u64,
    ended: u64,
    us: u64,
    longest_us: u64,
}

impl Waits {
    fn begin(&mut self) {
        self.under_way += 1;
    }

    /// One under way makes its pipeline itself ([`make_here`]) or is done.
    fn making(&mut self, begins: bool) {
        self.making = if begins { self.making + 1 } else { self.making.saturating_sub(1) };
    }

    /// One under way ended after `us` microseconds.
    fn end(&mut self, us: u64) {
        self.under_way = self.under_way.saturating_sub(1);
        self.ended += 1;
        self.us = self.us.saturating_add(us);
        self.longest_us = self.longest_us.max(us);
    }

    /// The ended ones since the last take (none are left) and those under
    /// way.
    fn take(&mut self) -> Waits {
        let (under_way, making) = (self.under_way, self.making);
        std::mem::replace(self, Waits { under_way, making, ..Waits::default() })
    }
}

static WAITS: Mutex<Waits> =
    Mutex::new(Waits { under_way: 0, making: 0, ended: 0, us: 0, longest_us: 0 });

fn waits() -> std::sync::MutexGuard<'static, Waits> {
    WAITS.lock().unwrap_or_else(|e| e.into_inner())
}

/// Library loads and compiles at the last [`since_report`].
static MADE_AT_REPORT: AtomicU64 = AtomicU64::new(0);

/// The in-play creations (`super::blobs::in_play_counts`) at the last
/// [`since_report`].
static IN_PLAY_AT_REPORT: Mutex<InPlaySplit> = Mutex::new(InPlaySplit::ZERO);

/// The creations a title thread waited for (`super::blobs::in_play`), from
/// their blob and compiled without one, and the microseconds in the driver's
/// creation call of each kind.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct InPlaySplit {
    from_blob: u64,
    from_blob_us: u64,
    compiled: u64,
    compiled_us: u64,
}

impl InPlaySplit {
    const ZERO: InPlaySplit = InPlaySplit { from_blob: 0, from_blob_us: 0, compiled: 0, compiled_us: 0 };

    /// The counts as `super::blobs::in_play_counts` gives them. Its
    /// milliseconds are whole microseconds divided by 1000; rounding gives
    /// the microseconds back for the totals a run reaches (hours of them).
    fn of((from_blob, compiled): (super::blobs::InPlay, super::blobs::InPlay)) -> Self {
        let us = |ms: f64| (ms * 1e3).round() as u64;
        Self {
            from_blob: from_blob.n,
            from_blob_us: us(from_blob.total_ms),
            compiled: compiled.n,
            compiled_us: us(compiled.total_ms),
        }
    }

    /// What was added between `before` and `self`, two readings of running
    /// totals.
    fn since(self, before: Self) -> Self {
        Self {
            from_blob: self.from_blob.saturating_sub(before.from_blob),
            from_blob_us: self.from_blob_us.saturating_sub(before.from_blob_us),
            compiled: self.compiled.saturating_sub(before.compiled),
            compiled_us: self.compiled_us.saturating_sub(before.compiled_us),
        }
    }
}

/// What [`since_report`] returns, for the stats line every 5 s. The
/// pipelines made (loaded or compiled) and the title threads' waits for them
/// ([`Waits`]) that ended since the last call, with their microseconds and
/// the longest; then, as they are at this call, what is under way. A wait or a make counts
/// when it ends: one that spans the call is not among the ended ones yet
/// (a compile can take many seconds), so the ones under way are said beside
/// them, and once it ends its whole time is counted in that later stretch,
/// none in the earlier one. Waits are per title thread ([`Waits`]): two
/// threads waiting for the same pipeline are two waits, not one stall.
/// The counts say whether pipelines were made or waited for in the stretch,
/// not which frame a wait made long: the "waited for its pipeline in play"
/// records ([`long_in_play`]) say that.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct SinceReport {
    pub(crate) made: u64,
    pub(crate) waits: u64,
    pub(crate) waited_us: u64,
    pub(crate) longest_us: u64,
    /// Title threads waiting for a pipeline now, taken with the ended waits
    /// ([`Waits`]).
    pub(crate) waiting_now: u64,
    /// Of those, the ones making it themselves now ([`make_here`]).
    pub(crate) making_now: u64,
    /// Workers making one now ([`BUSY`]), read at the call: compiling that
    /// goes on whether or not a title thread waits for it.
    pub(crate) workers_making: u64,
    /// Pipelines queued and not made yet ([`waiting`]).
    pub(crate) queued: u64,
    /// Creations in the stretch that a title thread waited for
    /// (`super::blobs::in_play`): from their blob, and the microseconds in
    /// the driver's creation call for them. The count and the microseconds
    /// are two running totals read one after the other, not as a pair: a
    /// creation that ends during the read can have its count in this
    /// stretch and its time in the next. Summed over stretches both are
    /// exact.
    pub(crate) in_play_from_blob: u64,
    pub(crate) in_play_from_blob_us: u64,
    /// The same, compiled without a blob.
    pub(crate) in_play_compiled: u64,
    pub(crate) in_play_compiled_us: u64,
}

/// The pipelines made and the ended waits since the last call, and what is
/// under way now ([`SinceReport`]).
pub(crate) fn since_report() -> SinceReport {
    let made = made_so_far();
    let before = MADE_AT_REPORT.swap(made, Ordering::Relaxed);
    let taken = waits().take();
    let in_play = {
        let now = InPlaySplit::of(super::blobs::in_play_counts());
        let mut at = IN_PLAY_AT_REPORT.lock().unwrap_or_else(|e| e.into_inner());
        now.since(std::mem::replace(&mut *at, now))
    };
    SinceReport {
        made: made.saturating_sub(before),
        waits: taken.ended,
        waited_us: taken.us,
        longest_us: taken.longest_us,
        waiting_now: taken.under_way,
        making_now: taken.making,
        workers_making: BUSY.load(Ordering::Relaxed),
        queued: WAITING.load(Ordering::Relaxed),
        in_play_from_blob: in_play.from_blob,
        in_play_from_blob_us: in_play.from_blob_us,
        in_play_compiled: in_play.compiled,
        in_play_compiled_us: in_play.compiled_us,
    }
}

/// Every microsecond a title thread spent in a pipeline wait scope, sampled
/// or not, including time in a compile past the frame's budget. Sequential
/// waits for one draw add up; the scopes do not nest.
static BLOCKED_US: AtomicU64 = AtomicU64::new(0);

/// [`BLOCKED_US`] in ms, for the log.
fn blocked_ms() -> f64 {
    BLOCKED_US.load(Ordering::Relaxed) as f64 / 1e3
}

/// Waits for `p` until it is made: on this thread if no worker has taken
/// it and [`claim`] gives this thread a compile permit, else until a worker
/// has made it. The watchdog is fed meanwhile ([`feeder`]).
///
/// A compute pipeline goes to the workers while there are any, at the
/// front of the queue ([`bump`]): one can take a driver many seconds, and
/// only a worker's compile runs under the compiler guard ([`guard_start`]).
/// The permits kept for asked-for work ([`URGENT_RESERVE`]) let a worker
/// start it while queued work fills its share.
fn wait_for(p: &Arc<Pending>, frame: u64) {
    let _zone = larp_tracy::zone!("pipeline: wait until made");
    waiting_for(p);
    feeder();
    waits().begin();
    if IN_WAIT.fetch_add(1, Ordering::Relaxed) == 0 {
        let mut episode = EPISODE.lock().unwrap_or_else(|e| e.into_inner());
        match episode.as_mut() {
            Some(e) => e.ended = None,
            None => {
                *episode = Some(Episode {
                    began: Instant::now(),
                    frame,
                    made: made_so_far(),
                    here: MADE_HERE.load(Ordering::Relaxed),
                    waits: 0,
                    longest: Duration::ZERO,
                    ended: None,
                    told: None,
                })
            }
        }
    }
    let started = Instant::now();
    // Made here unless it is compute and a worker can make it; with no
    // worker left (none started, or the last one lost) it is made here.
    // Note: with a single worker (`LARP_PRELOAD_THREADS=1`), `urgent_reserve`
    // is 0, so a compute wait queues behind whatever background compile that
    // worker is running (honouring the user's 1-compile memory cap).
    let limited = title_compile_limit();
    let inline = || !limited || !p.computes() || WORKERS.load(Ordering::Relaxed) == 0;
    let mut here = false;
    let mut permit = None;
    if inline() {
        if !limited {
            here = claim_unbounded(p);
        } else {
            match claim(p) {
                Claimed::Here(taken) => {
                    here = true;
                    permit = Some(taken);
                }
                Claimed::NoPermit => {
                    LEFT_TO_WORKERS.fetch_add(1, Ordering::Relaxed);
                }
                Claimed::NotQueued => {}
            }
        }
    } else if matches!(p.queue_state.load(Ordering::Relaxed), QUEUED | REQUESTED) {
        // Not taken by a worker yet: made on this thread before.
        LEFT_TO_WORKERS.fetch_add(1, Ordering::Relaxed);
    }
    if !here {
        let _noted = crate::stall::doing(crate::stall::Doing::PipelineWait, frame);
        // Still asked for and not taken: next for a worker with a permit.
        bump(p);
        let (lock, done) = &DONE;
        let mut said = Duration::from_secs(60);
        loop {
            // A worker that took it ([`Queue::pop`] sets its maker under the
            // queue's lock) runs below normal, this thread does not, so it is
            // raised for as long as it makes it; outside `DONE`'s lock.
            boost_maker(p);
            {
                let held = lock.lock().unwrap_or_else(|e| e.into_inner());
                if p.made.get().is_some() {
                    break;
                }
                let _ = done
                    .wait_timeout(held, Duration::from_secs(1))
                    .unwrap_or_else(|e| e.into_inner());
            }
            if p.made.get().is_some() {
                break;
            }
            if started.elapsed() >= said {
                said *= 2;
                tracing::warn!(
                    s = started.elapsed().as_secs(),
                    being_made = waiting(),
                    shaders = ?p.shaders,
                    "pipeline: a draw or dispatch is still waiting for it"
                );
            }
            // A permit given back meanwhile, and still not taken by a
            // worker: this thread's after all. Check `queue_state` first so
            // waking for another pipeline's completion does not contend on
            // `QUEUE` once a worker has already taken this one.
            if limited
                && inline()
                && matches!(p.queue_state.load(Ordering::Relaxed), QUEUED | REQUESTED)
                && let Claimed::Here(taken) = claim(p)
            {
                here = true;
                permit = Some(taken);
                break;
            }
        }
    }
    if here {
        let _noted = crate::stall::doing(crate::stall::Doing::PipelineMake, frame);
        make_here(p, permit);
    }
    let waited = started.elapsed();
    BLOCKED_US.fetch_add(waited.as_micros() as u64, Ordering::Relaxed);
    waits().end(waited.as_micros() as u64);
    if long_in_play(waited, holding_input()) {
        // Said for the first 16 and then at each power of two: which pipeline
        // a frame of the world stood for, and whether this thread made it.
        static SAID: AtomicU64 = AtomicU64::new(0);
        let nth = SAID.fetch_add(1, Ordering::Relaxed) + 1;
        if nth <= 16 || nth.is_power_of_two() {
            let (from_blob, compiled) = super::blobs::in_play_counts();
            tracing::info!(
                ms = waited.as_millis() as u64,
                made_by_this_thread = here,
                compute = p.computes(),
                lasting = p.lasting(),
                shaders = ?p.shaders,
                nth,
                frame,
                pso = %p.key(),
                quad = p.base.is_some(),
                base_pso = p.base.as_ref().map(|base| base.key()),
                created_in_play = from_blob.n + compiled.n,
                created_in_play_from_blob = from_blob.n,
                from_blob_driver_ms = format_args!("{:.1}", from_blob.total_ms),
                from_blob_longest_ms = format_args!("{:.1}", from_blob.longest_ms),
                created_in_play_compiled = compiled.n,
                compiled_driver_ms = format_args!("{:.1}", compiled.total_ms),
                compiled_longest_ms = format_args!("{:.1}", compiled.longest_ms),
                blocked_ms_total = format_args!("{:.3}", blocked_ms()),
                "pipeline: a draw or dispatch waited for its pipeline in play"
            );
        }
    }
    let mut episode = EPISODE.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(e) = episode.as_mut() {
        e.waits += 1;
        e.longest = e.longest.max(waited);
        if IN_WAIT.fetch_sub(1, Ordering::Relaxed) == 1 {
            e.ended = Some(Instant::now());
        }
    } else {
        IN_WAIT.fetch_sub(1, Ordering::Relaxed);
    }
}

/// A wait for a pipeline long enough to be seen as a hitch.
const LONG_WAIT: Duration = Duration::from_millis(250);

/// Whether a wait of `waited` is said in the log ([`wait_for`]): a long one
/// once the title has its input (while it is held at its menu every draw
/// waits for the pipelines being made, and the count across the top says so).
fn long_in_play(waited: Duration, holding: bool) -> bool {
    !holding && waited >= LONG_WAIT
}

/// Ends the episode if no wait is under way and the last ended a second
/// ago or more: said in a line if it took a second or more.
fn end_episode() {
    let mut episode = EPISODE.lock().unwrap_or_else(|e| e.into_inner());
    let Some(e) = episode.as_ref() else { return };
    let Some(ended) = e.ended else { return };
    if IN_WAIT.load(Ordering::Relaxed) != 0 || ended.elapsed() < Duration::from_secs(1) {
        return;
    }
    let took = ended.duration_since(e.began);
    if took >= Duration::from_secs(1) {
        let (from_blob, compiled) = super::blobs::in_play_counts();
        tracing::debug!(
            frames_begun_meanwhile = crate::frame::current().saturating_sub(e.frame),
            first_frame = e.frame,
            s = format_args!("{:.1}", took.as_secs_f64()),
            pipelines_made_meanwhile = made_so_far().saturating_sub(e.made),
            made_by_title_threads = MADE_HERE.load(Ordering::Relaxed).saturating_sub(e.here),
            created_in_play = from_blob.n + compiled.n,
            created_in_play_from_blob = from_blob.n,
            from_blob_driver_ms = format_args!("{:.1}", from_blob.total_ms),
            from_blob_longest_ms = format_args!("{:.1}", from_blob.longest_ms),
            created_in_play_compiled = compiled.n,
            compiled_driver_ms = format_args!("{:.1}", compiled.total_ms),
            compiled_longest_ms = format_args!("{:.1}", compiled.longest_ms),
            blocked_ms_total = format_args!("{:.3}", blocked_ms()),
            waits = e.waits,
            longest_s = format_args!("{:.1}", e.longest.as_secs_f64()),
            still_being_made = waiting(),
            "pipelines: title threads waited for pipelines being made"
        );
    } else {
        SHORT[0].fetch_add(1, Ordering::Relaxed);
        SHORT[1].fetch_add(took.as_millis() as u64, Ordering::Relaxed);
    }
    *episode = None;
}

/// Says an episode under way every 30 s (its end is said by
/// [`end_episode`]; in one run it never ended, and no single wait reached
/// the minute that [`wait_for`] warns at): how long so far, the pipelines
/// made meanwhile (by anyone: loaded or compiled), and who is making what.
fn tell_episode() {
    const EVERY: Duration = Duration::from_secs(30);
    let mut episode = EPISODE.lock().unwrap_or_else(|e| e.into_inner());
    let Some(e) = episode.as_mut() else { return };
    if e.told.unwrap_or(e.began).elapsed() < EVERY {
        return;
    }
    e.told = Some(Instant::now());
    let workers = WORKERS.load(Ordering::Relaxed);
    let busy = BUSY.load(Ordering::Relaxed);
    tracing::debug!(
        s = e.began.elapsed().as_secs(),
        first_frame = e.frame,
        frames_begun_meanwhile = crate::frame::current().saturating_sub(e.frame),
        pipelines_made_meanwhile = made_so_far().saturating_sub(e.made),
        made_by_title_threads = MADE_HERE.load(Ordering::Relaxed).saturating_sub(e.here),
        waits_ended = e.waits,
        title_threads_waiting = IN_WAIT.load(Ordering::Relaxed),
        title_threads_making = HERE_NOW.load(Ordering::Relaxed),
        workers_making = busy,
        workers_idle = workers.saturating_sub(busy),
        being_made = waiting(),
        "pipelines: title threads are waiting for pipelines being made (every 30 s while it lasts)"
    );
}

/// Starts, once, the thread that feeds the title's watchdog twice a second
/// while pipelines are queued or being made ([`WAITING`]) or a title thread
/// waits for one, or all the time ([`feeds_always`]) (its heartbeat changes,
/// as when the title advances: the watchdog ends the title after 30 seconds
/// without a change), and ends the wait episodes ([`end_episode`]).
///
/// While the queue is not empty, and not only while a title thread waits
/// in here: at its start the title maps its memory pool for some hundred
/// frames' worth of time without ending a frame, in no call of ours, and
/// that stretch grows with what the workers compile beside it (2.3 s with
/// every pipeline loaded from its blob in one run; with the blobs refused
/// and compiled anew, 88 s in another, and three more were ended by
/// the watchdog 30 s into it with no wait of ours under way).
fn feeder() {
    static STARTED: std::sync::Once = std::sync::Once::new();
    STARTED.call_once(|| {
        let spawned = std::thread::Builder::new().name("larp-watchdog-feed".into()).spawn(|| {
            let mut fed = false;
            loop {
                std::thread::sleep(Duration::from_millis(500));
                let at = HEARTBEAT.load(Ordering::Relaxed);
                if at != 0
                    && (WAITING.load(Ordering::Relaxed) != 0
                        || IN_WAIT.load(Ordering::Relaxed) != 0
                        || AT_PHASES.load(Ordering::Relaxed)
                        || feeds_always())
                {
                    // SAFETY: the heartbeat of this build of the title
                    // (`larp_loader::watchdog_heartbeat`), an aligned
                    // 8-byte value in its mapped data; the title only
                    // stores times there and compares them.
                    unsafe { (*(at as *const AtomicU64)).fetch_add(1, Ordering::Relaxed) };
                    FEEDS.fetch_add(1, Ordering::Relaxed);
                    if !fed {
                        fed = true;
                        if feeds_always() {
                            tracing::info!("title's watchdog: fed for the whole run (GPU-based validation is on)");
                        } else {
                            tracing::info!("title's watchdog: fed while pipelines are being made");
                        }
                    }
                }
                end_episode();
                tell_episode();
            }
        });
        if let Err(e) = spawned {
            tracing::warn!(error = %e, "title's watchdog: no thread to feed it");
        }
    });
}

/// Times the watchdog was fed ([`feeder`]).
static FEEDS: AtomicU64 = AtomicU64::new(0);

/// The waits past the frame's budget ([`wait_lasting`]) go only to work
/// the title asks for once (as first made they did not):
///
/// - Only in the frame a pipeline is first asked for. A program the title
///   runs every frame asks again in the next one and loses one frame's
///   output; one it runs once has no next frame. At world entry in one cold run
///   753 pipelines' lasting work and 562 others
///   were dropped in one frame; "made after drops" showed most of them
///   running every frame (CS_ComputeImposterTransform: 16,294 dispatches
///   dropped over 54 frames), and 15 of the 17 waits were lost, at
///   4 s a frame, until the 60 s the run had were gone.
/// - The pipeline waited for goes to the front of the queue: it waited
///   behind the 1,145 asked for before it, which a 4 s wait cannot outlast.
/// - In place of 60 s per run: waits bank a quarter of the time that
///   passes, up to this, so later once-work (a character baked as it
///   streams in) still finds some, and frames are held for no more than a
///   quarter of any long stretch.
const LASTING_BANK: Duration = Duration::from_secs(8);

/// Puts `p`, asked for and not taken by a worker yet, at the front of the queue.
fn bump(p: &Arc<Pending>) {
    let mut queue = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
    if p.queue_state.load(Ordering::Relaxed) == REQUESTED {
        // The entry further back is passed over once a worker has taken it.
        queue.requested.push_front(p.clone());
    }
}

/// A draw or dispatch keeps what it would write when its pipeline is still
/// being made:
///
/// - A graphics pipeline no worker has taken yet is made by the title's
///   thread that waits for it, within the frame's wait ([`wait`]), not
///   behind the queued ones, while a compile permit is free for it. In one
///   run the workers were
///   at the compute programs a change had made new (1,757 queued), and the
///   decoration bake's first draw (`PS_BakeDecorations`) waited
///   its 500 ms for one of them to come free and was dropped: its pipeline
///   was made 0.8 s after its first bind, the driver's part in 11 ms.
///   Graphics pipelines took a driver at most 2.1 s in those runs
///   (90% under 0.45 s); compute pipelines up to 14 s (90% under 2.6 s),
///   and are left to the workers.
/// - A draw or dispatch whose loss lasts ([`Pending::lasting`]) waits on
///   past the frame's wait ([`wait_lasting`]).
///
/// Takes `p` from the queue for the calling thread to make, if it is queued,
/// no worker has taken it ([`Queue::pop`] passes it over then) and a title
/// thread's compile permit is free ([`PermitLimits::inline`]): each compile
/// beside the workers' holds driver memory of its own and slows the others.
/// Without a permit it stays queued, asked for, for a worker.
fn claim(p: &Pending) -> Claimed<'static> {
    claim_in(&QUEUE, &AVAILABLE, p)
}

/// [`claim`] on `queue`; the permit wakes `available`'s waiters when given back.
fn claim_in<'a>(queue: &'a Mutex<Queue>, available: &'a Condvar, p: &Pending) -> Claimed<'a> {
    {
        let mut held = queue.lock().unwrap_or_else(|e| e.into_inner());
        let state = p.queue_state.load(Ordering::Relaxed);
        if state != QUEUED && state != REQUESTED {
            return Claimed::NotQueued;
        }
        if !held.permits.admits_inline() {
            return Claimed::NoPermit;
        }
        held.permits.take_inline();
        p.queue_state.store(MAKING, Ordering::Relaxed);
    }
    Claimed::Here(CompilePermit {
        queue,
        available,
        holder: Holder::TitleThread,
    })
}

/// Takes `p` from the queue without a compile permit when
/// `LARP_TITLE_COMPILE_LIMIT=0`, restoring unbounded inline compilation.
fn claim_unbounded(p: &Pending) -> bool {
    claim_unbounded_in(&QUEUE, p)
}

fn claim_unbounded_in(queue: &Mutex<Queue>, p: &Pending) -> bool {
    let _held = queue.lock().unwrap_or_else(|e| e.into_inner());
    let state = p.queue_state.load(Ordering::Relaxed);
    if state != QUEUED && state != REQUESTED {
        return false;
    }
    p.queue_state.store(MAKING, Ordering::Relaxed);
    true
}

/// Makes `p` on this thread (under `permit` when `LARP_TITLE_COMPILE_LIMIT` is
/// on, given back once made): counted as a worker counts it,
/// and the last one made says the queue ran out as a worker would (in one run
/// title threads made the last ones of world entry, and the "all
/// made" line after it never came).
///
/// Its creation counts towards the in-play split as a worker's does: the
/// wait that called it marked it waited for first ([`waiting_for`],
/// [`super::blobs::in_play`]).
fn make_here(p: &Pending, permit: Option<CompilePermit<'_>>) {
    HERE_NOW.fetch_add(1, Ordering::Relaxed);
    waits().making(true);
    let began = Instant::now();
    p.make(None);
    let elapsed = began.elapsed();
    drop(permit);
    waits().making(false);
    HERE_NOW.fetch_sub(1, Ordering::Relaxed);
    MADE_HERE.fetch_add(1, Ordering::Relaxed);
    MAKE_TIMES.add_elapsed(finished(p), elapsed);
}

/// Makes graphics pipeline `p` on this thread if [`claim`] gives it to it (or
/// without a permit when `LARP_TITLE_COMPILE_LIMIT=0`); else, or for a compute
/// pipeline, puts it at the front of the queue, for the next worker with a
/// permit. Whether it made it.
fn make_here_or_bump(p: &Arc<Pending>) -> bool {
    if !p.computes() {
        if !title_compile_limit() {
            if claim_unbounded(p) {
                make_here(p, None);
                return true;
            }
        } else {
            match claim(p) {
                Claimed::Here(permit) => {
                    make_here(p, Some(permit));
                    return true;
                }
                Claimed::NoPermit => {
                    LEFT_TO_WORKERS.fetch_add(1, Ordering::Relaxed);
                }
                Claimed::NotQueued => {}
            }
        }
    }
    bump(p);
    false
}

/// Pipelines made by the title's threads that waited for them ([`claim`]).
static MADE_HERE: AtomicU64 = AtomicU64::new(0);
/// Title threads making a pipeline now ([`make_here`]), workers making one
/// now, and workers started ([`workers`]).
static HERE_NOW: AtomicU64 = AtomicU64::new(0);
static BUSY: AtomicU64 = AtomicU64::new(0);
static WORKERS: AtomicU64 = AtomicU64::new(0);

/// Pipelines being made now, by workers and by title threads.
pub(crate) fn making_now() -> u64 {
    BUSY.load(Ordering::Relaxed) + HERE_NOW.load(Ordering::Relaxed)
}

/// What all of a frame's waits past its budget may take ([`wait_lasting`]).
const LASTING_FRAME: Duration = Duration::from_secs(4);

/// Waits on for `p` after the frame's budget ([`wait`]) when what its draw
/// or dispatch writes would be lost for good: up to [`LASTING_FRAME`] for
/// all of a frame's such waits together, and what is banked
/// ([`LASTING_BANK`]), so no frame is held anywhere near the title's watchdog (about 30 s
/// without its main thread advancing, `larp-loader` `hooks`). A compute
/// pipeline is waited for, not made here: one can take a driver many
/// seconds, and a wait can end.
fn wait_lasting(p: &Arc<Pending>, frame: u64) {
    let _zone = larp_tracy::zone!("pipeline: wait past the frame's budget");
    /// The frame `frame_spent` is of; what was taken of it; what is
    /// banked ([`LASTING_BANK`]) and when that was last counted.
    struct Spent {
        frame: u64,
        frame_spent: Duration,
        bank: Option<(Duration, Instant)>,
    }
    static SPENT: Mutex<Spent> = Mutex::new(Spent {
        frame: u64::MAX,
        frame_spent: Duration::ZERO,
        bank: None,
    });
    let left = {
        let mut spent = SPENT.lock().unwrap_or_else(|e| e.into_inner());
        if spent.frame != frame {
            (spent.frame, spent.frame_spent) = (frame, Duration::ZERO);
        }
        let now = Instant::now();
        let (banked, at) = spent.bank.unwrap_or((LASTING_BANK, now));
        let room = (banked + now.duration_since(at) / 4).min(LASTING_BANK);
        spent.bank = Some((room, now));
        let left = LASTING_FRAME.saturating_sub(spent.frame_spent).min(room);
        spent.frame_spent += left;
        if let Some((banked, _)) = spent.bank.as_mut() {
            *banked = banked.saturating_sub(left);
        }
        left
    };
    if left.is_zero() {
        return;
    }
    waiting_for(p);
    let started = Instant::now();
    waits().begin();
    if !make_here_or_bump(p) {
        until_made(p, left);
    }
    let whole = started.elapsed();
    BLOCKED_US.fetch_add(whole.as_micros() as u64, Ordering::Relaxed);
    waits().end(whole.as_micros() as u64);
    let waited = whole.min(left);
    {
        let mut spent = SPENT.lock().unwrap_or_else(|e| e.into_inner());
        if spent.frame == frame {
            spent.frame_spent = spent.frame_spent.saturating_sub(left - waited);
        }
        if let Some((banked, _)) = spent.bank.as_mut() {
            *banked = (*banked + (left - waited)).min(LASTING_BANK);
        }
    }
    let kept = p.made.get().is_some();
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        tracing::debug!(
            frame,
            ms = waited.as_millis() as u64,
            kept,
            "pipeline: a draw or dispatch whose loss would last waited for it past the frame's budget (the first)"
        );
    });
    KEPT[usize::from(!kept)].fetch_add(1, Ordering::Relaxed);
    KEPT_MS.fetch_add(waited.as_millis() as u64, Ordering::Relaxed);
}

/// Waits past the frames' budgets ([`wait_lasting`]) that ended with the
/// pipeline made, and those that did not; and their milliseconds.
static KEPT: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
static KEPT_MS: AtomicU64 = AtomicU64::new(0);

/// Waits until `p` is made or `left` has passed. At each wake the worker
/// making it, once one has taken it, is raised to normal priority
/// ([`boost_maker`]), outside `DONE`'s lock; `made` is looked at under the
/// lock before each wait, and set before the lock is taken to notify, so no
/// notification is missed. A pipeline still queued when the wait begins has
/// no maker to raise, and the next wake may be its own completion: the
/// worker that takes it raises itself then, the ask being made before
/// ([`boost_on_pop`]).
fn until_made(p: &Pending, left: Duration) {
    let started = Instant::now();
    let (lock, done) = &DONE;
    loop {
        boost_maker(p);
        let held = lock.lock().unwrap_or_else(|e| e.into_inner());
        if p.made.get().is_some() {
            break;
        }
        let rest = left.saturating_sub(started.elapsed());
        if rest.is_zero() {
            break;
        }
        let _ = done.wait_timeout(held, rest).unwrap_or_else(|e| e.into_inner());
    }
}

/// The key of the quad mask variant of the pipeline with `key`.
fn quad_key(key: &str) -> String {
    blake3::hash(format!("{key} quad mask").as_bytes()).to_hex()[..32].to_owned()
}

/// Title pipelines by key: the title's creation of one the list named
/// gets the one queued or made already, and so does a second creation of
/// the same.
static SHARED: Mutex<Option<HashMap<String, Arc<Pending>>>> = Mutex::new(None);

/// The one pipeline with `p`'s key.
pub(crate) fn shared(p: Pending) -> Arc<Pending> {
    let mut shared = SHARED.lock().unwrap_or_else(|e| e.into_inner());
    shared.get_or_insert_with(HashMap::new).entry(p.key.clone()).or_insert_with(|| Arc::new(p)).clone()
}

/// Hands `p` to the workers unless it is queued or made, or one of its
/// shaders is skipped (`LARP_SKIP_PIPELINES`).
fn queue(p: &Arc<Pending>, world_load: bool) {
    if p.shaders.is_empty() || super::skipped_shader(&p.shaders).is_some() {
        return;
    }
    if world_load {
        mark_for_world_load(p);
    }
    // One made and released already has its blob: its first draw makes it,
    // unless the title created it during its world's load: a blob on disk
    // is not a live pipeline, so that one is made and kept now.
    if queue_skips_warmed(p.warmed.load(Ordering::Relaxed), p.world.load(Ordering::Relaxed)) {
        return;
    }
    start(p, QUEUED);
}

/// Whether [`queue`] leaves a pipeline to its first draw: one warmed from
/// its blob and released, unless it is kept for the world's load.
fn queue_skips_warmed(warmed: bool, world: bool) -> bool {
    warmed && !world
}

/// At the title's creation of a pipeline: the one with its key, queued for
/// the workers. The first creation starts the listed ones ([`listed`]).
pub(crate) fn created(p: Pending) -> Arc<Pending> {
    static LISTED: std::sync::Once = std::sync::Once::new();
    LISTED.call_once(listed);
    CREATED[usize::from(p.computes())].fetch_add(1, Ordering::Relaxed);
    let p = shared(p);
    // The world's load (after the menu's hold, before the render phases):
    // kept once made (`LARP_KEEP_WORLD_LOAD`, on unless `0`). Otherwise these
    // are made and let go with nothing asking, and the world's first frames
    // make them again at their draws (139 in the first second of one run, a
    // 1.6 s frame).
    let world_load = keep_world_load()
        && !p.computes()
        && in_world_load(
            PHASES_HOOKED.load(Ordering::Relaxed),
            HOLD.load(Ordering::Relaxed),
            PHASES_DONE.load(Ordering::Relaxed),
            HOLD_ENDED_MS.load(Ordering::Relaxed),
            crate::host::now_ms(),
        );
    queue(&p, world_load);
    // `LARP_QUAD_PREWARM`: a creation before the render phases (the menu's
    // set, the world's load) has its quad mask variant queued with it, so
    // that the hold and the load make both, and keep it (`keeps_quad_variant`,
    // under the commit guard). Without it, on a start with no list of
    // variants (a new install) each variant's first draw finds none: drawn
    // whole with its base pipeline until the workers have made it
    // (`BudgetedWait::SkipQuadVariant`, the dithered fade-in flickering), or
    // made on the draw thread with `LARP_QUAD_VARIANT_WAIT=1`. `shared` and
    // the queue hand back the one already queued or made, so a variant is
    // never queued twice.
    if quad_prewarm()
        && !PHASES_DONE.load(Ordering::Relaxed)
        && let Some(g) = p.graphics.as_deref()
        && g.takes_quad_mask()
    {
        let q = shared(Pending::quad_of(&p));
        if q.made.get().is_none() {
            queue(&q, false);
            QUAD_AT_CREATION.fetch_add(1, Ordering::Relaxed);
        }
    }
    p
}

/// Pipelines made and kept because the title created them during its
/// world's load ([`Pending::world`]).
static WORLD_LOAD_KEPT: AtomicU64 = AtomicU64::new(0);

/// The fewest creations the world's load marks to keep, and the most when
/// the Windows commit headroom is under every one of [`WORLD_LOAD_TIERS`] or
/// unknown: the world's first second made 139 at their draws in one run, so
/// this covers the entry burst while bounding what an 8-12 GB card or a
/// 16-32 GB PC holds extra.
const WORLD_LOAD_FLOOR: usize = 256;

/// Retention tier for [`WORLD_LOAD_TIERS`]: requires Windows commit headroom
/// and, above 1024 creations, installed and available physical RAM.
struct WorldLoadTier {
    min_commit_headroom: u64,
    min_total_phys: u64,
    min_avail_phys: u64,
    cap: usize,
}

/// The larger caps, the highest first: from this much Windows commit
/// headroom and physical RAM (bytes), at most this many creations. Tiers
/// above 1024 also require physical RAM so a large page file on a 16-32 GiB
/// machine cannot unlock workstation retention caps.
const WORLD_LOAD_TIERS: [WorldLoadTier; 4] = [
    WorldLoadTier {
        min_commit_headroom: 48 << 30,
        min_total_phys: 46 << 30,
        min_avail_phys: 16 << 30,
        cap: 4096,
    },
    WorldLoadTier {
        min_commit_headroom: 32 << 30,
        min_total_phys: 30 << 30,
        min_avail_phys: 12 << 30,
        cap: 2048,
    },
    WorldLoadTier {
        min_commit_headroom: 16 << 30,
        min_total_phys: 0,
        min_avail_phys: 0,
        cap: 1024,
    },
    WorldLoadTier {
        min_commit_headroom: 8 << 30,
        min_total_phys: 0,
        min_avail_phys: 0,
        cap: 512,
    },
];

/// The most creations the world's load marks to keep, for the Windows commit
/// headroom and physical RAM when the menu's hold ended: the cap of the
/// first of [`WORLD_LOAD_TIERS`] it reaches, else [`WORLD_LOAD_FLOOR`]. When
/// commit headroom is unread, returns the floor; when physical RAM is
/// unread, tiers above 1024 stay locked while `<= 1024` tiers still apply.
fn world_load_cap(
    headroom_bytes: Option<u64>,
    phys: Option<crate::host::PhysicalMemory>,
) -> usize {
    let Some(headroom) = headroom_bytes else {
        return WORLD_LOAD_FLOOR;
    };
    let (total_phys, avail_phys) =
        phys.map_or((0, 0), |m| (m.total_bytes, m.available_bytes));
    WORLD_LOAD_TIERS
        .iter()
        .find(|tier| {
            headroom >= tier.min_commit_headroom
                && total_phys >= tier.min_total_phys
                && avail_phys >= tier.min_avail_phys
        })
        .map_or(WORLD_LOAD_FLOOR, |tier| tier.cap)
}

/// [`world_load_cap`] as read when the hold ended ([`note_hold_ended`]); the
/// floor until then, so a creation that sees the window open before it sees
/// this store is bounded by the floor.
static WORLD_LOAD_CAP: AtomicUsize = AtomicUsize::new(WORLD_LOAD_FLOOR);

/// Outstanding world-load reservations, including pipelines already retained.
static WORLD_LOAD_MARKED: AtomicU64 = AtomicU64::new(0);

/// Reserves one retention place per unfinished creation, under the same lock
/// as a worker deciding to release it.
fn mark_for_world_load(p: &Pending) {
    if p.made.get().is_some() {
        return;
    }
    // Only contenders for a sampling stride serialize here. Hold SAMPLE through
    // admission so a waiter sees the new count before deciding to poll again.
    // Lock order: SAMPLE then GUARD_REFRESH, release GUARD_REFRESH before QUEUE.
    static SAMPLE: Mutex<()> = Mutex::new(());
    let needs_sample = || {
        !p.world.load(Ordering::Relaxed)
            && world_load_reads_commit(WORLD_LOAD_MARKED.load(Ordering::Relaxed), WORLD_LOAD_CAP.load(Ordering::Relaxed))
    };
    loop {
        let sample_guard = needs_sample().then(|| SAMPLE.lock().unwrap_or_else(|e| e.into_inner()));
        let sampled = sample_guard.is_some() && p.made.get().is_none() && needs_sample();
        if sampled {
            refresh_drawn_commit_guard();
        }
        let _queue = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
        if p.made.get().is_some() || p.world.load(Ordering::Relaxed) {
            return;
        }
        let cap = WORLD_LOAD_CAP.load(Ordering::Relaxed);
        let marked = WORLD_LOAD_MARKED.load(Ordering::Relaxed);
        if !sampled && world_load_reads_commit(marked, cap) {
            // A reservation or refund reached a stride while we waited. Drop
            // QUEUE before taking either sampling lock or calling the OS.
            continue;
        }
        if world_load_may_mark(marked, cap, DRAWN_COMMIT_LOW.load(Ordering::Relaxed)) {
            WORLD_LOAD_MARKED.fetch_add(1, Ordering::Relaxed);
            p.world.store(true, Ordering::Relaxed);
        }
        return;
    }
}

/// Sample at every stride below the cap. At the cap the count stands still
/// and every creation would otherwise read the system commit.
fn world_load_reads_commit(marked: u64, cap: usize) -> bool {
    under_world_load_cap(marked, cap) && marked.is_multiple_of(DRAWN_COMMIT_CHECK_STRIDE)
}

/// [`mark_for_world_load`] for `marked` creations so far, the cap and the
/// commit guard.
fn world_load_may_mark(marked: u64, cap: usize, commit_low: bool) -> bool {
    kept_under_commit_guard(under_world_load_cap(marked, cap), commit_low)
}

/// Whether `marked` creations so far leave room for one more under `cap`.
fn under_world_load_cap(marked: u64, cap: usize) -> bool {
    usize::try_from(marked).is_ok_and(|marked| marked < cap)
}

/// Whether `LARP_KEEP_WORLD_LOAD` keeps the pipelines made for the world's
/// load, from its reading (`larp_core::switch::asked`): on unless an off
/// word.
fn parse_keep_world_load(asked: Option<bool>) -> bool {
    asked.unwrap_or(true)
}

fn keep_world_load() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| parse_keep_world_load(larp_core::switch::asked("LARP_KEEP_WORLD_LOAD")))
}

#[cfg(test)]
#[test]
fn battlemage_defaults_apply_only_when_unset() {
    assert_eq!(parse_wait_budget_for(None, false), None);
    assert_eq!(parse_wait_budget_for(None, true), Some(Duration::from_millis(8)));
    assert_eq!(parse_wait_budget_for(Some(" "), true), Some(Duration::from_millis(8)));
    assert_eq!(parse_wait_budget_for(Some("0"), true), None);
    assert_eq!(parse_wait_budget_for(Some("12"), true), Some(Duration::from_millis(12)));
}

/// The detour of the title's render-phase build is placed
/// ([`render_phases_hooked`]): only then does [`wait_until_all_made`] run,
/// so only then can [`PHASES_DONE`] close the world-load window.
static PHASES_HOOKED: AtomicBool = AtomicBool::new(false);

/// When (host ms) the menu's hold ended; 0 while it has not.
static HOLD_ENDED_MS: AtomicU64 = AtomicU64::new(0);

/// The longest the world-load window stays open after the hold, in case the
/// render phases are never built (a title left at its menu).
const WORLD_LOAD_WINDOW_MS: u64 = 600_000;

/// The menu's hold ended: sets the world load's cap for the commit headroom
/// and physical RAM now ([`world_load_cap`]) and opens the world-load window
/// ([`in_world_load`]). Neither unless `LARP_KEEP_WORLD_LOAD` is on.
fn note_hold_ended() {
    if keep_world_load() {
        let cap = world_load_cap(
            SystemCommit::sample().map(|c| c.headroom()),
            crate::host::physical_memory(),
        );
        WORLD_LOAD_CAP.store(cap, Ordering::Relaxed);
        HOLD_ENDED_MS.store(crate::host::now_ms().max(1), Ordering::Relaxed);
    }
}

/// Called when the detour of the title's render-phase build is placed.
pub(crate) fn render_phases_hooked() {
    PHASES_HOOKED.store(true, Ordering::Release);
}

/// Whether a creation now falls in the world's load: the render-phase
/// detour is placed, the hold is over, the phases are not built yet, and
/// the hold ended less than [`WORLD_LOAD_WINDOW_MS`] ago. Without the
/// detour nothing would close the window, so it never opens.
fn in_world_load(hooked: bool, hold: bool, phases_done: bool, hold_ended_ms: u64, now_ms: u64) -> bool {
    hooked && !hold && !phases_done && hold_ended_ms != 0 && now_ms.saturating_sub(hold_ended_ms) < WORLD_LOAD_WINDOW_MS
}

/// Queues every pipeline the list of earlier runs names
/// (`super::created`), on a thread of its own, and starts the progress
/// ([`progress`]). The title creates its first pipelines in its first
/// seconds, before its menu; from then the workers have the whole set, the
/// second batch included, which the title itself creates only when its
/// world loads.
///
/// Prewarm quad mask variants ([`Pending::quad_of`]) only for pipeline
/// keys a previous draw requested. Many pipelines share render targets
/// with fading draws but never use the mask. A first request for a new
/// variant is handled by [`ready`], including its usual cache lookup.
/// `LARP_QUAD_PREWARM=1` ([`quad_prewarm`]) adds the variant of every
/// pipeline that can take the mask.
fn listed() {
    HOLD.store(true, Ordering::Relaxed);
    let spawned = std::thread::Builder::new().name("larp-pipelines-listed".into()).spawn(|| {
        let began = Instant::now();
        // Before any listed pipeline is queued: those it names are then
        // passed over undescribed (`Pending::make`).
        super::manifest::load();
        let with_variant = super::created::quads();
        // Drawn keys among the listed ones, only when that retention is on
        // (otherwise its list is never read).
        let count_drawn = keep_drawn_pipelines_enabled();
        let [mut queued, mut variants, mut listed_drawn] = [0u64; 3];
        // What is read here is also what the first save of the list needs
        // of the files (`super::created::seed`), so that the blobs' writer
        // does not read and key them again; only when both read whole.
        let read = super::blobs::dir().map(|dir| super::created::read_listed(dir, |pending| {
            let p = shared(pending);
            queue(&p, false);
            queued += 1;
            listed_drawn += u64::from(count_drawn && drawn_before(p.key()));
            // `LARP_QUAD_PREWARM=1`: also every pipeline that can take the
            // quad sample mask (the title's dithered fade-in), not only those
            // an earlier run's draw asked a variant of. An unseen variant is
            // not ready at its first fade-in draw: since v1.2.1 that draw is
            // drawn whole with the base pipeline until the workers have made
            // it (by default), or waits for it to be compiled on the draw
            // thread, 0.3-1.8 s each (83 of one run's 93 in-play compiles),
            // with `LARP_QUAD_VARIANT_WAIT=1`. Prewarmed, it is made here and
            // kept (`keeps_quad_variant`), so it is ready. Guessing is why it
            // is opt-in: #109 narrowed the startup prewarm to the variants
            // used before, as guessed ones caused real creations on warm
            // starts. `takes_quad_mask` keeps the guess to pipelines that can
            // take the mask at all.
            if let Some(g) = p.graphics.as_deref()
                && (with_variant.contains(p.key()) || (quad_prewarm() && g.takes_quad_mask()))
            {
                queue(&shared(Pending::quad_of(&p)), false);
                variants += 1;
            }
            p
        }));
        let (without_shader, catalog_bytes, catalog_mapped) = match read {
            Some(Ok(read)) => {
                let n = read.without_shader;
                let bytes = read.catalog_bytes;
                let mapped = read.catalog_mapped;
                super::created::seed(read);
                (n, bytes, mapped)
            }
            Some(Err(e)) => {
                tracing::warn!(error = %e, "pipelines: the listed creations could not be read");
                (0, 0, false)
            }
            None => (0, 0, false),
        };
        let (peak_private, peak_working) = peak_memory().unwrap_or((0, 0));
        tracing::info!(
            catalog_bytes,
            catalog_mmap = catalog_mapped,
            listed = queued + without_shader,
            queued,
            quad_mask_variants = variants,
            without_a_stored_shader = without_shader,
            ms = began.elapsed().as_millis() as u64,
            peak_private_mib = peak_private >> 20,
            peak_working_mib = peak_working >> 20,
            "pipelines: those of the title's creations in earlier runs are queued"
        );
        if count_drawn {
            // Of the keys draws of earlier runs left: those the list names
            // are made by the hold, the others only if the title creates
            // them again. Whether each is then kept is the commit guard's
            // call when it is made, so this says the guard's state now, not
            // a count of kept ones.
            let drawn = u64::try_from(drawn_set().len()).unwrap_or(u64::MAX);
            tracing::info!(
                drawn,
                listed = listed_drawn,
                not_listed = drawn.saturating_sub(listed_drawn),
                paused_by_commit_guard = DRAWN_COMMIT_LOW.load(Ordering::Relaxed),
                "pipelines: of the graphics pipelines draws asked for in earlier runs, those the queued list names"
            );
        }
        // Finish submitting the list before a button can take the title
        // to the barrier. Its wait still covers every outstanding compile.
        let preload = preload_asked(std::env::var("LARP_PRELOAD").ok().as_deref());
        if INPUT.give_early(PHASES_HOOKED.load(Ordering::Acquire), preload) {
            tracing::info!(waiting = WAITING.load(Ordering::Relaxed), "pipelines: the title gets its input during warmup");
        }
        LISTED_QUEUED.store(true, Ordering::Relaxed);
    });
    if let Err(e) = spawned {
        tracing::warn!(error = %e, "pipelines: no thread to queue the listed ones");
        LISTED_QUEUED.store(true, Ordering::Relaxed);
    }
    progress();
}

/// `LARP_QUAD_PREWARM=1`: [`listed`] and [`created`] also prewarm the quad
/// mask variant of every pipeline that can take the mask
/// (`GraphicsState::takes_quad_mask`), not only those a draw asked for in an
/// earlier run. Opt-in: upstream's #109 narrowed the startup prewarm to
/// previously used variants because guessing caused real creations on warm
/// starts. Since v1.2.1 every quad mask variant made is kept resident while
/// the commit headroom holds (`keeps_quad_variant`), so the guessed ones cost
/// memory too; the drawn-pipeline commit guard pauses that.
fn quad_prewarm() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = parse_quad_prewarm(std::env::var("LARP_QUAD_PREWARM").ok().as_deref());
        if on {
            tracing::info!("pipelines (LARP_QUAD_PREWARM): quad mask variants of every depth-tested triangle pipeline are prewarmed");
        }
        on
    })
}

/// The value of `LARP_QUAD_PREWARM`: on only for `1`.
fn parse_quad_prewarm(value: Option<&str>) -> bool {
    value.is_some_and(|v| v.trim() == "1")
}

/// Quad mask variants queued with their pipeline's creation before the
/// render phases (`LARP_QUAD_PREWARM`).
static QUAD_AT_CREATION: AtomicU64 = AtomicU64::new(0);

/// Whether [`listed`] has queued all it had.
static LISTED_QUEUED: AtomicBool = AtomicBool::new(false);

/// Startup worker burst, independent of whether the menu takes input.
static HOLD: AtomicBool = AtomicBool::new(false);

fn warming_up() -> bool {
    HOLD.load(Ordering::Relaxed)
}

/// The script clock starts at the first input release, once per process.
struct MenuInput(OnceLock<Instant>);

impl MenuInput {
    fn blocked(&self, warming: bool) -> bool {
        warming && self.0.get().is_none()
    }

    fn give_early(&self, hooked: bool, preload: bool) -> bool {
        hooked && !preload && self.release()
    }

    fn release(&self) -> bool {
        self.0.set(Instant::now()).is_ok()
    }
}

static INPUT: MenuInput = MenuInput(OnceLock::new());

pub fn holding_input() -> bool {
    INPUT.blocked(warming_up())
}

const HOLD_EMPTY: Duration = Duration::from_secs(3);

/// End the worker burst and release input if it was still held.
fn end_hold() -> bool {
    note_hold_ended();
    HOLD.store(false, Ordering::Relaxed);
    INPUT.release()
}

/// Once `Some`, [`holding_input`] reads `false` even during the worker burst.
pub fn input_given_at() -> Option<Instant> {
    INPUT.0.get().copied()
}

/// The title's render phases are built ([`wait_until_all_made`] returned):
/// its creations from then are in play.
static PHASES_DONE: AtomicBool = AtomicBool::new(false);

/// Whether the title stands in [`wait_until_all_made`] (its watchdog is
/// fed meanwhile, [`feeder`]).
static AT_PHASES: AtomicBool = AtomicBool::new(false);

/// Returns when no pipeline is queued or being made: called on the
/// title's thread where the title itself waits for all its pipeline jobs,
/// at the end of the routine that builds its render phases
/// (`frame_render_phases_create`).
/// That routine's constructors create the
/// title's second batch, some 23,500 pipelines, after the start is
/// pressed, and then wait with no limit for the console's compiles; here
/// a creation returns at once, so that wait is over at once and the world
/// started 23 s later with the batch still being made. In a run whose
/// list named the batch ([`listed`]) the queue is empty by then, and this
/// returns at once; in a first run the title stands on its loading screen
/// until the batch is made, the count at the top ([`progress`]).
pub fn wait_until_all_made() {
    let began = Instant::now();
    let waiting = WAITING.load(Ordering::Relaxed);
    feeder();
    AT_PHASES.store(true, Ordering::Relaxed);
    while WAITING.load(Ordering::Relaxed) > 0 {
        std::thread::sleep(Duration::from_millis(50));
    }
    AT_PHASES.store(false, Ordering::Relaxed);
    PHASES_DONE.store(true, Ordering::Relaxed);
    tracing::info!(
        queued_at_its_start = waiting,
        ms = began.elapsed().as_millis() as u64,
        "pipelines: the title's render phases are built, it was held until every queued pipeline was made"
    );
    if keep_world_load() {
        tracing::info!(
            world_load_kept = WORLD_LOAD_KEPT.load(Ordering::Relaxed),
            world_load_marked = WORLD_LOAD_MARKED.load(Ordering::Relaxed),
            world_load_cap = WORLD_LOAD_CAP.load(Ordering::Relaxed),
            "pipelines: the world's load is over, no more of its pipelines are marked to keep (LARP_KEEP_WORLD_LOAD=0 to disable)"
        );
    }
}

/// Pipelines made of those ever queued (by workers and by title threads).
static FINISHED: AtomicU64 = AtomicU64::new(0);

/// The new shaders ([`Pending::new_shaders`]) of the pipelines in
/// [`FINISHED`], and of those queued and not made yet ([`WAITING`]).
static FINISHED_SHADERS: AtomicU64 = AtomicU64::new(0);
static WAITING_SHADERS: AtomicU64 = AtomicU64::new(0);

/// One left the queue made. Returns how many new shaders it brought.
fn finished(p: &Pending) -> u64 {
    let new_shaders = p.new_shaders.swap(0, Ordering::Relaxed);
    FINISHED_SHADERS.fetch_add(new_shaders, Ordering::Relaxed);
    WAITING_SHADERS.fetch_sub(new_shaders, Ordering::Relaxed);
    FINISHED.fetch_add(1, Ordering::Relaxed);
    if WAITING.fetch_sub(1, Ordering::Relaxed) == 1 {
        say_drained();
    }
    new_shaders
}

/// Whether a startup is warming from the blobs on disk or rebuilding them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum WarmKind {
    /// At least a quarter of all completed pipelines were created from their
    /// blobs (or none had to be made: everything asked for was loaded).
    WarmReuse,
    /// Nothing was made and nothing was loaded: every listed pipeline's entry
    /// was already on disk and the manifest passed it over undescribed. A
    /// fully warm start, though `loaded` is 0.
    ManifestSkip,
    /// Almost nothing was loaded from a blob for this build, driver or shader
    /// set: the pipelines are being made again, as after a one-time
    /// invalidation.
    ColdRebuild,
}

impl WarmKind {
    fn as_str(self) -> &'static str {
        match self {
            Self::WarmReuse => "warm reuse",
            Self::ManifestSkip => "manifest skip",
            Self::ColdRebuild => "cold rebuild",
        }
    }
}

/// Classifies a start by `loaded` successful creations from blobs, `skipped`
/// entries the manifest passed over because their file was already on disk,
/// and `compiled` made without one. A cold rebuild makes nearly everything
/// without a blob, as after a one-time blob-identity change; a warm start
/// loads at least a quarter of all completed pipelines (`loaded + compiled`)
/// from blobs, so `3 * loaded >= compiled`. Making nothing is warm too: a
/// listed start whose entries were all on disk compiles nothing, and no load
/// is needed when nothing is drawn or prefetched.
fn warm_kind(loaded: u64, skipped: u64, compiled: u64) -> WarmKind {
    if compiled == 0 {
        return if loaded > 0 {
            WarmKind::WarmReuse
        } else if skipped > 0 {
            WarmKind::ManifestSkip
        } else {
            WarmKind::ColdRebuild
        };
    }
    if loaded > 0 && loaded.saturating_mul(3) >= compiled {
        WarmKind::WarmReuse
    } else {
        WarmKind::ColdRebuild
    }
}

/// The fields and message of the warm-start INFO line. `loaded` is successful
/// `create(Some(&blob))` calls; `skipped` is entries found on disk and passed
/// over without being created, which is not a reuse of the blob.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct WarmReport {
    loaded: u64,
    skipped: u64,
    compiled: u64,
    kind: WarmKind,
}

impl WarmReport {
    fn new(loaded: u64, skipped: u64, compiled: u64) -> Self {
        Self {
            loaded,
            skipped,
            compiled,
            kind: warm_kind(loaded, skipped, compiled),
        }
    }

    /// `pipelines: warm start reusing N blobs, K made without (...); S
    /// already on disk and skipped`.
    fn message(self) -> String {
        format!(
            "pipelines: warm start reusing {} blobs, {} made without ({}); {} already on disk and skipped",
            self.loaded,
            self.compiled,
            self.kind.as_str(),
            self.skipped
        )
    }
}

/// Whether the progress thread may publish the warm-start line. The listed
/// scan runs in the background while the first created pipelines can already
/// be made, so wait for it before classifying the whole start; after that,
/// say it at the first drain or at most every 30 s while a long rebuild runs.
fn should_say_warm_start(
    hold: bool,
    made: u64,
    listed: bool,
    due: bool,
    drained: bool,
    said: bool,
) -> bool {
    hold && made > 0 && listed && (due || (drained && !said))
}

/// Starts the thread that shows the queue's progress across the top of
/// the picture while pipelines are being made, a bar and "made / of" for
/// the batch since the queue was last empty (while the title is held, and
/// later for a batch of [`SHOWN_FROM`] or more), and that ends the hold.
fn progress() {
    /// A batch smaller than this after the hold is not shown: a handful
    /// made in play would flash the bar.
    const SHOWN_FROM: u64 = 10;
    /// How often the warm-start line may repeat while a long rebuild runs.
    const WARM_EVERY: Duration = Duration::from_secs(30);
    let spawned = std::thread::Builder::new().name("larp-pipelines-progress".into()).spawn(|| {
        // The listing worker can already have finished work when this thread starts.
        let mut batch_from = 0;
        let mut batch_shaders_from = 0;
        let mut previous = CacheCounts::default();
        let mut empty_since: Option<Instant> = None;
        let mut shown = None;
        let started = Instant::now();
        let mut warm_at: Option<Instant> = None;
        let mut last_commit_sample = Instant::now();
        let mut last_pressure_sample = Instant::now();
        let mut commit_warning_active = false;
        loop {
            std::thread::sleep(Duration::from_millis(250));
            let paused = DRAWN_COMMIT_LOW.load(Ordering::Relaxed);
            let guard_due = commit_sample_wanted(keep_graphics_pipelines(), keep_drawn_pipelines_enabled(), paused)
                && last_commit_sample.elapsed() >= COMMIT_SAMPLE_INTERVAL;
            // Whatever the retention settings and whether pipelines are being
            // made, when commit pressure is enabled: this thread runs for the
            // whole session, so the level follows play.
            let pressure_due = crate::commit_pressure::enabled()
                && last_pressure_sample.elapsed() >= PRESSURE_SAMPLE_INTERVAL;
            if guard_due || pressure_due {
                // One reading for both when both are due.
                let commit = {
                    // The guard's reading is taken under its lock
                    // ([`refresh_drawn_commit_guard`]); the pressure's alone
                    // needs none.
                    let _one = guard_due.then(|| GUARD_REFRESH.lock().unwrap_or_else(|e| e.into_inner()));
                    let commit = SystemCommit::sample();
                    if guard_due {
                        last_commit_sample = Instant::now();
                        if let Some(commit) = &commit {
                            if keep_graphics_pipelines() {
                                let low = commit.headroom() < LOW_COMMIT_HEADROOM_BYTES;
                                if low && !commit_warning_active {
                                    commit.report(LOW_COMMIT_HEADROOM_BYTES, "running");
                                }
                                commit_warning_active = low;
                            }
                            // Every sample, not only a low one: a pause ends
                            // once the headroom is back (#2446). A paused
                            // guard is looked at whatever the settings: a
                            // quad mask variant's worker pauses it with
                            // drawn-pipeline retention off.
                            if keep_drawn_pipelines_enabled() || DRAWN_COMMIT_LOW.load(Ordering::Relaxed) {
                                apply_drawn_commit_guard(commit, true);
                            }
                        }
                    }
                    commit
                };
                // The guard's lock is released: a rise of the level takes
                // the mip handles' lock (`crate::mips::trim_kept`).
                if pressure_due {
                    last_pressure_sample = Instant::now();
                    if let Some(commit) = &commit {
                        note_commit_pressure(commit);
                    }
                }
            }
            // With `GUARD_REFRESH` released: the pause was seen here or elsewhere.
            if DXIL_EVICTION_ASKED.swap(false, Ordering::Relaxed) {
                super::evict_dxil();
            }
            super::blobs::report_writer_warnings();
            let waiting = WAITING.load(Ordering::Relaxed);
            let finished = FINISHED.load(Ordering::Relaxed);
            let made = finished.saturating_sub(batch_from);
            let of = made + waiting;
            let shaders_made = FINISHED_SHADERS.load(Ordering::Relaxed).saturating_sub(batch_shaders_from);
            let shaders_of = shaders_made + WAITING_SHADERS.load(Ordering::Relaxed);
            let totals = CacheCounts::read();
            let counts = totals.since(previous);
            let loading_cache = counts.loaded > 0 && counts.loaded >= counts.new;
            let hold = HOLD.load(Ordering::Relaxed);
            // Say once whether this start is reusing the blobs on disk, so a
            // long queue from a one-time rebuild is not mistaken for a hang:
            // at the first drain, or every 30 s while a long rebuild runs,
            // but only once the whole listed queue has been published.
            let drained = waiting == 0 && made > 0;
            let due = warm_at.map_or(
                started.elapsed() >= WARM_EVERY,
                |at| at.elapsed() >= WARM_EVERY,
            );
            let listed = LISTED_QUEUED.load(Ordering::Relaxed);
            if should_say_warm_start(hold, made, listed, due, drained, warm_at.is_some()) {
                warm_at = Some(Instant::now());
                let report = WarmReport::new(
                    super::blobs::LOADED.load(Ordering::Relaxed),
                    super::blobs::PASSED_OVER.load(Ordering::Relaxed),
                    super::blobs::MADE.load(Ordering::Relaxed),
                );
                tracing::info!(
                    loaded_from_blob = report.loaded,
                    already_on_disk_skipped = report.skipped,
                    made_without_blob = report.compiled,
                    warm = report.kind.as_str(),
                    "{}",
                    report.message()
                );
            }
            if waiting == 0 {
                let since = *empty_since.get_or_insert_with(Instant::now);
                if hold && LISTED_QUEUED.load(Ordering::Relaxed) && since.elapsed() >= HOLD_EMPTY {
                    let released = end_hold();
                    let (shader_cache_hits, shader_cache_misses) = crate::shader_cache::counts();
                    // The `_s` times are thread-seconds summed over every
                    // thread since the start, as in the "host pipelines: all
                    // made" line: they run past the wall time with workers
                    // side by side.
                    let secs = |ns: &AtomicU64| ns.load(Ordering::Relaxed) as f64 / 1e9;
                    let measured = MAKE_TIMES.read().shader_weight();
                    tracing::info!(
                        made,
                        resident_graphics = KEPT_FOR_DRAWS.load(Ordering::Relaxed),
                        loaded_with_blob = super::blobs::LOADED.load(Ordering::Relaxed),
                        skipped_with_blob = super::blobs::PASSED_OVER.load(Ordering::Relaxed),
                        created_without_blob = super::blobs::MADE.load(Ordering::Relaxed),
                        manifest_skipped = super::manifest::SKIPPED.load(Ordering::Relaxed),
                        translating_s = format_args!("{:.1}", secs(&super::TRANSLATION_NS[0])),
                        waiting_for_translations_s = format_args!("{:.1}", secs(&super::TRANSLATION_NS[1])),
                        workers_making_s = format_args!("{:.1}", secs(&WORKER_NS[1])),
                        pipeline_queue_peak = HOLD_PEAK.load(Ordering::Relaxed),
                        blob_writer_queue_peak = super::blobs::queue_peak(),
                        blob_writer_skipped_full = super::blobs::skipped_full(),
                        shader_cache_hits,
                        shader_cache_misses,
                        worker_priority_boosts = BOOSTS.load(Ordering::Relaxed),
                        new_shader_weight = progress_shader_weight(measured),
                        new_shader_weight_measured = measured.is_some(),
                        "pipelines: every queued one is made, {}",
                        if released { "the title gets its input" } else { "startup warmup complete" }
                    );
                    if quad_prewarm() {
                        tracing::info!(
                            quad_variants_at_creation = QUAD_AT_CREATION.load(Ordering::Relaxed),
                            "pipelines (LARP_QUAD_PREWARM): quad mask variants queued with their pipeline's creation"
                        );
                    }
                    if preload_asked(std::env::var("LARP_PRELOAD").ok().as_deref()) {
                        preload_done(made);
                    }
                    // The warmup's translations' code is read again only by a
                    // pipeline made later, which translates it again.
                    super::evict_dxil();
                }
                if !HOLD.load(Ordering::Relaxed) {
                    batch_from = finished;
                    batch_shaders_from = FINISHED_SHADERS.load(Ordering::Relaxed);
                    previous = totals;
                    if shown.take().is_some() {
                        crate::overlay::hide_top();
                    }
                    continue;
                }
            } else {
                empty_since = None;
            }
            let weight = progress_shader_weight(MAKE_TIMES.read().shader_weight());
            let filled = progress_filled(made, of, shaders_made, shaders_of, weight, loading_cache);
            if (hold || of >= SHOWN_FROM) && shown != Some((made, of, counts, filled)) {
                shown = Some((made, of, counts, filled));
                crate::overlay::show_at_top(progress_panel(made, of, counts, filled));
            }
        }
    });
    if let Err(e) = spawned {
        tracing::warn!(error = %e, "pipelines: no thread for their progress, the title is not held at its menu");
        end_hold();
    }
}

/// Reference weight from the original NVIDIA measurement, used only in tests.
#[cfg(test)]
const NVIDIA_REFERENCE_WEIGHT: u64 = 67;

/// Pipelines made by workers and title threads, and how long they took, in
/// two groups: those that brought no new shader
/// ([`Pending::new_shaders`]) and those that did.
/// The driver compiles a shader at the first pipeline with it, so on an
/// empty cache the few thousand pipelines that bring new shaders are most of
/// the work, and the tens of thousands of variants after them take seconds:
/// counted one each, the bar stays near empty for most of a cold start and
/// fills at its end.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct MakeTimes {
    plain: u64,
    plain_ns: u64,
    first: u64,
    first_ns: u64,
    first_shaders: u64,
}

/// Fewer made than these in a group, and [`MakeTimes::shader_weight`] has no
/// measure yet: an average of a few pipelines is mostly the first ones' own
/// spread.
const MEASURED_FROM_PLAIN: u64 = 64;
const MEASURED_FROM_FIRST: u64 = 16;

/// Before enough host-local samples exist, do not assume any vendor's
/// shader cost.
fn progress_shader_weight(measured: Option<u64>) -> u64 {
    measured.unwrap_or(0)
}

impl MakeTimes {
    /// What one new shader costs, in pipelines that bring none: the time of
    /// the pipelines that brought new shaders, less what they would have
    /// taken without them, over their new shaders and the time of one that
    /// brings none. `None` until both groups have enough made to say.
    ///
    /// Made from blobs, both groups take about as long and this comes out
    /// near 0: the bar then follows the count, as the work does. A pipeline
    /// that a draw asked for can be made before the first one queued with
    /// its shader, so a compile can land in the other group; the estimate is
    /// of the batch as a whole, not of each pipeline.
    fn shader_weight(&self) -> Option<u64> {
        if self.plain < MEASURED_FROM_PLAIN || self.first < MEASURED_FROM_FIRST || self.first_shaders == 0 {
            return None;
        }
        let one = u128::from(self.plain_ns / self.plain).max(1);
        let extra = u128::from(self.first_ns).saturating_sub(u128::from(self.first) * one);
        let weight = (extra + u128::from(self.first_shaders) * one / 2) / (u128::from(self.first_shaders) * one);
        Some(u64::try_from(weight).unwrap_or(u64::MAX))
    }
}

/// [`MakeTimes`] as pipelines are made by workers and title threads.
#[derive(Default)]
struct MakeTimesNow {
    plain: AtomicU64,
    plain_ns: AtomicU64,
    first: AtomicU64,
    first_ns: AtomicU64,
    first_shaders: AtomicU64,
}

static MAKE_TIMES: MakeTimesNow = MakeTimesNow {
    plain: AtomicU64::new(0),
    plain_ns: AtomicU64::new(0),
    first: AtomicU64::new(0),
    first_ns: AtomicU64::new(0),
    first_shaders: AtomicU64::new(0),
};

impl MakeTimesNow {
    /// A pipeline was made with `new_shaders` new shaders in `ns` nanoseconds.
    fn add(&self, new_shaders: u64, ns: u64) {
        if new_shaders == 0 {
            self.plain.fetch_add(1, Ordering::Relaxed);
            self.plain_ns.fetch_add(ns, Ordering::Relaxed);
        } else {
            self.first.fetch_add(1, Ordering::Relaxed);
            self.first_ns.fetch_add(ns, Ordering::Relaxed);
            self.first_shaders.fetch_add(new_shaders, Ordering::Relaxed);
        }
    }

    /// Record elapsed make time from a title thread.
    fn add_elapsed(&self, new_shaders: u64, elapsed: Duration) {
        let ns = u64::try_from(elapsed.as_nanos()).unwrap_or(u64::MAX);
        self.add(new_shaders, ns);
    }

    /// The sums so far. Read one by one: a pipeline added meanwhile can be
    /// in one sum and not the next, which moves the estimate by one
    /// pipeline's share.
    fn read(&self) -> MakeTimes {
        MakeTimes {
            plain: self.plain.load(Ordering::Relaxed),
            plain_ns: self.plain_ns.load(Ordering::Relaxed),
            first: self.first.load(Ordering::Relaxed),
            first_ns: self.first_ns.load(Ordering::Relaxed),
            first_shaders: self.first_shaders.load(Ordering::Relaxed),
        }
    }
}

/// How full the progress bar is, of `u16::MAX`: while pipelines are
/// compiled, the batch's work made, each pipeline counting one and each new
/// shader `weight` ([`MakeTimes::shader_weight`]); while they are loaded from
/// their blobs, where a new shader costs nothing more, the pipelines made.
fn progress_filled(made: u64, of: u64, shaders_made: u64, shaders_of: u64, weight: u64, loading_cache: bool) -> u16 {
    let work = |pipelines: u64, shaders: u64| {
        let shaders = if loading_cache { 0 } else { shaders };
        u128::from(pipelines) + u128::from(shaders) * u128::from(weight)
    };
    let (done, all) = (work(made, shaders_made), work(of, shaders_of));
    // Nothing to make is full; the quotient is at most `u16::MAX`.
    (done.min(all) * u128::from(u16::MAX)).checked_div(all).map_or(u16::MAX, |f| f as u16)
}

// These are cache operations, sampled independently of queue completion.
// A warm graphics entry can be skipped without loading or creating a PSO.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct CacheCounts {
    loaded: u64,
    skipped: u64,
    new: u64,
}

impl CacheCounts {
    fn read() -> Self {
        Self {
            loaded: super::blobs::LOADED.load(Ordering::Relaxed),
            skipped: super::blobs::PASSED_OVER.load(Ordering::Relaxed),
            new: super::blobs::MADE.load(Ordering::Relaxed),
        }
    }

    fn since(self, previous: Self) -> Self {
        Self {
            loaded: self.loaded.saturating_sub(previous.loaded),
            skipped: self.skipped.saturating_sub(previous.skipped),
            new: self.new.saturating_sub(previous.new),
        }
    }
}

/// The progress panel: the count, the cache outcomes and a bar filled by
/// [`progress_filled`].
fn progress_panel(made: u64, of: u64, counts: CacheCounts, filled: u16) -> crate::overlay::Panel {
    use crate::overlay::{Band, Panel, Row, Span, Tone};
    use larp_core::i18n::{display_width, text};
    let title = text("overlay.preparing_pipelines");
    let count = format!("{made} / {of}");
    let detail = format!(
        "{} {}  {} {}  {} {}",
        text("overlay.pipelines_loaded"), counts.loaded,
        text("overlay.pipelines_skipped"), counts.skipped,
        text("overlay.pipelines_new"), counts.new,
    );
    let count_w = display_width(&count) as u16;
    let columns = 40
        .max(display_width(&detail) as u16)
        .max(display_width(title) as u16 + 2 + count_w);
    Panel {
        columns,
        rows: vec![
            Row {
                band: Band::Plain,
                spans: vec![
                    Span { column: 0, text: title.into(), tone: Tone::Text },
                    Span { column: columns - count_w, text: count, tone: Tone::Value },
                ],
            },
            Row {
                band: Band::Plain,
                spans: vec![Span { column: 0, text: detail, tone: Tone::Text }],
            },
            Row { band: Band::Meter { parts: vec![(filled, [120, 170, 255])], mark: None, thick: 4 }, spans: Vec::new() },
        ],
    }
    .fit(columns)
}

/// Title pipelines created (with shaders): graphics and mesh, compute.
static CREATED: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// The frame a wait budget belongs to (none before the first wait) and what
/// was waited of it, or is taken by a thread waiting now.
type FrameSpent = (Option<u64>, Duration);

/// Waits for `p` while frame `frame` has budget left ([`WAIT_BUDGET`]).
///
/// The frame's budget is one for all threads together: a thread that
/// waits takes what is left of it and gives back what it did not use.
/// Counted only when a wait had ended, the budget was one per thread: each
/// of the title's five recording threads began its first wait of a frame
/// with nothing counted yet and waited the whole half second, 2.5 s of
/// waiting in every frame in which pipelines were being made (several runs:
/// "2504 ms waiting for pipelines" in each such frame).
///
/// The budget is the newest frame's: a thread still recording an older
/// frame when a newer one has begun gets nothing. Reset for it, the count
/// went back to that older frame, the next thread on the newer frame reset
/// it again, and each of them waited a whole budget (#4270).
fn run_with_frame_budget(
    spent_lock: &Mutex<FrameSpent>,
    budget: Duration,
    frame: u64,
    f: impl FnOnce(Duration),
) {
    let left = {
        let mut spent = spent_lock.lock().unwrap_or_else(|e| e.into_inner());
        match spent.0 {
            Some(newest) if frame < newest => Duration::ZERO,
            Some(newest) if frame == newest => {
                let left = budget.saturating_sub(spent.1);
                spent.1 += left;
                left
            }
            // No frame yet, or a newer one: its budget begins, taken whole.
            _ => {
                *spent = (Some(frame), budget);
                budget
            }
        }
    };
    if left.is_zero() {
        return;
    }
    let started = Instant::now();
    waits().begin();
    f(left);
    let whole = started.elapsed();
    BLOCKED_US.fetch_add(whole.as_micros() as u64, Ordering::Relaxed);
    waits().end(whole.as_micros() as u64);
    let waited = whole.min(left);
    {
        let mut spent = spent_lock.lock().unwrap_or_else(|e| e.into_inner());
        // A frame that began meanwhile has its own budget.
        if spent.0 == Some(frame) {
            spent.1 = spent.1.saturating_sub(left - waited);
        }
    }
    #[cfg(feature = "diagnostics")]
    crate::copystat::add(crate::copystat::C::PipelineWaitUs, whole.as_micros() as u64);
}

fn wait(p: &Arc<Pending>, frame: u64) {
    let _zone = larp_tracy::zone!("pipeline: wait in the frame's budget");
    // The frame the budget belongs to, and what was waited of it (or is
    // taken by a thread waiting now).
    static SPENT: Mutex<FrameSpent> = Mutex::new((None, Duration::ZERO));
    run_with_frame_budget(&SPENT, WAIT_BUDGET, frame, |left| {
        waiting_for(p);
        // (A graphics pipeline takes a driver well under the budget mostly;
        // one made here can take longer, and the frame's budget is spent then.)
        if !make_here_or_bump(p) {
            until_made(p, left);
        }
    });
}

/// Waits up to `budget` per title frame (shared across all threads) for a
/// worker to finish `p`, never calling `make_here()` on the title thread.
fn wait_budgeted(p: &Pending, frame: u64, budget: Duration) {
    let _zone = larp_tracy::zone!("pipeline: budgeted worker wait");
    static SPENT: Mutex<FrameSpent> = Mutex::new((None, Duration::ZERO));
    run_with_frame_budget(&SPENT, budget, frame, |left| {
        waiting_for(p);
        until_made(p, left);
    });
}

/// A title thread is about to block on `p` (or make it itself): its
/// creation counts towards the in-play split, whichever thread makes it
/// ([`super::blobs::in_play`]). Set before the wait, so a worker already in
/// the driver's call counts too; not set by a wait that returns at once
/// because the frame's budget is used up ([`run_with_frame_budget`]), which
/// adds nothing to `BLOCKED_US` either.
fn waiting_for(p: &Pending) {
    p.waited.store(true, Ordering::Relaxed);
}

/// Where a pipeline stands with the makers.
const NOT_QUEUED: u8 = 0;
/// Listed, or created by the title, and asked for by nothing yet.
const QUEUED: u8 = 1;
/// A draw or dispatch asks for it now ([`ready`]): ahead of the queued.
const REQUESTED: u8 = 2;
const MAKING: u8 = 3;

/// How far into the graphics lane [`Queue::pop`] looks for a pipeline
/// whose new shaders no other worker is compiling: a material's variants
/// run to more than 64 in the world's load (a model of the queue over its
/// 22,882 pipelines left 441 such starts at 64, 4 at 256).
const GRAPHICS_SCAN: usize = 256;

/// Compile permits kept for what a draw or dispatch waits for (popped from
/// [`Queue::requested`] by a worker, or made on a title thread): queued work
/// never takes them, so a pipeline asked for starts while the queued ones
/// fill their share.
const URGENT_RESERVE: usize = 2;

/// Whether title threads share the compile permit cap and defer compute
/// compiles to workers (`LARP_TITLE_COMPILE_LIMIT=0` turns the title-thread
/// limit off and restores unbounded inline compilation).
fn parse_title_compile_limit(asked: Option<bool>) -> bool {
    asked.unwrap_or(true)
}

fn title_compile_limit() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| parse_title_compile_limit(larp_core::switch::asked("LARP_TITLE_COMPILE_LIMIT")))
}

/// The lane a worker's compile permit is taken in ([`Queue::pop`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Lane {
    /// Queued work nothing waits for yet: compute, then graphics.
    Background,
    /// A pipeline a draw or dispatch asked for ([`REQUESTED`]).
    Urgent,
}

/// How many compiles run at once, by workers and title threads together.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct PermitLimits {
    /// Compiles at once, in every lane: each holds a driver compile's memory.
    total: usize,
    /// Of those, queued work ([`Lane::Background`]).
    background: usize,
    /// Of those, title threads ([`claim`]).
    inline: usize,
}

impl PermitLimits {
    /// No limit: before the workers start ([`workers`]), and in tests of the
    /// queue's order alone.
    const UNBOUNDED: Self = Self {
        total: usize::MAX,
        background: usize::MAX,
        inline: usize::MAX,
    };

    /// The limits for `total` compiles at once (at least one): queued work
    /// leaves [`URGENT_RESERVE`] of them to asked-for work, but always has
    /// one. At most one title thread compiles inline at a time; for `total >= 3`
    /// ([`URGENT_RESERVE`] = 2), at least one reserve slot always stays free for
    /// a worker, and for `total == 2` [`PermitState::would_consume_last_urgent_worker_slot`]
    /// keeps the second slot open for an urgent worker whenever at least two
    /// workers are live while preserving `inline = 1` for idle pools and worker
    /// loss.
    fn for_total(total: usize) -> Self {
        let total = total.max(1);
        let reserve = urgent_reserve(total);
        Self {
            total,
            background: total - reserve,
            inline: 1,
        }
    }

    /// These limits once only `workers` workers are left to take permits
    /// ([`Queue::leave`]): queued work's share shrinks so that
    /// [`URGENT_RESERVE`] of those workers stay free for asked-for work, as
    /// [`PermitLimits::for_total`] keeps for that many, but always has one.
    /// The total and the title threads' share stay intact so inline compilation
    /// remains available if all workers exit; live worker-reserve preservation
    /// is enforced dynamically by [`PermitState::would_consume_last_urgent_worker_slot`].
    fn for_workers(self, workers: usize) -> Self {
        let workers = workers.max(1);
        Self {
            background: self.background.min(workers - urgent_reserve(workers)),
            ..self
        }
    }
}

/// Of `n` compiles or workers (at least one), those kept for asked-for work:
/// [`URGENT_RESERVE`], never the last one.
fn urgent_reserve(n: usize) -> usize {
    URGENT_RESERVE.min(n.max(1) - 1)
}

/// The compile permits taken now, under the queue's lock ([`QUEUE`]), so a
/// worker waiting for work ([`next`]) wakes on [`AVAILABLE`] both when a
/// pipeline is queued and when a permit is given back.
struct PermitState {
    limits: PermitLimits,
    active: usize,
    background: usize,
    inline: usize,
    /// The lane of the permit each worker slot holds, by slot: given back
    /// once, by whichever of [`Queue::done`]'s callers comes first (the
    /// worker's [`CompilePermit`], its next pop, or [`lost`] for a worker
    /// the compiler crashed under, which never returns to give it back).
    workers: Vec<Option<Lane>>,
    /// Workers that take permits ([`workers`]): fewer once those only the
    /// hold has leave ([`Queue::leave`]). A replacement for a worker the
    /// compiler crashed under ([`lost`]) takes its place, so it is not
    /// counted again.
    live: usize,
}

impl PermitState {
    const fn new() -> Self {
        Self {
            limits: PermitLimits::UNBOUNDED,
            active: 0,
            background: 0,
            inline: 0,
            workers: Vec::new(),
            live: usize::MAX,
        }
    }

    /// Limits the compiles from now on, for `live` workers taking permits;
    /// those running keep their permits.
    fn limit(&mut self, limits: PermitLimits, live: usize) {
        self.live = live;
        self.limits = limits.for_workers(live);
    }

    /// A worker leaves for good: queued work's share shrinks with the
    /// workers left ([`PermitLimits::for_workers`]).
    fn worker_left(&mut self) {
        self.live = self.live.saturating_sub(1);
        self.limits = self.limits.for_workers(self.live);
    }

    /// The lane of the permit worker `worker` holds, if it holds one.
    #[cfg(test)]
    fn lane(&self, worker: usize) -> Option<Lane> {
        self.workers.get(worker).copied().flatten()
    }

    /// Whether taking one non-urgent-worker permit (a background worker or an
    /// inline title thread) would consume the last permit in `total` while at
    /// least two workers are live and no worker is currently running an urgent
    /// compile. Keeping that last permit open ensures an urgent worker (e.g. a
    /// requested compute pipeline) cannot be locked out on two-worker pools
    /// (`LARP_PRELOAD_THREADS=2`), while still allowing inline compiles on idle
    /// pools, on single-worker pools, and if all workers exit.
    fn would_consume_last_urgent_worker_slot(&self) -> bool {
        let urgent_workers = self.active.saturating_sub(self.background + self.inline);
        self.live >= 2
            && urgent_workers == 0
            && self.active.saturating_add(1) >= self.limits.total
    }

    /// Whether a worker may take a permit in `lane` now given the blob
    /// writers' pacing state `pace`. Urgent work is never paced; queued
    /// background work pauses during [`WriterPace::Wait`] and proceeds one
    /// pipeline at a time during [`WriterPace::Stalled`] so warmup and world
    /// entry cannot hang behind stalled disk writes.
    fn admits(&self, lane: Lane, pace: super::blobs::WriterPace) -> bool {
        if self.active >= self.limits.total {
            return false;
        }
        match lane {
            Lane::Urgent => true,
            Lane::Background => {
                if self.would_consume_last_urgent_worker_slot() {
                    return false;
                }
                let cap = match pace {
                    super::blobs::WriterPace::Open => self.limits.background,
                    super::blobs::WriterPace::Wait(_) => 0,
                    super::blobs::WriterPace::Stalled => self.limits.background.min(1),
                };
                self.background < cap
            }
        }
    }

    /// Whether a title thread may take a permit now.
    fn admits_inline(&self) -> bool {
        self.active < self.limits.total
            && self.inline < self.limits.inline
            && !self.would_consume_last_urgent_worker_slot()
    }

    /// Worker `worker` takes a permit in `lane`, which [`PermitState::admits`]
    /// allowed, holding none: [`Queue::pop`] gives back its last one first.
    fn take(&mut self, worker: usize, lane: Lane) {
        if self.workers.len() <= worker {
            self.workers.resize(worker + 1, None);
        }
        debug_assert!(
            self.workers[worker].is_none(),
            "worker {worker} already holds a permit"
        );
        self.workers[worker] = Some(lane);
        self.active += 1;
        if lane == Lane::Background {
            self.background += 1;
        }
    }

    /// A title thread takes a permit, which [`PermitState::admits_inline`] allowed.
    fn take_inline(&mut self) {
        self.active += 1;
        self.inline += 1;
    }

    /// Gives back worker `worker`'s permit, if it holds one: the lane it was in.
    fn give_back(&mut self, worker: usize) -> Option<Lane> {
        let lane = self.workers.get_mut(worker)?.take()?;
        self.active = self.active.saturating_sub(1);
        if lane == Lane::Background {
            self.background = self.background.saturating_sub(1);
        }
        Some(lane)
    }

    /// Gives back a title thread's permit (from a drop: never panics).
    fn give_back_inline(&mut self) {
        self.active = self.active.saturating_sub(1);
        self.inline = self.inline.saturating_sub(1);
    }
}

/// Who holds a [`CompilePermit`].
#[derive(Clone, Copy, Debug)]
enum Holder {
    /// The worker at this slot ([`WORKER_SLOT`]).
    Worker(usize),
    /// A title thread making the pipeline it waits for ([`claim`]).
    TitleThread,
}

/// A compile permit, given back when dropped (on unwinding too) under the
/// queue's lock, which then wakes the workers waiting for one ([`next`]).
/// Never dropped with that lock held.
#[must_use]
struct CompilePermit<'a> {
    queue: &'a Mutex<Queue>,
    available: &'a Condvar,
    holder: Holder,
}

impl Drop for CompilePermit<'_> {
    fn drop(&mut self) {
        {
            let mut queue = self.queue.lock().unwrap_or_else(|e| e.into_inner());
            match self.holder {
                // With [`lost`] and the next pop: whichever comes first.
                Holder::Worker(worker) => queue.done(worker),
                Holder::TitleThread => queue.permits.give_back_inline(),
            }
        }
        // After the lock: a worker that looked before the permit came back
        // is in its wait by now, one that looks later finds it back.
        self.available.notify_all();
    }
}

/// What a title thread's [`claim`] found.
enum Claimed<'a> {
    /// It is this thread's to make, with this permit.
    Here(CompilePermit<'a>),
    /// No permit was free: it is left queued for a worker.
    NoPermit,
    /// Made, being made, or not queued: nothing to take.
    NotQueued,
}

/// Graphics pipelines a title thread left to the workers because no compile
/// permit was free ([`claim`]), and compute pipelines a title thread waited
/// for a worker to make ([`wait_for`]): made on that thread before.
static LEFT_TO_WORKERS: AtomicU64 = AtomicU64::new(0);

struct Queue {
    /// Compute pipelines, made ahead of the graphics variants: the slowest
    /// to make start with every worker free, not as the last few. (Each
    /// lane in the order queued: largest shaders first took a quarter
    /// longer, 2,164 s against 1,731 s for the whole set made anew.)
    compute_queued: VecDeque<Arc<Pending>>,
    queued: VecDeque<Arc<Pending>>,
    requested: VecDeque<Arc<Pending>>,
    /// Every shader a popped pipeline had ([`Pending::stage_keys`]): the
    /// first pipeline with one has the driver compile it.
    started: BTreeSet<usize>,
    /// Of those, the ones the first pipeline is still being made with, and
    /// by which worker: until that worker pops again ([`Queue::done`]).
    compiling: Vec<(usize, usize)>,
    /// Every shader of a pipeline ever queued: the first pipeline queued
    /// with one counts it in its [`Pending::new_shaders`].
    known: BTreeSet<usize>,
    /// The compiles running now, by workers and title threads, and how many
    /// may ([`workers`] sets the limits before any worker starts).
    permits: PermitState,
}

impl Queue {
    fn return_world_place(&self, p: &Pending) {
        if p.world.load(Ordering::Relaxed) {
            p.world.store(false, Ordering::Relaxed);
            WORLD_LOAD_MARKED.fetch_sub(1, Ordering::Relaxed);
        }
    }

    const fn new() -> Self {
        Self {
            compute_queued: VecDeque::new(),
            queued: VecDeque::new(),
            requested: VecDeque::new(),
            started: BTreeSet::new(),
            compiling: Vec::new(),
            known: BTreeSet::new(),
            permits: PermitState::new(),
        }
    }

    /// Worker `worker` made what it popped last (or leaves, or the
    /// compiler crashed under it: [`lost`]): its compile permit, if it still
    /// holds one, is given back. Waking the workers that wait for one is the
    /// caller's ([`CompilePermit`], [`lost`]).
    fn done(&mut self, worker: usize) {
        self.compiling.retain(|&(w, _)| w != worker);
        self.permits.give_back(worker);
    }

    /// Worker `worker` leaves for good (one only the hold has, [`leaves`]):
    /// done as [`Queue::done`], and queued work's share shrinks with the
    /// workers left ([`PermitState::worker_left`]), so asked-for work in play
    /// still finds [`URGENT_RESERVE`] of them free.
    fn leave(&mut self, worker: usize) {
        self.done(worker);
        self.permits.worker_left();
    }

    /// Queues a pipeline, or puts a queued one among those asked for.
    /// Returns whether it is new to the queue, or `None` if nothing changed.
    fn push(&mut self, p: &Arc<Pending>, priority: u8) -> Option<bool> {
        let prev = p.queue_state.load(Ordering::Relaxed);
        if prev >= priority {
            return None;
        }
        p.queue_state.store(priority, Ordering::Relaxed);
        if prev == NOT_QUEUED {
            let new_shaders = p.stage_keys().filter(|&k| self.known.insert(k)).count();
            p.new_shaders.fetch_add(new_shaders as u64, Ordering::Relaxed);
        }
        if priority == REQUESTED {
            self.requested.push_back(p.clone());
        } else if p.computes() {
            self.compute_queued.push_back(p.clone());
        } else {
            self.queued.push_back(p.clone());
        }
        Some(prev == NOT_QUEUED)
    }

    /// Whether at least one still-queued background pipeline (compute or
    /// graphics) is waiting to be popped. Drops stale non-`QUEUED` entries
    /// from the queue fronts in amortized O(1).
    fn has_background(&mut self) -> bool {
        while self
            .compute_queued
            .front()
            .is_some_and(|p| p.queue_state.load(Ordering::Relaxed) != QUEUED)
        {
            self.compute_queued.pop_front();
        }
        if !self.compute_queued.is_empty() {
            return true;
        }
        while self
            .queued
            .front()
            .is_some_and(|p| p.queue_state.load(Ordering::Relaxed) != QUEUED)
        {
            self.queued.pop_front();
        }
        !self.queued.is_empty()
    }

    /// The next pipeline for worker `worker` to make under writer pacing state
    /// `pace`, marked as being made by it ([`Pending::maker`]) under the queue's
    /// lock, with a compile permit taken for it ([`PermitState::take`]): an
    /// asked-for one while any permit is free, queued work only while its share
    /// ([`PermitState::admits`]) allows one. `None` when there is nothing it
    /// may take: the worker waits then in [`next_paced_in`], holding no permit.
    fn pop_with(&mut self, worker: usize, pace: super::blobs::WriterPace) -> Option<Arc<Pending>> {
        self.done(worker);
        // A requested entry can have been claimed by a title thread ([`claim`]).
        let requested = if self.permits.admits(Lane::Urgent, pace) {
            std::iter::from_fn(|| self.requested.pop_front())
                .find(|p| p.queue_state.load(Ordering::Relaxed) == REQUESTED)
        } else {
            None
        };
        let (p, lane) = match requested {
            Some(p) => (p, Lane::Urgent),
            // A queued entry can have been asked for since, and claimed.
            None if self.permits.admits(Lane::Background, pace) => {
                let compute = std::iter::from_fn(|| self.compute_queued.pop_front())
                    .find(|p| p.queue_state.load(Ordering::Relaxed) == QUEUED);
                let p = match compute {
                    Some(p) => p,
                    None => self.pop_graphics()?,
                };
                (p, Lane::Background)
            }
            None => return None,
        };
        self.permits.take(worker, lane);
        for key in p.stage_keys() {
            if self.started.insert(key) {
                self.compiling.push((worker, key));
            }
        }
        p.queue_state.store(MAKING, Ordering::Relaxed);
        p.maker.store(worker_id(worker), Ordering::Release);
        Some(p)
    }

    #[cfg(test)]
    fn pop(&mut self, worker: usize) -> Option<Arc<Pending>> {
        self.pop_with(worker, super::blobs::WriterPace::Open)
    }

    /// The first queued graphics pipeline none of whose shaders another
    /// worker is compiling for the first time, within [`GRAPHICS_SCAN`] of
    /// the front; else the front one. The host driver compiles each new
    /// shader at the pipeline it first comes with and reuses it whatever
    /// the partner or state (NVIDIA, cold cache: 5.0 s for a pipeline with
    /// a new mesh and pixel shader, 37 ms with both compiled), and the title
    /// creates a material's variants one after another. Taken in order, 12
    /// workers started 5,943 of the world load's 22,882 pipelines while one
    /// of their shaders was being compiled elsewhere, and the driver compiled
    /// it again: 8,354 s of process time; 7 such starts and 7,164 s (-14 %)
    /// with this (2,000 of them: 1,151-1,177 s against 856-907 s).
    /// Only the order changes, never what is made.
    fn pop_graphics(&mut self) -> Option<Arc<Pending>> {
        // A queued entry can have been asked for since, and claimed.
        while self.queued.front().is_some_and(|p| p.queue_state.load(Ordering::Relaxed) != QUEUED) {
            self.queued.pop_front();
        }
        let compiling = &self.compiling;
        let at = if compiling.is_empty() {
            0
        } else {
            self.queued
                .iter()
                .take(GRAPHICS_SCAN)
                .position(|p| {
                    p.queue_state.load(Ordering::Relaxed) == QUEUED
                        && !p.stage_keys().any(|k| compiling.iter().any(|&(_, c)| c == k))
                })
                .unwrap_or(0)
        };
        self.queued.remove(at)
    }
}
static QUEUE: Mutex<Queue> = Mutex::new(Queue::new());
static AVAILABLE: Condvar = Condvar::new();

/// Queues `p`, or puts it ahead of the queued for a draw that asks. Queue
/// changes and worker claims happen under the same lock.
fn start(p: &Arc<Pending>, priority: u8) {
    // An ask looks under the lock ([`Queue::push`]): a worker may be about
    // to release the pipeline it is making ([`Pending::make`]).
    if priority != REQUESTED && p.queue_state.load(Ordering::Relaxed) >= priority {
        return;
    }
    if !workers() {
        if p.queue_state.swap(MAKING, Ordering::Relaxed) == NOT_QUEUED {
            p.make(None);
        }
        return;
    }
    let mut queue = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
    let shaders_before = p.new_shaders.load(Ordering::Relaxed);
    if let Some(new) = queue.push(p, priority) {
        if new {
            let added = p.new_shaders.load(Ordering::Relaxed).saturating_sub(shaders_before);
            WAITING_SHADERS.fetch_add(added, Ordering::Relaxed);
            let waiting = WAITING.fetch_add(1, Ordering::Relaxed) + 1;
            PEAK.fetch_max(waiting, Ordering::Relaxed);
            HOLD_PEAK.fetch_max(waiting, Ordering::Relaxed);
        }
        AVAILABLE.notify_one();
    }
}

/// Wakes pipeline workers waiting in [`next`] after the blob writers drop
/// below the pacing threshold or shutdown releases pacing. Acquires and
/// releases [`QUEUE`] (never while holding `blobs::WriterQueue::state`) before
/// notifying so a room transition cannot fall between `next_paced_in`'s pace
/// check and `wait_timeout`.
pub(crate) fn wake_workers() {
    wake_workers_in(&QUEUE, &AVAILABLE);
}

fn wake_workers_in(queue: &Mutex<Queue>, available: &Condvar) {
    let _held = queue.lock().unwrap_or_else(|e| e.into_inner());
    drop(_held);
    available.notify_all();
}

/// The next pipeline for worker `worker` to make, and its compile permit.
fn next(worker: usize) -> (Arc<Pending>, CompilePermit<'static>) {
    next_paced_in(
        &QUEUE,
        &AVAILABLE,
        worker,
        super::blobs::writer_pace,
        super::blobs::note_pace_wait,
        || false,
    )
    .expect("production queue never stops")
}

#[cfg(test)]
fn next_in<'a>(
    queue: &'a Mutex<Queue>,
    available: &'a Condvar,
    worker: usize,
) -> (Arc<Pending>, CompilePermit<'a>) {
    next_paced_in(
        queue,
        available,
        worker,
        || super::blobs::WriterPace::Open,
        |_| {},
        || false,
    )
    .expect("open queue never stops")
}

/// [`next`] on `queue`, waiting on `available` while there is nothing worker
/// `worker` may take ([`Queue::pop_with`]). It holds no permit while it waits,
/// wakes immediately when a pipeline is queued or asked for ([`start`]), when
/// a permit is given back ([`CompilePermit`], [`lost`]), or when blob writers
/// drop below the pacing threshold ([`wake_workers`]). During
/// [`WriterPace::Wait`] with queued background work, the worker waits with a
/// bounded timeout on `available` rather than parking on a separate condvar,
/// so every idle worker remains available for urgent work across membership
/// changes (including single-worker pools) and transitions cleanly to bounded
/// progress ([`WriterPace::Stalled`]) if disk writes stop.
fn next_paced_in<'a>(
    queue: &'a Mutex<Queue>,
    available: &'a Condvar,
    worker: usize,
    mut pace: impl FnMut() -> super::blobs::WriterPace,
    mut on_pace_wait: impl FnMut(Duration),
    mut stop: impl FnMut() -> bool,
) -> Option<(Arc<Pending>, CompilePermit<'a>)> {
    let mut held = queue.lock().unwrap_or_else(|e| e.into_inner());
    let p = loop {
        if stop() {
            return None;
        }
        let writer_pace = pace();
        if let Some(p) = held.pop_with(worker, writer_pace) {
            break p;
        }
        match writer_pace {
            super::blobs::WriterPace::Wait(wait)
                if held.has_background() && held.permits.active < held.permits.limits.total =>
            {
                let began = Instant::now();
                let (next, _) = available
                    .wait_timeout(held, wait)
                    .unwrap_or_else(|e| e.into_inner());
                held = next;
                on_pace_wait(began.elapsed());
            }
            _ => {
                held = available.wait(held).unwrap_or_else(|e| e.into_inner());
            }
        }
    };
    // The guard takes the lock when dropped: built only once it is released.
    drop(held);
    let permit = CompilePermit {
        queue,
        available,
        holder: Holder::Worker(worker),
    };
    Some((p, permit))
}

/// The worker count one asked-for value names, on `logical` processors:
/// `low`, `medium`, `high`, `max` scale with them (the environment
/// variables' modes, see [`worker_count`]), a number is clamped to 1–32,
/// and anything else — including `default` — names no count.
fn asked_workers(value: Option<&str>, logical: usize) -> Option<usize> {
    match value.map(|s| s.trim().to_ascii_lowercase()).as_deref() {
        Some("low") => Some((logical / 4).max(1)),
        Some("medium" | "med") => Some((logical / 2).max(2)),
        Some("high") => Some((logical * 3 / 4).clamp(2, 24)),
        Some("max" | "full") => Some(logical.clamp(2, 32)),
        Some(n) => n.parse::<usize>().ok().map(|v| v.clamp(1, 32)),
        None => None,
    }
}

/// The asked-for worker count: the environment's value when it names one,
/// else the settings file's (`preload_threads`, set by `larp run` before the
/// title starts; see [`configure_preload_threads`]).
fn resolve_asked_workers(env: Option<&str>, setting: Option<&str>, logical: usize) -> Option<usize> {
    asked_workers(env, logical).or_else(|| asked_workers(setting, logical))
}

/// How many workers make pipelines: three quarters of the logical
/// processors, 2 to 24. A worker is busy for the whole of a compile (the
/// driver's compiler runs on the calling thread), and the whole set is
/// made during startup ([`warming_up`]). On a 32-thread PC (16 cores) the
/// driver's compiles run side by side, at a cost each: the 176 compute
/// pipelines over 0.2 s that one run made one or two at a time took 344 s
/// there, 427 s with eight in flight (1.24 times as long each)
/// and 710 s with 24 (an offline warm of that time on an empty cache, our
/// translation on the same threads, 2.06 times): 8 / 1.24 = 6.5 and
/// 24 / 2.06 = 11.7 compiles' worth at once. Offline, 32 threads made the
/// 83,579 listed pipelines anew in 253 s.
///
/// Fewer on a PC with less memory ([`default_workers_for`]), and more
/// while the title is held at its menu ([`hold_workers_for`]): the second
/// count, of which those past the first leave when the hold ends.
/// On AMD under Windows, with the compiler guard asked for ([`guard_on`]),
/// the default is capped at 8: the driver's compiler (amdxc64) crashes
/// under parallel load. An explicit count still wins:
/// `LARP_PRELOAD_THREADS` (or `LARP_PRELOAD_CPU`) sets one count for both:
/// `low`, `medium`, `high`, `max` or a number; where neither variable names
/// a count, the settings file's `preload_threads` ([`resolve_asked_workers`])
/// does, and where that asks for none the counts above stand.
fn worker_count() -> (usize, usize) {
    let logical = std::thread::available_parallelism().map_or(4, |n| n.get());
    let ram_gib = total_ram_gib();
    let default = if crate::host::is_uma_if_ready() {
        default_workers_for(logical, ram_gib).min((logical / 4).clamp(2, 4))
    } else {
        default_workers_for(logical, ram_gib)
    };
    let env_val = std::env::var("LARP_PRELOAD_THREADS")
        .or_else(|_| std::env::var("LARP_PRELOAD_CPU"))
        .ok();
    let asked = resolve_asked_workers(env_val.as_deref(), configured_preload_threads(), logical);
    let (mut workers, mut while_held) = match asked {
        Some(n) => (n, n),
        None => (default, hold_workers_for(logical, ram_gib)),
    };
    if asked.is_none() && guard_on() && !crate::host::on_wine() && amd_host() {
        let capped = (workers.min(8), while_held.min(8));
        if capped != (workers, while_held) {
            (workers, while_held) = capped;
            tracing::info!(
                workers,
                while_held,
                logical,
                "host pipeline workers: AMD default capped at 8 (amdxc64 compiler crashes, larp #208; a count \
                 from LARP_PRELOAD_THREADS or the settings file's preload_threads wins)"
            );
        }
    }
    if asked.is_none() && caps_intel_workers(crate::host::host_vendor()) {
        let cap = intel_workers_for(ram_gib, crate::host::host_is_uma());
        let capped = (workers.min(cap), while_held.min(cap));
        if capped != (workers, while_held) {
            (workers, while_held) = capped;
            tracing::info!(
                workers,
                while_held,
                ram_gib = ?ram_gib,
                "host pipeline workers: Intel default capped by the PC's memory (each igc-default64 or Mesa ANV \
                 compile takes up to ~2 GB; a count from LARP_PRELOAD_THREADS or the settings file's preload_threads wins)"
            );
        }
    }
    tracing::info!(workers, while_held, logical, ram_gib = ?ram_gib, "host pipeline workers: started");
    (workers, while_held)
}

/// Whether the pipeline workers are capped by the PC's memory ([`intel_workers_for`]) on a
/// host adapter of PCI vendor `vendor`: any Intel card, under Windows (igc-default64) or under
/// Wine on Mesa's ANV, whose compiler also grows by gigabytes while it works through a cold
/// cache (an A770 under Proton reached 20 GB with 4 workers).
fn caps_intel_workers(vendor: u32) -> bool {
    vendor == crate::host::INTEL
}

/// The most pipeline workers on an Intel card under Windows for a PC with `ram_gib` of memory
/// (rounded down): 3 up to 16 GiB, 4 up to 24, 6 past that and when it is not known. Intel's
/// compiler takes up to ~2 GB of private memory a compile: six at once on a 16 GB PC paged a
/// B580 system to a standstill at its first world load, and an A580 aborted with 17 at once
/// (Arc VI's larp-on-arc, `e6db6b4`).
///
/// An integrated Intel GPU (`uma`: Meteor Lake's Arc, sharing the PC's memory with the
/// compiler and the title) gets 2 at most: a Core Ultra 7 155H with 32 GB crashed in
/// `igc64.dll` (`0xC0000005`) with the default and built every pipeline with 2 (#6463).
fn intel_workers_for(ram_gib: Option<u64>, uma: bool) -> usize {
    if uma {
        return 2;
    }
    match ram_gib {
        Some(g) if g <= 16 => 3,
        Some(g) if g <= 24 => 4,
        _ => 6,
    }
}

#[cfg(test)]
#[test]
fn intel_workers_follow_the_pcs_memory() {
    assert_eq!(intel_workers_for(Some(15), false), 3);
    assert_eq!(intel_workers_for(Some(16), false), 3);
    assert_eq!(intel_workers_for(Some(23), false), 4);
    assert_eq!(intel_workers_for(Some(31), false), 6);
    assert_eq!(intel_workers_for(None, false), 6);
    assert_eq!(intel_workers_for(Some(31), true), 2);
    assert_eq!(intel_workers_for(Some(64), true), 2);
}

#[cfg(test)]
#[test]
fn every_intel_adapter_caps_the_workers_and_no_other_vendor_does() {
    // PCI vendor ids: Intel (Windows' driver, or Mesa's ANV through vkd3d-proton, which
    // reports the Vulkan device's vendorID), NVIDIA, AMD, and none known yet.
    assert!(caps_intel_workers(0x8086));
    assert!(!caps_intel_workers(0x10de));
    assert!(!caps_intel_workers(0x1002));
    assert!(!caps_intel_workers(0));
}

/// Installed physical RAM in GiB (rounded down), or `None` if unavailable.
fn total_ram_gib() -> Option<u64> {
    crate::host::physical_memory().map(|m| m.total_bytes >> 30)
}

/// Default pipeline compiler worker count: scaled to CPU threads AND capped by
/// physical RAM so concurrent D3D12 driver compiles (~400–600 MB working set each)
/// do not exhaust system memory or thrash the pagefile on 16–32 GiB PCs.
///
/// Measured on 12 threads with 32 GiB, the whole set made anew (83,961
/// pipelines, the driver's own cache empty): 8 workers 2,104 s and 9.9 GB
/// private at most, 9 workers 1,854 s and 9.5 GB, 12 workers 1,723 s and
/// 11.5 GB with 13 GB of the PC's memory still free.
fn default_workers_for(logical: usize, ram_gib: Option<u64>) -> usize {
    let cpu_target = (logical * 3 / 4).clamp(2, 24);
    cpu_target.min(memory_cap(ram_gib)).max(2)
}

/// The most workers a PC's memory lets compile at once.
fn memory_cap(ram_gib: Option<u64>) -> usize {
    // (A PC sold with n GiB reports a little under it: 31 for 32.)
    match ram_gib {
        Some(gb) if gb <= 16 => 4,
        Some(gb) if gb <= 24 => 6,
        Some(gb) if gb <= 32 => 12,
        Some(gb) if gb <= 64 => 16,
        Some(_) => 24,
        None => 8,
    }
}

/// One startup worker per logical processor, up to 24 and to what
/// the memory lets ([`memory_cap`]).
fn hold_workers_for(logical: usize, ram_gib: Option<u64>) -> usize {
    logical.clamp(2, 24).min(memory_cap(ram_gib)).max(default_workers_for(logical, ram_gib))
}

/// Whether worker `index` leaves: one of those only the hold has
/// ([`hold_workers_for`]), once the hold is over.
fn leaves(index: usize, steady: usize, holding: bool) -> bool {
    index >= steady && !holding
}

/// The pipeline workers' stack size, if not the default (2 MiB).
///
/// The host driver compiles on these threads: under Wine, vkd3d-proton's
/// DXIL to SPIR-V translation recurses deep enough to pass 2 MiB on some of
/// the title's programs (taken from the Darner fork, `0a7cc751e`).
/// `LARP_WORKER_STACK_MB=<n>` sets it (`0`: the default); unset, 64 MiB
/// under Wine, the default elsewhere. Reserved, not committed: it costs
/// address space, not memory.
fn worker_stack() -> Option<usize> {
    let mb = std::env::var("LARP_WORKER_STACK_MB").ok().and_then(|v| v.trim().parse::<usize>().ok());
    match mb {
        Some(0) => None,
        Some(mb) => Some(mb.min(1024) << 20),
        None => crate::host::on_wine().then_some(64 << 20),
    }
}

/// Reconciles `permits.live` and `limits.background` when fewer than `planned`
/// workers actually started (partial startup failure).
fn finish_worker_startup_in(queue: &Mutex<Queue>, available: &Condvar, planned: usize, started: usize) {
    if started == 0 || started >= planned {
        return;
    }
    let mut held = queue.lock().unwrap_or_else(|e| e.into_inner());
    for _ in started..planned {
        held.permits.worker_left();
    }
    drop(held);
    available.notify_all();
}

/// Starts the workers ([`worker_count`]) on first use.
fn workers() -> bool {
    static RUNNING: OnceLock<bool> = OnceLock::new();
    *RUNNING.get_or_init(|| {
        let mut started = 0usize;
        guard_start();
        let (steady, while_held) = worker_count();
        // As many compiles at once as workers while the title is held, the
        // most the PC's memory lets run ([`hold_workers_for`]), workers and
        // title threads together; set before any worker pops.
        let limits = PermitLimits::for_total(while_held);
        QUEUE
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .permits
            .limit(limits, while_held);
        if title_compile_limit() {
            tracing::info!(
                at_once = limits.total,
                queued_work_at_once = limits.background,
                title_threads_at_once = limits.inline,
                "host pipeline compiles: limited, by workers and title threads together (LARP_TITLE_COMPILE_LIMIT=0 to disable)"
            );
        } else {
            tracing::info!(
                at_once = limits.total,
                queued_work_at_once = limits.background,
                title_threads_at_once = "unlimited",
                "host pipeline compiles: title-thread limit off (LARP_TITLE_COMPILE_LIMIT=0); workers limited"
            );
        }
        #[cfg(all(windows, target_arch = "x86_64"))]
        let plan = affinity::plan(while_held);
        for index in 0..while_held {
            // Assign contiguous steady indices `0..started` so a partial
            // startup cannot leave only temporary (`index >= steady`) workers
            // that all retire when warmup ends.
            if spawn_worker_slot(Some(HoldRole {
                index: started,
                steady,
                #[cfg(all(windows, target_arch = "x86_64"))]
                mask: plan.get(index).copied(),
            })) {
                started += 1;
            }
        }
        finish_worker_startup_in(&QUEUE, &AVAILABLE, while_held, started);
        started > 0
    })
}

/// Whether workers run at normal priority during startup ([`warming_up`])
/// and below normal only from then on.
/// `LARP_PIPELINE_HOLD_PRIORITY=normal|below`.
fn raise_in_hold() -> bool {
    static RAISE: OnceLock<bool> = OnceLock::new();
    *RAISE.get_or_init(|| parse_raise_in_hold(std::env::var("LARP_PIPELINE_HOLD_PRIORITY").ok().as_deref()))
}

fn parse_raise_in_hold(value: Option<&str>) -> bool {
    match value.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
        Some("normal" | "1") => true,
        Some("below" | "below_normal" | "0") => false,
        _ => RAISE_IN_HOLD_DEFAULT,
    }
}

const RAISE_IN_HOLD_DEFAULT: bool = false;

/// Whether a worker runs at normal priority for the pipeline it makes next.
fn raised_now(holding: bool, raise_in_hold: bool) -> bool {
    holding && raise_in_hold
}

/// Workers a waiting thread can raise ([`boost_maker`]); any past these
/// keep their own priority throughout.
const BOOSTABLE: usize = 64;

/// Each worker's thread, duplicated with only the rights to set and read
/// its priority ([`register_worker`]); 0 before it starts or if that
/// failed. Never closed: a waiter may hold one it just read, and a closed
/// handle's value can be reused for another object; a thread that left
/// keeps a valid handle its priority calls fail on.
static WORKER_HANDLES: [AtomicUsize; BOOSTABLE] = [const { AtomicUsize::new(0) }; BOOSTABLE];

/// Boost state per worker in [`BOOSTED`]: unboosted, provisionally
/// checking ownership under [`PRIORITY_LOCKS`], or raised to normal priority.
/// Separating `BOOST_CHECKING` from `BOOST_RAISED` keeps `after_made`
/// lock-free when unboosted without letting a stale waiter's provisional
/// check make a live waiter (or `boost_on_pop`) skip raising on its
/// lock-free fast path.
const BOOST_NONE: u8 = 0;
const BOOST_CHECKING: u8 = 1;
const BOOST_RAISED: u8 = 2;

/// Workers raised to normal priority by a thread waiting for the pipeline
/// they make ([`boost_maker`]), until they set themselves back
/// ([`after_made`]). Set and cleared only under the worker's lock
/// ([`PRIORITY_LOCKS`]); read without it only to skip taking it.
static BOOSTED: [AtomicU8; BOOSTABLE] = [const { AtomicU8::new(BOOST_NONE) }; BOOSTABLE];

/// Taken around each change of worker `i`'s priority and of its mark in
/// [`BOOSTED`], by the worker and by the threads that raise it: every
/// priority call on one worker is ordered by it, so a worker never sets
/// itself back over a raise it has not seen, and a raise never lands after
/// the worker is done with the pipeline it was for. Not taken by a worker
/// whose priority stays as it knows it, nor by a waiter that finds it marked.
static PRIORITY_LOCKS: [Mutex<()>; BOOSTABLE] = [const { Mutex::new(()) }; BOOSTABLE];

/// Worker `i`'s id in [`Pending::maker`]: its index plus one.
fn worker_id(i: usize) -> u32 {
    u32::try_from(i + 1).unwrap_or(u32::MAX)
}

/// Sets the calling worker's own priority: normal, or below normal.
/// Whether it was set.
fn set_own_thread_priority(normal: bool) -> bool {
    use windows_sys::Win32::System::Threading::{
        GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_BELOW_NORMAL, THREAD_PRIORITY_NORMAL,
    };
    let priority = if normal { THREAD_PRIORITY_NORMAL } else { THREAD_PRIORITY_BELOW_NORMAL };
    // SAFETY: a plain call on our own thread's pseudo handle.
    unsafe { SetThreadPriority(GetCurrentThread(), priority) != 0 }
}

/// Keeps worker `i`'s thread handle for [`boost_maker`] (on the worker's own thread).
fn register_worker(i: usize) {
    use windows_sys::Win32::Foundation::{DuplicateHandle, HANDLE};
    use windows_sys::Win32::System::Threading::{
        GetCurrentProcess, GetCurrentThread, THREAD_QUERY_LIMITED_INFORMATION, THREAD_SET_LIMITED_INFORMATION,
    };
    let Some(slot) = WORKER_HANDLES.get(i) else { return };
    let mut handle: HANDLE = std::ptr::null_mut();
    // SAFETY: duplicates this thread's pseudo handle into a real one, for
    // this process, with no options.
    let duplicated = unsafe {
        DuplicateHandle(
            GetCurrentProcess(),
            GetCurrentThread(),
            GetCurrentProcess(),
            &mut handle,
            THREAD_SET_LIMITED_INFORMATION | THREAD_QUERY_LIMITED_INFORMATION,
            0,
            0,
        )
    } != 0;
    if duplicated {
        slot.store(handle as usize, Ordering::Release);
    } else {
        tracing::debug!(worker = i, "host pipeline workers: no handle to raise one by, waits on it are not boosted");
    }
}

/// The worker a thread waiting for a pipeline raises: the one making it
/// (`maker`, its index plus one, [`Pending::maker`]), unless it is made or
/// past [`BOOSTABLE`].
fn boost_target(maker: u32, made: bool) -> Option<usize> {
    let i = usize::try_from(maker).ok()?.checked_sub(1)?;
    (!made && i < BOOSTABLE).then_some(i)
}

/// Raises a worker (`raise`) and marks it raised (`mark`), under its lock
/// (`lock`), if it is not marked yet and still makes the pipeline the raise
/// is for (`still_making`): whether it raised it. A `raise` that fails
/// (false) leaves it unmarked. Once at most, never retried: the worker
/// clears the mark and sets itself back only under the same lock
/// ([`after_made`], [`set_own_priority`]), so no raise lands unmarked after
/// it set itself back, and none outlasts the pipeline it was for.
///
/// `BOOST_CHECKING` is stored before `still_making` looks, as the worker
/// gives the pipeline up ([`Making`]) before it looks at the mark
/// ([`after_made`]), all sequentially consistent: either the worker sees
/// `!= BOOST_NONE` and waits for the lock to clear it, or `still_making`
/// sees the pipeline given up and the mark returns to `BOOST_NONE` with no
/// raise. Because the lock-free fast path only skips on `BOOST_RAISED`, a
/// stale waiter checking an already-finished pipeline never causes a
/// concurrent live waiter or `boost_on_pop` to skip raising.
fn raise_marked(
    lock: &Mutex<()>,
    mark: &AtomicU8,
    still_making: impl FnOnce() -> bool,
    raise: impl FnOnce() -> bool,
) -> bool {
    if mark.load(Ordering::Acquire) == BOOST_RAISED {
        return false;
    }
    let _held = lock.lock().unwrap_or_else(|e| e.into_inner());
    if mark.load(Ordering::Relaxed) == BOOST_RAISED {
        return false;
    }
    mark.store(BOOST_CHECKING, Ordering::SeqCst);
    if still_making() && raise() {
        mark.store(BOOST_RAISED, Ordering::SeqCst);
        return true;
    }
    mark.store(BOOST_NONE, Ordering::SeqCst);
    false
}

/// A worker's priority as it knows it (`raised`, [`raised_now`]) after a
/// pipeline: forgotten if a waiter raised it meanwhile (`mark`), so the
/// worker sets it again before its next pipeline. Waiters only raise; only
/// the worker lowers itself. Its lock (`lock`) is taken only when
/// `mark != BOOST_NONE`.
fn after_made(lock: &Mutex<()>, mark: &AtomicU8, raised: Option<bool>) -> Option<bool> {
    if mark.load(Ordering::SeqCst) == BOOST_NONE {
        return raised;
    }
    let _held = lock.lock().unwrap_or_else(|e| e.into_inner());
    if mark.swap(BOOST_NONE, Ordering::SeqCst) == BOOST_RAISED { None } else { raised }
}

/// Sets a worker's own priority (`set`, normal if true) to `want` for its
/// next pipeline, unless it has it already as it knows it (`raised`), or a
/// waiter raised it (`mark`): raised, it stays so until [`after_made`].
/// The priority it knows then. Under its lock (`lock`) only to change it,
/// so no waiter's raise falls between the look at the mark and the change.
fn set_own_priority(
    lock: &Mutex<()>,
    mark: &AtomicU8,
    raised: Option<bool>,
    want: bool,
    set: impl FnOnce(bool),
) -> Option<bool> {
    if raised == Some(want) {
        return raised;
    }
    let _held = lock.lock().unwrap_or_else(|e| e.into_inner());
    if mark.load(Ordering::Relaxed) == BOOST_RAISED {
        return raised;
    }
    set(want);
    Some(want)
}

/// Raises a worker that just took `p` ([`Queue::pop`]) itself (`raise`), if
/// a draw asked for `p` before ([`ready`] marks the ask before it queues it,
/// under the queue's lock): whether it did ([`raise_marked`]). A thread that
/// waits for `p` and looks at its maker later ([`boost_maker`]) finds it
/// marked and leaves it.
fn boost_on_pop(lock: &Mutex<()>, mark: &AtomicU8, p: &Pending, raise: impl FnOnce() -> bool) -> bool {
    p.asked.load(Ordering::Relaxed) != u64::MAX && raise_marked(lock, mark, || true, raise)
}

/// Raises the worker making `p` (`raise`, given its index), through its
/// lock and mark in `locks` and `marks` ([`raise_marked`]): whether it did.
/// Its maker is looked at again under the lock, so a worker that finished
/// `p` or gave it up to another meanwhile is left as it is.
fn boost_maker_in(p: &Pending, locks: &[Mutex<()>], marks: &[AtomicU8], raise: impl FnOnce(usize) -> bool) -> bool {
    let target = || boost_target(p.maker.load(Ordering::SeqCst), p.made.get().is_some());
    let Some(i) = target() else { return false };
    let (Some(lock), Some(mark)) = (locks.get(i), marks.get(i)) else { return false };
    raise_marked(lock, mark, || target() == Some(i), || raise(i))
}

/// Raises the worker making `p` to normal priority, for a thread that waits
/// for it: a below-normal worker is otherwise preempted by the title's own
/// threads while the title's render thread waits on it (priority
/// inversion). Once per worker until it sets itself back ([`after_made`]);
/// never one that is done with `p` ([`boost_maker_in`]).
fn boost_maker(p: &Pending) {
    let raised = boost_maker_in(p, &PRIORITY_LOCKS, &BOOSTED, |i| {
        let handle = WORKER_HANDLES[i].load(Ordering::Acquire);
        // SAFETY: a handle of ours with the right to set the priority, never closed.
        handle != 0
            && unsafe {
                use windows_sys::Win32::System::Threading::{SetThreadPriority, THREAD_PRIORITY_NORMAL};
                SetThreadPriority(handle as windows_sys::Win32::Foundation::HANDLE, THREAD_PRIORITY_NORMAL) != 0
            }
    });
    if raised {
        BOOSTS.fetch_add(1, Ordering::Relaxed);
    }
}

/// Workers raised by a waiting thread ([`boost_maker`]), since the start.
static BOOSTS: AtomicU64 = AtomicU64::new(0);

/// Gives up a pipeline's maker (`slot`, [`Pending::maker`]) when the worker
/// whose id it holds (`id`, [`worker_id`]) is done with it, however
/// [`Pending::make`] ends. Left to another worker that took it since: one
/// released unasked ([`Pending::release_if_unasked`]) can be asked for,
/// queued and taken again before the worker that released it gets here.
struct Making<'a> {
    slot: &'a AtomicU32,
    id: u32,
}

impl<'a> Making<'a> {
    fn new(slot: &'a AtomicU32, id: u32) -> Self {
        Self { slot, id }
    }
}

impl Drop for Making<'_> {
    fn drop(&mut self) {
        // Sequentially consistent, before the worker looks at its mark
        // ([`raise_marked`]).
        let _ = self.slot.compare_exchange(self.id, 0, Ordering::SeqCst, Ordering::SeqCst);
    }
}

/// Starts one pipeline worker. A worker the driver's compiler crashes under
/// never returns (see [`guard_start`]): `lost` replaces it with one of
/// these.
fn spawn_worker() -> bool {
    spawn_worker_slot(None)
}

#[derive(Clone, Copy)]
struct HoldRole {
    index: usize,
    steady: usize,
    #[cfg(all(windows, target_arch = "x86_64"))]
    mask: Option<usize>,
}

fn spawn_worker_slot(hold_role: Option<HoldRole>) -> bool {
    let slot = NEXT_SLOT.fetch_add(1, Ordering::Relaxed);
    let mut builder = std::thread::Builder::new().name(format!("larp-pipelines-{slot}"));
    if let Some(stack) = worker_stack() {
        builder = builder.stack_size(stack);
    }
    let spawned = builder.spawn(move || {
        WORKER_SLOT.set(slot);
        register_worker(slot);
        // Its lock and mark ([`PRIORITY_LOCKS`], [`BOOSTED`]); a worker past
        // them (a replacement for one the compiler crashed under, [`lost`])
        // has its own, which no waiter raises by.
        let spare = (Mutex::new(()), AtomicU8::new(BOOST_NONE));
        let (lock, mark) = match (PRIORITY_LOCKS.get(slot), BOOSTED.get(slot)) {
            (Some(lock), Some(mark)) => (lock, mark),
            _ => (&spare.0, &spare.1),
        };
        #[cfg(all(windows, target_arch = "x86_64"))]
        let mask = hold_role
            .and_then(|role| role.mask)
            .filter(|_| affinity::unrestricted_thread());
        #[cfg(not(all(windows, target_arch = "x86_64")))]
        let mask = None;
        let mut raised: Option<bool> = None;
        loop {
            if let Some(role) = hold_role
                && leaves(role.index, role.steady, warming_up())
            {
                QUEUE.lock().unwrap_or_else(|e| e.into_inner()).leave(slot);
                WORKERS.fetch_sub(1, Ordering::Relaxed);
                return;
            }
            let asked = Instant::now();
            let (p, permit) = next(slot);
            // A draw asked for it before this worker took it: raised from the
            // start, and set back after it ([`after_made`]).
            if boost_on_pop(lock, mark, &p, || set_own_thread_priority(true)) {
                BOOSTS.fetch_add(1, Ordering::Relaxed);
            }
            // Below the title's own threads (loading, recording), but not
            // while it is held at its menu, where it has little to do
            // ([`raise_in_hold`]); not over a raise a waiter made meanwhile
            // ([`set_own_priority`]).
            let want = raised_now(warming_up(), raise_in_hold());
            raised = set_own_priority(lock, mark, raised, want, |normal| {
                set_own_thread_priority(normal);
            });
            let began = Instant::now();
            BUSY.fetch_add(1, Ordering::Relaxed);
            {
                // Cleared however `make` ends: no stale maker for a waiter
                // to raise. If the compiler crashes in here this thread never
                // returns: `lost` accounts for what follows for it.
                // Its permit too: given back by `lost` then, once.
                let _permit = permit;
                let _making = Making::new(&p.maker, worker_id(slot));
                let _compile = Compile::begin(slot, &p);
                p.make(mask);
            }
            BUSY.fetch_sub(1, Ordering::Relaxed);
            // Raised by a waiter: only the worker sets itself back, at its
            // next pipeline ([`after_made`]).
            raised = after_made(lock, mark, raised);
            let ns = |d: Duration| u64::try_from(d.as_nanos()).unwrap_or(u64::MAX);
            WORKER_NS[0].fetch_add(ns(began - asked), Ordering::Relaxed);
            let making = ns(began.elapsed());
            WORKER_NS[1].fetch_add(making, Ordering::Relaxed);
            MAKE_TIMES.add(finished(&p), making);
        }
    });
    if let Err(e) = spawned {
        tracing::warn!(error = %e, "host pipeline workers: one not started");
        false
    } else {
        WORKERS.fetch_add(1, Ordering::Relaxed);
        true
    }
}
/// The workers' time since the start, in ns: waiting for a pipeline to
/// make, and making them (of which the translations' and the host's are
/// `TRANSLATION_NS` and the blobs' counts). Read by [`say_drained`].
static WORKER_NS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// The most pipelines waiting at once since the workers last ran out.
static PEAK: AtomicU64 = AtomicU64::new(0);

/// The most pipelines waiting at once since the start: never reset, unlike
/// [`PEAK`] ([`say_drained`]); said when the hold ends ([`progress`]).
static HOLD_PEAK: AtomicU64 = AtomicU64::new(0);

/// The workers ran out of work: the "host pipelines: all made" line, after
/// a batch of 10 or more.
fn say_drained() {
    use super::blobs::{LOADED, MADE};
    if PEAK.swap(0, Ordering::Relaxed) >= 10 {
        let (from_blob, compiled) = super::blobs::in_play_counts();
        tracing::debug!(
            made = MADE.load(Ordering::Relaxed),
            loaded = LOADED.load(Ordering::Relaxed),
            made_by_title_threads = MADE_HERE.load(Ordering::Relaxed),
            left_to_workers_by_title_threads = LEFT_TO_WORKERS.load(Ordering::Relaxed),
            created_in_play = from_blob.n + compiled.n,
            created_in_play_from_blob = from_blob.n,
            from_blob_driver_ms = format_args!("{:.1}", from_blob.total_ms),
            from_blob_longest_ms = format_args!("{:.1}", from_blob.longest_ms),
            created_in_play_compiled = compiled.n,
            compiled_driver_ms = format_args!("{:.1}", compiled.total_ms),
            compiled_longest_ms = format_args!("{:.1}", compiled.longest_ms),
            blocked_ms_total = format_args!("{:.3}", blocked_ms()),
            kept_for_draws = KEPT_FOR_DRAWS.load(Ordering::Relaxed),
            kept_compute = KEPT_COMPUTE.load(Ordering::Relaxed),
            released_unasked = RELEASED.load(Ordering::Relaxed),
            not_made_blob_on_disk = super::blobs::PASSED_OVER.load(Ordering::Relaxed),
            lasting_waits_kept = KEPT[0].load(Ordering::Relaxed),
            lasting_waits_lost = KEPT[1].load(Ordering::Relaxed),
            lasting_wait_ms = KEPT_MS.load(Ordering::Relaxed),
            created_graphics = CREATED[0].load(Ordering::Relaxed),
            created_compute = CREATED[1].load(Ordering::Relaxed),
            skipped_compiler_crash_list = SKIPPED_BAD.load(Ordering::Relaxed),
            workers_lost_to_compiler_crashes = GUARD_CAUGHT.load(Ordering::Relaxed),
            short_wait_episodes = SHORT[0].load(Ordering::Relaxed),
            short_wait_episode_ms = SHORT[1].load(Ordering::Relaxed),
            watchdog_feeds = FEEDS.load(Ordering::Relaxed),
            resident_gb = format_args!("{:.1}", crate::host::private_resident() as f64 / 1e9),
            workers_waiting_s = WORKER_NS[0].load(Ordering::Relaxed) / 1_000_000_000,
            workers_making_s = WORKER_NS[1].load(Ordering::Relaxed) / 1_000_000_000,
            translating_s = super::TRANSLATION_NS[0].load(Ordering::Relaxed) / 1_000_000_000,
            waiting_for_translations_s =
                super::TRANSLATION_NS[1].load(Ordering::Relaxed) / 1_000_000_000,
            "host pipelines: all made"
        );
    }
}

/// Breakable-glass alpha prepass pixel shader that crashes AMD's `amdxc64`
/// shader compiler on RX 9060 XT / 9070 XT (RDNA 3/4). Skipped automatically
/// on AMD GPUs under Windows (not under Wine, where RADV compiles it) unless
/// `LARP_AMD_GLASS_PREPASS=1`; `0` skips it on any card.
const AMD_GLASS_PREPASS: &str = "cad3ecfdcdcf2a7d";

/// Parses `LARP_LEAVE_OUT` hashes (with an optional `0x` prefix) and invalid entries.
fn parse_leave_out(value: Option<&str>) -> (Vec<String>, Vec<String>) {
    let mut hashes = Vec::new();
    let mut invalid = Vec::new();
    for raw in value.unwrap_or_default().split(',') {
        let token = raw.trim();
        if token.is_empty() {
            continue;
        }
        let hash = token
            .strip_prefix("0x")
            .or_else(|| token.strip_prefix("0X"))
            .unwrap_or(token)
            .to_ascii_lowercase();
        if hash.len() == 16 && hash.bytes().all(|b| b.is_ascii_hexdigit()) {
            if !hashes.contains(&hash) {
                hashes.push(hash);
            }
        } else {
            invalid.push(token.to_owned());
        }
    }
    (hashes, invalid)
}

/// Shader hashes whose pipelines are skipped via `LARP_LEAVE_OUT=<hash>[,...]`.
fn leave_out() -> &'static [String] {
    static HASHES: OnceLock<Vec<String>> = OnceLock::new();
    HASHES.get_or_init(|| {
        let value = std::env::var("LARP_LEAVE_OUT").ok();
        let (hashes, invalid) = parse_leave_out(value.as_deref());
        if !invalid.is_empty() {
            tracing::warn!(
                invalid = ?invalid,
                valid = hashes.len(),
                "LARP_LEAVE_OUT ignored invalid shader hash entries"
            );
        }
        hashes
    })
}

fn amd_glass_left_out(shaders: &[Arc<Shader>]) -> bool {
    static ASKED: OnceLock<Option<bool>> = OnceLock::new();
    let asked = *ASKED.get_or_init(|| larp_core::switch::asked("LARP_AMD_GLASS_PREPASS"));
    let skip = glass_skipped(asked, || {
        static IS_WINDOWS_AMD: OnceLock<bool> = OnceLock::new();
        *IS_WINDOWS_AMD.get_or_init(|| !crate::host::on_wine() && crate::host::host().is_some_and(|h| h.is_amd()))
    });
    skip && shaders
        .iter()
        .any(|s| s.hash.eq_ignore_ascii_case(AMD_GLASS_PREPASS))
}

/// Whether the glass prepass is left out, by `LARP_AMD_GLASS_PREPASS`
/// (`asked`: an on word keeps it, an off word leaves it out), else where AMD's
/// Windows compiler runs (`windows_amd`).
fn glass_skipped(asked: Option<bool>, windows_amd: impl FnOnce() -> bool) -> bool {
    asked.map_or_else(windows_amd, |keep| !keep)
}

fn left_out_from(
    shaders: &[Arc<Shader>],
    leave_out: &[String],
    glass_prepass_skipped: bool,
) -> Option<&'static str> {
    // This is a driver-crash safety workaround, not a diagnostic skip. Keep it
    // authoritative even if a future shader-name classifier overlaps the hash.
    if glass_prepass_skipped {
        return Some(
            "AMD amdxc64 breakable-glass prepass crash workaround (LARP_AMD_GLASS_PREPASS=1 keeps it)",
        );
    }
    // The culling guard overrides user-selected LARP_LEAVE_OUT diagnostics so
    // a producer cannot remain permanently absent from the dependency chain.
    if super::requires_cull_wait(shaders) {
        return None;
    }
    if !leave_out.is_empty()
        && shaders.iter().any(|shader| leave_out.contains(&shader.hash))
    {
        return Some("named in LARP_LEAVE_OUT");
    }
    None
}

fn ignored_culling_leave_out_hash<'a>(
    shaders: &'a [Arc<Shader>],
    hashes: &[String],
) -> Option<&'a str> {
    if hashes.is_empty() || !super::requires_cull_wait(shaders) {
        return None;
    }
    shaders
        .iter()
        .find(|shader| hashes.contains(&shader.hash))
        .map(|shader| shader.hash.as_str())
}

fn left_out(shaders: &[Arc<Shader>]) -> Option<&'static str> {
    static WARNED_CULL_LEAVE_OUT: OnceLock<()> = OnceLock::new();
    let hashes = leave_out();
    let glass_prepass_skipped = amd_glass_left_out(shaders);
    if !glass_prepass_skipped && let Some(hash) = ignored_culling_leave_out_hash(shaders, hashes) {
        WARNED_CULL_LEAVE_OUT.get_or_init(|| {
            tracing::warn!(
                hash,
                "pipelines: LARP_LEAVE_OUT entry is ignored for a dependent culling pipeline while LARP_CULL_FIRST is enabled; set LARP_CULL_FIRST=0 to allow diagnostic skipping (said once)"
            );
        });
    }
    left_out_from(shaders, hashes, glass_prepass_skipped)
}

/// Compiler crashes and hangs recorded by the runtime guard, one per line
/// (`warm-bad.txt` beside the pipeline blobs). Ported from RedHex's
/// `pipeline/known.rs`, from eikkapine/jaxe amd 09023980: recorded entries
/// use `<key> fp=<fingerprint> ...` so older binaries still see the key in
/// column one while translator updates retry them automatically; bare
/// `<key> ...` lines remain compatible and `#` begins a comment.
pub(crate) const WARM_BAD_FILE: &str = "warm-bad.txt";

/// Pipelines not made for being on the warm-bad list: the driver's compiler
/// crashed on them before.
static SKIPPED_BAD: AtomicU64 = AtomicU64::new(0);
/// Workers the driver's compiler crashed under and `lost` replaced.
static GUARD_CAUGHT: AtomicU64 = AtomicU64::new(0);

/// The keys of the pipelines the driver's compiler crashed or hung on.
/// Loaded on first use; `LARP_WARM_BAD=0` leaves the file unread.
static BAD_KEYS: Mutex<Option<HashSet<String>>> = Mutex::new(None);

/// Whether `warm-bad.txt` is ignored (`LARP_WARM_BAD=0`, or another off
/// word of [`larp_core::switch`]; an empty or other value keeps it read).
fn warm_bad_disabled() -> bool {
    larp_core::switch::asked("LARP_WARM_BAD") == Some(false)
}

/// Whether the host GPU is an AMD card (read-only use of the existing host
/// detector; `host.rs` is untouched by this lane).
fn amd_host() -> bool {
    static AMD: OnceLock<bool> = OnceLock::new();
    *AMD.get_or_init(|| crate::host::host().is_some_and(|h| h.is_amd()))
}

/// What a warm-bad entry depends on besides the title: the translator with
/// its settings, the crate build, the host vendor and its driver's version.
/// A translator or driver update retries guarded pipelines automatically;
/// bare-key lines apply regardless.
fn warm_fingerprint() -> String {
    let mut h = blake3::Hasher::new();
    for source in larp_shader::sources() {
        h.update(&(source.len() as u64).to_le_bytes());
        h.update(source.as_bytes());
    }
    h.update(env!("CARGO_PKG_VERSION").as_bytes());
    h.update(&[u8::from(amd_host())]);
    h.update(&driver_version().to_le_bytes());
    h.finalize().to_hex()[..16].to_owned()
}

/// The host adapter's user-mode driver version (DXGI's
/// `CheckInterfaceSupport`), 0 when it is not told.
fn driver_version() -> i64 {
    static VERSION: OnceLock<i64> = OnceLock::new();
    *VERSION.get_or_init(|| {
        use windows::Win32::Graphics::Dxgi::*;
        use windows::core::Interface;
        let Some(host) = crate::host::host() else {
            return 0;
        };
        // SAFETY: plain factory and adapter queries for a live device.
        unsafe {
            CreateDXGIFactory2::<IDXGIFactory4>(DXGI_CREATE_FACTORY_FLAGS(0))
                .and_then(|factory| factory.EnumAdapterByLuid::<IDXGIAdapter1>(host.device.GetAdapterLuid()))
                .and_then(|adapter| adapter.CheckInterfaceSupport(&IDXGIDevice::IID))
                .unwrap_or(0)
        }
    })
}

fn is_hex(s: &str, len: usize) -> bool {
    s.len() == len && s.bytes().all(|b| b.is_ascii_hexdigit())
}

/// Formats a `warm-bad.txt` entry with the pipeline key in column one (so
/// older binaries still quarantine the key) and a tagged fingerprint so
/// translator updates retry it automatically.
fn format_bad_entry(key: &str, fingerprint: &str, reason: &str) -> String {
    if reason.is_empty() {
        format!("{key} fp={fingerprint}")
    } else {
        format!("{key} fp={fingerprint} {reason}")
    }
}

/// Pipeline keys from `warm-bad.txt` that apply to `fingerprint`.
///
/// Blank lines and `#` comments are ignored. Entries tagged with a
/// fingerprint (`<key> fp=<16-hex-fingerprint> ...`, or
/// `<16-hex-fingerprint> <32-hex-key> ...`) apply only when their
/// fingerprint matches `fingerprint`, so a translator update
/// automatically retries them. Legacy or manually added bare-key lines
/// (`<key> ...`) continue to apply regardless of fingerprint.
fn parse_bad_keys(text: &str, fingerprint: &str) -> HashSet<String> {
    let mut keys = HashSet::new();
    for line in text.lines() {
        let line = line.trim_start();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let mut parts = line.split_whitespace();
        let Some(first) = parts.next() else {
            continue;
        };
        if let Some(second) = parts.next() {
            if let Some(fp) = second.strip_prefix("fp=")
                && is_hex(fp, 16)
            {
                if fp == fingerprint {
                    keys.insert(first.to_owned());
                }
                continue;
            }
            if is_hex(first, 16) && is_hex(second, 32) {
                if first == fingerprint {
                    keys.insert(second.to_owned());
                }
                continue;
            }
        }
        keys.insert(first.to_owned());
    }
    keys
}

/// A first crash of `key`'s pipeline under `fingerprint`: a comment line, so
/// it leaves nothing out by itself ([`parse_bad_keys`] and older builds skip
/// `#` lines).
fn strike_line(key: &str, fingerprint: &str, shaders: &str) -> String {
    format!("# strike {key} fp={fingerprint} ended the compiler once: {shaders}")
}

/// Whether `listed` holds a strike for `key` under `fingerprint`.
fn has_strike(listed: &str, key: &str, fingerprint: &str) -> bool {
    let tag = format!("fp={fingerprint}");
    listed.lines().any(|line| {
        let mut parts = line.trim_start().strip_prefix("# strike ").into_iter().flat_map(str::split_whitespace);
        parts.next() == Some(key) && parts.next() == Some(tag.as_str())
    })
}

/// Appends `line` to the list at `path` as a line of its own, in one write.
/// A run that ended while it wrote can leave the last line without its end;
/// joined onto a strike, which is a comment, an entry would be no entry.
fn append_line(path: &std::path::Path, line: &str) -> std::io::Result<()> {
    use std::io::{Read, Seek, SeekFrom, Write};
    let mut file = std::fs::OpenOptions::new().create(true).read(true).append(true).open(path)?;
    let mut last = [b'\n'];
    if file.metadata()?.len() > 0 {
        file.seek(SeekFrom::End(-1))?;
        file.read_exact(&mut last)?;
    }
    let before = if last == [b'\n'] { "" } else { "\n" };
    file.write_all(format!("{before}{line}\n").as_bytes())
}

fn bad_keys<R>(f: impl FnOnce(&mut HashSet<String>) -> R) -> R {
    let mut keys = BAD_KEYS.lock().unwrap_or_else(|e| e.into_inner());
    let keys = keys.get_or_insert_with(|| {
        if warm_bad_disabled() {
            return Default::default();
        }
        let listed = super::blobs::dir()
            .and_then(|d| std::fs::read_to_string(d.join(WARM_BAD_FILE)).ok())
            .unwrap_or_default();
        if listed.is_empty() {
            return Default::default();
        }
        parse_bad_keys(&listed, &warm_fingerprint())
    });
    f(keys)
}

fn is_bad_key(key: &str) -> bool {
    bad_keys(|keys| keys.contains(key))
}

/// Whether the driver's compiler crashes are caught (on x86_64 only): when
/// asked for (`LARP_COMPILER_GUARD=1`), unset as
/// [`larp_shader::emit::WINDOWS_AMD_DEFAULTS`] says. The crashes are
/// AMD's Windows driver's (`amdxc64.dll`), with whose other defaults it goes.
fn guard_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    // The handler tells the driver's faults by the faulting instruction's
    // address, which it reads on x86_64 only.
    *ON.get_or_init(|| {
        guard_for(
            larp_core::switch::asked("LARP_COMPILER_GUARD"),
            cfg!(target_arch = "x86_64"),
        )
    })
}

/// [`guard_on`]'s rule: on x86_64 (`x86_64`) as `asked` says, else as
/// [`larp_shader::emit::WINDOWS_AMD_DEFAULTS`] says; never elsewhere.
fn guard_for(asked: Option<bool>, x86_64: bool) -> bool {
    x86_64 && asked.unwrap_or(larp_shader::emit::WINDOWS_AMD_DEFAULTS)
}

/// Worker threads that can be told apart by the guard, over the run.
const MAX_SLOTS: usize = 128;
/// Per worker slot: its compile crashed (set in the handler), how and where.
static CRASHED: [AtomicBool; MAX_SLOTS] = [const { AtomicBool::new(false) }; MAX_SLOTS];
static FAULT_ACCESS: [AtomicUsize; MAX_SLOTS] = [const { AtomicUsize::new(0) }; MAX_SLOTS];
static FAULT_ADDR: [AtomicU64; MAX_SLOTS] = [const { AtomicU64::new(0) }; MAX_SLOTS];
static FAULT_RIP: [AtomicU64; MAX_SLOTS] = [const { AtomicU64::new(0) }; MAX_SLOTS];
static NEXT_SLOT: AtomicUsize = AtomicUsize::new(0);
/// The event the handler signals (a Win32 handle).
static CRASH_EVENT: AtomicUsize = AtomicUsize::new(0);
/// What each slot's worker is making. Never locked by the handler.
static ACTIVE_JOBS: Mutex<Vec<Option<Arc<Pending>>>> = Mutex::new(Vec::new());

thread_local! {
    /// This worker's slot (`usize::MAX`: none).
    static WORKER_SLOT: std::cell::Cell<usize> = const { std::cell::Cell::new(usize::MAX) };
    /// Whether this thread is inside the compile of a pipeline.
    static COMPILING: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// A worker's compile of `p`: noted for the guard while it lasts.
struct Compile {
    slot: usize,
}

impl Compile {
    fn begin(slot: usize, p: &Arc<Pending>) -> Compile {
        if slot < MAX_SLOTS && guard_on() {
            let mut jobs = ACTIVE_JOBS.lock().unwrap_or_else(|e| e.into_inner());
            if jobs.len() < MAX_SLOTS {
                jobs.resize(MAX_SLOTS, None);
            }
            jobs[slot] = Some(p.clone());
            COMPILING.set(true);
        }
        Compile { slot }
    }
}

impl Drop for Compile {
    fn drop(&mut self) {
        if COMPILING.replace(false) && self.slot < MAX_SLOTS {
            let mut jobs = ACTIVE_JOBS.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(job) = jobs.get_mut(self.slot) {
                *job = None;
            }
        }
    }
}

/// Installs the handler for the driver's compiler crashing (AMD's does on an
/// RX 9070 XT, and not on the same pipelines in every run: an access of the
/// first pages in `amdxc64.dll`, larp #208) and the thread that deals with
/// what it left. The handler does the least there is: it notes where,
/// signals, and leaves the worker asleep for good. No allocation, no lock,
/// no file: the crash may have been under any of them. The watcher puts the
/// pipeline on the list of those left out (`warm-bad.txt`), says it is not
/// made and starts another worker.
fn guard_start() {
    use windows_sys::Win32::System::Diagnostics::Debug::AddVectoredExceptionHandler;
    use windows_sys::Win32::System::Threading::CreateEventW;
    static ONCE: std::sync::Once = std::sync::Once::new();
    if !guard_on() {
        return;
    }
    ONCE.call_once(|| {
        // Only AMD's D3D12 compiler is known to crash so (#208): with no
        // `amdxc64.dll` in the process (other vendors, Wine/vkd3d) nothing
        // is caught, and where it is loaded only faults inside it are.
        let Some((base, end)) = amdxc_range() else {
            tracing::info!("the driver's compiler guard is not installed: amdxc64.dll is not loaded (not an AMD D3D12 driver)");
            return;
        };
        AMDXC_BASE.store(base, Ordering::Relaxed);
        AMDXC_END.store(end, Ordering::Release);
        // SAFETY: an unnamed auto-reset event, no security attributes.
        let event = unsafe { CreateEventW(std::ptr::null(), 0, 0, std::ptr::null()) };
        if event.is_null() {
            tracing::warn!("no event for the driver's compiler crashes: they are not caught");
            return;
        }
        CRASH_EVENT.store(event as usize, Ordering::Release);
        let spawned = std::thread::Builder::new().name("larp-pipeline-watch".into()).spawn(watch);
        if let Err(e) = spawned {
            tracing::warn!(error = %e, "no thread for the driver's compiler crashes: they are not caught");
            return;
        }
        // SAFETY: a handler that lives as long as the process.
        unsafe {
            AddVectoredExceptionHandler(1, Some(compiler_crashed));
        }
        tracing::info!("the driver's compiler crashing on a worker is caught (LARP_COMPILER_GUARD is on)");
    });
}

/// Where `amdxc64.dll` is mapped, `[base, end)`: set once by [`guard_start`]
/// before the handler is added, read by the handler without a lock.
static AMDXC_BASE: AtomicU64 = AtomicU64::new(0);
static AMDXC_END: AtomicU64 = AtomicU64::new(0);

/// The range `amdxc64.dll` is mapped at, if it is loaded.
fn amdxc_range() -> Option<(u64, u64)> {
    use windows_sys::Win32::System::LibraryLoader::GetModuleHandleW;
    use windows_sys::Win32::System::ProcessStatus::{K32GetModuleInformation, MODULEINFO};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let name: Vec<u16> = "amdxc64.dll".encode_utf16().chain([0]).collect();
    // SAFETY: a NUL-terminated name; the module, if found, stays loaded with
    // the device, and the query only fills `info`.
    unsafe {
        let module = GetModuleHandleW(name.as_ptr());
        if module.is_null() {
            return None;
        }
        let mut info: MODULEINFO = std::mem::zeroed();
        if K32GetModuleInformation(GetCurrentProcess(), module, &mut info, std::mem::size_of::<MODULEINFO>() as u32) == 0 {
            return None;
        }
        let base = info.lpBaseOfDll as u64;
        Some((base, base + u64::from(info.SizeOfImage)))
    }
}

/// Windows `ExceptionInformation[0]` access type for a read access violation.
const ACCESS_VIOLATION_READ: usize = 0;
/// Windows `ExceptionInformation[0]` access type for a write access violation.
const ACCESS_VIOLATION_WRITE: usize = 1;
/// Windows `ExceptionInformation[0]` access type for an execute (DEP) access violation.
const ACCESS_VIOLATION_EXECUTE: usize = 8;
/// Exclusive upper bound of the near-null low pages guarded on AMD compiler
/// read or write faults.
const GUARD_LOW_PAGE_LIMIT: usize = 0x1_0000;
/// Documented RDNA2 `amdxc64.dll` indexed-null-write fault address.
const GUARD_RDNA2_INDEXED_NULL_WRITE_ADDR: usize = 0x2000_000c;

/// Human-readable label for Windows `EXCEPTION_ACCESS_VIOLATION`
/// `ExceptionInformation[0]`.
fn fault_access_kind(access: usize) -> &'static str {
    match access {
        ACCESS_VIOLATION_READ => "read",
        ACCESS_VIOLATION_WRITE => "write",
        ACCESS_VIOLATION_EXECUTE => "execute",
        _ => "unknown",
    }
}

/// Parking a worker can strand driver locks. Inside `amdxc64.dll` on an active
/// guarded worker slot, handle only:
/// - near-null low-page reads or writes (`< 0x10000`, `ExceptionInformation[0]`
///   is read `0` or write `1`; execute faults and unknown access kinds pass
///   through), or
/// - writes (`ExceptionInformation[0] == 1`) at the documented RDNA2
///   indexed-null-write address (`0x2000000c`).
///
/// All other faults continue to the next handler.
// Adapted from funkyraptorzz/funk-larp (7000d312), GPL-3.0-or-later.
fn is_guarded_fault(
    record: &windows_sys::Win32::System::Diagnostics::Debug::EXCEPTION_RECORD,
    rip: u64,
    amdxc: (u64, u64),
    slot: usize,
) -> bool {
    if record.ExceptionCode != windows_sys::Win32::Foundation::EXCEPTION_ACCESS_VIOLATION
        || record.NumberParameters < 2
        || !(amdxc.0..amdxc.1).contains(&rip)
        || slot >= MAX_SLOTS
    {
        return false;
    }
    let access = record.ExceptionInformation[0];
    let addr = record.ExceptionInformation[1];
    let near_null_data_access =
        addr < GUARD_LOW_PAGE_LIMIT && matches!(access, ACCESS_VIOLATION_READ | ACCESS_VIOLATION_WRITE);
    let rdna2_indexed_null_write = access == ACCESS_VIOLATION_WRITE && addr == GUARD_RDNA2_INDEXED_NULL_WRITE_ADDR;
    near_null_data_access || rdna2_indexed_null_write
}

/// Handles faults inside a worker's active compile. See [`guard_start`].
///
/// # Safety
/// Windows must supply a live exception record and context for this call.
unsafe extern "system" fn compiler_crashed(
    info: *mut windows_sys::Win32::System::Diagnostics::Debug::EXCEPTION_POINTERS,
) -> i32 {
    use windows_sys::Win32::System::Diagnostics::Debug::EXCEPTION_CONTINUE_SEARCH;
    use windows_sys::Win32::System::Threading::{SetEvent, Sleep};
    // SAFETY: Windows passes a live exception record and context to the handler.
    unsafe {
        let record = &*(*info).ExceptionRecord;
        if !COMPILING.try_with(|c| c.get()).unwrap_or(false) {
            return EXCEPTION_CONTINUE_SEARCH;
        }
        #[cfg(target_arch = "x86_64")]
        let rip = (*(*info).ContextRecord).Rip;
        #[cfg(not(target_arch = "x86_64"))]
        let rip = 0;
        // Acquire the range published by guard_start before reading its base.
        let end = AMDXC_END.load(Ordering::Acquire);
        let amdxc = (AMDXC_BASE.load(Ordering::Relaxed), end);
        let slot = WORKER_SLOT.try_with(|s| s.get()).unwrap_or(usize::MAX);
        if !is_guarded_fault(record, rip, amdxc, slot) {
            return EXCEPTION_CONTINUE_SEARCH;
        }
        let _ = COMPILING.try_with(|c| c.set(false));
        FAULT_ACCESS[slot].store(record.ExceptionInformation[0], Ordering::Relaxed);
        FAULT_ADDR[slot].store(record.ExceptionInformation[1] as u64, Ordering::Relaxed);
        FAULT_RIP[slot].store(rip, Ordering::Relaxed);
        // Release: pairs with the AcqRel swap in watch(), which then reads
        // FAULT_ACCESS/FAULT_ADDR/FAULT_RIP in lost().
        CRASHED[slot].store(true, Ordering::Release);
        let event = CRASH_EVENT.load(Ordering::Acquire);
        if event != 0 {
            // SAFETY: the event lives as long as the process.
            SetEvent(event as windows_sys::Win32::Foundation::HANDLE);
        }
        loop {
            // SAFETY: a plain sleep.
            Sleep(u32::MAX - 1);
        }
    }
}

/// How long pipelines may be in the making with none created by the driver
/// since its compiler crashed before the run is ended ([`watch`]). The
/// longest compiles seen took 14 s.
const STUCK_AFTER_CRASH: Duration = Duration::from_secs(120);

/// The thread that deals with the workers the compiler crashed under.
///
/// A crashed worker sleeps inside the driver, holding whatever the driver
/// held there: if that is a lock of its own, every later creation waits on
/// it for good and the title stands frozen. So after a crash, pipelines
/// in the making with none created or loaded by the driver for
/// [`STUCK_AFTER_CRASH`] end the run as a host failure: the pipeline is on
/// `warm-bad.txt` already, and the next run passes over it.
fn watch() {
    use windows_sys::Win32::System::Threading::{INFINITE, WaitForSingleObject};
    let created = || super::blobs::MADE.load(Ordering::Relaxed) + super::blobs::LOADED.load(Ordering::Relaxed);
    // Since the last crash: when, and the driver's creations then.
    let mut since: Option<(Instant, u64)> = None;
    loop {
        let event = CRASH_EVENT.load(Ordering::Acquire);
        let wait = if since.is_some() { 5_000 } else { INFINITE };
        // SAFETY: the event lives as long as the process.
        unsafe { WaitForSingleObject(event as windows_sys::Win32::Foundation::HANDLE, wait) };
        for slot in 0..MAX_SLOTS {
            if CRASHED[slot].swap(false, Ordering::AcqRel) {
                lost(slot);
                since = Some((Instant::now(), created()));
            }
        }
        if let Some((at, then)) = since {
            // Disarmed only by the driver creating or loading a pipeline
            // again: `lost` already took the crashed worker out of the busy
            // count, so nothing in the making right after a crash says
            // nothing about the driver's state. While nothing is in the
            // making the clock restarts, so a later compile that never
            // returns (the crash left a driver lock held) still ends the run.
            if created() != then {
                since = None;
            } else if making_now() == 0 {
                since = Some((Instant::now(), then));
            } else if at.elapsed() >= STUCK_AFTER_CRASH {
                crate::host::fail(format_args!(
                    "pipelines: none created in {} s since the driver's compiler crashed, with {} in the making: \
                     the driver is stuck where the crash left it. The pipeline it crashed on is in warm-bad.txt, \
                     and the next run passes over it (LARP_COMPILER_GUARD is on)",
                    STUCK_AFTER_CRASH.as_secs(),
                    making_now()
                ));
            }
        }
    }
}

/// The worker at `slot` is gone with the pipeline it was making.
fn lost(slot: usize) {
    // It never returns to give back its compile permit ([`CompilePermit`]
    // is not dropped on its thread): given back here, once, as a worker that
    // leaves gives its back, and the workers waiting for one are woken.
    QUEUE.lock().unwrap_or_else(|e| e.into_inner()).done(slot);
    AVAILABLE.notify_all();
    let job = {
        let mut jobs = ACTIVE_JOBS.lock().unwrap_or_else(|e| e.into_inner());
        jobs.get_mut(slot).and_then(Option::take)
    };
    let Some(p) = job else {
        return;
    };
    GUARD_CAUGHT.fetch_add(1, Ordering::Relaxed);
    let access = FAULT_ACCESS[slot].load(Ordering::Relaxed);
    tracing::error!(
        key = p.key,
        shaders = ?p.shaders,
        access = format_args!("{} ({access})", fault_access_kind(access)),
        rip = format_args!("{:#x}", FAULT_RIP[slot].load(Ordering::Relaxed)),
        address = format_args!("{:#x}", FAULT_ADDR[slot].load(Ordering::Relaxed)),
        "the driver's compiler crashed making a pipeline: it is left out, the worker is replaced (LARP_COMPILER_GUARD is on)"
    );
    // Left out for the rest of this run either way.
    let known = bad_keys(|keys| !keys.insert(p.key.clone()));
    if !known
        && let Some(dir) = super::blobs::dir()
    {
        let path = dir.join(WARM_BAD_FILE);
        let fingerprint = warm_fingerprint();
        // These crashes depend on load and do not hit the same pipelines
        // every run, and a lasting pipeline left out stays broken in every
        // later run: the first crash is only a strike (a comment, which no
        // reader of the file takes as an entry); a second crash of the same
        // pipeline under the same fingerprint, in a later run, lists it.
        let listed = std::fs::read_to_string(&path).unwrap_or_default();
        let line = if has_strike(&listed, &p.key, &fingerprint) {
            format_bad_entry(&p.key, &fingerprint, &format!("ended the compiler in two runs: {:?}", p.shaders))
        } else {
            strike_line(&p.key, &fingerprint, &format!("{:?}", p.shaders))
        };
        if let Err(e) = append_line(&path, &line) {
            tracing::warn!(error = %e, path = %path.display(), "pipelines: the crash could not be noted for later runs");
        }
    }
    p.publish(None);
    std::sync::atomic::fence(Ordering::SeqCst);
    {
        let (lock, done) = &DONE;
        let _held = lock.lock().unwrap_or_else(|e| e.into_inner());
        done.notify_all();
    }
    // The crashed worker never comes back from its compile: drop its busy
    // and worker counts before replacing it, and count its queue slot done.
    BUSY.fetch_sub(1, Ordering::Relaxed);
    WORKERS.fetch_sub(1, Ordering::Relaxed);
    finished(&p);
    // Each crashed worker stays parked with what the driver allocated for
    // its compile (hundreds of MB), so replacements are bounded: past that
    // the run ends, saying so, rather than growing past the worker cap.
    let caught = GUARD_CAUGHT.load(Ordering::Relaxed);
    if caught > MAX_GUARD_REPLACEMENTS {
        crate::host::fail(format_args!(
            "pipelines: the driver's compiler crashed {caught} times in this run; each crash is noted in warm-bad.txt \
             and a pipeline that crashes it in two runs is left out from then on (LARP_COMPILER_GUARD is on)"
        ));
    } else if !spawn_worker() {
        QUEUE
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .permits
            .worker_left();
        AVAILABLE.notify_all();
        tracing::warn!("no worker to take the place of the one the compiler crashed under");
    }
}

/// Workers [`lost`] replaces in one run before the run is ended.
const MAX_GUARD_REPLACEMENTS: u64 = 4;

static PRELOAD_EXIT: OnceLock<fn()> = OnceLock::new();

/// Register the runner's orderly shutdown before starting preload workers.
pub fn on_preload_exit(hook: fn()) {
    let _ = PRELOAD_EXIT.set(hook);
}

/// `LARP_PRELOAD=1` (off unless set): the run only makes the pipelines the
/// list of earlier runs names, then leaves before any input, once the
/// list and the blobs are on disk; the next start finds them all and its
/// hold at the menu is short. `LARP_PRELOAD_FLUSH_S` (default 120): how long
/// it waits at most for the blob writer before leaving.
pub fn preload_done(made: u64) -> ! {
    super::blobs::save_created();
    // The blobs are written by their own thread: until it has none left.
    let limit = Duration::from_secs(flush_limit_s(
        std::env::var("LARP_PRELOAD_FLUSH_S").ok().as_deref(),
    ));
    let began = Instant::now();
    loop {
        let queued = super::blobs::queued_writes();
        if let Some(code) = preload_exit_code(queued, began.elapsed(), limit) {
            super::blobs::report_writer_warnings();
            let skipped_full = super::blobs::skipped_full();
            tracing::info!(
                made,
                blobs_not_written = queued,
                blobs_skipped_full = skipped_full,
                exit_code = code,
                "pipelines: preload done, leaving"
            );
            // This exit skips the runner's cleanup after run() returns.
            if let Some(hook) = PRELOAD_EXIT.get() {
                hook();
            }
            std::process::exit(code);
        }
        std::thread::sleep(Duration::from_millis(100));
    }
}

const PRELOAD_FLUSH_S: u64 = 120;

/// Whether `LARP_PRELOAD`'s value asks for a preload run, which leaves
/// before any input: only `1` (or `on`, `true`, `yes`), case and
/// surrounding whitespace ignored. Anything else, empty and `0 ` (cmd
/// keeps the space in `set LARP_PRELOAD=0 && ...`) among them, is a
/// normal run.
fn preload_asked(value: Option<&str>) -> bool {
    value.is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "on" | "true" | "yes"))
}

/// `LARP_PRELOAD_FLUSH_S`'s value in seconds, [`PRELOAD_FLUSH_S`] when unset or not a number.
fn flush_limit_s(value: Option<&str>) -> u64 {
    value.and_then(|s| s.trim().parse().ok()).unwrap_or(PRELOAD_FLUSH_S)
}

/// The preload exit code once the writer has drained or the deadline has
/// passed. Allow a moment for the last jobs to reach the writer. With a fixed
/// wait of 10 s a run of 12 workers left 5,722 of 74,632 blobs unwritten.
fn preload_exit_code(queued: u64, waited: Duration, limit: Duration) -> Option<i32> {
    if waited >= limit {
        return Some(i32::from(queued != 0));
    }
    (queued == 0 && waited >= Duration::from_secs(1)).then_some(0)
}

/// For tests of [`since_report`] through the frame meter (`crate::host`'s
/// `meter_tests`, under their lock: the counts are process-wide).
#[cfg(test)]
pub(crate) mod testing {
    use super::*;

    /// Held by a test for as long as it runs a wait that [`since_report`]
    /// counts or reads those counts: under the parallel runner a wait in
    /// one test would land in another's report. The host's meter tests
    /// take it beside their own lock.
    pub(crate) fn counted_waits() -> std::sync::MutexGuard<'static, ()> {
        static COUNTED: Mutex<()> = Mutex::new(());
        COUNTED.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// A title thread's wait in [`wait_for`] beginning, as `wait_for` counts
    /// it, with no pipeline behind it.
    pub(crate) fn wait_begins() {
        waits().begin();
    }

    /// One begun with [`wait_begins`] ending after `us` microseconds.
    pub(crate) fn wait_ends(us: u64) {
        waits().end(us);
    }

    /// `threads` title threads wait in [`wait_for`] for one pipeline that is
    /// not made until all of them wait; `meanwhile` runs then, and what it
    /// returns is returned once their waits have ended.
    pub(crate) fn threads_wait_for_one_pipeline<T>(
        threads: u64,
        meanwhile: impl FnOnce() -> T,
    ) -> T {
        let p = Arc::new(Pending::new(Vec::new(), None));
        let waiting: Vec<_> = (0..threads)
            .map(|_| {
                let p = p.clone();
                std::thread::spawn(move || wait_for(&p, 0))
            })
            .collect();
        let began = Instant::now();
        while waits().under_way < threads {
            assert!(began.elapsed() < Duration::from_secs(30), "the threads never all waited");
            std::thread::yield_now();
        }
        let seen = meanwhile();
        let (lock, done) = &DONE;
        let held = lock.lock().unwrap_or_else(|e| e.into_inner());
        assert!(p.made.set(None).is_ok(), "nothing else makes it");
        drop(held);
        done.notify_all();
        for t in waiting {
            t.join().expect("a waiting thread panicked");
        }
        seen
    }

    /// A draw's wait within a frame's budget of `budget` ([`wait_budgeted`],
    /// `LARP_PIPELINE_WAIT_MS`) for a pipeline nothing makes: it ends when
    /// the budget is spent.
    pub(crate) fn budgeted_wait_for_one_never_made(budget: Duration) {
        let frames = budget_frames();
        wait_budgeted(&Pending::new(Vec::new(), None), frames.nth(0), budget);
    }

    /// The frames a test passes to [`wait_budgeted`], held for as long as it
    /// calls it ([`budget_frames`]).
    pub(crate) struct BudgetFrames {
        first: u64,
        _held: std::sync::MutexGuard<'static, u64>,
    }

    impl BudgetFrames {
        /// How many frames each holder is given.
        const EACH: u64 = 16;

        /// The holder's frame `n`: a higher `n` is a newer frame.
        pub(crate) fn nth(&self, n: u64) -> u64 {
            assert!(n < Self::EACH, "frame {n} of the {} a test is given", Self::EACH);
            self.first + n
        }
    }

    /// Frames for one test's calls of [`wait_budgeted`], newer than any given
    /// out before, and the lock on that wait until the result is dropped.
    ///
    /// `wait_budgeted` keeps one budget for the whole process, the newest
    /// frame's: a frame older than one it has seen gets nothing and does not
    /// wait ([`run_with_frame_budget`]). With a fixed frame number in each
    /// test, the one that ran after a test with higher numbers found no
    /// budget and failed its check that the pipeline was waited for (three CI
    /// runs). The lock keeps another test's waits from falling between this
    /// one's, which would take the same budget away.
    pub(crate) fn budget_frames() -> BudgetFrames {
        // Far above the frames a device test's draws are in
        // (`crate::frame::current`), and below `NO_DROPPED_FRAME`.
        static NEXT: Mutex<u64> = Mutex::new(1 << 62);
        // A test that failed holding it leaves the count as it should be.
        let mut next = NEXT.lock().unwrap_or_else(|e| e.into_inner());
        let first = *next;
        assert!(first < NO_DROPPED_FRAME - BudgetFrames::EACH, "out of frames below NO_DROPPED_FRAME");
        *next = first + BudgetFrames::EACH;
        BudgetFrames { first, _held: next }
    }
}

#[cfg(all(test, feature = "diagnostics"))]
mod window_visibility_test;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn culling_chain_bypasses_first_use_wait_budget_only_for_base_pipeline() {
        let base = Arc::new(Pending::new(
            vec![shader_with_cull("compute", "cull", true)],
            None,
        ));
        let mut waited = false;
        let mut budgeted = false;
        run_first_use_wait(&base, || waited = true, || budgeted = true);
        assert!(waited);
        assert!(!budgeted);

        // Exercise the real `Pending::quad_of` relationship: quad-mask variants
        // inherit culling shaders but must keep the normal frame wait budget.
        let quad = Pending::quad_of(&base);
        waited = false;
        budgeted = false;
        run_first_use_wait(&quad, || waited = true, || budgeted = true);
        assert!(!waited);
        assert!(budgeted);

        let ordinary = Pending::new(
            vec![shader_with_cull("compute", "ordinary", false)],
            None,
        );
        waited = false;
        budgeted = false;
        run_first_use_wait(&ordinary, || waited = true, || budgeted = true);
        assert!(!waited);
        assert!(budgeted);
    }

    #[test]
    fn culling_guard_identifies_only_leave_out_hashes_it_ignores() {
        let culling = [shader_with_cull("compute", "0123456789abcdef", true)];
        let matching = vec!["0123456789abcdef".to_owned()];
        assert_eq!(
            ignored_culling_leave_out_hash(&culling, &matching),
            Some("0123456789abcdef")
        );

        let unrelated = [shader_with_cull("compute", "0123456789abcdef", false)];
        assert_eq!(ignored_culling_leave_out_hash(&unrelated, &matching), None);

        let other_hash = vec!["fedcba9876543210".to_owned()];
        assert_eq!(ignored_culling_leave_out_hash(&culling, &other_hash), None);
    }

    #[test]
    fn culling_chain_overrides_leave_out_but_not_amd_crash_workaround() {
        let cull = [shader_with_cull("compute", "0123456789abcdef", true)];
        let hashes = vec!["0123456789abcdef".to_owned()];
        assert_eq!(left_out_from(&cull, &hashes, false), None);
        assert_eq!(
            left_out_from(&cull, &[], true),
            Some(
                "AMD amdxc64 breakable-glass prepass crash workaround (LARP_AMD_GLASS_PREPASS=1 keeps it)",
            )
        );

        let ordinary = [shader_with_cull("compute", "0123456789abcdef", false)];
        assert_eq!(
            left_out_from(&ordinary, &hashes, false),
            Some("named in LARP_LEAVE_OUT")
        );
        assert_eq!(
            left_out_from(&ordinary, &[], true),
            Some(
                "AMD amdxc64 breakable-glass prepass crash workaround (LARP_AMD_GLASS_PREPASS=1 keeps it)",
            )
        );
    }

    /// A cached description gives `key_of_described`'s key at every length
    /// of names and text around the chunk and subtree boundaries, and again
    /// when its kept subtree values are reused.
    #[test]
    fn a_cached_description_keys_as_the_plain_hash_does() {
        let hash = "0123456789abcdef";
        let long = "s".repeat(1100);
        let name_sets: [&[(&str, &str)]; 6] = [
            &[],
            &[("compute", hash)],
            &[("vertex", hash), ("pixel", hash)],
            &[("mesh", hash), ("amplification", hash), ("pixel", hash)],
            // Names that end exactly at, and past, the first chunk.
            &[(&long[..1008], hash)],
            &[(&long, hash)],
        ];
        let lengths = [0, 1, 950, 981, 982, 1001, 1023, 1024, 1025, 2000, 2047, 2048, 2049, 3071, 3072, 4095, 4096, 4097, 5000, 8192, 9001];
        for len in lengths {
            let text: String = (0..len).map(|i| char::from(b'!' + (i * 7 % 90) as u8)).collect();
            let described = Described::new(text.clone());
            // Twice over the sets: the second pass reads the kept values.
            for names in name_sets.iter().chain(&name_sets) {
                let plain = key_of_described(names.iter().copied(), &text);
                assert_eq!(described.key(names.iter().copied()), plain, "text of {len} bytes after {names:?}");
            }
        }
    }

    #[test]
    fn menu_input_requires_the_phase_barrier_and_an_interactive_run() {
        for (hooked, preload) in [(false, false), (false, true), (true, true)] {
            let input = MenuInput(OnceLock::new());
            assert!(!input.blocked(false));
            assert!(input.blocked(true));
            assert!(!input.give_early(hooked, preload));
            assert!(input.blocked(true));
            assert!(input.release());
            assert!(!input.blocked(false));
        }
    }

    #[test]
    fn early_menu_input_keeps_burst_workers_and_the_first_script_epoch() {
        let input = MenuInput(OnceLock::new());
        let warming = true;
        assert!(input.blocked(warming));
        assert!(input.give_early(true, false));
        let first = *input.0.get().unwrap();
        assert!(!input.blocked(warming));
        assert!(!leaves(8, 8, warming));
        assert!(raised_now(warming, true));
        assert!(!input.release());
        assert_eq!(input.0.get(), Some(&first));
        assert!(!input.blocked(false));
        assert!(leaves(8, 8, false));
    }

    #[test]
    fn different_hashes_of_the_same_length_share_only_the_right_subtrees() {
        let text = "s".repeat(4097);
        let described = Described::new(text.clone());
        let first = [("compute", "0123456789abcdef")];
        let second = [("compute", "fedcba9876543210")];

        let first_plain = key_of_described(first.iter().copied(), &text);
        let second_plain = key_of_described(second.iter().copied(), &text);
        assert_ne!(first_plain, second_plain);

        assert_eq!(described.key(first.iter().copied()), first_plain);
        assert_eq!(described.key(second.iter().copied()), second_plain);
        assert_eq!(described.key(first.iter().copied()), first_plain);
    }

    #[test]
    fn a_paused_guard_is_sampled_with_every_retention_setting_off() {
        assert!(commit_sample_wanted(false, false, true));
        assert!(!commit_sample_wanted(false, false, false));
        assert!(commit_sample_wanted(true, false, false));
        assert!(commit_sample_wanted(false, true, false));
    }

    #[test]
    fn the_page_file_query_runs_once_per_interval_however_often_it_is_asked() {
        let cell = Mutex::new(None);
        let reads = std::cell::Cell::new(0u32);
        let read = || {
            reads.set(reads.get() + 1);
            u64::from(reads.get()) << 30
        };
        let start = Instant::now();
        let every = Duration::from_secs(30);
        // 1,000 stride checks inside one interval: one query.
        for k in 0..1000u64 {
            assert_eq!(
                cached(&cell, start + Duration::from_millis(k * 20), every, read),
                1 << 30
            );
        }
        assert_eq!(reads.get(), 1);
        // Due again at the interval: read once more, then kept.
        assert_eq!(cached(&cell, start + every, every, read), 2 << 30);
        assert_eq!(
            cached(&cell, start + every + Duration::from_secs(1), every, read),
            2 << 30
        );
        assert_eq!(reads.get(), 2);
    }

    #[test]
    fn a_full_world_load_stops_reading_the_commit() {
        assert!(world_load_reads_commit(0, 1024));
        assert!(world_load_reads_commit(64, 1024));
        assert!(!world_load_reads_commit(65, 1024));
        assert!(!world_load_reads_commit(1024, 1024));
    }

    #[test]
    fn the_world_load_marks_at_most_its_cap_and_none_when_commit_is_low() {
        for cap in [256, 512, 1024, 2048, 4096] {
            let last = u64::try_from(cap).unwrap() - 1;
            assert!(world_load_may_mark(0, cap, false), "cap {cap}");
            assert!(world_load_may_mark(last, cap, false), "cap {cap}: the last one");
            assert!(!world_load_may_mark(last + 1, cap, false), "cap {cap}: past it");
            assert!(!world_load_may_mark(0, cap, true), "cap {cap}: commit low");
        }
        // A larger cap admits what a smaller one refuses.
        assert!(!world_load_may_mark(256, 256, false));
        assert!(world_load_may_mark(256, 512, false));
        assert!(!world_load_may_mark(1024, 1024, false));
        assert!(world_load_may_mark(1024, 4096, false));
    }

    mod world_admission {
        use super::*;

        // The commit guard, admission count and shader skip list are process-wide.
        fn isolated(check: impl FnOnce()) {
            const CHILD: &str = "LARP_TEST_WORLD_ADMISSION";
            let thread = std::thread::current();
            let name = thread.name().expect("named libtest thread");
            if std::env::var(CHILD).as_deref() == Ok(name) {
                // One existing reservation also keeps the test off the OS sampling stride.
                WORLD_LOAD_MARKED.store(1, Ordering::Relaxed);
                check();
                return;
            }
            let out = std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact", name])
                .env(CHILD, name)
                .env("LARP_SKIP_PIPELINES", "0123456789abcdef")
                .env("LARP_KEEP_DRAWN_PIPELINES", "0")
                .env("LARP_WARM_MANIFEST", "0")
                .output()
                .unwrap();
            let stdout = String::from_utf8_lossy(&out.stdout);
            assert!(
                out.status.success() && stdout.contains("test result: ok. 1 passed;"),
                "{stdout}\n{}", String::from_utf8_lossy(&out.stderr)
            );
        }

        fn making() -> Arc<Pending> {
            let p = pending("vertex", "making");
            p.queue_state.store(MAKING, Ordering::Relaxed);
            p
        }

        #[test]
        fn marking_after_warmup_decided_to_release_keeps_the_pipeline() {
            isolated(|| {
                let p = making();
                assert!(p.needs_blob_only(false));
                queue(&p, true);
                assert!(!p.release_if_unasked(false));
                assert_eq!(p.queue_state.load(Ordering::Relaxed), MAKING);
                assert!(!p.warmed.load(Ordering::Relaxed));
                assert!(p.world.load(Ordering::Relaxed));
            });
        }

        #[test]
        fn two_creations_of_one_pipeline_reserve_one_place() {
            isolated(|| {
                let p = making();
                // A second admission can start as soon as the first admission returns.
                // Neither caller should have to publish the reservation afterwards.
                mark_for_world_load(&p);
                mark_for_world_load(&p);
                assert_eq!(WORLD_LOAD_MARKED.load(Ordering::Relaxed), 2);
                assert!(p.world.load(Ordering::Relaxed));

                let other = making();
                let start = std::sync::Barrier::new(4);
                std::thread::scope(|s| {
                    for _ in 0..4 {
                        s.spawn(|| {
                            start.wait();
                            queue(&other, true);
                        });
                    }
                });
                assert_eq!(WORLD_LOAD_MARKED.load(Ordering::Relaxed), 3);
                assert!(other.world.load(Ordering::Relaxed));
            });
        }

        #[test]
        fn finished_empty_and_skipped_pipelines_take_no_place() {
            isolated(|| {
                let finished = making();
                assert!(finished.made.set(None).is_ok());
                let empty = Arc::new(Pending::new(Vec::new(), None));
                let skipped = pending("pixel", "0123456789abcdef");
                for p in [finished, empty, skipped] {
                    queue(&p, true);
                    assert!(!p.world.load(Ordering::Relaxed), "marked {}", p.key());
                    assert_eq!(WORLD_LOAD_MARKED.load(Ordering::Relaxed), 1);
                }
                queue(&making(), true);
                assert_eq!(WORLD_LOAD_MARKED.load(Ordering::Relaxed), 2);
            });
        }

        #[test]
        fn a_failed_build_returns_its_reservation() {
            isolated(|| {
                for panics in [false, true] {
                    let p = making();
                    queue(&p, true);
                    assert_eq!(WORLD_LOAD_MARKED.load(Ordering::Relaxed), 2);
                    if panics {
                        p.catch_make(|| panic!("simulated build panic"));
                    } else {
                        p.make_with(|| None);
                    }
                    assert!(matches!(p.made.get(), Some(None)));
                    queue(&p, true);
                    assert_eq!(WORLD_LOAD_MARKED.load(Ordering::Relaxed), 1);
                    assert!(!p.world.load(Ordering::Relaxed));
                }
            });
        }

        #[test]
        fn a_commit_release_returns_its_place_and_cannot_bypass_the_guard() {
            isolated(|| {
                let p = making();
                queue(&p, true);
                assert_eq!(WORLD_LOAD_MARKED.load(Ordering::Relaxed), 2);
                DRAWN_COMMIT_LOW.store(true, Ordering::Relaxed);
                assert!(p.release_if_unasked(false));
                assert!(!p.world.load(Ordering::Relaxed));
                queue(&p, true);
                assert_eq!(p.queue_state.load(Ordering::Relaxed), NOT_QUEUED);
                assert_eq!(WORLD_LOAD_MARKED.load(Ordering::Relaxed), 1);
                DRAWN_COMMIT_LOW.store(false, Ordering::Relaxed);
                mark_for_world_load(&p);
                assert!(p.world.load(Ordering::Relaxed));
                assert_eq!(WORLD_LOAD_MARKED.load(Ordering::Relaxed), 2);
            });
        }

        #[test]
        fn world_load_places_taken_at_once_never_pass_the_cap() {
            isolated(|| {
                for places in [1, 3, 7] {
                    WORLD_LOAD_MARKED.store(1, Ordering::Relaxed);
                    WORLD_LOAD_CAP.store(1 + places, Ordering::Relaxed);
                    let pipelines: [_; 8] = std::array::from_fn(|_| making());
                    let start = std::sync::Barrier::new(pipelines.len());
                    std::thread::scope(|s| {
                        for p in &pipelines {
                            s.spawn(|| {
                                start.wait();
                                queue(p, true);
                            });
                        }
                    });
                    assert_eq!(pipelines.iter().filter(|p| p.world.load(Ordering::Relaxed)).count(), places);
                    assert_eq!(WORLD_LOAD_MARKED.load(Ordering::Relaxed), 1 + places as u64);
                }
            });
        }
    }

    #[test]
    fn world_load_cap_scales_with_commit_headroom() {
        const GIB: u64 = 1 << 30;
        let full_ram = Some(crate::host::PhysicalMemory {
            total_bytes: 64 * GIB,
            available_bytes: 32 * GIB,
        });
        assert_eq!(world_load_cap(None, full_ram), 256, "unread commit: the floor");
        assert_eq!(world_load_cap(Some(0), full_ram), 256);
        assert_eq!(world_load_cap(Some(8 * GIB - 1), full_ram), 256);
        assert_eq!(world_load_cap(Some(8 * GIB), full_ram), 512);
        assert_eq!(world_load_cap(Some(16 * GIB - 1), full_ram), 512);
        assert_eq!(world_load_cap(Some(16 * GIB), full_ram), 1024);
        assert_eq!(world_load_cap(Some(32 * GIB - 1), full_ram), 1024);
        assert_eq!(world_load_cap(Some(32 * GIB), full_ram), 2048);
        assert_eq!(world_load_cap(Some(48 * GIB - 1), full_ram), 2048);
        assert_eq!(world_load_cap(Some(48 * GIB), full_ram), 4096);
        assert_eq!(world_load_cap(Some(u64::MAX), full_ram), 4096);
    }

    #[test]
    fn world_load_cap_guards_high_tiers_by_physical_ram() {
        const GIB: u64 = 1 << 30;
        let ram = |total, avail| {
            Some(crate::host::PhysicalMemory {
                total_bytes: total,
                available_bytes: avail,
            })
        };
        // Low physical RAM + large pagefile cannot unlock 2048 or 4096.
        assert_eq!(world_load_cap(Some(64 * GIB), ram(16 * GIB, 12 * GIB)), 1024);
        assert_eq!(world_load_cap(Some(64 * GIB), ram(24 * GIB, 18 * GIB)), 1024);
        assert_eq!(world_load_cap(Some(64 * GIB), ram(31 * GIB, 20 * GIB)), 2048);

        // High-RAM host under available or total physical RAM pressure steps down.
        assert_eq!(world_load_cap(Some(64 * GIB), ram(61 * GIB, 16 * GIB - 1)), 2048);
        assert_eq!(world_load_cap(Some(64 * GIB), ram(61 * GIB, 12 * GIB - 1)), 1024);
        assert_eq!(world_load_cap(Some(64 * GIB), ram(46 * GIB - 1, 20 * GIB)), 2048);
        assert_eq!(world_load_cap(Some(32 * GIB), ram(30 * GIB - 1, 16 * GIB)), 1024);

        // Exact inclusive physical RAM boundaries for 2048 and 4096, plus 64 GiB usable.
        assert_eq!(world_load_cap(Some(32 * GIB), ram(30 * GIB, 12 * GIB)), 2048);
        assert_eq!(world_load_cap(Some(48 * GIB), ram(46 * GIB, 16 * GIB)), 4096);
        assert_eq!(world_load_cap(Some(48 * GIB), ram(61 * GIB, 18 * GIB)), 4096);

        // Unreadable physical RAM locks tiers > 1024 while keeping <= 1024 tiers.
        assert_eq!(world_load_cap(Some(64 * GIB), None), 1024);
        assert_eq!(world_load_cap(Some(16 * GIB), None), 1024);
        assert_eq!(world_load_cap(Some(8 * GIB), None), 512);
        assert_eq!(world_load_cap(Some(8 * GIB - 1), None), 256);

        // Unreadable commit headroom stays at floor even on a 64 GiB workstation.
        assert_eq!(world_load_cap(None, ram(64 * GIB, 48 * GIB)), 256);
    }

    #[test]
    fn physical_memory_bytes_reports_sane_host_totals() {
        let mem = crate::host::physical_memory()
            .expect("GlobalMemoryStatusEx should report physical RAM");
        assert!(mem.total_bytes > 0);
        assert!(mem.available_bytes <= mem.total_bytes);
        assert_eq!(total_ram_gib(), Some(mem.total_bytes >> 30));
        assert!(crate::host::available_physical_ram().is_some());
    }

    #[test]
    fn since_report_gives_the_in_play_split_of_its_stretch_only() {
        use super::super::blobs::InPlay;
        let reading = |blob: (u64, u64), compiled: (u64, u64)| {
            // As `in_play_counts` gives them: whole microseconds / 1000.
            let one = |(n, us): (u64, u64)| InPlay { n, total_ms: us as f64 / 1e3, longest_ms: 0.0 };
            InPlaySplit::of((one(blob), one(compiled)))
        };
        let start = InPlaySplit::default();
        // First stretch: 3 from their blob in 4,501 us, 2 compiled in 1.25 s.
        let first = reading((3, 4_501), (2, 1_250_003));
        assert_eq!(
            first.since(start),
            InPlaySplit { from_blob: 3, from_blob_us: 4_501, compiled: 2, compiled_us: 1_250_003 }
        );
        // Second stretch: one more of each; only those are its own.
        let second = reading((4, 5_000), (3, 1_900_003));
        assert_eq!(
            second.since(first),
            InPlaySplit { from_blob: 1, from_blob_us: 499, compiled: 1, compiled_us: 650_000 }
        );
        // A stretch with none is all zero, and an older reading never wraps.
        assert_eq!(second.since(second), InPlaySplit::default());
        assert_eq!(first.since(second), InPlaySplit::default());
        // Microseconds survive the millisecond reading exactly, past an hour.
        let long = reading((0, 0), (1, 3_600_000_001));
        assert_eq!(long.compiled_us, 3_600_000_001);
    }

    #[test]
    fn warm_kind_separates_reuse_from_a_cold_rebuild() {
        // Nothing compiled and nothing loaded: either a cold rebuild with
        // nothing done yet, or a fully manifest-warm start.
        assert_eq!(warm_kind(0, 0, 0), WarmKind::ColdRebuild);
        assert_eq!(warm_kind(0, 88_000, 0), WarmKind::ManifestSkip);
        assert_eq!(warm_kind(0, 1, 0), WarmKind::ManifestSkip);
        assert_eq!(warm_kind(5, 88_000, 0), WarmKind::WarmReuse);
        assert_eq!(warm_kind(0, 0, 88_000), WarmKind::ColdRebuild);
        assert_eq!(warm_kind(0, 2, 88_000), WarmKind::ColdRebuild);
        // A quarter of all completed pipelines (loaded + compiled) is warm;
        // one in five is not, even though it is one load per four compiles.
        assert_eq!(warm_kind(1, 0, 3), WarmKind::WarmReuse);
        assert_eq!(warm_kind(1, 0, 4), WarmKind::ColdRebuild);
        assert_eq!(warm_kind(1, 0, 5), WarmKind::ColdRebuild);
        assert_eq!(warm_kind(88_000, 0, 0), WarmKind::WarmReuse);
        assert_eq!(warm_kind(88_000, 0, 4_000), WarmKind::WarmReuse);
        assert_eq!(warm_kind(u64::MAX, 0, 0), WarmKind::WarmReuse);
        assert_eq!(warm_kind(u64::MAX, u64::MAX, u64::MAX), WarmKind::WarmReuse);
    }

    #[test]
    fn warm_report_keeps_loads_separate_from_skipped_entries() {
        // Successful blob loads with few compiles are warm reuse.
        let warm = WarmReport::new(880, 1, 20);
        assert_eq!((warm.loaded, warm.skipped, warm.compiled), (880, 1, 20));
        assert_eq!(warm.kind, WarmKind::WarmReuse);
        assert_eq!(
            warm.message(),
            "pipelines: warm start reusing 880 blobs, 20 made without (warm reuse); 1 already on disk and skipped"
        );

        // Many entries on disk, nothing made and nothing loaded: the best
        // possible warm start, not the cold rebuild this line exists to flag.
        let skipped_only = WarmReport::new(0, 88_000, 0);
        assert_eq!(skipped_only.kind, WarmKind::ManifestSkip);
        assert_eq!(
            skipped_only.message(),
            "pipelines: warm start reusing 0 blobs, 0 made without (manifest skip); 88000 already on disk and skipped"
        );

        // No loads and many compiles is a cold rebuild.
        let cold = WarmReport::new(0, 2, 88_000);
        assert_eq!((cold.loaded, cold.skipped, cold.compiled), (0, 2, 88_000));
        assert_eq!(cold.kind, WarmKind::ColdRebuild);
        assert_eq!(
            cold.message(),
            "pipelines: warm start reusing 0 blobs, 88000 made without (cold rebuild); 2 already on disk and skipped"
        );
    }

    #[test]
    fn warm_start_waits_for_the_listed_scan_before_any_verdict() {
        // `made` can be nonzero before `listed()` publishes its queue, and
        // the 30 s due branch must not classify those partial counters.
        assert!(!should_say_warm_start(true, 10, false, true, false, false));
        assert!(!should_say_warm_start(true, 10, false, false, true, false));
        // Once the list is published, the first drain or the 30 s tick says it.
        assert!(should_say_warm_start(true, 10, true, true, false, false));
        assert!(should_say_warm_start(true, 10, true, false, true, false));
        // Only once at the first drain, and never without work or the hold.
        assert!(!should_say_warm_start(true, 10, true, false, true, true));
        assert!(!should_say_warm_start(true, 10, true, false, false, false));
        assert!(!should_say_warm_start(false, 10, true, true, false, false));
        assert!(!should_say_warm_start(true, 0, true, true, true, false));
    }

    #[test]
    fn a_warmed_pipeline_is_queued_again_only_for_the_world_load() {
        assert!(!queue_skips_warmed(false, false));
        assert!(!queue_skips_warmed(false, true));
        assert!(queue_skips_warmed(true, false));
        assert!(!queue_skips_warmed(true, true));
    }

    #[test]
    fn world_load_window_needs_the_detour_and_closes() {
        let ended = 10_000;
        // Open: detour placed, hold over, phases not built, within the window.
        assert!(in_world_load(true, false, false, ended, ended + 5_000));
        // No detour (no hook for this build, or not placed): never opens.
        assert!(!in_world_load(false, false, false, ended, ended + 5_000));
        // Still at the menu's hold, or the hold never ended.
        assert!(!in_world_load(true, true, false, ended, ended + 5_000));
        assert!(!in_world_load(true, false, false, 0, 5_000));
        // The render phases are built: closed.
        assert!(!in_world_load(true, false, true, ended, ended + 5_000));
        // Past the time limit: closed.
        assert!(in_world_load(true, false, false, ended, ended + WORLD_LOAD_WINDOW_MS - 1));
        assert!(!in_world_load(true, false, false, ended, ended + WORLD_LOAD_WINDOW_MS));
    }

    #[test]
    fn asked_workers_names_the_modes_and_clamps_a_number() {
        assert_eq!(asked_workers(Some("low"), 16), Some(4));
        assert_eq!(asked_workers(Some(" LOW "), 16), Some(4));
        assert_eq!(asked_workers(Some("medium"), 16), Some(8));
        assert_eq!(asked_workers(Some("med"), 16), Some(8));
        assert_eq!(asked_workers(Some("high"), 16), Some(12));
        assert_eq!(asked_workers(Some("max"), 16), Some(16));
        assert_eq!(asked_workers(Some("full"), 16), Some(16));
        assert_eq!(asked_workers(Some("3"), 16), Some(3));
        assert_eq!(asked_workers(Some("0"), 16), Some(1));
        assert_eq!(asked_workers(Some("99"), 16), Some(32));
        assert_eq!(asked_workers(Some("default"), 16), None);
        assert_eq!(asked_workers(Some("garbage"), 16), None);
        assert_eq!(asked_workers(None, 16), None);
    }

    #[test]
    fn the_environment_wins_over_the_settings_file_asked_workers() {
        assert_eq!(resolve_asked_workers(Some("low"), Some("max"), 16), Some(4));
        assert_eq!(resolve_asked_workers(Some("garbage"), Some("low"), 16), Some(4));
        assert_eq!(resolve_asked_workers(None, Some("3"), 16), Some(3));
        assert_eq!(resolve_asked_workers(None, None, 16), None);
    }

    #[test]
    fn keep_world_load_is_on_unless_zero() {
        assert!(parse_keep_world_load(None));
        assert!(!parse_keep_world_load(Some(false)));
        assert!(parse_keep_world_load(Some(true)));
        // Through the switch reading: unset or blanked is on, an off word off.
        let read = |v: Option<&str>| {
            parse_keep_world_load(larp_core::switch::asked_in(
                "LARP_KEEP_WORLD_LOAD",
                v.map(std::ffi::OsStr::new),
            ))
        };
        assert!(read(None));
        assert!(read(Some("")));
        assert!(read(Some("1")));
        for off in ["0", "off", "false"] {
            assert!(!read(Some(off)), "{off}");
        }
    }

    #[test]
    fn commit_headroom_saturates_at_zero() {
        let commit = SystemCommit {
            used: 60 << 30,
            limit: 64 << 30,
            ceiling: 64 << 30,
        };
        assert_eq!(commit.headroom(), 4 << 30);
        let over_limit = SystemCommit { used: 65 << 30, ..commit };
        assert_eq!(over_limit.headroom(), 0);
    }

    #[test]
    fn headroom_counts_what_the_page_file_can_still_grow() {
        use larp_core::commit::{PAGE_FILE_DRIVE_RESERVE, PageFile, usable_growth};
        const GIB: u64 = 1 << 30;
        // #2446: 32 GB RAM, page file 8 GB now of 24 GB at most, 37.4 of 40.1 GB committed.
        let pf = PageFile {
            drive: Some(b'C'),
            size: 8 * GIB,
            most: 24 * GIB,
        };
        let growable = usable_growth(&[pf], |_| Some(500 * GIB), PAGE_FILE_DRIVE_RESERVE);
        assert_eq!(growable, 16 * GIB);
        let commit = SystemCommit {
            used: 37_387 << 20,
            limit: 40_084 << 20,
            ceiling: (40_084 << 20) + growable,
        };
        assert!(commit.headroom() > 18 * GIB);
        assert!(!drawn_commit_headroom_low(commit.headroom()));
        assert_eq!(commit.growable(), 16 * GIB);
        // A healthy drive with 25 GiB free still counts the full 16 GiB growth
        // (25 - 2 = 23 GiB available past the 2 GiB reserve).
        assert_eq!(usable_growth(&[pf], |_| Some(25 * GIB), PAGE_FILE_DRIVE_RESERVE), 16 * GIB);
        // The same file on a nearly full drive with 5 GiB free: 3 GiB counted
        // past the 2 GiB reserve, not 16, so the guard pauses once more than
        // 39,060 MiB is committed (43,156 - 4,096) instead of 52,372.
        let nearly_full = usable_growth(&[pf], |_| Some(5 * GIB), PAGE_FILE_DRIVE_RESERVE);
        assert_eq!(nearly_full, 3 * GIB);
        let commit = SystemCommit {
            ceiling: (40_084 << 20) + nearly_full,
            ..commit
        };
        assert_eq!(commit.headroom(), ((40_084 - 37_387) << 20) + 3 * GIB);
        assert!(!drawn_commit_headroom_low(commit.headroom()));
        let tighter = SystemCommit {
            used: 41_000 << 20,
            ..commit
        };
        assert!(drawn_commit_headroom_low(tighter.headroom()));
    }

    #[test]
    fn a_page_file_grown_after_the_reading_is_not_counted_twice() {
        const GIB: u64 = 1 << 30;
        // Read: limit 40 GiB, the page file can grow 16 GiB more.
        let ceiling = 40 * GIB + 16 * GIB;
        // Windows then grows the file by 4 GiB: a fresh limit of 44 GiB,
        // 50 GiB in use. The kept ceiling still holds: 6 GiB left, not 10.
        let grown = SystemCommit {
            used: 50 * GIB,
            limit: 44 * GIB,
            ceiling,
        };
        assert_eq!(grown.headroom(), 6 * GIB);
        assert_eq!(grown.growable(), 12 * GIB);
        // A limit past the kept ceiling (a page file made larger since)
        // counts as it is.
        let raised = SystemCommit {
            used: 50 * GIB,
            limit: 60 * GIB,
            ceiling,
        };
        assert_eq!(raised.headroom(), 10 * GIB);
        assert_eq!(raised.growable(), 0);
    }

    #[test]
    fn only_disk_warmed_unasked_pipelines_become_eligible_for_recreation() {
        let base = Arc::new(Pending::new(Vec::new(), None));
        let quad = Pending::quad_of(&base);
        for pipeline in [&*base, &quad] {
            pipeline.queue_state.store(MAKING, Ordering::Relaxed);
            assert!(!pipeline.release_if_unasked(true));
            assert!(!pipeline.warmed.load(Ordering::Relaxed));
            assert_eq!(pipeline.queue_state.load(Ordering::Relaxed), MAKING);

            pipeline.asked.store(0, Ordering::Relaxed);
            assert!(!pipeline.release_if_unasked(false));
            assert_eq!(pipeline.queue_state.load(Ordering::Relaxed), MAKING);

            pipeline.asked.store(u64::MAX, Ordering::Relaxed);
            assert!(pipeline.release_if_unasked(false));
            assert!(pipeline.warmed.load(Ordering::Relaxed));
            assert_eq!(pipeline.queue_state.load(Ordering::Relaxed), NOT_QUEUED);
        }
    }

    #[test]
    fn reset_after_cached_creation_wakes_a_waiter_without_retrying() {
        use windows::Win32::Graphics::Dxgi::DXGI_ERROR_DEVICE_RESET;

        let p = pending("compute", "reset");
        let (ready, waiting) = std::sync::mpsc::channel();
        std::thread::scope(|scope| {
            let pipeline = &p;
            let waiter = scope.spawn(move || {
                let (lock, done) = &DONE;
                let held = lock.lock().unwrap_or_else(|e| e.into_inner());
                ready.send(()).unwrap();
                let (_held, timeout) = done
                    .wait_timeout_while(held, Duration::from_secs(5), |_| pipeline.made.get().is_none())
                    .unwrap_or_else(|e| e.into_inner());
                assert!(!timeout.timed_out());
                assert!(matches!(pipeline.made.get(), Some(None)));
            });
            waiting.recv().unwrap();
            // The waiter has released the mutex inside wait_timeout_while.
            drop(DONE.0.lock().unwrap_or_else(|e| e.into_inner()));
            p.make_with(|| {
                let error = super::super::blobs::tests::reset_after_cached_creation().unwrap_err();
                assert_eq!(error.code(), DXGI_ERROR_DEVICE_RESET);
                // HostPipeline::new reports a failed creation to Pending as None.
                None
            });
            waiter.join().unwrap();
        });
    }

    #[test]
    fn a_panicked_make_wakes_a_waiter_and_the_worker_processes_the_next_job() {
        let p = pending("compute", "panicked");
        let next = pending("compute", "next");
        let next_made = Arc::new(AtomicBool::new(false));
        let (waiting_tx, waiting_rx) = std::sync::mpsc::channel();
        let waiter = {
            let p = p.clone();
            std::thread::spawn(move || {
                let (lock, done) = &DONE;
                let held = lock.lock().unwrap_or_else(|e| e.into_inner());
                waiting_tx.send(()).unwrap();
                let held = done
                    .wait_while(held, |_| p.made.get().is_none())
                    .unwrap_or_else(|e| e.into_inner());
                drop(held);
                p.made.get().is_some()
            })
        };
        waiting_rx.recv().unwrap();
        let worker = {
            let p = p.clone();
            let next = next.clone();
            let next_made = next_made.clone();
            std::thread::spawn(move || {
                p.catch_make(|| std::panic::resume_unwind(Box::new("simulated pipeline panic")));
                next.catch_make(|| next_made.store(true, Ordering::Relaxed));
            })
        };
        assert!(waiter.join().unwrap(), "panic result was not published to the waiter");
        worker.join().unwrap();
        assert!(matches!(p.made.get(), Some(None)));
        assert!(next_made.load(Ordering::Relaxed), "worker did not process its next job");
    }

    #[test]
    fn preload_runs_only_when_asked_for() {
        assert!(!preload_asked(None));
        // `set LARP_PRELOAD=0 && larp ...` in cmd keeps the space before `&&`.
        for off in ["0", "0 ", " 0", "", " ", "off", "OFF", "false", "no"] {
            assert!(!preload_asked(Some(off)), "{off:?}");
        }
        for on in ["1", " 1 ", "on", "True", "yes"] {
            assert!(preload_asked(Some(on)), "{on:?}");
        }
    }

    #[test]
    fn flush_limit_reads_a_padded_number() {
        assert_eq!(flush_limit_s(None), PRELOAD_FLUSH_S);
        assert_eq!(flush_limit_s(Some("30")), 30);
        assert_eq!(flush_limit_s(Some("30 ")), 30);
        assert_eq!(flush_limit_s(Some("soon")), PRELOAD_FLUSH_S);
    }

    #[test]
    fn progress_distinguishes_cache_skips_from_new_creations() {
        use larp_core::i18n::{display_width, text};
        let warm = CacheCounts { loaded: 2000, skipped: 80000, new: 0 };
        for counts in [
            CacheCounts::default(),
            CacheCounts { skipped: 100, ..Default::default() },
            warm,
            CacheCounts { loaded: 100, skipped: 1900, new: 58000 },
        ] {
            let filled = progress_filled(51000, 82000, 0, 0, NVIDIA_REFERENCE_WEIGHT, false);
            let panel = progress_panel(51000, 82000, counts, filled);
            assert_eq!(panel.rows[0].spans[0].text, text("overlay.preparing_pipelines"));
            assert_eq!(panel.rows[0].spans[1].text, "51000 / 82000");
            let detail = &panel.rows[1].spans[0].text;
            assert!(detail.contains(&format!("{} {}", text("overlay.pipelines_loaded"), counts.loaded)));
            assert!(detail.contains(&format!("{} {}", text("overlay.pipelines_skipped"), counts.skipped)));
            assert!(detail.ends_with(&format!("{} {}", text("overlay.pipelines_new"), counts.new)));
            assert!(display_width(detail) <= usize::from(panel.columns));
        }
        assert_eq!(warm.since(warm), CacheCounts::default());
        let next = CacheCounts { new: 3, ..warm };
        assert_eq!(next.since(warm), CacheCounts { new: 3, ..Default::default() });
    }

    #[test]
    fn parse_wait_budget_handles_opt_in_values() {
        assert_eq!(parse_wait_budget(None), None);
        assert_eq!(parse_wait_budget(Some("")), None);
        assert_eq!(parse_wait_budget(Some("0")), None);
        assert_eq!(parse_wait_budget(Some(" 0 ")), None);
        assert_eq!(parse_wait_budget(Some("-5")), None);
        assert_eq!(parse_wait_budget(Some("invalid")), None);
        assert_eq!(parse_wait_budget(Some("8")), Some(Duration::from_millis(8)));
        assert_eq!(parse_wait_budget(Some(" 12 ")), Some(Duration::from_millis(12)));
    }

    #[test]
    fn parse_quad_prewarm_is_on_only_for_one() {
        assert!(!parse_quad_prewarm(None));
        assert!(!parse_quad_prewarm(Some("")));
        assert!(!parse_quad_prewarm(Some("0")));
        assert!(!parse_quad_prewarm(Some("true")));
        assert!(!parse_quad_prewarm(Some("11")));
        assert!(parse_quad_prewarm(Some("1")));
        assert!(parse_quad_prewarm(Some(" 1 ")));
    }

    #[test]
    fn parse_quad_variant_wait_is_on_only_for_trimmed_one() {
        assert!(!parse_quad_variant_wait(None));
        assert!(!parse_quad_variant_wait(Some("")));
        assert!(!parse_quad_variant_wait(Some("0")));
        assert!(!parse_quad_variant_wait(Some("0 ")));
        assert!(!parse_quad_variant_wait(Some("true")));
        assert!(!parse_quad_variant_wait(Some("11")));
        assert!(parse_quad_variant_wait(Some("1")));
        // The trailing space cmd keeps after `set LARP_QUAD_VARIANT_WAIT=1 && ...`.
        assert!(parse_quad_variant_wait(Some("1 ")));
        assert!(parse_quad_variant_wait(Some(" 1 ")));
    }

    #[test]
    fn default_workers_are_capped_by_memory_and_never_exceed_the_processors_share() {
        // 12 threads: 9 by the processors, 8 with 32 GiB (reported as 31).
        assert_eq!(default_workers_for(12, Some(31)), 9);
        assert_eq!(default_workers_for(12, Some(32)), 9);
        assert_eq!(default_workers_for(24, Some(31)), 12);
        assert_eq!(default_workers_for(12, Some(15)), 4);
        assert_eq!(default_workers_for(12, Some(23)), 6);
        assert_eq!(default_workers_for(12, Some(63)), 9);
        assert_eq!(default_workers_for(12, None), 8);
        // A large PC keeps what it had without the cap.
        assert_eq!(default_workers_for(32, Some(63)), 16);
        assert_eq!(default_workers_for(32, Some(127)), 24);
        assert_eq!(default_workers_for(64, Some(255)), 24);
        // Never fewer than 2, and memory never raises the count.
        assert_eq!(default_workers_for(1, Some(7)), 2);
        assert_eq!(default_workers_for(4, Some(127)), 3);
    }

    fn pending(stage: &'static str, name: &str) -> Arc<Pending> {
        let shader = Arc::new(Shader {
            stage,
            hash: name.to_owned(),
            cull: false,
            blake3: [0; 32],
            container: Default::default(),
            translated: OnceLock::new(),
            quad: OnceLock::new(),
            rules_digest: OnceLock::new(),
            replace_identity: OnceLock::new(),
            unreplaced: OnceLock::new(),
            unreplaced_quad: OnceLock::new(),
        });
        Arc::new(Pending::new(vec![shader], None))
    }

    fn drained(queue: &mut Queue) -> Vec<String> {
        std::iter::from_fn(|| queue.pop(0)).map(|p| p.shaders[0].hash.clone()).collect()
    }

    #[test]
    fn queue_makes_asked_first_then_compute_then_graphics() {
        let mut queue = Queue::new();
        let [v1, c1, v2, c2] =
            [pending("vertex", "v1"), pending("compute", "c1"), pending("vertex", "v2"), pending("compute", "c2")];
        for p in [&v1, &c1, &v2, &c2] {
            assert_eq!(queue.push(p, QUEUED), Some(true));
        }
        // Queued again changes nothing; asked for, it goes ahead of all.
        assert_eq!(queue.push(&v1, QUEUED), None);
        assert_eq!(queue.push(&v2, REQUESTED), Some(false));
        assert_eq!(drained(&mut queue), ["v2", "c1", "c2", "v1"]);
        assert_eq!(v1.queue_state.load(Ordering::Relaxed), MAKING);
    }

    fn shader(stage: &'static str, name: &str) -> Arc<Shader> {
        shader_with_cull(stage, name, false)
    }

    fn shader_with_cull(stage: &'static str, name: &str, cull: bool) -> Arc<Shader> {
        Arc::new(Shader {
            stage,
            hash: name.to_owned(),
            cull,
            blake3: [0; 32],
            container: Default::default(),
            translated: OnceLock::new(),
            quad: OnceLock::new(),
            rules_digest: OnceLock::new(),
            replace_identity: OnceLock::new(),
            unreplaced: OnceLock::new(),
            unreplaced_quad: OnceLock::new(),
        })
    }

    /// What worker `worker` pops, by its shaders' names.
    fn took(queue: &mut Queue, worker: usize) -> String {
        let p = queue.pop(worker).expect("a pipeline queued");
        p.shaders.iter().map(|s| s.hash.as_str()).collect::<Vec<_>>().join("+")
    }

    #[test]
    fn graphics_lane_passes_over_a_shader_another_worker_compiles_first() {
        let [m1, m2, m3, m4] = ["m1", "m2", "m3", "m4"].map(|n| shader("mesh", n));
        let [pa, pb, pc, pd, pe, pf, pg] = ["pa", "pb", "pc", "pd", "pe", "pf", "pg"].map(|n| shader("pixel", n));
        let of = |m: &Arc<Shader>, p: &Arc<Shader>| Arc::new(Pending::new(vec![m.clone(), p.clone()], None));
        let mut queue = Queue::new();
        let [a1, a2, b1, c1] = [of(&m1, &pa), of(&m1, &pb), of(&m2, &pc), of(&m3, &pd)];
        for p in [&a1, &a2, &b1, &c1] {
            queue.push(p, QUEUED);
        }
        assert_eq!(took(&mut queue, 0), "m1+pa");
        // m1 is being compiled by worker 0: a2 waits, not compiled twice.
        assert_eq!(took(&mut queue, 1), "m2+pc");
        // One asked for by a draw goes first all the same.
        let asked = of(&m1, &pe);
        queue.push(&asked, REQUESTED);
        assert_eq!(took(&mut queue, 2), "m1+pe");
        // Worker 0 made a1: m1 is compiled, a2 is next again, in order.
        assert_eq!(took(&mut queue, 0), "m1+pb");
        assert_eq!(took(&mut queue, 1), "m3+pd");
        // With none to pass to, the front one is made anyway.
        let [e1, e2] = [of(&m4, &pf), of(&m4, &pg)];
        queue.push(&e1, QUEUED);
        queue.push(&e2, QUEUED);
        assert_eq!(took(&mut queue, 0), "m4+pf");
        assert_eq!(took(&mut queue, 1), "m4+pg");
        assert!(queue.pop(2).is_none());
        // A quad mask variant shares its base's mesh program, not its pixel one.
        let quad = Pending::quad_of(&a1);
        let [base, variant] = [a1.stage_keys().collect::<Vec<_>>(), quad.stage_keys().collect::<Vec<_>>()];
        assert_eq!(base[0], variant[0]);
        assert_ne!(base[1], variant[1]);
    }

    #[test]
    fn the_first_pipeline_with_a_shader_carries_its_compile() {
        let [m1, m2] = ["m1", "m2"].map(|n| shader("mesh", n));
        let [pa, pb] = ["pa", "pb"].map(|n| shader("pixel", n));
        let of = |m: &Arc<Shader>, p: &Arc<Shader>| Arc::new(Pending::new(vec![m.clone(), p.clone()], None));
        let mut queue = Queue::new();
        let [a, b, c, d] = [of(&m1, &pa), of(&m1, &pa), of(&m1, &pb), of(&m2, &pb)];
        for p in [&a, &b, &c, &d] {
            assert_eq!(queue.push(p, QUEUED), Some(true));
        }
        let new_shaders = [&a, &b, &c, &d].map(|p| p.new_shaders.load(Ordering::Relaxed));
        assert_eq!(new_shaders, [2, 0, 1, 1]);
        // Asked for later, a queued one is counted once.
        assert_eq!(queue.push(&b, REQUESTED), Some(false));
        assert_eq!(b.new_shaders.load(Ordering::Relaxed), 0);
        // Another pipeline of shaders the driver has seen brings none.
        let other = of(&m2, &pb);
        assert_eq!(queue.push(&other, QUEUED), Some(true));
        assert_eq!(other.new_shaders.load(Ordering::Relaxed), 0);
        // Released and asked for again before its worker counted it made,
        // `a` keeps its two: its shaders are known now.
        a.queue_state.store(NOT_QUEUED, Ordering::Relaxed);
        assert_eq!(queue.push(&a, REQUESTED), Some(true));
        assert_eq!(a.new_shaders.load(Ordering::Relaxed), 2);
    }

    #[test]
    fn the_bar_follows_the_compiles_not_the_count() {
        // An empty cache as in #4508: 2,000 pipelines bring 8,000 new shaders
        // and 58,000 variants reuse them. With those 2,000 made the count is
        // at 3 %; the work, and the bar, are nearly done.
        let (made, of, shaders) = (2_000, 60_000, 8_000);
        let w = NVIDIA_REFERENCE_WEIGHT;
        let count = u32::try_from(made * u64::from(u16::MAX) / of).unwrap();
        assert!(count < u32::from(u16::MAX) / 20);
        let filled = progress_filled(made, of, shaders, shaders, w, false);
        assert!(filled > u16::MAX / 10 * 9, "{filled}");
        // Half of the new shaders made: the bar near half, the count at 1.7 %.
        let half = progress_filled(1_000, of, shaders / 2, shaders, w, false);
        assert!((u16::MAX / 10 * 4..u16::MAX / 10 * 5).contains(&half), "{half}");
        // From the blobs on disk every pipeline costs alike: the count. So
        // with a new shader measured to cost nothing more.
        assert_eq!(progress_filled(made, of, shaders, shaders, w, true), count as u16);
        assert_eq!(progress_filled(made, of, shaders, shaders, 0, false), count as u16);
        // Done, or nothing to make, is full; never past full.
        assert_eq!(progress_filled(of, of, shaders, shaders, w, false), u16::MAX);
        assert_eq!(progress_filled(0, 0, 0, 0, w, false), u16::MAX);
        assert_eq!(progress_filled(5, 4, 9, 8, w, false), u16::MAX);
    }

    #[test]
    fn progress_uses_count_only_until_local_weight_is_measured() {
        assert_eq!(progress_shader_weight(None), 0);
        assert_eq!(
            progress_shader_weight(Some(NVIDIA_REFERENCE_WEIGHT)),
            NVIDIA_REFERENCE_WEIGHT
        );
    }

    #[test]
    fn make_times_record_elapsed_samples_from_title_thread() {
        let times = MakeTimesNow::default();
        times.add_elapsed(2, Duration::from_millis(5));
        times.add_elapsed(0, Duration::from_millis(1));

        let measured = times.read();
        assert_eq!(measured.first, 1);
        assert_eq!(measured.first_ns, 5_000_000);
        assert_eq!(measured.first_shaders, 2);
        assert_eq!(measured.plain, 1);
        assert_eq!(measured.plain_ns, 1_000_000);
    }

    #[test]
    fn a_new_shader_weighs_what_pipeline_makes_measured() {
        let ms = 1_000_000;
        // The figures in `Queue::pop_graphics` (NVIDIA): 37 ms for a pipeline
        // whose shaders are compiled, 5.0 s for one that brings a new mesh and
        // pixel shader: (5,000 - 37) / 2 / 37 = 67.07.
        let nvidia = MakeTimes { plain: 100, plain_ns: 100 * 37 * ms, first: 20, first_ns: 20 * 5_000 * ms, first_shaders: 40 };
        assert_eq!(nvidia.shader_weight(), Some(67));
        // A driver that compiles a shader in 10 ms, with the same 37 ms for
        // the rest: (37 + 2 * 10 - 37) / 2 / 37 = 0.27, so 0.
        let quick = MakeTimes { first_ns: 20 * (37 + 20) * ms, ..nvidia };
        assert_eq!(quick.shader_weight(), Some(0));
        // One that takes 1 s a shader: (37 + 2,000 - 37) / 2 / 37 = 27.03.
        let slower = MakeTimes { first_ns: 20 * (37 + 2_000) * ms, ..nvidia };
        assert_eq!(slower.shader_weight(), Some(27));
        // Made from blobs: both groups alike, nothing more for a shader.
        let blobs = MakeTimes { first_ns: 20 * 37 * ms, ..nvidia };
        assert_eq!(blobs.shader_weight(), Some(0));
        // Too few made in either group to say yet.
        assert_eq!(MakeTimes { plain: MEASURED_FROM_PLAIN - 1, ..nvidia }.shader_weight(), None);
        assert_eq!(MakeTimes { first: MEASURED_FROM_FIRST - 1, ..nvidia }.shader_weight(), None);
        assert_eq!(MakeTimes::default().shader_weight(), None);
        // Pipelines that took no measurable time do not divide by zero.
        let instant = MakeTimes { plain_ns: 0, first_ns: 0, ..nvidia };
        assert_eq!(instant.shader_weight(), Some(0));
    }

    #[test]
    fn queue_passes_over_one_a_title_thread_claimed() {
        let mut queue = Queue::new();
        let [a, b] = [pending("compute", "a"), pending("compute", "b")];
        queue.push(&a, QUEUED);
        queue.push(&b, QUEUED);
        a.queue_state.store(MAKING, Ordering::Relaxed);
        assert_eq!(drained(&mut queue), ["b"]);
    }

    /// A queue limited to `total` compiles at once, as [`workers`] limits it.
    fn limited(total: usize) -> Mutex<Queue> {
        let mut queue = Queue::new();
        queue.permits.limit(PermitLimits::for_total(total), total);
        Mutex::new(queue)
    }

    /// What worker `worker` pops from `queue`, by its shader's name, under
    /// a lock that is released before any permit is dropped.
    fn popped(queue: &Mutex<Queue>, worker: usize) -> Option<String> {
        let p = queue.lock().unwrap().pop(worker)?;
        Some(p.shaders[0].hash.clone())
    }

    /// The permits taken now: in all, by queued work, by title threads.
    fn taken(queue: &Mutex<Queue>) -> (usize, usize, usize) {
        let held = queue.lock().unwrap();
        (
            held.permits.active,
            held.permits.background,
            held.permits.inline,
        )
    }

    #[test]
    fn permit_limits_keep_the_reserve_and_always_one_for_queued_work() {
        // 12 at once: 2 kept for asked-for work, 10 for queued work, 1 for
        // title threads so at least 1 urgent slot stays open for a worker.
        let limits = |total, background, inline| PermitLimits {
            total,
            background,
            inline,
        };
        assert_eq!(PermitLimits::for_total(12), limits(12, 10, 1));
        assert_eq!(PermitLimits::for_total(3), limits(3, 1, 1));
        // The reserve never takes the last permit from queued work, and
        // title threads always keep one inline slot so idle pools and worker
        // loss stay functional; live worker-reserve preservation is dynamic.
        assert_eq!(PermitLimits::for_total(2), limits(2, 1, 1));
        assert_eq!(PermitLimits::for_total(1), limits(1, 1, 1));
        assert_eq!(PermitLimits::for_total(0), limits(1, 1, 1));
    }

    #[test]
    fn two_workers_keep_an_urgent_slot_without_blocking_idle_or_worker_loss() {
        // 1. Background worker active: inline cannot consume the last slot, so
        // the second worker stays free for an urgent requested pipeline.
        let (queue, available) = (limited(2), Condvar::new());
        let background = pending("compute", "background");
        queue.lock().unwrap().push(&background, QUEUED);
        assert_eq!(popped(&queue, 0).as_deref(), Some("background"));
        assert_eq!(taken(&queue), (1, 1, 0));

        let urgent = pending("pixel", "urgent");
        queue.lock().unwrap().push(&urgent, REQUESTED);
        assert!(matches!(
            claim_in(&queue, &available, &urgent),
            Claimed::NoPermit
        ));
        assert_eq!(popped(&queue, 1).as_deref(), Some("urgent"));
        assert_eq!(taken(&queue), (2, 1, 0));
        queue.lock().unwrap().done(0);
        queue.lock().unwrap().done(1);
        assert_eq!(taken(&queue), (0, 0, 0));

        // 2. Idle two-worker pool: inline graphics compiles without waiting on
        // a worker, while background work yields the second slot so an urgent
        // compute worker can still run immediately alongside it.
        let inline_gfx = pending("pixel", "inline_gfx");
        let bg2 = pending("compute", "bg2");
        let urgent_cs = pending("compute", "urgent_cs");
        queue.lock().unwrap().push(&inline_gfx, REQUESTED);
        let inline_permit = match claim_in(&queue, &available, &inline_gfx) {
            Claimed::Here(p) => p,
            _ => panic!("idle two-worker pool should allow inline compile"),
        };
        assert_eq!(taken(&queue), (1, 0, 1));
        queue.lock().unwrap().push(&bg2, QUEUED);
        assert_eq!(
            popped(&queue, 0),
            None,
            "background must not consume the last slot while an inline compile runs"
        );
        queue.lock().unwrap().push(&urgent_cs, REQUESTED);
        assert_eq!(popped(&queue, 0).as_deref(), Some("urgent_cs"));
        assert_eq!(taken(&queue), (2, 0, 1));
        queue.lock().unwrap().done(0);
        drop(inline_permit);
        assert_eq!(taken(&queue), (0, 0, 0));

        // 3. Worker loss (2 -> 1 -> 0): `limits.inline` stays 1 so title
        // threads can still compile inline and never deadlock if all workers exit.
        queue.lock().unwrap().leave(1);
        queue.lock().unwrap().leave(0);
        assert_eq!(queue.lock().unwrap().permits.live, 0);
        assert_eq!(queue.lock().unwrap().permits.limits.inline, 1);
        let fallback = pending("compute", "fallback_after_worker_loss");
        queue.lock().unwrap().push(&fallback, REQUESTED);
        let fallback_permit = match claim_in(&queue, &available, &fallback) {
            Claimed::Here(p) => p,
            _ => panic!("title thread must still claim inline once all workers exit"),
        };
        assert_eq!(taken(&queue), (1, 0, 1));
        drop(fallback_permit);
        assert_eq!(taken(&queue), (0, 0, 0));
    }

    #[test]
    fn title_compile_limit_switch_defaults_on_and_unbounded_claim_ignores_permits() {
        assert!(parse_title_compile_limit(None));
        assert!(parse_title_compile_limit(Some(true)));
        assert!(!parse_title_compile_limit(Some(false)));
        let queue = limited(1);
        let [w, c1, c2] = [
            pending("compute", "w"),
            pending("compute", "c1"),
            pending("pixel", "c2"),
        ];
        for p in [&w, &c1, &c2] {
            queue.lock().unwrap().push(p, QUEUED);
        }
        // Exhaust the single shared permit on a worker; unbounded claim still
        // takes both compute and graphics pipelines without touching `active`.
        assert_eq!(popped(&queue, 0).as_deref(), Some("w"));
        assert_eq!(taken(&queue), (1, 1, 0));
        assert!(claim_unbounded_in(&queue, &c1));
        assert!(claim_unbounded_in(&queue, &c2));
        assert!(!claim_unbounded_in(&queue, &c1), "already claimed");
        assert_eq!(taken(&queue), (1, 1, 0));
    }

    #[test]
    fn queued_work_stops_at_its_share_while_asked_for_work_takes_the_reserve() {
        let queue = limited(12);
        let background: Vec<_> = (0..12)
            .map(|i| pending("compute", &format!("c{i}")))
            .collect();
        for p in &background {
            queue.lock().unwrap().push(p, QUEUED);
        }
        for worker in 0..10 {
            assert_eq!(popped(&queue, worker), Some(format!("c{worker}")));
        }
        // Queued work holds its 10: the 11th worker does not take c10.
        assert_eq!(popped(&queue, 10), None);
        assert_eq!(taken(&queue), (10, 10, 0));
        // Asked for: taken at once, in the reserve.
        let [a1, a2, a3] = ["a1", "a2", "a3"].map(|n| pending("pixel", n));
        for p in [&a1, &a2, &a3] {
            queue.lock().unwrap().push(p, REQUESTED);
        }
        assert_eq!(popped(&queue, 10).as_deref(), Some("a1"));
        assert_eq!(popped(&queue, 11).as_deref(), Some("a2"));
        // All 12 taken: nothing more, asked for or queued.
        assert_eq!(popped(&queue, 12), None);
        assert_eq!(taken(&queue), (12, 10, 0));
        // Worker 3 done with c3: its next pop gives its permit back and
        // takes the asked-for one first, in the reserve's place.
        assert_eq!(popped(&queue, 3).as_deref(), Some("a3"));
        assert_eq!(taken(&queue), (12, 9, 0));
        // Queued work has room in its share now, but none in the total.
        assert_eq!(popped(&queue, 12), None);
        // Worker 4 done with c4: its permit goes to the next queued one.
        assert_eq!(popped(&queue, 4).as_deref(), Some("c10"));
        assert_eq!(taken(&queue), (12, 9, 0));
    }

    /// Once the hold's extra workers leave ([`Queue::leave`]), queued work's
    /// share shrinks with them: of 12 held, 9 left, 9 less the reserve of 2
    /// take queued work and 2 stay free for asked-for work in play.
    #[test]
    fn workers_leaving_after_the_hold_keep_the_reserve_for_asked_for_work() {
        let queue = limited(12);
        for worker in 9..12 {
            queue.lock().unwrap().leave(worker);
        }
        // The total and the title threads' share are the memory's: unchanged.
        assert_eq!(
            queue.lock().unwrap().permits.limits,
            PermitLimits {
                total: 12,
                background: 7,
                inline: 1,
            }
        );
        let background: Vec<_> = (0..9)
            .map(|i| pending("compute", &format!("c{i}")))
            .collect();
        for p in &background {
            queue.lock().unwrap().push(p, QUEUED);
        }
        for worker in 0..7 {
            assert_eq!(popped(&queue, worker), Some(format!("c{worker}")));
        }
        // Two of the nine stay free: neither takes c7.
        assert_eq!(popped(&queue, 7), None);
        assert_eq!(popped(&queue, 8), None);
        assert_eq!(taken(&queue), (7, 7, 0));
        // Asked for: taken at once by one of them.
        let asked = pending("pixel", "a");
        queue.lock().unwrap().push(&asked, REQUESTED);
        assert_eq!(popped(&queue, 7).as_deref(), Some("a"));
        assert_eq!(taken(&queue), (8, 7, 0));
        // Down to one worker, queued work still has it.
        let queue = limited(3);
        for worker in 1..3 {
            queue.lock().unwrap().leave(worker);
        }
        assert_eq!(queue.lock().unwrap().permits.limits.background, 1);
    }

    /// A worker's permit records the lane it was taken in (urgent vs background),
    /// and a title thread's permit counts against the inline share.
    #[test]
    fn a_permit_says_whether_it_is_for_asked_for_work() {
        let (queue, available) = (limited(3), Condvar::new());
        let [c, a, t] = [pending("compute", "c"), pending("pixel", "a"), pending("pixel", "t")];
        queue.lock().unwrap().push(&c, QUEUED);
        queue.lock().unwrap().push(&a, REQUESTED);
        let (asked, _urgent) = next_in(&queue, &available, 0);
        assert!(Arc::ptr_eq(&asked, &a));
        assert_eq!(queue.lock().unwrap().permits.lane(0), Some(Lane::Urgent));
        let (queued, _background) = next_in(&queue, &available, 1);
        assert!(Arc::ptr_eq(&queued, &c));
        assert_eq!(queue.lock().unwrap().permits.lane(1), Some(Lane::Background));
        queue.lock().unwrap().push(&t, REQUESTED);
        let Claimed::Here(_title) = claim_in(&queue, &available, &t) else {
            panic!("a title thread gets a permit with 1 of 3 free");
        };
        assert_eq!(taken(&queue), (3, 1, 1));
    }

    #[test]
    fn a_single_compile_still_makes_queued_work() {
        let queue = limited(1);
        let [c, a] = [pending("compute", "c"), pending("pixel", "a")];
        queue.lock().unwrap().push(&c, QUEUED);
        assert_eq!(popped(&queue, 0).as_deref(), Some("c"));
        // Asked for meanwhile: waits for the one permit.
        queue.lock().unwrap().push(&a, REQUESTED);
        assert_eq!(popped(&queue, 1), None);
        assert_eq!(popped(&queue, 0).as_deref(), Some("a"));
    }

    #[test]
    fn title_threads_compile_at_most_their_cap_and_never_past_the_total() {
        let (queue, available) = (limited(12), Condvar::new());
        let asked: Vec<_> = (0..4).map(|i| pending("pixel", &format!("t{i}"))).collect();
        queue.lock().unwrap().push(&asked[0], REQUESTED);
        queue.lock().unwrap().push(&asked[1], REQUESTED);
        let first = claim_in(&queue, &available, &asked[0]);
        assert!(matches!(first, Claimed::Here(_)));
        assert_eq!(asked[0].queue_state.load(Ordering::Relaxed), MAKING);
        // A second title thread: inline cap is 1 (leaving 1 urgent slot for
        // a worker), so the pipeline stays asked for and a worker takes it.
        assert!(matches!(
            claim_in(&queue, &available, &asked[1]),
            Claimed::NoPermit
        ));
        assert_eq!(asked[1].queue_state.load(Ordering::Relaxed), REQUESTED);
        assert_eq!(taken(&queue), (1, 0, 1));
        assert_eq!(popped(&queue, 0).as_deref(), Some("t1"));
        // Even with all 10 background permits plus 1 inline graphics compile,
        // 1 urgent worker slot remains free for an asked-for compute pipeline.
        let bg: Vec<_> = (0..10).map(|i| pending("compute", &format!("b{i}"))).collect();
        for p in &bg {
            queue.lock().unwrap().push(p, QUEUED);
        }
        queue.lock().unwrap().done(0);
        for w in 0..10 {
            assert_eq!(popped(&queue, w), Some(format!("b{w}")));
        }
        assert_eq!(taken(&queue), (11, 10, 1));
        queue.lock().unwrap().push(&asked[2], REQUESTED);
        assert_eq!(popped(&queue, 10).as_deref(), Some("t2"));
        assert_eq!(taken(&queue), (12, 10, 1));
        // One inline permit given back and worker 10 done: next title thread compiles.
        queue.lock().unwrap().done(10);
        drop(first);
        assert_eq!(taken(&queue), (10, 10, 0));
        queue.lock().unwrap().push(&asked[3], REQUESTED);
        let second = claim_in(&queue, &available, &asked[3]);
        assert!(matches!(second, Claimed::Here(_)));
        // Made, being made or not queued: nothing to take, no permit taken.
        assert!(matches!(
            claim_in(&queue, &available, &asked[0]),
            Claimed::NotQueued
        ));
        assert!(matches!(
            claim_in(&queue, &available, &pending("pixel", "never")),
            Claimed::NotQueued
        ));
        assert_eq!(taken(&queue), (11, 10, 1));
        drop(second);
        assert_eq!(taken(&queue), (10, 10, 0));

        // The total holds with no title thread compiling: three asked-for
        // compiles take all 3, and a title thread gets none.
        let (queue, available) = (limited(3), Condvar::new());
        let [c, a1, a2, t] = ["c", "a1", "a2", "t"].map(|n| pending("pixel", n));
        queue.lock().unwrap().push(&c, QUEUED);
        for p in [&a1, &a2, &t] {
            queue.lock().unwrap().push(p, REQUESTED);
        }
        assert_eq!(popped(&queue, 0).as_deref(), Some("a1"));
        assert_eq!(popped(&queue, 1).as_deref(), Some("a2"));
        assert_eq!(popped(&queue, 2).as_deref(), Some("t"));
        assert!(matches!(
            claim_in(&queue, &available, &c),
            Claimed::NoPermit
        ));
        assert_eq!(c.queue_state.load(Ordering::Relaxed), QUEUED);
    }

    /// Spins with yields until `done`, failing past a generous guard instead of
    /// hanging indefinitely if a scheduling bug stalls progress.
    fn wait_until(what: &str, done: impl Fn() -> bool) {
        let guard = Duration::from_secs(30);
        let began = Instant::now();
        while !done() {
            assert!(began.elapsed() < guard, "still waiting for {what} after {guard:?}");
            std::thread::yield_now();
        }
    }

    /// With 8 workers (`steady=6`, `while_held=8`) and both blob writers stalled
    /// at the pacing threshold (scaled 96/128 B), pacing background job selection
    /// instead of parking threads keeps all 6 remaining steady workers available
    /// after the 2 temporary workers retire, so the next requested compute
    /// pipeline completes before writers move.
    #[test]
    fn stalled_writers_keep_workers_available_for_urgent_compute_across_retirement() {
        const TEST_PACE: u64 = 96;
        const TEST_CAP: u64 = 128;
        const BLOB_LEN: usize = 32;

        let (queue, available) = (limited(8), Condvar::new());
        let writers = super::super::blobs::WriterQueue::with_pacing(TEST_PACE, Duration::from_secs(60));
        let stalled = Mutex::new(true);
        let resume = Condvar::new();
        let in_flight = AtomicUsize::new(0);
        let holding = AtomicBool::new(true);
        let stop = AtomicBool::new(false);
        let entered_hold = AtomicUsize::new(0);
        let retired = AtomicUsize::new(0);
        let bg_done = AtomicUsize::new(0);
        let compute_done = AtomicBool::new(false);
        let wave_arrived = Mutex::new(0usize);
        let wave_cv = Condvar::new();

        struct Cleanup<'a> {
            stalled: &'a Mutex<bool>,
            resume: &'a Condvar,
            stop: &'a AtomicBool,
            queue: &'a Mutex<Queue>,
            available: &'a Condvar,
            writers: &'a super::super::blobs::WriterQueue,
            wave_arrived: &'a Mutex<usize>,
            wave_cv: &'a Condvar,
        }
        impl Drop for Cleanup<'_> {
            fn drop(&mut self) {
                self.stop.store(true, Ordering::Release);
                {
                    let _g = self.wave_arrived.lock().unwrap_or_else(|e| e.into_inner());
                    self.wave_cv.notify_all();
                }
                wake_workers_in(self.queue, self.available);
                {
                    let mut hold = self.stalled.lock().unwrap_or_else(|e| e.into_inner());
                    *hold = false;
                    self.resume.notify_all();
                }
                self.writers.close_and_wake(|| wake_workers_in(self.queue, self.available));
            }
        }

        let bg0 = pending("pixel", "bg0");
        let bg1 = pending("pixel", "bg1");
        let urgent_wave: Vec<_> = (0..8).map(|i| pending("pixel", &format!("wave{i}"))).collect();
        let urgent_compute = pending("compute", "urgent_compute");

        std::thread::scope(|scope| {
            let _cleanup = Cleanup {
                stalled: &stalled,
                resume: &resume,
                stop: &stop,
                queue: &queue,
                available: &available,
                writers: &writers,
                wave_arrived: &wave_arrived,
                wave_cv: &wave_cv,
            };

            // Start 2 mock blob writers that stall in flight until `resume`.
            for _ in 0..2 {
                let writers = &writers;
                let stalled = &stalled;
                let resume = &resume;
                let in_flight = &in_flight;
                let queue = &queue;
                let available = &available;
                scope.spawn(move || {
                    writers.run_mock_writer(
                        || wake_workers_in(queue, available),
                        |_name, _len| {
                            in_flight.fetch_add(1, Ordering::Relaxed);
                            let mut hold = stalled.lock().unwrap();
                            while *hold {
                                hold = resume.wait(hold).unwrap();
                            }
                        },
                    );
                });
            }

            // Fill both writers (64 B in-flight) plus 32 B queued = 96 B (pacing threshold).
            assert!(writers.push_mock_entry("in0", BLOB_LEN, TEST_CAP));
            assert!(writers.push_mock_entry("in1", BLOB_LEN, TEST_CAP));
            wait_until("both mock writers to stall in flight", || in_flight.load(Ordering::Relaxed) == 2);
            assert!(writers.push_mock_entry("q0", BLOB_LEN, TEST_CAP));
            assert!(matches!(writers.pace(), super::super::blobs::WriterPace::Wait(_)));

            // Start 8 workers: 6 steady (0..6) and 2 temporary hold workers (6..8).
            for index in 0..8usize {
                let queue = &queue;
                let available = &available;
                let writers = &writers;
                let holding = &holding;
                let stop = &stop;
                let entered_hold = &entered_hold;
                let retired = &retired;
                let bg_done = &bg_done;
                let compute_done = &compute_done;
                let wave_arrived = &wave_arrived;
                let wave_cv = &wave_cv;
                let bg0 = &bg0;
                let bg1 = &bg1;
                let urgent_compute = &urgent_compute;
                scope.spawn(move || {
                    let mut counted = false;
                    loop {
                        if leaves(index, 6, holding.load(Ordering::Acquire)) {
                            queue.lock().unwrap().leave(index);
                            retired.fetch_add(1, Ordering::Release);
                            return;
                        }
                        if !counted {
                            counted = true;
                            entered_hold.fetch_add(1, Ordering::Release);
                        }
                        let Some((p, permit)) = next_paced_in(
                            queue,
                            available,
                            index,
                            || writers.pace(),
                            |_| {},
                            || stop.load(Ordering::Acquire),
                        ) else {
                            return;
                        };
                        if Arc::ptr_eq(&p, urgent_compute) {
                            let _ = writers.push_mock_entry("urgent_compute", BLOB_LEN, TEST_CAP);
                            compute_done.store(true, Ordering::Release);
                        } else if Arc::ptr_eq(&p, bg0) || Arc::ptr_eq(&p, bg1) {
                            let _ = writers.push_mock_entry(&p.key, BLOB_LEN, TEST_CAP);
                            bg_done.fetch_add(1, Ordering::Release);
                        } else {
                            // Synchronize all 8 workers on the post-warmup urgent wave so
                            // the 2 temporary workers deterministically run and retire.
                            let mut n = wave_arrived.lock().unwrap();
                            *n += 1;
                            if *n == 8 {
                                wave_cv.notify_all();
                            } else {
                                while *n < 8 && !stop.load(Ordering::Acquire) {
                                    n = wave_cv.wait(n).unwrap();
                                }
                            }
                        }
                        drop(permit);
                    }
                });
            }

            // Wait until all 8 workers have passed the initial `leaves()` check
            // while `holding == true`, matching the exact schedule where the 2
            // temporary workers are already inside `next_paced_in` when warmup ends.
            wait_until("all 8 workers to enter the hold loop", || {
                entered_hold.load(Ordering::Acquire) == 8
            });

            // Queue background work while stalled inside the pacing window: must pause.
            {
                let mut held = queue.lock().unwrap();
                held.push(&bg0, QUEUED);
                held.push(&bg1, QUEUED);
            }
            available.notify_all();
            assert_eq!(bg_done.load(Ordering::Acquire), 0);

            // End warmup and send an 8-item urgent wave so all 8 workers run once
            // and the 2 temporary workers (indices 6, 7) retire cleanly.
            holding.store(false, Ordering::Release);
            {
                let mut held = queue.lock().unwrap();
                for p in &urgent_wave {
                    held.push(p, REQUESTED);
                }
            }
            available.notify_all();
            wait_until("2 temporary workers to retire", || {
                let held = queue.lock().unwrap();
                retired.load(Ordering::Acquire) == 2
                    && held.permits.live == 6
                    && held.permits.active == 0
            });
            assert_eq!(queue.lock().unwrap().permits.limits.background, 4);
            assert_eq!(bg_done.load(Ordering::Acquire), 0, "background still paced while writers stalled");

            // With 6 steady workers left and both writers STILL stalled, requested
            // compute must complete immediately BEFORE releasing the writers.
            queue.lock().unwrap().push(&urgent_compute, REQUESTED);
            available.notify_one();
            wait_until("urgent compute to finish while writers stay stalled", || {
                compute_done.load(Ordering::Acquire)
            });

            // Now release the stalled writers: backlog drains below 96 B,
            // `on_room` wakes the 6 steady workers, and the 2 queued background
            // jobs finish cleanly.
            {
                let mut hold = stalled.lock().unwrap();
                *hold = false;
                resume.notify_all();
            }
            wait_until("background jobs to finish after writers resume", || {
                bg_done.load(Ordering::Acquire) == 2
            });
            wait_until("mock writers to drain all bytes", || writers.test_stats().0 == 0);
        });
    }

    /// Both a single configured worker (`total=1`) and a partial startup leaving
    /// 1 survivor (`planned=8, steady=6, started=1`) must remain able to run
    /// requested compute pipelines while both blob writers stay stalled at the
    /// pacing threshold.
    #[test]
    fn stalled_writers_keep_single_worker_and_partial_startup_survivor_available_for_urgent_compute() {
        const TEST_PACE: u64 = 96;
        const TEST_CAP: u64 = 128;
        const BLOB_LEN: usize = 32;

        for (planned, steady, started) in [(1usize, 1usize, 1usize), (8, 6, 1)] {
            let (queue, available) = (limited(planned), Condvar::new());
            finish_worker_startup_in(&queue, &available, planned, started);
            {
                let held = queue.lock().unwrap();
                assert_eq!(held.permits.live, 1);
                assert_eq!(held.permits.limits.background, 1);
            }
            // Partial startup assigns contiguous `index = 0 < steady`, so the sole
            // survivor must not retire when warmup ends.
            assert!(!leaves(0, steady, false));

            let writers = super::super::blobs::WriterQueue::with_pacing(TEST_PACE, Duration::from_secs(60));
            let stalled = Mutex::new(true);
            let resume = Condvar::new();
            let in_flight = AtomicUsize::new(0);
            let stop = AtomicBool::new(false);
            let compute_done = AtomicBool::new(false);
            let bg_done = AtomicBool::new(false);

            struct Cleanup<'a> {
                stalled: &'a Mutex<bool>,
                resume: &'a Condvar,
                stop: &'a AtomicBool,
                queue: &'a Mutex<Queue>,
                available: &'a Condvar,
                writers: &'a super::super::blobs::WriterQueue,
            }
            impl Drop for Cleanup<'_> {
                fn drop(&mut self) {
                    self.stop.store(true, Ordering::Release);
                    wake_workers_in(self.queue, self.available);
                    {
                        let mut hold = self.stalled.lock().unwrap_or_else(|e| e.into_inner());
                        *hold = false;
                        self.resume.notify_all();
                    }
                    self.writers.close_and_wake(|| wake_workers_in(self.queue, self.available));
                }
            }

            let bg = pending("pixel", "bg");
            let urgent_compute = pending("compute", "urgent_compute");

            std::thread::scope(|scope| {
                let _cleanup = Cleanup {
                    stalled: &stalled,
                    resume: &resume,
                    stop: &stop,
                    queue: &queue,
                    available: &available,
                    writers: &writers,
                };
                for _ in 0..2 {
                    let writers = &writers;
                    let stalled = &stalled;
                    let resume = &resume;
                    let in_flight = &in_flight;
                    let queue = &queue;
                    let available = &available;
                    scope.spawn(move || {
                        writers.run_mock_writer(
                            || wake_workers_in(queue, available),
                            |_, _| {
                                in_flight.fetch_add(1, Ordering::Relaxed);
                                let mut hold = stalled.lock().unwrap();
                                while *hold {
                                    hold = resume.wait(hold).unwrap();
                                }
                            },
                        );
                    });
                }

                assert!(writers.push_mock_entry("in0", BLOB_LEN, TEST_CAP));
                assert!(writers.push_mock_entry("in1", BLOB_LEN, TEST_CAP));
                wait_until("both writers stalled", || in_flight.load(Ordering::Relaxed) == 2);
                assert!(writers.push_mock_entry("q0", BLOB_LEN, TEST_CAP));
                assert!(matches!(writers.pace(), super::super::blobs::WriterPace::Wait(_)));

                {
                    let queue = &queue;
                    let available = &available;
                    let writers = &writers;
                    let stop = &stop;
                    let compute_done = &compute_done;
                    let bg_done = &bg_done;
                    let urgent_compute = &urgent_compute;
                    let bg = &bg;
                    scope.spawn(move || {
                        while let Some((p, permit)) = next_paced_in(
                            queue,
                            available,
                            0,
                            || writers.pace(),
                            |_| {},
                            || stop.load(Ordering::Acquire),
                        ) {
                            if Arc::ptr_eq(&p, urgent_compute) {
                                let _ = writers.push_mock_entry("urgent_compute", BLOB_LEN, TEST_CAP);
                                compute_done.store(true, Ordering::Release);
                            } else if Arc::ptr_eq(&p, bg) {
                                let _ = writers.push_mock_entry("bg", BLOB_LEN, TEST_CAP);
                                bg_done.store(true, Ordering::Release);
                            }
                            drop(permit);
                        }
                    });
                }

                // Queue background work first (paused at 96 B), then request compute.
                queue.lock().unwrap().push(&bg, QUEUED);
                available.notify_one();
                queue.lock().unwrap().push(&urgent_compute, REQUESTED);
                available.notify_one();
                wait_until("sole worker to complete urgent compute while writers stalled", || {
                    compute_done.load(Ordering::Acquire)
                });
                assert!(!bg_done.load(Ordering::Acquire));

                // Release writers: queued background job finishes cleanly.
                {
                    let mut hold = stalled.lock().unwrap();
                    *hold = false;
                    resume.notify_all();
                }
                wait_until("background job to finish once writers resume", || {
                    bg_done.load(Ordering::Acquire)
                });
            });
        }
    }

    /// With 8 stable workers and both blob writers permanently stalled at the
    /// pacing threshold (scaled 96/128 B), queued background work must not leave
    /// world entry stuck at `WAITING > 0`: once the stall timeout elapses,
    /// bounded background progress (at most 1 background compile at a time)
    /// drains `WAITING` to 0 while keeping the hard 128 B cap and skip accounting
    /// intact, and urgent compute still completes immediately before releasing
    /// the stalled writers.
    #[test]
    fn stalled_writers_allow_bounded_background_progress_to_drain_world_entry_within_hard_cap() {
        const TEST_PACE: u64 = 96;
        const TEST_CAP: u64 = 128;
        const BLOB_LEN: usize = 32;
        const BG_JOBS: usize = 6;

        let (queue, available) = (limited(8), Condvar::new());
        let writers = super::super::blobs::WriterQueue::with_pacing(TEST_PACE, Duration::from_millis(25));
        let stalled = Mutex::new(true);
        let resume = Condvar::new();
        let in_flight = AtomicUsize::new(0);
        let stop = AtomicBool::new(false);
        let waiting = AtomicUsize::new(BG_JOBS);
        let active_bg = AtomicUsize::new(0);
        let peak_bg_while_stalled = AtomicUsize::new(0);
        let urgent_done = AtomicBool::new(false);
        let recovered_done = AtomicUsize::new(0);

        struct Cleanup<'a> {
            stalled: &'a Mutex<bool>,
            resume: &'a Condvar,
            stop: &'a AtomicBool,
            queue: &'a Mutex<Queue>,
            available: &'a Condvar,
            writers: &'a super::super::blobs::WriterQueue,
        }
        impl Drop for Cleanup<'_> {
            fn drop(&mut self) {
                self.stop.store(true, Ordering::Release);
                wake_workers_in(self.queue, self.available);
                {
                    let mut hold = self.stalled.lock().unwrap_or_else(|e| e.into_inner());
                    *hold = false;
                    self.resume.notify_all();
                }
                self.writers.close_and_wake(|| wake_workers_in(self.queue, self.available));
            }
        }

        let bg_jobs: Vec<_> = (0..BG_JOBS).map(|i| pending("pixel", &format!("bg{i}"))).collect();
        let urgent_compute = pending("compute", "urgent_compute");
        let recovered_jobs: Vec<_> = (0..2).map(|i| pending("pixel", &format!("rec{i}"))).collect();

        std::thread::scope(|scope| {
            let _cleanup = Cleanup {
                stalled: &stalled,
                resume: &resume,
                stop: &stop,
                queue: &queue,
                available: &available,
                writers: &writers,
            };

            for _ in 0..2 {
                let writers = &writers;
                let stalled = &stalled;
                let resume = &resume;
                let in_flight = &in_flight;
                let queue = &queue;
                let available = &available;
                scope.spawn(move || {
                    writers.run_mock_writer(
                        || wake_workers_in(queue, available),
                        |_, _| {
                            in_flight.fetch_add(1, Ordering::Relaxed);
                            let mut hold = stalled.lock().unwrap();
                            while *hold {
                                hold = resume.wait(hold).unwrap();
                            }
                        },
                    );
                });
            }

            // Seed 64 B in-flight + 32 B queued = 96 B (pacing threshold).
            assert!(writers.push_mock_entry("in0", BLOB_LEN, TEST_CAP));
            assert!(writers.push_mock_entry("in1", BLOB_LEN, TEST_CAP));
            wait_until("both writers stalled in flight", || in_flight.load(Ordering::Relaxed) == 2);
            assert!(writers.push_mock_entry("q0", BLOB_LEN, TEST_CAP));

            for index in 0..8usize {
                let queue = &queue;
                let available = &available;
                let writers = &writers;
                let stop = &stop;
                let waiting = &waiting;
                let active_bg = &active_bg;
                let peak_bg_while_stalled = &peak_bg_while_stalled;
                let urgent_done = &urgent_done;
                let recovered_done = &recovered_done;
                let urgent_compute = &urgent_compute;
                let recovered_jobs = &recovered_jobs;
                scope.spawn(move || {
                    while let Some((p, permit)) = next_paced_in(
                        queue,
                        available,
                        index,
                        || writers.pace(),
                        |_| {},
                        || stop.load(Ordering::Acquire),
                    ) {
                        if Arc::ptr_eq(&p, urgent_compute) {
                            let _ = writers.push_mock_entry("urgent_compute", BLOB_LEN, TEST_CAP);
                            urgent_done.store(true, Ordering::Release);
                        } else if recovered_jobs.iter().any(|r| Arc::ptr_eq(&p, r)) {
                            let _ = writers.push_mock_entry(&p.key, BLOB_LEN, TEST_CAP);
                            recovered_done.fetch_add(1, Ordering::Release);
                        } else {
                            let now_bg = active_bg.fetch_add(1, Ordering::AcqRel) + 1;
                            peak_bg_while_stalled.fetch_max(now_bg, Ordering::Relaxed);
                            let _ = writers.push_mock_entry(&p.key, BLOB_LEN, TEST_CAP);
                            let (bytes, _, _) = writers.test_stats();
                            assert!(bytes <= TEST_CAP, "hard byte cap exceeded: {bytes} > {TEST_CAP}");
                            active_bg.fetch_sub(1, Ordering::AcqRel);
                            waiting.fetch_sub(1, Ordering::Release);
                        }
                        drop(permit);
                    }
                });
            }

            // Queue 6 background jobs (world entry waits for `waiting == 0`) plus
            // 1 urgent compute pipeline while BOTH writers remain stalled.
            {
                let mut held = queue.lock().unwrap();
                for p in &bg_jobs {
                    held.push(p, QUEUED);
                }
                held.push(&urgent_compute, REQUESTED);
            }
            available.notify_all();

            // Both urgent compute and all 6 background jobs must finish BEFORE
            // releasing the stalled writers.
            wait_until("urgent compute to finish while writers stalled", || {
                urgent_done.load(Ordering::Acquire)
            });
            wait_until("world entry background queue to drain while writers stalled", || {
                waiting.load(Ordering::Acquire) == 0
            });

            // Bounded progress: at most 1 background compile ran at once while stalled,
            // hard byte cap held at 128 B, and all 6 excess blobs (1 urgent + 5 bg
            // beyond the 32 B headroom from 96 -> 128 B) were skipped cleanly.
            assert_eq!(peak_bg_while_stalled.load(Ordering::Relaxed), 1);
            let (bytes, skipped_full, skipped_oversized) = writers.test_stats();
            assert_eq!(bytes, TEST_CAP);
            assert_eq!(skipped_full, BG_JOBS as u64, "headroom fits 1 of 7 blobs, skipping 6");
            assert_eq!(skipped_oversized, 0);

            // Release stalled writers: queue drains to 0, pacing reopens, and new
            // background work persists cleanly without further skips.
            {
                let mut hold = stalled.lock().unwrap();
                *hold = false;
                resume.notify_all();
            }
            wait_until("stalled mock writers to drain", || writers.test_stats().0 == 0);
            assert_eq!(writers.pace(), super::super::blobs::WriterPace::Open);

            {
                let mut held = queue.lock().unwrap();
                for p in &recovered_jobs {
                    held.push(p, QUEUED);
                }
            }
            available.notify_all();
            wait_until("recovered background jobs to finish", || {
                recovered_done.load(Ordering::Acquire) == recovered_jobs.len()
            });
            wait_until("recovered writes to drain", || writers.test_stats().0 == 0);
            assert_eq!(
                writers.test_stats().1,
                BG_JOBS as u64,
                "no additional skips after writers recovered"
            );
        });
    }

    /// A slow/blocked log sink emitting deferred writer warnings on the
    /// reporting thread must never hold `make::QUEUE` or block compile workers
    /// on the real `pipeline_in_with` -> `keep_in` admission path: urgent
    /// compute misses hitting the first queue-full skip and the first
    /// oversized-blob skip must update counters immediately, publish to their
    /// title waiter, and drop their compile permit before the blocked log sink
    /// or stalled writers are released (across 8-of-8, 1-of-1, and 1-of-8
    /// partial-startup pools).
    #[test]
    fn stalled_writer_warning_on_blocked_log_sink_does_not_block_urgent_compute() {
        #[derive(Clone)]
        struct BlockingWarnSubscriber {
            entered: Arc<AtomicUsize>,
            hold: Arc<(Mutex<bool>, Condvar)>,
            stop: Arc<AtomicBool>,
        }

        impl tracing::Subscriber for BlockingWarnSubscriber {
            fn enabled(&self, metadata: &tracing::Metadata<'_>) -> bool {
                metadata.level() <= &tracing::Level::WARN
            }
            fn new_span(&self, _span: &tracing::span::Attributes<'_>) -> tracing::span::Id {
                tracing::span::Id::from_u64(1)
            }
            fn record(&self, _span: &tracing::span::Id, _values: &tracing::span::Record<'_>) {}
            fn record_follows_from(&self, _span: &tracing::span::Id, _follows: &tracing::span::Id) {}
            fn event(&self, event: &tracing::Event<'_>) {
                if event.metadata().level() <= &tracing::Level::WARN {
                    self.entered.fetch_add(1, Ordering::Release);
                    let (lock, cv) = &*self.hold;
                    let mut held = lock.lock().unwrap_or_else(|e| e.into_inner());
                    while *held && !self.stop.load(Ordering::Acquire) {
                        held = cv.wait(held).unwrap_or_else(|e| e.into_inner());
                    }
                }
            }
            fn enter(&self, _span: &tracing::span::Id) {}
            fn exit(&self, _span: &tracing::span::Id) {}
        }

        #[derive(Clone, Copy)]
        struct PoolCase {
            label: &'static str,
            planned: usize,
            started: usize,
        }

        const TEST_PACE: u64 = 96;
        const TEST_CAP: u64 = 128;
        const BLOB_LEN: usize = 32;

        for case in [
            PoolCase { label: "8-of-8", planned: 8, started: 8 },
            PoolCase { label: "1-of-1", planned: 1, started: 1 },
            PoolCase { label: "1-of-8-partial", planned: 8, started: 1 },
        ] {
            let (queue, available) = (limited(case.planned), Condvar::new());
            finish_worker_startup_in(&queue, &available, case.planned, case.started);
            let store = super::super::blobs::TestBlobStore::new(case.label);
            let writers =
                super::super::blobs::WriterQueue::with_pacing(TEST_PACE, Duration::from_millis(20));
            let stalled = Mutex::new(true);
            let resume = Condvar::new();
            let in_flight = AtomicUsize::new(0);
            let stop = Arc::new(AtomicBool::new(false));
            let bg_done = AtomicBool::new(false);
            let urgent_full_ready = (Mutex::new(false), Condvar::new());
            let urgent_oversized_ready = (Mutex::new(false), Condvar::new());
            let reported_warnings = AtomicUsize::new(0);
            let warn_entered = Arc::new(AtomicUsize::new(0));
            let log_hold = Arc::new((Mutex::new(true), Condvar::new()));

            let sub = BlockingWarnSubscriber {
                entered: warn_entered.clone(),
                hold: log_hold.clone(),
                stop: stop.clone(),
            };

            struct Cleanup<'a> {
                stalled: &'a Mutex<bool>,
                resume: &'a Condvar,
                log_hold: &'a (Mutex<bool>, Condvar),
                stop: &'a AtomicBool,
                queue: &'a Mutex<Queue>,
                available: &'a Condvar,
                writers: &'a super::super::blobs::WriterQueue,
            }
            impl Drop for Cleanup<'_> {
                fn drop(&mut self) {
                    self.stop.store(true, Ordering::Release);
                    {
                        let mut held = self.log_hold.0.lock().unwrap_or_else(|e| e.into_inner());
                        *held = false;
                        self.log_hold.1.notify_all();
                    }
                    wake_workers_in(self.queue, self.available);
                    {
                        let mut hold = self.stalled.lock().unwrap_or_else(|e| e.into_inner());
                        *hold = false;
                        self.resume.notify_all();
                    }
                    self.writers.close_and_wake(|| wake_workers_in(self.queue, self.available));
                }
            }

            let bg0 = pending("pixel", "bg0");
            let urgent_full = pending("compute", "urgent_full");
            let urgent_oversized = pending("compute", "urgent_oversized");

            std::thread::scope(|scope| {
                let _cleanup = Cleanup {
                    stalled: &stalled,
                    resume: &resume,
                    log_hold: &log_hold,
                    stop: &stop,
                    queue: &queue,
                    available: &available,
                    writers: &writers,
                };

                // Stall both mock blob writers at 96 B (pacing threshold) via
                // the real `pipeline_in_with` -> `keep_in` admission path.
                for _ in 0..2 {
                    let writers = &writers;
                    let stalled = &stalled;
                    let resume = &resume;
                    let in_flight = &in_flight;
                    let queue = &queue;
                    let available = &available;
                    scope.spawn(move || {
                        writers.run_store_writer(
                            || wake_workers_in(queue, available),
                            |_, _| {
                                in_flight.fetch_add(1, Ordering::Relaxed);
                                let mut hold = stalled.lock().unwrap();
                                while *hold {
                                    hold = resume.wait(hold).unwrap();
                                }
                            },
                        );
                    });
                }
                assert_eq!(
                    store.make_cold_pipeline(&writers, TEST_CAP, "01inflight0", "graphics", BLOB_LEN).unwrap(),
                    "01inflight0"
                );
                assert_eq!(
                    store.make_cold_pipeline(&writers, TEST_CAP, "02inflight1", "graphics", BLOB_LEN).unwrap(),
                    "02inflight1"
                );
                wait_until("both writers stalled in flight", || in_flight.load(Ordering::Relaxed) == 2);
                assert_eq!(
                    store.make_cold_pipeline(&writers, TEST_CAP, "03queued0", "graphics", BLOB_LEN).unwrap(),
                    "03queued0"
                );

                // Reporting thread emits deferred warnings outside all locks
                // under the slow/blocking log subscriber.
                {
                    let writers = &writers;
                    let stop = &stop;
                    let reported_warnings = &reported_warnings;
                    let report_sub = sub.clone();
                    scope.spawn(move || {
                        tracing::subscriber::with_default(report_sub, || {
                            while !stop.load(Ordering::Acquire) {
                                let n = writers.emit_pending_warnings();
                                if n > 0 {
                                    reported_warnings.fetch_add(n, Ordering::Release);
                                }
                                std::thread::yield_now();
                            }
                        });
                    });
                }

                // Start `case.started` workers under `BlockingWarnSubscriber`:
                // neither `next_paced_in` nor `pipeline_in_with` -> `keep_in`
                // may log on a worker thread.
                for index in 0..case.started {
                    let queue = &queue;
                    let available = &available;
                    let store = &store;
                    let writers = &writers;
                    let stop = &stop;
                    let bg_done = &bg_done;
                    let urgent_full_ready = &urgent_full_ready;
                    let urgent_oversized_ready = &urgent_oversized_ready;
                    let bg0 = &bg0;
                    let urgent_full = &urgent_full;
                    let urgent_oversized = &urgent_oversized;
                    let worker_sub = sub.clone();
                    scope.spawn(move || {
                        tracing::subscriber::with_default(worker_sub, || {
                            while let Some((p, permit)) = next_paced_in(
                                queue,
                                available,
                                index,
                                || writers.pace(),
                                |_| {},
                                || stop.load(Ordering::Acquire),
                            ) {
                                if Arc::ptr_eq(&p, bg0) {
                                    // Fills the remaining 32 B up to `TEST_CAP` (128 B).
                                    assert_eq!(
                                        store
                                            .make_cold_pipeline(writers, TEST_CAP, "04bg0", "graphics", BLOB_LEN)
                                            .unwrap(),
                                        "04bg0"
                                    );
                                    bg_done.store(true, Ordering::Release);
                                } else if Arc::ptr_eq(&p, urgent_full) {
                                    // 128 B + 16 B > TEST_CAP: first `Admitted::Full` skip on this queue.
                                    assert_eq!(
                                        store
                                            .make_cold_pipeline(writers, TEST_CAP, "05urgent_full", "compute", 16)
                                            .unwrap(),
                                        "05urgent_full"
                                    );
                                    let mut ready = urgent_full_ready.0.lock().unwrap();
                                    *ready = true;
                                    urgent_full_ready.1.notify_all();
                                } else if Arc::ptr_eq(&p, urgent_oversized) {
                                    // Single blob > TEST_CAP: first `Admitted::Oversized` skip on this queue.
                                    assert_eq!(
                                        store
                                            .make_cold_pipeline(
                                                writers,
                                                TEST_CAP,
                                                "06urgent_oversized",
                                                "compute",
                                                TEST_CAP as usize + 1,
                                            )
                                            .unwrap(),
                                        "06urgent_oversized"
                                    );
                                    let mut ready = urgent_oversized_ready.0.lock().unwrap();
                                    *ready = true;
                                    urgent_oversized_ready.1.notify_all();
                                }
                                drop(permit);
                            }
                        });
                    });
                }

                // Trigger stall detection and fill `writers` to `TEST_CAP` via
                // one queued background job, then wait until the reporting
                // thread is actively blocked in the warning subscriber.
                queue.lock().unwrap().push(&bg0, QUEUED);
                available.notify_one();
                wait_until("background job to trigger stall and fill cap", || {
                    bg_done.load(Ordering::Acquire) && taken(&queue) == (0, 0, 0)
                });
                assert_eq!(writers.test_stats(), (TEST_CAP, 0, 0));
                wait_until("reporting thread to block inside stall warning subscriber", || {
                    warn_entered.load(Ordering::Acquire) == 1
                });
                assert_eq!(reported_warnings.load(Ordering::Acquire), 0, "subscriber is still held");

                // While BOTH the warning subscriber AND both blob writers remain
                // blocked, an urgent 16-byte compute miss hitting the FIRST
                // `Admitted::Full` skip via `pipeline_in_with` -> `keep_in` must
                // update counters immediately, publish to its title waiter, and
                // drop its compile permit before the sink is released.
                let global_skipped_before = super::super::blobs::skipped_full();
                queue.lock().unwrap().push(&urgent_full, REQUESTED);
                available.notify_one();
                {
                    let mut ready = urgent_full_ready.0.lock().unwrap();
                    while !*ready {
                        let (next, timed_out) = urgent_full_ready
                            .1
                            .wait_timeout(ready, Duration::from_secs(60))
                            .unwrap();
                        assert!(
                            !timed_out.timed_out(),
                            "{}: urgent full-skip compute blocked title waiter while log sink held",
                            case.label
                        );
                        ready = next;
                    }
                }
                wait_until("urgent full-skip worker to drop its compile permit before sink release", || {
                    taken(&queue) == (0, 0, 0)
                });
                assert_eq!(writers.test_stats(), (TEST_CAP, 1, 0), "{}: full skip counted immediately", case.label);
                assert!(
                    super::super::blobs::skipped_full() >= global_skipped_before + 1,
                    "{}: global skipped_full counter updated immediately",
                    case.label
                );
                assert_eq!(
                    warn_entered.load(Ordering::Acquire),
                    1,
                    "{}: worker must not emit queue-full warning inline",
                    case.label
                );

                // Likewise for an urgent compute miss hitting the FIRST
                // `Admitted::Oversized` skip while the log sink stays blocked.
                let global_skipped_before = super::super::blobs::skipped_full();
                queue.lock().unwrap().push(&urgent_oversized, REQUESTED);
                available.notify_one();
                {
                    let mut ready = urgent_oversized_ready.0.lock().unwrap();
                    while !*ready {
                        let (next, timed_out) = urgent_oversized_ready
                            .1
                            .wait_timeout(ready, Duration::from_secs(60))
                            .unwrap();
                        assert!(
                            !timed_out.timed_out(),
                            "{}: urgent oversized-skip compute blocked title waiter while log sink held",
                            case.label
                        );
                        ready = next;
                    }
                }
                wait_until("urgent oversized-skip worker to drop its compile permit before sink release", || {
                    taken(&queue) == (0, 0, 0)
                });
                assert_eq!(
                    writers.test_stats(),
                    (TEST_CAP, 1, 1),
                    "{}: oversized skip counted immediately",
                    case.label
                );
                assert!(
                    super::super::blobs::skipped_full() >= global_skipped_before + 1,
                    "{}: global skipped_oversized counter updated immediately",
                    case.label
                );
                assert_eq!(
                    warn_entered.load(Ordering::Acquire),
                    1,
                    "{}: worker must not emit oversized warning inline",
                    case.label
                );

                // Release the blocked log subscriber: the reporting thread emits
                // all three deferred warnings (stall, full, oversized) once each.
                {
                    let mut held = log_hold.0.lock().unwrap();
                    *held = false;
                    log_hold.1.notify_all();
                }
                wait_until("reporting thread to emit all three deferred warnings", || {
                    reported_warnings.load(Ordering::Acquire) == 3
                });
                assert_eq!(warn_entered.load(Ordering::Acquire), 3);
                assert_eq!(writers.emit_pending_warnings(), 0, "all writer warnings are once-only");

                // Release the stalled writers and verify everything drains cleanly.
                {
                    let mut hold = stalled.lock().unwrap();
                    *hold = false;
                    resume.notify_all();
                }
                wait_until("mock writers and pending blobs to drain", || {
                    writers.test_stats().0 == 0 && store.pending_count() == 0
                });
            });
        }
    }

    /// [`lost`] gives back the permit of a worker the compiler crashed under
    /// ([`Queue::done`]); the guard on that thread never drops, and if
    /// anything gave it back again, no other worker's permit is taken.
    #[test]
    fn a_crashed_workers_permit_is_given_back_once() {
        let (queue, available) = (limited(2), Condvar::new());
        let [c0, c1] = [pending("compute", "c0"), pending("compute", "c1")];
        for p in [&c0, &c1] {
            queue.lock().unwrap().push(p, QUEUED);
        }
        let (made, crashed) = next_in(&queue, &available, 0);
        assert!(Arc::ptr_eq(&made, &c0));
        // Queued work has one permit at 2 at once: worker 1 waits.
        assert_eq!(popped(&queue, 1), None);
        // The compiler crashes under worker 0: `lost(0)`.
        queue.lock().unwrap().done(0);
        assert_eq!(taken(&queue), (0, 0, 0));
        assert_eq!(popped(&queue, 1).as_deref(), Some("c1"));
        // Given back a second time (as if the guard ever dropped): no change,
        // and worker 1 keeps its permit.
        drop(crashed);
        queue.lock().unwrap().done(0);
        assert_eq!(taken(&queue), (1, 1, 0));
        assert_eq!(queue.lock().unwrap().permits.give_back(0), None);
        assert_eq!(
            queue.lock().unwrap().permits.give_back(1),
            Some(Lane::Background)
        );
        assert_eq!(taken(&queue), (0, 0, 0));
    }

    /// A worker waiting for a permit ([`next_in`]) takes the next queued
    /// pipeline once the permit is given back, also by a compile that panics.
    /// A worker on its own thread waiting in [`next_in`] on `shared`, as
    /// worker `worker`: it sends what it took. Not joined until it has sent,
    /// so a wake that never comes fails the test instead of hanging it.
    fn waiting_worker(
        shared: &Arc<(Mutex<Queue>, Condvar)>,
        worker: usize,
    ) -> (
        std::thread::JoinHandle<()>,
        std::sync::mpsc::Receiver<String>,
    ) {
        let (sent, got) = std::sync::mpsc::channel();
        let shared = shared.clone();
        let thread = std::thread::spawn(move || {
            let (p, _permit) = next_in(&shared.0, &shared.1, worker);
            sent.send(p.shaders[0].hash.clone()).unwrap();
        });
        (thread, got)
    }

    #[test]
    fn a_permit_given_back_on_unwinding_wakes_a_waiting_worker() {
        let shared = Arc::new((limited(1), Condvar::new()));
        let (queue, available) = (&shared.0, &shared.1);
        let [a, b] = [pending("compute", "a"), pending("compute", "b")];
        for p in [&a, &b] {
            queue.lock().unwrap().push(p, QUEUED);
        }
        let (first, permit) = next_in(queue, available, 0);
        assert!(Arc::ptr_eq(&first, &a));
        let (worker, got) = waiting_worker(&shared, 1);
        // Whether or not it waits yet, it cannot take `b` while the one
        // permit is held.
        assert!(got.try_recv().is_err());
        let unwound = std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || {
            let _permit = permit;
            std::panic::resume_unwind(Box::new("simulated compile panic"));
        }));
        assert!(unwound.is_err());
        let next = got.recv_timeout(Duration::from_secs(30));
        assert_eq!(next.as_deref(), Ok("b"), "the waiting worker was not woken");
        worker.join().expect("the worker panicked");
        assert_eq!(taken(queue), (0, 0, 0));
    }

    /// A worker held back from queued work (its share is taken) is woken by
    /// an ask ([`start`] queues it and notifies under the lock) and takes it
    /// while the queued work still holds its share.
    #[test]
    fn a_worker_held_back_from_queued_work_takes_an_asked_for_one_at_once() {
        let shared = Arc::new((limited(3), Condvar::new()));
        let (queue, available) = (&shared.0, &shared.1);
        let [c0, c1, asked] = [
            pending("compute", "c0"),
            pending("compute", "c1"),
            pending("pixel", "asked"),
        ];
        for p in [&c0, &c1] {
            queue.lock().unwrap().push(p, QUEUED);
        }
        let (_c0, busy) = next_in(queue, available, 0);
        let (worker, got) = waiting_worker(&shared, 1);
        // Queued work's one permit is held: `c1` is not taken.
        assert!(got.try_recv().is_err());
        {
            let mut held = queue.lock().unwrap();
            held.push(&asked, REQUESTED);
            available.notify_one();
        }
        let next = got.recv_timeout(Duration::from_secs(30));
        assert_eq!(
            next.as_deref(),
            Ok("asked"),
            "the waiting worker did not take the ask"
        );
        worker.join().expect("the worker panicked");
        assert_eq!(c1.queue_state.load(Ordering::Relaxed), QUEUED);
        drop(busy);
        assert_eq!(taken(queue), (0, 0, 0));
    }

    #[test]
    fn hold_priority_switch_parses() {
        assert!(parse_raise_in_hold(Some("normal")));
        assert!(parse_raise_in_hold(Some(" 1 ")));
        assert!(!parse_raise_in_hold(Some("Below")));
        assert!(!parse_raise_in_hold(Some(" 0 ")));
        // The default is below normal on every host: `normal` is opt-in only.
        // Literals, not `RAISE_IN_HOLD_DEFAULT`, so flipping the default fails.
        assert!(!parse_raise_in_hold(None));
        assert!(!parse_raise_in_hold(Some("")));
        assert!(!parse_raise_in_hold(Some("other")));
        assert!(!raised_now(true, parse_raise_in_hold(None)));
    }

    #[test]
    fn the_hold_has_a_worker_for_each_processor_within_the_memory_and_the_extra_leave_after() {
        assert_eq!(hold_workers_for(12, Some(31)), 12);
        assert_eq!(hold_workers_for(12, Some(15)), 4);
        assert_eq!(hold_workers_for(12, Some(23)), 6);
        assert_eq!(hold_workers_for(16, Some(31)), 12);
        assert_eq!(hold_workers_for(32, Some(63)), 16);
        assert_eq!(hold_workers_for(64, Some(255)), 24);
        assert_eq!(hold_workers_for(1, None), 2);
        for (logical, ram) in [(1, None), (4, Some(7)), (12, Some(31)), (32, Some(127)), (128, Some(15))] {
            assert!(hold_workers_for(logical, ram) >= default_workers_for(logical, ram), "{logical} {ram:?}");
        }
        // Workers 0..9 stay; 9..12 leave once the hold is over, not before.
        assert!(!leaves(8, 9, false));
        assert!(!leaves(9, 9, true));
        assert!(leaves(9, 9, false));
        assert!(leaves(11, 9, false));
    }

    #[test]
    fn preload_succeeds_when_the_queue_drains_and_fails_if_it_times_out_with_writes_pending() {
        let s = Duration::from_secs;
        assert_eq!(preload_exit_code(5, s(0), s(120)), None);
        assert_eq!(preload_exit_code(5, s(119), s(120)), None);
        assert_eq!(preload_exit_code(5, s(120), s(120)), Some(1));
        // Not in its first second: the last blobs may not be queued yet.
        assert_eq!(preload_exit_code(0, Duration::from_millis(500), s(120)), None);
        assert_eq!(preload_exit_code(0, s(1), s(120)), Some(0));
        assert_eq!(preload_exit_code(0, s(0), s(0)), Some(0));
        assert_eq!(preload_exit_code(5, s(0), s(0)), Some(1));
    }

    #[test]
    fn a_wait_is_said_only_when_long_and_in_play() {
        assert!(long_in_play(LONG_WAIT, false));
        assert!(long_in_play(Duration::from_secs(5), false));
        assert!(!long_in_play(LONG_WAIT - Duration::from_millis(1), false));
        assert!(!long_in_play(Duration::from_secs(5), true));
    }

    #[test]
    fn a_wait_out_of_frame_budget_does_not_mark_the_pipeline_waited_for() {
        // Frames no other test uses, newer than any used before:
        // `wait_budgeted`'s budget is per frame, and the newest frame's.
        let frames = super::testing::budget_frames();
        let frame = frames.nth(0);
        let p = Pending::new(Vec::new(), None);
        // The frame's budget is used up: it returns without waiting, so a
        // worker's creation of `p` is not counted in play.
        wait_budgeted(&p, frame, Duration::ZERO);
        assert!(!p.waited.load(Ordering::Relaxed));
        // A newer frame begins a budget of its own, so it waits (here until
        // the budget runs out, as nothing makes `p`): marked.
        wait_budgeted(&p, frames.nth(1), Duration::from_millis(2));
        assert!(p.waited.load(Ordering::Relaxed));
    }

    #[test]
    fn a_same_frame_repeat_after_a_budget_miss_does_not_mark_the_pipeline_waited_for() {
        let frames = super::testing::budget_frames();
        let frame = frames.nth(0);
        let p = Pending::new(Vec::new(), None);
        let ask = |p: &Pending, frame| {
            run_budgeted_wait(
                false,
                false,
                &p.dropped_frame,
                frame,
                Some(Duration::from_millis(2)),
                false,
                |budget| wait_budgeted(p, frame, budget),
                || p.made.get().is_some(),
            )
        };
        // The first ask waits out its budget and misses: marked.
        assert_eq!(ask(&p, frame), BudgetedWait::Wait(Duration::from_millis(2)));
        assert!(p.waited.load(Ordering::Relaxed));
        // A second pipeline asked for again in the same frame returns at once
        // without waiting, so it is not counted in play.
        let q = Pending::new(Vec::new(), None);
        q.dropped_frame.store(frame, Ordering::Release);
        assert_eq!(ask(&q, frame), BudgetedWait::SkipInFlight);
        assert!(!q.waited.load(Ordering::Relaxed));
    }

    #[test]
    fn workers_are_raised_only_while_the_title_is_held_and_only_if_asked() {
        assert!(raised_now(true, true));
        assert!(!raised_now(false, true));
        assert!(!raised_now(true, false));
        assert!(!raised_now(false, false));
    }

    #[test]
    fn guarded_pipeline_completions_sample_even_with_interleaved_demand_and_honor_a_pause() {
        let builds = AtomicU64::new(0);
        let low = AtomicBool::new(false);
        // Guarded builds take the odd slots, ordinary draws all even slots.
        // The last guarded completion samples low headroom before retaining its PSO.
        for i in 1..=DRAWN_COMMIT_CHECK_STRIDE {
            let keep = retain_built_graphics(true, &builds, &low, || low.store(true, Ordering::Relaxed));
            assert_eq!(keep, i < DRAWN_COMMIT_CHECK_STRIDE);
            assert!(!retain_built_graphics(false, &builds, &low, || panic!("ordinary draw sampled")));
        }
        assert_eq!(builds.load(Ordering::Relaxed), DRAWN_COMMIT_CHECK_STRIDE);

        // A second speculative build already in flight sees the pause at completion.
        let keep = retain_built_graphics(true, &builds, &low, || panic!("already paused"));
        let unasked = pending("pixel", "background");
        assert!(unasked.release_if_unasked(keep));
        let demanded = pending("pixel", "a draw asked during the build");
        demanded.asked.store(1, Ordering::Relaxed);
        assert!(!demanded.release_if_unasked(keep));
    }

    #[test]
    fn drawn_pipeline_residency_defaults_on_with_opt_out_and_commit_guard() {
        assert!(parse_keep_drawn_pipelines(None));
        assert!(parse_keep_drawn_pipelines(Some("")));
        assert!(parse_keep_drawn_pipelines(Some("1")));
        assert!(parse_keep_drawn_pipelines(Some("on")));
        assert!(!parse_keep_drawn_pipelines(Some("0")));
        assert!(!parse_keep_drawn_pipelines(Some("off")));
        assert!(!parse_keep_drawn_pipelines(Some("FALSE")));
        assert!(!parse_keep_drawn_pipelines(Some(" no ")));

        assert!(drawn_commit_headroom_low(DRAWN_LOW_COMMIT_HEADROOM_BYTES - 1));
        assert!(!drawn_commit_headroom_low(DRAWN_LOW_COMMIT_HEADROOM_BYTES));
        assert!(!drawn_commit_headroom_low(16 << 30));
    }

    #[test]
    fn warm_bad_list_expires_with_fingerprint_and_skips_comments() {
        let k_stale = "a".repeat(32);
        let k_warm = "b".repeat(32);
        let k_no_reason = "c".repeat(32);
        let k_tab = "d".repeat(32);
        let k_fp_first = "e".repeat(32);
        let k_legacy = "f".repeat(32);
        let k_bare = "1".repeat(32);
        let k_bad_tag = "2".repeat(32);

        let warm_line = format_bad_entry(&k_warm, "8899aabbccddeeff", "hung for 180 s");
        assert_eq!(warm_line.split(' ').next(), Some(k_warm.as_str()));
        let stale_line = format_bad_entry(&k_stale, "0011223344556677", "exit code: 0xc0000005");
        let no_reason_line = format_bad_entry(&k_no_reason, "8899aabbccddeeff", "");
        assert_eq!(no_reason_line, format!("{k_no_reason} fp=8899aabbccddeeff"));

        let text = format!(
            "\n   \n# comment\n   # indented comment\n\
             {stale_line}\n\
             {warm_line}\n\
             {no_reason_line}\n\
             \t{k_tab}\tfp=8899aabbccddeeff\tended the compiler\n\
             8899aabbccddeeff {k_fp_first} legacy fp-first\n\
             {k_legacy} legacy crash\n\
             {k_bare}\n\
             manual-skip-key reason\n\
             {k_bad_tag} fp=nothex reason\n"
        );

        assert_eq!(
            parse_bad_keys(&text, "8899aabbccddeeff"),
            HashSet::from([
                k_warm,
                k_no_reason,
                k_tab,
                k_fp_first,
                k_legacy.clone(),
                k_bare.clone(),
                "manual-skip-key".to_owned(),
                k_bad_tag.clone(),
            ])
        );
        assert_eq!(
            parse_bad_keys(&text, "0011223344556677"),
            HashSet::from([
                k_stale,
                k_legacy.clone(),
                k_bare.clone(),
                "manual-skip-key".to_owned(),
                k_bad_tag.clone(),
            ])
        );
        assert_eq!(
            parse_bad_keys(&text, "ffffffffffffffff"),
            HashSet::from([k_legacy, k_bare, "manual-skip-key".to_owned(), k_bad_tag,])
        );
    }

    #[test]
    fn a_warm_bad_line_cut_off_mid_write_does_not_swallow_the_next() {
        let path = std::env::temp_dir().join(format!("larp-warm-bad-{}.txt", std::process::id()));
        let _ = std::fs::remove_file(&path);
        let fp = "8899aabbccddeeff";
        let (cut, listed, after) = ("a".repeat(32), "b".repeat(32), "c".repeat(32));

        // The first line of a new file has nothing before it.
        append_line(&path, &strike_line(&listed, fp, "[ps]")).unwrap();
        let first = std::fs::read_to_string(&path).unwrap();
        assert_eq!(first, format!("{}\n", strike_line(&listed, fp, "[ps]")));

        // A strike cut off before its line's end, then two entries.
        std::fs::write(&path, format!("{first}# strike {cut} fp=8899")).unwrap();
        append_line(&path, &format_bad_entry(&listed, fp, "ended the compiler in two runs")).unwrap();
        append_line(&path, &format_bad_entry(&after, fp, "ended the compiler in two runs")).unwrap();

        let text = std::fs::read_to_string(&path).unwrap();
        std::fs::remove_file(&path).unwrap();
        assert_eq!(parse_bad_keys(&text, fp), HashSet::from([listed.clone(), after]));
        assert!(has_strike(&text, &listed, fp));
        assert!(!has_strike(&text, &cut, fp));
        assert_eq!(text.lines().count(), 4, "no empty line is left between entries: {text:?}");
    }

    #[test]
    fn warm_fingerprint_is_stable_and_versioned() {
        let a = warm_fingerprint();
        let b = warm_fingerprint();
        assert_eq!(a.len(), 16);
        assert!(is_hex(&a, 16));
        assert_eq!(a, b);
    }

    #[test]
    fn a_first_compiler_crash_is_a_strike_that_leaves_nothing_out() {
        let key = "0123456789abcdef0123456789abcdef";
        let fp = "8899aabbccddeeff";
        let strike = strike_line(key, fp, "[\"aa\", \"bb\"]");
        // A strike alone quarantines nothing, for this reader and older ones.
        assert!(parse_bad_keys(&strike, fp).is_empty());
        assert!(has_strike(&strike, key, fp));
        // Another fingerprint or key: not the same strike.
        assert!(!has_strike(&strike, key, "0011223344556677"));
        assert!(!has_strike(&strike, "ffffffffffffffffffffffffffffffff", fp));
        // The second crash's entry, with the strike before it, lists the key.
        let both = format!("{strike}\n{}\n", format_bad_entry(key, fp, "ended the compiler in two runs"));
        assert_eq!(parse_bad_keys(&both, fp), HashSet::from([key.to_owned()]));
    }

    #[test]
    fn the_commit_pause_ends_once_headroom_is_back_above_the_band() {
        const GIB: u64 = 1 << 30;
        // Running: pauses below 4 GiB only.
        assert!(!drawn_commit_paused(false, 5 * GIB));
        assert!(!drawn_commit_paused(false, 4 * GIB));
        assert!(drawn_commit_paused(false, 4 * GIB - 1));
        // Paused: stays paused inside the band, resumes from 6 GiB.
        assert!(drawn_commit_paused(true, 2 * GIB));
        assert!(drawn_commit_paused(true, 5 * GIB));
        assert!(drawn_commit_paused(true, 6 * GIB - 1));
        assert!(!drawn_commit_paused(true, 6 * GIB));
        assert!(!drawn_commit_paused(true, 16 * GIB));

        // #2446's run: one sample at 2.6 GiB, then the page file grows.
        let mut paused = false;
        let mut seen = Vec::new();
        for headroom_mib in [9000u64, 2696, 3500, 5000, 7000, 7500, 4500, 3000] {
            paused = drawn_commit_paused(paused, headroom_mib << 20);
            seen.push(paused);
        }
        assert_eq!(seen, [false, true, true, true, false, false, false, true]);
    }

    #[test]
    fn dxil_eviction_retries_on_sustained_guard_sample_without_spamming_build_refreshes() {
        const GIB: u64 = 1 << 30;
        let low = AtomicBool::new(false);
        let evict_asked = AtomicBool::new(false);

        // Healthy reading: stays unpaused and never asks for eviction.
        assert_eq!(update_drawn_commit_guard_state(8 * GIB, &low, &evict_asked, true), None);
        assert!(!low.load(Ordering::Relaxed));
        assert!(!evict_asked.load(Ordering::Relaxed));

        // Rising edge on a worker/title refresh pauses and asks for immediate eviction.
        assert_eq!(update_drawn_commit_guard_state(3 * GIB, &low, &evict_asked, false), Some(true));
        assert!(low.load(Ordering::Relaxed));
        assert!(evict_asked.swap(false, Ordering::Relaxed));

        // Build-path refresh while still paused does not re-request eviction.
        assert_eq!(update_drawn_commit_guard_state(3 * GIB, &low, &evict_asked, false), None);
        assert!(low.load(Ordering::Relaxed));
        assert!(!evict_asked.load(Ordering::Relaxed));

        // Progress-thread 30-second sample while still paused re-requests eviction
        // (both below the 4 GiB floor and inside the 4..6 GiB hysteresis band).
        assert_eq!(update_drawn_commit_guard_state(3 * GIB, &low, &evict_asked, true), None);
        assert!(low.load(Ordering::Relaxed));
        assert!(evict_asked.swap(false, Ordering::Relaxed));

        assert_eq!(update_drawn_commit_guard_state(5 * GIB, &low, &evict_asked, true), None);
        assert!(low.load(Ordering::Relaxed));
        assert!(evict_asked.swap(false, Ordering::Relaxed));

        // Progress-thread sample always stays scheduled while paused, even with retention off.
        assert!(commit_sample_wanted(false, false, low.load(Ordering::Relaxed)));

        // Resuming at >= 6 GiB clears the pause and does not ask for eviction.
        assert_eq!(update_drawn_commit_guard_state(6 * GIB, &low, &evict_asked, true), Some(false));
        assert!(!low.load(Ordering::Relaxed));
        assert!(!evict_asked.load(Ordering::Relaxed));
    }

    #[test]
    fn quad_mask_variants_skip_wait_budget_and_same_frame_retries_skip_in_flight() {
        let b = Some(Duration::from_millis(8));
        // With LARP_QUAD_VARIANT_WAIT=1, an unset budget keeps the default path.
        for lasting in [false, true] {
            for is_quad in [false, true] {
                for dropped_frame in [u64::MAX, 10, 11] {
                    assert_eq!(
                        budgeted_wait(lasting, is_quad, dropped_frame, 11, None, true),
                        BudgetedWait::DefaultPath
                    );
                }
            }
        }
        // Lasting pipelines always keep the default wait path.
        for is_quad in [false, true] {
            for dropped_frame in [u64::MAX, 10, 11] {
                assert_eq!(
                    budgeted_wait(true, is_quad, dropped_frame, 11, b, true),
                    BudgetedWait::DefaultPath
                );
            }
        }
        // Non-lasting quad_mask variants skip spending wait budget immediately (#1277).
        assert_eq!(budgeted_wait(false, true, u64::MAX, 10, b, true), BudgetedWait::SkipQuadVariant);
        assert_eq!(budgeted_wait(false, true, 10, 10, b, true), BudgetedWait::SkipQuadVariant);
        assert_eq!(budgeted_wait(false, true, 10, 11, b, true), BudgetedWait::SkipQuadVariant);
        // Normal non-lasting pipelines spend budget on first miss, skip repeats in the
        // same frame (and 1-frame stale reads across ORIGIN), and fall back to DefaultPath
        // on strictly later frames to preserve Issue #335 cross-frame protection.
        assert_eq!(
            budgeted_wait(false, false, u64::MAX, 10, b, true),
            BudgetedWait::Wait(Duration::from_millis(8))
        );
        assert_eq!(budgeted_wait(false, false, 10, 10, b, true), BudgetedWait::SkipInFlight);
        assert_eq!(budgeted_wait(false, false, 11, 10, b, true), BudgetedWait::SkipInFlight);
        assert_eq!(budgeted_wait(false, false, 10, 11, b, true), BudgetedWait::DefaultPath);
    }

    #[test]
    fn quad_mask_variants_stay_resident_only_while_commit_headroom_holds() {
        assert!(keeps_quad_variant(true, false));
        // Low Windows commit headroom pauses their retention, as the drawn pipelines'.
        assert!(!keeps_quad_variant(true, true));
        assert!(!keeps_quad_variant(false, false));
        assert!(!keeps_quad_variant(false, true));
    }

    #[test]
    fn quad_mask_variants_are_not_waited_for_by_default() {
        let b = Some(Duration::from_millis(8));
        for budget in [None, b] {
            for dropped_frame in [u64::MAX, 10, 11] {
                assert_eq!(
                    budgeted_wait(false, true, dropped_frame, 11, budget, false),
                    BudgetedWait::SkipQuadVariant
                );
                // A lasting variant (a bake target) keeps the default wait.
                assert_eq!(
                    budgeted_wait(true, true, dropped_frame, 11, budget, false),
                    BudgetedWait::DefaultPath
                );
            }
        }
        // Other pipelines are unchanged by it.
        assert_eq!(budgeted_wait(false, false, u64::MAX, 10, None, false), BudgetedWait::DefaultPath);
        assert_eq!(budgeted_wait(true, false, u64::MAX, 10, None, false), BudgetedWait::DefaultPath);
        assert_eq!(
            budgeted_wait(false, false, u64::MAX, 10, b, false),
            BudgetedWait::Wait(Duration::from_millis(8))
        );
    }

    #[test]
    fn blocked_time_counts_the_whole_wait_past_the_frame_budget() {
        // A title thread making a pipeline itself does not stop at `left`:
        // the counter keeps the compile past the budget, which the clamped
        // value used for the give-back would drop.
        static SPENT: Mutex<FrameSpent> = Mutex::new((None, Duration::ZERO));
        // The wait is counted for the stats line too.
        let _waits = super::testing::counted_waits();
        let before = BLOCKED_US.load(Ordering::Relaxed);
        run_with_frame_budget(&SPENT, Duration::from_millis(2), 42, |left| {
            assert!(left <= Duration::from_millis(2));
            std::thread::sleep(Duration::from_millis(20));
        });
        let added = BLOCKED_US.load(Ordering::Relaxed).saturating_sub(before);
        assert!(added >= 10_000, "only {added} us of a >=20 ms wait counted");
    }

    #[test]
    fn a_thread_still_on_an_older_frame_takes_none_of_a_newer_frames_budget() {
        let budget = Duration::from_millis(500);
        let spent: Mutex<FrameSpent> = Mutex::new((None, Duration::ZERO));
        // Frame 11 waits and uses nearly nothing: all but that is given back.
        let mut ran = 0;
        run_with_frame_budget(&spent, budget, 11, |left| {
            assert_eq!(left, budget);
            ran += 1;
        });
        let after_11 = *spent.lock().unwrap();
        assert_eq!(after_11.0, Some(11));
        assert!(after_11.1 < budget);
        // A late thread of frame 10 gets no wait and leaves frame 11's
        // count as it is (it used to reset it and wait a whole budget).
        run_with_frame_budget(&spent, budget, 10, |_| ran += 1);
        assert_eq!(ran, 1, "the older frame waited");
        assert_eq!(*spent.lock().unwrap(), after_11);
        // Frame 11 goes on with what it has left, not a fresh budget.
        run_with_frame_budget(&spent, budget, 11, |left| {
            assert_eq!(left, budget - after_11.1);
            ran += 1;
        });
        assert_eq!(ran, 2);
        // A newer frame begins with a whole budget.
        run_with_frame_budget(&spent, budget, 12, |left| {
            assert_eq!(left, budget);
            ran += 1;
        });
        assert_eq!(ran, 3);
        assert_eq!(spent.lock().unwrap().0, Some(12));
    }

    #[test]
    fn a_frame_whose_budget_is_taken_gives_a_second_thread_nothing() {
        let budget = Duration::from_millis(500);
        let spent: Mutex<FrameSpent> = Mutex::new((None, Duration::ZERO));
        // While one thread waits with the whole budget, another of the same
        // frame finds none left and does not wait.
        run_with_frame_budget(&spent, budget, 7, |left| {
            assert_eq!(left, budget);
            run_with_frame_budget(&spent, budget, 7, |_| panic!("a second budget in one frame"));
        });
    }

    #[test]
    fn boost_targets_only_a_worker_making_a_pipeline_not_yet_made() {
        // No worker (queued, or a title thread makes it).
        assert_eq!(boost_target(0, false), None);
        assert_eq!(boost_target(1, false), Some(0));
        assert_eq!(boost_target(BOOSTABLE as u32, false), Some(BOOSTABLE - 1));
        // Made already: nothing to wait for.
        assert_eq!(boost_target(3, true), None);
        // Past the handles kept: left at its own priority.
        assert_eq!(boost_target(BOOSTABLE as u32 + 1, false), None);
        assert_eq!(boost_target(u32::MAX, false), None);
    }

    /// One worker's lock and mark ([`PRIORITY_LOCKS`], [`BOOSTED`]).
    fn priority_slot() -> (Mutex<()>, AtomicU8) {
        (Mutex::new(()), AtomicU8::new(BOOST_NONE))
    }

    /// Runs `f` on another thread while `lock` is held here: what it
    /// returned, or `None` if it waited for the lock (5 s).
    fn without_lock<T: Send>(lock: &Mutex<()>, f: impl FnOnce() -> T + Send) -> Option<T> {
        let held = lock.lock().unwrap();
        std::thread::scope(|s| {
            let (sent, got) = std::sync::mpsc::channel();
            s.spawn(move || {
                let _ = sent.send(f());
            });
            let got = got.recv_timeout(Duration::from_secs(5)).ok();
            drop(held);
            got
        })
    }

    #[test]
    fn boost_is_raised_once_and_only_the_worker_sets_itself_back() {
        let (lock, mark) = priority_slot();
        // Not raised, and at the priority it knows: the worker keeps it,
        // without taking its lock.
        assert_eq!(without_lock(&lock, || after_made(&lock, &mark, Some(false))), Some(Some(false)));
        let kept = without_lock(&lock, || set_own_priority(&lock, &mark, Some(false), false, |_| panic!("kept")));
        assert_eq!(kept, Some(Some(false)));
        // The first waiter raises it; later ones find it marked, and leave
        // it without taking the lock.
        let mut raises = 0;
        assert!(raise_marked(&lock, &mark, || true, || {
            raises += 1;
            true
        }));
        assert_eq!(raises, 1);
        let later = without_lock(&lock, || raise_marked(&lock, &mark, || true, || panic!("raised already")));
        assert_eq!(later, Some(false));
        // Raised: the worker does not set itself back over it...
        assert_eq!(set_own_priority(&lock, &mark, None, false, |_| panic!("raised by a waiter")), None);
        // ...until done with the pipeline: forgotten, so set again before
        // the next, and only once.
        assert_eq!(after_made(&lock, &mark, Some(false)), None);
        assert_eq!(mark.load(Ordering::SeqCst), BOOST_NONE);
        assert_eq!(after_made(&lock, &mark, Some(false)), Some(false));
        let mut set = Vec::new();
        assert_eq!(set_own_priority(&lock, &mark, None, false, |normal| set.push(normal)), Some(false));
        assert_eq!(set, [false]);
        // A raise that fails (the thread is gone) leaves it unmarked.
        assert!(!raise_marked(&lock, &mark, || true, || false));
        assert_eq!(mark.load(Ordering::SeqCst), BOOST_NONE);
    }

    /// Each place the worker's finishing can fall around a waiter's raise:
    /// the raise is made at most once (`raise` is `FnOnce`), never retried,
    /// and never left on a worker that no longer knows it is raised.
    #[test]
    fn a_raise_never_retries_or_outlasts_the_pipeline_it_was_for() {
        let id = worker_id(0);
        let still = |maker: &AtomicU32| boost_target(maker.load(Ordering::SeqCst), false) == Some(0);

        // Finished before the waiter took the lock: no raise, no mark.
        let (lock, mark) = priority_slot();
        let maker = AtomicU32::new(id);
        drop(Making::new(&maker, id));
        assert!(!raise_marked(&lock, &mark, || still(&maker), || panic!("no raise for a pipeline given up")));
        assert_eq!(mark.load(Ordering::SeqCst), BOOST_NONE);

        // Finished between the waiter's mark and its look: the worker sees
        // the mark and waits for the lock; the look sees the pipeline given
        // up, so no raise, and the mark is taken back before the worker
        // gets the lock. The worker keeps the priority it knows.
        let (lock, mark) = priority_slot();
        let maker = AtomicU32::new(id);
        let (did, after) = std::thread::scope(|s| {
            let mut worker = None;
            let did = raise_marked(
                &lock,
                &mark,
                || {
                    assert_eq!(mark.load(Ordering::SeqCst), BOOST_CHECKING, "checking before the look");
                    assert!(lock.try_lock().is_err(), "looked at under the lock");
                    drop(Making::new(&maker, id));
                    worker = Some(s.spawn(|| after_made(&lock, &mark, Some(false))));
                    still(&maker)
                },
                || panic!("no raise for a pipeline given up"),
            );
            (did, worker.unwrap().join().unwrap())
        });
        assert_eq!((did, after), (false, Some(false)));
        assert_eq!(mark.load(Ordering::SeqCst), BOOST_NONE);

        // Finished during the raise: the worker waits for the lock, then
        // clears the mark and forgets its priority, so it sets itself back
        // before its next pipeline. Raised once.
        let (lock, mark) = priority_slot();
        let maker = AtomicU32::new(id);
        let mut raises = 0;
        let (did, after) = std::thread::scope(|s| {
            let mut worker = None;
            let did = raise_marked(&lock, &mark, || still(&maker), || {
                raises += 1;
                drop(Making::new(&maker, id));
                worker = Some(s.spawn(|| after_made(&lock, &mark, Some(false))));
                true
            });
            (did, worker.unwrap().join().unwrap())
        });
        assert_eq!((did, after, raises), (true, None, 1));
        assert_eq!(mark.load(Ordering::SeqCst), BOOST_NONE);

        // The worker setting itself below normal for a pipeline while a
        // waiter raises it for that pipeline: whichever takes the lock
        // first, it ends raised and marked.
        for worker_first in [true, false] {
            let (lock, mark) = priority_slot();
            let normal = AtomicBool::new(true);
            let set = |n: bool| normal.store(n, Ordering::SeqCst);
            let raise = || {
                normal.store(true, Ordering::SeqCst);
                true
            };
            let raised = if worker_first {
                let raised = set_own_priority(&lock, &mark, None, false, set);
                assert!(raise_marked(&lock, &mark, || true, raise));
                raised
            } else {
                assert!(raise_marked(&lock, &mark, || true, raise));
                set_own_priority(&lock, &mark, None, false, set)
            };
            assert!(
                normal.load(Ordering::SeqCst) && mark.load(Ordering::SeqCst) == BOOST_RAISED,
                "worker_first={worker_first}"
            );
            // Set back after that pipeline.
            assert_eq!(after_made(&lock, &mark, raised), None);
            assert_eq!(set_own_priority(&lock, &mark, None, false, set), Some(false));
            assert!(!normal.load(Ordering::SeqCst));
        }
    }

    /// A stale waiter provisionally checking a finished pipeline must not make
    /// a concurrent live waiter (or `boost_on_pop`) skip raising the worker for
    /// its new pipeline on the lock-free fast path.
    #[test]
    fn a_stale_waiter_checking_does_not_skip_a_live_waiter() {
        let (lock, mark) = priority_slot();
        let raises = AtomicU64::new(0);
        let (in_check_tx, in_check_rx) = std::sync::mpsc::channel();
        let (live_entered_tx, live_entered_rx) = std::sync::mpsc::channel();
        let (live_done_tx, live_done_rx) = std::sync::mpsc::channel();
        let (release_tx, release_rx) = std::sync::mpsc::channel();
        let (stale_did, live_did) = std::thread::scope(|s| {
            let (lock, mark, raises) = (&lock, &mark, &raises);
            let stale = s.spawn(move || {
                raise_marked(
                    lock,
                    mark,
                    || {
                        in_check_tx.send(()).unwrap();
                        let _ = release_rx.recv_timeout(Duration::from_secs(5));
                        false
                    },
                    || panic!("stale waiter must not raise"),
                )
            });
            in_check_rx.recv_timeout(Duration::from_secs(5)).unwrap();
            assert_eq!(mark.load(Ordering::SeqCst), BOOST_CHECKING);
            let live = s.spawn(move || {
                live_entered_tx.send(()).unwrap();
                let did = raise_marked(
                    lock,
                    mark,
                    || true,
                    || {
                        raises.fetch_add(1, Ordering::SeqCst);
                        true
                    },
                );
                let _ = live_done_tx.send(did);
                did
            });
            live_entered_rx.recv_timeout(Duration::from_secs(5)).unwrap();
            // While `stale` holds `lock` with `mark == BOOST_CHECKING`, `live` must wait on
            // `lock` rather than returning `false` on the lock-free fast path.
            assert_eq!(
                live_done_rx.recv_timeout(Duration::from_millis(30)),
                Err(std::sync::mpsc::RecvTimeoutError::Timeout),
                "live waiter returned early while stale waiter held BOOST_CHECKING"
            );
            release_tx.send(()).unwrap();
            let live_did = live_done_rx.recv_timeout(Duration::from_secs(5)).unwrap();
            assert_eq!(live.join().unwrap(), live_did);
            (stale.join().unwrap(), live_did)
        });
        assert!(!stale_did);
        assert!(live_did, "live waiter must raise once stale waiter rolls back");
        assert_eq!(raises.load(Ordering::SeqCst), 1);
    }

    /// A worker making pipelines one after another against a waiter that
    /// raises it all the time: while it makes one, it is marked or at the
    /// priority it knows (a raise it does not know of would be kept for
    /// good); and once nothing raises it, it is back below normal.
    #[test]
    fn raises_and_set_backs_on_one_worker_never_leave_it_raised() {
        let (lock, mark) = priority_slot();
        let maker = AtomicU32::new(0);
        let normal = AtomicBool::new(false);
        let stop = AtomicBool::new(false);
        let raises = AtomicU64::new(0);
        let started = std::sync::Barrier::new(2);
        let id = worker_id(0);
        let raised = std::thread::scope(|s| {
            let waiter = s.spawn(|| {
                started.wait();
                while !stop.load(Ordering::SeqCst) {
                    let target = || boost_target(maker.load(Ordering::SeqCst), false);
                    if target() == Some(0)
                        && raise_marked(&lock, &mark, || target() == Some(0), || {
                            normal.store(true, Ordering::SeqCst);
                            true
                        })
                    {
                        raises.fetch_add(1, Ordering::Relaxed);
                    }
                }
            });
            started.wait();
            let mut raised = None;
            let deadline = Instant::now() + Duration::from_secs(5);
            let mut iter = 0u32;
            while iter < 20_000 || (raises.load(Ordering::Relaxed) == 0 && Instant::now() < deadline) {
                maker.store(id, Ordering::Release);
                raised = set_own_priority(&lock, &mark, raised, false, |n| normal.store(n, Ordering::SeqCst));
                {
                    let _making = Making::new(&maker, id);
                    if iter >= 20_000 && raises.load(Ordering::Relaxed) == 0 {
                        std::thread::yield_now();
                    }
                    let _held = lock.lock().unwrap();
                    assert!(
                        mark.load(Ordering::SeqCst) == BOOST_RAISED || raised == Some(normal.load(Ordering::SeqCst)),
                        "raised without the worker knowing it"
                    );
                }
                raised = after_made(&lock, &mark, raised);
                iter += 1;
            }
            stop.store(true, Ordering::SeqCst);
            waiter.join().unwrap();
            assert!(raises.load(Ordering::Relaxed) > 0, "the waiter raised it at least once");
            raised
        });
        assert_eq!(mark.load(Ordering::SeqCst), BOOST_NONE, "no mark outlasts the last pipeline");
        set_own_priority(&lock, &mark, raised, false, |n| normal.store(n, Ordering::SeqCst));
        assert!(!normal.load(Ordering::SeqCst), "back below normal");
    }

    /// A waiter that looked at the maker of the pipeline it waits for, but
    /// takes the worker's lock only after that worker finished it or gave
    /// it up to another: it leaves the worker as it is.
    #[test]
    fn a_waiter_leaves_a_worker_that_finished_or_gave_up_its_pipeline() {
        let locks = [const { Mutex::new(()) }; 4];
        let marks = [const { AtomicU8::new(BOOST_NONE) }; 4];
        for switched in [false, true] {
            let p = pending("pixel", "awaited");
            p.maker.store(worker_id(2), Ordering::Release);
            let raised = Mutex::new(Vec::new());
            let did = std::thread::scope(|s| {
                let held = locks[2].lock().unwrap();
                let waiter = s.spawn(|| {
                    boost_maker_in(&p, &locks, &marks, |i| {
                        raised.lock().unwrap().push(i);
                        true
                    })
                });
                // Time for the waiter to look and wait for the lock; one that
                // looks later finds the same and leaves worker 2 as well.
                std::thread::sleep(Duration::from_millis(20));
                if switched {
                    // Released unasked, asked for and taken by worker 3
                    // before worker 2's guard drops.
                    let _making = Making::new(&p.maker, worker_id(2));
                    p.maker.store(worker_id(3), Ordering::Release);
                } else {
                    let _ = p.made.set(None);
                    drop(Making::new(&p.maker, worker_id(2)));
                }
                drop(held);
                waiter.join().unwrap()
            });
            let raised = raised.into_inner().unwrap();
            assert_eq!(marks[2].load(Ordering::SeqCst), BOOST_NONE, "switched={switched}: worker 2 not raised");
            // A waiter that looked after the switch raises worker 3, which makes `p` now.
            assert!(raised.iter().all(|&i| switched && i == 3), "switched={switched}: {raised:?}");
            assert_eq!(did, !raised.is_empty());
            assert_eq!(p.maker.load(Ordering::Acquire), if switched { worker_id(3) } else { 0 });
            marks.iter().for_each(|m| m.store(BOOST_NONE, Ordering::SeqCst));
        }
        // Made before the first look: nothing to raise.
        let p = pending("pixel", "made");
        p.maker.store(worker_id(1), Ordering::Release);
        let _ = p.made.set(None);
        assert!(!boost_maker_in(&p, &locks, &marks, |_| panic!("made already")));
        // Past the slots: never raised.
        let past = pending("pixel", "past the slots");
        past.maker.store(worker_id(9), Ordering::Release);
        assert!(!boost_maker_in(&past, &locks, &marks, |_| panic!("no slot, no raise")));
    }

    /// A pipeline a draw asked for while it was still queued: a thread that
    /// waited for it from then (`wait_budgeted`, [`until_made`]) found no
    /// maker to raise, and might not wake again before it is made. The
    /// worker that takes it raises itself, once; the waiter then leaves it.
    #[test]
    fn a_worker_raises_itself_for_a_pipeline_asked_for_before_it_took_it() {
        let locks = [const { Mutex::new(()) }; 4];
        let boosted = [const { AtomicU8::new(BOOST_NONE) }; 4];
        let mut queue = Queue::new();
        let [asked, unasked] = [pending("pixel", "asked"), pending("vertex", "unasked")];
        // As `ready` does: the ask is marked, then the pipeline queued.
        asked.asked.store(7, Ordering::Relaxed);
        assert_eq!(queue.push(&unasked, QUEUED), Some(true));
        assert_eq!(queue.push(&asked, REQUESTED), Some(true));
        // A waiter now finds no maker.
        assert_eq!(boost_target(asked.maker.load(Ordering::Acquire), false), None);

        let first = queue.pop(2).unwrap();
        assert!(Arc::ptr_eq(&first, &asked));
        let mut raises = 0;
        assert!(
            boost_on_pop(&locks[2], &boosted[2], &first, || {
                raises += 1;
                true
            }),
            "raised at the pop"
        );
        assert_eq!(raises, 1);
        assert_eq!(boosted[2].load(Ordering::SeqCst), BOOST_RAISED);
        // The waiter's next look finds it raised already, and leaves it.
        assert_eq!(boost_target(first.maker.load(Ordering::Acquire), false), Some(2));
        assert!(!boost_maker_in(&first, &locks, &boosted, |_| panic!("raised already")));
        // Set back after it, as after a waiter's raise.
        assert_eq!(after_made(&locks[2], &boosted[2], Some(false)), None);
        assert_eq!(boosted[2].load(Ordering::SeqCst), BOOST_NONE);

        // One nothing asked for keeps the worker where it is.
        let second = queue.pop(1).unwrap();
        assert!(Arc::ptr_eq(&second, &unasked));
        assert!(!boost_on_pop(&locks[1], &boosted[1], &second, || panic!("not asked for")));
        assert_eq!(boosted[1].load(Ordering::SeqCst), BOOST_NONE);
    }

    /// The warm manifest passes a pipeline over for its blob (`warming`
    /// decided while nothing had asked for it); a draw that asks before it is
    /// released makes the release refuse, and the pipeline is made, not left
    /// unmade for the draw waiting for it.
    #[test]
    fn a_pipeline_the_manifest_passes_over_is_made_if_a_draw_asks_meanwhile() {
        let p = pending("pixel", "warm");
        let warming = p.needs_blob_only(false);
        assert!(warming);
        let skip = super::super::manifest::warm_decision(super::super::manifest::Mode::On, warming, true, true)
            == super::super::manifest::Warm::Skip;
        assert!(skip);
        // A draw asks after the decision ([`ready`]).
        p.asked.store(3, Ordering::Relaxed);
        let made = warm_or_make(
            skip,
            || panic!("passed over undescribed"),
            || p.release_if_unasked(false),
            || Some("host pipeline"),
        );
        assert_eq!(made, Some(Some("host pipeline")));
        assert!(!p.warmed.load(Ordering::Relaxed), "not released");

        // Nothing asked: released, nothing made.
        let q = pending("pixel", "warm unasked");
        let made = warm_or_make(true, || panic!("undescribed"), || q.release_if_unasked(false), || -> Option<&str> {
            panic!("not made")
        });
        assert_eq!(made, None);
        assert!(q.warmed.load(Ordering::Relaxed));
        assert_eq!(q.queue_state.load(Ordering::Relaxed), NOT_QUEUED);

        // Passed over for its blob on disk without the manifest: the same.
        let r = pending("pixel", "on disk");
        let made = warm_or_make(
            false,
            || {
                r.asked.store(4, Ordering::Relaxed);
                (None, true)
            },
            || r.release_if_unasked(false),
            || Some("host pipeline"),
        );
        assert_eq!(made, Some(Some("host pipeline")));
        // Made or refused without being passed over: as described.
        assert_eq!(warm_or_make(false, || (Some(1), false), || panic!("no release"), || panic!("no remake")), Some(Some(1)));
        assert_eq!(warm_or_make(false, || (None::<u8>, false), || panic!("no release"), || panic!("no remake")), Some(None));
    }

    /// A pipeline passed over counts as passed over (and as skipped by the
    /// manifest, if it was) only once released: refused because a draw asked
    /// meanwhile, it is made after all and counted by neither.
    #[test]
    fn a_pipeline_passed_over_is_counted_only_once_released() {
        for (skip, released, expected) in [
            (true, true, (true, true)),
            (false, true, (true, false)),
            (true, false, (false, false)),
            (false, false, (false, false)),
        ] {
            assert_eq!(passed_over_counted(skip, released), expected, "skip={skip} released={released}");
        }
        // Refused, then made: `warm_or_make` returns what it made, so
        // `Pending::make` never reaches the count.
        let p = pending("pixel", "refused then made");
        p.asked.store(1, Ordering::Relaxed);
        assert_eq!(warm_or_make(true, || panic!("undescribed"), || p.release_if_unasked(false), || Some(1)), Some(Some(1)));
    }

    /// One kept resident (the world's load, `LARP_KEEP_WORLD_LOAD`, or any
    /// other reason) is not made only for its blob, so the manifest never
    /// passes it over unless the commit guard clears retention.
    #[test]
    fn a_kept_pipeline_is_never_passed_over_by_the_manifest() {
        use super::super::manifest::{Mode, Warm, warm_decision};
        let p = pending("pixel", "world load");
        p.world.store(true, Ordering::Relaxed);
        let kept = kept_under_commit_guard(p.world.load(Ordering::Relaxed), false);
        assert!(!p.needs_blob_only(kept));
        for mode in [Mode::Off, Mode::On, Mode::Verify] {
            assert_eq!(warm_decision(mode, p.needs_blob_only(kept), true, true), Warm::Normal, "{mode:?}");
        }
        let under_pressure = kept_under_commit_guard(p.world.load(Ordering::Relaxed), true);
        assert!(p.needs_blob_only(under_pressure));
        assert_eq!(warm_decision(Mode::On, p.needs_blob_only(under_pressure), true, true), Warm::Skip);
    }

    #[test]
    fn a_popped_pipeline_names_its_worker_until_it_is_done() {
        let mut queue = Queue::new();
        let [v, c] = [pending("vertex", "v"), pending("compute", "c")];
        for p in [&v, &c] {
            assert_eq!(queue.push(p, QUEUED), Some(true));
        }
        assert_eq!(v.maker.load(Ordering::Acquire), 0);
        let first = queue.pop(3).unwrap();
        assert!(Arc::ptr_eq(&first, &c));
        assert_eq!(c.maker.load(Ordering::Acquire), 4);
        assert_eq!(boost_target(c.maker.load(Ordering::Acquire), false), Some(3));
        {
            let _making = Making::new(&c.maker, worker_id(3));
        }
        assert_eq!(c.maker.load(Ordering::Acquire), 0);
        // Cleared on a panic out of `make` too.
        let second = queue.pop(0).unwrap();
        assert_eq!(second.maker.load(Ordering::Acquire), worker_id(0));
        let unwound = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _making = Making::new(&second.maker, worker_id(0));
            panic!("make failed");
        }));
        assert!(unwound.is_err());
        assert_eq!(v.maker.load(Ordering::Acquire), 0);
    }

    /// A worker that released its pipeline unasked ([`Pending::release_if_unasked`])
    /// can see it asked for, queued and taken by another worker before its
    /// own guard drops: the guard leaves the new worker's id, so a thread
    /// waiting for the pipeline raises the worker that makes it.
    #[test]
    fn a_departing_worker_clears_only_its_own_maker() {
        let mut queue = Queue::new();
        let p = pending("pixel", "released and taken again");
        assert_eq!(queue.push(&p, QUEUED), Some(true));
        let taken = queue.pop(2).unwrap();
        {
            let _making = Making::new(&taken.maker, worker_id(2));
            assert!(taken.release_if_unasked(false));
            taken.asked.store(5, Ordering::Relaxed);
            assert_eq!(queue.push(&taken, REQUESTED), Some(true));
            let again = queue.pop(5).unwrap();
            assert!(Arc::ptr_eq(&again, &taken));
        }
        assert_eq!(taken.maker.load(Ordering::Acquire), worker_id(5), "the successor's id is kept");
        assert_eq!(boost_target(taken.maker.load(Ordering::Acquire), false), Some(5));
        // The successor's own guard clears it.
        drop(Making::new(&taken.maker, worker_id(5)));
        assert_eq!(taken.maker.load(Ordering::Acquire), 0);
    }

    #[test]
    fn dropped_frame_state_transitions_across_same_and_next_frame() {
        let b = Some(Duration::from_millis(8));

        // 1. A pipeline that finishes within its budgeted wait keeps `NO_DROPPED_FRAME`.
        let fast = pending("vertex", "v_fast");
        let mut waited = 0usize;
        assert_eq!(
            run_budgeted_wait(
                fast.lasting(),
                fast.base.is_some(),
                &fast.dropped_frame,
                10,
                b,
                false,
                |_| waited += 1,
                || true,
            ),
            BudgetedWait::Wait(Duration::from_millis(8))
        );
        assert_eq!(waited, 1);
        assert_eq!(fast.dropped_frame.load(Ordering::Acquire), NO_DROPPED_FRAME);

        // 2. First miss on frame 10 records `10`; same-frame repeat returns
        //    `SkipInFlight` without re-waiting; next frame escalates to
        //    `DefaultPath` (#335).
        let slow = pending("vertex", "v_slow");
        let mut wait_calls = 0usize;
        assert_eq!(
            run_budgeted_wait(
                slow.lasting(),
                slow.base.is_some(),
                &slow.dropped_frame,
                10,
                b,
                false,
                |_| wait_calls += 1,
                || false,
            ),
            BudgetedWait::Wait(Duration::from_millis(8))
        );
        assert_eq!(wait_calls, 1);
        assert_eq!(slow.dropped_frame.load(Ordering::Acquire), 10);

        // Same-frame repeat skips immediately (0 us, wait_fn not called).
        assert_eq!(
            run_budgeted_wait(
                slow.lasting(),
                slow.base.is_some(),
                &slow.dropped_frame,
                10,
                b,
                false,
                |_| wait_calls += 1,
                || false,
            ),
            BudgetedWait::SkipInFlight
        );
        assert_eq!(wait_calls, 1);

        // Strictly later frame escalates to DefaultPath (#335).
        assert_eq!(
            run_budgeted_wait(
                slow.lasting(),
                slow.base.is_some(),
                &slow.dropped_frame,
                11,
                b,
                false,
                |_| wait_calls += 1,
                || false,
            ),
            BudgetedWait::DefaultPath
        );
        assert_eq!(wait_calls, 1);

        // 3. Frame 0 transitions cleanly out of `NO_DROPPED_FRAME` without
        //    sentinel collision: repeat on 0 skips, frame 1 escalates.
        let zero = pending("vertex", "v_zero");
        let mut zero_waits = 0usize;
        assert_eq!(
            run_budgeted_wait(
                zero.lasting(),
                zero.base.is_some(),
                &zero.dropped_frame,
                0,
                b,
                false,
                |_| zero_waits += 1,
                || false,
            ),
            BudgetedWait::Wait(Duration::from_millis(8))
        );
        assert_eq!(zero_waits, 1);
        assert_eq!(zero.dropped_frame.load(Ordering::Acquire), 0);
        assert_eq!(
            run_budgeted_wait(
                zero.lasting(),
                zero.base.is_some(),
                &zero.dropped_frame,
                0,
                b,
                false,
                |_| zero_waits += 1,
                || false,
            ),
            BudgetedWait::SkipInFlight
        );
        assert_eq!(
            run_budgeted_wait(
                zero.lasting(),
                zero.base.is_some(),
                &zero.dropped_frame,
                1,
                b,
                false,
                |_| zero_waits += 1,
                || false,
            ),
            BudgetedWait::DefaultPath
        );
        assert_eq!(zero_waits, 1);
    }

    #[test]
    fn out_of_order_budget_misses_preserve_latest_frame() {
        let b = Some(Duration::from_millis(8));

        // Scenario 1: later frame (12) drops first, then a delayed concurrent
        // miss from earlier frame (11) arrives second. The marker must keep 12
        // so repeats in frame 12 (and 11) still skip instead of escalating to
        // same-frame `DefaultPath`, while strictly later frame 13 retries.
        let p = pending("vertex", "v_race_12_11");
        record_budget_miss(&p.dropped_frame, 12);
        assert_eq!(p.dropped_frame.load(Ordering::Acquire), 12);
        record_budget_miss(&p.dropped_frame, 11);
        assert_eq!(p.dropped_frame.load(Ordering::Acquire), 12);

        let mut wait_calls = 0usize;
        assert_eq!(
            run_budgeted_wait(
                p.lasting(),
                p.base.is_some(),
                &p.dropped_frame,
                12,
                b,
                false,
                |_| wait_calls += 1,
                || false,
            ),
            BudgetedWait::SkipInFlight
        );
        assert_eq!(
            run_budgeted_wait(
                p.lasting(),
                p.base.is_some(),
                &p.dropped_frame,
                11,
                b,
                false,
                |_| wait_calls += 1,
                || false,
            ),
            BudgetedWait::SkipInFlight
        );
        assert_eq!(
            run_budgeted_wait(
                p.lasting(),
                p.base.is_some(),
                &p.dropped_frame,
                13,
                b,
                false,
                |_| wait_calls += 1,
                || false,
            ),
            BudgetedWait::DefaultPath
        );
        assert_eq!(wait_calls, 0);

        // Scenario 2: frame 12 drops first, concurrent frame 13 drops next,
        // then a delayed frame 12 report arrives. The marker must advance to
        // and stay at 13 so frame 13 repeats still skip, while frame 14 retries.
        let q = pending("vertex", "v_race_12_13_12");
        record_budget_miss(&q.dropped_frame, 12);
        assert_eq!(q.dropped_frame.load(Ordering::Acquire), 12);
        record_budget_miss(&q.dropped_frame, 13);
        assert_eq!(q.dropped_frame.load(Ordering::Acquire), 13);
        record_budget_miss(&q.dropped_frame, 12);
        assert_eq!(q.dropped_frame.load(Ordering::Acquire), 13);

        assert_eq!(
            run_budgeted_wait(
                q.lasting(),
                q.base.is_some(),
                &q.dropped_frame,
                13,
                b,
                false,
                |_| wait_calls += 1,
                || false,
            ),
            BudgetedWait::SkipInFlight
        );
        assert_eq!(
            run_budgeted_wait(
                q.lasting(),
                q.base.is_some(),
                &q.dropped_frame,
                12,
                b,
                false,
                |_| wait_calls += 1,
                || false,
            ),
            BudgetedWait::SkipInFlight
        );
        assert_eq!(
            run_budgeted_wait(
                q.lasting(),
                q.base.is_some(),
                &q.dropped_frame,
                14,
                b,
                false,
                |_| wait_calls += 1,
                || false,
            ),
            BudgetedWait::DefaultPath
        );
        assert_eq!(wait_calls, 0);
    }

    #[test]
    fn peek_returns_none_without_side_effects_on_cold_pipeline() {
        let p = pending("vertex", "v_cold");
        assert!(peek(&p).is_none());
        assert_eq!(p.asked.load(Ordering::Relaxed), u64::MAX);
        assert_eq!(p.queue_state.load(Ordering::Relaxed), NOT_QUEUED);
        assert_eq!(p.dropped_frame.load(Ordering::Relaxed), u64::MAX);
    }

    #[test]
    fn frame_budget_exhausts_within_frame_and_resets_next_frame() {
        let spent: Mutex<FrameSpent> = Mutex::new((None, Duration::ZERO));
        let budget = Duration::from_millis(8);
        let mut ran = 0usize;

        // First caller sleeps past the budget, exhausting frame 100.
        run_with_frame_budget(&spent, budget, 100, |left| {
            assert_eq!(left, budget);
            ran += 1;
            std::thread::sleep(Duration::from_millis(12));
        });
        assert_eq!(ran, 1);

        // Second caller in the same frame sees zero remaining budget and skips closure.
        run_with_frame_budget(&spent, budget, 100, |_| {
            ran += 1;
        });
        assert_eq!(ran, 1);

        // Concurrent caller while budget is held by another thread also skips immediately.
        {
            let mut guard = spent.lock().unwrap();
            *guard = (Some(101), budget);
        }
        run_with_frame_budget(&spent, budget, 101, |_| {
            ran += 1;
        });
        assert_eq!(ran, 1);

        // Next frame resets the shared budget cleanly.
        run_with_frame_budget(&spent, budget, 102, |left| {
            assert_eq!(left, budget);
            ran += 1;
        });
        assert_eq!(ran, 2);
    }

    #[test]
    fn keep_compute_switch_parsing_defaults_to_all_and_accepts_dispatched() {
        use std::ffi::OsStr;
        let parse = |v: Option<&str>| parse_keep_compute(v.map(OsStr::new));

        for all in [None, Some(""), Some("  "), Some("all"), Some(" ALL "), Some("0"), Some("1"), Some("bogus")] {
            assert_eq!(parse(all), KeepCompute::All, "{all:?} must keep all compute pipelines");
        }
        for dispatched in ["dispatched", "DISPATCHED", " dispatched ", "Dispatched\r"] {
            assert_eq!(
                parse(Some(dispatched)),
                KeepCompute::Dispatched,
                "{dispatched:?} must enable selective compute retention"
            );
        }
        #[cfg(windows)]
        {
            use std::os::windows::ffi::OsStringExt;
            let non_utf16 = std::ffi::OsString::from_wide(&[0x64, 0xD800]);
            assert_eq!(parse_keep_compute(Some(&non_utf16)), KeepCompute::All);
        }
    }

    #[test]
    fn keep_compute_falls_back_to_all_when_history_empty_or_full_wait_disabled() {
        let empty = HashSet::new();
        let populated = HashSet::from(["aa11".to_owned()]);

        // Default `All` always keeps every compute pipeline.
        assert!(keep_compute_for(KeepCompute::All, true, &populated, "aa11"));
        assert!(keep_compute_for(KeepCompute::All, true, &populated, "unseen"));
        assert!(keep_compute_for(KeepCompute::All, false, &populated, "unseen"));

        // `Dispatched` falls back to keeping all when history is empty (missing/empty/corrupt).
        assert!(keep_compute_for(KeepCompute::Dispatched, true, &empty, "unseen"));

        // `Dispatched` falls back to keeping all when full wait (`waits_for_all`) is disabled.
        assert!(keep_compute_for(KeepCompute::Dispatched, false, &populated, "aa11"));
        assert!(keep_compute_for(KeepCompute::Dispatched, false, &populated, "unseen"));

        // `Dispatched` with full wait and populated history retains only previously dispatched keys.
        assert!(keep_compute_for(KeepCompute::Dispatched, true, &populated, "aa11"));
        assert!(!keep_compute_for(KeepCompute::Dispatched, true, &populated, "unseen"));
    }

    #[test]
    fn keep_compute_dispatched_warms_drops_unseen_and_reloads_on_demand() {
        use super::super::manifest::{Mode, Warm, warm_decision};

        let dispatched_pso = pending("compute", "compute-dispatched");
        let unseen_cold = pending("compute", "compute-unseen-cold");
        let unseen_warm = pending("compute", "compute-unseen-warm");
        let unseen_raced = pending("compute", "compute-unseen-raced");
        let history = HashSet::from([dispatched_pso.key().to_owned()]);

        // 1. Previously dispatched compute PSO stays resident (never blob-only or skipped).
        let keep_dispatched = keep_compute_for(KeepCompute::Dispatched, true, &history, dispatched_pso.key());
        assert!(keep_dispatched);
        assert!(!dispatched_pso.needs_blob_only(keep_dispatched));
        assert_eq!(warm_decision(Mode::On, dispatched_pso.needs_blob_only(keep_dispatched), true, true), Warm::Normal);
        dispatched_pso.queue_state.store(MAKING, Ordering::Relaxed);
        assert!(!dispatched_pso.release_if_unasked(keep_dispatched));

        // 2. Unseen compute PSO without blob on disk compiles for its blob and is then released.
        let keep_cold = keep_compute_for(KeepCompute::Dispatched, true, &history, unseen_cold.key());
        assert!(!keep_cold);
        assert!(unseen_cold.needs_blob_only(keep_cold));
        unseen_cold.queue_state.store(MAKING, Ordering::Relaxed);
        let warmed = warm_or_make(
            false,
            || (Some("compiled-for-blob"), false),
            || panic!("compiled path releases after warm_or_make"),
            || panic!("no remake"),
        );
        assert_eq!(warmed, Some(Some("compiled-for-blob")));
        assert!(unseen_cold.release_if_unasked(keep_cold), "unseen compute PSO must drop after blob warmup");
        assert!(unseen_cold.warmed.load(Ordering::Relaxed));
        assert_eq!(unseen_cold.queue_state.load(Ordering::Relaxed), NOT_QUEUED);
        assert!(queue_skips_warmed(unseen_cold.warmed.load(Ordering::Relaxed), unseen_cold.world.load(Ordering::Relaxed)));

        // 3. Unseen compute PSO on a warm run with blob on disk is passed over and dropped without compiling.
        let keep_warm = keep_compute_for(KeepCompute::Dispatched, true, &history, unseen_warm.key());
        assert!(!keep_warm);
        let warming = unseen_warm.needs_blob_only(keep_warm);
        assert!(warming);
        let skip = warm_decision(Mode::On, warming, true, true) == Warm::Skip;
        assert!(skip);
        unseen_warm.queue_state.store(MAKING, Ordering::Relaxed);
        let skipped = warm_or_make(
            skip,
            || panic!("warm manifest hit must not compile or describe"),
            || unseen_warm.release_if_unasked(keep_warm),
            || -> Option<&str> { panic!("unasked compute PSO must not remake") },
        );
        assert_eq!(skipped, None);
        assert!(unseen_warm.warmed.load(Ordering::Relaxed));
        assert_eq!(unseen_warm.queue_state.load(Ordering::Relaxed), NOT_QUEUED);

        // 4. Runtime dispatch of a released unseen compute PSO re-queues, never drops on budget,
        //    and reloads cleanly from its warm blob without releasing again.
        unseen_warm.asked.store(42, Ordering::Relaxed);
        assert!(unseen_warm.lasting(), "compute dispatches are lasting and never dropped on budget");
        assert_eq!(
            budgeted_wait(unseen_warm.lasting(), false, NO_DROPPED_FRAME, 42, Some(Duration::from_millis(8)), false),
            BudgetedWait::DefaultPath
        );
        let mut queue = Queue::new();
        assert_eq!(queue.push(&unseen_warm, REQUESTED), Some(true));
        let popped = queue.pop(0).expect("requested compute PSO must pop");
        assert!(Arc::ptr_eq(&popped, &unseen_warm));
        assert!(!unseen_warm.needs_blob_only(keep_warm), "asked compute PSO is no longer blob-only");
        assert_eq!(warm_decision(Mode::On, unseen_warm.needs_blob_only(keep_warm), true, true), Warm::Normal);
        assert!(!unseen_warm.release_if_unasked(keep_warm), "asked compute PSO must stay resident after reload");

        // 5. Runtime dispatch racing a manifest skip refuses release and reloads immediately.
        let keep_raced = keep_compute_for(KeepCompute::Dispatched, true, &history, unseen_raced.key());
        assert!(!keep_raced);
        unseen_raced.queue_state.store(MAKING, Ordering::Relaxed);
        unseen_raced.asked.store(43, Ordering::Relaxed);
        let reloaded = warm_or_make(
            true,
            || panic!("skipped before ask"),
            || unseen_raced.release_if_unasked(keep_raced),
            || Some("reloaded-from-blob"),
        );
        assert_eq!(reloaded, Some(Some("reloaded-from-blob")));
        assert!(!unseen_raced.warmed.load(Ordering::Relaxed));
    }
}

#[cfg(test)]
mod guard_and_glass_tests {
    use super::{MAX_SLOTS, fault_access_kind, glass_skipped, guard_for, is_guarded_fault};
    use windows_sys::Win32::Foundation::{EXCEPTION_ACCESS_VIOLATION, EXCEPTION_BREAKPOINT};
    use windows_sys::Win32::System::Diagnostics::Debug::EXCEPTION_RECORD;

    const AMDXC: (u64, u64) = (0x7ff0_0000_0000, 0x7ff0_0100_0000);

    fn access_violation(access: usize, address: usize) -> EXCEPTION_RECORD {
        let mut record = EXCEPTION_RECORD {
            ExceptionCode: EXCEPTION_ACCESS_VIOLATION,
            NumberParameters: 2,
            ..Default::default()
        };
        record.ExceptionInformation[0] = access;
        record.ExceptionInformation[1] = address;
        record
    }

    #[test]
    fn low_page_writes_and_rdna2_indexed_null_write_match_the_compiler_guard() {
        let matches = |access, address| is_guarded_fault(&access_violation(access, address), AMDXC.0 + 0xd5aab0, AMDXC, 0);
        // Documented guarded signatures: near-null low-page writes and RDNA2 indexed-null write.
        assert!(matches(1, 0), "null write");
        assert!(matches(1, 0xffff), "last low-page write");
        assert!(matches(1, 0x2000_000c), "documented RDNA2 indexed-null write");

        // Non-read/write access types on low pages and any non-write at 0x2000000c must pass through.
        assert!(!matches(8, 8), "execution fault in low page");
        assert!(!matches(2, 8), "unknown access type in low page");
        assert!(!matches(0, 0x2000_000c), "read at documented RDNA2 address");
        assert!(!matches(8, 0x2000_000c), "execution fault at documented RDNA2 address");
        assert!(!matches(2, 0x2000_000c), "unknown access type at documented RDNA2 address");

        // Unrelated addresses (including neighbors of both signatures and heap addresses) must pass through.
        assert!(!matches(1, 0x1_0000), "first address outside the low pages");
        assert!(!matches(1, 0x2000_0000), "page base of documented RDNA2 address");
        assert!(!matches(1, 0x2000_000b), "byte before documented RDNA2 address");
        assert!(!matches(1, 0x2000_000d), "byte after documented RDNA2 address");
        assert!(!matches(1, 0x1234_5678), "unrelated heap write");
        assert!(!matches(1, usize::MAX), "unrelated high write");
    }

    #[test]
    fn near_null_reads_match_compiler_guard_and_exclude_execute_and_high_reads() {
        let matches = |access, address| is_guarded_fault(&access_violation(access, address), AMDXC.0 + 0xd5aab0, AMDXC, 0);
        // Near-null low-page reads must be caught just like near-null writes.
        assert!(matches(0, 0), "null read");
        assert!(matches(0, 8), "near-null read");
        assert!(matches(0, 0xffff), "last low-page read");

        // Execution faults, unknown access types, and reads outside the low pages must pass through.
        assert!(!matches(8, 0), "execution fault at null");
        assert!(!matches(8, 8), "execution fault in low page");
        assert!(!matches(8, 0xffff), "execution fault at last low-page byte");
        assert!(!matches(2, 8), "unknown access type in low page");
        assert!(!matches(0, 0x1_0000), "first read outside the low pages");
        assert!(!matches(0, 0x2000_000c), "read at documented RDNA2 address");
        assert!(!matches(0, 0x1234_5678), "unrelated heap read");
        assert!(!matches(0, usize::MAX), "unrelated high read");
    }

    #[test]
    fn guarded_faults_require_an_access_violation_in_amdxc_on_a_guarded_worker() {
        let rip = AMDXC.1 - 1;
        for (access, addr) in [(0, 8), (1, 8), (1, 0x2000_000c)] {
            let mut record = access_violation(access, addr);
            assert!(is_guarded_fault(&record, AMDXC.0, AMDXC, 0), "access={access} addr={addr:#x} at module start");
            assert!(is_guarded_fault(&record, rip, AMDXC, MAX_SLOTS - 1), "access={access} addr={addr:#x} at last valid slot");
            assert!(!is_guarded_fault(&record, AMDXC.0 - 1, AMDXC, 0), "access={access} addr={addr:#x} RIP before amdxc");
            assert!(!is_guarded_fault(&record, AMDXC.1, AMDXC, 0), "access={access} addr={addr:#x} RIP at amdxc end");
            assert!(!is_guarded_fault(&record, rip, (0, 0), 0), "access={access} addr={addr:#x} empty amdxc range");
            assert!(!is_guarded_fault(&record, rip, AMDXC, MAX_SLOTS), "access={access} addr={addr:#x} slot past max");
            assert!(!is_guarded_fault(&record, rip, AMDXC, usize::MAX), "access={access} addr={addr:#x} non-worker thread");
            record.ExceptionCode = EXCEPTION_BREAKPOINT;
            assert!(!is_guarded_fault(&record, rip, AMDXC, 0), "access={access} addr={addr:#x} non-AV exception");
            record.ExceptionCode = EXCEPTION_ACCESS_VIOLATION;
            record.NumberParameters = 1;
            assert!(!is_guarded_fault(&record, rip, AMDXC, 0), "access={access} addr={addr:#x} insufficient parameters");
        }
    }

    #[test]
    fn fault_access_kind_labels_windows_access_violation_codes() {
        assert_eq!(fault_access_kind(0), "read");
        assert_eq!(fault_access_kind(1), "write");
        assert_eq!(fault_access_kind(8), "execute");
        assert_eq!(fault_access_kind(2), "unknown");
        assert_eq!(fault_access_kind(usize::MAX), "unknown");
    }

    /// The guard: on x86_64 only, as the variable says, else as the AMD
    /// defaults say (off).
    #[test]
    fn the_guard_follows_the_variable_else_the_amd_defaults() {
        assert!(guard_for(Some(true), true));
        assert!(!guard_for(Some(false), true));
        assert!(!guard_for(None, true));
        assert!(!guard_for(Some(true), false));
    }

    /// The glass prepass: an on word keeps it, an off word leaves it out,
    /// unset leaves it to where AMD's Windows compiler runs.
    #[test]
    fn the_glass_prepass_is_kept_by_an_on_word() {
        assert!(!glass_skipped(Some(true), || unreachable!()));
        assert!(glass_skipped(Some(false), || unreachable!()));
        assert!(glass_skipped(None, || true));
        assert!(!glass_skipped(None, || false));
    }
}

#[cfg(test)]
mod leave_out_tests {
    use super::parse_leave_out;

    #[test]
    fn parses_prefixed_and_unprefixed_hashes_case_insensitively() {
        let (hashes, invalid) = parse_leave_out(Some(
            " 0xC10E7D95D8266D2A, 0X43FC2AF1F70920F1, c10e7d95d8266d2a, ",
        ));
        assert_eq!(hashes, [
            "c10e7d95d8266d2a",
            "43fc2af1f70920f1",
        ]);
        assert!(invalid.is_empty());
    }

    #[test]
    fn reports_non_hash_tokens_and_ignores_empty_entries() {
        let (hashes, invalid) = parse_leave_out(Some(" , all,not-a-hash,0x,1234, "));
        assert!(hashes.is_empty());
        assert_eq!(invalid, ["all", "not-a-hash", "0x", "1234"]);
        assert_eq!(parse_leave_out(None), (Vec::new(), Vec::new()));
        assert_eq!(parse_leave_out(Some(" , ")), (Vec::new(), Vec::new()));
    }
}
