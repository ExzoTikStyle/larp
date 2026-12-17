//! The warm manifest: for each title pipeline made in an earlier run of a
//! compatible core build, the per-pipeline scope hash and the name of its blob
//! on disk (`super::blobs::name`), so that a start after the first passes over
//! a pipeline made only for its blob (`super::make`, `Pending::make`) without
//! translating its shaders or describing its host pipeline (`HostPipeline::new`)
//! to learn that name.
//!
//! A blob's name is a hash of the host description. Its header ([`Parts`])
//! tracks global core inputs (`larp_shader::sources()`, [`PIPELINE_SOURCES`],
//! `Cargo.lock`, and the `rustc` version, the build configuration
//! (`LARP_BUILD_CONFIG`), [`translation_settings`], replacement mode/open
//! status, driver and host capabilities, static samplers, D3D12 DLLs, and
//! global switches), while each entry also carries
//! its own per-pipeline [`SCOPE`]-byte [`entry_scope`] (per-shader `rules_for`,
//! per-shader replacement content identity, and `emit/rect.rs` when the
//! pipeline uses rectangle geometry synthesis). Changes to optional shader
//! subsystems, per-hash tables, replacement shaders, or `emit/rect.rs` thus
//! invalidate and re-describe only the affected pipelines instead of dropping
//! the entire manifest.
//!
//! Per-identity files, `warm-manifest-v2-<id>.bin` beside the blobs (with read
//! fallback from legacy `warm-manifest-v2.bin`): [`MAGIC`], the identity (32 bytes),
//! then two length-prefixed (`u32` LE) sorted tables:
//! `entry_count` 48-byte pipeline records (title pipeline key 16 B,
//! [`entry_scope`] 16 B, blob name 16 B) and `facts_count` 46-byte shader
//! fact records (container BLAKE3 32 B, `has_code` 1 B, `code_len` 4 B,
//! `code_hash` 8 B, `ProgramFacts` bits 1 B) so warm lookups skip `XBCH`
//! decompression and GFX10 ISA scanning. Each manifest is written
//! whole, to a temporary name renamed over it, by whoever saves
//! the list of creations (`super::blobs::save_created`), when something changed,
//! retaining up to the [`MAX_MANIFESTS`] most recently used identities on disk.
//!
//! `LARP_WARM_MANIFEST` (read as `larp_core::switch::word_in` reads a word):
//! unset, empty, `1`, `on`, `true` or `yes` on; `0`, `off`, `false` or `no`
//! off; `verify` makes each pipeline the manifest would pass over anyway and
//! warns of an entry whose name differs. Any other value warns and is on. Off
//! with the blobs off (`LARP_PIPELINE_BLOBS=0`) or kept in process.

use std::collections::HashMap;
use std::ffi::{OsStr, OsString};
use std::fs::File;
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

const FILE: &str = "warm-manifest-v2.bin";
const IDENTITY_FILE_PREFIX: &str = "warm-manifest-v2-";
const IDENTITY_FILE_SUFFIX: &str = ".bin";
const IDENTITY_FILE_HEX_BYTES: usize = 8;
/// Maximum number of per-identity warm manifests retained on disk
/// (including the active run's manifest).
const MAX_MANIFESTS: usize = 16;
const MAGIC: &[u8; 8] = b"VICMAN02";
/// The first of the identity's parts: a change of the format or of what a
/// name follows from changes it.
const VERSION: &[u8] = b"warm-manifest-v2";
const IDENTITY: usize = 32;
const SCOPE: usize = 16;
const HEADER: usize = MAGIC.len() + IDENTITY;
const RECORD: usize = 16 + SCOPE + 16;
const FACT_RECORD: usize = 32 + 1 + 4 + 8 + 1;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DiskSource {
    Identity,
    Legacy,
    None,
    Stale,
    Unreadable,
}

impl DiskSource {
    fn label(self) -> &'static str {
        match self {
            Self::Identity => "this build's",
            Self::Legacy => "legacy",
            Self::None => "none",
            Self::Stale => "another build's, kept alongside the new one",
            Self::Unreadable => "unreadable",
        }
    }
}

struct DiskManifest {
    entries: Entries,
    facts: ShaderFacts,
    source: DiskSource,
}

fn empty_disk(source: DiskSource) -> DiskManifest {
    DiskManifest {
        entries: Entries::new(),
        facts: ShaderFacts::new(),
        source,
    }
}

/// Per-identity manifest path under `dir` using the 64-bit prefix of `identity`.
/// [`decode_full`] still verifies all [`IDENTITY`] bytes in the file header.
fn identity_path(dir: &Path, identity: &[u8; IDENTITY]) -> PathBuf {
    use std::fmt::Write;
    let mut name = String::with_capacity(
        IDENTITY_FILE_PREFIX.len() + IDENTITY_FILE_HEX_BYTES * 2 + IDENTITY_FILE_SUFFIX.len(),
    );
    name.push_str(IDENTITY_FILE_PREFIX);
    for b in &identity[..IDENTITY_FILE_HEX_BYTES] {
        let _ = write!(name, "{b:02x}");
    }
    name.push_str(IDENTITY_FILE_SUFFIX);
    dir.join(name)
}

fn is_identity_manifest_name(name: &str) -> bool {
    let Some(hex) = name
        .strip_prefix(IDENTITY_FILE_PREFIX)
        .and_then(|rest| rest.strip_suffix(IDENTITY_FILE_SUFFIX))
    else {
        return false;
    };
    hex.len() == IDENTITY_FILE_HEX_BYTES * 2
        && hex.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

fn touch_modified(path: &Path) {
    if let Ok(file) = std::fs::OpenOptions::new().write(true).open(path) {
        let _ = file.set_modified(std::time::SystemTime::now());
    }
}

fn other_identity_manifest_meta(
    entry: &std::fs::DirEntry,
    own_name: Option<&OsStr>,
) -> Option<std::fs::Metadata> {
    let file_name = entry.file_name();
    if Some(file_name.as_os_str()) == own_name
        || !file_name.to_str().is_some_and(is_identity_manifest_name)
    {
        return None;
    }
    let meta = entry.metadata().ok()?;
    meta.is_file().then_some(meta)
}

fn has_other_identity_manifest(dir: &Path, own: &Path) -> bool {
    let own_name = own.file_name();
    let Ok(read) = std::fs::read_dir(dir) else {
        return false;
    };
    read.filter_map(Result::ok)
        .any(|entry| other_identity_manifest_meta(&entry, own_name).is_some())
}

fn load_from_dir(dir: &Path, identity: &[u8; IDENTITY]) -> DiskManifest {
    let path = identity_path(dir, identity);
    match std::fs::read(&path) {
        Ok(bytes) => match decode_full(&bytes, identity) {
            Some((entries, facts)) => {
                touch_modified(&path);
                DiskManifest { entries, facts, source: DiskSource::Identity }
            }
            None => empty_disk(DiskSource::Stale),
        },
        Err(e) if e.kind() == io::ErrorKind::NotFound => {
            let legacy = dir.join(FILE);
            match std::fs::read(&legacy) {
                Ok(bytes) => match decode_full(&bytes, identity) {
                    Some((entries, facts)) => DiskManifest { entries, facts, source: DiskSource::Legacy },
                    None => empty_disk(DiskSource::Stale),
                },
                Err(le) if le.kind() == io::ErrorKind::NotFound => {
                    let source = if has_other_identity_manifest(dir, &path) {
                        DiskSource::Stale
                    } else {
                        DiskSource::None
                    };
                    empty_disk(source)
                }
                Err(le) => {
                    tracing::warn!(error = %le, path = %legacy.display(), "pipeline warm manifest: not read, written anew");
                    empty_disk(DiskSource::Unreadable)
                }
            }
        }
        Err(e) => {
            tracing::warn!(error = %e, path = %path.display(), "pipeline warm manifest: not read, written anew");
            empty_disk(DiskSource::Unreadable)
        }
    }
}

/// Removes the oldest per-identity manifests past `max_kept` (including `own`).
fn prune_manifests(dir: &Path, own: &Path, max_kept: usize) {
    let keep_others = max_kept.saturating_sub(1);
    let own_name = own.file_name();
    let Ok(read) = std::fs::read_dir(dir) else {
        return;
    };
    let mut others: Vec<(std::time::SystemTime, OsString, PathBuf)> = read
        .filter_map(Result::ok)
        .filter_map(|entry| {
            let meta = other_identity_manifest_meta(&entry, own_name)?;
            let modified = meta.modified().unwrap_or(std::time::SystemTime::UNIX_EPOCH);
            Some((modified, entry.file_name(), entry.path()))
        })
        .collect();
    if others.len() <= keep_others {
        return;
    }
    others.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| b.1.cmp(&a.1)));
    for (_, _, path) in others.into_iter().skip(keep_others) {
        let _ = std::fs::remove_file(path);
    }
}

/// Variables of these names change nothing a blob's name follows from:
/// runtime knobs, scripted input (a path that a test harness gives each
/// run), logging, shader dumps, stall and crash diagnostics, and this switch itself.
const RUNTIME_ONLY: &[&str] = &[
    "LARP_PRELOAD",
    "LARP_KEEP_GRAPHICS_PIPELINES",
    "LARP_KEEP_DRAWN_PIPELINES",
    "LARP_KEEP_WORLD_LOAD",
    "LARP_KEEP_COMPUTE",
    "LARP_QUAD_PREWARM",
    "LARP_QUAD_VARIANT_WAIT",
    "LARP_PIPELINE_WAIT_MS",
    "LARP_PIPELINE_HOLD_PRIORITY",
    "LARP_PIPELINE_BLOBS_MEMORY_MB",
    // Host-only pipeline compile scheduling and post-warmup DXIL memory
    // release: neither alters shader translations or PSO descriptions, so A/B
    // toggling either keeps the warm manifest.
    "LARP_RELEASE_SHADER_CODE",
    "LARP_TITLE_COMPILE_LIMIT",
    "LARP_WORKER_STACK_MB",
    "LARP_LOG",
    "LARP_CARD_TIMES",
    "LARP_CARD_SPLIT",
    // Only sizes the host's own indirect clamp and command sequence.
    "LARP_INDIRECT_PARTS",
    "LARP_TRACY_FINE",
    "LARP_TRACY_WAIT",
    "LARP_ZONE_TRACE",
    "LARP_INPUT_SCRIPT",
    "LARP_WARM_MANIFEST",
    "LARP_TITLE_TEXTURES_IN_HEAPS",
    // Alias-pool sharing selects resource backing memory, independent of the PSO description.
    "LARP_ALIAS_SHARE",
    // Copy-list submission strategy only; it changes no pipeline description or translation.
    "LARP_COPY_ENHANCED_BARRIER",
    "LARP_ANTILAG2",
    "LARP_SWAP_BUFFERS",
    "LARP_EVEN_PACING",
    // Whether the driver's sleep runs before a game tick (`reflex`
    // `sleep_enabled`): when the CPU starts a frame, read nowhere else.
    "LARP_REFLEX_SLEEP",
    // Where a generated picture is inserted for 2x frame generation (`dlssfg`
    // `midframe_on`): when the GPU work of the next frame is split on the
    // single graphics queue. Present timing only; no pipeline's description
    // or translation follows from it.
    "LARP_FG_MIDFRAME",
    // Whether Streamline's swap chain presents on its own direct queue
    // (`slfg` `own_present_queue`): queue and present synchronization only;
    // no pipeline's description or translation follows from it.
    "LARP_SL_PRESENT_QUEUE",
    "LARP_SWEEP_SETTLE",
    "LARP_INLINE_SMALL_COPIES",
    "LARP_UMA_SINGLE_COPY",
    // How many unused mip levels are kept (`mips` `kept_cap`) and whether low
    // Windows commit headroom trims them and empty texture heaps
    // (`commit_pressure`): residency ceilings only. A texture is made with the
    // same description at any ceiling, so no pipeline's description or
    // translation follows from either.
    "LARP_KEPT_MIPS_MB",
    "LARP_COMMIT_PRESSURE",
    "LARP_FSR_VERSION",
    "LARP_STALL_S",
    "LARP_STACKS",
    "LARP_STACKS_AT_KILL",
    "LARP_TITLE_WATCHDOG",
    // Shader dump output only; the saved containers are not inputs to a pipeline.
    "LARP_SHADER_SAVE",
    // Where some render targets' memory comes from (#3285, `placedrt`): a
    // texture is made with the same description either way, so no
    // pipeline's description or translation follows from it.
    "LARP_COMMITTED_RT_PLACED_TEST",
    // The CPU convolution reverb's bypass (`larp_hle` `dsp`), the title's
    // recording-thread count (`apps/larp` `subrender`), and the opt-in
    // subrender EMA scheduler (`LARP_REA_SCHED`): none reaches a pipeline's
    // description, so live A/B keeps the warm manifest.
    "LARP_DSP_REVERB",
    "LARP_SUBRENDER_WORKERS",
    "LARP_REA_SCHED",
    // The recording threads' priority (`larp-gpu` `list`): raising them
    // changes when lists are recorded, never what a pipeline's description
    // is, so an `=ab` A/B run keeps the manifest (and its A/B segments
    // really do alternate instead of invalidating it).
    "LARP_OPT_RECORD_PRIORITY",
    // The input mapping and button prompts, and the mouse and driving knobs
    // with them: the play launchers set different values of the first four
    // (mnk/pad, keys/xbox/playstation) and of the last two between them, and
    // all of them are read in `larp_hle`'s input module (`gameinput`) or in
    // the host's window - none reaches a pipeline's description or a
    // translation's settings. Leaving them in the identity threw the warm
    // manifest away every time a run switched between launchers (say
    // keyboard/mouse to a pad), and the whole description of the drawn
    // pipelines was then made again: a minute or more of worker time, on
    // every change of controller.
    "LARP_CONTROLS",
    "LARP_PROMPTS",
    "LARP_MOUSE_CAMERA",
    "LARP_KEYBOARD_DRIVING",
    "LARP_VEHICLE_AUTO_CENTER",
    "LARP_SMOOTH_STEERING",
    // The water disturbers' order (`larp_hle::water_order`): hooks on the
    // title's CPU code that order its disturber records and count reads. It
    // reaches no pipeline's description, and its off and on runs must start
    // from the same warm manifest to be compared at all.
    "LARP_WATER_DISTURBER_ORDER",
    // The view-age switch (`texevents`): whether a streamed texture's view
    // is made ahead and its slot held, or the young ones only counted. It
    // is read at record time and reaches no pipeline's description, so an
    // A/B of it keeps the manifest.
    "LARP_VIEW_AGE",
    // Host-runtime knobs, none reaching a pipeline's description or a
    // translation's settings: `LARP_DESCRIPTOR_STRIPES` picks the descriptor
    // slot locks (`descriptor::host`), `LARP_COPY_MEMO` memoizes a list's
    // shadow lookups (`descriptor::host`), and
    // `LARP_OPT_SKIP_UNTOUCHED_LISTS` skips submitting a title list given
    // back with nothing recorded (`host`). An A/B of any of them keeps the
    // warm manifest.
    "LARP_DESCRIPTOR_STRIPES",
    "LARP_COPY_MEMO",
    "LARP_OPT_SKIP_UNTOUCHED_LISTS",
    // Start options of the settings menu that `larp run` sets from the
    // menu's file: the performance panel and its look (`overlay`), the
    // advisor, the picture's stretch (`planes`), the window's display mode
    // (the presenter; Alt+Enter keeps it for the next start), and the
    // DualSense and haptics options (`larp_hle`'s input module). The overlay
    // and the planes make their own pipelines on the device, apart from the
    // title's pipelines and their blobs, so none of these reaches a title
    // pipeline's description or a translation's settings. In the identity,
    // each change of one of them in the menu threw the warm manifest away at
    // the next start. The menu's frame-generation options stay in it.
    "LARP_PERF_OVERLAY",
    "LARP_PANEL_SCALE",
    "LARP_PANEL_CORNER",
    "LARP_PANEL_OPACITY",
    "LARP_PANEL_COLOR",
    "LARP_PANEL_SMALL_DETAIL",
    "LARP_NO_ADVISOR",
    "LARP_STRETCH",
    "LARP_DISPLAY_MODE",
    "LARP_DS_TRIGGERS",
    "LARP_DS_TRIGGER_STRENGTH",
    "LARP_DS_LIGHTBAR",
    "LARP_DS_HAPTICS",
    "LARP_HAPTICS_GAIN_DB",
    // Host-runtime fast-path optimizations and fence-wait detours (`perf_flags`):
    // they alter host list scheduling, view mirroring, copy batching and heap
    // table lookup caching, never a pipeline's description or translation.
    "LARP_OPT_COPY_BATCH",
    "LARP_OPT_VIEW_MIRROR",
    "LARP_OPT_LIST_REUSE",
    "LARP_OPT_RELEASE_HELD",
    "LARP_OPT_FENCE_WAIT",
    "LARP_OPT_DRAW_BIND",
    "LARP_FAST_HEAP_TABLES",
    // Telemetry counters and periodic diagnostics (`shadow`, `sessionwatch`).
    "LARP_OWNED_COPY_STATS",
    "LARP_SESSION_WATCH",
    // WDDM residency priority tagging (`residency`): only selects priority
    // tiers on existing allocations; resource and PSO descriptions stay equal.
    "LARP_RESIDENCY_PRIORITY",
    "LARP_RESIDENCY_ALIAS_POOL",
    // Whether the NVIDIA driver's mapped DXCache views are trimmed from our
    // working set (`crate::drivercache`): memory only.
    "LARP_DRIVER_CACHE_TRIM",
    // HLE working-set accounting (`xmem`), movie-skip hooks (`bink`), audio
    // thread MMCSS (`audio`), frame-wait spinning (`frame`), and title
    // scheduler/float hints (`placement`, `kernel`): never reach GPU pipeline
    // creation or shader translation.
    "LARP_TITLE_MEMORY",
    "LARP_SKIP_INTRO",
    "LARP_SKIP_BINK",
    "LARP_SOUND_THREADS",
    "LARP_FRAME_SPIN_US",
    "LARP_DENORMALS",
    "LARP_TITLE_PRIORITY_MAX",
    // Background upload heap/arena pre-creation and single-maker coalescing
    // (`ahead`): changes when upload memory is created, never pipeline descriptions.
    "LARP_UPLOAD_AHEAD",
];
/// Nor do those with these prefixes.
const RUNTIME_ONLY_PREFIXES: [&str; 2] = ["LARP_PRELOAD_", "LARP_LOG_"];
/// Raw spellings already represented by the resolved translation settings.
/// `LARP_HOST_FLOAT` is hashed as effective bits, `LARP_HOST_NVIDIA` as
/// the probed host vendor (used only by the offline translate command, not
/// runtime device selection), and `LARP_HOST_NATIVE16` as whether native
/// 16-bit code is in use.
const TRANSLATION_SETTINGS_ENV: &[&str] = &[
    "LARP_HOST_FLOAT",
    "LARP_HOST_NVIDIA",
    "LARP_HOST_NATIVE16",
];
/// Nor do these folders and files, which say where larp keeps or finds
/// things outside the title's pipelines: its data, the blobs' folder (which
/// is in the identity as the folder itself), captures, the input script,
/// controls, and the upscaler, frame generation and pad libraries. Moving
/// one, or only quoting it differently, changed the hash and kept no
/// manifest before (the paths themselves are still read by their own code,
/// with its own rules). Not
/// `LARP_SHADER_REPLACE`, whose replacements a description is made from, nor
/// `LARP_GAME_DIR`, the title itself.
const PLACES: [&str; 11] = [
    "LARP_DATA_DIR",
    "LARP_CACHE_DIR",
    "LARP_CAPTURE",
    "LARP_INPUT_SCRIPT",
    "LARP_CONTROLS_INI",
    "LARP_DLSS_PATH",
    "LARP_FSR_PATH",
    "LARP_DITTOSR_PATH",
    "LARP_STREAMLINE_DIR",
    "LARP_SDL_PATH",
    "LARP_MFG_UNLOCKER_DLL",
];

/// `LARP_WARM_MANIFEST`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Mode {
    Off,
    On,
    Verify,
}

/// The words `LARP_WARM_MANIFEST` takes.
const WORDS: [&str; 9] = ["0", "off", "false", "no", "1", "on", "true", "yes", "verify"];

/// `LARP_WARM_MANIFEST`'s mode: on unless an off word or `verify`; a value
/// that is none of [`WORDS`] warns (`larp_core::switch::word_in`) and is on.
fn parse_mode(value: Option<&OsStr>) -> Mode {
    match larp_core::switch::word_in("LARP_WARM_MANIFEST", value, &WORDS) {
        Some("0" | "off" | "false" | "no") => Mode::Off,
        Some("verify") => Mode::Verify,
        _ => Mode::On,
    }
}

/// What `Pending::make` does with a pipeline.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Warm {
    /// Describes and makes it as without a manifest (`blobs::unless_on_disk`).
    Normal,
    /// Passes it over: its blob is on disk under the name the manifest has.
    Skip,
    /// Describes it as without a manifest and checks the name against it.
    Verify,
}

/// What `Pending::make` does with a pipeline made only for its blob
/// (`warming`), given whether the manifest has a name for it (`listed`) and
/// whether a blob of that name is on disk.
pub(crate) fn warm_decision(mode: Mode, warming: bool, listed: bool, on_disk: bool) -> Warm {
    if !warming || !listed || !on_disk {
        return Warm::Normal;
    }
    match mode {
        Mode::Off => Warm::Normal,
        Mode::On => Warm::Skip,
        Mode::Verify => Warm::Verify,
    }
}

/// Pipelines passed over by the manifest, and entries `verify` found wrong.
pub(crate) static SKIPPED: AtomicU64 = AtomicU64::new(0);
pub(crate) static MISMATCHED: AtomicU64 = AtomicU64::new(0);

/// (key -> (entry_scope, blob_name)).
type Entries = HashMap<[u8; 16], ([u8; SCOPE], [u8; 16])>;
/// Container BLAKE3 -> `(Option<CodeKey>, ProgramFacts)` for zero-inflate warm `rules_digest`.
type ShaderFact = (Option<larp_shader::emit::CodeKey>, larp_shader::emit::ProgramFacts);
type ShaderFacts = HashMap<[u8; 32], ShaderFact>;

struct Loaded {
    mode: Mode,
    path: PathBuf,
    identity: [u8; IDENTITY],
    /// Immutable snapshot of decoded shader facts so warm lookups avoid locking `state`.
    loaded_facts: ShaderFacts,
    state: Mutex<State>,
}

struct State {
    entries: Entries,
    facts: ShaderFacts,
    /// Changed since the file was read or written.
    dirty: bool,
}

static MANIFEST: OnceLock<Loaded> = OnceLock::new();
/// One save at a time, in the order their contents were taken.
static FLUSHING: Mutex<()> = Mutex::new(());

fn state(loaded: &Loaded) -> std::sync::MutexGuard<'_, State> {
    loaded.state.lock().unwrap_or_else(|e| e.into_inner())
}

/// Reads the manifest of this build beside the blobs, when on (`make::listed`, before
/// the first pipeline is made; `LARP_WARM_MANIFEST`).
///
/// Nothing else waits on disk I/O until it reads the manifest first (by the time a device is
/// created, this load runs on the calling thread).
pub(crate) fn load() {
    if MANIFEST.get().is_some() {
        return;
    }
    let mode = parse_mode(std::env::var_os("LARP_WARM_MANIFEST").as_deref());
    if mode == Mode::Off {
        tracing::info!("pipeline warm manifest: off (LARP_WARM_MANIFEST)");
        return;
    }
    let Some(dir) = super::blobs::entries_dir() else {
        tracing::debug!("pipeline warm manifest: off, the pipelines' blobs are not kept on disk");
        return;
    };
    let began = std::time::Instant::now();
    let identity = identity_now(dir);
    let path = identity_path(dir, &identity);
    let disk = load_from_dir(dir, &identity);
    let entries = disk.entries;
    let facts = disk.facts;
    let source = disk.source;
    let count = entries.len();
    let facts_count = facts.len();
    // Migrate non-empty legacy single-file manifests into their per-identity file on next flush.
    let dirty = source == DiskSource::Legacy && (count > 0 || facts_count > 0);
    let loaded_facts = facts.clone();
    let loaded = Loaded {
        mode,
        path,
        identity,
        loaded_facts,
        state: Mutex::new(State { entries, facts, dirty }),
    };
    if MANIFEST.set(loaded).is_err() {
        return;
    }
    let ms = began.elapsed().as_millis() as u64;
    if count > 0 {
        tracing::info!(
            entries = count,
            shader_facts = facts_count,
            ?mode,
            ms,
            "pipeline warm manifest: loaded, pipelines with a blob on disk are passed over undescribed"
        );
    } else if source == DiskSource::Stale {
        // Every pipeline is then described again (a minute or more): say
        // so where a release build's log shows it.
        tracing::info!(
            ?mode,
            ms,
            "pipeline warm manifest: none for this build, driver or settings; other identities' manifests kept, writing a new one"
        );
    } else {
        tracing::debug!(file = source.label(), ?mode, ms, "pipeline warm manifest: no entries");
    }
}

/// The mode of a loaded manifest; [`Mode::Off`] without one.
pub(crate) fn mode() -> Mode {
    MANIFEST.get().map_or(Mode::Off, |loaded| loaded.mode)
}

/// The blob's name the manifest has for the title pipeline with `key` when its
/// [`entry_scope`] matches `scope`. Only computes `scope()` when `key` exists
/// in the manifest.
pub(crate) fn expected_with(key: &str, scope: impl FnOnce() -> [u8; SCOPE]) -> Option<String> {
    let loaded = MANIFEST.get()?;
    let key = hex16(key)?;
    let (stored_scope, name) = {
        let state = state(loaded);
        *state.entries.get(&key)?
    };
    (stored_scope == scope()).then(|| to_hex(&name))
}

#[cfg(test)]
fn expected_in_with(
    entries: &Entries,
    key: &str,
    scope: impl FnOnce() -> [u8; SCOPE],
) -> Option<String> {
    let key = hex16(key)?;
    let &(stored_scope, name) = entries.get(&key)?;
    (stored_scope == scope()).then(|| to_hex(&name))
}

#[cfg(test)]
fn expected_in(entries: &Entries, key: &str, scope: [u8; SCOPE]) -> Option<String> {
    expected_in_with(entries, key, || scope)
}

/// Cached `(CodeKey, ProgramFacts)` for container `blake3` from the loaded
/// manifest without taking the manifest mutex, or `None` outside [`Mode::On`]
/// so `verify` recomputes and heals stale records.
pub(crate) fn shader_facts(blake3: &[u8; 32]) -> Option<ShaderFact> {
    let loaded = MANIFEST.get()?;
    shader_facts_in(loaded.mode, &loaded.loaded_facts, blake3)
}

fn shader_facts_in(mode: Mode, loaded_facts: &ShaderFacts, blake3: &[u8; 32]) -> Option<ShaderFact> {
    if mode != Mode::On {
        return None;
    }
    loaded_facts.get(blake3).copied()
}

/// Records `(code, facts)` for container `blake3` in the manifest when active.
pub(crate) fn note_shader_facts(
    blake3: [u8; 32],
    code: Option<larp_shader::emit::CodeKey>,
    facts: larp_shader::emit::ProgramFacts,
) {
    let Some(loaded) = MANIFEST.get() else { return };
    if loaded.mode == Mode::Off {
        return;
    }
    if loaded.loaded_facts.get(&blake3) == Some(&(code, facts)) {
        return;
    }
    let mut state = state(loaded);
    if note_fact_into(&mut state.facts, blake3, code, facts) {
        state.dirty = true;
    }
}

/// Drops any persisted fact entry for container `blake3` so [`by_hash::CODE`]
/// rules are never bypassed by a cached `FACT_RECORD`.
pub(crate) fn evict_shader_facts(blake3: &[u8; 32]) {
    let Some(loaded) = MANIFEST.get() else { return };
    evict_shader_facts_loaded(loaded, blake3);
}

fn evict_shader_facts_loaded(loaded: &Loaded, blake3: &[u8; 32]) -> bool {
    if loaded.mode == Mode::Off {
        return false;
    }
    let mut state = state(loaded);
    let evicted = evict_fact_from(&mut state.facts, blake3);
    if evicted {
        state.dirty = true;
    }
    evicted
}

fn evict_fact_from(facts_map: &mut ShaderFacts, blake3: &[u8; 32]) -> bool {
    facts_map.remove(blake3).is_some()
}

fn note_fact_into(
    facts_map: &mut ShaderFacts,
    blake3: [u8; 32],
    code: Option<larp_shader::emit::CodeKey>,
    facts: larp_shader::emit::ProgramFacts,
) -> bool {
    facts_map.insert(blake3, (code, facts)) != Some((code, facts))
}

/// The title pipeline with `key` and lazily evaluated `scope()` was made,
/// loaded or passed over under `name` (`blobs::take_last_name`). Re-checks live
/// manifest state so pipelines built while `load()` was still finishing are still
/// recorded. `scope()` is evaluated only when active and kept, outside the mutex.
pub(crate) fn note_with(
    key: &str,
    scope: impl FnOnce() -> [u8; SCOPE],
    name: Option<String>,
    run_own: bool,
) {
    let Some(loaded) = MANIFEST.get() else { return };
    note_with_loaded(loaded, key, scope, name.as_deref(), run_own);
}

fn note_with_loaded(
    loaded: &Loaded,
    key: &str,
    scope: impl FnOnce() -> [u8; SCOPE],
    name: Option<&str>,
    run_own: bool,
) -> bool {
    if loaded.mode == Mode::Off || hex16(key).is_none() {
        return false;
    }
    if !run_own && name.and_then(hex16).is_none() {
        return false;
    }
    // Evaluate `scope()` outside `state(loaded)` so shader work never holds the mutex.
    let scope_val = if run_own { [0u8; SCOPE] } else { scope() };
    let mut state = state(loaded);
    let changed = described_into(&mut state.entries, key, scope_val, name, run_own);
    if changed {
        state.dirty = true;
    }
    changed
}

/// [`note`] in `entries`; whether that changed them.
fn described_into(
    entries: &mut Entries,
    key: &str,
    scope: [u8; SCOPE],
    name: Option<&str>,
    run_own: bool,
) -> bool {
    if run_own {
        return hex16(key).is_some_and(|key| entries.remove(&key).is_some());
    }
    name.is_some_and(|name| note_into(entries, key, scope, name))
}

/// Puts `key`'s `(scope, name)` in `entries`; whether that changed them.
fn note_into(entries: &mut Entries, key: &str, scope: [u8; SCOPE], name: &str) -> bool {
    let (Some(key), Some(name)) = (hex16(key), hex16(name)) else { return false };
    entries.insert(key, (scope, name)) != Some((scope, name))
}

/// Drops the entry of the title pipeline with `key`.
pub(crate) fn forget(key: &str) {
    let (Some(loaded), Some(key)) = (MANIFEST.get(), hex16(key)) else { return };
    let mut state = state(loaded);
    if state.entries.remove(&key).is_some() {
        state.dirty = true;
    }
}

/// `verify`: whether the name the pipeline with `key` was described under
/// (`actual`) is the one the manifest has; a mismatch is counted and said.
pub(crate) fn verified(key: &str, expected: &str, actual: Option<&str>) -> bool {
    if actual == Some(expected) {
        return true;
    }
    let n = MISMATCHED.fetch_add(1, Ordering::Relaxed);
    if n < 16 {
        tracing::warn!(
            pipeline = key,
            expected,
            actual = actual.unwrap_or("none"),
            "pipeline warm manifest: an entry names another blob than the pipeline's (LARP_WARM_MANIFEST=verify), it is replaced"
        );
    }
    false
}

fn save_to_path(
    path: &Path,
    identity: &[u8; IDENTITY],
    entries: Vec<([u8; 16], [u8; SCOPE], [u8; 16])>,
    facts: Vec<([u8; 32], Option<larp_shader::emit::CodeKey>, larp_shader::emit::ProgramFacts)>,
    max_kept: usize,
) -> io::Result<()> {
    let bytes = encode_full(identity, entries, facts);
    write_whole(path, &bytes)?;
    if let Some(dir) = path.parent()
        && !dir.as_os_str().is_empty()
    {
        prune_manifests(dir, path, max_kept);
    }
    Ok(())
}

/// Writes the manifest if it changed (`blobs::save_created`): the number of
/// entries written, `None` without a manifest or a change. A failed write
/// is tried again at the next save.
pub(crate) fn flush() -> Option<io::Result<usize>> {
    flush_loaded(MANIFEST.get()?, MAX_MANIFESTS)
}

fn flush_loaded(loaded: &Loaded, max_kept: usize) -> Option<io::Result<usize>> {
    let _one = FLUSHING.lock().unwrap_or_else(|e| e.into_inner());
    let (entries, facts): (Vec<_>, Vec<_>) = {
        let mut state = state(loaded);
        if !state.dirty {
            return None;
        }
        state.dirty = false;
        (
            state.entries.iter().map(|(k, &(s, n))| (*k, s, n)).collect(),
            state.facts.iter().map(|(&b, &(c, f))| (b, c, f)).collect(),
        )
    };
    let count = entries.len();
    let facts_count = facts.len();
    match save_to_path(&loaded.path, &loaded.identity, entries, facts, max_kept) {
        Ok(()) => {
            tracing::debug!(
                entries = count,
                shader_facts = facts_count,
                skipped = SKIPPED.load(Ordering::Relaxed),
                mismatched = MISMATCHED.load(Ordering::Relaxed),
                "pipeline warm manifest: written"
            );
            Some(Ok(count))
        }
        Err(e) => {
            state(loaded).dirty = true;
            Some(Err(e))
        }
    }
}

#[cfg(test)]
fn save_to_dir(
    dir: &Path,
    identity: &[u8; IDENTITY],
    entries: Vec<([u8; 16], [u8; SCOPE], [u8; 16])>,
    facts: Vec<([u8; 32], Option<larp_shader::emit::CodeKey>, larp_shader::emit::ProgramFacts)>,
    max_kept: usize,
) -> io::Result<()> {
    save_to_path(&identity_path(dir, identity), identity, entries, facts, max_kept)
}

fn read_u32_le(bytes: &[u8], offset: usize) -> Option<u32> {
    let end = offset.checked_add(4)?;
    let raw: [u8; 4] = bytes.get(offset..end)?.try_into().ok()?;
    Some(u32::from_le_bytes(raw))
}

fn read_u64_le(bytes: &[u8], offset: usize) -> Option<u64> {
    let end = offset.checked_add(8)?;
    let raw: [u8; 8] = bytes.get(offset..end)?.try_into().ok()?;
    Some(u64::from_le_bytes(raw))
}

/// The file's entries and shader facts, if it is a valid `VICMAN02` manifest of `identity`.
fn decode_full(bytes: &[u8], identity: &[u8; IDENTITY]) -> Option<(Entries, ShaderFacts)> {
    if bytes.len() < HEADER || &bytes[..MAGIC.len()] != MAGIC || bytes[MAGIC.len()..HEADER] != identity[..] {
        return None;
    }
    let mut off = HEADER;
    let entry_count = usize::try_from(read_u32_le(bytes, off)?).ok()?;
    off = off.checked_add(4)?;
    let entries_len = entry_count.checked_mul(RECORD)?;
    let entries_end = off.checked_add(entries_len)?;
    let entries_slice = bytes.get(off..entries_end)?;
    let mut entries = Entries::with_capacity(entry_count.min(131_072));
    for record in entries_slice.chunks_exact(RECORD) {
        let (key, rest) = record.split_at(16);
        let (scope, name) = rest.split_at(SCOPE);
        entries.insert(key.try_into().ok()?, (scope.try_into().ok()?, name.try_into().ok()?));
    }
    off = entries_end;

    let facts_count = usize::try_from(read_u32_le(bytes, off)?).ok()?;
    off = off.checked_add(4)?;
    let facts_len = facts_count.checked_mul(FACT_RECORD)?;
    let facts_end = off.checked_add(facts_len)?;
    if facts_end != bytes.len() {
        return None;
    }
    let facts_slice = bytes.get(off..facts_end)?;
    let mut facts = ShaderFacts::with_capacity(facts_count.min(32_768));
    for rec in facts_slice.chunks_exact(FACT_RECORD) {
        let blake3: [u8; 32] = rec[0..32].try_into().ok()?;
        let code = match rec[32] {
            0 => {
                if rec[33..45] != [0; 12] {
                    return None;
                }
                None
            }
            1 => Some((read_u32_le(rec, 33)?, read_u64_le(rec, 37)?)),
            _ => return None,
        };
        let prog_facts = larp_shader::emit::ProgramFacts::from_bits(rec[45])?;
        facts.insert(blake3, (code, prog_facts));
    }
    Some((entries, facts))
}

#[cfg(test)]
fn decode(bytes: &[u8], identity: &[u8; IDENTITY]) -> Option<Entries> {
    decode_full(bytes, identity).map(|(entries, _)| entries)
}

/// The file of `entries` and `facts` (in sorted order, so that one content is one file).
fn encode_full(
    identity: &[u8; IDENTITY],
    mut entries: Vec<([u8; 16], [u8; SCOPE], [u8; 16])>,
    mut facts: Vec<([u8; 32], Option<larp_shader::emit::CodeKey>, larp_shader::emit::ProgramFacts)>,
) -> Vec<u8> {
    entries.sort_unstable();
    facts.sort_unstable_by(|a, b| {
        a.0.cmp(&b.0)
            .then_with(|| a.1.cmp(&b.1))
            .then_with(|| a.2.bits().cmp(&b.2.bits()))
    });
    let entry_count = u32::try_from(entries.len()).expect("manifest entry count fits u32");
    let facts_count = u32::try_from(facts.len()).expect("manifest shader-fact count fits u32");
    let mut bytes = Vec::with_capacity(
        HEADER + 4 + entries.len() * RECORD + 4 + facts.len() * FACT_RECORD,
    );
    bytes.extend_from_slice(MAGIC);
    bytes.extend_from_slice(identity);
    bytes.extend_from_slice(&entry_count.to_le_bytes());
    for (key, scope, name) in entries {
        bytes.extend_from_slice(&key);
        bytes.extend_from_slice(&scope);
        bytes.extend_from_slice(&name);
    }
    bytes.extend_from_slice(&facts_count.to_le_bytes());
    for (blake3, code, prog_facts) in facts {
        bytes.extend_from_slice(&blake3);
        match code {
            None => {
                bytes.push(0);
                bytes.extend_from_slice(&0u32.to_le_bytes());
                bytes.extend_from_slice(&0u64.to_le_bytes());
            }
            Some((len, hash)) => {
                bytes.push(1);
                bytes.extend_from_slice(&len.to_le_bytes());
                bytes.extend_from_slice(&hash.to_le_bytes());
            }
        }
        bytes.push(prog_facts.bits());
    }
    bytes
}

#[cfg(test)]
fn encode(identity: &[u8; IDENTITY], entries: Vec<([u8; 16], [u8; SCOPE], [u8; 16])>) -> Vec<u8> {
    encode_full(identity, entries, Vec::new())
}

/// Writes `bytes` to a temporary name beside `path`, renamed over it when
/// whole: the file under `path` is always a whole one.
fn write_whole(path: &Path, bytes: &[u8]) -> io::Result<()> {
    static TMP_SEQ: AtomicU64 = AtomicU64::new(0);
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }
    let base = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or(FILE);
    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp = path.with_file_name(format!("{base}.{}.{seq}.tmp", std::process::id()));
    let written = File::create(&tmp)
        .and_then(|mut file| {
            file.write_all(bytes)?;
            file.sync_data()
        })
        .and_then(|()| std::fs::rename(&tmp, path));
    if written.is_err() {
        let _ = std::fs::remove_file(&tmp);
    }
    written
}

/// 32 lower-case hex digits as 16 bytes; `None` for anything else.
fn hex16(text: &str) -> Option<[u8; 16]> {
    let digits = text.as_bytes();
    if digits.len() != 32 {
        return None;
    }
    let nibble = |c: u8| match c {
        b'0'..=b'9' => Some(c - b'0'),
        b'a'..=b'f' => Some(c - b'a' + 10),
        _ => None,
    };
    let mut bytes = [0u8; 16];
    for (byte, pair) in bytes.iter_mut().zip(digits.chunks_exact(2)) {
        *byte = (nibble(pair[0])? << 4) | nibble(pair[1])?;
    }
    Some(bytes)
}

fn to_hex(bytes: &[u8; 16]) -> String {
    use std::fmt::Write;
    bytes.iter().fold(String::with_capacity(32), |mut text, b| {
        let _ = write!(text, "{b:02x}");
        text
    })
}

/// The `larp-gpu` source files that determine pipeline descriptions, root
/// signatures, descriptor/sampler heap limits, shader replacement/caching, and
/// blob names. Tested in `tests/pipeline_sources.rs` against `pipeline/` and
/// `descriptor/` files and `crate::` imports.
pub(crate) const PIPELINE_SOURCES: &[(&str, &str)] = &[
    ("bvh.rs", include_str!("../bvh.rs")),
    ("byteviews.rs", include_str!("../byteviews.rs")),
    ("descriptor.rs", include_str!("../descriptor.rs")),
    ("descriptor/host.rs", include_str!("../descriptor/host.rs")),
    ("descriptor/host/stripes.rs", include_str!("../descriptor/host/stripes.rs")),
    ("descriptor/stage.rs", include_str!("../descriptor/stage.rs")),
    ("draw.rs", include_str!("../draw.rs")),
    ("formatviews.rs", include_str!("../formatviews.rs")),
    ("halves.rs", include_str!("../halves.rs")),
    ("indirect.rs", include_str!("../indirect.rs")),
    ("nullviews.rs", include_str!("../nullviews.rs")),
    ("pipeline.rs", include_str!("../pipeline.rs")),
    ("pipeline/blobs.rs", include_str!("blobs.rs")),
    ("pipeline/catalog.rs", include_str!("catalog.rs")),
    ("pipeline/created.rs", include_str!("created.rs")),
    ("pipeline/host.rs", include_str!("host.rs")),
    ("pipeline/known.rs", include_str!("known.rs")),
    ("pipeline/make.rs", include_str!("make.rs")),
    ("pipeline/manifest.rs", include_str!("manifest.rs")),
    ("pipeline/samplers.rs", include_str!("samplers.rs")),
    ("pipeline/samplers/list.rs", include_str!("samplers/list.rs")),
    ("primitive.rs", include_str!("../primitive.rs")),
    ("resource.rs", include_str!("../resource.rs")),
    ("root.rs", include_str!("../root.rs")),
    ("rootsize.rs", include_str!("../rootsize.rs")),
    ("rt.rs", include_str!("../rt.rs")),
    ("sampler.rs", include_str!("../sampler.rs")),
    ("shader_cache.rs", include_str!("../shader_cache.rs")),
    ("shader_replace.rs", include_str!("../shader_replace.rs")),
    ("signature.rs", include_str!("../signature.rs")),
];

/// What a blob's name follows from, beyond the title pipeline's key.
#[derive(Clone)]
struct Parts {
    /// The blobs' folder (adapter, driver and PIX mode, or vkd3d-proton's host).
    dir: Vec<u8>,
    /// Digest of `larp-shader` core sources, `PIPELINE_SOURCES`,
    /// dependency records in `Cargo.lock`, and the `rustc` version.
    sources: [u8; 32],
    /// The build's configuration (`LARP_BUILD_CONFIG`, from `build.rs`): the
    /// active features, target and target features, profile, opt-level and a
    /// digest of the `rustc` flags. The same sources built another way can
    /// lay pipelines out otherwise.
    build_config: &'static str,
    /// The translation's settings ([`translation_settings`]); its sources
    /// are in [`Parts::sources`].
    translation: [u8; 32],
    diagnostics: bool,
    sites_counted: bool,
    /// The shader replacements mode/open status (`crate::shader_replace::mode_identity`).
    replacements: [u8; 32],
    /// The NVIDIA driver's version and whether the GPU is a Blackwell
    /// (they choose a replacement's variant).
    driver: Option<u32>,
    blackwell: bool,
    /// Host GPU capabilities read by pipeline creation (`pipeline/host.rs`,
    /// `pipeline/make.rs`) that alter PSO descriptions or pipeline selection.
    mesh_shaders: bool,
    depth_bounds: bool,
    is_amd: bool,
    /// A device known to lack native 16-bit ops refuses replacements that use them.
    native_16bit_ops: Option<bool>,
    /// What the static samplers' places in a name are this run
    /// (`super::samplers::identity`): the order's places (the title's, and
    /// under Wine the listed samplers past them), as many as were placed, or
    /// unordered.
    samplers: &'static [u8],
    /// The loaded D3D12 runtime's modules: path, size and time.
    modules: [Vec<u8>; 2],
    /// The `LARP_` and `VKD3D_` variables that may change a description.
    env: Vec<(Vec<u8>, Vec<u8>)>,
}

impl Parts {
    fn identity(&self) -> [u8; IDENTITY] {
        let mut hash = blake3::Hasher::new();
        let mut part = |bytes: &[u8]| {
            hash.update(&(bytes.len() as u64).to_le_bytes());
            hash.update(bytes);
        };
        part(VERSION);
        part(&self.dir);
        part(&self.sources);
        part(self.build_config.as_bytes());
        part(&self.translation);
        part(&[u8::from(self.diagnostics)]);
        part(&[u8::from(self.sites_counted)]);
        part(&self.replacements);
        let mut driver = vec![u8::from(self.driver.is_some())];
        driver.extend_from_slice(&self.driver.unwrap_or(0).to_le_bytes());
        driver.push(u8::from(self.blackwell));
        part(&driver);
        part(&[u8::from(self.mesh_shaders)]);
        part(&[u8::from(self.depth_bounds)]);
        part(&[u8::from(self.is_amd)]);
        part(&[match self.native_16bit_ops {
            None => 0,
            Some(false) => 1,
            Some(true) => 2,
        }]);
        part(self.samplers);
        for module in &self.modules {
            part(module);
        }
        part(&(self.env.len() as u64).to_le_bytes());
        for (key, value) in &self.env {
            part(key);
            part(value);
        }
        *hash.finalize().as_bytes()
    }
}

/// This run's identity.
fn identity_now(dir: &Path) -> [u8; IDENTITY] {
    let host = crate::host::host();
    let parts = Parts {
        dir: dir.as_os_str().as_encoded_bytes().to_vec(),
        sources: *source_digest(),
        build_config: env!("LARP_BUILD_CONFIG"),
        translation: translation_settings(),
        diagnostics: cfg!(feature = "diagnostics"),
        sites_counted: larp_shader::emit::sites::counted(),
        replacements: crate::shader_replace::mode_identity(),
        driver: host.and_then(|h| h.nvidia_driver_version()),
        blackwell: host.is_some_and(|h| h.is_nvidia_blackwell()),
        mesh_shaders: host.is_some_and(|h| h.mesh_shaders()),
        depth_bounds: host.is_some_and(|h| h.depth_bounds()),
        is_amd: host.is_some_and(|h| h.is_amd()),
        native_16bit_ops: crate::host::native_16bit_ops(),
        // After the host is made: its device primes the samplers.
        samplers: super::samplers::identity(),
        modules: [module("d3d12.dll"), module("D3D12Core.dll")],
        env: blob_env(std::env::vars_os()),
    };
    parts.identity()
}

/// The effective translation settings shared with the shader cache.
fn translation_settings() -> [u8; 32] {
    crate::shader_cache::settings_digest()
}

fn feed_bytes(hash: &mut blake3::Hasher, bytes: &[u8]) {
    hash.update(&(bytes.len() as u64).to_le_bytes());
    hash.update(bytes);
}

fn feed_normalized_lf(hash: &mut blake3::Hasher, bytes: &[u8]) {
    let crlf = bytes.windows(2).filter(|w| w == b"\r\n").count();
    hash.update(&((bytes.len() - crlf) as u64).to_le_bytes());
    let mut i = 0;
    let mut seg_start = 0;
    while i + 1 < bytes.len() {
        if bytes[i] == b'\r' && bytes[i + 1] == b'\n' {
            if i > seg_start {
                hash.update(&bytes[seg_start..i]);
            }
            seg_start = i + 1;
        }
        i += 1;
    }
    if seg_start < bytes.len() {
        hash.update(&bytes[seg_start..]);
    }
}

fn rect_source_digest() -> &'static [u8; 32] {
    static DIGEST: OnceLock<[u8; 32]> = OnceLock::new();
    DIGEST.get_or_init(|| {
        let mut hash = blake3::Hasher::new();
        feed_bytes(&mut hash, b"larp-warm-manifest-rect-v2");
        feed_normalized_lf(&mut hash, larp_shader::rect_source().as_bytes());
        *hash.finalize().as_bytes()
    })
}

/// Per-pipeline scope digest stored inside each `warm-manifest-v2.bin` record:
/// captures each stage's `larp_shader::emit::rules_for` digest, per-shader
/// `shader_replace::entry_identity`, and `emit/rect.rs` when rectangle
/// geometry synthesis applies.
pub(crate) fn entry_scope(shaders: &[Arc<super::Shader>], uses_rect_gs: bool) -> [u8; SCOPE] {
    entry_scope_parts(
        shaders
            .iter()
            .map(|s| (s.stage, s.rules_digest(), s.replace_identity())),
        uses_rect_gs,
    )
}

fn entry_scope_parts<'a>(
    stages: impl ExactSizeIterator<Item = (&'a str, &'a [u8; 32], &'a [u8; 32])>,
    uses_rect_gs: bool,
) -> [u8; SCOPE] {
    let mut hash = blake3::Hasher::new();
    feed_bytes(&mut hash, b"larp-warm-manifest-entry-scope-v2");
    hash.update(&(stages.len() as u64).to_le_bytes());
    for (stage, rules, replace) in stages {
        feed_bytes(&mut hash, stage.as_bytes());
        hash.update(rules);
        hash.update(replace);
    }
    hash.update(&[u8::from(uses_rect_gs)]);
    if uses_rect_gs {
        hash.update(rect_source_digest());
    }
    let digest = hash.finalize();
    let mut scope = [0u8; SCOPE];
    scope.copy_from_slice(&digest.as_bytes()[..SCOPE]);
    scope
}

/// Hash Cargo's generated records, ignoring only the release version of our
/// unsourced workspace packages. Keep dependency edges, registry versions,
/// checksums and source fields, including those of a registry package named larp.
fn feed_lock(hash: &mut blake3::Hasher, cargo_lock: &str) {
    let normalized = cargo_lock.replace("\r\n", "\n");
    let mut records = normalized.split("\n[[package]]\n");
    feed_bytes(hash, records.next().unwrap_or_default().as_bytes());
    for record in records {
        let local = record.split_once('\n').and_then(|(name, rest)| {
            let package = name.strip_prefix("name = \"")?.strip_suffix('"')?;
            let (version, fields) = rest.split_once('\n').unwrap_or((rest, ""));
            let workspace = package == "larp" || package.starts_with("larp-");
            let sourced = fields.lines().any(|line| {
                line.split_once('=').is_some_and(|(key, _)| key.trim() == "source")
            });
            (workspace && !sourced && version.starts_with("version = \"") && version.ends_with('"'))
                .then_some((name, fields))
        });
        if let Some((name, fields)) = local {
            hash.update(&[1]);
            feed_bytes(hash, name.as_bytes());
            feed_bytes(hash, fields.as_bytes());
        } else {
            hash.update(&[0]);
            feed_bytes(hash, record.as_bytes());
        }
    }
}

fn source_digest_from(
    rustc_version: &str,
    cargo_lock: &str,
    shader_sources: &[&str],
    pipeline_sources: &[(&str, &str)],
) -> [u8; 32] {
    let mut hash = blake3::Hasher::new();
    feed_bytes(&mut hash, b"larp-warm-manifest-core-sources-v2");
    feed_bytes(&mut hash, rustc_version.as_bytes());
    feed_lock(&mut hash, cargo_lock);
    hash.update(&(shader_sources.len() as u64).to_le_bytes());
    for src in shader_sources {
        feed_normalized_lf(&mut hash, src.as_bytes());
    }
    hash.update(&(pipeline_sources.len() as u64).to_le_bytes());
    for (path, text) in pipeline_sources {
        feed_bytes(&mut hash, path.as_bytes());
        feed_normalized_lf(&mut hash, text.as_bytes());
    }
    *hash.finalize().as_bytes()
}

fn source_digest() -> &'static [u8; 32] {
    static DIGEST: OnceLock<[u8; 32]> = OnceLock::new();
    DIGEST.get_or_init(|| {
        source_digest_from(
            env!("LARP_RUSTC_VERSION"),
            include_str!("../../../../Cargo.lock"),
            larp_shader::sources(),
            PIPELINE_SOURCES,
        )
    })
}

/// The loaded module `name`: its path and the bytes of its file, or that it
/// is not loaded.
fn module(name: &str) -> Vec<u8> {
    use std::os::windows::ffi::OsStringExt;
    use windows_sys::Win32::System::LibraryLoader::{GetModuleFileNameW, GetModuleHandleW};
    const ROOM: usize = 32_768;
    let mut out = name.as_bytes().to_vec();
    let wide: Vec<u16> = name.encode_utf16().chain(Some(0)).collect();
    // SAFETY: a terminated name; no reference is taken.
    let handle = unsafe { GetModuleHandleW(wide.as_ptr()) };
    if handle.is_null() {
        out.extend_from_slice(b": not loaded");
        return out;
    }
    let mut path = vec![0u16; ROOM];
    // SAFETY: a module's handle and a buffer of the length given.
    let length = unsafe { GetModuleFileNameW(handle, path.as_mut_ptr(), ROOM as u32) } as usize;
    // The whole buffer: a path cut short.
    let Some(path) = path.get(..length).filter(|p| !p.is_empty() && p.len() < ROOM) else {
        out.extend_from_slice(b": no path");
        return out;
    };
    let path = PathBuf::from(OsString::from_wide(path));
    out.extend_from_slice(b": ");
    out.extend_from_slice(path.as_os_str().as_encoded_bytes());
    match module_bytes(&path) {
        Ok(identity) => {
            out.push(1);
            out.extend_from_slice(&identity);
        }
        Err(e) => {
            out.push(0);
            out.extend_from_slice(format!(" unreadable {:?}", e.kind()).as_bytes());
        }
    }
    out
}

/// The bytes of the file at `path`, hashed: a replaced module changes this
/// even when its size and modification time are put back.
fn module_bytes(path: &Path) -> std::io::Result<[u8; 32]> {
    let mut file = File::open(path)?;
    let mut hash = blake3::Hasher::new();
    hash.update_reader(&mut file)?;
    Ok(*hash.finalize().as_bytes())
}

/// Whether the variable `key` may change what a pipeline is described as.
pub(super) fn affects_blobs(key: &OsStr) -> bool {
    let key = key.to_string_lossy().to_ascii_uppercase();
    (key.starts_with("LARP_") || key.starts_with("VKD3D_"))
        && !RUNTIME_ONLY.contains(&key.as_str())
        && !PLACES.contains(&key.as_str())
        && !RUNTIME_ONLY_PREFIXES.iter().any(|prefix| key.starts_with(prefix))
}

/// Blob-affecting variables outside the shared translation digest, sorted
/// by name and value. The translation digest already owns the shader switches.
fn blob_env(vars: impl Iterator<Item = (OsString, OsString)>) -> Vec<(Vec<u8>, Vec<u8>)> {
    let mut env: Vec<_> = vars
        .filter(|(key, _)| {
            affects_blobs(key)
                && !larp_shader::SWITCHES.iter().any(|&name| key.eq_ignore_ascii_case(name))
                && !TRANSLATION_SETTINGS_ENV.iter().any(|&name| key.eq_ignore_ascii_case(name))
        })
        .map(|(key, value)| (key.as_encoded_bytes().to_vec(), value.as_encoded_bytes().to_vec()))
        .collect();
    env.sort();
    env
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parts() -> Parts {
        Parts {
            dir: b"C:/cache/pipelines/blobs-windows-v1-x".to_vec(),
            sources: [1; 32],
            build_config: "features=;target=x86_64-pc-windows-msvc;profile=release",
            translation: [2; 32],
            diagnostics: false,
            sites_counted: false,
            replacements: [3; 32],
            driver: Some(61664),
            blackwell: false,
            mesh_shaders: false,
            depth_bounds: false,
            is_amd: false,
            native_16bit_ops: None,
            samplers: b"title places",
            modules: [b"d3d12.dll: C:/w/d3d12.dll".to_vec(), b"D3D12Core.dll: not loaded".to_vec()],
            env: vec![(b"LARP_X".to_vec(), b"1".to_vec())],
        }
    }

    #[test]
    fn a_module_is_identified_by_its_bytes() {
        // A replaced module with the same size and time must change this.
        let dir = std::env::temp_dir().join(format!("larp-module-bytes-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("module.dll");
        std::fs::write(&path, b"abcd").unwrap();
        let first = module_bytes(&path).unwrap();
        let before = std::fs::metadata(&path).unwrap();
        std::fs::write(&path, b"abce").unwrap();
        // The point of the test: the bytes change, the size and the time do
        // not, so the old path/size/mtime identity would not see it.
        std::fs::OpenOptions::new()
            .write(true)
            .open(&path)
            .unwrap()
            .set_modified(before.modified().unwrap())
            .unwrap();
        let after = std::fs::metadata(&path).unwrap();
        assert_eq!(after.len(), before.len());
        assert_eq!(after.modified().unwrap(), before.modified().unwrap());
        let second = module_bytes(&path).unwrap();
        assert_ne!(first, second);
        std::fs::write(&path, b"abcd").unwrap();
        assert_eq!(first, module_bytes(&path).unwrap());
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn every_part_changes_the_identity() {
        type Flip = fn(&mut Parts);
        let flips: [(&str, Flip); 22] = [
            ("dir", |p| p.dir.push(b'2')),
            ("sources", |p| p.sources[31] ^= 1),
            ("build config", |p| p.build_config = "features=diagnostics;profile=release"),
            ("translation settings", |p| p.translation[0] ^= 1),
            ("diagnostics", |p| p.diagnostics = true),
            ("sites counted", |p| p.sites_counted = true),
            ("replacements", |p| p.replacements[5] ^= 1),
            ("driver version", |p| p.driver = Some(61665)),
            ("driver unknown", |p| p.driver = None),
            ("blackwell", |p| p.blackwell = true),
            ("mesh shaders", |p| p.mesh_shaders = true),
            ("depth bounds", |p| p.depth_bounds = true),
            ("is amd", |p| p.is_amd = true),
            ("native 16-bit supported", |p| p.native_16bit_ops = Some(true)),
            ("native 16-bit unsupported", |p| p.native_16bit_ops = Some(false)),
            // The static samplers' places: part of the order, or no order kept.
            ("samplers in part", |p| {
                p.samplers = b"title places\x19\0\0\0"
            }),
            ("samplers unordered", |p| p.samplers = b"unordered"),
            ("d3d12", |p| p.modules[0].push(b'!')),
            ("d3d12core", |p| p.modules[1] = b"D3D12Core.dll: C:/w/D3D12Core.dll".to_vec()),
            ("env value", |p| p.env[0].1 = b"2".to_vec()),
            ("env added", |p| p.env.push((b"VKD3D_CONFIG".to_vec(), b"fault".to_vec()))),
            // Length prefixes: moving a byte between parts is a change.
            ("env split", |p| p.env[0] = (b"LARP_X1".to_vec(), Vec::new())),
        ];
        let base = parts().identity();
        assert_eq!(base, parts().identity(), "deterministic");
        let mut seen = std::collections::HashSet::from([base]);
        for (name, flip) in flips {
            let mut p = parts();
            flip(&mut p);
            assert!(seen.insert(p.identity()), "{name} did not change the identity");
        }
    }

    #[test]
    fn the_environment_leaves_out_runtime_knobs() {
        let vars = [
            "LARP_PRELOAD", "LARP_PRELOAD_FLUSH_S", "LARP_KEEP_GRAPHICS_PIPELINES", "LARP_KEEP_DRAWN_PIPELINES",
            "LARP_KEEP_WORLD_LOAD", "LARP_QUAD_PREWARM", "LARP_QUAD_VARIANT_WAIT", "LARP_PIPELINE_BLOBS_MEMORY_MB",
            "LARP_PIPELINE_WAIT_MS", "LARP_PIPELINE_HOLD_PRIORITY", "LARP_RELEASE_SHADER_CODE",
            "LARP_TITLE_COMPILE_LIMIT", "LARP_WORKER_STACK_MB", "LARP_LOG",
            "LARP_LOG_FILE", "LARP_CARD_TIMES", "LARP_INPUT_SCRIPT", "LARP_WARM_MANIFEST", "LARP_DSP_REVERB",
            "LARP_SUBRENDER_WORKERS", "larp_log", "PATH", "LARPX",
            "LARP_SHADER_REPLACE", "LARP_SHADER_SAVE", "VKD3D_CONFIG", "LARP_PRELOADX", "Larp_Pipeline_Blobs",
        ];
        let env = blob_env(vars.iter().rev().map(|k| (OsString::from(k), OsString::from("v"))));
        let names: Vec<&[u8]> = env.iter().map(|(k, _)| k.as_slice()).collect();
        assert_eq!(names, [&b"LARP_PRELOADX"[..], b"LARP_SHADER_REPLACE", b"Larp_Pipeline_Blobs", b"VKD3D_CONFIG"]);
    }

    #[test]
    fn changing_runtime_knobs_reuses_the_warm_manifest() {
        let base = parts();
        let bytes = encode(&base.identity(), vec![(name(1), [4u8; SCOPE], name(2))]);
        for (key, value) in [
            ("LARP_TRACY_FINE", "1"),
            ("LARP_TRACY_WAIT", "10"),
            ("LARP_ZONE_TRACE", "frames.jsonl"),
            ("LARP_INDIRECT_PARTS", "4"),
            ("LARP_INDIRECT_PARTS", "6"),
            ("LARP_DSP_REVERB", "0"),
            ("LARP_SUBRENDER_WORKERS", "6"),
            ("LARP_OPT_RECORD_PRIORITY", "1"),
            ("LARP_OPT_RECORD_PRIORITY", "ab"),
            ("LARP_OPT_RECORD_PRIORITY", "0"),
            ("LARP_ALIAS_SHARE", "0"),
            ("LARP_ALIAS_SHARE", "1"),
            ("LARP_COPY_ENHANCED_BARRIER", "0"),
            ("LARP_RELEASE_SHADER_CODE", "0"),
            ("LARP_TITLE_COMPILE_LIMIT", "0"),
            ("LARP_COPY_ENHANCED_BARRIER", "1"),
            ("LARP_FG_MIDFRAME", "1"),
            ("LARP_FG_MIDFRAME", "0"),
            ("LARP_SL_PRESENT_QUEUE", "1"),
            ("LARP_SL_PRESENT_QUEUE", "0"),
            ("LARP_KEPT_MIPS_MB", "512"),
            ("LARP_KEPT_MIPS_MB", "0"),
            ("LARP_COMMIT_PRESSURE", "0"),
            ("LARP_COMMIT_PRESSURE", "1"),
            ("LARP_DESCRIPTOR_STRIPES", "0"),
            ("LARP_DESCRIPTOR_STRIPES", "1"),
            ("LARP_COPY_MEMO", "0"),
            ("LARP_COPY_MEMO", "1"),
            ("LARP_OPT_SKIP_UNTOUCHED_LISTS", "0"),
            ("LARP_OPT_SKIP_UNTOUCHED_LISTS", "1"),
            ("LARP_OPT_COPY_BATCH", "0"),
            ("Larp_Opt_Copy_Batch", "1"),
            ("LARP_OPT_VIEW_MIRROR", "0"),
            ("LARP_OPT_VIEW_MIRROR", "1"),
            ("LARP_OPT_LIST_REUSE", "0"),
            ("LARP_OPT_LIST_REUSE", "1"),
            ("LARP_OPT_RELEASE_HELD", "0"),
            ("LARP_OPT_RELEASE_HELD", "1"),
            ("LARP_OPT_FENCE_WAIT", "0"),
            ("LARP_OPT_FENCE_WAIT", "1"),
            ("LARP_OPT_DRAW_BIND", "0"),
            ("LARP_OPT_DRAW_BIND", "1"),
            ("LARP_FAST_HEAP_TABLES", "0"),
            ("LARP_FAST_HEAP_TABLES", "1"),
            ("LARP_OWNED_COPY_STATS", "0"),
            ("LARP_OWNED_COPY_STATS", "1"),
            ("LARP_SESSION_WATCH", "0"),
            ("LARP_SESSION_WATCH", "1"),
            ("LARP_RESIDENCY_PRIORITY", "0"),
            ("LARP_RESIDENCY_PRIORITY", "1"),
            ("LARP_RESIDENCY_ALIAS_POOL", "0"),
            ("LARP_RESIDENCY_ALIAS_POOL", "1"),
            ("LARP_TITLE_MEMORY", "process"),
            ("LARP_TITLE_MEMORY", "title"),
            ("LARP_SKIP_INTRO", "0"),
            ("LARP_SKIP_INTRO", "1"),
            ("LARP_KEEP_COMPUTE", "all"),
            ("LARP_KEEP_COMPUTE", "dispatched"),
            ("Larp_Keep_Compute", "dispatched"),
            ("LARP_SKIP_BINK", "0"),
            ("LARP_SKIP_BINK", "all"),
        ] {
            let mut recording = base.clone();
            recording.env.extend(blob_env([(OsString::from(key), OsString::from(value))].into_iter()));
            let entries = decode(&bytes, &recording.identity())
                .unwrap_or_else(|| panic!("{key} invalidated the manifest"));
            assert_eq!(entries.get(&name(1)), Some(&([4u8; SCOPE], name(2))));
        }
        // Boundary check: longer prefix-sharing names and description switches still invalidate.
        for longer in [
            "LARP_KEEP_COMPUTE_2",
            "LARP_OPT_COPY_BATCH_2",
            "LARP_OPT_DRAW_BIND_2",
            "LARP_SESSION_WATCH_2",
            "LARP_SKIP_INTRO_2",
            "LARP_SAFE_MODE",
        ] {
            let mut changed = base.clone();
            changed.env.extend(blob_env([(OsString::from(longer), OsString::from("1"))].into_iter()));
            assert!(decode(&bytes, &changed.identity()).is_none(), "{longer} should change the identity");
        }
    }

    /// The view-age switch is read only where lists are recorded
    /// (`texevents`), so an A/B of it - every word it takes, in either
    /// spelling of the name, set or cleared - keeps the warm manifest and
    /// leaves the identity's bytes as they were.
    #[test]
    fn the_view_age_switch_keeps_the_warm_manifest() {
        let base = parts();
        let bytes = encode(&base.identity(), vec![(name(1), [4u8; SCOPE], name(2))]);
        for key in ["LARP_VIEW_AGE", "Larp_View_Age"] {
            assert!(!affects_blobs(OsStr::new(key)), "{key}");
            for value in ["0", "1", "off", "on", ""] {
                let mut switched = base.clone();
                switched.env.extend(blob_env([(OsString::from(key), OsString::from(value))].into_iter()));
                assert_eq!(switched.identity(), base.identity(), "{key}={value:?} changed the identity");
                let entries = decode(&bytes, &switched.identity())
                    .unwrap_or_else(|| panic!("{key}={value:?} invalidated the manifest"));
                assert_eq!(entries.get(&name(1)), Some(&([4u8; SCOPE], name(2))));
            }
        }
    }

    /// The launchers' input mapping and button prompts (and the mouse and
    /// driving knobs they also set) are read only by `larp_hle`'s input
    /// module and the host's window, so switching launcher - keyboard/mouse
    /// to a pad, keys to xbox prompts - keeps the warm manifest, where it
    /// used to throw it away and describe every drawn pipeline again.
    #[test]
    fn input_mapping_and_prompts_keep_the_warm_manifest() {
        let base = parts();
        let bytes = encode(&base.identity(), vec![(name(1), [4u8; SCOPE], name(2))]);
        for (key, value) in [
            ("LARP_CONTROLS", "mnk"),
            ("LARP_CONTROLS", "pad"),
            ("LARP_PROMPTS", "keys"),
            ("LARP_PROMPTS", "xbox"),
            ("LARP_PROMPTS", "playstation"),
            ("LARP_MOUSE_CAMERA", "direct"),
            ("LARP_KEYBOARD_DRIVING", "1"),
            ("LARP_VEHICLE_AUTO_CENTER", "0"),
        ] {
            let mut recording = base.clone();
            recording.env.extend(blob_env([(OsString::from(key), OsString::from(value))].into_iter()));
            let entries = decode(&bytes, &recording.identity())
                .unwrap_or_else(|| panic!("{key}={value} invalidated the manifest"));
            assert_eq!(entries.get(&name(1)), Some(&([4u8; SCOPE], name(2))));
        }
        // A description input still changes the identity.
        let mut changed = base.clone();
        changed.env.extend(blob_env(
            [("LARP_SHADER_REPLACE", "1")].into_iter().map(|(k, v)| (OsString::from(k), OsString::from(v))),
        ));
        assert!(decode(&bytes, &changed.identity()).is_none());
    }

    /// The settings menu's start options (the values `larp run` sets from
    /// the menu's file) change only the overlay, the presenter's window and
    /// input, so changing one in the menu keeps the warm manifest at the
    /// next start. A description input still changes the identity.
    #[test]
    fn settings_menu_start_options_keep_the_warm_manifest() {
        let base = parts();
        let bytes = encode(&base.identity(), vec![(name(1), [4u8; SCOPE], name(2))]);
        for (key, value) in [
            ("LARP_PERF_OVERLAY", "mini"),
            ("LARP_PERF_OVERLAY", "medium"),
            ("LARP_PANEL_SCALE", "150"),
            ("LARP_PANEL_CORNER", "bottom-right"),
            ("LARP_PANEL_OPACITY", "0"),
            ("LARP_PANEL_COLOR", "navy"),
            ("LARP_PANEL_SMALL_DETAIL", "0"),
            ("LARP_NO_ADVISOR", "1"),
            ("LARP_STRETCH", "1"),
            ("LARP_DISPLAY_MODE", "borderless"),
            ("LARP_DS_TRIGGERS", "0"),
            ("LARP_DS_TRIGGER_STRENGTH", "weak"),
            ("LARP_DS_LIGHTBAR", "red"),
            ("LARP_DS_HAPTICS", "0"),
            ("LARP_HAPTICS_GAIN_DB", "10"),
        ] {
            let mut recording = base.clone();
            recording.env.extend(blob_env([(OsString::from(key), OsString::from(value))].into_iter()));
            assert_eq!(recording.identity(), base.identity(), "{key}={value} changed the identity");
            let entries = decode(&bytes, &recording.identity())
                .unwrap_or_else(|| panic!("{key}={value} invalidated the manifest"));
            assert_eq!(entries.get(&name(1)), Some(&([4u8; SCOPE], name(2))));
        }
        let mut changed = base.clone();
        changed.env.extend(blob_env(
            [("LARP_SHADER_REPLACE", "1")].into_iter().map(|(k, v)| (OsString::from(k), OsString::from(v))),
        ));
        assert!(decode(&bytes, &changed.identity()).is_none());
    }

    /// The stall, stack-dump and watchdog switches only change what a run
    /// reports or whether the title's watchdog may end it, so turning one on
    /// for a diagnostic run keeps the normal run's manifest, and the other
    /// way round. A description input still changes the identity.
    #[test]
    fn diagnostic_switches_keep_the_warm_manifest() {
        let with = |extra: Option<(&str, &str)>| {
            let mut p = parts();
            let vars = [("LARP_SHADER_REPLACE", "1")].into_iter().chain(extra);
            p.env = blob_env(vars.map(|(k, v)| (OsString::from(k), OsString::from(v))));
            p.identity()
        };
        let base = with(None);
        for (key, value) in [
            ("LARP_STALL_S", "20"),
            ("LARP_STALL_S", "0"),
            ("LARP_STACKS", "10,60"),
            ("LARP_STACKS_AT_KILL", "1"),
            ("LARP_TITLE_WATCHDOG", "0"),
            ("LARP_ANTILAG2", "1"),
            ("LARP_SWAP_BUFFERS", "3"),
            ("LARP_EVEN_PACING", "1"),
            ("LARP_SWEEP_SETTLE", "1"),
            ("LARP_INLINE_SMALL_COPIES", "1"),
            ("LARP_UMA_SINGLE_COPY", "1"),
            ("LARP_FSR_VERSION", "3.1"),
        ] {
            assert_eq!(with(Some((key, value))), base, "{key}={value} changed the identity");
        }
        assert_ne!(with(Some(("LARP_RESOLUTION", "3840x2160"))), base);
    }

    /// Switching the sleep before a game tick off keeps the warm manifest. Its
    /// neighbours by name are not left out with it, and neither is a switch a
    /// description is made from.
    #[test]
    fn the_reflex_sleep_switch_keeps_the_warm_manifest() {
        let with = |extra: Option<(&str, &str)>| {
            let mut p = parts();
            let vars = [("LARP_SHADER_REPLACE", "1")].into_iter().chain(extra);
            p.env = blob_env(vars.map(|(k, v)| (OsString::from(k), OsString::from(v))));
            p.identity()
        };
        let unset = with(None);
        let bytes = encode(&unset, vec![(name(1), [4u8; SCOPE], name(2))]);
        for (key, value) in [("LARP_REFLEX_SLEEP", "0"), ("LARP_REFLEX_SLEEP", "1"), ("Larp_Reflex_Sleep", "off")] {
            let set = with(Some((key, value)));
            assert_eq!(set, unset, "{key}={value} changed the identity");
            let entries = decode(&bytes, &set).unwrap_or_else(|| panic!("{key}={value} invalidated the manifest"));
            assert_eq!(entries.get(&name(1)), Some(&([4u8; SCOPE], name(2))));
        }
        for decoy in ["LARP_REFLEX_SLEEP_2", "LARP_RESOLUTION", "VKD3D_CONFIG"] {
            let set = with(Some((decoy, "0")));
            assert_ne!(set, unset, "{decoy} is part of the identity");
            assert!(decode(&bytes, &set).is_none(), "{decoy}=0 kept the manifest");
        }
    }

    /// The water disturbers' order switch hooks title CPU code only, so its
    /// off, on and probe runs share one warm manifest and can be compared. A
    /// description input still changes the identity.
    #[test]
    fn water_order_switch_keeps_the_warm_manifest() {
        let with = |extra: Option<(&str, &str)>| {
            let mut p = parts();
            let vars = [("LARP_SHADER_REPLACE", "1")].into_iter().chain(extra);
            p.env = blob_env(vars.map(|(k, v)| (OsString::from(k), OsString::from(v))));
            p.identity()
        };
        let base = with(None);
        for value in ["1", "0", "probe"] {
            assert_eq!(with(Some(("LARP_WATER_DISTURBER_ORDER", value))), base, "LARP_WATER_DISTURBER_ORDER={value}");
        }
        assert_ne!(with(Some(("LARP_RESOLUTION", "3840x2160"))), base);
    }

    #[test]
    fn card_split_keeps_the_warm_manifest() {
        let identity = |key: &str, value: &str| {
            let mut p = parts();
            p.env = blob_env(std::iter::once((OsString::from(key), OsString::from(value))));
            p.identity()
        };
        let mut base = parts();
        base.env.clear();
        for value in ["0", "1"] {
            assert_eq!(identity("LARP_CARD_SPLIT", value), base.identity());
        }
        assert_ne!(identity("LARP_CARD_SPLIT_EXTRA", "1"), base.identity());
    }

    /// Switching the placed render targets (#3285) on or off keeps the warm
    /// manifest: where a render target's memory comes from names no blob.
    #[test]
    fn placed_render_target_switch_keeps_the_warm_manifest() {
        let with = |extra: Option<(&str, &str)>| {
            let mut p = parts();
            let vars = [("LARP_SHADER_REPLACE", "1")].into_iter().chain(extra);
            p.env = blob_env(vars.map(|(k, v)| (OsString::from(k), OsString::from(v))));
            p.identity()
        };
        let base = with(None);
        for value in ["1", "0"] {
            assert_eq!(
                with(Some(("LARP_COMMITTED_RT_PLACED_TEST", value))),
                base,
                "LARP_COMMITTED_RT_PLACED_TEST={value} changed the identity"
            );
        }
    }

    #[test]
    fn sound_threads_switch_preserves_the_warm_manifest() {
        let with = |extra: Option<(&str, &str)>| {
            let mut p = parts();
            let vars = [("LARP_SHADER_REPLACE", "1")].into_iter().chain(extra);
            p.env = blob_env(vars.map(|(k, v)| (OsString::from(k), OsString::from(v))));
            p.identity()
        };
        let base = with(None);
        for value in ["0", "off", "1"] {
            assert_eq!(
                with(Some(("LARP_SOUND_THREADS", value))),
                base,
                "LARP_SOUND_THREADS={value} changed the identity"
            );
        }
        assert_ne!(with(Some(("LARP_SOUND_THREADS_2", "0"))), base);
    }

    /// Enabling or disabling the opt-in subrender scheduler keeps the warm
    /// manifest: recording queue order and phase splits name no blob.
    #[test]
    fn rea_sched_switch_keeps_the_warm_manifest() {
        let with = |extra: Option<(&str, &str)>| {
            let mut p = parts();
            let vars = [("LARP_SHADER_REPLACE", "1")].into_iter().chain(extra);
            p.env = blob_env(vars.map(|(k, v)| (OsString::from(k), OsString::from(v))));
            p.identity()
        };
        let base = with(None);
        for value in ["1", "0"] {
            assert_eq!(
                with(Some(("LARP_REA_SCHED", value))),
                base,
                "LARP_REA_SCHED={value} changed the identity"
            );
        }
        assert_ne!(with(Some(("LARP_REA_SCHED_2", "1"))), base);
    }

    /// A test harness gives each run its own script file; the path is no input
    /// of a blob's name, so a run with another path still reads the manifest.
    /// Only that name is left out: a longer one still changes the identity.
    #[test]
    fn changing_the_input_script_reuses_the_warm_manifest() {
        let base = parts();
        let bytes = encode(&base.identity(), vec![(name(1), name(9), name(2))]);
        for key in ["LARP_INPUT_SCRIPT", "Larp_Input_Script"] {
            for path in ["C:/runs/a/input.route", "C:/runs/b/input.route", ""] {
                let mut scripted = base.clone();
                scripted.env.extend(blob_env([(OsString::from(key), OsString::from(path))].into_iter()));
                let entries = decode(&bytes, &scripted.identity())
                    .unwrap_or_else(|| panic!("{key}={path:?} invalidated the manifest"));
                assert_eq!(entries.get(&name(1)), Some(&(name(9), name(2))));
            }
        }
        let mut longer = base.clone();
        longer
            .env
            .extend(blob_env([(OsString::from("LARP_INPUT_SCRIPT_2"), OsString::from("x"))].into_iter()));
        assert!(decode(&bytes, &longer.identity()).is_none(), "a longer name changes the identity");
    }

    /// No runtime knob, by name or prefix, leaves out of the identity a
    /// variable a blob's name follows from: the translator's switches, the
    /// shader replacements, or the blobs' own switch.
    #[test]
    fn runtime_knobs_never_name_a_description_input() {
        let inputs = larp_shader::SWITCHES.iter().copied().chain(["LARP_SHADER_REPLACE", "LARP_PIPELINE_BLOBS"]);
        for input in inputs {
            assert!(affects_blobs(OsStr::new(input)), "{input} is left out of the identity");
            assert!(!RUNTIME_ONLY.contains(&input), "{input} is listed as runtime-only");
        }
        for &knob in RUNTIME_ONLY {
            assert!(!affects_blobs(OsStr::new(knob)), "{knob}");
        }
        for place in PLACES {
            assert!(!affects_blobs(OsStr::new(place)), "{place}");
        }
        // Whole names only: a longer name that starts with one still counts.
        assert!(affects_blobs(OsStr::new("LARP_INPUT_SCRIPT_2")));
        assert!(affects_blobs(OsStr::new("LARP_CAPTURE_WORLD")));
    }

    /// `LARP_RT_COUNTS` picks which replacement DXIL a diagnostics build compiles its
    /// pipelines from (`rt-counts/` or the plain folder), so a manifest made with it
    /// off is not valid with it on, and the other way round.
    #[test]
    fn the_rt_counts_switch_changes_the_warm_manifest_identity() {
        assert!(affects_blobs(OsStr::new("LARP_RT_COUNTS")), "LARP_RT_COUNTS is left out of the identity");
        assert!(!RUNTIME_ONLY.contains(&"LARP_RT_COUNTS"), "LARP_RT_COUNTS is listed as runtime-only");
        let with = |extra: Option<(&str, &str)>| {
            let mut p = parts();
            let vars = [("LARP_SHADER_REPLACE", "1")].into_iter().chain(extra);
            p.env = blob_env(vars.map(|(k, v)| (OsString::from(k), OsString::from(v))));
            p.identity()
        };
        let unset = with(None);
        let on = with(Some(("LARP_RT_COUNTS", "1")));
        assert_ne!(on, unset, "LARP_RT_COUNTS=1 reuses the manifest made without it");
        let bytes = encode(&unset, vec![(name(1), [4u8; SCOPE], name(2))]);
        assert!(decode(&bytes, &on).is_none(), "a manifest made with the switch unset is read with it on");
        // A decoy knob that is runtime-only keeps the identity, so the difference above is the switch's.
        assert_eq!(with(Some(("LARP_TRACY_FINE", "1"))), unset);
    }

    /// A run with its data, captures and input script somewhere else (as a
    /// test harness or a second install does) keeps the manifest.
    #[test]
    fn moving_larps_own_folders_reuses_the_warm_manifest() {
        let base = parts();
        let bytes = encode(&base.identity(), vec![(name(1), [4u8; SCOPE], name(2))]);
        let mut moved = base.clone();
        moved.env.extend(blob_env(
            [
                ("LARP_DATA_DIR", "D:\\runs\\a\\data"),
                ("LARP_CAPTURE", "\"D:\\runs\\a\\cap\""),
                ("LARP_INPUT_SCRIPT", "0:A;3:A"),
                ("LARP_DLSS_PATH", "D:\\dlss"),
            ]
            .into_iter()
            .map(|(k, v)| (OsString::from(k), OsString::from(v))),
        ));
        let entries = decode(&bytes, &moved.identity()).expect("a folder invalidated the manifest");
        assert_eq!(entries.get(&name(1)), Some(&([4u8; SCOPE], name(2))));
        // A shader replacement folder still does.
        let mut replaced = base.clone();
        replaced.env.extend(blob_env([(OsString::from("LARP_SHADER_REPLACE"), OsString::from("D:\\r"))].into_iter()));
        assert!(decode(&bytes, &replaced.identity()).is_none());
    }

    #[test]
    fn frame_spin_switch_preserves_the_warm_manifest() {
        let base = parts();
        let bytes = encode(&base.identity(), vec![(name(1), [4u8; SCOPE], name(2))]);
        for val in ["0", "1500"] {
            let mut tuned = base.clone();
            tuned.env.extend(blob_env([(OsString::from("LARP_FRAME_SPIN_US"), OsString::from(val))].into_iter()));
            let entries = decode(&bytes, &tuned.identity()).expect("LARP_FRAME_SPIN_US invalidated the manifest");
            assert_eq!(entries.get(&name(1)), Some(&([4u8; SCOPE], name(2))));
        }
    }

    #[test]
    fn title_scheduler_and_denormal_switches_preserve_the_warm_manifest() {
        let base = parts();
        let bytes = encode(&base.identity(), vec![(name(1), [4u8; SCOPE], name(2))]);
        for (denormals, prio_max) in [("flush", "0"), ("keep", "off")] {
            let mut tuned = base.clone();
            tuned.env.extend(blob_env(
                [
                    ("LARP_DENORMALS", denormals),
                    ("LARP_TITLE_PRIORITY_MAX", prio_max),
                ]
                .into_iter()
                .map(|(k, v)| (OsString::from(k), OsString::from(v))),
            ));
            let entries = decode(&bytes, &tuned.identity())
                .expect("scheduler/denormal switch invalidated the manifest");
            assert_eq!(entries.get(&name(1)), Some(&([4u8; SCOPE], name(2))));
        }
    }

    fn name(n: u8) -> [u8; 16] {
        [n; 16]
    }

    #[test]
    fn the_file_round_trips_and_reads_safely() {
        let identity = [7u8; IDENTITY];
        let scope = [11u8; SCOPE];
        let entries = vec![(name(1), scope, name(2)), (name(3), scope, name(4)), (name(5), scope, name(6))];
        let bytes = encode(&identity, entries.clone());
        assert_eq!(bytes.len(), HEADER + 4 + 3 * RECORD + 4);
        let expected: Entries = entries.iter().map(|&(k, s, n)| (k, (s, n))).collect();
        assert_eq!(decode(&bytes, &identity), Some(expected.clone()));
        assert_eq!(decode(&encode(&identity, Vec::new()), &identity), Some(Entries::new()));
        // Sorted: one content is one file.
        assert_eq!(bytes, encode(&identity, entries.iter().rev().copied().collect()));

        // A torn record or truncated section is rejected cleanly.
        let mut torn = bytes.clone();
        torn.pop();
        assert_eq!(decode(&torn, &identity), None);
        assert_eq!(decode(&bytes[..HEADER + 4 + 2 * RECORD], &identity), None);

        // Another build's, another format's (`VICMAN01`), or truncated header.
        assert_eq!(decode(&bytes, &[8u8; IDENTITY]), None);
        let mut v1_magic = bytes.clone();
        v1_magic[7] = b'1';
        assert_eq!(decode(&v1_magic, &identity), None);
        let mut magic = bytes.clone();
        magic[0] ^= 1;
        assert_eq!(decode(&magic, &identity), None);
        assert_eq!(decode(&bytes[..HEADER - 1], &identity), None);
        assert_eq!(decode(&bytes[..HEADER], &identity), None);

        // Of two records of one key, the later wins.
        let mut twice = Vec::with_capacity(HEADER + 4 + 4 * RECORD + 4);
        twice.extend_from_slice(MAGIC);
        twice.extend_from_slice(&identity);
        twice.extend_from_slice(&4u32.to_le_bytes());
        for &(k, s, n) in &entries {
            twice.extend_from_slice(&k);
            twice.extend_from_slice(&s);
            twice.extend_from_slice(&n);
        }
        twice.extend_from_slice(&name(3));
        twice.extend_from_slice(&[22u8; SCOPE]);
        twice.extend_from_slice(&name(9));
        twice.extend_from_slice(&0u32.to_le_bytes());
        assert_eq!(decode(&twice, &identity).unwrap().get(&name(3)), Some(&([22u8; SCOPE], name(9))));

        // Written whole and read back.
        let nonce = std::time::UNIX_EPOCH.elapsed().unwrap_or_default().as_nanos();
        let dir = std::env::temp_dir().join(format!("larp-manifest-test-{}-{nonce}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join(FILE);
        write_whole(&path, &bytes).unwrap();
        write_whole(&path, &twice).unwrap();
        assert_eq!(std::fs::read(&path).unwrap(), twice);
        assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 1, "no temporary file left");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn shader_facts_round_trip_and_reject_corrupt_records() {
        let identity = [13u8; IDENTITY];
        let scope = [15u8; SCOPE];
        let entries = vec![(name(1), scope, name(2)), (name(3), scope, name(4))];
        let f0 = larp_shader::emit::ProgramFacts::from_bits(0).unwrap();
        let f_all = larp_shader::emit::ProgramFacts::from_bits(0b111_1111).unwrap();
        let f_mix = larp_shader::emit::ProgramFacts::from_bits(0b101_1010).unwrap();
        let facts = vec![
            ([0x33u8; 32], None, f0),
            ([0x11u8; 32], Some((128u32, 0xDEAD_BEEF_CAFE_BABE)), f_all),
            ([0x22u8; 32], Some((0u32, 1u64)), f_mix),
        ];
        let bytes = encode_full(&identity, entries.clone(), facts.clone());
        assert_eq!(
            bytes.len(),
            HEADER + 4 + 2 * RECORD + 4 + 3 * FACT_RECORD
        );
        assert_eq!(
            bytes,
            encode_full(
                &identity,
                entries.iter().rev().copied().collect(),
                facts.iter().rev().copied().collect(),
            )
        );
        let (decoded_entries, decoded_facts) =
            decode_full(&bytes, &identity).expect("decode valid VICMAN02 with shader facts");
        assert_eq!(decoded_entries.len(), 2);
        assert_eq!(decoded_facts.len(), 3);
        assert_eq!(decoded_facts.get(&[0x33u8; 32]), Some(&(None, f0)));
        assert_eq!(
            decoded_facts.get(&[0x11u8; 32]),
            Some(&(Some((128, 0xDEAD_BEEF_CAFE_BABE)), f_all))
        );
        assert_eq!(decoded_facts.get(&[0x22u8; 32]), Some(&(Some((0, 1)), f_mix)));

        // Rejects VICMAN01 magic, trailing garbage, truncated facts, overflow counts, invalid tags/bits.
        let mut v1 = bytes.clone();
        v1[..8].copy_from_slice(b"VICMAN01");
        assert_eq!(decode_full(&v1, &identity), None);

        let mut trailing = bytes.clone();
        trailing.push(0);
        assert_eq!(decode_full(&trailing, &identity), None);

        assert_eq!(decode_full(&bytes[..bytes.len() - 1], &identity), None);

        let mut bad_entry_count = bytes.clone();
        bad_entry_count[HEADER..HEADER + 4].copy_from_slice(&u32::MAX.to_le_bytes());
        assert_eq!(decode_full(&bad_entry_count, &identity), None);

        let facts_count_off = HEADER + 4 + 2 * RECORD;
        let mut bad_facts_count = bytes.clone();
        bad_facts_count[facts_count_off..facts_count_off + 4].copy_from_slice(&u32::MAX.to_le_bytes());
        assert_eq!(decode_full(&bad_facts_count, &identity), None);

        let first_fact = facts_count_off + 4;
        let mut bad_has_code = bytes.clone();
        bad_has_code[first_fact + 32] = 2;
        assert_eq!(decode_full(&bad_has_code, &identity), None);

        let mut bad_facts_bits = bytes.clone();
        bad_facts_bits[first_fact + 45] = 1 << 7;
        assert_eq!(decode_full(&bad_facts_bits, &identity), None);
    }

    fn temp_manifest_dir(label: &str) -> PathBuf {
        static NEXT_DIR: AtomicU64 = AtomicU64::new(0);
        let nonce = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        let seq = NEXT_DIR.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "larp-manifest-{label}-{}-{nonce}-{seq}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn per_identity_manifests_survive_config_toggle_round_trip() {
        let dir = temp_manifest_dir("toggle");
        let mut parts_a = parts();
        parts_a.env = blob_env([(OsString::from("LARP_RESOLUTION"), OsString::from("2560x1440"))].into_iter());
        let mut parts_b = parts();
        parts_b.env = blob_env([(OsString::from("LARP_RESOLUTION"), OsString::from("3840x2160"))].into_iter());
        let id_a = parts_a.identity();
        let id_b = parts_b.identity();
        assert_ne!(id_a, id_b);

        let f_a = larp_shader::emit::ProgramFacts::from_bits(0b101_1010).unwrap();
        let f_b = larp_shader::emit::ProgramFacts::from_bits(0b111_1111).unwrap();
        let entries_a = vec![(name(1), [4u8; SCOPE], name(2)), (name(3), [5u8; SCOPE], name(4))];
        let entries_b = vec![(name(1), [6u8; SCOPE], name(7))];
        let facts_a = vec![([0x11u8; 32], Some((64u32, 0x1234_5678_9ABC_DEF0)), f_a)];
        let facts_b = vec![([0x22u8; 32], None, f_b)];

        save_to_dir(&dir, &id_a, entries_a.clone(), facts_a.clone(), MAX_MANIFESTS).unwrap();
        save_to_dir(&dir, &id_b, entries_b.clone(), facts_b.clone(), MAX_MANIFESTS).unwrap();

        let loaded_a = load_from_dir(&dir, &id_a);
        assert_eq!(loaded_a.source, DiskSource::Identity);
        assert_eq!(
            loaded_a.entries,
            entries_a.iter().map(|&(k, s, n)| (k, (s, n))).collect::<Entries>()
        );
        assert_eq!(
            loaded_a.facts,
            facts_a.iter().map(|&(b, c, f)| (b, (c, f))).collect::<ShaderFacts>()
        );

        let loaded_b = load_from_dir(&dir, &id_b);
        assert_eq!(loaded_b.source, DiskSource::Identity);
        assert_eq!(
            loaded_b.entries,
            entries_b.iter().map(|&(k, s, n)| (k, (s, n))).collect::<Entries>()
        );
        assert_eq!(
            loaded_b.facts,
            facts_b.iter().map(|&(b, c, f)| (b, (c, f))).collect::<ShaderFacts>()
        );

        let has_tmp = std::fs::read_dir(&dir)
            .unwrap()
            .filter_map(Result::ok)
            .any(|e| e.file_name().to_string_lossy().ends_with(".tmp"));
        assert!(!has_tmp, "no temporary file left");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn per_identity_manifest_pruning_enforces_cap_and_preserves_recently_used() {
        let dir = temp_manifest_dir("prune");
        let f = larp_shader::emit::ProgramFacts::from_bits(0b11_0011).unwrap();
        let make_id = |tag: u8| {
            let mut id = [tag; IDENTITY];
            id[0] = tag;
            id[31] = tag.wrapping_add(1);
            id
        };
        let id_1 = make_id(0x10);
        let id_2 = make_id(0x20);
        let id_3 = make_id(0x30);
        let id_4 = make_id(0x40);
        let id_5 = make_id(0x50);

        // Decoys that must never be pruned.
        let legacy_file = dir.join(FILE);
        let notes_file = dir.join("notes.txt");
        let tmp_decoy = dir.join("warm-manifest-v2-0123456789abcdef.bin.123.0.tmp");
        let short_decoy = dir.join("warm-manifest-v2-short.bin");
        let upper_decoy = dir.join("warm-manifest-v2-0123456789ABCDEF.bin");
        let sub_dir = dir.join("ab");
        let sub_file = sub_dir.join("0123456789abcdef0123456789abcdef");
        std::fs::write(&legacy_file, b"legacy-decoy").unwrap();
        std::fs::write(&notes_file, b"keep-me").unwrap();
        std::fs::write(&tmp_decoy, b"tmp-decoy").unwrap();
        std::fs::write(&short_decoy, b"short-decoy").unwrap();
        std::fs::write(&upper_decoy, b"upper-decoy").unwrap();
        std::fs::create_dir_all(&sub_dir).unwrap();
        std::fs::write(&sub_file, b"blob-decoy").unwrap();

        let entry_for = |tag: u8| vec![(name(tag), [tag; SCOPE], name(tag + 1))];
        let fact_for = |tag: u8| vec![([tag; 32], Some((u32::from(tag), u64::from(tag))), f)];

        save_to_dir(&dir, &id_1, entry_for(1), fact_for(1), 3).unwrap();
        save_to_dir(&dir, &id_2, entry_for(2), fact_for(2), 3).unwrap();
        save_to_dir(&dir, &id_3, entry_for(3), fact_for(3), 3).unwrap();

        let set_mtime = |id: &[u8; IDENTITY], t: std::time::SystemTime| {
            let p = identity_path(&dir, id);
            std::fs::OpenOptions::new()
                .write(true)
                .open(&p)
                .unwrap()
                .set_modified(t)
                .unwrap();
        };
        let base = std::time::SystemTime::now() - std::time::Duration::from_secs(3600);
        set_mtime(&id_1, base + std::time::Duration::from_secs(10));
        set_mtime(&id_2, base + std::time::Duration::from_secs(20));
        set_mtime(&id_3, base + std::time::Duration::from_secs(30));

        // Loading id_1 refreshes its mtime so id_2 becomes the oldest.
        let bytes_1_before = std::fs::read(identity_path(&dir, &id_1)).unwrap();
        let hit_1 = load_from_dir(&dir, &id_1);
        assert_eq!(hit_1.source, DiskSource::Identity);
        assert_eq!(std::fs::read(identity_path(&dir, &id_1)).unwrap(), bytes_1_before);

        save_to_dir(&dir, &id_4, entry_for(4), fact_for(4), 3).unwrap();

        let count_identity_files = || {
            std::fs::read_dir(&dir)
                .unwrap()
                .filter_map(Result::ok)
                .filter(|e| e.file_name().to_str().is_some_and(is_identity_manifest_name))
                .count()
        };
        assert_eq!(count_identity_files(), 3);
        assert!(!identity_path(&dir, &id_2).exists());
        let miss_2 = load_from_dir(&dir, &id_2);
        assert_eq!(miss_2.source, DiskSource::Stale);
        assert!(miss_2.entries.is_empty());
        assert!(miss_2.facts.is_empty());

        for (id, tag) in [(&id_1, 1u8), (&id_3, 3u8), (&id_4, 4u8)] {
            let loaded = load_from_dir(&dir, id);
            assert_eq!(loaded.source, DiskSource::Identity);
            assert_eq!(loaded.entries.get(&name(tag)), Some(&([tag; SCOPE], name(tag + 1))));
            assert_eq!(loaded.facts.get(&[tag; 32]), Some(&(Some((u32::from(tag), u64::from(tag))), f)));
        }

        // All non-manifest decoys remain untouched.
        for decoy in [&legacy_file, &notes_file, &tmp_decoy, &short_decoy, &upper_decoy, &sub_file] {
            assert!(decoy.is_file(), "decoy was unexpectedly removed: {}", decoy.display());
        }

        // Explicit ordering before saving id_5 evicts id_3 (oldest of 1, 3, 4).
        set_mtime(&id_3, base + std::time::Duration::from_secs(30));
        set_mtime(&id_1, base + std::time::Duration::from_secs(40));
        set_mtime(&id_4, base + std::time::Duration::from_secs(50));
        save_to_dir(&dir, &id_5, entry_for(5), fact_for(5), 3).unwrap();

        assert_eq!(count_identity_files(), 3);
        assert!(!identity_path(&dir, &id_3).exists());
        for (id, tag) in [(&id_1, 1u8), (&id_4, 4u8), (&id_5, 5u8)] {
            let loaded = load_from_dir(&dir, id);
            assert_eq!(loaded.source, DiskSource::Identity);
            assert_eq!(loaded.entries.get(&name(tag)), Some(&([tag; SCOPE], name(tag + 1))));
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn per_identity_manifest_rejects_corrupt_and_prefix_colliding_files() {
        assert!(is_identity_manifest_name("warm-manifest-v2-0123456789abcdef.bin"));
        for bad in [
            FILE,
            "warm-manifest-v2-0123456789ABCDEF.bin",
            "warm-manifest-v2-0123456789abcde.bin",
            "warm-manifest-v2-0123456789abcdef0.bin",
            "warm-manifest-v2-0123456789abcdeg.bin",
            "warm-manifest-v2-0123456789abcdef.bin.1.0.tmp",
            "warm-manifest-v1-0123456789abcdef.bin",
        ] {
            assert!(!is_identity_manifest_name(bad), "unexpected match for {bad}");
        }

        let dir = temp_manifest_dir("corrupt");
        let id_good = [0x11u8; IDENTITY];
        let id_corrupt = [0x22u8; IDENTITY];
        assert_ne!(identity_path(&dir, &id_good), identity_path(&dir, &id_corrupt));
        save_to_dir(&dir, &id_good, vec![(name(1), [2u8; SCOPE], name(3))], Vec::new(), MAX_MANIFESTS)
            .unwrap();
        assert_eq!(load_from_dir(&dir, &id_good).source, DiskSource::Identity);

        std::fs::write(identity_path(&dir, &id_corrupt), b"VICMAN02corrupt").unwrap();
        let corrupt = load_from_dir(&dir, &id_corrupt);
        assert_eq!(corrupt.source, DiskSource::Stale);
        assert!(corrupt.entries.is_empty());
        assert!(corrupt.facts.is_empty());

        // Atomic rewrite heals the corrupt file and leaves no .tmp files.
        save_to_dir(&dir, &id_corrupt, vec![(name(4), [5u8; SCOPE], name(6))], Vec::new(), MAX_MANIFESTS)
            .unwrap();
        let healed = load_from_dir(&dir, &id_corrupt);
        assert_eq!(healed.source, DiskSource::Identity);
        assert_eq!(healed.entries.get(&name(4)), Some(&([5u8; SCOPE], name(6))));

        // 64-bit filename prefix collision: full 32-byte header mismatch is rejected.
        let mut id_x = [0x33u8; IDENTITY];
        id_x[..8].copy_from_slice(&[0xAA, 0xBB, 0xCC, 0xDD, 0xEE, 0xFF, 0x00, 0x11]);
        let mut id_y = id_x;
        id_y[8] ^= 0xFF;
        assert_eq!(identity_path(&dir, &id_x), identity_path(&dir, &id_y));
        save_to_dir(&dir, &id_x, vec![(name(7), [8u8; SCOPE], name(9))], Vec::new(), MAX_MANIFESTS)
            .unwrap();
        let miss_y = load_from_dir(&dir, &id_y);
        assert_eq!(miss_y.source, DiskSource::Stale);
        assert!(miss_y.entries.is_empty());
        assert_eq!(load_from_dir(&dir, &id_x).source, DiskSource::Identity);

        // Flush failure keeps dirty=true, leaves 0 .tmp files, and does not prune existing manifests.
        let bad_target = dir.join("blocked-dir");
        std::fs::create_dir_all(&bad_target).unwrap();
        let mut failing_entries = Entries::new();
        failing_entries.insert(name(10), ([1u8; SCOPE], name(11)));
        let failing = Loaded {
            mode: Mode::On,
            path: bad_target,
            identity: [0x99u8; IDENTITY],
            loaded_facts: ShaderFacts::new(),
            state: Mutex::new(State {
                entries: failing_entries,
                facts: ShaderFacts::new(),
                dirty: true,
            }),
        };
        assert!(flush_loaded(&failing, 2).expect("dirty flush attempted").is_err());
        assert!(state(&failing).dirty, "failed flush must keep dirty=true");
        assert!(identity_path(&dir, &id_good).is_file());
        assert!(identity_path(&dir, &id_corrupt).is_file());
        assert!(identity_path(&dir, &id_x).is_file());
        let has_tmp = std::fs::read_dir(&dir)
            .unwrap()
            .filter_map(Result::ok)
            .any(|e| e.file_name().to_string_lossy().ends_with(".tmp"));
        assert!(!has_tmp, "no temporary file left after failed flush");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn legacy_single_file_manifest_loads_as_fallback_without_clobbering() {
        let dir = temp_manifest_dir("legacy");
        let id_a = [0x44u8; IDENTITY];
        let id_b = [0x55u8; IDENTITY];
        let f_a = larp_shader::emit::ProgramFacts::from_bits(0b1_0101).unwrap();
        let entries_a = vec![(name(1), [2u8; SCOPE], name(3))];
        let facts_a = vec![([0xAAu8; 32], Some((32u32, 77u64)), f_a)];
        let legacy_path = dir.join(FILE);
        let legacy_bytes = encode_full(&id_a, entries_a, facts_a);
        std::fs::write(&legacy_path, &legacy_bytes).unwrap();

        let hit_a = load_from_dir(&dir, &id_a);
        assert_eq!(hit_a.source, DiskSource::Legacy);
        assert_eq!(hit_a.entries.get(&name(1)), Some(&([2u8; SCOPE], name(3))));
        assert_eq!(hit_a.facts.get(&[0xAAu8; 32]), Some(&(Some((32, 77)), f_a)));

        let miss_b = load_from_dir(&dir, &id_b);
        assert_eq!(miss_b.source, DiskSource::Stale);
        assert!(miss_b.entries.is_empty());

        // Saving id_b writes its per-identity file and leaves legacy warm-manifest-v2.bin intact.
        save_to_dir(&dir, &id_b, vec![(name(4), [5u8; SCOPE], name(6))], Vec::new(), MAX_MANIFESTS)
            .unwrap();
        assert_eq!(std::fs::read(&legacy_path).unwrap(), legacy_bytes);
        let still_a = load_from_dir(&dir, &id_a);
        assert_eq!(still_a.source, DiskSource::Legacy);
        assert_eq!(still_a.entries.get(&name(1)), Some(&([2u8; SCOPE], name(3))));

        // Migrating id_a via flush_loaded writes per-identity file and prefers it over legacy.
        let mut migrated_entries = still_a.entries;
        migrated_entries.insert(name(7), ([8u8; SCOPE], name(9)));
        let loaded_a = Loaded {
            mode: Mode::On,
            path: identity_path(&dir, &id_a),
            identity: id_a,
            loaded_facts: still_a.facts.clone(),
            state: Mutex::new(State {
                entries: migrated_entries,
                facts: still_a.facts,
                dirty: true,
            }),
        };
        assert_eq!(flush_loaded(&loaded_a, MAX_MANIFESTS).unwrap().unwrap(), 2);
        assert!(!state(&loaded_a).dirty);
        assert_eq!(std::fs::read(&legacy_path).unwrap(), legacy_bytes);

        let preferred_a = load_from_dir(&dir, &id_a);
        assert_eq!(preferred_a.source, DiskSource::Identity);
        assert_eq!(preferred_a.entries.get(&name(7)), Some(&([8u8; SCOPE], name(9))));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn note_with_loaded_checks_mode_live_and_evaluates_scope_lazily() {
        let make_loaded = |mode| Loaded {
            mode,
            path: PathBuf::from("unused-warm-manifest.bin"),
            identity: [0u8; IDENTITY],
            loaded_facts: ShaderFacts::new(),
            state: Mutex::new(State {
                entries: Entries::new(),
                facts: ShaderFacts::new(),
                dirty: false,
            }),
        };
        let key = "0123456789abcdef0123456789abcdef";
        let blob = "fedcba9876543210fedcba9876543210";
        let scope = [9u8; SCOPE];

        // Mode::Off neither evaluates scope nor notes the entry.
        let off = make_loaded(Mode::Off);
        let mut calls = 0;
        assert!(!note_with_loaded(&off, key, || { calls += 1; scope }, Some(blob), false));
        assert_eq!(calls, 0);
        assert!(state(&off).entries.is_empty());
        assert!(!state(&off).dirty);

        // Mode::On records entries lazily outside the lock and ignores None/bad hex without calling scope.
        let on = make_loaded(Mode::On);
        assert!(!note_with_loaded(&on, key, || { calls += 1; scope }, None, false));
        assert!(!note_with_loaded(&on, "short", || { calls += 1; scope }, Some(blob), false));
        assert_eq!(calls, 0);

        assert!(note_with_loaded(&on, key, || { calls += 1; scope }, Some(blob), false));
        assert_eq!(calls, 1);
        assert!(state(&on).dirty);
        assert_eq!(expected_in(&state(&on).entries, key, scope).as_deref(), Some(blob));

        // run_own clears an existing entry without calling scope.
        assert!(note_with_loaded(&on, key, || { calls += 1; scope }, Some(blob), true));
        assert_eq!(calls, 1);
        assert!(state(&on).entries.is_empty());

        let mut facts_map = ShaderFacts::new();
        let f = larp_shader::emit::ProgramFacts::from_bits(0b10_0101).unwrap();
        assert!(note_fact_into(&mut facts_map, [1u8; 32], Some((64, 99)), f));
        assert!(!note_fact_into(&mut facts_map, [1u8; 32], Some((64, 99)), f));
    }

    #[test]
    fn shader_facts_in_skips_verify_and_evict_marks_dirty_once() {
        let f = larp_shader::emit::ProgramFacts::from_bits(0b10_0101).unwrap();
        let target = [0xAAu8; 32];
        let decoy = [0xBBu8; 32];
        let absent = [0xCCu8; 32];
        let val = (Some((64, 99)), f);

        let mut facts = ShaderFacts::from([(target, val), (decoy, (None, f))]);
        assert_eq!(shader_facts_in(Mode::On, &facts, &target), Some(val));
        assert_eq!(shader_facts_in(Mode::On, &facts, &absent), None);
        assert_eq!(shader_facts_in(Mode::Verify, &facts, &target), None);
        assert_eq!(shader_facts_in(Mode::Off, &facts, &target), None);

        assert!(evict_fact_from(&mut facts, &target));
        assert!(!evict_fact_from(&mut facts, &target));
        assert_eq!(facts.get(&decoy), Some(&(None, f)));

        let make_loaded = |mode| Loaded {
            mode,
            path: PathBuf::from("unused-warm-manifest.bin"),
            identity: [0u8; IDENTITY],
            loaded_facts: ShaderFacts::from([(target, val)]),
            state: Mutex::new(State {
                entries: Entries::new(),
                facts: ShaderFacts::from([(target, val), (decoy, (None, f))]),
                dirty: false,
            }),
        };

        let off = make_loaded(Mode::Off);
        assert!(!evict_shader_facts_loaded(&off, &target));
        assert!(!state(&off).dirty);
        assert!(state(&off).facts.contains_key(&target));

        for mode in [Mode::On, Mode::Verify] {
            let loaded = make_loaded(mode);
            assert!(evict_shader_facts_loaded(&loaded, &target));
            assert!(state(&loaded).dirty);
            assert!(!state(&loaded).facts.contains_key(&target));
            assert!(state(&loaded).facts.contains_key(&decoy));

            state(&loaded).dirty = false;
            assert!(!evict_shader_facts_loaded(&loaded, &target));
            assert!(!state(&loaded).dirty);
        }
    }

    #[test]
    fn only_32_hex_digit_keys_and_names_are_kept() {
        let key = "0123456789abcdef0123456789abcdef";
        let name = "fedcba9876543210fedcba9876543210";
        let scope = [5u8; SCOPE];
        assert_eq!(hex16(key).map(|b| to_hex(&b)).as_deref(), Some(key));
        let mut entries = Entries::new();
        assert!(note_into(&mut entries, key, scope, name));
        assert!(!note_into(&mut entries, key, scope, name), "the same entry is no change");
        for bad in [
            "",
            "abc",
            "0123456789abcdef0123456789abcde",
            "0123456789abcdef0123456789abcdef0",
            "0123456789ABCDEF0123456789abcdef",
            "0123456789abcdef0123456789abcdeg",
            "0123456789abcdef0123456789abcdé",
        ] {
            assert_eq!(hex16(bad), None, "{bad:?}");
            assert!(!note_into(&mut entries, bad, scope, name));
            assert!(!note_into(&mut entries, key, scope, bad));
        }
        assert_eq!(entries.len(), 1);
        assert_eq!(entries.get(&hex16(key).unwrap()).map(|(_, n)| to_hex(n)).as_deref(), Some(name));
    }

    /// A name with this run's own static sampler places (`super::samplers`)
    /// is never kept: the next run would find this run's blob on disk under
    /// it and pass over a pipeline whose name by then is another.
    #[test]
    fn a_name_of_this_runs_own_is_never_kept_and_drops_the_entry() {
        let key = "0123456789abcdef0123456789abcdef";
        let name = "fedcba9876543210fedcba9876543210";
        let later = "00112233445566778899aabbccddeeff";
        let scope = [6u8; SCOPE];
        let mut entries = Entries::new();
        assert!(!described_into(&mut entries, key, scope, Some(name), true), "nothing to drop");
        assert!(entries.is_empty());
        assert!(described_into(&mut entries, key, scope, Some(name), false));
        assert!(!described_into(&mut entries, key, scope, None, false), "no name leaves the entry");
        assert_eq!(entries.get(&hex16(key).unwrap()).map(|(_, n)| to_hex(n)).as_deref(), Some(name));
        // Described again under this run's own name: the older entry goes.
        assert!(described_into(&mut entries, key, scope, Some(later), true));
        assert!(entries.is_empty());
        assert!(!described_into(&mut entries, key, scope, None, true));
        assert!(!described_into(&mut entries, "not a key", scope, Some(name), true));
    }

    #[test]
    fn scoped_invalidation_keeps_unaffected_pipelines_warm() {
        let key_a = "0123456789abcdef0123456789abcdef";
        let key_b = "11223344556677889900aabbccddeeff";
        let blob_a_old = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
        let blob_a_new = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb";
        let blob_b = "cccccccccccccccccccccccccccccccc";

        let s_a_old = entry_scope_parts([("compute", &[1u8; 32], &[0u8; 32])].into_iter(), false);
        let s_a_new = entry_scope_parts([("compute", &[2u8; 32], &[0u8; 32])].into_iter(), false);
        let s_b = entry_scope_parts([("pixel", &[9u8; 32], &[0u8; 32])].into_iter(), false);
        assert_ne!(s_a_old, s_a_new);

        let rect_off = entry_scope_parts([("vertex", &[3u8; 32], &[0u8; 32])].into_iter(), false);
        let rect_on = entry_scope_parts([("vertex", &[3u8; 32], &[0u8; 32])].into_iter(), true);
        assert_ne!(rect_off, rect_on);

        // Isolated single-field mutations on `stage` and `replace`.
        let stage_alt = entry_scope_parts([("pixel", &[3u8; 32], &[0u8; 32])].into_iter(), false);
        let replace_alt = entry_scope_parts([("vertex", &[3u8; 32], &[7u8; 32])].into_iter(), false);
        assert_ne!(rect_off, stage_alt, "stage mutation must change entry_scope");
        assert_ne!(rect_off, replace_alt, "replace mutation must change entry_scope");
        assert_ne!(stage_alt, replace_alt);

        let mut entries = Entries::new();
        assert!(note_into(&mut entries, key_a, s_a_old, blob_a_old));
        assert!(note_into(&mut entries, key_b, s_b, blob_b));

        // Missing key returns None without evaluating scope().
        let key_missing = "2233445566778899aabbccddeeff0011";
        let mut scope_called = false;
        assert_eq!(
            expected_in_with(&entries, key_missing, || {
                scope_called = true;
                s_b
            }),
            None
        );
        assert!(!scope_called, "absent manifest key must not compute entry_scope");

        // Pipeline A misses under `s_a_new`, while unaffected pipeline B still hits.
        assert_eq!(expected_in(&entries, key_a, s_a_new), None);
        assert_eq!(expected_in(&entries, key_b, s_b).as_deref(), Some(blob_b));

        // Updating A writes its new (scope, blob) without perturbing B.
        assert!(note_into(&mut entries, key_a, s_a_new, blob_a_new));
        assert_eq!(expected_in(&entries, key_a, s_a_new).as_deref(), Some(blob_a_new));
        assert_eq!(expected_in(&entries, key_b, s_b).as_deref(), Some(blob_b));
    }

    #[test]
    fn the_decision_passes_over_only_a_listed_blob_only_pipeline_on_disk() {
        for mode in [Mode::Off, Mode::On, Mode::Verify] {
            for warming in [false, true] {
                for listed in [false, true] {
                    for on_disk in [false, true] {
                        let expected = match (mode, warming && listed && on_disk) {
                            (Mode::On, true) => Warm::Skip,
                            (Mode::Verify, true) => Warm::Verify,
                            _ => Warm::Normal,
                        };
                        assert_eq!(
                            warm_decision(mode, warming, listed, on_disk),
                            expected,
                            "{mode:?} warming={warming} listed={listed} on_disk={on_disk}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn the_switch_reads_off_verify_and_on() {
        let mode = |value: Option<&str>| parse_mode(value.map(OsStr::new));
        for off in ["0", "off", "OFF", " false ", "no", "No", "0\r"] {
            assert_eq!(mode(Some(off)), Mode::Off, "{off:?}");
        }
        assert_eq!(mode(Some("verify")), Mode::Verify);
        assert_eq!(mode(Some(" Verify")), Mode::Verify);
        for on in [None, Some("1"), Some(""), Some(" "), Some("on"), Some("TRUE"), Some("yes")] {
            assert_eq!(mode(on), Mode::On, "{on:?}");
        }
        // Not one of the words: warned of, and on.
        assert_eq!(mode(Some("1")), Mode::On);
        for bogus in ["2", "disabled", "verify-all", "\"0\""] {
            assert_eq!(mode(Some(bogus)), Mode::On, "{bogus:?}");
        }
    }

    #[test]
    fn source_digest_is_deterministic_and_non_zero() {
        let a = *source_digest();
        let b = *source_digest();
        assert_eq!(a, b);
        assert_ne!(a, [0; 32]);
    }

    #[test]
    fn source_digest_normalizes_crlf_to_lf() {
        let mut h_lf = blake3::Hasher::new();
        let mut h_crlf = blake3::Hasher::new();
        feed_normalized_lf(&mut h_lf, b"fn f() {\n    let x = 1;\n}\n");
        feed_normalized_lf(&mut h_crlf, b"fn f() {\r\n    let x = 1;\r\n}\r\n");
        assert_eq!(h_lf.finalize().as_bytes(), h_crlf.finalize().as_bytes());
    }

    #[test]
    fn build_config_changes_the_identity() {
        // Same sources, `Cargo.lock` and `rustc`, built another way: no file of
        // one build is read by the other.
        let configs = [
            "features=;target=x86_64-pc-windows-msvc;profile=release;opt-level=3;target-features=;rustflags=0",
            "features=diagnostics;target=x86_64-pc-windows-msvc;profile=release;opt-level=3;target-features=;rustflags=0",
            "features=;target=x86_64-unknown-linux-gnu;profile=release;opt-level=3;target-features=;rustflags=0",
            "features=;target=x86_64-pc-windows-msvc;profile=debug;opt-level=0;target-features=;rustflags=0",
            "features=;target=x86_64-pc-windows-msvc;profile=release;opt-level=3;target-features=avx2;rustflags=0",
            "features=;target=x86_64-pc-windows-msvc;profile=release;opt-level=3;target-features=;rustflags=1",
        ];
        let mut seen = std::collections::HashSet::new();
        for config in configs {
            let mut p = parts();
            p.build_config = config;
            assert!(seen.insert(p.identity()), "{config} shares an identity");
        }
        // This build's own configuration names each input.
        let own = env!("LARP_BUILD_CONFIG");
        for key in ["features=", ";target=", ";profile=", ";opt-level=", ";target-features=", ";rustflags="] {
            assert!(own.contains(key), "`LARP_BUILD_CONFIG` lacks {key}: {own}");
        }
        assert!(!own.contains(";target=;"), "`LARP_BUILD_CONFIG` has no target: {own}");
        assert_eq!(
            own.contains("diagnostics"),
            cfg!(feature = "diagnostics"),
            "`LARP_BUILD_CONFIG` features follow the build's: {own}"
        );
    }

    #[test]
    fn rustc_version_is_captured() {
        let ver = env!("LARP_RUSTC_VERSION");
        assert!(!ver.is_empty());
        assert_ne!(ver, "unknown");
    }

    const KEY_PROBE: &str = "TEST_LARP_TRANSLATION_KEY_PROBE";
    const KEY_PROBE_WAVE: &str = "TEST_LARP_TRANSLATION_KEY_WAVE";
    const KEY_PROBE_NATIVE16: &str = "TEST_LARP_TRANSLATION_KEY_NATIVE16";

    #[test]
    #[ignore = "started by translation_keys_switch_and_host_matrix in a fresh process"]
    fn translation_key_probe() {
        let Some(path) = std::env::var_os(KEY_PROBE) else { return };
        let lanes = std::env::var(KEY_PROBE_WAVE).unwrap().parse().unwrap();
        let native16 = std::env::var(KEY_PROBE_NATIVE16).unwrap() == "1";
        // The production probe may initialize a device and overwrite the cap.
        // Use the headless path before setting the simulated host capability.
        assert!(crate::host::host_cell().set(None).is_ok());
        larp_shader::emit::set_host_max_wave(lanes);
        larp_shader::emit::set_host_native16(native16);
        let mut current = parts();
        current.sources = *source_digest();
        current.build_config = env!("LARP_BUILD_CONFIG");
        current.translation = translation_settings();
        current.env = blob_env(std::env::vars_os());
        let keys = [current.identity(), crate::shader_cache::tests::live_key()];
        std::fs::write(path, keys.concat()).unwrap();
    }

    #[test]
    fn resolved_translation_settings_are_not_hashed_again_as_raw_environment() {
        for name in TRANSLATION_SETTINGS_ENV {
            let lowercase = name.to_ascii_lowercase();
            for key in [*name, lowercase.as_str()] {
                assert!(
                    blob_env([(OsString::from(key), OsString::from("1"))].into_iter()).is_empty(),
                    "{key} must be represented by resolved translation settings or ignored at runtime"
                );
            }
        }
        assert_eq!(
            blob_env([(OsString::from("LARP_X"), OsString::from("1"))].into_iter()).len(),
            1
        );
    }

    #[test]
    fn translation_keys_switch_and_host_matrix() {
        let path = std::env::temp_dir().join(format!("larp-key-matrix-{}", std::process::id()));
        let probe = |switches: &[(&str, &str)], lanes: &str, native16: &str| {
            let mut cmd = std::process::Command::new(std::env::current_exe().unwrap());
            cmd.args(["--exact", "pipeline::manifest::tests::translation_key_probe", "--ignored"])
                .env(KEY_PROBE, &path)
                .env(KEY_PROBE_WAVE, lanes)
                .env(KEY_PROBE_NATIVE16, native16);
            for name in larp_shader::SWITCHES {
                cmd.env_remove(name);
            }
            cmd.envs(switches.iter().copied());
            let output = cmd.output().unwrap();
            assert!(output.status.success(), "{switches:?}: {}", String::from_utf8_lossy(&output.stdout));
            let bytes = std::fs::read(&path).unwrap();
            std::fs::remove_file(&path).unwrap();
            let [manifest, shader]: [[u8; 32]; 2] = [bytes[..32].try_into().unwrap(), bytes[32..].try_into().unwrap()];
            (manifest, shader)
        };
        let (manifest, shader) = probe(&[], "64", "0");
        let recorded = encode(&manifest, vec![(name(1), [4u8; SCOPE], name(2))]);
        let check = |label, (candidate_manifest, candidate_shader), reuse| {
            assert_eq!(decode(&recorded, &candidate_manifest).is_some(), reuse, "{label}");
            assert_eq!(candidate_shader == shader, reuse, "{label}");
            crate::shader_cache::tests::assert_key_reuse(&shader, &candidate_shader, reuse);
        };
        check("host wave capability", probe(&[], "32", "0"), false);
        // A host that could run native 16-bit code keeps its translations until it is asked for.
        check("native16 host, not asked for", probe(&[], "64", "1"), true);
        let opt = |mask, native16| probe(&[("LARP_SHADER_OPT", mask)], "64", native16);
        check("native16 in use", opt("1151", "1"), false);
        assert_ne!(opt("1151", "1"), opt("1151", "0"), "native 16-bit code and its fallback");
        check("native16 switch", probe(&[("LARP_HOST_NATIVE16", "0")], "64", "0"), true);
        for (key, value, changes) in [
            ("LARP_SHADER_OPT", "0", true),
            ("LARP_MESH_EDGE_FLAGS", "1", true),
            ("LARP_MESH_EDGE_FLAGS", "0", false),
            ("LARP_SHADER_LOOP_LIMIT", "16", larp_shader::emit::sites::counted()),
            ("LARP_LOOP_REPORT", "1", larp_shader::emit::sites::counted()),
            ("LARP_LOOP_REPORT", "0", false),
        ] {
            check(key, probe(&[(key, value)], "64", "0"), !changes);
        }
        assert_eq!(
            probe(&[("LARP_MESH_EDGE_FLAGS", "1 ")], "64", "0"),
            probe(&[("LARP_MESH_EDGE_FLAGS", "1")], "64", "0"),
            "cmd padding must leave both identities unchanged",
        );

        let d2 = "LARP_SHADER_D2";
        check("default passes", opt("127", "0"), true);
        for value in ["0", "off", "false", "no", "", "invalid"] {
            check(d2, probe(&[(d2, value)], "64", "0"), true);
        }
        let on = probe(&[(d2, "1")], "64", "0");
        check(d2, on, false);
        for value in ["on", "true", "yes"] {
            assert_eq!(probe(&[(d2, value)], "64", "0"), on, "{d2}={value}");
        }
        assert_eq!(probe(&[("LARP_SHADER_OPT", "127"), (d2, "1")], "64", "0"), on);

        // Keep every default pass except LOADS.
        let no_loads = ("LARP_SHADER_OPT", "111");
        let without_loads = probe(&[no_loads], "64", "0");
        check("LOADS disabled", without_loads, false);
        for value in ["1", "on", "true", "0", "off", "false"] {
            assert_eq!(probe(&[no_loads, (d2, value)], "64", "0"), without_loads, "{d2}={value}");
        }
    }

    #[test]
    fn translation_keys_invalidate_after_a_shader_source_edit() {
        let sources = larp_shader::sources();
        let original = sources[0];
        let edited = format!("{original}\n// changed shader source");
        let replace = |inputs: &[&'static str]| {
            inputs.iter().map(|&s| if s == original { &edited } else { s }).collect::<Vec<_>>()
        };
        let shader = crate::shader_cache::tests::key_for_sources(sources);
        let edited_shader = crate::shader_cache::tests::key_for_sources(&replace(sources));
        let mut manifest = parts();
        manifest.sources = *source_digest();
        let recorded = encode(&manifest.identity(), vec![(name(1), [4u8; SCOPE], name(2))]);
        manifest.sources = source_digest_from(
            env!("LARP_RUSTC_VERSION"),
            include_str!("../../../../Cargo.lock"),
            &replace(sources),
            PIPELINE_SOURCES,
        );
        assert!(decode(&recorded, &manifest.identity()).is_none());
        crate::shader_cache::tests::assert_key_reuse(&shader, &edited_shader, false);
    }

    #[test]
    fn translation_keys_do_not_repeat_raw_shader_switches() {
        for &name in larp_shader::SWITCHES {
            for key in [name.to_owned(), name.to_ascii_lowercase()] {
                assert!(blob_env([(key.into(), "1".into())].into_iter()).is_empty(), "{name}");
            }
            let unrelated = format!("{name}_OTHER");
            assert_eq!(blob_env([(unrelated.into(), "1".into())].into_iter()).len(), 1);
        }
    }

    #[test]
    fn translation_keys_keep_the_manifest_after_a_workspace_version_bump() {
        let old_lock = "version = 4\n\n[[package]]\nname = \"larp-gpu\"\nversion = \"0.1.0\"\n";
        let new_lock = old_lock.replace("0.1.0", "0.1.1");
        let make_parts = |lock: &str| {
            let mut identity = parts();
            identity.sources = source_digest_from("rustc", lock, &[], &[]);
            identity
        };
        let old = make_parts(old_lock);
        let new = make_parts(&new_lock);
        let stored = encode(&old.identity(), vec![(name(1), [4u8; SCOPE], name(2))]);
        assert_eq!(decode(&stored, &new.identity()).and_then(|entries| entries.get(&name(1)).copied()), Some(([4u8; SCOPE], name(2))));
        assert_eq!(make_parts(&new_lock.replace('\n', "\r\n")).identity(), old.identity());

        let registry = format!("{old_lock}source = \"registry+https://example.invalid\"\n");
        let registry_upgrade = registry.replace("0.1.0", "0.1.1");
        assert_ne!(make_parts(&registry).identity(), make_parts(&registry_upgrade).identity());
    }

    #[test]
    fn source_digest_boundary_preserves_unrelated_rebuilds_and_invalidates_included_inputs() {
        // (a) `source_digest()` hashes the exact live build inputs through `source_digest_from`.
        let live_digest = source_digest_from(
            env!("LARP_RUSTC_VERSION"),
            include_str!("../../../../Cargo.lock"),
            larp_shader::sources(),
            PIPELINE_SOURCES,
        );
        assert_eq!(live_digest, *source_digest());

        // `PIPELINE_SOURCES` only tracks `larp-gpu` modules, never `larp-hle` or other crates.
        for &(path, _) in PIPELINE_SOURCES {
            assert!(!path.contains("larp-hle"), "unexpected non-gpu path: {path}");
            assert!(!path.starts_with("../"), "unexpected out-of-crate path: {path}");
            assert!(path.ends_with(".rs"), "expected rust source path: {path}");
        }

        // (b) An unrelated rebuild (e.g. an HLE/audio/input-only change) leaves all
        // included digest inputs untouched, keeping `Parts::identity()` and the manifest.
        let rustc_version = "rustc 1.85.0 (000000000 2025-01-01)";
        let cargo_lock = "version = 4\n[[package]]\nname = \"larp-gpu\"\nversion = \"0.1.0\"\n";
        let shader_sources = ["fn emit_a() {}\n", "fn emit_b() {}\n"];
        let pipeline_sources = [
            ("pipeline/host.rs", "fn host() {}\n"),
            ("pipeline/known.rs", "fn known() {}\n"),
        ];

        let base_digest = source_digest_from(
            rustc_version,
            cargo_lock,
            &shader_sources,
            &pipeline_sources,
        );
        let mut base = parts();
        base.sources = base_digest;
        let bytes = encode(
            &base.identity(),
            vec![(name(1), [4u8; SCOPE], name(2)), (name(3), [4u8; SCOPE], name(4))],
        );

        let rebuilt_digest = source_digest_from(
            rustc_version,
            cargo_lock,
            &shader_sources,
            &pipeline_sources,
        );
        assert_eq!(rebuilt_digest, base_digest);
        let mut rebuilt = base.clone();
        rebuilt.sources = rebuilt_digest;
        assert_eq!(rebuilt.identity(), base.identity());
        let decoded = decode(&bytes, &rebuilt.identity())
            .expect("unrelated rebuild invalidated the warm manifest");
        assert_eq!(decoded.get(&name(1)), Some(&([4u8; SCOPE], name(2))));
        assert_eq!(decoded.get(&name(3)), Some(&([4u8; SCOPE], name(4))));

        // (c) Mutating any included input changes both the digest and `Parts::identity()`
        // and invalidates the encoded warm manifest.
        let cases: [(&str, [u8; 32]); 9] = [
            (
                "rustc_version",
                source_digest_from(
                    "rustc 1.86.0 (111111111 2025-02-01)",
                    cargo_lock,
                    &shader_sources,
                    &pipeline_sources,
                ),
            ),
            (
                "cargo_lock",
                source_digest_from(
                    rustc_version,
                    "version = 4\n[[package]]\nname = \"larp-gpu\"\nversion = \"0.1.0\"\ndependencies = [\n \"blake3\",\n]\n",
                    &shader_sources,
                    &pipeline_sources,
                ),
            ),
            (
                "shader_sources content",
                source_digest_from(
                    rustc_version,
                    cargo_lock,
                    &["fn emit_a() { let _ = 1; }\n", "fn emit_b() {}\n"],
                    &pipeline_sources,
                ),
            ),
            (
                "shader_sources added",
                source_digest_from(
                    rustc_version,
                    cargo_lock,
                    &["fn emit_a() {}\n", "fn emit_b() {}\n", "fn emit_c() {}\n"],
                    &pipeline_sources,
                ),
            ),
            (
                "shader_sources removed",
                source_digest_from(
                    rustc_version,
                    cargo_lock,
                    &["fn emit_a() {}\n"],
                    &pipeline_sources,
                ),
            ),
            (
                "pipeline_sources path",
                source_digest_from(
                    rustc_version,
                    cargo_lock,
                    &shader_sources,
                    &[
                        ("pipeline/host_alt.rs", "fn host() {}\n"),
                        ("pipeline/known.rs", "fn known() {}\n"),
                    ],
                ),
            ),
            (
                "pipeline_sources content",
                source_digest_from(
                    rustc_version,
                    cargo_lock,
                    &shader_sources,
                    &[
                        ("pipeline/host.rs", "fn host() {}\n"),
                        ("pipeline/known.rs", "fn known() { let _ = 1; }\n"),
                    ],
                ),
            ),
            (
                "pipeline_sources added",
                source_digest_from(
                    rustc_version,
                    cargo_lock,
                    &shader_sources,
                    &[
                        ("pipeline/host.rs", "fn host() {}\n"),
                        ("pipeline/known.rs", "fn known() {}\n"),
                        ("pipeline/extra.rs", "fn extra() {}\n"),
                    ],
                ),
            ),
            (
                "pipeline_sources removed",
                source_digest_from(
                    rustc_version,
                    cargo_lock,
                    &shader_sources,
                    &[("pipeline/host.rs", "fn host() {}\n")],
                ),
            ),
        ];

        let mut seen_digests = std::collections::HashSet::from([base_digest]);
        let mut seen_identities = std::collections::HashSet::from([base.identity()]);
        for (label, changed_digest) in cases {
            assert_ne!(changed_digest, base_digest, "{label} did not change source_digest_from");
            assert!(seen_digests.insert(changed_digest), "{label} collided on source_digest_from");
            let mut changed = base.clone();
            changed.sources = changed_digest;
            let changed_identity = changed.identity();
            assert_ne!(changed_identity, base.identity(), "{label} did not change identity");
            assert!(seen_identities.insert(changed_identity), "{label} collided on identity");
            assert!(
                decode(&bytes, &changed_identity).is_none(),
                "{label} failed to invalidate the warm manifest"
            );
        }
    }
}
