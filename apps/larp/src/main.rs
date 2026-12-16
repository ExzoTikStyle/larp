//! `larp`: the command-line front end.
//!
//! Every command reads the user's own files and writes only to stdout or to
//! the user's cache directory (outside the repository).

/// `println!` and `eprintln!` for this crate, over `larp_core::out`: the
/// standard ones panic when the write fails (a closed pipe, a full disk),
/// which from a hook the title calls ends the game. Defined before the
/// modules, so every one of them says its lines through these. (Tests
/// keep the standard ones, whose lines the test harness captures.)
#[cfg(not(test))]
macro_rules! println {
    ($($line:tt)*) => {
        ::larp_core::out::stdout(format_args!($($line)*))
    };
}
// (In some builds only the tests say a line to the standard error.)
#[cfg(not(test))]
#[allow(unused_macros)]
macro_rules! eprintln {
    ($($line:tt)*) => {
        ::larp_core::out::stderr(format_args!($($line)*))
    };
}

mod advisor;
mod agility;
mod census;
mod copyback;
mod fgtools;
mod header;
mod heap_events;
mod hooks;
mod host_name;
mod hud_virtual;
mod inspect;
mod mips;
mod mods;
#[cfg(windows)]
mod nvprofile;
mod own_log;
mod pieces;
mod recommend;
mod run;
mod safe_mode;
mod shader;
mod startup_report;
mod subrender;
#[cfg(windows)]
mod tdr_cmd;
mod translate;
mod ziplogs;

use std::path::{Path, PathBuf};

use anyhow::Result;
use clap::{Parser, Subcommand, ValueEnum};

fn open_shader_replacements() -> Result<()> {
    let built = include_str!(concat!(env!("OUT_DIR"), "/shader-replacements.txt"));
    larp_gpu::shader_replace::open(built).map_err(anyhow::Error::msg)
}

// Verified against bundled libmimalloc-sys-0.1.49 v3 (`mimalloc/v3/include/mimalloc.h`);
// requires mimalloc v3 (not `v2`, where `_mi_option_last == 38`).
const MI_OPTION_PURGE_DELAY: std::ffi::c_int = 15;
const MI_OPTION_PAGE_COMMIT_ON_DEMAND: std::ffi::c_int = 40;
const PURGE_DELAY_MS: std::ffi::c_long = 200;

unsafe extern "C" {
    fn mi_option_set_default(option: std::ffi::c_int, value: std::ffi::c_long);
    #[cfg(test)]
    fn mi_option_get(option: std::ffi::c_int) -> std::ffi::c_long;
}

static MIMALLOC_TUNED: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

#[inline]
fn ensure_mimalloc_tuned() {
    if MIMALLOC_TUNED.load(std::sync::atomic::Ordering::Acquire) == 2 {
        return;
    }
    init_mimalloc_tuning();
}

#[cold]
fn init_mimalloc_tuning() {
    use std::sync::atomic::Ordering::{Acquire, AcqRel, Release};
    if MIMALLOC_TUNED.compare_exchange(0, 1, AcqRel, Acquire).is_ok() {
        // SAFETY: `mi_option_set_default` does not allocate and preserves explicit `MIMALLOC_*` env overrides.
        unsafe {
            mi_option_set_default(MI_OPTION_PURGE_DELAY, PURGE_DELAY_MS);
            mi_option_set_default(MI_OPTION_PAGE_COMMIT_ON_DEMAND, 1);
        }
        MIMALLOC_TUNED.store(2, Release);
    } else {
        while MIMALLOC_TUNED.load(Acquire) != 2 {
            std::hint::spin_loop();
        }
    }
}

struct TunedMiMalloc;

// SAFETY: `ensure_mimalloc_tuned` completes before delegating to `mimalloc::MiMalloc`, whose `GlobalAlloc` contract is preserved.
unsafe impl std::alloc::GlobalAlloc for TunedMiMalloc {
    #[inline]
    unsafe fn alloc(&self, layout: std::alloc::Layout) -> *mut u8 {
        ensure_mimalloc_tuned();
        unsafe { mimalloc::MiMalloc.alloc(layout) }
    }

    #[inline]
    unsafe fn alloc_zeroed(&self, layout: std::alloc::Layout) -> *mut u8 {
        ensure_mimalloc_tuned();
        unsafe { mimalloc::MiMalloc.alloc_zeroed(layout) }
    }

    #[inline]
    unsafe fn dealloc(&self, ptr: *mut u8, layout: std::alloc::Layout) {
        unsafe { mimalloc::MiMalloc.dealloc(ptr, layout) }
    }

    #[inline]
    unsafe fn realloc(&self, ptr: *mut u8, layout: std::alloc::Layout, new_size: usize) -> *mut u8 {
        ensure_mimalloc_tuned();
        unsafe { mimalloc::MiMalloc.realloc(ptr, layout, new_size) }
    }
}

/// The process's allocator: mimalloc v3 (3.3.2, as the `mimalloc` crate
/// bundles it with its default features), whose per-thread heaps keep the
/// translation workers and the recording threads from queueing on the
/// system heap's locks. It replaces no `malloc`: only what goes through
/// Rust's global allocator comes from mimalloc (ours, and the blocks
/// `XMemAllocDefault` takes with `std::alloc::alloc`), while the title's
/// CRT `malloc`, `XMemVirtualAlloc`, the graphics runtime and the driver
/// keep the system's heaps and `VirtualAlloc`, and no block is freed by an
/// allocator other than its own. Its memory comes from `VirtualAlloc` with
/// no fixed address, only a hint from 2 TiB up that falls back to an
/// address the OS picks when that range is taken, so its blocks normally
/// lie above 2^40 as the system heap's do: the same exposure, not a
/// guarantee. `TunedMiMalloc` sets defaults `MI_OPTION_PURGE_DELAY = 200` ms
/// and `MI_OPTION_PAGE_COMMIT_ON_DEMAND = 1` before the first allocation
/// (while preserving explicit `MIMALLOC_*` environment overrides).
#[cfg(not(feature = "diagnostics"))]
#[global_allocator]
static HEAP: TunedMiMalloc = TunedMiMalloc;

/// In diagnostics builds every block of ours is counted on its way to
/// mimalloc (`larp_gpu` `copystat`'s memory lines). Only this binary's own
/// `diagnostics` feature selects it: other binaries and the tests, and a
/// build that turns on just `larp-gpu/diagnostics` (feature unification
/// included), leave their allocator uncounted and those counters at zero.
#[cfg(feature = "diagnostics")]
#[global_allocator]
static HEAP: larp_gpu::Counting<TunedMiMalloc> = larp_gpu::Counting(TunedMiMalloc);

#[derive(Parser)]
#[command(
    name = "larp",
    version,
    about = "Run an Xbox Series title natively on Windows"
)]
struct Cli {
    /// Display language (e.g. en, de, fr, es, pl, pt-BR, ru, tr, zh-CN, zh-TW, auto).
    #[arg(long, global = true, value_name = "TAG")]
    lang: Option<String>,
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Summarise one PE image: headers, sections, imports, TLS, build id.
    Inspect {
        file: PathBuf,
        /// List every imported function.
        #[arg(long)]
        imports: bool,
        /// List every exported function.
        #[arg(long)]
        exports: bool,
    },
    /// Aggregate the imports of every PE image under the given paths and
    /// show which ones our runtime covers. Defaults to the game directory
    /// (`LARP_GAME_DIR`).
    Census {
        paths: Vec<PathBuf>,
        /// Do not count host pass-through as covered.
        #[arg(long)]
        strict: bool,
        /// List every missing `dll!function`, most used first.
        #[arg(long)]
        missing: bool,
    },
    /// List the `dll!export` pairs an import library describes.
    LibExports {
        lib: PathBuf,
        /// List every export, not just per-DLL counts.
        #[arg(long)]
        list: bool,
    },
    /// Find shader containers in files or directories (also inside engine
    /// archives, if uncompressed) and report their layout.
    ShaderInfo {
        paths: Vec<PathBuf>,
        /// Print one line per container found.
        #[arg(long)]
        verbose: bool,
        /// Also list the decoded native instructions (implies --verbose).
        #[arg(long)]
        disasm: bool,
    },
    /// Run every shader found (containers, SGD5 files) through the
    /// translator and report what it cannot handle yet.
    Translate {
        paths: Vec<PathBuf>,
        /// Check emitted DXIL with dxil.dll's validator (`LARP_DXIL`,
        /// else the newest Windows SDK's).
        #[arg(long)]
        validate: bool,
        /// Also create a host D3D12 pipeline for each emitted shader.
        #[arg(long)]
        pipelines: bool,
        /// Print one line per program and outcome.
        #[arg(long)]
        list: bool,
        /// Worker threads (default: every logical core).
        #[arg(long)]
        jobs: Option<std::num::NonZeroUsize>,
    },
    /// Prepare, map and bind a title executable; with --execute, run it.
    Run {
        exe: PathBuf,
        /// What unimplemented imports do when called.
        #[arg(long, value_enum, default_value_t = Unimplemented::Trap)]
        unimplemented: Unimplemented,
        /// Disable host pass-through (everything must be implemented by us).
        #[arg(long)]
        strict: bool,
        /// Actually start the title. Without it, stop after binding.
        #[arg(long)]
        execute: bool,
        /// The console model the title sees (device type, memory). Without
        /// it, the one chosen in the settings menu, else Series X.
        #[arg(long, value_enum)]
        console: Option<Console>,
        /// The title's budget for streamed memory (texture levels and
        /// geometry) in MB, in place of the one it sets for the console it
        /// sees: for a card with less memory than that console. Lower
        /// only; the title drops levels to fit.
        #[arg(long, value_name = "MB", value_parser = parse_budget_mb)]
        stream_budget: Option<u64>,
        /// The budget of the card's memory the layer goes by, in MB, in
        /// place of the system's where it is lower: for a card other
        /// programs share, or to run as a smaller card.
        #[arg(long, value_name = "MB", value_parser = parse_budget_mb)]
        card_budget: Option<u64>,
        /// Crash recovery: no mods, no MFG Unlocker, no frame generation,
        /// windowed, a separate pipeline cache, and conservative budgets.
        /// Also `LARP_SAFE_MODE=1`.
        #[arg(long)]
        safe: bool,
        /// `--safe` and no upscaler and no replacement shaders. Also
        /// `LARP_SAFE_STRICT=1`.
        #[arg(long)]
        safe_strict: bool,
        /// Arguments for the title, after `--` (it reads the whole command
        /// line; a title that relaunches itself passes some).
        #[arg(last = true)]
        title_args: Vec<String>,
    },
    /// Show the paths the environment gives (`LARP_GAME_DIR`,
    /// `LARP_CACHE_DIR`, `LARP_DATA_DIR`), resolved without creating
    /// directories.
    Config {
        /// Print only this resolved path, alone on one line, for scripts.
        #[arg(long, value_enum, value_name = "KEY")]
        get: Option<ConfigKey>,
    },
    /// Show the settings that work best on this PC (card, memory, processor,
    /// display) beside what is set now, each with its reason. Changes nothing
    /// unless `--apply` is given.
    Recommend {
        /// The title's executable or folder (default: `LARP_GAME_DIR`).
        exe: Option<PathBuf>,
        /// Write the recommended lines to `settings.ini` and the menu's file.
        #[arg(long)]
        apply: bool,
    },
    /// Bundle the latest logs and settings into a ZIP. Review it for personal information before sharing.
    ZipLogs {
        /// The active play log when the launcher writes it outside the package.
        #[arg(long)]
        play_log: Option<PathBuf>,
    },
    /// Report startup timings from the latest play.log without starting the game.
    StartupReport {
        /// Use a specific log instead of looking in the usual logs folders.
        #[arg(long, value_name = "FILE")]
        log: Option<PathBuf>,
    },
    /// Show or set Windows' GPU timeout (`TdrDelay`, `TdrDdiDelay`) so slow
    /// frames are not reset as a hung GPU. Setting needs Administrator and a
    /// restart of Windows.
    #[cfg(windows)]
    Tdr {
        /// Seconds the GPU may take before Windows resets it (5 to 60). Only
        /// raises: a value already at or above it is kept.
        #[arg(long, value_name = "SECONDS")]
        delay: Option<u32>,
        /// Delete both values, back to Windows' defaults.
        #[arg(long, conflicts_with = "delay")]
        reset: bool,
    },
    /// Inspect or configure NVIDIA's driver profile for larp: shader heap
    /// (`0x001ABC0F`), isolated DXCache directory (`0x00199FFF`), and shader
    /// disk-cache size cap (`0x00AC8497`).
    #[cfg(windows)]
    NvProfile {
        /// Set the shader heap to 1024 or 2048 MiB (requires Administrator).
        #[arg(long, value_name = "MB")]
        mb: Option<u32>,
        /// Isolate NVIDIA's DXCache (`0x00199FFF`) into `<cache_dir>/nv-dxcache` (requires Administrator).
        #[arg(long, conflicts_with = "dxcache_dir")]
        isolate_dxcache: bool,
        /// Isolate NVIDIA's DXCache (`0x00199FFF`) into a specific local directory (requires Administrator).
        #[arg(long, value_name = "DIR", conflicts_with = "isolate_dxcache")]
        dxcache_dir: Option<PathBuf>,
        /// Set per-profile NVIDIA shader disk-cache cap (`0x00AC8497`): 4096..=1048576 MiB or `unlimited` (requires Administrator).
        #[arg(long, value_name = "MB|unlimited", value_parser = nvprofile::parse_dxcache_mb)]
        dxcache_mb: Option<u32>,
        /// Also apply settings to an existing non-LARP NVIDIA profile if an executable already belongs to one.
        #[arg(long)]
        allow_existing_profile: bool,
        /// Remove the "Larp (shader heap)" profile (requires Administrator).
        #[arg(long, conflicts_with_all = ["mb", "isolate_dxcache", "dxcache_dir", "dxcache_mb", "allow_existing_profile", "exes"])]
        remove: bool,
        /// Extra executables to check by name or full path; write options install by basename.
        #[arg(long = "exe", value_name = "EXE")]
        exes: Vec<String>,
    },
}

#[derive(Clone, Copy, ValueEnum)]
enum Unimplemented {
    Trap,
    Zero,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
enum Console {
    SeriesX,
    SeriesS,
}

const MAX_BUDGET_MB: u64 = 1_048_576;

fn parse_budget_mb(value: &str) -> Result<u64, String> {
    let mb = value
        .parse::<u64>()
        .map_err(|_| format!("budget must be a positive integer in MB (1..={MAX_BUDGET_MB})"))?;
    if (1..=MAX_BUDGET_MB).contains(&mb) {
        Ok(mb)
    } else {
        Err(format!(
            "budget must be a positive integer in MB (1..={MAX_BUDGET_MB})"
        ))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RelaunchState {
    Ready,
    Unconfirmed { disabled_zone_trace: bool },
}

fn prepare_relaunch(
    is_run: bool,
    wait_previous: impl FnOnce() -> bool,
    disable_zone_trace: impl FnOnce() -> bool,
) -> RelaunchState {
    if !is_run || wait_previous() {
        return RelaunchState::Ready;
    }
    let disabled_zone_trace = disable_zone_trace();
    RelaunchState::Unconfirmed {
        disabled_zone_trace,
    }
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    let is_run = matches!(cli.command, Command::Run { .. });
    // Wait for any relaunched predecessor before `own_log::keep()` or trace/log
    // startup so the child cannot race on `logs\play.log` or truncate a shared
    // `LARP_ZONE_TRACE` file; if exit is not confirmed, drop `LARP_ZONE_TRACE`.
    let relaunch_state = prepare_relaunch(
        is_run,
        larp_hle::modules::lifecycle::wait_for_previous,
        || {
            let had_trace = std::env::var_os("LARP_ZONE_TRACE").is_some();
            // SAFETY: single-threaded startup before logging, Tracy, or title threads read the env.
            unsafe { std::env::remove_var("LARP_ZONE_TRACE") };
            had_trace
        },
    );
    // Read first (it loads no Direct3D 12): a run started by itself (as Steam
    // starts it), with no launcher to keep the log, keeps it in the package's
    // logs\play.log as the launchers do, from its first line on.
    if is_run {
        own_log::keep();
    }
    agility::choose();
    larp_core::logging::init();
    if let RelaunchState::Unconfirmed { disabled_zone_trace } = relaunch_state {
        if disabled_zone_trace {
            tracing::warn!(
                "relaunch: predecessor exit was not confirmed; disabling shared LARP_ZONE_TRACE output for this run"
            );
        } else {
            tracing::warn!(
                "relaunch: predecessor exit was not confirmed; continuing launch without waiting longer"
            );
        }
    }
    #[cfg(feature = "diagnostics")]
    let _trace = {
        struct Flush;
        impl Drop for Flush {
            fn drop(&mut self) {
                larp_tracy::flush();
            }
        }
        Flush
    };
    larp_tracy::thread_name("larp-main");
    larp_tracy::wait_for_profiler();
    larp_core::i18n::initialize(cli.lang.as_deref());
    match cli.command {
        Command::Inspect {
            file,
            imports,
            exports,
        } => inspect::run(&file, imports, exports),
        Command::Census {
            paths,
            strict,
            missing,
        } => census::run(paths, strict, missing),
        Command::LibExports { lib, list } => inspect::lib_exports(&lib, list),
        Command::ShaderInfo {
            paths,
            verbose,
            disasm,
        } => shader::run(paths, verbose || disasm, disasm),
        Command::Translate {
            paths,
            validate,
            pipelines,
            list,
            jobs,
        } => {
            // `LARP_VIEW_LIMIT=<null slot>`: translate as on a host whose view heap is capped
            // there, with the end of the title's slots that follows from it.
            if let Some(n) = view_limit_from_env(std::env::var("LARP_VIEW_LIMIT").ok().as_deref()) {
                larp_hle::translate_as_host(n);
            }
            translate::run(paths, validate, pipelines, list, jobs.map(std::num::NonZeroUsize::get))
        }
        Command::Run {
            exe,
            unimplemented,
            strict,
            execute,
            console,
            stream_budget,
            card_budget,
            safe,
            safe_strict,
            title_args,
        } => {
            // The log's first lines: which larp this is and what it runs on.
            header::print(&run_options(unimplemented, strict, execute, console, stream_budget, card_budget, title_args.len()));
            // Safe Mode first: its environment overrides must be in place
            // before the settings menu's choices (which read and write the
            // environment), the advisor, the mods, or the title. Budgets
            // and a console given on the command line are kept; the plan
            // carries the values in effect either way.
            //
            // The crash marker from an unclean previous run is read and
            // consumed here, before the title: it forces Safe Mode once for
            // this exact executable. A marker from another build, or a
            // truncated/corrupt one, is cleared and does not.
            let cache_dir = larp_core::Config::load()?.effective_cache_dir().to_path_buf();
            let marker = execute
                .then(|| safe_mode::CrashMarker::new(&cache_dir, &exe))
                .flatten();
            let marker_asked = marker
                .as_ref()
                .is_some_and(safe_mode::CrashMarker::take_previous);
            let (env_safe, env_strict) = safe_mode::from_env();
            // `LARP_SAFE_MODE=0` refuses the automatic Safe Mode the marker
            // asks for (#6366): a run killed under Proton leaves the marker,
            // and nothing could refuse the start that follows. The marker is
            // consumed either way, so a refused start clears it.
            let auto_refused = safe_mode::refuses_auto_from_env();
            if marker_asked && auto_refused {
                tracing::warn!(
                    "safe mode: LARP_SAFE_MODE=0 refused the automatic Safe Mode request from the previous \
                     crash marker; explicit safe-mode requests still apply"
                );
            }
            let previous_crash = marker_asked && !auto_refused;
            let safe_mode::Requests {
                safe_requested,
                strict_requested,
                safe_asked,
            } = safe_mode::requests(safe, safe_strict, env_safe, env_strict, previous_crash);
            let (console, stream_budget, card_budget) = if safe_requested {
                let mut plan = safe_mode::plan(
                    safe_requested,
                    strict_requested,
                    &cache_dir,
                    safe_mode::Given { console, stream_budget, card_budget },
                );
                if previous_crash {
                    plan = plan.from_previous_crash(safe_asked);
                }
                let optiscaler = fgtools::found()
                    .optiscaler
                    .as_ref()
                    .and_then(|(dll, ini)| safe_mode::OptiScalerBeside::of(dll, ini.as_ref()));
                plan = plan.with_optiscaler(optiscaler);
                safe_mode::apply(&plan);
                (plan.console, plan.stream_budget, plan.card_budget)
            } else {
                (console, stream_budget, card_budget)
            };
            // Save the real executable path, then apply the mod alias before
            // querying the driver. Loading `nvapi64.dll` can pull in a
            // `winmm.dll` proxy beside larp.exe as its own dependency.
            // A proxy or mod reads the process' name once, in its
            // `DllMain`, so `LARP_HOST_NAME` (see `host_name::apply`) has to
            // be in place by then, or a patch gated on that name stays off.
            #[cfg(windows)]
            let own = nvprofile::own_path();
            #[cfg(windows)]
            let own_exe = own
                .as_ref()
                .ok()
                .map(std::path::PathBuf::from)
                .or_else(|| std::env::current_exe().ok());
            #[cfg(not(windows))]
            let own_exe: Option<std::path::PathBuf> = None;
            let host = execute.then(host_name::apply);
            #[cfg(windows)]
            let read = nvprofile::startup_heap(own);
            #[cfg(not(windows))]
            let read: Option<larp_hle::settings::HeapRead> = None;
            larp_hle::settings::shader_heap_is(read.clone(), own_exe.as_deref());
            // The start options chosen in the settings menu, where the
            // environment and the command line leave them.
            let (stream_budget, card_budget) = run::menu_choices(&exe, stream_budget, card_budget);
            if let Some(host) = host {
                advisor::check(read.as_ref(), own_exe.as_deref());
                mods::load_all(host);
            }
            // Armed only for an executing run; `run` returning (Ok or Err)
            // is a clean exit, so the marker goes. A killed process leaves
            // it for the next start. An orderly title close ends the process
            // through `TerminateProcess`, which skips the cleanup after `run`
            // returns, so the clear is also registered to run when the
            // shutdown begins: a normal window close must not force Safe
            // Mode on the next launch.
            if let Some(marker) = &marker {
                marker.arm_for_run();
            }
            #[cfg(feature = "diagnostics")]
            larp_hle::modules::lifecycle::on_orderly_shutdown(Box::new(larp_tracy::flush));
            let result = run::run(
                &exe,
                unimplemented,
                strict,
                execute,
                console,
                stream_budget,
                card_budget,
                &title_args,
            );
            if let Some(marker) = &marker {
                marker.clear();
            }
            result
        }
        Command::Recommend { exe, apply } => {
            #[cfg(windows)]
            // The effective profile of this larp.exe by its full path, as at start (#4313).
            let heap = nvprofile::startup_heap(nvprofile::own_path());
            #[cfg(not(windows))]
            let heap = None;
            recommend::run(exe.as_deref(), apply, heap)
        }
        Command::Config { get } => show_config(get),
        Command::ZipLogs { play_log } => ziplogs::run(play_log.as_deref()),
        Command::StartupReport { log } => startup_report::run(log),
        #[cfg(windows)]
        Command::Tdr { delay, reset } => tdr_cmd::command(delay, reset),
        #[cfg(windows)]
        Command::NvProfile {
            mb,
            isolate_dxcache,
            dxcache_dir,
            dxcache_mb,
            allow_existing_profile,
            remove,
            exes,
        } => {
            if remove {
                nvprofile::remove()
            } else if mb.is_some()
                || isolate_dxcache
                || dxcache_dir.is_some()
                || dxcache_mb.is_some()
                || allow_existing_profile
            {
                let dxcache_dir = if isolate_dxcache {
                    Some(nvprofile::prepare_dxcache_dir(
                        &nvprofile::default_dxcache_dir()?,
                    )?)
                } else if let Some(dir) = dxcache_dir {
                    Some(nvprofile::prepare_dxcache_dir(&dir)?)
                } else {
                    None
                };
                let opts = nvprofile::InstallOptions {
                    heap_mb: mb,
                    dxcache_dir,
                    dxcache_mb,
                    allow_existing_profile,
                };
                let names = nvprofile::exe_names(Some(&nvprofile::own_name()), &exes);
                let installed = nvprofile::install(&opts, &names);
                if let Err(error) = &installed
                    && error.downcast_ref::<nvprofile::ExistingProfileRefused>().is_some()
                {
                    // Its own exit code, for the settings menu, which runs
                    // this hidden and cannot read the message.
                    eprintln!("Error: {error:?}");
                    std::process::exit(larp_hle::settings::NV_PROFILE_EXISTING_PROFILE_EXIT as i32);
                }
                installed
            } else {
                nvprofile::status(&exes)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::ffi::OsStr;
    use std::path::PathBuf;

    use super::{
        Cli, Command, ConfigKey, RelaunchState, config_get_path, describe_game_dir,
        parse_budget_mb, prepare_relaunch, resolved_pipelines, title_profile_paths,
    };
    use clap::Parser;

    #[test]
    fn relaunch_wait_disables_zone_trace_only_when_run_predecessor_is_unconfirmed() {
        let mut waited = false;
        let mut disabled = false;
        assert_eq!(
            prepare_relaunch(
                false,
                || {
                    waited = true;
                    false
                },
                || {
                    disabled = true;
                    true
                },
            ),
            RelaunchState::Ready
        );
        assert!(!waited);
        assert!(!disabled);

        let mut disabled = false;
        assert_eq!(
            prepare_relaunch(
                true,
                || true,
                || {
                    disabled = true;
                    true
                },
            ),
            RelaunchState::Ready
        );
        assert!(!disabled);

        assert_eq!(
            prepare_relaunch(true, || false, || true),
            RelaunchState::Unconfirmed {
                disabled_zone_trace: true
            }
        );
        assert_eq!(
            prepare_relaunch(true, || false, || false),
            RelaunchState::Unconfirmed {
                disabled_zone_trace: false
            }
        );
    }

    #[test]
    fn budget_parser_accepts_positive_values_without_shift_overflow() {
        assert_eq!(parse_budget_mb("1").unwrap(), 1);
        assert_eq!(parse_budget_mb("1048576").unwrap(), 1_048_576);
        assert!(parse_budget_mb("0").is_err());
        assert!(parse_budget_mb("1048577").is_err());
        assert!(parse_budget_mb("18446744073709551615").is_err());
    }

    #[test]
    fn run_accepts_the_safe_mode_flags() {
        for flags in [["--safe"], ["--safe-strict"]] {
            assert!(Cli::try_parse_from(["larp", "run", "game.exe", flags[0]]).is_ok(), "{flags:?}");
        }
    }

    #[test]
    fn run_budgets_reject_zero_and_values_above_one_tib() {
        for option in ["--stream-budget", "--card-budget"] {
            for value in ["0", "1048577"] {
                let parsed = Cli::try_parse_from(["larp", "run", "game.exe", option, value]);
                assert!(parsed.is_err(), "{option} {value} should be rejected");
            }
        }
        assert!(Cli::try_parse_from([
            "larp",
            "run",
            "game.exe",
            "--stream-budget",
            "1048576",
            "--card-budget",
            "1"
        ])
        .is_ok());
    }

    #[cfg(windows)]
    #[test]
    fn nv_profile_remove_rejects_install_and_executable_arguments() {
        for extra in [
            vec!["--mb", "1024"],
            vec!["--isolate-dxcache"],
            vec!["--dxcache-dir", r"C:\cache\nv"],
            vec!["--dxcache-mb", "unlimited"],
            vec!["--allow-existing-profile"],
            vec!["--exe", "other.exe"],
        ] {
            let mut argv = vec!["larp", "nv-profile", "--remove"];
            argv.extend(extra);
            let parsed = Cli::try_parse_from(argv);
            assert_eq!(
                parsed.err().unwrap().kind(),
                clap::error::ErrorKind::ArgumentConflict
            );
        }
        assert!(Cli::try_parse_from(["larp", "nv-profile", "--remove"]).is_ok());
        assert!(
            Cli::try_parse_from(["larp", "nv-profile", "--mb", "1024", "--exe", "other.exe"])
                .is_ok()
        );
    }

    #[cfg(windows)]
    #[test]
    fn nv_profile_dxcache_flags_validate_combinations_and_caps() {
        let conflict = Cli::try_parse_from([
            "larp",
            "nv-profile",
            "--isolate-dxcache",
            "--dxcache-dir",
            r"C:\cache\nv",
        ]);
        assert_eq!(
            conflict.err().unwrap().kind(),
            clap::error::ErrorKind::ArgumentConflict
        );

        for bad_cap in ["0", "1024", "4095", "1048577"] {
            let parsed = Cli::try_parse_from(["larp", "nv-profile", "--dxcache-mb", bad_cap]);
            assert_eq!(
                parsed.err().unwrap().kind(),
                clap::error::ErrorKind::ValueValidation,
                "cap {bad_cap} should be rejected"
            );
        }

        for ok_argv in [
            vec!["larp", "nv-profile", "--isolate-dxcache"],
            vec!["larp", "nv-profile", "--dxcache-dir", r"C:\cache\nv"],
            vec!["larp", "nv-profile", "--dxcache-mb", "unlimited"],
            vec!["larp", "nv-profile", "--dxcache-mb", "16384"],
            vec![
                "larp",
                "nv-profile",
                "--mb",
                "2048",
                "--isolate-dxcache",
                "--dxcache-mb",
                "unlimited",
            ],
            vec![
                "larp",
                "nv-profile",
                "--isolate-dxcache",
                "--allow-existing-profile",
            ],
            vec![
                "larp",
                "nv-profile",
                "--mb",
                "2048",
                "--allow-existing-profile",
            ],
        ] {
            assert!(Cli::try_parse_from(ok_argv.clone()).is_ok(), "{ok_argv:?}");
        }
    }

    #[cfg(windows)]
    #[test]
    fn nv_profile_allow_existing_profile_flag_defaults_false_and_parses_opt_in() {
        let default_cli = Cli::try_parse_from(["larp", "nv-profile", "--isolate-dxcache"]).unwrap();
        match default_cli.command {
            super::Command::NvProfile {
                isolate_dxcache,
                allow_existing_profile,
                ..
            } => {
                assert!(isolate_dxcache);
                assert!(!allow_existing_profile);
            }
            _ => panic!("expected NvProfile command"),
        }

        let opted_in = Cli::try_parse_from([
            "larp",
            "nv-profile",
            "--mb",
            "2048",
            "--isolate-dxcache",
            "--allow-existing-profile",
        ])
        .unwrap();
        match opted_in.command {
            super::Command::NvProfile {
                mb,
                isolate_dxcache,
                allow_existing_profile,
                ..
            } => {
                assert_eq!(mb, Some(2048));
                assert!(isolate_dxcache);
                assert!(allow_existing_profile);
            }
            _ => panic!("expected NvProfile command"),
        }

        let conflict = Cli::try_parse_from([
            "larp",
            "nv-profile",
            "--remove",
            "--allow-existing-profile",
        ]);
        assert_eq!(
            conflict.err().unwrap().kind(),
            clap::error::ErrorKind::ArgumentConflict
        );
    }

    #[test]
    fn config_get_parses_all_keys_and_resolves_effective_fallback_paths() {
        for (arg, expected) in [
            ("cache_dir", ConfigKey::CacheDir),
            ("data_dir", ConfigKey::DataDir),
            ("pipelines", ConfigKey::Pipelines),
        ] {
            let parsed = Cli::try_parse_from(["larp", "config", "--get", arg]).unwrap();
            assert!(matches!(parsed.command, Command::Config { get: Some(k) } if k == expected));
        }
        assert!(Cli::try_parse_from(["larp", "config", "--get", "cache"]).is_err());

        let root = std::env::temp_dir().join(format!("larp-main-config-get-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();

        let blocked = root.join("Game.larp-cache");
        std::fs::write(&blocked, b"not a directory").unwrap();
        let fallback = root.join("user-cache");
        let data_dir = root.join("data");
        let cfg = larp_core::Config {
            cache_dir: blocked.clone(),
            cache_fallback: Some(fallback.clone()),
            data_dir: data_dir.clone(),
            ..Default::default()
        };

        assert_eq!(
            config_get_path(&cfg, ConfigKey::CacheDir, None, None, None),
            fallback
        );
        assert_eq!(
            config_get_path(&cfg, ConfigKey::DataDir, None, None, None),
            data_dir
        );
        assert_eq!(
            config_get_path(&cfg, ConfigKey::Pipelines, None, None, None),
            fallback.join("pipelines")
        );

        let override_dir = root.join("custom-pso");
        let override_str = override_dir.to_string_lossy().into_owned();
        let ini_path = root.join("7952987A").join("settings.ini");
        assert_eq!(
            config_get_path(
                &cfg,
                ConfigKey::Pipelines,
                None,
                Some(override_str.as_str()),
                Some(&ini_path),
            ),
            override_dir
        );
        assert!(!override_dir.exists(), "config --get must not create override dir");

        let blocked_str = blocked.to_string_lossy().into_owned();
        let (dir, _, rejected) = resolved_pipelines(
            &cfg,
            Some(OsStr::new(&blocked_str)),
            None,
            None,
        );
        assert_eq!(dir, fallback.join("pipelines"));
        assert_eq!(rejected, Some(blocked));
        assert!(!fallback.exists(), "config --get must not create fallback dir");

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn config_distinguishes_a_game_file_from_its_directory() {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
        assert_eq!(describe_game_dir(Some(dir)), dir.display().to_string());
        assert!(describe_game_dir(Some(&dir.join("Cargo.toml"))).contains("expected a directory"));
    }

    #[test]
    fn config_resolves_title_specific_save_and_storage_paths() {
        let data_dir = std::path::PathBuf::from("data");
        let manifest = "<Game><TitleId>7952987A</TitleId></Game>";
        let (title_id, profile, saves, storage) =
            title_profile_paths(&data_dir, manifest).expect("manifest has a title id");
        assert_eq!(title_id, 0x7952_987A);
        assert_eq!(profile, data_dir.join("7952987A"));
        assert_eq!(saves, profile.join("saves"));
        assert_eq!(storage, profile.join("storage"));
    }

    #[test]
    fn config_does_not_guess_save_paths_without_a_title_id() {
        assert!(title_profile_paths(std::path::Path::new("data"), "<Game/>").is_none());
    }
}

/// `larp run`'s options in words, for the log's `launch` line: the ones
/// given, without the title's path or its arguments' text.
fn run_options(
    unimplemented: Unimplemented,
    strict: bool,
    execute: bool,
    console: Option<Console>,
    stream_budget: Option<u64>,
    card_budget: Option<u64>,
    title_args: usize,
) -> String {
    let mut options = Vec::new();
    match console {
        Some(Console::SeriesX) => options.push("--console series-x".to_owned()),
        Some(Console::SeriesS) => options.push("--console series-s".to_owned()),
        None => options.push("no --console (the settings menu's choice, else Series X)".to_owned()),
    }
    if execute {
        options.push("--execute".to_owned());
    }
    if strict {
        options.push("--strict".to_owned());
    }
    if matches!(unimplemented, Unimplemented::Zero) {
        options.push("--unimplemented zero".to_owned());
    }
    if let Some(mb) = stream_budget {
        options.push(format!("--stream-budget {mb}"));
    }
    if let Some(mb) = card_budget {
        options.push(format!("--card-budget {mb}"));
    }
    if title_args > 0 {
        options.push(format!("{title_args} arguments for the title"));
    }
    options.join(" ")
}

#[cfg(test)]
#[test]
fn run_options_are_said_without_the_titles_path() {
    assert_eq!(
        run_options(Unimplemented::Trap, false, true, Some(Console::SeriesS), None, Some(6144), 0),
        "--console series-s --execute --card-budget 6144"
    );
    assert_eq!(
        run_options(Unimplemented::Zero, true, false, None, Some(2500), None, 2),
        "no --console (the settings menu's choice, else Series X) --strict --unimplemented zero --stream-budget 2500 2 arguments for the title"
    );
}

fn describe_game_dir(path: Option<&std::path::Path>) -> String {
    match path {
        Some(p) if p.is_dir() => p.display().to_string(),
        Some(p) if p.is_file() => format!("{}  (expected a directory, got a file)", p.display()),
        Some(p) => format!("{}  (does not exist)", p.display()),
        None => "(not set)".to_owned(),
    }
}

/// A path `larp config --get` prints on its own.
#[derive(Clone, Copy, PartialEq, Eq, Debug, ValueEnum)]
enum ConfigKey {
    #[value(name = "cache_dir")]
    CacheDir,
    #[value(name = "data_dir")]
    DataDir,
    #[value(name = "pipelines")]
    Pipelines,
}

fn config_get_path(
    cfg: &larp_core::Config,
    key: ConfigKey,
    env: Option<&std::ffi::OsStr>,
    setting: Option<&str>,
    settings: Option<&Path>,
) -> PathBuf {
    match key {
        ConfigKey::CacheDir => cfg.effective_cache_dir().to_path_buf(),
        ConfigKey::DataDir => cfg.data_dir.clone(),
        ConfigKey::Pipelines => resolved_pipelines(cfg, env, setting, settings).0,
    }
}

pub(crate) fn title_settings_file(cfg: &larp_core::Config) -> Option<PathBuf> {
    let game = cfg.game_dir.as_deref()?;
    let manifest = std::fs::read_to_string(game.join("MicrosoftGame.config")).ok()?;
    let title = larp_hle::runtime::Title::from_manifest(&manifest);
    Some(cfg.data_dir.join(format!("{:08X}", title.id)).join("settings.ini"))
}

fn title_profile_paths(
    data_dir: &Path,
    manifest: &str,
) -> Option<(u32, PathBuf, PathBuf, PathBuf)> {
    let title_id = larp_hle::runtime::Title::from_manifest(manifest).id;
    (title_id != 0).then(|| {
        let profile = data_dir.join(format!("{title_id:08X}"));
        (
            title_id,
            profile.clone(),
            profile.join("saves"),
            profile.join("storage"),
        )
    })
}

fn show_config(get: Option<ConfigKey>) -> Result<()> {
    let cfg = larp_core::Config::load()?;
    if let Some(key) = get {
        let path = match key {
            ConfigKey::Pipelines => {
                let settings = title_settings_file(&cfg);
                let setting = settings
                    .as_deref()
                    .and_then(|s| larp_hle::settings::layer_value(s, "pipeline_cache_dir"));
                let env = std::env::var_os("LARP_PIPELINE_CACHE_DIR");
                config_get_path(&cfg, key, env.as_deref(), setting.as_deref(), settings.as_deref())
            }
            _ => config_get_path(&cfg, key, None, None, None),
        };
        println!("{}", path.display());
        return Ok(());
    }

    let effective_cache = cfg.effective_cache_dir();
    let game = describe_game_dir(cfg.game_dir.as_deref());
    let tag = larp_core::i18n::language();
    let lang_name = larp_core::i18n::language_name(tag).unwrap_or(tag);
    println!("language    : {tag} ({lang_name})");
    println!("game_dir    : {game}");
    println!("cache_dir   : {}", effective_cache.display());
    println!("data_dir    : {}", cfg.data_dir.display());
    let title_paths = cfg
        .game_dir
        .as_deref()
        .and_then(|dir| std::fs::read_to_string(dir.join("MicrosoftGame.config")).ok())
        .and_then(|manifest| title_profile_paths(&cfg.data_dir, &manifest));
    if let Some((title_id, profile, saves, storage)) = title_paths {
        println!("title_id    : {title_id:08X}");
        println!("profile_dir : {}", profile.display());
        println!("saves_dir   : {}", saves.display());
        println!("storage_dir : {}", storage.display());
    } else {
        println!(
            "save_paths  : (unresolved; LARP_GAME_DIR must contain MicrosoftGame.config with Game/TitleId)"
        );
    }
    // The pipeline folder as `larp run` picks it (`run::pipelines_dir`),
    // shown without making it. Its settings file is the title's, named by
    // the game folder's manifest.
    let settings = title_settings_file(&cfg);
    let setting = settings
        .as_deref()
        .and_then(|s| larp_hle::settings::layer_value(s, "pipeline_cache_dir"));
    let env = std::env::var_os("LARP_PIPELINE_CACHE_DIR");
    let (pipelines, from, rejected_override) =
        resolved_pipelines(&cfg, env.as_deref(), setting.as_deref(), settings.as_deref());
    println!("pipelines   : {}  ({from})", pipelines.display());
    for p in cfg
        .game_dir
        .as_deref()
        .into_iter()
        .chain([effective_cache, cfg.data_dir.as_path(), pipelines.as_path()])
        .chain(rejected_override.as_deref())
    {
        if let Err(e) = larp_core::ensure_outside_repo(p) {
            println!("POLICY VIOLATION: {e}");
        }
    }
    Ok(())
}

/// Resolves the effective pipeline folder (`larp run`'s `pipelines_dir`),
/// probing without creating directories and falling back to the effective
/// cache's `pipelines` when an override is unusable.
pub(crate) fn resolved_pipelines(
    cfg: &larp_core::Config,
    env: Option<&std::ffi::OsStr>,
    setting: Option<&str>,
    settings: Option<&std::path::Path>,
) -> (PathBuf, String, Option<PathBuf>) {
    let default_pipelines = cfg.effective_cache_subdir("pipelines");
    let (_, from) = pipelines_shown(&default_pipelines, env, setting, settings);
    match larp_core::config::pipelines_override(env, setting) {
        Some((override_dir, _)) => match larp_core::config::cache_dir_usable(&override_dir) {
            Ok(usable) => (usable, from, None),
            Err(err) => (
                default_pipelines,
                format!(
                    "the cache's pipelines folder, fallback because {} is unusable ({err:#})",
                    override_dir.display()
                ),
                Some(override_dir),
            ),
        },
        None => (default_pipelines, from, None),
    }
}

/// The pipeline folder `larp run` uses and what chose it
/// (`larp_core::config::pipelines_override`: the environment's, then the
/// title's settings file `settings`, else `default_pipelines`).
fn pipelines_shown(
    default_pipelines: &std::path::Path,
    env: Option<&std::ffi::OsStr>,
    setting: Option<&str>,
    settings: Option<&std::path::Path>,
) -> (std::path::PathBuf, String) {
    use larp_core::config::{PipelinesFrom, pipelines_override};
    match pipelines_override(env, setting) {
        Some((dir, PipelinesFrom::Env)) => (dir, "from LARP_PIPELINE_CACHE_DIR".to_owned()),
        Some((dir, PipelinesFrom::Settings)) => (
            dir,
            format!("from pipeline_cache_dir in {}", settings.map_or("settings.ini".into(), |s| s.display().to_string())),
        ),
        None => (default_pipelines.to_path_buf(), "the cache's pipelines folder, the default".to_owned()),
    }
}

#[cfg(test)]
#[test]
fn config_shows_the_pipeline_folder_run_uses() {
    use std::ffi::OsStr;
    use std::path::Path;
    let default_pipelines = Path::new(r"D:\cache\pipelines");
    let ini = Path::new(r"D:\data\7952987A\settings.ini");
    let (dir, from) = pipelines_shown(default_pipelines, Some(OsStr::new(r"D:\pc")), Some(r"F:\pc"), Some(ini));
    assert_eq!((dir.as_path(), from.as_str()), (Path::new(r"D:\pc"), "from LARP_PIPELINE_CACHE_DIR"));
    let (dir, from) = pipelines_shown(default_pipelines, Some(OsStr::new("")), Some(r"F:\pc"), Some(ini));
    assert_eq!(dir, Path::new(r"F:\pc"));
    assert_eq!(from, r"from pipeline_cache_dir in D:\data\7952987A\settings.ini");
    let (dir, from) = pipelines_shown(default_pipelines, None, None, Some(ini));
    assert_eq!((dir, from.as_str()), (default_pipelines.to_path_buf(), "the cache's pipelines folder, the default"));
}

#[cfg(test)]
#[test]
fn translate_requires_a_positive_worker_count() {
    let zero = Cli::try_parse_from(["larp", "translate", "--jobs", "0"]);
    assert_eq!(zero.err().unwrap().kind(), clap::error::ErrorKind::ValueValidation);
    assert!(Cli::try_parse_from(["larp", "translate", "--jobs", "1"]).is_ok());
    assert!(Cli::try_parse_from(["larp", "translate"]).is_ok());
}

/// Paths given on the command line, or the game directory (`LARP_GAME_DIR`).
pub(crate) fn default_paths(paths: Vec<PathBuf>) -> Result<Vec<PathBuf>> {
    use anyhow::Context;

    let paths = if paths.is_empty() {
        vec![larp_core::Config::load()?.game_dir.context("no paths given and LARP_GAME_DIR is not set")?]
    } else {
        paths
    };
    for root in &paths {
        std::fs::metadata(root).with_context(|| format!("opening scan root {}", root.display()))?;
    }
    Ok(paths)
}

#[cfg(test)]
#[test]
fn scans_report_a_missing_root_even_when_another_exists() {
    let file = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("Cargo.toml");
    let missing = file.join("missing");
    assert!(default_paths(vec![file.clone()]).is_ok());
    let err = default_paths(vec![file, missing.clone()]).unwrap_err();
    assert!(err.to_string().contains(&*missing.to_string_lossy()));
}

/// Parses the diagnostic null-slot override. Trim shell-added whitespace, as other LARP switches do.
fn view_limit_from_env(value: Option<&str>) -> Option<u32> {
    value.and_then(|value| value.trim().parse().ok())
}

#[cfg(test)]
mod view_limit_tests {
    use super::view_limit_from_env;

    #[test]
    fn view_limit_accepts_shell_whitespace() {
        assert_eq!(view_limit_from_env(Some(" 1024 ")), Some(1024));
        assert_eq!(view_limit_from_env(Some("1024 ")), Some(1024));
        assert_eq!(view_limit_from_env(Some("\t1024\n")), Some(1024));
    }

    #[test]
    fn view_limit_ignores_missing_or_invalid_values() {
        for value in [None, Some(""), Some("   "), Some("abc"), Some("4294967296")] {
            assert_eq!(view_limit_from_env(value), None, "{value:?}");
        }
    }
}

#[cfg(test)]
mod mimalloc_tuning_tests {
    use std::alloc::{GlobalAlloc, Layout};

    use super::{
        MI_OPTION_PAGE_COMMIT_ON_DEMAND, MI_OPTION_PURGE_DELAY, MIMALLOC_TUNED, PURGE_DELAY_MS, TunedMiMalloc,
        ensure_mimalloc_tuned, mi_option_get,
    };

    #[test]
    fn mimalloc_defaults_are_tuned_when_env_unset() {
        ensure_mimalloc_tuned();
        assert_eq!(MIMALLOC_TUNED.load(std::sync::atomic::Ordering::Acquire), 2);
        if std::env::var_os("MIMALLOC_PURGE_DELAY").is_none() {
            assert_eq!(unsafe { mi_option_get(MI_OPTION_PURGE_DELAY) }, PURGE_DELAY_MS);
        }
        if std::env::var_os("MIMALLOC_PAGE_COMMIT_ON_DEMAND").is_none() {
            assert_eq!(unsafe { mi_option_get(MI_OPTION_PAGE_COMMIT_ON_DEMAND) }, 1);
        }
    }

    #[test]
    fn tuned_mimalloc_alloc_realloc_dealloc_roundtrip() {
        let initial = Layout::from_size_align(64, 16).unwrap();
        let grown = Layout::from_size_align(256, 16).unwrap();
        unsafe {
            let p = TunedMiMalloc.alloc_zeroed(initial);
            assert!(!p.is_null());
            assert!(std::slice::from_raw_parts(p, initial.size()).iter().all(|&b| b == 0));
            let p2 = TunedMiMalloc.realloc(p, initial, grown.size());
            assert!(!p2.is_null());
            TunedMiMalloc.dealloc(p2, grown);
        }
    }
}
