//! Surgical working-set trimming for the NVIDIA driver's mapped shader cache
//! files (`LARP_DRIVER_CACHE_TRIM`).
//!
//! NVIDIA's D3D12 driver maps its shader cache files
//! (`%LOCALAPPDATA%\NVIDIA\DXCache`, `.nvph` files and their tables of
//! contents) into the process that creates pipelines, and the pages it reads
//! remain in the process working set (several GiB after compiling pipelines).
//! On systems with 16–24 GiB of RAM, those resident cache pages push active
//! title memory out of the working set. Because they are clean file-backed
//! views, removing them from the working set places them on Windows' standby
//! list, where Windows reuses them first under memory pressure and satisfies
//! any later read with a soft fault (or from disk) without data loss.
//!
//! An idle-priority background worker walks the process address space via
//! `VirtualQuery`, keeps only committed clean mapped file views
//! (`MEM_MAPPED`, `MEM_COMMIT`, `PAGE_READONLY` or `PAGE_READWRITE`) whose NT
//! path (`K32GetMappedFileNameW`) lies under the NVIDIA driver cache folder,
//! verifies via `K32QueryWorkingSetEx` that the slice has resident, unlocked
//! pages, and calls `VirtualUnlock` in paced 64 MiB slices. On unlocked pages,
//! `VirtualUnlock` is documented by Microsoft to remove the range from the
//! process working set (returning `ERROR_NOT_LOCKED`). Unlike
//! `EmptyWorkingSet` or `SetProcessWorkingSetSize(-1, -1)` (which evict the
//! entire process working set, including active title RAM) or
//! `OfferVirtualMemory` (private memory only), this targets only the driver's
//! mapped cache views.
//!
//! `LARP_DRIVER_CACHE_TRIM`: disabled by default (unset, empty, `auto`, and
//! `0`/`off`/`false`/`no` keep the worker off); `1`/`on`/`true`/`yes` enables
//! it explicitly. Keeping the default off avoids unvalidated working-set
//! eviction until a 16–24 GiB native Windows NVIDIA soak confirms a net
//! benefit without frame-time regression. Runtime-only: does not affect
//! shader translation or pipeline cache keys (`Cache: NONE`).

use std::ffi::OsStr;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::time::{Duration, Instant};

/// Environment variable controlling NVIDIA driver cache working-set trimming.
const SWITCH: &str = "LARP_DRIVER_CACHE_TRIM";
/// Periodic address-space walk interval, in milliseconds.
const PERIOD_MS: u64 = 60_000;
/// Quiet time after a burst of newly created pipelines before walking, in ms.
const QUIET_MS: u64 = 150;
/// Minimum interval between two consecutive walks, in milliseconds.
const GAP_MS: u64 = 5_000;
/// Maximum bytes passed to a single `VirtualUnlock` call (64 MiB).
const PIECE: usize = 64 << 20;
/// Pause between paced 64 MiB trim slices, in milliseconds.
const PIECE_SLEEP_MS: u64 = 2;
/// Standard Windows file-mapping page size (4 KiB).
const PAGE: usize = 4096;
/// UTF-16 buffer capacity for `K32GetMappedFileNameW`.
const NAME_CAP: usize = 1024;
/// Bit 0 (`Valid`) in `PSAPI_WORKING_SET_EX_BLOCK::Flags`.
const WS_EX_VALID: usize = 1 << 0;
/// Bit 22 (`Locked`) in `PSAPI_WORKING_SET_EX_BLOCK::Flags`.
const WS_EX_LOCKED: usize = 1 << 22;

/// Reason the driver cache trimmer was enabled or disabled.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Why {
    AskedOn,
    AskedOff,
    /// Explicit `auto`: kept off by default pending a 16–24 GiB native Windows
    /// NVIDIA soak.
    AutoOff,
    /// Unset, empty, or invalid value: disabled by default.
    DefaultOff,
}

impl Why {
    fn text(self) -> &'static str {
        match self {
            Self::AskedOn => "asked (LARP_DRIVER_CACHE_TRIM=1)",
            Self::AskedOff => "asked off (LARP_DRIVER_CACHE_TRIM=0)",
            Self::AutoOff => "auto (off by default; set LARP_DRIVER_CACHE_TRIM=1 to opt in)",
            Self::DefaultOff => "off by default (set LARP_DRIVER_CACHE_TRIM=1 to opt in)",
        }
    }
}

/// Decides whether driver cache trimming should run from the raw
/// `LARP_DRIVER_CACHE_TRIM` value. Only explicit on words
/// (`1`/`on`/`true`/`yes`) enable the worker; unset, empty, `auto`, off words,
/// and invalid values (which warn via `larp_core::switch::asked_in`) keep it
/// disabled.
fn decide(value: Option<&OsStr>) -> (bool, Why) {
    if let Some(text) = value.and_then(OsStr::to_str)
        && larp_core::switch::match_word(larp_core::switch::unquoted(text), &["auto"]).is_some()
    {
        return (false, Why::AutoOff);
    }
    match larp_core::switch::asked_in(SWITCH, value) {
        Some(true) => (true, Why::AskedOn),
        Some(false) => (false, Why::AskedOff),
        None => (false, Why::DefaultOff),
    }
}

/// Whether an NT mapped file path (from `K32GetMappedFileNameW`, e.g.
/// `\Device\HarddiskVolume3\Users\...\AppData\Local\NVIDIA\DXCache\foo.nvph`)
/// refers to a file inside the NVIDIA driver shader cache folders
/// (`...\NVIDIA\DXCache\` or legacy `...\NVIDIA Corporation\NV_Cache\`).
fn is_driver_cache_path(path: &[u16]) -> bool {
    const FOLDERS: [&str; 2] = ["\\nvidia\\dxcache\\", "\\nvidia corporation\\nv_cache\\"];
    if path.is_empty() {
        return false;
    }
    let normalized: String = char::decode_utf16(path.iter().copied())
        .map(|c| match c {
            Ok('/') => '\\',
            Ok(c) => c.to_ascii_lowercase(),
            Err(_) => '\u{fffd}',
        })
        .collect();
    FOLDERS.iter().any(|folder| {
        normalized.find(folder).is_some_and(|idx| {
            let tail = &normalized[idx + folder.len()..];
            !tail.is_empty() && !tail.ends_with('\\')
        })
    })
}

/// Whether a `VirtualQuery` region is a committed, accessible, non-executable,
/// non-copy-on-write mapped file view (`MEM_MAPPED` + `MEM_COMMIT` with
/// `PAGE_READONLY` or `PAGE_READWRITE` and no guard/nocache/write-combine bits).
fn is_clean_committed_view(state: u32, mem_type: u32, protect: u32) -> bool {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_MAPPED, PAGE_READONLY, PAGE_READWRITE,
    };
    mem_type == MEM_MAPPED
        && state == MEM_COMMIT
        && matches!(protect, PAGE_READONLY | PAGE_READWRITE)
}

/// Milliseconds until the next walk, given `now`, the timestamp of the previous
/// walk (`last_pass`), and the timestamp of the newest pipeline created since
/// that walk (`made_since`), on a shared monotonic clock. Returns `None` when
/// a walk is due immediately.
fn wait_ms(now: u64, last_pass: u64, made_since: Option<u64>) -> Option<u64> {
    let mut due = last_pass.saturating_add(PERIOD_MS);
    if let Some(made) = made_since {
        let burst_due = made
            .saturating_add(QUIET_MS)
            .max(last_pass.saturating_add(GAP_MS));
        due = due.min(burst_due);
    }
    (now < due).then(|| due - now)
}

/// Summary of working-set residency for a slice queried via `K32QueryWorkingSetEx`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct ResidentSummary {
    resident_pages: usize,
    any_locked: bool,
}

/// Trims `views` in slices of at most `piece` bytes using injectable OS hooks:
/// `query_resident` reports resident/locked pages in a slice, `unlock_range`
/// evicts unlocked pages from the working set, and `pause` sleeps between
/// trimmed slices and returns `false` if shutdown was requested.
///
/// Returns the total bytes removed from the working set across all slices.
fn trim_with(
    views: &[(usize, usize)],
    piece: usize,
    mut query_resident: impl FnMut(usize, usize) -> ResidentSummary,
    mut unlock_range: impl FnMut(usize, usize),
    mut pause: impl FnMut() -> bool,
) -> u64 {
    if piece == 0 {
        return 0;
    }
    let mut trimmed = 0u64;
    for &(base, size) in views {
        if size == 0 {
            continue;
        }
        let Some(end) = base.checked_add(size) else {
            continue;
        };
        let mut at = base;
        while at < end {
            let len = (end - at).min(piece);
            let before = query_resident(at, len);
            if before.resident_pages > 0 && !before.any_locked {
                unlock_range(at, len);
                let after = query_resident(at, len);
                let dropped_pages = before.resident_pages.saturating_sub(after.resident_pages);
                trimmed = trimmed.saturating_add((dropped_pages as u64).saturating_mul(PAGE as u64));
                if !pause() {
                    return trimmed;
                }
            }
            match at.checked_add(len) {
                Some(next) if next > at => at = next,
                _ => break,
            }
        }
    }
    trimmed
}

/// Shared synchronization state between callers (`pipeline_made`, `shutdown`)
/// and the background trimmer thread. Protected by a `Mutex` paired with a
/// `Condvar` so there are no lost wakeups and no lock-free ordering hazards.
struct Shared {
    stop: bool,
    waiting_idle: bool,
    made_seq: u64,
    last_made_ms: u64,
}

/// Owns the background trimmer thread and stops/joins it cleanly on drop.
struct Worker {
    shared: Arc<(Mutex<Shared>, Condvar)>,
    handle: Option<std::thread::JoinHandle<()>>,
}

impl Worker {
    /// Spawns a trimmer worker driven by `now_ms`, per-thread `init`, and `run_pass`.
    fn spawn_with<S, F>(
        name: &str,
        now_ms: fn() -> u64,
        init: impl FnOnce() -> S + Send + 'static,
        mut run_pass: F,
    ) -> std::io::Result<Self>
    where
        F: FnMut(&mut S, &Arc<(Mutex<Shared>, Condvar)>, bool) + Send + 'static,
    {
        let shared = Arc::new((
            Mutex::new(Shared {
                stop: false,
                waiting_idle: false,
                made_seq: 0,
                last_made_ms: 0,
            }),
            Condvar::new(),
        ));
        let worker_shared = Arc::clone(&shared);
        let handle = std::thread::Builder::new()
            .name(name.into())
            .spawn(move || {
                let mut local = init();
                let mut last_pass = now_ms();
                let mut seen_seq = 0u64;
                loop {
                    let (pass_seq, burst) = {
                        let (lock, cvar) = &*worker_shared;
                        let mut state = lock.lock().unwrap_or_else(|e| e.into_inner());
                        loop {
                            if state.stop {
                                return;
                            }
                            let made_since = (state.made_seq != seen_seq).then_some(state.last_made_ms);
                            let now = now_ms();
                            match wait_ms(now, last_pass, made_since) {
                                None => break (state.made_seq, made_since.is_some()),
                                Some(wait) => {
                                    state.waiting_idle = made_since.is_none();
                                    let (guard, _) = cvar
                                        .wait_timeout(state, Duration::from_millis(wait))
                                        .unwrap_or_else(|e| e.into_inner());
                                    state = guard;
                                    state.waiting_idle = false;
                                }
                            }
                        }
                    };
                    // Lock released before running address-space walks or Win32 trims.
                    run_pass(&mut local, &worker_shared, burst);
                    seen_seq = pass_seq;
                    last_pass = now_ms();
                }
            })?;
        Ok(Self {
            shared,
            handle: Some(handle),
        })
    }

    /// Signals the worker to stop and joins its thread.
    fn stop(&mut self) {
        {
            let (lock, cvar) = &*self.shared;
            let mut state = lock.lock().unwrap_or_else(|e| e.into_inner());
            state.stop = true;
            cvar.notify_all();
        }
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

impl Drop for Worker {
    fn drop(&mut self) {
        self.stop();
    }
}

/// Sleeps up to `PIECE_SLEEP_MS` between trim slices, waking immediately if
/// shutdown is requested. Returns `true` to continue trimming, `false` to stop.
fn pause_slice(shared: &Arc<(Mutex<Shared>, Condvar)>) -> bool {
    let (lock, cvar) = &**shared;
    let state = lock.lock().unwrap_or_else(|e| e.into_inner());
    if state.stop {
        return false;
    }
    let (state, _) = cvar
        .wait_timeout(state, Duration::from_millis(PIECE_SLEEP_MS))
        .unwrap_or_else(|e| e.into_inner());
    !state.stop
}

/// Whether the background trimmer is active and `SHARED` has been initialized.
static ON: AtomicBool = AtomicBool::new(false);
/// Published before `ON` is set with `Release`; read after `ON` is loaded with `Acquire`.
static SHARED: OnceLock<Arc<(Mutex<Shared>, Condvar)>> = OnceLock::new();
/// Owns the running worker thread so [`shutdown`] can stop and join it cleanly.
static WORKER: Mutex<Option<Worker>> = Mutex::new(None);

/// Decides once at host device creation whether to trim NVIDIA DXCache views
/// from the working set, and starts the idle-priority worker thread if opted in.
pub(crate) fn start() {
    static STARTED: OnceLock<()> = OnceLock::new();
    STARTED.get_or_init(|| {
        let asked = std::env::var_os(SWITCH);
        let (on, why) = decide(asked.as_deref());
        tracing::info!(
            on,
            why = why.text(),
            "memory: driver shader cache trim (LARP_DRIVER_CACHE_TRIM; on: mapped NVIDIA DXCache \
             views are trimmed from the working set every 60 s and after pipeline bursts)"
        );
        if !on {
            return;
        }
        let spawned = Worker::spawn_with(
            "larp-driver-cache-trim",
            crate::host::now_ms,
            || {
                set_idle_priority();
                (0u64, Vec::new())
            },
            |(total_trimmed, pages), shared, burst| {
                let began = Instant::now();
                let found = views();
                let mapped = found
                    .iter()
                    .fold(0u64, |acc, &(_, size)| acc.saturating_add(size as u64));
                let trimmed = trim(&found, pages, || pause_slice(shared));
                *total_trimmed = total_trimmed.saturating_add(trimmed);
                let ms = u64::try_from(began.elapsed().as_millis()).unwrap_or(u64::MAX);
                tracing::debug!(
                    views = found.len(),
                    mapped_mb = mapped >> 20,
                    trimmed_mb = trimmed >> 20,
                    total_trimmed_mb = *total_trimmed >> 20,
                    ms,
                    burst,
                    "memory: driver shader cache trimmed from the working set"
                );
            },
        );
        match spawned {
            Ok(worker) => {
                let _ = SHARED.set(Arc::clone(&worker.shared));
                let mut slot = WORKER.lock().unwrap_or_else(|e| e.into_inner());
                *slot = Some(worker);
                drop(slot);
                // Release: pairs with the Acquire load in `pipeline_made()`,
                // which then reads `SHARED`.
                ON.store(true, Ordering::Release);
            }
            Err(error) => {
                tracing::warn!(%error, "memory: driver shader cache trim thread did not start");
            }
        }
    });
}

/// Notifies the trimmer that a host pipeline was just created, scheduling a
/// post-burst walk once pipeline creation goes quiet.
pub(crate) fn pipeline_made() {
    // Acquire: pairs with the Release store in `start()` after publishing `SHARED`.
    if !ON.load(Ordering::Acquire) {
        return;
    }
    let Some(shared) = SHARED.get() else {
        return;
    };
    let now = crate::host::now_ms();
    let (lock, cvar) = &**shared;
    let mut state = lock.lock().unwrap_or_else(|e| e.into_inner());
    state.made_seq = state.made_seq.wrapping_add(1);
    state.last_made_ms = now;
    if state.waiting_idle {
        state.waiting_idle = false;
        cvar.notify_one();
    }
}

/// Stops and joins the background NVIDIA DXCache trimmer thread, if running.
pub fn shutdown() {
    // Release: signals future `pipeline_made()` calls to skip locking `SHARED`.
    ON.store(false, Ordering::Release);
    let worker = {
        let mut slot = WORKER.lock().unwrap_or_else(|e| e.into_inner());
        slot.take()
    };
    drop(worker);
}

/// Lowers the current thread to Windows idle priority so address-space walks
/// never preempt title or rendering threads.
fn set_idle_priority() {
    use windows_sys::Win32::System::Threading::{
        GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_IDLE,
    };
    // SAFETY: `GetCurrentThread()` returns the valid pseudo-handle of the
    // calling thread, and `THREAD_PRIORITY_IDLE` is a documented priority constant.
    unsafe {
        SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_IDLE);
    }
}

/// Walks our process address space and returns `(base, size)` for committed,
/// clean mapped file views whose backing file lies in the NVIDIA driver cache.
fn views() -> Vec<(usize, usize)> {
    use windows_sys::Win32::System::Memory::{MEMORY_BASIC_INFORMATION, VirtualQuery};
    use windows_sys::Win32::System::ProcessStatus::K32GetMappedFileNameW;
    use windows_sys::Win32::System::Threading::GetCurrentProcess;

    let mut found = Vec::new();
    let mut name = vec![0u16; NAME_CAP];
    let name_cap_u32 = u32::try_from(name.len()).expect("NAME_CAP fits u32");
    // Cache the path check per allocation base: a mapped view is one allocation
    // that can span multiple adjacent regions.
    let mut last: Option<(usize, bool)> = None;
    let mut at = 0usize;
    loop {
        // SAFETY: `MEMORY_BASIC_INFORMATION` is a plain Win32 POD struct where
        // all-zero bytes are valid.
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: queries the current process's own virtual address space into
        // `info` with its exact byte size; never dereferences `at`.
        let got = unsafe {
            VirtualQuery(
                at as *const _,
                &mut info,
                size_of::<MEMORY_BASIC_INFORMATION>(),
            )
        };
        if got < size_of::<MEMORY_BASIC_INFORMATION>() || info.RegionSize == 0 {
            break;
        }
        let base = info.BaseAddress as usize;
        if is_clean_committed_view(info.State, info.Type, info.Protect) {
            let allocation = info.AllocationBase as usize;
            let matches_cache = match last {
                Some((prev_alloc, matched)) if prev_alloc == allocation => matched,
                _ => {
                    // SAFETY: `GetCurrentProcess()` is the valid pseudo-handle of
                    // the current process, and `name` is writable for `name_cap_u32`
                    // UTF-16 code units.
                    let n = unsafe {
                        K32GetMappedFileNameW(
                            GetCurrentProcess(),
                            allocation as *const _,
                            name.as_mut_ptr(),
                            name_cap_u32,
                        )
                    } as usize;
                    let matched = n > 0 && is_driver_cache_path(&name[..n.min(name.len())]);
                    last = Some((allocation, matched));
                    matched
                }
            };
            if matches_cache {
                found.push((base, info.RegionSize));
            }
        }
        match base.checked_add(info.RegionSize) {
            Some(next) if next > at => at = next,
            _ => break,
        }
    }
    found
}

/// Drops resident, unlocked pages of `views` from our working set in [`PIECE`]
/// slices, calling `pause` between trimmed slices. Returns total bytes dropped.
fn trim(
    views: &[(usize, usize)],
    pages: &mut Vec<windows_sys::Win32::System::ProcessStatus::PSAPI_WORKING_SET_EX_INFORMATION>,
    pause: impl FnMut() -> bool,
) -> u64 {
    use windows_sys::Win32::System::Memory::VirtualUnlock;
    trim_with(
        views,
        PIECE,
        |at, len| resident_summary(at, len, pages),
        |at, len| {
            // SAFETY: `[at, at + len)` is a committed mapped range of our own
            // address space with no locked pages (verified by `resident_summary`);
            // on unlocked pages `VirtualUnlock` is documented to remove them
            // from the working set and fail with `ERROR_NOT_LOCKED`. If the
            // driver concurrently unmapped the view, Win32 simply returns failure.
            unsafe {
                VirtualUnlock(at as *const _, len);
            }
        },
        pause,
    )
}

/// Queries `K32QueryWorkingSetEx` for `[at, at + len)` and returns how many
/// pages are currently resident in the working set and whether any resident
/// page is locked (`VirtualLock`). Returns zeros on any Win32 or overflow edge.
fn resident_summary(
    at: usize,
    len: usize,
    pages: &mut Vec<windows_sys::Win32::System::ProcessStatus::PSAPI_WORKING_SET_EX_INFORMATION>,
) -> ResidentSummary {
    use windows_sys::Win32::System::ProcessStatus::{
        K32QueryWorkingSetEx, PSAPI_WORKING_SET_EX_INFORMATION,
    };
    use windows_sys::Win32::System::Threading::GetCurrentProcess;

    let empty = ResidentSummary {
        resident_pages: 0,
        any_locked: false,
    };
    if len == 0 {
        return empty;
    }
    let n = len.div_ceil(PAGE);
    let Some(total_bytes) = n.checked_mul(size_of::<PSAPI_WORKING_SET_EX_INFORMATION>()) else {
        return empty;
    };
    let Ok(bytes) = u32::try_from(total_bytes) else {
        return empty;
    };
    pages.clear();
    pages.reserve(n.saturating_sub(pages.capacity()));
    for k in 0..n {
        let Some(offset) = k.checked_mul(PAGE) else {
            return empty;
        };
        let Some(addr) = at.checked_add(offset) else {
            return empty;
        };
        pages.push(PSAPI_WORKING_SET_EX_INFORMATION {
            VirtualAddress: addr as *mut _,
            ..Default::default()
        });
    }
    // SAFETY: `GetCurrentProcess()` is the current process pseudo-handle and
    // `pages` contains `n` initialized elements spanning exactly `bytes` bytes.
    let ok = unsafe {
        K32QueryWorkingSetEx(GetCurrentProcess(), pages.as_mut_ptr().cast(), bytes)
    };
    if ok == 0 {
        return empty;
    }
    let mut resident_pages = 0usize;
    let mut any_locked = false;
    for entry in pages.iter() {
        // SAFETY: `Flags` is a `usize` covering the entire `PSAPI_WORKING_SET_EX_BLOCK`
        // union, written by `K32QueryWorkingSetEx` above.
        let flags = unsafe { entry.VirtualAttributes.Flags };
        if flags & WS_EX_VALID != 0 {
            resident_pages += 1;
            if flags & WS_EX_LOCKED != 0 {
                any_locked = true;
            }
        }
    }
    ResidentSummary {
        resident_pages,
        any_locked,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::OsString;
    use std::os::windows::ffi::OsStringExt;
    use std::sync::atomic::AtomicUsize;

    fn wide(s: &str) -> Vec<u16> {
        s.encode_utf16().collect()
    }

    #[test]
    fn decide_is_default_off_and_requires_explicit_opt_in() {
        // Only explicit opt-in switch words enable the worker.
        for on in [
            "1",
            "on",
            " ON ",
            "true",
            " TRUE ",
            "yes",
            "\"1\"",
            "\"on\"",
            " \"true\" ",
        ] {
            assert_eq!(
                decide(Some(OsStr::new(on))),
                (true, Why::AskedOn),
                "switch={on:?}"
            );
        }
        // Explicit off switch words keep the worker disabled.
        for off in ["0", "off", "False", "no", "\"0\"", " \"off\" "] {
            assert_eq!(
                decide(Some(OsStr::new(off))),
                (false, Why::AskedOff),
                "switch={off:?}"
            );
        }
        // Explicit `auto` keeps the worker disabled until a target soak justifies it.
        for auto in ["auto", " AUTO ", "\"auto\"", " \"Auto\" "] {
            assert_eq!(
                decide(Some(OsStr::new(auto))),
                (false, Why::AutoOff),
                "auto={auto:?}"
            );
        }
        // Unset, empty, and unknown values stay disabled by default.
        for default in [
            None,
            Some(""),
            Some("  "),
            Some("\"\""),
            Some("maybe"),
            Some("2"),
        ] {
            assert_eq!(
                decide(default.map(OsStr::new)),
                (false, Why::DefaultOff),
                "default={default:?}"
            );
        }
        // Non-UTF-16 surrogate value stays disabled by default without panicking.
        let bad = OsString::from_wide(&[0x31, 0xD800]);
        assert_eq!(decide(Some(&bad)), (false, Why::DefaultOff));
    }

    #[test]
    fn driver_cache_paths() {
        for yes in [
            r"\Device\HarddiskVolume3\Users\me\AppData\Local\NVIDIA\DXCache\8a1b_0.nvph",
            r"\Device\HarddiskVolume3\Users\me\AppData\Local\NVIDIA\DXCache\8a1b_0.toc",
            r"\device\harddiskvolume1\users\a b\appdata\local\nvidia\dxcache\x.bin",
            r"\Device\HarddiskVolume3\Users\me\AppData\Local\NVIDIA\DXCache\sub\x.nvph",
            r"C:/Users/me/AppData/Local/NVIDIA/DXCache/x.nvph",
            r"\Device\HarddiskVolume2\ProgramData\NVIDIA Corporation\NV_Cache\x.bin",
        ] {
            assert!(is_driver_cache_path(&wide(yes)), "expected match for {yes}");
        }
        for no in [
            "",
            r"\Device\HarddiskVolume3\Users\me\AppData\Local\NVIDIA\DXCache",
            r"\Device\HarddiskVolume3\Users\me\AppData\Local\NVIDIA\DXCache\",
            r"\Device\HarddiskVolume2\ProgramData\NVIDIA Corporation\NV_Cache",
            r"\Device\HarddiskVolume2\ProgramData\NVIDIA Corporation\NV_Cache\",
            r"\Device\HarddiskVolume3\Users\me\AppData\Local\NVIDIA\GLCache\x.bin",
            r"\Device\HarddiskVolume3\Users\me\AppData\Local\AMD\DxCache\x.bin",
            r"\Device\HarddiskVolume3\Users\me\AppData\Local\Intel\ShaderCache\x.bin",
            r"\Device\HarddiskVolume3\Windows\System32\nvidia\nvgpucomp64.dll",
            r"\Device\HarddiskVolume3\Games\NVIDIADXCache\x.nvph",
        ] {
            assert!(!is_driver_cache_path(&wide(no)), "expected no match for {no}");
        }
        // Invalid UTF-16 code units never panic and do not spuriously match.
        let mut odd = wide(r"\Device\X\NVIDIA\DXCache\entry.nvph");
        odd.insert(3, 0xD800);
        assert!(is_driver_cache_path(&odd));
        let mut odd_non_match = wide(r"\Device\X\Other\entry.nvph");
        odd_non_match.insert(3, 0xD800);
        assert!(!is_driver_cache_path(&odd_non_match));
    }

    #[test]
    fn clean_committed_view_filtering() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_FREE, MEM_IMAGE, MEM_MAPPED, MEM_PRIVATE, MEM_RESERVE,
            PAGE_EXECUTE, PAGE_EXECUTE_READ, PAGE_EXECUTE_READWRITE, PAGE_EXECUTE_WRITECOPY,
            PAGE_GUARD, PAGE_NOACCESS, PAGE_NOCACHE, PAGE_READONLY, PAGE_READWRITE,
            PAGE_WRITECOMBINE, PAGE_WRITECOPY,
        };

        // Positive controls: committed clean mapped file views.
        assert!(is_clean_committed_view(MEM_COMMIT, MEM_MAPPED, PAGE_READONLY));
        assert!(is_clean_committed_view(MEM_COMMIT, MEM_MAPPED, PAGE_READWRITE));

        // Non-mapped regions (private heap/title RAM and loaded images) are excluded.
        assert!(!is_clean_committed_view(MEM_COMMIT, MEM_PRIVATE, PAGE_READONLY));
        assert!(!is_clean_committed_view(MEM_COMMIT, MEM_PRIVATE, PAGE_READWRITE));
        assert!(!is_clean_committed_view(MEM_COMMIT, MEM_IMAGE, PAGE_READONLY));

        // Non-committed states are excluded.
        assert!(!is_clean_committed_view(MEM_RESERVE, MEM_MAPPED, PAGE_READONLY));
        assert!(!is_clean_committed_view(MEM_FREE, MEM_MAPPED, PAGE_READONLY));

        // Inaccessible, guard, copy-on-write, executable, and uncached/WC protections are excluded.
        for bad_protect in [
            0,
            PAGE_NOACCESS,
            PAGE_GUARD,
            PAGE_READONLY | PAGE_GUARD,
            PAGE_READWRITE | PAGE_GUARD,
            PAGE_WRITECOPY,
            PAGE_EXECUTE,
            PAGE_EXECUTE_READ,
            PAGE_EXECUTE_READWRITE,
            PAGE_EXECUTE_WRITECOPY,
            PAGE_READONLY | PAGE_NOCACHE,
            PAGE_READWRITE | PAGE_WRITECOMBINE,
        ] {
            assert!(
                !is_clean_committed_view(MEM_COMMIT, MEM_MAPPED, bad_protect),
                "protect={bad_protect:#x} must be rejected"
            );
        }
    }

    #[test]
    fn slice_pacing_splits_at_64_mib_and_handles_edge_cases() {
        let base = 0x1_0000_0000usize;
        let view_len = 2 * PIECE + (22 << 20); // 150 MiB -> 64 + 64 + 22 MiB
        let mut unlocked = Vec::new();
        let mut pauses = 0usize;
        let mut call_index = 0usize;

        let trimmed = trim_with(
            &[
                (base, 0),                    // zero-size: skipped
                (usize::MAX - 16, PAGE),      // address overflow: skipped
                (base, view_len),             // 150 MiB view
            ],
            PIECE,
            |_at, len| {
                // Before/after pairs: pretend every page starts resident and leaves after unlock.
                let is_before = call_index.is_multiple_of(2);
                call_index += 1;
                ResidentSummary {
                    resident_pages: if is_before { len / PAGE } else { 0 },
                    any_locked: false,
                }
            },
            |at, len| unlocked.push((at, len)),
            || {
                pauses += 1;
                true
            },
        );

        assert_eq!(
            unlocked,
            vec![
                (base, PIECE),
                (base + PIECE, PIECE),
                (base + 2 * PIECE, 22 << 20),
            ]
        );
        assert_eq!(pauses, 3);
        assert_eq!(trimmed, view_len as u64);
    }

    #[test]
    fn trim_does_not_count_pages_that_stay_resident() {
        let mut unlocked = Vec::new();
        let trimmed = trim_with(
            &[(PAGE, PAGE)],
            PIECE,
            |_, _| ResidentSummary {
                resident_pages: 1,
                any_locked: false,
            },
            |at, len| unlocked.push((at, len)),
            || true,
        );
        assert_eq!(unlocked, [(PAGE, PAGE)]);
        assert_eq!(trimmed, 0);
    }

    #[test]
    fn slice_pacing_skips_non_resident_locked_and_stops_on_shutdown() {
        let base = 0x2_0000_0000usize;
        let views = [
            (base, PIECE),                  // slice 0: 0 resident -> skip
            (base + PIECE, PIECE),          // slice 1: locked -> skip
            (base + 2 * PIECE, PIECE),      // slice 2: resident -> unlock, pause returns false
            (base + 3 * PIECE, PIECE),      // slice 3: must not run after stop
        ];
        let mut unlocked = Vec::new();
        let mut pauses = 0usize;
        let slice2_unlocked = std::cell::Cell::new(false);

        let trimmed = trim_with(
            &views,
            PIECE,
            |at, _len| {
                if at == base {
                    ResidentSummary { resident_pages: 0, any_locked: false }
                } else if at == base + PIECE {
                    ResidentSummary { resident_pages: 4, any_locked: true }
                } else if at == base + 2 * PIECE {
                    ResidentSummary {
                        resident_pages: if slice2_unlocked.get() { 0 } else { 10 },
                        any_locked: false,
                    }
                } else {
                    panic!("slice after shutdown stop must not be queried: {at:#x}");
                }
            },
            |at, len| {
                unlocked.push((at, len));
                if at == base + 2 * PIECE {
                    slice2_unlocked.set(true);
                }
            },
            || {
                pauses += 1;
                false // simulate shutdown signal
            },
        );

        assert_eq!(unlocked, vec![(base + 2 * PIECE, PIECE)]);
        assert_eq!(pauses, 1);
        assert_eq!(trimmed, (10 * PAGE) as u64);
    }

    #[test]
    fn walks_every_minute_and_after_quiet_bursts() {
        // Idle cadence: once per minute.
        assert_eq!(wait_ms(1_000, 0, None), Some(PERIOD_MS - 1_000));
        assert_eq!(wait_ms(PERIOD_MS, 0, None), None);
        // Pipeline burst: 150 ms after the last creation...
        assert_eq!(wait_ms(20_000, 0, Some(20_000)), Some(QUIET_MS));
        assert_eq!(wait_ms(20_150, 0, Some(20_000)), None);
        // ...but never sooner than GAP_MS (5 s) after the previous pass.
        assert_eq!(wait_ms(10_100, 10_000, Some(10_050)), Some(GAP_MS - 100));
        assert_eq!(wait_ms(15_000, 10_000, Some(10_050)), None);
        // A continuous burst still honors the 60 s upper bound.
        assert_eq!(wait_ms(PERIOD_MS - 10, 0, Some(PERIOD_MS - 20)), Some(10));
        // Near u64::MAX: saturates without overflowing.
        assert_eq!(wait_ms(u64::MAX, u64::MAX - 5, Some(u64::MAX - 1)), None);
    }

    #[test]
    fn worker_shutdown_on_drop_exits_cleanly() {
        let passes = Arc::new(AtomicUsize::new(0));
        let passes_worker = Arc::clone(&passes);
        let worker = Worker::spawn_with(
            "larp-driver-cache-trim-test",
            || 0,
            || (),
            move |(), _shared, _burst| {
                passes_worker.fetch_add(1, Ordering::Relaxed);
            },
        )
        .expect("spawn test worker");
        // Drop must wake the sleeping worker from its 60 s wait and join immediately.
        let (tx, rx) = std::sync::mpsc::channel();
        let joiner = std::thread::spawn(move || {
            drop(worker);
            let _ = tx.send(());
        });
        rx.recv_timeout(Duration::from_secs(5))
            .expect("worker failed to exit promptly on drop");
        joiner.join().expect("joiner thread panicked");
        assert_eq!(passes.load(Ordering::Relaxed), 0);
    }

    /// Maps a real file under `...\NVIDIA\DXCache\` spanning two 64 MiB slices,
    /// plus a decoy mapped file outside `DXCache` and a private buffer, verifies
    /// `views()` selects only the `DXCache` view and `trim()` attempts to trim it.
    /// On native Windows all its resident pages must leave the working set.
    #[test]
    fn finds_and_trims_a_mapped_cache_file() {
        use std::os::windows::io::AsRawHandle;
        use windows_sys::Win32::Foundation::{CloseHandle, HANDLE};
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, FILE_MAP_READ, MEMORY_MAPPED_VIEW_ADDRESS, MapViewOfFile,
            PAGE_READONLY, UnmapViewOfFile,
        };

        struct MappedView {
            _file: std::fs::File,
            mapping: HANDLE,
            base: *mut std::ffi::c_void,
            len: usize,
        }

        impl MappedView {
            fn open(path: &std::path::Path, len: usize, fill: u8) -> Self {
                std::fs::write(path, vec![fill; len]).expect("write mapped test file");
                let file = std::fs::File::open(path).expect("open mapped test file");
                // SAFETY: `file` is open and valid for the duration of `CreateFileMappingW`.
                let mapping = unsafe {
                    CreateFileMappingW(
                        file.as_raw_handle() as HANDLE,
                        std::ptr::null(),
                        PAGE_READONLY,
                        0,
                        0,
                        std::ptr::null(),
                    )
                };
                assert!(!mapping.is_null(), "CreateFileMappingW failed");
                // SAFETY: `mapping` is a valid read-only file mapping handle.
                let view = unsafe { MapViewOfFile(mapping, FILE_MAP_READ, 0, 0, 0) };
                if view.Value.is_null() {
                    // SAFETY: `mapping` was just created and is non-null.
                    unsafe { CloseHandle(mapping) };
                    panic!("MapViewOfFile failed");
                }
                Self {
                    _file: file,
                    mapping,
                    base: view.Value,
                    len,
                }
            }

            fn touch_all_pages(&self) -> u64 {
                let at = self.base as usize;
                let mut sum = 0u64;
                for off in (0..self.len).step_by(PAGE) {
                    // SAFETY: `at + off` lies within the read-only mapped view `[at, at + len)`.
                    sum += u64::from(unsafe { std::ptr::read_volatile((at + off) as *const u8) });
                }
                sum
            }
        }

        impl Drop for MappedView {
            fn drop(&mut self) {
                // SAFETY: `self.base` and `self.mapping` are owned live handles created in `open`.
                unsafe {
                    UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS { Value: self.base });
                    CloseHandle(self.mapping);
                }
            }
        }

        struct TempRoot(std::path::PathBuf);
        impl Drop for TempRoot {
            fn drop(&mut self) {
                let _ = std::fs::remove_dir_all(&self.0);
            }
        }

        let root = TempRoot(std::env::temp_dir().join(format!(
            "larp-drivercache-test-{}",
            std::process::id()
        )));
        let cache_dir = root.0.join("NVIDIA").join("DXCache");
        let decoy_dir = root.0.join("NVIDIA").join("GLCache");
        std::fs::create_dir_all(&cache_dir).expect("create cache dir");
        std::fs::create_dir_all(&decoy_dir).expect("create decoy dir");

        let cache_len = 3 * PIECE / 2; // 96 MiB: exercises 64 MiB + 32 MiB pacing
        let decoy_len = 64 * PAGE;
        let cache_view = MappedView::open(&cache_dir.join("test.nvph"), cache_len, 7);
        let decoy_view = MappedView::open(&decoy_dir.join("decoy.bin"), decoy_len, 3);
        let private_decoy = vec![9u8; 64 * PAGE];

        assert_eq!(cache_view.touch_all_pages(), 7 * (cache_len / PAGE) as u64);
        assert_eq!(decoy_view.touch_all_pages(), 3 * (decoy_len / PAGE) as u64);
        let private_addr = private_decoy.as_ptr() as usize;

        let found = views();
        let cache_at = cache_view.base as usize;
        let decoy_at = decoy_view.base as usize;
        let mine: Vec<(usize, usize)> = found
            .iter()
            .copied()
            .filter(|&(b, _)| b >= cache_at && b < cache_at + cache_len)
            .collect();
        assert!(!mine.is_empty(), "DXCache view not found in {found:x?}");
        assert!(
            !found.iter().any(|&(b, _)| b >= decoy_at && b < decoy_at + decoy_len),
            "non-DXCache mapped decoy must not be matched"
        );
        assert!(
            !found
                .iter()
                .any(|&(b, s)| private_addr >= b && private_addr < b.saturating_add(s)),
            "private heap memory must not be matched"
        );

        let mut pages = Vec::new();
        let before = resident_summary(cache_at, cache_len, &mut pages);
        assert!(before.resident_pages > 0, "expected resident pages before trim");
        assert!(!before.any_locked, "mapped test pages should not be locked");

        let mut attempted = false;
        let trimmed = trim(&mine, &mut pages, || {
            attempted = true;
            true
        });
        assert!(attempted, "expected a trim attempt on the resident cache view");
        // Wine implements VirtualUnlock with munlock, which need not evict
        // already unlocked pages. Only native Windows promises that eviction.
        if !crate::host::on_wine() {
            assert!(trimmed > 0, "expected non-zero trimmed bytes");
            let after = resident_summary(cache_at, cache_len, &mut pages);
            assert_eq!(after.resident_pages, 0, "expected 0 resident pages after trim");
        }
        assert_eq!(cache_view.touch_all_pages(), 7 * (cache_len / PAGE) as u64);

        // Decoy mapped view and private buffer remain untouched and readable.
        assert_eq!(private_decoy[0], 9);
        assert_eq!(decoy_view.touch_all_pages(), 3 * (decoy_len / PAGE) as u64);
    }
}
