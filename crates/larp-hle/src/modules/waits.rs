//! The title's `Sleep`, passed to the host with the call's place in the
//! title noted for the frame's waits (`larp_gpu::framewaits`): its
//! polls sleep where its render thread ends a frame and where one of its
//! pools has run out, and only the place tells those apart.
//!
//! The optional `LARP_WAIT_SPIN_US` setting lets all title-imported non-alertable single-object waits poll briefly
//! before blocking; it has no caller-RVA filter. It is off by default; see the FAQ before enabling it.
#![allow(non_snake_case)]

use std::hint::spin_loop;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU32, Ordering};
use std::time::{Duration, Instant};

use windows_sys::Win32::Foundation::{HANDLE, WAIT_TIMEOUT};
use windows_sys::Win32::System::Threading::{
    WaitForSingleObject as host_wait_for_single_object,
    WaitForSingleObjectEx as host_wait_for_single_object_ex,
};

use larp_core::config::parse_saturating_u128;

use crate::{HleModule, hle_export, runtime};

const PACER_SAMPLE_AT: u32 = 100;
const PACER_PROMOTE_AT: u32 = 600;
const PACER_MAX_BUSY_PERCENT: u64 = 30;
const MAX_PACER_THREADS: u32 = 3;

thread_local! {
    /// This thread's `1..=2 ms` sleep count, CPU time snapshot, and timestamp
    /// recorded at sleep [`PACER_SAMPLE_AT`].
    static SHORT: std::cell::Cell<(u32, u64, Option<Instant>)> =
        const { std::cell::Cell::new((0, 0, None)) };
}

/// Lifetime count of short-sleep audio pacer threads promoted to `"Pro Audio"`
/// (capped at [`MAX_PACER_THREADS`] per process).
static PACERS: AtomicU32 = AtomicU32::new(0);

/// Atomically claims one pacer promotion slot without exceeding `limit`.
fn try_claim_pacer_slot(counter: &AtomicU32, limit: u32) -> bool {
    counter
        .fetch_update(Ordering::AcqRel, Ordering::Acquire, |n| (n < limit).then_some(n + 1))
        .is_ok()
}

/// Computes `(cpu_delta * 100) / wall` in 100 ns units using `u128` to prevent
/// multiplication overflow, returning `None` when elapsed wall time is zero.
fn pacer_busy_percent(cpu_delta_100ns: u64, wall_100ns: u64) -> Option<u64> {
    if wall_100ns == 0 {
        return None;
    }
    let pct = (u128::from(cpu_delta_100ns) * 100) / u128::from(wall_100ns);
    Some(u64::try_from(pct).unwrap_or(u64::MAX))
}

/// Calling thread's kernel + user processor time in 100 ns units (`None` on OS error).
#[cfg(windows)]
fn thread_cpu() -> Option<u64> {
    use windows_sys::Win32::Foundation::FILETIME;
    use windows_sys::Win32::System::Threading::{GetCurrentThread, GetThreadTimes};
    let zero = FILETIME { dwLowDateTime: 0, dwHighDateTime: 0 };
    let (mut made, mut ended, mut kernel, mut user) = (zero, zero, zero, zero);
    // SAFETY: `GetCurrentThread()` is valid on the calling thread and points to initialized outputs.
    if unsafe { GetThreadTimes(GetCurrentThread(), &mut made, &mut ended, &mut kernel, &mut user) } == 0 {
        return None;
    }
    let ticks = |t: FILETIME| (u64::from(t.dwHighDateTime) << 32) | u64::from(t.dwLowDateTime);
    Some(ticks(kernel).saturating_add(ticks(user)))
}

#[cfg(not(windows))]
fn thread_cpu() -> Option<u64> {
    None
}

/// Detects low-CPU audio timer threads that repeatedly sleep `1..=2 ms` and
/// promotes up to [`MAX_PACER_THREADS`] into `"Pro Audio"` MMCSS (`LARP_SOUND_THREADS=0` disables).
fn pacer() {
    let (n, cpu, at) = SHORT.get();
    if n >= PACER_PROMOTE_AT {
        return;
    }
    let n = n + 1;
    if n == PACER_SAMPLE_AT {
        if let Some(cpu_start) = thread_cpu() {
            SHORT.set((n, cpu_start, Some(Instant::now())));
        } else {
            SHORT.set((PACER_PROMOTE_AT, 0, None));
        }
        return;
    }
    if n < PACER_PROMOTE_AT {
        SHORT.set((n, cpu, at));
        return;
    }
    SHORT.set((PACER_PROMOTE_AT, 0, None));
    if !super::audio::sound_threads() {
        return;
    }
    let (Some(at), Some(cpu_now)) = (at, thread_cpu()) else {
        return;
    };
    let wall_100ns = u64::try_from(at.elapsed().as_nanos() / 100).unwrap_or(u64::MAX);
    let Some(busy) = pacer_busy_percent(cpu_now.saturating_sub(cpu), wall_100ns) else {
        return;
    };
    let mut class = false;
    if busy < PACER_MAX_BUSY_PERCENT && try_claim_pacer_slot(&PACERS, MAX_PACER_THREADS) {
        if super::audio::register_sound_thread() {
            class = true;
        } else {
            PACERS.fetch_sub(1, Ordering::AcqRel);
        }
    }
    #[cfg(windows)]
    // SAFETY: queries the calling thread's OS id.
    let thread = unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() };
    #[cfg(not(windows))]
    let thread = 0u32;
    tracing::info!(
        thread,
        busy_percent = busy,
        class,
        "a thread of the title sleeps 1 and 2 ms over and over (sound class if `class`)"
    );
}

/// `Sleep(ms)`: the return address is the place, and it is on the stack
/// only here, before any frame of ours.
#[unsafe(naked)]
extern "system" fn Sleep(_ms: u32) {
    core::arch::naked_asm!("mov rdx, [rsp]", "jmp {from}", from = sym sleep_from)
}

/// `Sleep(ms)` called from `caller`.
extern "system" fn sleep_from(ms: u32, caller: usize) {
    // An offset past the image's end is a caller above the title, and
    // reads as one.
    let place = runtime::main_image()
        .and_then(|base| caller.checked_sub(base))
        .unwrap_or(0);
    if (1..=2).contains(&ms) && super::audio::sound_threads() {
        pacer();
    }
    // SAFETY: plain wait.
    larp_gpu::framewaits::title_sleep(place, ms, || unsafe {
        windows_sys::Win32::System::Threading::Sleep(ms)
    });
}

/// Maximum spin window accepted from the environment. Longer windows
/// have already shown diminishing returns and can steal time from workers.
const MAX_WAIT_SPIN_US: u32 = 200;

/// Poll cadence while the title's wait is in its short spin window.
const WAIT_POLL_INTERVAL: Duration = Duration::from_micros(1);

/// Parse the opt-in spin window, keeping malformed values and unset values off.
/// Parsed saturating (see [`larp_core::config::parse_saturating_u128`]) so a
/// value past `u32::MAX` -- or past `u128::MAX` -- clamps to the cap like
/// any other too-large value, instead of failing to parse and reading as
/// off. The cap is applied before narrowing to `u32`.
fn parse_wait_spin_us(raw: Option<&str>) -> u32 {
    let parsed = raw.and_then(parse_saturating_u128).unwrap_or(0);
    parsed.min(u128::from(MAX_WAIT_SPIN_US)) as u32
}

/// The spin window is fixed at module initialization, before title imports are resolved.
fn wait_spin_us() -> u32 {
    static SPIN_US: OnceLock<u32> = OnceLock::new();
    *SPIN_US.get_or_init(|| {
        let raw = std::env::var("LARP_WAIT_SPIN_US").ok();
        let requested = raw.as_deref().and_then(parse_saturating_u128);
        let spin_us = parse_wait_spin_us(raw.as_deref());

        if let Some(requested) = requested {
            if requested > u128::from(MAX_WAIT_SPIN_US) {
                tracing::warn!(
                    requested_us = requested.min(u128::from(u64::MAX)) as u64,
                    max_us = MAX_WAIT_SPIN_US,
                    "LARP_WAIT_SPIN_US was clamped"
                );
            }
        } else if raw.is_some() {
            tracing::warn!("invalid LARP_WAIT_SPIN_US; wait polling remains disabled");
        }

        if spin_us != 0 {
            tracing::info!(
                spin_us,
                "opt-in title wait polling enabled (non-alertable single-object waits)"
            );
        }
        spin_us
    })
}

/// Poll a waitable object briefly before making the requested blocking wait.
///
/// A zero-timeout wait is not a peek: if the object is signaled, the call
/// performs the normal acquisition/auto-reset and that result belongs to
/// the caller. Only WAIT_TIMEOUT is safe to retry. If the object is signaled
/// after the last poll, it remains signaled for the final blocking wait.
///
/// A finite timeout can be extended by the spin window plus one in-flight poll;
/// INFINITE remains infinite because internal WAIT_TIMEOUT results are never returned.
#[inline]
fn wait_with_spin(timeout_ms: u32, spin_us: u32, mut wait: impl FnMut(u32) -> u32) -> u32 {
    if timeout_ms == 0 || spin_us == 0 {
        return wait(timeout_ms);
    }

    let deadline = Instant::now() + Duration::from_micros(u64::from(spin_us));
    let mut first_poll = true;
    loop {
        if !first_poll && Instant::now() >= deadline {
            break;
        }
        first_poll = false;

        let result = wait(0);
        if result != WAIT_TIMEOUT {
            return result;
        }

        let now = Instant::now();
        if now >= deadline {
            break;
        }

        let next_poll = now + WAIT_POLL_INTERVAL;
        while {
            let now = Instant::now();
            now < next_poll && now < deadline
        } {
            spin_loop();
        }
    }

    wait(timeout_ms)
}

/// Alertable waits are passed straight through so APC delivery remains exactly
/// the host API's responsibility.
#[inline]
fn wait_ex_with_spin(
    timeout_ms: u32,
    spin_us: u32,
    alertable: i32,
    mut wait: impl FnMut(u32, i32) -> u32,
) -> u32 {
    if alertable != 0 {
        return wait(timeout_ms, alertable);
    }

    wait_with_spin(timeout_ms, spin_us, |timeout| wait(timeout, alertable))
}

/// The title's WaitForSingleObject, with the optional poll-before-block path.
extern "system" fn WaitForSingleObject(handle: HANDLE, timeout_ms: u32) -> u32 {
    wait_with_spin(timeout_ms, wait_spin_us(), |timeout| unsafe {
        host_wait_for_single_object(handle, timeout)
    })
}

/// The title's WaitForSingleObjectEx; alertable waits are never polled.
extern "system" fn WaitForSingleObjectEx(handle: HANDLE, timeout_ms: u32, alertable: i32) -> u32 {
    wait_ex_with_spin(
        timeout_ms,
        wait_spin_us(),
        alertable,
        |timeout, alertable| unsafe { host_wait_for_single_object_ex(handle, timeout, alertable) },
    )
}

pub(crate) fn module() -> HleModule {
    let mut exports = vec![hle_export!(Sleep)];
    // Do not install wait hooks at all unless explicitly enabled. The default
    // path therefore adds no per-wait branch or atomic read.
    if wait_spin_us() != 0 {
        exports.push(hle_export!(WaitForSingleObject));
        exports.push(hle_export!(WaitForSingleObjectEx));
    }

    HleModule {
        name: "waits",
        dlls: &["kernel32.dll", "kernelbase.dll", "api-ms-win-core-synch-*"],
        exports,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use windows_sys::Win32::Foundation::{CloseHandle, WAIT_OBJECT_0, WAIT_TIMEOUT};
    use windows_sys::Win32::System::Threading::{
        CreateEventW, CreateMutexW, ReleaseMutex, SetEvent,
    };

    #[test]
    fn spin_setting_is_off_by_default_and_bounded() {
        assert_eq!(parse_wait_spin_us(None), 0);
        assert_eq!(parse_wait_spin_us(Some("0")), 0);
        assert_eq!(parse_wait_spin_us(Some(" 50 ")), 50);
        assert_eq!(parse_wait_spin_us(Some("200")), 200);
        assert_eq!(parse_wait_spin_us(Some("201")), MAX_WAIT_SPIN_US);
        assert_eq!(parse_wait_spin_us(Some("4294967295")), MAX_WAIT_SPIN_US);
        // Past `u32::MAX`: clamps like the valid huge value above, not off.
        assert_eq!(parse_wait_spin_us(Some("4294967296")), MAX_WAIT_SPIN_US);
        // Past `u64::MAX`: still a positive overflow, so it saturates and
        // clamps to the cap instead of reading as off (`u64::MAX + 1`).
        assert_eq!(parse_wait_spin_us(Some("18446744073709551615")), MAX_WAIT_SPIN_US);
        assert_eq!(parse_wait_spin_us(Some("18446744073709551616")), MAX_WAIT_SPIN_US);
        assert_eq!(parse_wait_spin_us(Some("99999999999999999999999999")), MAX_WAIT_SPIN_US);
        assert_eq!(parse_wait_spin_us(Some("not-a-number")), 0);
        assert_eq!(parse_wait_spin_us(Some("-1")), 0);
    }

    #[test]
    fn signaled_poll_result_is_returned_without_a_second_wait() {
        let mut calls = Vec::new();
        let result = wait_with_spin(100, 50, |timeout| {
            calls.push(timeout);
            WAIT_OBJECT_0
        });

        assert_eq!(result, WAIT_OBJECT_0);
        assert_eq!(calls, [0]);
    }

    #[test]
    fn zero_timeout_is_not_extended_by_the_spin_window() {
        let mut calls = Vec::new();
        let result = wait_with_spin(0, 50, |timeout| {
            calls.push(timeout);
            WAIT_TIMEOUT
        });

        assert_eq!(result, WAIT_TIMEOUT);
        assert_eq!(calls, [0]);
    }

    #[test]
    fn disabled_spin_uses_the_original_timeout_once() {
        let mut calls = Vec::new();
        let result = wait_with_spin(17, 0, |timeout| {
            calls.push(timeout);
            WAIT_TIMEOUT
        });

        assert_eq!(result, WAIT_TIMEOUT);
        assert_eq!(calls, [17]);
    }

    #[test]
    fn final_wait_keeps_the_callers_original_timeout() {
        for original_timeout in [17, u32::MAX] {
            let mut calls = Vec::new();
            let result = wait_with_spin(original_timeout, 1, |timeout| {
                calls.push(timeout);
                if timeout == 0 {
                    WAIT_TIMEOUT
                } else {
                    WAIT_OBJECT_0
                }
            });

            assert_eq!(result, WAIT_OBJECT_0);
            assert_eq!(calls.first(), Some(&0));
            assert_eq!(calls.last(), Some(&original_timeout));
        }
    }

    #[test]
    fn non_timeout_statuses_are_returned_without_retrying() {
        for status in [0x80, u32::MAX] {
            let mut calls = 0;
            let result = wait_with_spin(17, 50, |_| {
                calls += 1;
                status
            });

            assert_eq!(result, status);
            assert_eq!(calls, 1);
        }
    }

    #[test]
    fn alertable_waits_bypass_polling() {
        let mut calls = Vec::new();
        let result = wait_ex_with_spin(17, 50, 1, |timeout, alertable| {
            calls.push((timeout, alertable));
            WAIT_TIMEOUT
        });

        assert_eq!(result, WAIT_TIMEOUT);
        assert_eq!(calls, [(17, 1)]);
    }

    #[test]
    fn auto_reset_event_poll_consumes_the_signal_exactly_once() {
        // SAFETY: create and close an event owned by this test.
        let event = unsafe { CreateEventW(std::ptr::null(), 0, 0, std::ptr::null()) };
        assert!(!event.is_null());
        // SAFETY: event is valid and owned by this test.
        assert_ne!(unsafe { SetEvent(event) }, 0);

        let result = wait_ex_with_spin(u32::MAX, 50, 0, |timeout, alertable| unsafe {
            host_wait_for_single_object_ex(event, timeout, alertable)
        });
        assert_eq!(result, WAIT_OBJECT_0);

        // The successful poll was the caller's wait and consumed the auto-reset
        // signal; it must not be consumed a second time.
        // SAFETY: event remains valid until CloseHandle below.
        assert_eq!(
            unsafe { host_wait_for_single_object(event, 0) },
            WAIT_TIMEOUT
        );
        // SAFETY: close the handle created above.
        assert_ne!(unsafe { CloseHandle(event) }, 0);
    }

    #[test]
    fn abandoned_mutex_result_is_returned_and_ownership_is_granted_once() {
        // SAFETY: create and close a mutex owned by this test.
        let mutex = unsafe { CreateMutexW(std::ptr::null(), 0, std::ptr::null()) };
        assert!(!mutex.is_null());

        let mutex_handle = mutex as usize;
        let owner = std::thread::spawn(move || {
            // SAFETY: the parent keeps the mutex handle open until this thread joins.
            assert_eq!(
                unsafe { host_wait_for_single_object(mutex_handle as HANDLE, u32::MAX) },
                WAIT_OBJECT_0
            );
            // Exiting while owning the mutex deliberately makes it abandoned.
        });
        owner.join().expect("mutex owner thread");

        let mut calls = Vec::new();
        let result = wait_ex_with_spin(1_000, 50, 0, |timeout, alertable| {
            calls.push(timeout);
            // SAFETY: the mutex remains valid and is not owned by another thread.
            unsafe { host_wait_for_single_object_ex(mutex, timeout, alertable) }
        });

        assert_eq!(result, 0x80); // WAIT_ABANDONED_0
        assert_eq!(calls, [0]);
        // SAFETY: WAIT_ABANDONED granted ownership to this thread.
        assert_ne!(unsafe { ReleaseMutex(mutex) }, 0);
        // SAFETY: close the mutex created above.
        assert_ne!(unsafe { CloseHandle(mutex) }, 0);
    }

    #[test]
    fn signal_after_the_spin_window_is_seen_by_the_final_wait() {
        // SAFETY: create an event shared with the signaling test thread.
        let event = unsafe { CreateEventW(std::ptr::null(), 0, 0, std::ptr::null()) };
        assert!(!event.is_null());

        let signal_handle = event as usize;
        let signaler = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(5));
            // SAFETY: the parent keeps the event alive until this thread joins.
            assert_ne!(unsafe { SetEvent(signal_handle as HANDLE) }, 0);
        });

        let result = wait_ex_with_spin(60_000, 50, 0, |timeout, alertable| unsafe {
            host_wait_for_single_object_ex(event, timeout, alertable)
        });
        assert_eq!(result, WAIT_OBJECT_0);
        signaler.join().expect("event signaler thread");

        // SAFETY: close the handle created above after the signaler has joined.
        assert_ne!(unsafe { CloseHandle(event) }, 0);
    }

    #[test]
    fn pacer_busy_percent_handles_zero_wall_thresholds_and_large_deltas() {
        assert_eq!(pacer_busy_percent(1_000, 0), None);
        assert_eq!(pacer_busy_percent(0, 1_000), Some(0));
        assert_eq!(pacer_busy_percent(299, 1_000), Some(29));
        assert_eq!(pacer_busy_percent(300, 1_000), Some(30));
        assert_eq!(pacer_busy_percent(u64::MAX / 2, u64::MAX), Some(49));
        assert_eq!(pacer_busy_percent(u64::MAX, 1), Some(u64::MAX));
    }

    #[test]
    fn try_claim_pacer_slot_caps_concurrently_at_limit_and_allows_rollback() {
        let counter = AtomicU32::new(0);
        assert!(try_claim_pacer_slot(&counter, MAX_PACER_THREADS));
        assert!(try_claim_pacer_slot(&counter, MAX_PACER_THREADS));
        assert!(try_claim_pacer_slot(&counter, MAX_PACER_THREADS));
        assert!(!try_claim_pacer_slot(&counter, MAX_PACER_THREADS));
        assert_eq!(counter.load(Ordering::Acquire), MAX_PACER_THREADS);

        counter.fetch_sub(1, Ordering::AcqRel);
        assert!(try_claim_pacer_slot(&counter, MAX_PACER_THREADS));
        assert!(!try_claim_pacer_slot(&counter, MAX_PACER_THREADS));

        let concurrent = std::sync::Arc::new(AtomicU32::new(0));
        let barrier = std::sync::Arc::new(std::sync::Barrier::new(8));
        let mut wins = 0u32;
        let handles: Vec<_> = (0..8)
            .map(|_| {
                let c = std::sync::Arc::clone(&concurrent);
                let b = std::sync::Arc::clone(&barrier);
                std::thread::spawn(move || {
                    b.wait();
                    u32::from(try_claim_pacer_slot(&c, MAX_PACER_THREADS))
                })
            })
            .collect();
        for h in handles {
            wins += h.join().expect("pacer slot claim thread panicked");
        }
        assert_eq!(wins, MAX_PACER_THREADS);
        assert_eq!(concurrent.load(Ordering::Acquire), MAX_PACER_THREADS);
    }
}
