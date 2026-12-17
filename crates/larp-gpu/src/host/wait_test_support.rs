use std::sync::mpsc::{Sender, channel};
use std::time::Duration;

use super::*;

pub(crate) struct QueueGate(ID3D12Fence, Sender<()>);

impl QueueGate {
    pub(crate) fn new(host: &Host, queue: usize, timeout: Duration) -> Self {
        let fence: ID3D12Fence =
            unsafe { host.device.CreateFence(0, D3D12_FENCE_FLAG_NONE) }.unwrap();
        unsafe { host.queues[queue].Wait(&fence, 1) }.unwrap();
        let (cancel, stopped) = channel();
        let watchdog_fence = fence.clone();
        // Keep a synchronous submission from hanging the suite if it
        // incorrectly waits for this queue before the test can resume it.
        std::thread::spawn(move || {
            if stopped.recv_timeout(timeout).is_err() {
                let _ = unsafe { watchdog_fence.Signal(1) };
            }
        });
        Self(fence, cancel)
    }

    pub(crate) fn is_closed(&self) -> bool {
        unsafe { self.0.GetCompletedValue() == 0 }
    }
}

impl Drop for QueueGate {
    fn drop(&mut self) {
        let result = unsafe { self.0.Signal(1) };
        let _ = self.1.send(());
        if !std::thread::panicking() {
            result.expect("release the host queue gate");
        }
    }
}

#[derive(Debug)]
pub(crate) struct QueueState {
    pub signalled: u64,
    pub completed: u64,
    pub waited_for_other: u64,
}

pub(crate) fn queue_state(host: &Host, queue: usize) -> QueueState {
    QueueState {
        signalled: host.signalled[queue].load(Ordering::Acquire),
        completed: unsafe { host.fences[queue].GetCompletedValue() },
        waited_for_other: host.waited.lock().unwrap_or_else(|e| e.into_inner())[queue],
    }
}

pub(crate) fn adapter_name(host: &Host) -> String {
    let adapter = host
        .adapter
        .as_ref()
        .expect("identify the test's D3D12 adapter");
    let description = unsafe { adapter.GetDesc1() }.expect("describe the test's D3D12 adapter");
    String::from_utf16_lossy(&description.Description)
        .trim_end_matches('\0')
        .to_owned()
}

/// Serializes tests that observe or mutate the process-global relay line
/// (`super::LINE`), including mock submissions in `host::safe_stamp_tests`
/// and queue/fence wait tests in `list::wait_tests` whose `queue::signal` /
/// `release_held` paths route through `host::late_signal`.
///
/// Lock order: acquire `host::test_retirement_lock()` (`StateGuard`) or
/// `queue::TEST_LOCK` (`QUEUE_TESTS`) before `line_test_lock()`. Never
/// acquire another test lock while holding `line_test_lock()`.
static LINE_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// Acquires the process-wide relay-line test lock, recovering from poison.
///
/// Callers that also hold `host::test_retirement_lock()` (`StateGuard`) or
/// `queue::TEST_LOCK` must acquire those before calling this function.
pub(crate) fn line_test_lock() -> std::sync::MutexGuard<'static, ()> {
    LINE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

/// Non-blocking check for tests verifying mutual exclusion on `LINE_TEST_LOCK`.
pub(crate) fn try_line_test_lock()
-> std::sync::TryLockResult<std::sync::MutexGuard<'static, ()>> {
    LINE_TEST_LOCK.try_lock()
}
