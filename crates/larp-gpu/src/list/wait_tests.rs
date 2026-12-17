use std::mem::transmute;
use std::ptr::null;
use std::sync::atomic::{AtomicU64, Ordering};
use std::thread::sleep;
use std::time::{Duration, Instant};

use windows::Win32::Graphics::Direct3D12::{
    D3D12_COMMAND_LIST_TYPE_COMPUTE, D3D12_COMMAND_LIST_TYPE_DIRECT, D3D12_COMMAND_QUEUE_DESC,
    D3D12_COMPARISON_FUNC_EQUAL,
};

use super::{
    ALLOCATOR_IIDS, LIST_FUNCTIONS, LIST_IIDS, List, NEWER_LIST_FUNCTIONS, Object, PAGEABLE_IIDS,
    S_OK, This, Written, close, create_allocator, defer_write, new_list,
};
use crate::host::wait_test_support::{QueueGate, adapter_name, line_test_lock, queue_state};
use crate::host::{Host, host, late};
use crate::queue::{
    Plane, Releaser, TEST_LOCK as QUEUE_TESTS, release_held, release_held_at_present_with,
};
use crate::queues::{COMPUTE, GRAPHICS, for_kind};

const DIRECT: u32 = D3D12_COMMAND_LIST_TYPE_DIRECT.0 as u32;
const COMPUTE_KIND: u32 = D3D12_COMMAND_LIST_TYPE_COMPUTE.0 as u32;
const EQUAL: u32 = D3D12_COMPARISON_FUNC_EQUAL.0 as u32;
const TIMEOUT: Duration = Duration::from_secs(5);

struct WaitTestGuard {
    // Dropped in field order: release line_test_lock before QUEUE_TESTS.
    _line: std::sync::MutexGuard<'static, ()>,
    _queue: std::sync::MutexGuard<'static, ()>,
}

impl WaitTestGuard {
    fn enter() -> Self {
        // Lock order: QUEUE_TESTS before line_test_lock (see host::wait_test_support).
        let queue = QUEUE_TESTS.lock().unwrap_or_else(|e| e.into_inner());
        let line = line_test_lock();
        Self { _line: line, _queue: queue }
    }
}

struct GuestObject(This);

impl GuestObject {
    fn slot(&self, index: usize) -> *const () {
        // SAFETY: this wrapper owns a live COM object; its vtable pointer is
        // valid, and each caller supplies a slot in the interface table under test.
        unsafe { *(*self.0).table().add(index) }
    }

    fn queue_slot(&self, legacy: usize) -> *const () {
        self.slot(legacy + if crate::device::newer() { 2 } else { 0 })
    }
}

impl Drop for GuestObject {
    fn drop(&mut self) {
        // SAFETY: this wrapper still owns a live COM object; slot 2 is
        // IUnknown::Release in the interface table and has this signature.
        let release: extern "system" fn(This) -> u32 = unsafe { transmute(self.slot(2)) };
        release(self.0);
    }
}

fn queue(kind: u32) -> GuestObject {
    let desc = D3D12_COMMAND_QUEUE_DESC {
        Type: if kind == COMPUTE_KIND {
            D3D12_COMMAND_LIST_TYPE_COMPUTE
        } else {
            D3D12_COMMAND_LIST_TYPE_DIRECT
        },
        ..Default::default()
    };
    let mut result = null();
    assert_eq!(
        crate::queue::create(
            null(),
            (&raw const desc).cast(),
            &PAGEABLE_IIDS[0],
            &mut result,
        ),
        S_OK
    );
    GuestObject(result)
}

fn fence() -> GuestObject {
    let mut result = null();
    assert_eq!(
        crate::fence::create(null(), 0, 0, &crate::fence::FENCE_IIDS[0], &mut result),
        S_OK
    );
    GuestObject(result)
}

fn completed(fence: &GuestObject) -> u64 {
    // SAFETY: `fence` is a live fence object built by this module; slot 8 is
    // GetCompletedValue in the vtable layout under test, and the transmuted
    // signature matches that method.
    let get_completed_value: extern "system" fn(This) -> u64 = unsafe { transmute(fence.slot(8)) };
    get_completed_value(fence.0)
}

fn queue_wait(queue: &GuestObject, fence: &GuestObject, value: u64) {
    // SAFETY: `queue` is a live queue object built by this module; slot 15 is
    // QueueWait in the vtable layout under test, and the transmuted signature
    // matches that method.
    let wait: extern "system" fn(This, This, u64) -> i32 =
        unsafe { transmute(queue.queue_slot(15)) };
    assert_eq!(wait(queue.0, fence.0, value), S_OK);
}

fn queue_signal(queue: &GuestObject, fence: &GuestObject, value: u64) {
    // SAFETY: `queue` is a live queue object built by this module; slot 14 is
    // QueueSignal in the vtable layout under test, and the transmuted
    // signature matches that method.
    let signal: extern "system" fn(This, This, u64) -> i32 =
        unsafe { transmute(queue.queue_slot(14)) };
    assert_eq!(signal(queue.0, fence.0, value), S_OK);
}

fn fence_signal(fence: &GuestObject, value: u64) {
    // SAFETY: `fence` is a live fence object built by this module; slot 10 is
    // Signal in the vtable layout under test, and the transmuted signature
    // matches that method.
    let signal: extern "system" fn(This, u64) -> i32 = unsafe { transmute(fence.slot(10)) };
    assert_eq!(signal(fence.0, value), S_OK);
}

fn present_x(queue: &GuestObject) {
    // SAFETY: `queue` is a live queue object built by this module; slot 30 is
    // PresentX in the vtable layout under test, and the transmuted signature
    // matches that method.
    let present: extern "system" fn(This, u32, *const Plane, *const u8) -> i32 =
        unsafe { transmute(queue.queue_slot(30)) };
    assert_eq!(present(queue.0, 0, null(), null()), S_OK);
}

fn list(kind: u32, newer: bool) -> GuestObject {
    let mut allocator = null();
    assert_eq!(
        create_allocator(null(), kind, &ALLOCATOR_IIDS[0], &mut allocator),
        S_OK
    );
    let allocator = GuestObject(allocator);
    let mut result = null();
    assert_eq!(
        new_list(kind, allocator.0, null(), &LIST_IIDS[0], &mut result),
        S_OK
    );
    // SAFETY: new_list returned a live List owned by this test; it selects
    // the guest interface before the object is shared with any other caller.
    unsafe {
        (*result.cast_mut().cast::<List>()).object = Object::new(if newer {
            &NEWER_LIST_FUNCTIONS
        } else {
            &LIST_FUNCTIONS
        });
    }
    crate::object::add_ref(result);
    assert!(super::host_list(result).is_some());
    GuestObject(result)
}

fn submit(queue: &GuestObject, list: &GuestObject) {
    assert_eq!(close(list.0), S_OK);
    // SAFETY: queue is a live command queue; slot 10 is ExecuteCommandLists
    // in its vtable, and the function signature matches that method.
    let execute: extern "system" fn(This, u32, *const This) = unsafe { transmute(queue.slot(10)) };
    execute(queue.0, 1, &list.0);
}

struct GuestWords {
    word: AtomicU64,
    count: AtomicU64,
}

impl GuestWords {
    const fn new(word: u64) -> Self {
        Self {
            word: AtomicU64::new(word),
            count: AtomicU64::new(0),
        }
    }

    fn address(&self) -> u64 {
        self.word.as_ptr() as u64
    }

    fn count(&self) -> u64 {
        self.count.load(Ordering::Acquire)
    }

    fn increment_after(&'static self, list: &GuestObject) {
        static ONE: u64 = 1;
        defer_write(
            list.0,
            self.count.as_ptr() as u64,
            Written::Add((&raw const ONE) as usize),
            8,
        );
    }
}

fn submit_wait32(
    queue: &GuestObject,
    kind: u32,
    newer: bool,
    words: &'static GuestWords,
    mask: u32,
) {
    let list = list(kind, newer);
    // SAFETY: list() installed the matching legacy/newer guest table; slot 71
    // or 73 is its 32-bit memory-wait method with this signature.
    let wait: extern "system" fn(This, u64, u32, u32, u32, u32) =
        unsafe { transmute(list.slot(if newer { 73 } else { 71 })) };
    wait(list.0, words.address(), EQUAL, 1, mask, 0);
    words.increment_after(&list);
    submit(queue, &list);
}

fn pump() {
    release_held(Releaser::Queue);
}

fn check_runs_once(host: &Host, words: &GuestWords, case: &str) {
    let deadline = Instant::now() + TIMEOUT;
    while words.count() == 0 && Instant::now() < deadline {
        pump();
        sleep(Duration::from_millis(1));
    }
    assert_eq!(words.count(), 1, "{case}");
    let signalled = queue_state(host, GRAPHICS).signalled;
    pump();
    assert_eq!(
        queue_state(host, GRAPHICS).signalled,
        signalled,
        "{case}: repeat poll"
    );
    assert_eq!(words.count(), 1, "{case}: repeat poll");
    println!("{case}: guest counter 1 after the command and after a repeat poll");
}

fn check_held(host: &Host, words: &GuestWords, signalled: u64, case: &str) {
    pump();
    assert_eq!(words.count(), 0, "{case}");
    assert_eq!(
        queue_state(host, GRAPHICS).signalled,
        signalled,
        "{case}: consumer submitted"
    );
    println!("{case}: guest counter 0 after processing ready work");
}

fn check_gpu_producer(host: &Host, consumer: &GuestObject) {
    // The relay can retain these addresses until completion, including
    // when an assertion fails on the test thread.
    static WORDS: GuestWords = GuestWords::new(0x0001_0000);

    let producer = queue(COMPUTE_KIND);
    let producer_list = list(COMPUTE_KIND, false);
    let graphics_before = queue_state(host, GRAPHICS).signalled;
    submit_wait32(consumer, DIRECT, false, &WORDS, 0xffff);
    check_held(
        host,
        &WORDS,
        graphics_before,
        "cross-queue wait before the producer",
    );

    // SAFETY: producer_list is a live command list; slot 69 is the guest
    // Write32 method, whose signature matches this function pointer.
    let write: extern "system" fn(This, u64, u32, u32, u32) =
        unsafe { transmute(producer_list.slot(69)) };
    write(producer_list.0, WORDS.address(), 0x1234_0001, 0, 0);

    let compute_before = queue_state(host, COMPUTE).signalled;
    let gate = QueueGate::new(host, COMPUTE, TIMEOUT);
    submit(&producer, &producer_list);

    let compute = queue_state(host, COMPUTE);
    let graphics = queue_state(host, GRAPHICS);
    assert!(
        compute.signalled > compute_before,
        "producer was not submitted"
    );
    assert!(
        graphics.signalled > graphics_before,
        "pending masked write did not release the consumer"
    );
    assert!(
        compute_before < graphics.waited_for_other
            && graphics.waited_for_other <= compute.signalled,
        "consumer did not wait for the producer's fence: {compute:?}, {graphics:?}",
    );
    assert!(
        compute.completed < graphics.waited_for_other,
        "producer finished before the gate opened"
    );
    assert!(
        graphics.completed < graphics.signalled,
        "consumer finished while the gate was closed"
    );
    assert_eq!(WORDS.count(), 0, "consumer ran while the gate was closed");
    assert!(
        gate.is_closed(),
        "the test gate timed out during submission"
    );
    println!(
        "cross-queue wait: producer and consumer submitted, guest counter 0 with producer held"
    );

    drop(gate);
    check_runs_once(host, &WORDS, "cross-queue wait after producer completion");
}

#[test]
#[ignore = "requires a D3D12 adapter with enhanced barriers and two host queues"]
fn wait32_mask_on_guest_queues() {
    let _guard = WaitTestGuard::enter();
    let Some(host) = host() else {
        println!("skipping: no D3D12 device with enhanced barriers");
        return;
    };
    println!("D3D12 adapter: {}", adapter_name(host));
    assert!(late(), "test requires deferred submissions");
    assert_eq!(
        for_kind(COMPUTE_KIND),
        COMPUTE,
        "test requires separate host queues"
    );
    let consumer = queue(DIRECT);

    static LEGACY: GuestWords = GuestWords::new(0xabcd_0001);
    static NEWER: GuestWords = GuestWords::new(0xabcd_0001);
    submit_wait32(&consumer, DIRECT, false, &LEGACY, 0xffff);
    check_runs_once(host, &LEGACY, "legacy table masked EQUAL");
    submit_wait32(&consumer, DIRECT, true, &NEWER, 0xffff);
    check_runs_once(host, &NEWER, "newer table masked EQUAL");

    static CPU_PUBLISHED: GuestWords = GuestWords::new(0x0001_0000);
    let before = queue_state(host, GRAPHICS).signalled;
    submit_wait32(&consumer, DIRECT, false, &CPU_PUBLISHED, 0xffff);
    check_held(
        host,
        &CPU_PUBLISHED,
        before,
        "masked EQUAL with only high bits set",
    );
    CPU_PUBLISHED.word.store(0x1234_0001, Ordering::Release);
    check_runs_once(host, &CPU_PUBLISHED, "masked EQUAL after CPU publication");

    static WIDE: GuestWords = GuestWords::new(0x0000_0002_0000_0001);
    let wide_list = list(DIRECT, false);
    // SAFETY: wide_list is a live legacy guest command list; slot 72 is its
    // 64-bit memory-wait method, whose signature matches this function pointer.
    let wait: extern "system" fn(This, u64, u32, u64, u32) =
        unsafe { transmute(wide_list.slot(72)) };
    let reference = 0x0000_0001_0000_0001;
    wait(wide_list.0, WIDE.address(), EQUAL, reference, 0);
    WIDE.increment_after(&wide_list);
    let before = queue_state(host, GRAPHICS).signalled;
    submit(&consumer, &wide_list);
    check_held(host, &WIDE, before, "64-bit EQUAL with differing high bits");
    WIDE.word.store(reference, Ordering::Release);
    check_runs_once(host, &WIDE, "64-bit EQUAL after exact CPU publication");

    check_gpu_producer(host, &consumer);

    static ZERO_MASK: GuestWords = GuestWords::new(0xffff_ffff);
    let before = queue_state(host, GRAPHICS).signalled;
    submit_wait32(&consumer, DIRECT, false, &ZERO_MASK, 0);
    check_held(
        host,
        &ZERO_MASK,
        before,
        "zero mask with a nonzero reference",
    );
}

#[test]
fn present_x_keeps_other_fence_waits() {
    let _guard = WaitTestGuard::enter();
    let observed = [(COMPUTE_KIND, "different kinds"), (DIRECT, "same kind")].map(|(consumer_kind, case)| {
        let producer = fence();
        let done = fence();
        let progress = fence();
        let presenting = queue(DIRECT);
        let consumer = queue(consumer_kind);
        let independent = queue(DIRECT);
        assert_eq!((completed(&producer), completed(&done)), (0, 0));

        queue_wait(&consumer, &producer, 1);
        queue_signal(&consumer, &done, 7);
        present_x(&presenting);
        let first = completed(&done);

        queue_signal(&independent, &progress, 3);
        let between = (completed(&progress), completed(&done));
        present_x(&presenting);
        let second = completed(&done);

        // A present count is not evidence that an unrelated queue's
        // producer has signalled. Keep its wait blocked beyond 120 presents.
        for _ in 0..256 {
            present_x(&presenting);
        }
        let after_many_presents = completed(&done);

        fence_signal(&producer, 1);
        pump();
        let after_producer = completed(&done);
        println!(
            "{case}: done {first} after the first PresentX, {between:?} (progress, done) between presents, done {second} after the second PresentX, {after_many_presents} after 256 more presents, done {after_producer} after Signal(F, 1)"
        );
        (first, between, second, after_many_presents, after_producer)
    });
    assert_eq!(observed, [(0, (3, 0), 0, 0, 7); 2]);
}

#[test]
fn present_x_overrides_only_its_own_wait() {
    let _guard = WaitTestGuard::enter();
    let producer = fence();
    let presenting_done = fence();
    let consumer_done = fence();
    let progress = fence();
    let presenting = queue(DIRECT);
    let consumer = queue(COMPUTE_KIND);
    let following = queue(DIRECT);

    // Visit this queue before the presenter releases its signal. It can
    // make progress once the pass revisits its now-satisfied wait.
    queue_wait(&following, &presenting_done, 5);
    queue_signal(&following, &progress, 3);
    queue_wait(&presenting, &producer, 1);
    queue_wait(&consumer, &producer, 1);
    queue_signal(&presenting, &presenting_done, 5);
    queue_signal(&consumer, &consumer_done, 7);
    assert_eq!(
        (completed(&presenting_done), completed(&consumer_done)),
        (0, 0)
    );

    present_x(&presenting);
    let after_present = (completed(&presenting_done), completed(&consumer_done));
    let progress_at_present = completed(&progress);
    assert_eq!(completed(&producer), 0);
    fence_signal(&producer, 1);
    let after_producer = (completed(&presenting_done), completed(&consumer_done));
    println!(
        "(presenting, consumer): {after_present:?} after PresentX with progress {progress_at_present}, {after_producer:?} after Signal(F, 1)"
    );
    assert_eq!(after_present, (5, 0));
    assert_eq!(progress_at_present, 3);
    assert_eq!(after_producer, (5, 7));
}

#[test]
fn present_x_late_pass_runs_ready_producer_first() {
    let _guard = WaitTestGuard::enter();
    let gate = fence();
    let ready = fence();
    let consumer = queue(DIRECT);
    let producer = queue(COMPUTE_KIND);

    // Visit the consumer first. Its signal overwrites the producer's
    // signal only if the producer was released before the consumer.
    queue_wait(&consumer, &ready, 1);
    queue_signal(&consumer, &ready, 2);
    queue_wait(&producer, &gate, 1);
    queue_signal(&producer, &ready, 1);
    assert_eq!(completed(&ready), 0);

    release_held_at_present_with(consumer.0, true, || crate::fence::set(gate.0, 1));

    // Normally both signals complete inline. If a hardware test left
    // flights to settle, wait for their deferred signals before reading.
    if completed(&ready) < 2 {
        crate::host::settle_for_fence();
    }
    let observed = completed(&ready);
    println!("late=true: guest fence {observed}");
    assert_eq!(observed, 2);
}

#[test]
#[ignore = "requires a D3D12 adapter with enhanced barriers"]
fn present_x_keeps_other_address_wait() {
    let _guard = WaitTestGuard::enter();
    let Some(host) = host() else {
        println!("skipping: no D3D12 device with enhanced barriers");
        return;
    };
    println!("D3D12 adapter: {}", adapter_name(host));
    static WORDS: GuestWords = GuestWords::new(0);
    let progress = fence();
    let presenting = queue(DIRECT);
    let consumer = queue(COMPUTE_KIND);
    let independent = queue(DIRECT);
    submit_wait32(&consumer, COMPUTE_KIND, false, &WORDS, u32::MAX);

    // Complete work actually submitted so an early release cannot be hidden
    // by the time the GPU and host relay take to run it.
    let read_count = || {
        crate::host::settle_for_fence();
        WORDS.count()
    };
    let host_queue = if late() {
        for_kind(COMPUTE_KIND)
    } else {
        GRAPHICS
    };
    let submissions = || queue_state(host, host_queue).signalled;
    let before = read_count();
    let before_submissions = submissions();
    present_x(&presenting);
    let first = read_count();
    let first_submissions = submissions();
    queue_signal(&independent, &progress, 3);
    let between = (read_count(), completed(&progress));
    present_x(&presenting);
    let second = read_count();
    let second_submissions = submissions();

    WORDS.word.store(1, Ordering::Release);
    let deadline = Instant::now() + TIMEOUT;
    while WORDS.count() == 0 && Instant::now() < deadline {
        sleep(Duration::from_millis(1));
    }
    let after_write = WORDS.count();
    pump();
    let after_recheck = read_count();
    println!(
        "guest counter: {before} before PresentX, {first} after the first PresentX, {} at independent progress {}, {second} after the second PresentX, {after_write} after publication, {after_recheck} after a repeat poll",
        between.0, between.1
    );
    assert_eq!(
        (before, first, between, second, after_write, after_recheck),
        (0, 0, (0, 3), 0, 1, 1)
    );
    assert_eq!(
        (first_submissions, second_submissions),
        (before_submissions, before_submissions)
    );
}

#[test]
fn masks_the_observed_word_only() {
    let word = 0x0000_0002_ABCD_0001_u64;
    use super::ValueWait;

    let wait = ValueWait {
        address: std::ptr::from_ref(&word) as u64,
        comparison: 3,
        reference: 1,
        mask: Some(0xffff),
    };
    assert!(wait.met());
    assert!(wait.holds_for(word));

    let unmasked_reference = ValueWait {
        reference: 0xABCD_0001,
        ..wait
    };
    assert!(!unmasked_reference.met());
    assert!(!unmasked_reference.holds_for(word));

    let zero_mask = ValueWait {
        mask: Some(0),
        ..wait
    };
    assert!(!zero_mask.holds_for(u64::MAX));
    let zero_reference = ValueWait {
        reference: 0,
        ..zero_mask
    };
    assert!(zero_reference.holds_for(u64::MAX));
}

#[test]
fn now_reports_the_current_value() {
    use super::ValueWait;

    let word = 0x0000_0002_ABCD_0001_u64;
    let wait = ValueWait {
        address: std::ptr::from_ref(&word) as u64,
        comparison: 7,
        reference: word,
        mask: None,
    };
    assert_eq!(wait.now(), Some(word));
}
