use std::cell::{Cell, RefCell};
use std::sync::mpsc::{Sender, channel};
use std::time::Duration;

#[derive(Debug, PartialEq)]
enum Step {
    Slept { spins: u32, duration: Duration },
    Copied,
}

thread_local! {
    static SPINS: Cell<u32> = const { Cell::new(0) };
    static STEPS: RefCell<Option<Sender<(Step, Sender<()>)>>> = const { RefCell::new(None) };
}

// Only the instrumented reader pauses. Dropping the reply lets it continue.
fn pause_at(step: Step) {
    STEPS.with_borrow(|steps| {
        if let Some(steps) = steps {
            let (resume, wait) = channel();
            if steps.send((step, resume)).is_ok() {
                let _ = wait.recv();
            }
        }
    });
}

pub(super) fn spin_loop() {
    std::hint::spin_loop();
    SPINS.set(SPINS.get().saturating_add(1));
}

pub(super) fn sleep(duration: Duration) {
    std::thread::sleep(duration);
    pause_at(Step::Slept {
        spins: SPINS.replace(0),
        duration,
    });
}

pub(super) fn read_words<const N: usize>(handle: u64) -> [u32; N] {
    let words = super::read_words(handle);
    pause_at(Step::Copied);
    words
}

#[test]
fn contended_reader_retries_until_the_record_is_published() {
    let first = [1; 8];
    let last = [2; 8];
    let got = read_across_writes(first, &[last], super::read_record::<8>);
    assert_eq!(got, last);
}

/// Start with a partial record, then replace each copied snapshot before validation.
pub(super) fn read_across_writes<T: Send>(
    first: [u32; 8],
    replacements: &[[u32; 8]],
    read: impl FnOnce(u64) -> T + Send,
) -> T {
    #[repr(align(32))]
    struct Slot([u32; 8]);
    let mut slot = Slot([0; 8]);
    slot.0[..2].copy_from_slice(&first[..2]);
    let record = &raw mut slot.0;
    let handle = record as u64;

    std::thread::scope(|scope| {
        let (steps, events) = channel();
        let next = || {
            events
                .recv_timeout(Duration::from_secs(10))
                .expect("reader did not reach checkpoint")
        };
        let writer = super::writing(handle);
        let reader = scope.spawn(move || {
            STEPS.set(Some(steps));
            read(handle)
        });

        let (step, mut resume) = next();
        assert_eq!(
            step,
            Step::Slept {
                spins: super::READ_SPINS,
                duration: Duration::from_millis(1)
            }
        );
        // SAFETY: the aligned slot outlives the scoped reader, paused until we resume it.
        unsafe { record.write(first) };
        drop(writer);

        for &replacement in replacements {
            resume.send(()).expect("reader waiting at checkpoint");
            // Other tests may briefly write a different slot in the same stripe.
            resume = loop {
                let (step, reply) = next();
                if step == Step::Copied {
                    break reply;
                }
            };
            let _writer = super::writing(handle);
            // SAFETY: the reader has copied the slot and is paused before validation.
            unsafe { record.write(replacement) };
        }
        drop(events);
        resume.send(()).expect("reader waiting at final checkpoint");
        reader.join().expect("reader completed")
    })
}
