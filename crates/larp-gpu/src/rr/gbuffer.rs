//! The title's G-buffer pass, found by its bind and its first draw: the
//! targets of the latest pass whose count, formats and depth target match
//! [`super::PASS`], with the frame it drew in. The upscaler's dispatch reads
//! them ([`super::preflight`]) as the guides' source.
//!
//! A bind alone records nothing: the title may set targets it never draws
//! to. It gives the list a [`GbufferCandidate`] ([`note_bind`]), which the
//! list's next draw into those targets records.
//!
//! What a list records of the pass stays on it ([`OnList`],
//! [`super::OnList::note_gbuffer`]): the title records its lists side by
//! side and submits them in another order, or not at all, so a pass is the
//! latest for other lists only once the list that draws it is submitted
//! ([`submitted`]), again each time it is. A list that is reset or dropped
//! instead takes its passes with it.
//!
//! A bind costs one atomic load and two comparisons ([`wants`]), a draw a
//! check for a candidate, a submitted list one atomic load; a lock is taken
//! for the pass alone, about once a frame.

use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};

use crate::host::HostList;

/// One render target of a bind: the title's texture (its object's address),
/// the host texture that stood for it at the bind (to tell a reused title
/// address apart; 0 for none), the format of the title's render target view
/// (0 for no view of a texture's first level) and the host texture's size.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Target {
    pub(crate) title: usize,
    pub(crate) host: usize,
    pub(crate) format: u32,
    pub(crate) size: [u32; 2],
}

/// The pass's number of render targets, and of those the guides read: its
/// first ones ([`super::ALBEDO`], [`super::NORMALS`], [`super::SPECULAR`]).
const TARGETS: usize = super::PASS.formats.len();
pub(crate) const READ: usize = 3;
const _: () = assert!(super::ALBEDO == 0 && super::NORMALS == 1 && super::SPECULAR == 2);

/// The render targets of one bind that [`wants`] let through, gathered on
/// the stack in the title's order.
#[derive(Default)]
pub(crate) struct Bind {
    targets: [Target; TARGETS],
    len: usize,
}

/// A bound pass with every target the guides read, not drawn to yet.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct GbufferCandidate {
    targets: [Target; READ],
    size: [u32; 2],
}

/// The targets the guides read of the latest pass of one size, and the
/// frame it was first drawn to in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Bound {
    pub(crate) targets: [Target; READ],
    pub(crate) size: [u32; 2],
    pub(crate) frame: u64,
    /// The recording that draws it (`HostList::id`).
    pub(crate) recording_id: u64,
    /// The submission that ran that recording; 0 while it is the list's
    /// alone.
    pub(crate) submission_seq: u64,
}

/// What there is for a render size.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Found {
    /// A pass of that size.
    Matched(Bound),
    /// Passes, none of that size (a smaller auxiliary one).
    WrongSize,
    /// No pass.
    None,
}

impl Found {
    /// The pass, else why a frame of that size has none to read.
    pub(super) fn pass(self) -> Result<Bound, super::Fallback> {
        match self {
            Found::Matched(bound) => Ok(bound),
            Found::WrongSize => Err(super::Fallback::Size),
            Found::None => Err(super::Fallback::NoGbuffer),
        }
    }
}

/// What a bind is to the pass.
#[derive(Debug, PartialEq, Eq)]
enum Judged {
    /// Another pass: of another count, with another format, or with no view.
    Other,
    /// The pass, but a target has no view of its first level, or one the
    /// guides read has no texture, no host texture or another size than the
    /// first: the sizes of those it has.
    Incomplete([[u32; 2]; TARGETS]),
    /// The pass.
    Pass(GbufferCandidate),
}

impl Bind {
    /// The bind's next target.
    pub(crate) fn push(&mut self, target: Target) {
        if let Some(slot) = self.targets.get_mut(self.len) {
            *slot = target;
        }
        // Counted past the pass's targets too: such a bind is another's.
        self.len += 1;
    }

    fn judge(&self) -> Judged {
        let mut formats = self.targets.iter().zip(super::PASS.formats);
        if self.len != TARGETS
            || formats.any(|(t, f)| t.format != 0 && t.format != f)
            || self.targets.iter().all(|t| t.format == 0)
        {
            return Judged::Other;
        }
        let [first, second, third, ..] = self.targets;
        let targets = [first, second, third];
        let size = first.size;
        let whole = |t: &Target| t.title != 0 && t.host != 0 && t.size == size;
        if size[0] == 0
            || size[1] == 0
            || !targets.iter().all(whole)
            || self.targets.iter().any(|t| t.format == 0)
        {
            return Judged::Incomplete(self.targets.map(|t| t.size));
        }
        Judged::Pass(GbufferCandidate { targets, size })
    }
}

/// Sizes of the pass kept side by side, so an auxiliary pass of the same
/// formats (a probe's, a reflection's) never takes the main one's place.
const SLOTS: usize = 4;

type Slots = [Option<Bound>; SLOTS];

/// Whether a bind of `targets` render targets, with a depth target or not
/// (`has_depth`), may be the pass: the caller then gathers it as a [`Bind`].
/// False while ray reconstruction is off.
#[inline]
pub(crate) fn wants(targets: usize, has_depth: bool) -> bool {
    shape_matches(super::active(), targets, has_depth)
}

#[inline]
fn shape_matches(active: bool, targets: usize, has_depth: bool) -> bool {
    active && targets == TARGETS && has_depth == super::PASS.depth
}

/// Puts `bound` in the place of the pass of its size, else in a free one,
/// else in the oldest one's, which it gives back.
fn put(slots: &mut Slots, bound: Bound) -> Option<Bound> {
    let at = slots
        .iter()
        .position(|s| s.is_some_and(|b| b.size == bound.size))
        .or_else(|| slots.iter().position(Option::is_none))
        .or_else(|| {
            (0..SLOTS).min_by_key(|&i| slots[i].map_or((0, 0), |b| (b.submission_seq, b.frame)))
        })
        .unwrap_or(0);
    slots[at].replace(bound).filter(|b| b.size != bound.size)
}

/// Sizes whose latest pass is no longer to be read.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Forgotten {
    sizes: [Option<[u32; 2]>; SLOTS],
    /// Every size: none was known, or there were more than are kept apart.
    all: bool,
}

impl Forgotten {
    /// Those of a pass whose targets have the sizes `sizes`, [0, 0] for none.
    fn of(sizes: &[[u32; 2]]) -> Forgotten {
        let mut f = Forgotten::default();
        for &size in sizes {
            if size != [0; 2] {
                f.add(size);
            }
        }
        f.all |= f.sizes[0].is_none();
        f
    }

    fn add(&mut self, size: [u32; 2]) {
        if self.sizes.contains(&Some(size)) {
            return;
        }
        match self.sizes.iter_mut().find(|s| s.is_none()) {
            Some(free) => *free = Some(size),
            None => self.all = true,
        }
    }

    fn holds(&self, size: [u32; 2]) -> bool {
        self.all || self.sizes.contains(&Some(size))
    }

    fn drop_from(&self, slots: &mut Slots) {
        for slot in slots {
            if slot.is_some_and(|b| self.holds(b.size)) {
                *slot = None;
            }
        }
    }
}

/// What one recording did to the pass: what it forgot, then what it drew
/// behind that ([`super::OnList`] keeps it).
#[derive(Clone, Debug, Default)]
pub(crate) struct OnList {
    /// Sizes some bind of the list lacked a target for, at any point of it:
    /// the passes before the list are not the latest for them.
    forgotten: Forgotten,
    /// The list's own passes that nothing behind them made it forget.
    passes: Slots,
}

impl OnList {
    /// The recording `recording_id` drew into `pass` in `frame`.
    pub(crate) fn drew(&mut self, pass: GbufferCandidate, frame: u64, recording_id: u64) {
        let GbufferCandidate { targets, size } = pass;
        let pushed_out = put(
            &mut self.passes,
            Bound {
                targets,
                size,
                frame,
                recording_id,
                submission_seq: 0,
            },
        );
        // The one before the list is older still.
        if let Some(old) = pushed_out {
            self.forgotten.add(old.size);
        }
    }

    /// The list bound the pass without a target it needs.
    pub(crate) fn forget(&mut self, what: &Forgotten) {
        what.drop_from(&mut self.passes);
        self.forgotten.all |= what.all;
        for &size in what.sizes.iter().flatten() {
            self.forgotten.add(size);
        }
    }

    /// The list's own pass at `render` pixels.
    pub(crate) fn own(&self, render: [u32; 2]) -> Option<Bound> {
        self.passes
            .iter()
            .flatten()
            .find(|b| b.size == render)
            .copied()
    }

    /// Whether the passes before the list at `render` pixels are not to be
    /// read in it.
    pub(crate) fn forgot(&self, render: [u32; 2]) -> bool {
        self.forgotten.holds(render)
    }
}

/// The latest submitted pass per size; one static instance ([`SUBMITTED`]),
/// and one per test.
struct Recorder(Mutex<Slots>);

static SUBMITTED: Recorder = Recorder::new();

impl Recorder {
    const fn new() -> Self {
        Recorder(Mutex::new([None; SLOTS]))
    }

    fn slots(&self) -> std::sync::MutexGuard<'_, Slots> {
        self.0.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// [`submitted`], while `active` says so under the lock: whoever turns
    /// ray reconstruction off does so before it takes the lock to forget the
    /// passes, so none is kept behind it. A pass that was kept.
    fn submitted(
        &self,
        active: impl FnOnce() -> bool,
        list: &OnList,
        submission: u64,
    ) -> Option<Bound> {
        let mut slots = self.slots();
        if !active() {
            return None;
        }
        list.forgotten.drop_from(&mut slots);
        let mut kept = None;
        for &pass in list.passes.iter().flatten() {
            let pass = Bound {
                submission_seq: submission,
                ..pass
            };
            put(&mut slots, pass);
            kept = Some(pass);
        }
        kept
    }

    fn latest_for(&self, render: [u32; 2]) -> Found {
        let slots = self.slots();
        match slots.iter().flatten().find(|b| b.size == render) {
            Some(bound) => Found::Matched(*bound),
            None if slots.iter().any(Option::is_some) => Found::WrongSize,
            None => Found::None,
        }
    }

    fn reset(&self, keep: Option<u64>) {
        for slot in self.slots().iter_mut() {
            if keep.is_none_or(|k| slot.is_some_and(|b| b.frame < k)) {
                *slot = None;
            }
        }
    }
}

/// The title bound `bind` in `list`: the candidate the list's next draw
/// records ([`super::OnList::note_gbuffer`]), if it is the pass with every
/// target the guides read. The pass without one of them makes the kept pass
/// of its size no longer the latest: the list forgets that one, and so does
/// what is submitted once the list is. A bind of another shape or with other
/// formats (lighting, shadows, a full-screen effect) forgets nothing.
pub(crate) fn note_bind(list: &HostList, bind: &Bind) -> Option<GbufferCandidate> {
    match bind.judge() {
        Judged::Other => None,
        Judged::Pass(candidate) => Some(candidate),
        Judged::Incomplete(sizes) => {
            list.rr.forget_gbuffer(&Forgotten::of(&sizes));
            None
        }
    }
}

/// A list with `events` of the pass goes to the card in submission
/// `submission`, behind every list submitted so far. Called in the order the
/// lists run, under the host's submission lock.
pub(crate) fn submitted(events: &OnList, submission: u64) {
    static SAID: AtomicBool = AtomicBool::new(false);
    if let Some(pass) = SUBMITTED.submitted(super::active, events, submission)
        && !SAID.swap(true, Relaxed)
    {
        tracing::debug!(
            frame = pass.frame,
            size = format_args!("{}x{}", pass.size[0], pass.size[1]),
            recording = pass.recording_id,
            submission = pass.submission_seq,
            "ray reconstruction: the title's G-buffer pass found by its render targets (said once)"
        );
    }
}

/// The latest submitted pass at `render` pixels, if one is kept.
pub(crate) fn latest_submitted_for(render: [u32; 2]) -> Found {
    SUBMITTED.latest_for(render)
}

/// Forgets the submitted passes: every one for `None`, else those drawn
/// before frame `keep`.
pub(crate) fn reset(keep: Option<u64>) {
    SUBMITTED.reset(keep);
}

/// A candidate of `size` for other modules' tests.
#[cfg(test)]
pub(crate) fn candidate_for_test(size: [u32; 2]) -> GbufferCandidate {
    candidate_at_for_test(0x1000, size)
}

/// [`candidate_for_test`], of targets of its own for each `base`.
#[cfg(test)]
pub(super) fn candidate_at_for_test(base: usize, size: [u32; 2]) -> GbufferCandidate {
    let target = |i: usize| Target {
        title: base + i,
        host: base + 0x1000 + i,
        format: super::PASS.formats[i],
        size,
    };
    GbufferCandidate {
        targets: std::array::from_fn(target),
        size,
    }
}

/// A pass of `size` drawn in `frame` by a list submitted since, for other
/// modules' tests.
#[cfg(test)]
pub(crate) fn submit_for_test(size: [u32; 2], frame: u64) {
    let mut events = OnList::default();
    events.drew(candidate_for_test(size), frame, 1);
    submitted(&events, 1);
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The pass's formats: sRGB albedo, three RGBA8, a two-channel half
    /// float, RGBA8.
    const FORMATS: [u32; TARGETS] = [29, 28, 28, 28, 34, 28];
    const MAIN: [u32; 2] = [2560, 1440];
    const AUX: [u32; 2] = [1024, 1024];

    fn bind_with(base: usize, size: [u32; 2], change: impl Fn(usize, &mut Target)) -> Bind {
        let mut bind = Bind::default();
        for (i, format) in FORMATS.into_iter().enumerate() {
            let mut target = Target {
                title: base + i * 0x100,
                host: base + 0x10 + i,
                format,
                size,
            };
            change(i, &mut target);
            bind.push(target);
        }
        bind
    }

    fn pass(base: usize, size: [u32; 2]) -> Bind {
        bind_with(base, size, |_, _| {})
    }

    fn candidate(bind: &Bind) -> GbufferCandidate {
        match bind.judge() {
            Judged::Pass(candidate) => candidate,
            other => panic!("not the pass: {other:?}"),
        }
    }

    /// `list` binds `bind`, which lacks a target, or forgets nothing.
    fn bound_without(list: &mut OnList, bind: &Bind) {
        match bind.judge() {
            Judged::Incomplete(sizes) => list.forget(&Forgotten::of(&sizes)),
            other => panic!("not the pass without a target: {other:?}"),
        }
    }

    /// The title binds `bind` and draws in `frame`, in a list submitted as
    /// the `frame`th.
    fn drawn(r: &Recorder, bind: &Bind, frame: u64) {
        let mut list = OnList::default();
        list.drew(candidate(bind), frame, frame);
        assert!(r.submitted(|| true, &list, frame).is_some());
    }

    fn at(r: &Recorder, size: [u32; 2]) -> Option<(usize, u64)> {
        match r.latest_for(size) {
            Found::Matched(b) => {
                assert_eq!(b.size, size);
                Some((b.targets[0].title, b.frame))
            }
            _ => None,
        }
    }

    #[test]
    fn wants_is_false_while_inactive_and_for_other_shapes() {
        assert!(
            shape_matches(true, 6, true),
            "positive control: the pass's own shape"
        );
        assert!(!shape_matches(false, 6, true), "inactive");
        for count in [0, 1, 5, 7, 8] {
            assert!(!shape_matches(true, count, true), "{count} targets");
        }
        assert!(!shape_matches(true, 6, false), "no depth target");
    }

    #[test]
    fn a_pass_is_the_latest_only_once_its_list_is_submitted() {
        let r = Recorder::new();
        let mut first = OnList::default();
        first.drew(candidate(&pass(0x1000, MAIN)), 5, 71);
        assert_eq!(first.own(MAIN).map(|b| b.recording_id), Some(71));
        assert!(matches!(r.latest_for(MAIN), Found::None), "drawn, not sent");
        assert!(r.submitted(|| true, &first, 9).is_some());
        assert_eq!(at(&r, MAIN), Some((0x1000, 5)));
        let Found::Matched(b) = r.latest_for(MAIN) else {
            panic!("a submitted pass");
        };
        assert_eq!((b.recording_id, b.submission_seq), (71, 9));
        // Another list draws the pass and is never submitted.
        {
            let mut abandoned = OnList::default();
            abandoned.drew(candidate(&pass(0x9000, MAIN)), 6, 72);
        }
        assert_eq!(at(&r, MAIN), Some((0x1000, 5)));
    }

    #[test]
    fn the_lists_order_of_submission_decides_not_the_frames_of_their_draws() {
        let r = Recorder::new();
        drawn(&r, &pass(0x1000, MAIN), 5);
        let mut earlier_drawn = OnList::default();
        earlier_drawn.drew(candidate(&pass(0x2000, MAIN)), 4, 1);
        assert!(r.submitted(|| true, &earlier_drawn, 6).is_some());
        assert_eq!(at(&r, MAIN), Some((0x2000, 4)));
    }

    #[test]
    fn a_list_sent_behind_the_turn_off_is_kept_by_nothing() {
        let r = Recorder::new();
        let mut list = OnList::default();
        list.drew(candidate(&pass(0x1000, MAIN)), 5, 1);
        assert!(r.submitted(|| false, &list, 1).is_none());
        assert!(matches!(r.latest_for(MAIN), Found::None));
    }

    #[test]
    fn the_pass_without_a_target_the_guides_read_forgets_its_size_alone() {
        for slot in 0..READ {
            for (what, change) in [
                ("no title texture", (|t| t.title = 0) as fn(&mut Target)),
                ("no host texture", |t| (t.host, t.size) = (0, [0; 2])),
                ("another size", |t| t.size = [1280, 720]),
                ("no view", |t| *t = Target::default()),
                ("a view of another level", |t| t.format = 0),
            ] {
                let r = Recorder::new();
                drawn(&r, &pass(0x1000, MAIN), 5);
                drawn(&r, &pass(0x5000, AUX), 5);
                let partial = bind_with(0x9000, MAIN, |i, t| {
                    if i == slot {
                        change(t);
                    }
                });
                let mut list = OnList::default();
                bound_without(&mut list, &partial);
                assert!(
                    list.forgot(MAIN) && !list.forgot(AUX),
                    "slot {slot}: {what}"
                );
                assert_eq!(
                    at(&r, MAIN),
                    Some((0x1000, 5)),
                    "slot {slot}: {what}: its list is not submitted"
                );
                assert!(r.submitted(|| true, &list, 6).is_none());
                assert_eq!(at(&r, MAIN), None, "slot {slot}: {what}");
                assert_eq!(
                    at(&r, AUX),
                    Some((0x5000, 5)),
                    "slot {slot}: {what}: the other size stays"
                );
            }
        }
        // A target the guides do not read may lack its texture, not its view.
        let textureless = bind_with(0x9000, MAIN, |i, t| {
            if i >= READ {
                (t.title, t.host, t.size) = (0, 0, [0; 2]);
            }
        });
        assert!(matches!(textureless.judge(), Judged::Pass(_)));
        let viewless = bind_with(0x9000, MAIN, |i, t| {
            if i == READ {
                *t = Target::default();
            }
        });
        assert!(matches!(viewless.judge(), Judged::Incomplete(_)));
    }

    #[test]
    fn the_pass_without_any_size_forgets_every_one() {
        let r = Recorder::new();
        drawn(&r, &pass(0x1000, MAIN), 5);
        drawn(&r, &pass(0x5000, AUX), 5);
        let mut list = OnList::default();
        bound_without(
            &mut list,
            &bind_with(0x9000, MAIN, |_, t| (t.host, t.size) = (0, [0; 2])),
        );
        assert!(list.forgot(MAIN) && list.forgot([1, 1]));
        r.submitted(|| true, &list, 6);
        assert!(matches!(r.latest_for(MAIN), Found::None));
        // More sizes than are kept apart: every one too.
        let mut many = Forgotten::default();
        for side in 1..=SLOTS as u32 {
            many.add([side; 2]);
        }
        assert!(!many.holds(MAIN));
        many.add([99; 2]);
        assert!(many.holds(MAIN));
    }

    #[test]
    fn a_list_forgets_and_draws_in_its_own_order() {
        let partial = bind_with(0x9000, MAIN, |i, t| {
            if i == 0 {
                t.title = 0;
            }
        });
        // Drawn, then bound without a target: gone in the list and behind it.
        let r = Recorder::new();
        drawn(&r, &pass(0x1000, MAIN), 5);
        let mut list = OnList::default();
        list.drew(candidate(&pass(0x2000, MAIN)), 6, 1);
        bound_without(&mut list, &partial);
        assert!(list.own(MAIN).is_none() && list.forgot(MAIN));
        assert!(r.submitted(|| true, &list, 6).is_none());
        assert_eq!(at(&r, MAIN), None);
        // And drawn whole again behind it: that one is the latest.
        list.drew(candidate(&pass(0x3000, MAIN)), 6, 1);
        assert!(list.own(MAIN).is_some());
        assert!(r.submitted(|| true, &list, 7).is_some());
        assert_eq!(at(&r, MAIN), Some((0x3000, 6)));
    }

    #[test]
    fn a_size_pushed_off_a_list_is_not_the_earlier_lists_again() {
        let r = Recorder::new();
        drawn(&r, &pass(0x1000, MAIN), 3);
        let mut list = OnList::default();
        list.drew(candidate(&pass(0x2000, MAIN)), 4, 1);
        for side in 1..=SLOTS as u32 {
            list.drew(candidate(&pass(0x5000, [side; 2])), 5, 1);
        }
        assert!(list.own(MAIN).is_none(), "more sizes than places");
        assert!(list.forgot(MAIN));
        r.submitted(|| true, &list, 4);
        assert_eq!(at(&r, MAIN), None, "not the pass of frame 3");
    }

    #[test]
    fn a_bind_of_another_pass_is_no_pass() {
        // One target at the render size: lighting, a full-screen effect.
        for host in [0, 0x7001] {
            let mut one = Bind::default();
            one.push(Target {
                title: host,
                host,
                format: 28,
                size: MAIN,
            });
            assert_eq!(one.judge(), Judged::Other);
        }
        // Six targets, another format at each place in turn, missing or not.
        for slot in 0..TARGETS {
            for others_have_views in [true, false] {
                let other = bind_with(0x5000, MAIN, |i, t| {
                    t.host = 0;
                    if i == slot {
                        t.format = 10;
                    } else if !others_have_views {
                        t.format = 0;
                    }
                });
                assert_eq!(other.judge(), Judged::Other, "slot {slot}");
            }
        }
        // Six targets without a view.
        let blank = bind_with(0x5000, MAIN, |_, t| t.format = 0);
        assert_eq!(blank.judge(), Judged::Other);
        // A seventh target.
        let mut seven = pass(0x5000, MAIN);
        seven.push(Target {
            title: 1,
            host: 1,
            format: 28,
            size: MAIN,
        });
        assert_eq!(seven.judge(), Judged::Other);
    }

    #[test]
    fn an_auxiliary_pass_leaves_the_render_size_s() {
        let r = Recorder::new();
        drawn(&r, &pass(0x1000, MAIN), 7);
        drawn(&r, &pass(0x5000, AUX), 7);
        assert_eq!(at(&r, MAIN), Some((0x1000, 7)));
        assert!(matches!(r.latest_for([1920, 1080]), Found::WrongSize));
        // More sizes than slots: the oldest goes, the count stays.
        for (i, side) in [256, 512].into_iter().enumerate() {
            drawn(&r, &pass(0x6000, [side; 2]), 8 + i as u64);
        }
        drawn(&r, &pass(0x1000, MAIN), 10);
        drawn(&r, &pass(0x8000, [128; 2]), 11);
        assert_eq!(at(&r, AUX), None, "the oldest");
        assert_eq!(at(&r, MAIN), Some((0x1000, 10)));
    }

    #[test]
    fn reset_drops_passes_older_than_the_frame_kept() {
        let r = Recorder::new();
        drawn(&r, &pass(0x1000, MAIN), 10);
        drawn(&r, &pass(0x2000, AUX), 9);
        r.reset(Some(10));
        assert_eq!(
            (at(&r, MAIN), at(&r, AUX)),
            (Some((0x1000, 10)), None),
            "drawn in frame 10, not before it"
        );
        r.reset(Some(11));
        assert!(matches!(r.latest_for(MAIN), Found::None));
        drawn(&r, &pass(0x1000, MAIN), 12);
        r.reset(None);
        assert!(
            matches!(r.latest_for(MAIN), Found::None),
            "None forgets any"
        );
    }

    #[test]
    fn a_host_lists_passes_go_with_its_recording() {
        let alone = crate::rr::Alone::new();
        alone.active();
        let (list, _log) = crate::host::pix_test_support::mock_host_list();
        let draw = || list.rr.note_gbuffer(candidate_for_test(MAIN), 5, list.id());
        let empty = || list.rr.own_gbuffer(MAIN).is_none() && list.rr.take_gbuffer().is_none();
        for kind in [None, Some(1), Some(2), Some(3)] {
            if let Some(kind) = kind {
                list.rr.records_for(kind);
            }
            draw();
            assert!(empty(), "{kind:?}: no list of the title's graphics queue");
        }
        list.rr.records_for(0);
        draw();
        assert!(list.rr.own_gbuffer(MAIN).is_some(), "positive control");
        assert!(matches!(latest_submitted_for(MAIN), Found::None));
        list.rr.clear();
        assert!(empty(), "abandoned");
        draw();
        assert!(empty(), "its next recording may be another list's");
        // Submitted: the latest, and still the list's, which may run again.
        list.rr.records_for(0);
        draw();
        for submission in [3, 4] {
            submitted(&list.rr.gbuffer_events().expect("a pass"), submission);
            let latest = latest_submitted_for(MAIN).pass().expect("the latest");
            assert_eq!(latest.submission_seq, submission);
        }
        list.rr.clear();
        assert!(list.rr.gbuffer_events().is_none());
        assert!(empty());
    }

    #[test]
    fn a_list_named_twice_in_a_submission_has_its_pass_the_latest_twice() {
        let alone = crate::rr::Alone::new();
        alone.active();
        let [(a, _a), (b, _b)] =
            std::array::from_fn(|_| crate::host::pix_test_support::mock_host_list());
        for (list, base) in [(&a, 0x1000), (&b, 0x9000)] {
            list.rr.records_for(0);
            list.rr
                .note_gbuffer(candidate_at_for_test(base, MAIN), 5, list.id());
        }
        // As a submission goes through the lists it was given.
        let latest = [&a, &b, &a].map(|list| {
            submitted(&list.rr.gbuffer_events().expect("a pass"), 3);
            latest_submitted_for(MAIN)
                .pass()
                .map(|p| p.targets[0].title)
        });
        assert_eq!(latest, [Ok(0x1000), Ok(0x9000), Ok(0x1000)]);
    }
}
