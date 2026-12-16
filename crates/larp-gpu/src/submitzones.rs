//! The submit path's zones in the profiler (builds that are its client,
//! `larp_tracy::ON`; nothing otherwise): the title's queue calls and
//! present, the frame event wait, the layer's places around a submission
//! ([`enter`]), the stages of a submission one after another inside it
//! ([`submission`], [`to`]), and the waits and host calls inside those
//! ([`within`], [`host`]).
//!
//! A place entered is a zone until its guard goes; a stage is a zone from
//! its [`to`] until the next one or the end of the place it is in. A place
//! entered inside a stage is a zone inside the stage's, its own stages end
//! with it, and the stage goes on after it: zones end in the order they
//! began.
//! A reader of the trace finds the frames by "the title's present".

use std::cell::{Cell, RefCell};
use larp_tracy::Zone;

/// A place or stage that has a zone.
#[derive(Clone, Copy)]
pub(crate) enum Place {
    // `Host::submit`, stage by stage.
    /// Waiting for the submission lock.
    Lock,
    /// `plan_card_order`.
    Plan,
    /// `late_blocked` and the settle or wait it asks for.
    Blocked,
    /// The sweep, with the settle made for it.
    Sweep,
    /// `make_waiting`, `shadow::preparing`.
    Begin,
    /// The one write-watch asking, its rechecks and the settles they ask for.
    AskOnce,
    /// `run_deferred` of each list (with its planned fills' wait).
    Steps,
    /// `prelude` of each list.
    Preludes,
    /// `Batch::flush`.
    Flush,
    /// `ask_once_end`, `take_snapshots`, the settle for card results.
    Snapshots,
    PiecesSend,
    TextureSend,
    SmallSend,
    CardBefore,
    /// The host's `ExecuteCommandLists` of the lists, its `Signal`, the
    /// card clock's signal.
    Execute,
    /// After the send: the ranges the flight declares, until the return.
    After,
    /// A submission that is waited for: from its execute to the return.
    Sync,
    // Outside `Host::submit`.
    /// The title's `ExecuteCommandLists`, outside what is below.
    Queue,
    /// `execute_late` around its submission: joining the line of flights.
    Join,
    /// `execute_late` after the join: the settle or wait it asks for
    /// (fewer than 256 lists in the air; bottom-of-pipe writes).
    Most,
    /// `land`: landed flights' lists reset and kept.
    Land,
    /// `queue::release_held`, outside the submissions it makes.
    Release,
    /// The title's present, outside the above.
    Present,
    /// The title's queue `Signal`.
    Signal,
    /// The title's queue `Wait`.
    Wait,
    /// The frame event wait (`frame::wait`, sleeping to the tick).
    FrameWait,
}

/// A wait or host call inside a place ([`within`]).
#[derive(Clone, Copy)]
pub(crate) enum Kind {
    /// Waiting for flights to land, or for the card.
    Landings,
    /// Waiting for the submission lock outside a submission.
    Lock,
    /// A host call of the layer's own: list resets and closes,
    /// `ExecuteCommandLists`, `UpdateTileMappings`, signals.
    Host,
}

thread_local! {
    /// The zone of the stage this thread is in.
    static STAGE: RefCell<Option<Zone>> = const { RefCell::new(None) };
    /// Whether the innermost enclosing [`Opened`] owns [`STAGE`] transitions.
    static OWNED: Cell<bool> = const { Cell::new(false) };
}

fn of(place: Place) -> Zone {
    use larp_tracy::location as at;
    if !larp_tracy::connected() {
        return Zone::off();
    }
    Zone::at(match place {
        Place::Lock => at!("submit: the submission lock"),
        Place::Plan => at!("submit: plan_card_order"),
        Place::Blocked => at!("submit: late_blocked"),
        Place::Sweep => at!("submit: sweep"),
        Place::Begin => at!("submit: make_waiting"),
        Place::AskOnce => at!("submit: the write-watch asking"),
        Place::Steps => at!("submit: steps (copies, refreshes, fills)"),
        Place::Preludes => at!("submit: preludes"),
        Place::Flush => at!("submit: flushes"),
        Place::Snapshots => at!("submit: snapshots"),
        Place::PiecesSend => at!("submit: pieces_send"),
        Place::TextureSend => at!("submit: texture_send"),
        Place::SmallSend => at!("submit: small_send"),
        Place::CardBefore => at!("submit: card_before"),
        Place::Execute => at!("submit: execute and signal"),
        Place::After => at!("submit: after the send"),
        Place::Sync => at!("submit: waited-for submission"),
        Place::Queue => at!("the title's ExecuteCommandLists"),
        Place::Join => at!("execute_late: join the line"),
        Place::Most => at!("execute_late: the wait under 256 lists"),
        Place::Land => at!("land: lists reset"),
        Place::Release => at!("release_held"),
        Place::Present => at!("the title's present"),
        Place::Signal => at!("the title's queue Signal"),
        Place::Wait => at!("the title's queue Wait"),
        Place::FrameWait => at!("frame event wait"),
    })
}

/// A place's zone and the stage it interrupts, until the guard goes.
#[must_use]
pub(crate) struct Opened {
    zone: Option<Zone>,
    outer: Option<Zone>,
    owns: bool,
    prev_owned: bool,
}

fn enter_if(connected: bool, open: impl FnOnce() -> Zone) -> Opened {
    if !larp_tracy::ON {
        return Opened { zone: None, outer: None, owns: false, prev_owned: false };
    }
    if !connected {
        let prev_owned = OWNED.with(|o| o.get() && o.replace(false));
        return Opened { zone: None, outer: None, owns: false, prev_owned };
    }
    let prev_owned = OWNED.with(|o| o.replace(true));
    let zone = open();
    let outer = STAGE.with(|s| s.take());
    Opened { zone: Some(zone), outer, owns: true, prev_owned }
}

fn submission_if(connected: bool, open_sub: impl FnOnce() -> Zone, open_lock: impl FnOnce() -> Zone) -> Opened {
    if !larp_tracy::ON {
        return Opened { zone: None, outer: None, owns: false, prev_owned: false };
    }
    if !connected {
        let prev_owned = OWNED.with(|o| o.get() && o.replace(false));
        return Opened { zone: None, outer: None, owns: false, prev_owned };
    }
    let prev_owned = OWNED.with(|o| o.replace(true));
    let zone = open_sub();
    let lock = open_lock();
    let outer = STAGE.with(|s| s.replace(Some(lock)));
    Opened { zone: Some(zone), outer, owns: true, prev_owned }
}

fn to_if(connected: bool, open: impl FnOnce() -> Zone) {
    if !larp_tracy::ON || !OWNED.with(Cell::get) {
        return;
    }
    drop(STAGE.with(|s| s.take()));
    if connected {
        let next = open();
        STAGE.with(|s| *s.borrow_mut() = Some(next));
    }
}

/// In `place` until the guard goes.
pub(crate) fn enter(place: Place) -> Opened {
    if !larp_tracy::ON {
        return Opened { zone: None, outer: None, owns: false, prev_owned: false };
    }
    enter_if(larp_tracy::connected(), || of(place))
}

/// `Host::submit` until the guard goes: its first stage is the lock.
pub(crate) fn submission() -> Opened {
    if !larp_tracy::ON {
        return Opened { zone: None, outer: None, owns: false, prev_owned: false };
    }
    submission_if(larp_tracy::connected(), || larp_tracy::zone!("submission"), || of(Place::Lock))
}

impl Drop for Opened {
    fn drop(&mut self) {
        if !larp_tracy::ON || (!self.owns && !self.prev_owned) {
            return;
        }
        if self.owns {
            // Its last stage, then itself, then the stage it interrupted
            // goes on: zones end in the order they began.
            drop(STAGE.with(|s| s.take()));
            drop(self.zone.take());
            let outer = self.outer.take();
            STAGE.with(|s| *s.borrow_mut() = outer);
        }
        OWNED.set(self.prev_owned);
    }
}

/// The next stage of a submission (or the next part of a place).
pub(crate) fn to(place: Place) {
    if !larp_tracy::ON {
        return;
    }
    to_if(larp_tracy::connected(), || of(place));
}

/// A wait or host call, a zone until it goes.
pub(crate) fn within(kind: Kind) -> Zone {
    use larp_tracy::location as at;
    if !larp_tracy::connected() {
        return Zone::off();
    }
    Zone::at(match kind {
        Kind::Landings => at!("wait: landings or the card"),
        Kind::Lock => at!("wait: the submission lock"),
        Kind::Host => at!("host call"),
    })
}

/// `f`, a host call of the layer's own ([`Kind::Host`]).
pub(crate) fn host<R>(f: impl FnOnce() -> R) -> R {
    let _host = within(Kind::Host);
    f()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;

    fn stage_some() -> bool {
        STAGE.with(|s| s.borrow().is_some())
    }

    #[test]
    fn connect_mid_submission_leaves_stage_empty_without_borrowing() {
        if !larp_tracy::ON {
            let opened = submission();
            assert!(!opened.owns && !opened.prev_owned && opened.zone.is_none());
            return;
        }
        STAGE.with(|s| {
            let _borrowed = s.borrow_mut();
            let opened = submission_if(false, || panic!("sub"), || panic!("lock"));
            assert!(!opened.owns && !opened.prev_owned);
            assert!(opened.zone.is_none() && opened.outer.is_none());
            assert!(!OWNED.with(Cell::get));

            to_if(true, || panic!("must not open stage without owning scope"));
            assert!(!OWNED.with(Cell::get));

            let inner = enter_if(false, || panic!("enter"));
            assert!(!inner.owns && !inner.prev_owned);
            drop(inner);
            drop(opened);
            assert!(!OWNED.with(Cell::get));
        });
    }

    #[test]
    fn disconnect_mid_submission_drops_stale_stage_and_cleans_on_drop() {
        if !larp_tracy::ON {
            return;
        }
        let opens = Cell::new(0usize);
        let opened = submission_if(
            true,
            || {
                opens.set(opens.get() + 1);
                Zone::off()
            },
            || {
                opens.set(opens.get() + 1);
                Zone::off()
            },
        );
        assert_eq!(opens.get(), 2);
        assert!(opened.owns && !opened.prev_owned && opened.zone.is_some());
        assert!(OWNED.with(Cell::get) && stage_some());

        to_if(false, || panic!("must not open stage while disconnected"));
        assert!(!stage_some(), "stale stage must be dropped on disconnect");
        assert!(OWNED.with(Cell::get));

        drop(opened);
        assert!(!OWNED.with(Cell::get) && !stage_some());

        // Also clean up if drop occurs directly after disconnect without another `to`.
        let direct = submission_if(true, Zone::off, Zone::off);
        assert!(stage_some() && OWNED.with(Cell::get));
        drop(direct);
        assert!(!stage_some() && !OWNED.with(Cell::get));
    }

    #[test]
    fn nested_disconnect_and_reconnect_preserves_outer_stage() {
        if !larp_tracy::ON {
            return;
        }
        let outer = submission_if(true, Zone::off, Zone::off);
        assert!(stage_some() && OWNED.with(Cell::get));

        let disconnected_inner = enter_if(false, || panic!("must not open while disconnected"));
        assert!(!disconnected_inner.owns && disconnected_inner.prev_owned);
        assert!(!OWNED.with(Cell::get) && stage_some());

        // Reconnect inside the non-owning inner scope must not touch outer's STAGE.
        to_if(true, || panic!("non-owning scope must not replace outer stage"));
        assert!(!OWNED.with(Cell::get) && stage_some());

        // Even a new connected inner scope inside the disconnected one restores cleanly.
        let nested_connected = enter_if(true, Zone::off);
        assert!(nested_connected.owns && !nested_connected.prev_owned);
        assert!(nested_connected.outer.is_some() && !stage_some());
        assert!(OWNED.with(Cell::get));
        to_if(true, Zone::off);
        assert!(stage_some());
        drop(nested_connected);
        assert!(!OWNED.with(Cell::get) && stage_some());

        drop(disconnected_inner);
        assert!(OWNED.with(Cell::get) && stage_some());

        let mut outer_to_called = false;
        to_if(true, || {
            outer_to_called = true;
            Zone::off()
        });
        assert!(outer_to_called && stage_some());

        drop(outer);
        assert!(!OWNED.with(Cell::get) && !stage_some());
    }
}
