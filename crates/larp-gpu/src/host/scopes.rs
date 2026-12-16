//! The ExecuteCommandLists calls inside a submission's existing fence groups.

#[derive(Default)]
pub(super) struct Scopes {
    named: super::FastMap<usize, bool>,
    /// An earlier list in the current `ExecuteCommandLists` scope read ray
    /// reconstruction's shared guides (which NGX or a copy may promote from
    /// `COMMON` via legacy state rules), so a subsequent conversion's enhanced
    /// barrier on those guides must start a new `ExecuteCommandLists` call
    /// after implicit state decay returns them to `COMMON`.
    rr_guides: bool,
    cuts: Vec<usize>,
}

impl Scopes {
    pub(super) fn end(&mut self) {
        self.named.clear();
        self.rr_guides = false;
    }

    #[cfg(test)]
    pub(super) fn title(
        &mut self,
        first: usize,
        named: impl IntoIterator<Item = (usize, [bool; 2]), IntoIter: Clone>,
    ) {
        self.title_with_rr(first, named, false, false);
    }

    /// As [`Scopes::title`], for a list that may record an inline ray
    /// reconstruction conversion (`rr_inline`) or consume ray reconstruction's
    /// shared guides (`rr_used`, whether converted inline or in a prelude).
    pub(super) fn title_with_rr(
        &mut self,
        first: usize,
        named: impl IntoIterator<Item = (usize, [bool; 2]), IntoIter: Clone>,
        rr_inline: bool,
        rr_used: bool,
    ) {
        let uses = named
            .into_iter()
            .map(|(copy, [before, after])| (copy, before, after));
        if rr_inline && self.rr_guides {
            self.cuts.push(first);
            self.named.clear();
            self.rr_guides = false;
            let _ = crate::barriers::scope_cut(&mut self.named, uses);
        } else if crate::barriers::scope_cut(&mut self.named, uses) {
            self.cuts.push(first);
            self.rr_guides = false;
        }
        if rr_used {
            self.rr_guides = true;
        }
    }

    pub(super) fn copyback<T>(
        &mut self,
        lists: &mut Vec<T>,
        list: T,
        sources: &[(usize, bool, bool)],
    ) {
        if crate::barriers::scope_cut(&mut self.named, sources.iter().copied()) {
            self.cuts.push(lists.len());
            self.rr_guides = false;
        }
        lists.push(list);
    }

    /// Ray reconstruction's conversion `list` ahead of a title list, which
    /// reads `sources`: as [`Scopes::copyback`], cut from lists that leave
    /// one of them without a sync, and cut from any earlier list in this
    /// scope that consumed the shared guides so their legacy read state decays
    /// back to `COMMON` before the enhanced barrier. The title list behind it
    /// is cut from it by [`Scopes::title_with_rr`] where that takes one of
    /// them without a sync.
    pub(super) fn rr_prelude<T>(
        &mut self,
        lists: &mut Vec<T>,
        list: T,
        sources: &[(usize, bool, bool)],
    ) {
        if self.rr_guides {
            self.cuts.push(lists.len());
            self.named.clear();
            self.rr_guides = false;
            let _ = crate::barriers::scope_cut(&mut self.named, sources.iter().copied());
            lists.push(list);
            return;
        }
        self.copyback(lists, list, sources);
    }

    pub(super) fn execute<T>(&self, lists: &[T], base: usize, mut call: impl FnMut(&[T])) {
        let mut from = 0;
        for &cut in &self.cuts {
            let at = cut.saturating_sub(base).min(lists.len());
            if at > from {
                call(&lists[from..at]);
                from = at;
            }
        }
        if from < lists.len() {
            call(&lists[from..]);
        }
    }
}

pub(super) fn fence_groups<T, E>(
    lists: &[T],
    ends: &[usize],
    mut send: impl FnMut(&[T], usize, bool) -> Result<u64, E>,
) -> Result<(Vec<u64>, u64), E> {
    let mut marks = Vec::with_capacity(ends.len());
    let mut start = 0;
    for &end in ends {
        marks.push(send(&lists[start..end], start, false)?);
        start = end;
    }
    Ok((marks, send(&lists[start..], start, true)?))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Debug, PartialEq)]
    enum Event {
        Execute(Vec<&'static str>),
        Signal(u64),
    }

    fn submit(
        scopes: &Scopes,
        lists: &[&'static str],
        ends: &[usize],
    ) -> (Vec<Event>, Vec<u64>, u64) {
        let mut events = Vec::new();
        let mut fence = 40;
        let (marks, last) = fence_groups(lists, ends, |group, base, _last| {
            scopes.execute(group, base, |call| {
                events.push(Event::Execute(call.to_vec()))
            });
            fence += 1;
            events.push(Event::Signal(fence));
            Ok::<_, std::convert::Infallible>(fence)
        })
        .unwrap();
        (events, marks, last)
    }

    #[test]
    fn barriers_cut_a_shader_read_without_a_barrier_before_sync_none() {
        use Event::*;
        let mut scopes = Scopes::default();
        // Only the keys from HostList::uses; no title barrier in the first list.
        scopes.title(0, [(7, [false; 2])]);
        scopes.title(1, [(7, [true, false])]);
        assert_eq!(
            submit(&scopes, &["shader read", "from undefined"], &[]),
            (
                vec![
                    Execute(vec!["shader read"]),
                    Execute(vec!["from undefined"]),
                    Signal(41)
                ],
                vec![],
                41,
            )
        );
    }

    #[test]
    fn barriers_do_not_split_work_for_an_access_before_a_group_fence() {
        use Event::*;
        let mut scopes = Scopes::default();
        scopes.title(0, [(7, [false; 2])]);
        scopes.end();
        scopes.title(1, [(8, [false; 2])]);
        scopes.title(2, [(7, [true, false])]);
        assert_eq!(
            submit(&scopes, &["read", "unrelated", "from undefined"], &[1]),
            (
                vec![
                    Execute(vec!["read"]),
                    Signal(41),
                    Execute(vec!["unrelated", "from undefined"]),
                    Signal(42)
                ],
                vec![41],
                42,
            )
        );
    }

    #[test]
    fn barriers_cut_around_a_conversion_where_a_list_discards_its_source() {
        use Event::*;
        let submitted = |before: [bool; 2], after: [bool; 2]| {
            let mut scopes = Scopes::default();
            let mut lists = vec!["draws"];
            scopes.title(0, [(7, before)]);
            scopes.rr_prelude(&mut lists, "conversion", &[(7, false, false)]);
            let start = lists.len();
            lists.extend(["fills", "dispatch"]);
            scopes.title(start, [(7, after)]);
            submit(&scopes, &lists, &[]).0
        };
        assert_eq!(
            submitted([false; 2], [false; 2]),
            [
                Execute(vec!["draws", "conversion", "fills", "dispatch"]),
                Signal(41)
            ]
        );
        // The dispatch's list discards the target: the fills stay with it.
        assert_eq!(
            submitted([false; 2], [true, false]),
            [
                Execute(vec!["draws", "conversion"]),
                Execute(vec!["fills", "dispatch"]),
                Signal(41)
            ]
        );
        // The list ahead leaves the target without a sync.
        assert_eq!(
            submitted([false, true], [false; 2]),
            [
                Execute(vec!["draws"]),
                Execute(vec!["conversion", "fills", "dispatch"]),
                Signal(41)
            ]
        );
    }

    #[test]
    fn barriers_cut_between_two_rr_conversions_in_one_submission() {
        use Event::*;
        // Prelude + prelude: cut right before the second prelude so the shared
        // guides decay from legacy read state back to COMMON.
        let mut scopes = Scopes::default();
        let mut lists = vec!["draws_a"];
        scopes.title(0, [(7, [false; 2])]);
        scopes.rr_prelude(&mut lists, "conv_1", &[(7, false, false)]);
        let start = lists.len();
        lists.push("dispatch_1");
        scopes.title_with_rr(start, [], false, true);
        let between = lists.len();
        lists.push("between");
        scopes.title(between, [(8, [false; 2])]);
        scopes.rr_prelude(&mut lists, "conv_2", &[]);
        let start2 = lists.len();
        lists.push("dispatch_2");
        scopes.title_with_rr(start2, [], false, true);
        assert_eq!(
            submit(&scopes, &lists, &[]).0,
            [
                Execute(vec!["draws_a", "conv_1", "dispatch_1", "between"]),
                Execute(vec!["conv_2", "dispatch_2"]),
                Signal(41)
            ]
        );

        // Inline + inline: cut right before the second inline conversion.
        let mut scopes = Scopes::default();
        let lists = vec!["inline_1", "between", "inline_2"];
        scopes.title_with_rr(0, [], true, true);
        scopes.title(1, []);
        scopes.title_with_rr(2, [], true, true);
        assert_eq!(
            submit(&scopes, &lists, &[]).0,
            [
                Execute(vec!["inline_1", "between"]),
                Execute(vec!["inline_2"]),
                Signal(41)
            ]
        );

        // A single RR dispatch produces zero extra cuts.
        let mut scopes = Scopes::default();
        let mut lists = vec!["draws"];
        scopes.title(0, [(7, [false; 2])]);
        scopes.rr_prelude(&mut lists, "conv", &[(7, false, false)]);
        let start = lists.len();
        lists.push("dispatch");
        scopes.title_with_rr(start, [], false, true);
        assert_eq!(
            submit(&scopes, &lists, &[]).0,
            [
                Execute(vec!["draws", "conv", "dispatch"]),
                Signal(41)
            ]
        );
    }

    #[test]
    fn barriers_cut_generated_copyback_after_discard_without_moving_fence_marks() {
        use Event::*;
        let mut lists = vec!["value write", "prelude", "discard"];
        let mut scopes = Scopes::default();
        scopes.title(1, [(7, [false, true])]);
        scopes.copyback(&mut lists, "readback", &[(7, true, true)]);
        // The late value write is marked immediately. Neither the cut before
        // the copy nor its return to UNDEFINED adds a signal of its own.
        assert_eq!(
            submit(&scopes, &lists, &[1]),
            (
                vec![
                    Execute(vec!["value write"]),
                    Signal(41),
                    Execute(vec!["prelude", "discard"]),
                    Execute(vec!["readback"]),
                    Signal(42)
                ],
                vec![41],
                42,
            )
        );
        // Synchronous, untimed: only the fence at the end of the submission.
        assert_eq!(
            submit(&scopes, &lists, &[]),
            (
                vec![
                    Execute(vec!["value write", "prelude", "discard"]),
                    Execute(vec!["readback"]),
                    Signal(41)
                ],
                vec![],
                41,
            )
        );
    }
}
