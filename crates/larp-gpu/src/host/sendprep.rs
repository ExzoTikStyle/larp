//! Group-wise submission pipelining (`sendprep`): splits a large title
//! submission's command lists at safe closed prefix boundaries so each group
//! goes to the host GPU queue as soon as it is prepared while the CPU prepares
//! the next group in parallel.
//!
//! Planning and all groups execute under a single `host.submitted` lock hold so
//! no other submission path (`drain_held`, `execute_own`, `watch_values`, or the
//! other queue) can interleave between groups or invalidate the `LINE` snapshot.
//!
//! A cut between `lists[..j]` and `lists[j..]` is taken only when the suffix
//! cannot invalidate or depend on the prefix's preparation:
//! - No `Step::Run` (arbitrary title memory write) in the suffix;
//! - No title buffer copy (`Step::Copy`) in the suffix overlapping any
//!   `watch::PAGE`-aligned range read by the prefix;
//! - No read in the suffix overlapping any `watch::PAGE`-aligned write (GPU
//!   write, readback, or in-flight card copy) produced by the prefix (with
//!   same-copy refreshes distinguished via `touches_other`);
//! - No non-carded `Shadow` refreshed in both the prefix and the suffix
//!   (preventing write-after-read into host-readable shadow memory while the
//!   prefix is still executing on the GPU).

use crate::object::This;

/// Number of target groups for a large submission (2 groups -> single cut at 50%
/// weight, balancing CPU/GPU overlap against per-group pre-submission overhead).
const PARTS: usize = 2;
/// Minimum total submission weight before splitting is worthwhile on `> 16T` CPUs.
const MIN_WEIGHT: u64 = 96;
/// Minimum total submission weight on `<= 16T` CPUs to avoid over-splitting
/// submissions while CPU-bound.
const MIN_WEIGHT_LOW_CPU: u64 = 512;
/// Logical CPU threshold at or below which [`MIN_WEIGHT_LOW_CPU`] applies.
const LOW_CPU_THRESHOLD: usize = 16;

/// Returns the minimum submission weight required before splitting for a host
/// with `logical_cpus` logical CPUs (`512` for `<= 16`, `96` for `> 16`).
pub(crate) const fn min_weight_for_cpus(logical_cpus: usize) -> u64 {
    if logical_cpus <= LOW_CPU_THRESHOLD {
        MIN_WEIGHT_LOW_CPU
    } else {
        MIN_WEIGHT
    }
}

fn min_weight() -> u64 {
    static MIN: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *MIN.get_or_init(|| min_weight_for_cpus(crate::work_queue::available_parallelism()))
}

/// Host lists in flight from which a submission is sent whole: the card has
/// that much to run before it gets here, so handing it the first group early
/// cannot keep it busy, and planning the cut is work on top.
const SPLIT_IN_FLIGHT_MAX: usize = 32;
/// Maximum failed cut checks before sending the remainder as one group.
const MAX_TRIES: usize = 4;

const K_REFRESH: u8 = 0;
const K_COPY: u8 = 1;
const K_FILL: u8 = 2;
const K_HOST: u8 = 3;

/// Aligns `[from, to)` outward to `crate::watch::PAGE` (64 KiB) boundaries so
/// overlap checks match the page granularity of `watch` / `Shadow::copy_stale`.
#[inline]
fn page_align(from: usize, to: usize) -> (usize, usize) {
    let page = crate::watch::PAGE;
    let mask = page - 1;
    let a = from & !mask;
    let b = to.saturating_add(mask) & !mask;
    (a, b.max(a))
}

#[derive(Default)]
struct Summary {
    weight: u64,
    /// A step that may write title memory anywhere (`Step::Run`).
    run: bool,
    /// What its steps read: `(copy_ptr for Refresh/Exact else 0, from, to, kind)` (page-aligned).
    reads: Vec<(usize, usize, usize, u8)>,
    /// What it writes for later preparation to see: `(owner_copy_ptr else 0, from, to)` (page-aligned).
    writes: Vec<(usize, usize, usize)>,
    /// Title memory ranges its buffer copies write: `(from, to)` (page-aligned).
    title_writes: Vec<(usize, usize)>,
    /// Non-carded `Shadow` pointers refreshed in this list (cannot be refreshed
    /// again in a later group while the earlier group is still reading them).
    non_carded_refreshes: Vec<usize>,
}

fn summary(
    hosts: &[&super::HostList],
    line: Option<(&[(usize, usize)], &[(usize, usize, usize)])>,
) -> Summary {
    use super::Step;
    let mut s = Summary::default();
    for h in hosts {
        let d = h.deferred();
        s.weight += 1;
        for step in &d.copies {
            s.weight += 1;
            match step {
                &Step::Copy(dst, src, len, _) => {
                    s.weight += (len >> 16) as u64;
                    let src_end = src.saturating_add(len);
                    let dst_end = dst.saturating_add(len);
                    let (sa, sb) = page_align(src, src_end);
                    let (da, db) = page_align(dst, dst_end);
                    s.reads.push((0, sa, sb, K_COPY));
                    s.reads.push((0, da, db, K_COPY));
                    s.title_writes.push((da, db));
                    if let Some((w, _)) = line
                        && (super::touches(w, src, src_end) || super::touches(w, dst, dst_end))
                    {
                        s.writes.push((0, da, db));
                    }
                }
                &Step::Fill(_, src, len, _) => {
                    s.weight += (len >> 16) as u64;
                    let (sa, sb) = page_align(src, src.saturating_add(len));
                    s.reads.push((0, sa, sb, K_FILL));
                }
                &Step::HostRead(src, len, _) => {
                    let (sa, sb) = page_align(src, src.saturating_add(len));
                    s.reads.push((0, sa, sb, K_HOST));
                }
                Step::Refresh(copy, address, len, _) | Step::Exact(copy, address, len, _) => {
                    let (from, to) = (*address, address.saturating_add(*len));
                    let (pa, pb) = page_align(from, to);
                    let mine = std::sync::Arc::as_ptr(copy) as usize;
                    s.reads.push((mine, pa, pb, K_REFRESH));
                    if !copy.carded() && !s.non_carded_refreshes.contains(&mine) {
                        s.non_carded_refreshes.push(mine);
                    }
                    if matches!(step, Step::Refresh(..))
                        && let Some((w, by)) = line
                        && super::touches_other(w, by, mine, from, to)
                    {
                        for &(o, a, b) in by.iter().filter(|&&(o, a, b)| o != mine && a < to && from < b) {
                            let (oa, ob) = page_align(a.max(from), b.min(to));
                            s.writes.push((o, oa, ob));
                        }
                    }
                }
                Step::GpuWrite(copy, address, len) => {
                    let (wa, wb) = page_align(*address, address.saturating_add(*len));
                    s.writes.push((std::sync::Arc::as_ptr(copy) as usize, wa, wb));
                }
                Step::Run(_) => s.run = true,
                Step::Host(_) => {}
            }
        }
        for &(_, at, [row, rows, pitch]) in d.backs.iter() {
            if row > 0 && rows > 0 {
                let span = rows.saturating_sub(1).saturating_mul(pitch).saturating_add(row);
                let (ba, bb) = page_align(at, at.saturating_add(span));
                s.writes.push((0, ba, bb));
            }
        }
    }
    s
}

#[derive(Default)]
struct Prefix {
    written: Vec<(usize, usize)>,
    by_copy: Vec<(usize, usize, usize)>,
    read: Vec<(usize, usize)>,
    non_carded_refreshes: Vec<usize>,
}

impl Prefix {
    fn take(&mut self, s: &Summary) {
        super::join_ranges(&mut self.written, s.writes.iter().map(|&(_, a, b)| (a, b)));
        super::join_copy_ranges(&mut self.by_copy, s.writes.iter().copied());
        super::join_ranges(&mut self.read, s.reads.iter().map(|&(_, a, b, _)| (a, b)));
        for &copy in &s.non_carded_refreshes {
            if !self.non_carded_refreshes.contains(&copy) {
                self.non_carded_refreshes.push(copy);
            }
        }
    }
}

/// Whether `[from, to)` of `copy` overlaps a prefix write belonging to `copy`
/// itself.
fn touches_same(by_copy: &[(usize, usize, usize)], copy: usize, from: usize, to: usize) -> bool {
    copy != 0
        && from < to
        && by_copy
            .iter()
            .any(|&(owner, a, b)| owner == copy && a < to && b > from)
}

/// Returns `true` if `rest` is closed against `p` (safe to cut before `rest`).
fn is_cut_safe(p: &Prefix, rest: &[Summary]) -> bool {
    if rest.iter().any(|s| s.run) {
        return false;
    }
    if !p.non_carded_refreshes.is_empty()
        && rest
            .iter()
            .flat_map(|s| s.non_carded_refreshes.iter())
            .any(|copy| p.non_carded_refreshes.contains(copy))
    {
        return false;
    }
    if rest.iter().flat_map(|s| s.title_writes.iter()).any(|&(a, b)| super::touches(&p.read, a, b)) {
        return false;
    }
    if p.written.is_empty() {
        return true;
    }
    // Page-aligned per-shadow refresh envelopes across the suffix (`(copy, min, max, count)`),
    // matching `Batch::add`'s `[min(from), max(to)]` widening.
    // - Cross-copy (`touches_other`): any suffix refresh envelope meeting a
    //   prefix write of *another* shadow or read-back blocks the cut.
    // - Same-copy (`touches_same`): a single same-copy refresh is safe, but a
    //   *widened* envelope (`count > 1`) spanning across a prefix `GpuWrite` of
    //   that same shadow would cause `Batch::update` to re-upload the intermediate
    //   stale host page over the bytes the prefix GPU write just produced.
    let mut envelopes: Vec<(usize, usize, usize, usize)> = Vec::new();
    for s in rest {
        for &(copy, a, b, kind) in &s.reads {
            if kind == K_REFRESH {
                if let Some(entry) = envelopes.iter_mut().find(|e| e.0 == copy) {
                    entry.1 = entry.1.min(a);
                    entry.2 = entry.2.max(b);
                    entry.3 += 1;
                } else {
                    envelopes.push((copy, a, b, 1));
                }
            }
        }
    }
    for &(copy, ea, eb, count) in &envelopes {
        if super::touches_other(&p.written, &p.by_copy, copy, ea, eb) {
            return false;
        }
        if count > 1 && touches_same(&p.by_copy, copy, ea, eb) {
            return false;
        }
    }
    for s in rest {
        for &(_, a, b, kind) in &s.reads {
            if kind != K_REFRESH && super::touches(&p.written, a, b) {
                return false;
            }
        }
    }
    true
}

/// Computes group boundaries `[0, ..., sums.len()]` for `sums` when total
/// weight reaches `min_weight`.
fn plan_bounds(sums: &[Summary], min_weight: u64) -> Vec<usize> {
    let n = sums.len();
    if n < 2 {
        return vec![0, n];
    }
    let total: u64 = sums.iter().map(|s| s.weight).sum();
    if total < min_weight {
        return vec![0, n];
    }
    let targets: [u64; PARTS - 1] = [total >> 1];
    let mut bounds = vec![0];
    let mut t = 0;
    let mut weight = 0u64;
    let mut prefix = Prefix::default();
    let mut tries = 0;
    for j in 1..n {
        weight += sums[j - 1].weight;
        prefix.take(&sums[j - 1]);
        if t >= targets.len() {
            break;
        }
        if weight < targets[t] {
            continue;
        }
        if is_cut_safe(&prefix, &sums[j..]) {
            bounds.push(j);
            while t < targets.len() && weight >= targets[t] {
                t += 1;
            }
        } else {
            tries += 1;
            if tries >= MAX_TRIES {
                break;
            }
        }
    }
    bounds.push(n);
    bounds
}

/// Diagnostic-only count of submissions sent whole for [`SPLIT_IN_FLIGHT_MAX`],
/// since the last report.
#[cfg(feature = "diagnostics")]
static SENT_WHOLE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// [`SENT_WHOLE`], taken for the report.
#[cfg(feature = "diagnostics")]
pub(super) fn take_sent_whole() -> u64 {
    SENT_WHOLE.swap(0, std::sync::atomic::Ordering::Relaxed)
}

#[cfg(not(feature = "diagnostics"))]
pub(super) fn take_sent_whole() -> u64 {
    0
}

/// Whether planning a cut is worth it with `in_flight` host lists ahead of
/// the submission: not asked when the card has plenty to run.
fn worth_planning(in_flight: usize) -> bool {
    if in_flight >= SPLIT_IN_FLIGHT_MAX {
        #[cfg(feature = "diagnostics")]
        SENT_WHOLE.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        return false;
    }
    true
}

/// Whether the host lists `hosts` together reach `min_weight`: no further
/// list is asked for once they do. The collected views are reused for the
/// summary pass, avoiding a second allocation and traversal.
fn reaches_min_weight(hosts: &[Vec<&super::HostList>], min_weight: u64) -> bool {
    let mut weight = 0u64;
    for group in hosts {
        for h in group {
            let d = h.deferred();
            weight += 1 + d.copies.len() as u64;
            if weight >= min_weight {
                return true;
            }
            for step in &d.copies {
                match step {
                    &super::Step::Copy(_, _, len, _) | &super::Step::Fill(_, _, len, _) => {
                        weight += (len >> 16) as u64;
                        if weight >= min_weight {
                            return true;
                        }
                    }
                    _ => {}
                }
            }
        }
    }
    false
}

/// Splits `lists` into safe closed groups when worthwhile and sends each group
/// atomically under a single `host.submitted` lock hold via `execute_late_locked`.
pub(crate) fn execute(host: &super::Host, lists: &[This], queue: usize) {
    let mut evicted = super::RecycledBindBuffers::default();
    host.send_late(queue, &mut evicted, |submitted, evicted| {
        execute_locked(host, submitted, evicted, lists, queue)
    });
    drop(evicted);
}

fn execute_locked(
    host: &super::Host,
    submitted: &mut super::LockedSubmission<'_>,
    evicted: &mut super::RecycledBindBuffers,
    lists: &[This],
    queue: usize,
) -> usize {
    let n = lists.len();
    if n < 2
        || (1..n).any(|i| !lists[i].is_null() && lists[..i].contains(&lists[i]))
        || !worth_planning(super::in_flight_lists())
    {
        let (taken, order) = crate::list::detach(lists);
        return host.execute_late_locked(submitted, evicted, taken, order, queue, [0; 2]);
    }
    let threshold = min_weight();
    // Collect each title list's host views once: the weight pre-check and
    // summary pass share them, while the in-flight fast path above allocates none.
    let hosts: Vec<Vec<&super::HostList>> = lists
        .iter()
        .map(|&l| crate::list::host_lists_of(l))
        .collect();
    if !reaches_min_weight(&hosts, threshold) {
        drop(hosts);
        let (taken, order) = crate::list::detach(lists);
        return host.execute_late_locked(submitted, evicted, taken, order, queue, [0; 2]);
    }
    let (written, by_copy) = {
        let line = super::line();
        (line.written.clone(), line.by_copy.clone())
    };
    let sums: Vec<Summary> = hosts
        .iter()
        .map(|h| summary(h, Some((&written, &by_copy))))
        .collect();
    // Drop borrowed host lists before any group is detached.
    drop(hosts);
    let bounds = plan_bounds(&sums, threshold);
    execute_groups(
        submitted,
        &bounds,
        super::SubmissionPrep::next_group,
        super::SubmissionPrep::end_empty,
        |submitted, range| {
            let (taken, order) = crate::list::detach(&lists[range]);
            host.execute_late_locked(submitted, evicted, taken, order, queue, [0; 2])
        },
    )
}

fn execute_groups(
    submitted: &mut super::LockedSubmission<'_>,
    bounds: &[usize],
    mut begin: impl FnMut() -> super::SubmissionPrep,
    mut end_empty: impl FnMut(super::SubmissionPrep),
    mut detach_and_send: impl FnMut(&mut super::LockedSubmission<'_>, std::ops::Range<usize>) -> usize,
) -> usize {
    let mut total_lists = 0;
    for pair in bounds.windows(2) {
        // The first nonempty group owns the sweep, lock and planning time.
        // Later groups start after the previous join, before detaching.
        let next_group = total_lists != 0;
        if next_group {
            submitted.prep = begin();
        }
        let sent = detach_and_send(submitted, pair[0]..pair[1]);
        // submit_locked closes nonempty groups. send_late closes an
        // entirely empty submission, including any leading empty groups.
        if next_group && sent == 0 {
            end_empty(submitted.prep);
        }
        total_lists += sent;
    }
    total_lists
}

#[cfg(test)]
mod preparing_tests {
    use super::super::{LockedSubmission, SubmissionPrep};
    use std::cell::Cell;
    use std::sync::Mutex;
    use std::time::{Duration, Instant};

    #[test]
    fn split_diagnostics_bracket_detach_even_when_the_group_is_empty() {
        let called = Instant::now();
        let at = |us| called + Duration::from_micros(us);
        for counts in [[1, 2], [1, 0], [0, 2], [0, 0]] {
            let lock = Mutex::new([0; 2]);
            let mut submission = LockedSubmission {
                submitted: super::super::lock_submitted(&lock),
                prep: SubmissionPrep::new(called).acquired(at(2), at(5)),
            };
            // lock_submission already began the first interval. Only the
            // host send and the diagnostic clock are simulated here.
            let entered = Cell::new(Some(at(2)));
            let clock = Cell::new(at(5));
            let mut empty_ends = 0;
            let sent = super::execute_groups(
                &mut submission,
                &[0, 1, 2],
                || {
                    assert_eq!(entered.replace(Some(clock.get())), None);
                    SubmissionPrep::new(clock.get())
                },
                |prep| {
                    assert_eq!(entered.take(), Some(at(10)));
                    assert_eq!(prep.diagnostic_us(clock.get()), (0, 30));
                    empty_ends += 1;
                },
                |submitted, range| {
                    let later = range.start == 1 && counts[0] != 0;
                    assert_eq!(entered.get(), Some(if later { at(10) } else { at(2) }));
                    clock.set(if range.start == 0 { at(10) } else { at(40) });
                    let n = counts[range.start];
                    if n == 0 {
                        let (_, order) = crate::list::detach(&[std::ptr::null()]);
                        return order.len();
                    }
                    if later {
                        assert_eq!(submitted.prep.diagnostic_us(at(42)), (0, 32));
                        assert_eq!(submitted.prep.preparing_us(at(45)), 35);
                    }
                    entered.set(None); // submit_locked ends a nonempty group.
                    n
                },
            );
            assert_eq!(sent, counts[0] + counts[1]);
            assert_eq!(empty_ends, usize::from(counts == [1, 0]));
            // Only an entirely empty submission is left for send_late.
            assert_eq!(entered.get().is_some(), sent == 0);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{
        K_COPY, K_REFRESH, MIN_WEIGHT, SPLIT_IN_FLIGHT_MAX, Summary, min_weight_for_cpus,
        page_align, plan_bounds, worth_planning,
    };

    #[test]
    fn a_card_with_enough_to_run_gets_the_submission_whole_without_planning() {
        for in_flight in [SPLIT_IN_FLIGHT_MAX, SPLIT_IN_FLIGHT_MAX + 1, usize::MAX] {
            assert!(!worth_planning(in_flight));
        }
    }

    #[test]
    fn below_the_limit_planning_remains_worthwhile() {
        for in_flight in [0, SPLIT_IN_FLIGHT_MAX - 1] {
            assert!(worth_planning(in_flight));
        }
    }

    /// A cut is the first safe place with half of the weight before it,
    /// whatever follows it; a cut refused there is tried again behind the
    /// next list.
    #[test]
    fn the_cut_is_the_first_safe_place_past_half_the_weight() {
        let of = |weights: &[u64]| -> Vec<Summary> {
            weights.iter().map(|&weight| Summary { weight, ..Default::default() }).collect()
        };
        assert_eq!(plan_bounds(&of(&[100, 1, 1, 1]), MIN_WEIGHT), [0, 1, 4]);
        assert_eq!(plan_bounds(&of(&[1, 1, 1, 100]), MIN_WEIGHT), [0, 4]);
        assert_eq!(plan_bounds(&of(&[60, 60, 1, 1, 1, 1]), MIN_WEIGHT), [0, 2, 6]);
        assert_eq!(plan_bounds(&of(&[40, 40, 10]), MIN_WEIGHT), [0, 3]);
        // The first place with enough before it is refused: the second list
        // may write anywhere. The next one is taken.
        let mut refused = of(&[90, 30, 30, 20]);
        refused[1].run = true;
        assert_eq!(plan_bounds(&refused, MIN_WEIGHT), [0, 2, 4]);
    }

    #[test]
    fn splits_independent_heavy_lists_into_groups() {
        let sums: Vec<Summary> = (0..8)
            .map(|_| Summary { weight: 20, ..Default::default() })
            .collect();
        let bounds = plan_bounds(&sums, MIN_WEIGHT);
        assert_eq!(bounds, vec![0, 4, 8]);
    }

    #[test]
    fn refuses_cut_when_suffix_has_run_or_overlapping_write() {
        // Suffix with `Step::Run` blocks all cuts before it.
        let mut sums: Vec<Summary> = (0..8)
            .map(|_| Summary { weight: 20, ..Default::default() })
            .collect();
        sums[7].run = true;
        assert_eq!(plan_bounds(&sums, MIN_WEIGHT), vec![0, 8]);

        // Suffix title write overlapping prefix read (even on different bytes
        // within the same 64 KiB watch::PAGE) blocks the cut.
        let mut sums2: Vec<Summary> = (0..4)
            .map(|_| Summary { weight: 32, ..Default::default() })
            .collect();
        let (ra, rb) = page_align(0x10_0000, 0x10_0100);
        let (wa, wb) = page_align(0x10_8000, 0x10_8100);
        sums2[0].reads.push((0, ra, rb, K_COPY));
        sums2[3].title_writes.push((wa, wb));
        assert_eq!(plan_bounds(&sums2, MIN_WEIGHT), vec![0, 4]);

        // Suffix refresh of another copy overlapping prefix GPU write blocks cut,
        // while same-copy refresh (carded) allows cut.
        let mut sums3: Vec<Summary> = (0..4)
            .map(|_| Summary { weight: 32, ..Default::default() })
            .collect();
        sums3[0].writes.push((0xAAA, 0x40000, 0x50000));
        sums3[3].reads.push((0xBBB, 0x40000, 0x50000, K_REFRESH));
        assert_eq!(plan_bounds(&sums3, MIN_WEIGHT), vec![0, 4]);

        sums3[3].reads[0].0 = 0xAAA;
        assert!(plan_bounds(&sums3, MIN_WEIGHT).len() > 2);

        // Non-carded shadow refreshed in both prefix and suffix blocks the cut
        // (prevents WAR into host-readable shadow memory while prefix runs on GPU).
        let mut sums4: Vec<Summary> = (0..4)
            .map(|_| Summary { weight: 32, ..Default::default() })
            .collect();
        sums4[0].non_carded_refreshes.push(0xCCC);
        sums4[3].non_carded_refreshes.push(0xCCC);
        assert_eq!(plan_bounds(&sums4, MIN_WEIGHT), vec![0, 4]);
    }

    #[test]
    fn refuses_cut_when_disjoint_suffix_refreshes_envelope_covers_prefix_write() {
        // Kronik19's exact same-copy envelope case:
        // - Prefix list 0: Step::GpuWrite(S, 0x40000..0x50000)
        // - Suffix list 2: Step::Refresh(S, 0x30000..0x31000) and Step::Refresh(S, 0x60000..0x61000)
        // Neither suffix refresh touches [0x40000..0x50000) on its own, but
        // `Batch::add` widens S's refresh to [0x30000..0x61000), which covers
        // the prefix write. Both cuts before list 2 (`j = 1` and `j = 2`) must
        // be refused.
        let mut sums: Vec<Summary> = (0..3)
            .map(|_| Summary { weight: 32, ..Default::default() })
            .collect();
        sums[0].writes.push((0xAAA, 0x40000, 0x50000));
        sums[1].reads.push((0xAAA, 0x30000, 0x31000, K_REFRESH));
        sums[2].reads.push((0xAAA, 0x30000, 0x31000, K_REFRESH));
        sums[2].reads.push((0xAAA, 0x60000, 0x61000, K_REFRESH));

        let mut p1 = super::Prefix::default();
        p1.take(&sums[0]);
        assert!(!super::is_cut_safe(&p1, &sums[1..]));

        p1.take(&sums[1]);
        assert!(!super::is_cut_safe(&p1, &sums[2..]));
        assert_eq!(plan_bounds(&sums, MIN_WEIGHT), vec![0, 3]);

        // Cross-copy envelope case: S_a written in prefix at [0x40000..0x50000),
        // S_b refreshed in suffix at [0x30000..0x31000) and [0x60000..0x61000).
        let mut cross: Vec<Summary> = (0..2)
            .map(|_| Summary { weight: 64, ..Default::default() })
            .collect();
        cross[0].writes.push((0xAAA, 0x40000, 0x50000));
        cross[1].reads.push((0xBBB, 0x30000, 0x31000, K_REFRESH));
        cross[1].reads.push((0xBBB, 0x60000, 0x61000, K_REFRESH));
        assert_eq!(plan_bounds(&cross, MIN_WEIGHT), vec![0, 2]);
    }

    #[test]
    fn min_weight_for_cpus_raises_threshold_on_sixteen_or_fewer_threads() {
        for cpus in [0, 1, 4, 8, 12, 16] {
            assert_eq!(min_weight_for_cpus(cpus), 512, "cpus={cpus}");
        }
        for cpus in [17, 24, 32, 64] {
            assert_eq!(min_weight_for_cpus(cpus), 96, "cpus={cpus}");
        }

        // A 160-weight submission splits on >16T CPUs (threshold 96) but stays
        // unsplit on <=16T CPUs (threshold 512); a 512-weight submission splits on both.
        let medium: Vec<Summary> = (0..8)
            .map(|_| Summary { weight: 20, ..Default::default() })
            .collect();
        assert_eq!(plan_bounds(&medium, min_weight_for_cpus(16)), vec![0, 8]);
        assert_eq!(plan_bounds(&medium, min_weight_for_cpus(24)), vec![0, 4, 8]);

        let heavy: Vec<Summary> = (0..8)
            .map(|_| Summary { weight: 64, ..Default::default() })
            .collect();
        assert_eq!(plan_bounds(&heavy, min_weight_for_cpus(16)), vec![0, 4, 8]);
    }
}
