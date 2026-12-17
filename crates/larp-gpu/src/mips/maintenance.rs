//! Once a second while above the actual budget, try to empty whole heaps.
//! The store lock freezes eligibility. Only unused cache entries can go,
//! and no driver calls or GPU waits are needed to identify their heaps.

use std::collections::HashMap;

use super::Store;
use crate::cardmem::Figures;
use crate::texheap::{self, Block};

const SWEEP_MS: u64 = 1000;
const WHOLE_HEAP_MILLI: u64 = 1000;

/// Cached occupancy and store eligibility at the last pressure sweep.
#[derive(Default)]
pub(super) struct Sweep {
    last_sparse: texheap::Sparse,
    next_ms: u64,
    checked_tick: Option<u64>,
}

impl Sweep {
    // Fragmented free bytes can hide a real device deficit. The cache's
    // reserve alone, or an unreported (zero) local budget, must never start
    // a block drain.
    fn due(&mut self, card: Figures, now: impl FnOnce() -> u64) -> Option<u64> {
        if card.budget == 0 || card.used <= card.budget {
            return None;
        }
        let now = now();
        if now < self.next_ms {
            return None;
        }
        self.next_ms = now.saturating_add(SWEEP_MS);
        Some(card.used - card.budget)
    }
}

impl Store {
    /// Drop complete cache-only heaps up to the device deficit.
    pub(super) fn compact(&mut self, frame: u64, card: Figures) -> u64 {
        if self.kept.is_empty() {
            return 0;
        }
        let Some(over) = self.sweep.due(card, crate::host::now_ms) else {
            return 0;
        };
        let Some((draining, changed)) = self.sweep.last_sparse.refresh(WHOLE_HEAP_MILLI) else {
            return 0;
        };
        let need = over.saturating_sub(draining);
        // A newly kept texture can complete a heap even with no pool mutation.
        if need == 0 {
            self.sweep.checked_tick = None;
            return 0;
        }
        if !changed && self.sweep.checked_tick == Some(self.tick) {
            return 0;
        }
        self.sweep.checked_tick = Some(self.tick);
        let kept = self.kept.iter().filter_map(|(&since, name)| {
            let entry = self.by_name.get(name)?;
            let placement = entry.hosted.placement()?;
            let heap = placement.heap();
            (heap != 0 && entry.users == 0).then_some(KeptPiece {
                since,
                heap,
                bytes: placement.bytes(),
            })
        });
        let mut selected = Vec::new();
        let rejected = select(
            self.sweep.last_sparse.blocks(),
            kept,
            texheap::block(),
            need,
            texheap::drain,
            |since| selected.push(since),
        );
        if rejected != 0 {
            crate::cardmem::Refusal::Rejected.record(rejected);
        }
        selected
            .into_iter()
            .filter_map(|since| self.drop_kept(frame, since, crate::cardmem::KeptDrop::Target))
            .sum()
    }
}

#[derive(Clone, Copy)]
struct KeptPiece {
    since: u64,
    heap: u64,
    bytes: u64,
}

#[derive(Default)]
struct Group {
    bytes: u64,
    entries: Vec<u64>,
}

fn select(
    blocks: impl IntoIterator<Item = Block>,
    kept: impl IntoIterator<Item = KeptPiece>,
    size: u64,
    need: u64,
    mut drain: impl FnMut(Block) -> bool,
    mut evict: impl FnMut(u64),
) -> u64 {
    if need == 0 {
        return 0;
    }
    let mut rejected = 0;
    let mut groups = HashMap::<u64, Group>::new();
    for KeptPiece { since, heap, bytes } in kept {
        let group = groups.entry(heap).or_default();
        group.bytes = group.bytes.saturating_add(bytes);
        group.entries.push(since);
    }
    let mut candidates: Vec<_> = blocks
        .into_iter()
        .filter(|b| {
            groups
                .get(&b.heap)
                .is_some_and(|group| group.bytes == b.taken)
        })
        .collect();
    candidates.sort_unstable_by_key(|b| (b.taken, b.pool, b.heap));
    let mut left = need;
    for block in candidates {
        if !drain(block) {
            rejected += 1;
            continue;
        }
        for &since in &groups[&block.heap].entries {
            evict(since);
        }
        left = left.saturating_sub(size);
        if left == 0 {
            break;
        }
    }
    rejected
}

#[cfg(test)]
mod tests {
    use super::*;
    const MIB: u64 = 1 << 20;

    #[test]
    fn block_evict_ignores_the_reserve_and_checks_at_most_once_a_second() {
        let mut sweep = Sweep::default();
        for gib in [8, 12, 24, 32] {
            let budget = gib << 30;
            let mut card = Figures {
                budget,
                system: budget,
                used: budget - MIB,
            };
            assert_eq!(sweep.due(card, || panic!("under budget")), None);
            card.used = budget;
            assert_eq!(sweep.due(card, || panic!("at budget")), None);
        }
        let zero_budget = Figures {
            budget: 0,
            system: 0,
            used: 4 << 30,
        };
        assert_eq!(sweep.due(zero_budget, || panic!("zero budget")), None);
        let card = Figures {
            budget: 8 << 30,
            system: 8 << 30,
            used: (8 << 30) + MIB,
        };
        assert_eq!(sweep.due(card, || 100), Some(MIB));
        assert_eq!(sweep.due(card, || 1099), None);
        assert_eq!(sweep.due(card, || 1100), Some(MIB));
    }

    #[test]
    fn block_evict_uses_whole_thinnest_heaps_across_pools_only_over_budget() {
        let blocks = [
            Block {
                heap: 1,
                pool: 0,
                taken: 20 * MIB,
            },
            Block {
                heap: 2,
                pool: 2,
                taken: 4 * MIB,
            },
            Block {
                heap: 3,
                pool: 0,
                taken: MIB,
            },
            Block {
                heap: 4,
                pool: 2,
                taken: 6 * MIB,
            },
        ];
        // Block 3 also holds a live texture, so dropping its cache cannot empty it.
        let kept = [
            (10, 1, 20 * MIB),
            (11, 2, MIB),
            (12, 3, MIB / 2),
            (13, 4, 6 * MIB),
            (14, 2, 3 * MIB),
        ]
        .map(|(since, heap, bytes)| KeptPiece { since, heap, bytes });
        for size in [32 * MIB, 64 * MIB] {
            for (over, pending, expected) in [
                (0, 0, vec![]),
                (size, size, vec![]),
                (size, 0, vec![11, 14]),
                (size + 1, 0, vec![11, 14, 13]),
                (2 * size, size, vec![11, 14]),
            ] {
                let mut selected = Vec::new();
                let rejected = select(
                    blocks,
                    kept,
                    size,
                    over.saturating_sub(pending),
                    |_| true,
                    |id| selected.push(id),
                );
                assert_eq!(rejected, 0);
                assert_eq!(
                    selected, expected,
                    "size={size}, over={over}, pending={pending}"
                );
            }
        }
    }

    #[test]
    fn compaction_refusals_count_only_the_attempted_reason() {
        let blocks = [1, 2, 3, 4].map(|heap| Block {
            pool: 0,
            heap,
            taken: MIB,
        });
        let mut selected = Vec::new();
        let rejected = select(
            blocks,
            [1, 2, 3, 4].map(|id| KeptPiece {
                since: id,
                heap: id,
                bytes: MIB,
            }),
            32 * MIB,
            1,
            |b| b.heap == 3,
            |id| selected.push(id),
        );
        assert_eq!(selected, [3]);
        assert_eq!(rejected, 2, "the fourth heap was never tried");
    }
}
