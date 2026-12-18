use super::*;

#[test]
fn scheduling_requires_explicit_one() {
    assert!(enabled(Some(OsStr::new(" 1 "))));
    for value in [
        None,
        Some(""),
        Some("0 "),
        Some("off"),
        Some("yes"),
        Some("true"),
        Some("2"),
    ] {
        assert!(!enabled(value.map(OsStr::new)), "{value:?}");
    }
}

#[test]
fn scheduler_requires_both_retail_hash_and_runner() {
    let hash = larp_game::KNOWN_BUILDS[0].blake3;
    let run = larp_game::hooks::hooks(hash)
        .unwrap()
        .subrender
        .unwrap()
        .run_phases;
    assert!(supported(hash, run));
    assert!(!supported(&format!("0{}", &hash[1..]), run));
    assert!(!supported(hash, run + 1));
}

#[test]
fn ema_seeds_once_and_bounds_outliers_before_averaging() {
    assert_eq!(ema(0, 8_000), 8_000);
    assert_eq!(ema(8_000, 4_000), 7_500);
    assert_eq!(ema(2_000, u128::MAX), 8_000);
}

const HEALTHY: Headroom = Headroom {
    page_count: 128,
    unreserved: 100,
};

fn jobs(weights: &[u32]) -> Vec<Job> {
    weights
        .iter()
        .enumerate()
        .map(|(i, &us)| Job {
            task: i + 1,
            us,
            part: Part::Whole,
            reserved_left: 1,
            go_flag: false,
            ready: true,
        })
        .collect()
}

fn order(jobs: &[Job]) -> Vec<usize> {
    jobs.iter().map(|j| j.task).collect()
}

#[test]
fn wave_hoists_only_ready_heavy_jobs_with_stable_ties_and_two_fifo_workers() {
    let mut batch = jobs(&[1, 1199, 8000, 1200, 7000, 9000, 7000, 6000, 4000, 10_000]);
    batch[2].ready = false;
    batch[8].task = 0;
    let mut hoisted = [0usize; MAX_HOISTED];
    assert_eq!(prioritize(&mut batch, 4, CAP, &[], &mut hoisted).added, 4);
    assert_eq!(order(&batch), [6, 5, 7, 8, 1, 2, 3, 4, 0, 10]);
    let mut small = jobs(&[100, 1199, 1200]);
    assert_eq!(prioritize(&mut small, 6, CAP, &[], &mut hoisted).added, 1);
    assert_eq!(order(&small), [3, 1, 2]);
}

#[test]
fn late_pop_rotates_to_first_ready_heavy_without_crossing_sentinel() {
    let mut batch = jobs(&[100, 9000, 2999, 1000, 6000]);
    batch[1].ready = false;
    batch[3].task = 0;
    assert!(pick(&mut batch, CAP).is_none());
    batch[1].ready = true;
    assert!(pick(&mut batch, CAP).is_some());
    assert_eq!(order(&batch), [2, 1, 3, 0, 5]);
    assert!(pick(&mut batch, CAP).is_none());
}

const BASE: usize = 0x1400_0000;
fn phase(addr: usize) -> Phase {
    match addr {
        11 => Phase {
            dep: 99,
            entry: BASE + 0x1258ad0,
            id: 11,
            object: 123,
            arg: 456,
        },
        1 => Phase {
            dep: 0,
            entry: BASE + 0x15b4aa0,
            id: 1,
            object: 789,
            arg: 42,
        },
        _ => Phase::default(),
    }
}

#[test]
fn splits_wrap_and_keep_submission_order_arguments_and_single_dependency_owner() {
    let mut entries = [0; CAP];
    entries[126..].copy_from_slice(&[50, 1]);
    entries[..2].copy_from_slice(&[11, 51]);
    let mut ring = Ring {
        entries: &mut entries,
        read: 125,
        count: 4,
        write: 1,
    };
    let mut extra = Default::default();
    let frame = ring.split(BASE, &mut extra, phase, |_| true);
    assert_eq!((frame.lighting, frame.water), (1, 11));
    assert!(!frame.water_ready);
    assert_eq!((ring.count, ring.write), (8, 5));
    assert_eq!(&ring.entries[126..], &[50, 1]);
    let [a2, b, c, w] = extra.each_ref().map(|e| std::ptr::from_ref(e) as usize);
    assert_eq!(&ring.entries[..6], &[a2, b, c, 11, w, 51]);
    for (i, e) in extra.iter().enumerate() {
        let p = e.phase;
        assert_eq!(p.dep, 0);
        assert_ne!(p.entry, 0);
        assert_eq!(
            (p.id, p.object, p.arg),
            if i == 3 { (11, 123, 456) } else { (1, 789, 42) }
        );
    }
}

#[test]
fn split_rejects_bad_rings_serial_flags_wrong_entries_and_dependent_lighting() {
    for (count, write, base, parallel, dep) in [
        (121, 121, BASE, true, 0),
        (4, 6, BASE, true, 0),
        (4, 4, BASE, false, 0),
        (4, 4, BASE + 1, true, 0),
        (4, 4, BASE, true, 9),
    ] {
        let mut entries = [0; CAP];
        entries[1..5].copy_from_slice(&[50, 1, 51, 52]);
        let before = entries;
        let mut ring = Ring {
            entries: &mut entries,
            read: 0,
            count,
            write,
        };
        let frame = ring.split(
            base,
            &mut Default::default(),
            |addr| Phase { dep, ..phase(addr) },
            |_| parallel,
        );
        assert_eq!(frame.lighting, 0);
        assert_eq!((ring.count, ring.write), (count, write));
        assert_eq!(entries, before);
    }
}

#[test]
fn live_estimates_keep_head_before_tail_and_respect_ready_gates() {
    let mut state = State::default();
    state.frame.lighting = 1;
    state.frame.water = 11;
    state.frame.extra = [2, 3, 4, 12];
    let mut entries = [0; CAP];
    entries[127] = 1;
    entries[..5].copy_from_slice(&[2, 3, 4, 11, 12]);
    let mut ring = Ring {
        entries: &mut entries,
        read: 126,
        count: 6,
        write: 4,
    };
    let job = |s: &State, task| {
        s.job(
            task,
            task,
            phase(task),
            BASE,
            TaskBudget {
                reserved_left: 1,
                go_flag: false,
            },
            task != 11,
        )
    };
    let wave = |r: &Ring<'_>| {
        (0..r.count)
            .map(|i| r.entries[r.slot(i)])
            .collect::<Vec<_>>()
    };
    // Neither A2/B/C nor waiting WaterB can hoist ahead of their heads.
    state.reorder(&mut ring, 8, true, HEALTHY, job);
    assert_eq!(wave(&ring), [1, 2, 3, 4, 11, 12]);

    let a1 = estimate(Part::A1, phase(1), BASE).slot;
    let water_b = estimate(Part::WaterB, phase(12), BASE).slot;
    state.timings[a1] = ema(0, 12_000);
    state.timings[water_b] = ema(0, 20_000);
    state.frame.water_ready = true;
    // Even with water_ready=true and higher EMA on WaterB, WaterB stays behind WaterA.
    state.reorder(&mut ring, 8, true, HEALTHY, job);
    assert_eq!(wave(&ring), [1, 2, 3, 4, 11, 12]);
    assert_eq!((ring.read, ring.write, ring.count), (126, 4, 6));
}

#[test]
fn late_pop_reserves_two_workers_and_never_looks_past_the_wave() {
    let mut state = State::default();
    let mut entries = [0; CAP];
    entries[1..5].copy_from_slice(&[1, 2, 0, 3]);
    let mut ring = Ring {
        entries: &mut entries,
        read: 0,
        count: 4,
        write: 4,
    };
    let job = |_: &State, task| {
        assert_ne!(task, 3, "read beyond the sentinel");
        Job {
            task,
            us: if task == 1 { 50 } else { 4000 },
            part: Part::Whole,
            reserved_left: 1,
            go_flag: false,
            ready: true,
        }
    };
    for _ in 0..6 {
        assert!(!state.reorder(&mut ring, 6, false, HEALTHY, job).0);
    }
    state.promoted = 4;
    assert!(!state.reorder(&mut ring, 6, false, HEALTHY, job).0);
    state.promoted = 3;
    assert!(state.reorder(&mut ring, 6, false, HEALTHY, job).0);
    assert_eq!(&ring.entries[1..5], &[2, 1, 0, 3]);
    assert_eq!(state.promoted, 4);
}

#[test]
fn split_only_changes_the_matching_instance_and_fits_the_last_slot() {
    let mut entries = [0; CAP];
    entries[1..5].copy_from_slice(&[50, 1, 11, 51]);
    let mut ring = Ring {
        entries: &mut entries,
        read: 0,
        count: 120,
        write: 120,
    };
    let mut extra = Default::default();
    let frame = ring.split(
        BASE,
        &mut extra,
        |addr| Phase {
            dep: 0,
            ..phase(addr)
        },
        |_| true,
    );
    assert_eq!(frame.part(1), Part::Whole);
    assert_eq!(frame.part(11), Part::WaterA);
    assert_eq!(frame.part(ring.entries[4]), Part::WaterB);
    assert_eq!(frame.part(51), Part::Whole);
    assert!(frame.water_ready);
    assert_eq!((ring.count, ring.write), (121, 121));
    assert_eq!(ring.entries[5], 51);
}

fn pop_head(ring: &mut Ring<'_>) -> usize {
    let task = ring.entries[ring.slot(0)];
    ring.read = (ring.read + 1) % CAP;
    ring.count -= 1;
    task
}

#[test]
fn batch_hoist_tracks_promoted_and_preserves_two_fifo_workers_across_late_pops() {
    let mut state = State::default();
    let mut entries = [0; CAP];
    // 1..4 light, 5..10 heavy (5ms), 11..14 light, 15..16 late-heavy (4ms)
    let wave: [usize; 16] = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16];
    entries[1..17].copy_from_slice(&wave);
    let mut ring = Ring {
        entries: &mut entries,
        read: 0,
        count: 16,
        write: 16,
    };
    let job = |_: &State, task| Job {
        task,
        us: match task {
            5..=10 => 5_000,
            15..=16 => 4_000,
            _ => 50,
        },
        part: Part::Whole,
        reserved_left: 2,
        go_flag: false,
        ready: true,
    };

    assert!(!state.reorder(&mut ring, 8, true, HEALTHY, job).0);
    assert_eq!(state.hoisted_len, 6);
    assert_eq!(state.promoted, 0);

    // Pops 1..6: the 6 batch-hoisted heavy tasks claim PROMOTED TLS and raise in-flight to 6.
    let mut gen_id = 0;
    for _ in 0..6 {
        let (promoted, g) = state.reorder(&mut ring, 8, false, HEALTHY, job);
        assert!(promoted);
        gen_id = g;
        pop_head(&mut ring);
    }
    assert_eq!(state.hoisted_len, 0);
    assert_eq!(state.promoted, 6);

    // Pops 7..10: the 2 FIFO workers take light tasks 1..=4 without stealing late-heavy 15..=16.
    for expected in 1..=4 {
        let (promoted, _) = state.reorder(&mut ring, 8, false, HEALTHY, job);
        assert!(!promoted);
        assert_eq!(pop_head(&mut ring), expected);
    }
    assert_eq!(state.promoted, 6);

    // Completing one reserved task frees a worker slot so one late-heavy task can hoist.
    state.finish_promoted(true, gen_id);
    assert_eq!(state.promoted, 5);
    let (promoted, old_gen) = state.reorder(&mut ring, 8, false, HEALTHY, job);
    assert!(promoted);
    assert_eq!(pop_head(&mut ring), 15);
    assert_eq!(state.promoted, 6);

    // Next FIFO pop is blocked again (6 == workers - 2).
    assert!(!state.reorder(&mut ring, 8, false, HEALTHY, job).0);

    // Frame reset bumps generation so stale worker completion cannot corrupt the next frame.
    state.reset_frame(Frame::default());
    assert_eq!((state.promoted, state.pops, state.hoisted_len), (0, 0, 0));
    state.promoted = 2;
    state.finish_promoted(true, old_gen);
    assert_eq!(state.promoted, 2);
}

#[test]
fn second_batch_caps_hoists_by_in_flight_promoted_workers() {
    let mut state = State::default();
    state.promoted = 2;
    let mut entries = [0; CAP];
    entries[1..9].copy_from_slice(&[1, 2, 3, 4, 5, 6, 7, 8]);
    let mut ring = Ring {
        entries: &mut entries,
        read: 0,
        count: 8,
        write: 8,
    };
    let job = |_: &State, task| Job {
        task,
        us: if task >= 3 { 4_000 } else { 50 },
        part: Part::Whole,
        reserved_left: 1,
        go_flag: false,
        ready: true,
    };
    state.reorder(&mut ring, 8, true, HEALTHY, job);
    // 8 workers -> max 6 promoted total -> at most 6 - 2 = 4 additional hoisted.
    assert_eq!(state.hoisted_len, 4);
}

#[test]
fn split_tails_preserve_head_order_and_b_blocks_until_past_46() {
    let mut state = State::default();
    state.frame.lighting = 10;
    state.frame.extra = [11, 12, 13, 21];
    state.frame.water = 20;
    state.frame.water_ready = true;
    let mut entries = [0; CAP];
    entries[1..9].copy_from_slice(&[50, 51, 10, 11, 12, 13, 20, 21]);
    let mut ring = Ring {
        entries: &mut entries,
        read: 0,
        count: 8,
        write: 8,
    };
    let job = |s: &State, task| {
        s.job(
            task,
            task,
            phase(task),
            BASE,
            TaskBudget {
                reserved_left: 2,
                go_flag: false,
            },
            true,
        )
    };
    let wave = |r: &Ring<'_>| {
        (0..r.count)
            .map(|i| r.entries[r.slot(i)])
            .collect::<Vec<_>>()
    };

    state.reorder(&mut ring, 8, true, HEALTHY, job);
    let ordered = wave(&ring);
    let pos = |t: usize| ordered.iter().position(|&x| x == t).unwrap();
    assert!(pos(10) < pos(11), "A1 must precede A2: {ordered:?}");
    assert!(pos(11) < pos(12), "A2 must precede B: {ordered:?}");
    assert!(pos(12) < pos(13), "B must precede C: {ordered:?}");
    assert!(pos(20) < pos(21), "WaterA must precede WaterB: {ordered:?}");
    assert_eq!(state.hoisted[0], 10);

    // Pop A1, A2, WaterA, 50, leaving [51, 12(B), 13(C)] while !past_46.
    state.hoisted_len = 0;
    state.promoted = 0;
    ring.entries[1..4].copy_from_slice(&[51, 12, 13]);
    ring.read = 0;
    ring.count = 3;
    ring.write = 3;
    state.pops = 8;
    assert!(!state.reorder(&mut ring, 8, false, HEALTHY, job).0);
    assert_eq!(wave(&ring), [51, 12, 13]);

    // Signal past_46 -> now B (7500us) becomes ready and late pick() hoists B ahead of 51 and C.
    state.frame.past_46 = true;
    assert!(state.reorder(&mut ring, 8, false, HEALTHY, job).0);
    assert_eq!(wave(&ring), [12, 51, 13]);

    // WaterB stays gated on water_ready=false, then hoists once water_ready=true.
    ring.entries[1..3].copy_from_slice(&[51, 21]);
    ring.read = 0;
    ring.count = 2;
    ring.write = 2;
    state.frame.water_ready = false;
    assert!(!state.reorder(&mut ring, 8, false, HEALTHY, job).0);
    assert_eq!(wave(&ring), [51, 21]);

    state.frame.water_ready = true;
    assert!(state.reorder(&mut ring, 8, false, HEALTHY, job).0);
    assert_eq!(wave(&ring), [21, 51]);
}

#[test]
fn low_headroom_forces_fifo_and_hoists_only_reserved_tasks() {
    // 1. Uninitialized or critical transient pool headroom disables out-of-order hoisting.
    for low in [
        Headroom {
            page_count: 0,
            unreserved: 0,
        },
        Headroom {
            page_count: 32,
            unreserved: 4,
        },
        Headroom {
            page_count: 64,
            unreserved: 4,
        },
    ] {
        let mut state = State::default();
        let mut entries = [0; CAP];
        entries[1..4].copy_from_slice(&[1, 2, 3]);
        let mut ring = Ring {
            entries: &mut entries,
            read: 0,
            count: 3,
            write: 3,
        };
        let job = |_: &State, task| Job {
            task,
            us: if task == 1 { 50 } else { 8_000 },
            part: Part::Whole,
            reserved_left: 2,
            go_flag: false,
            ready: true,
        };
        assert!(!state.reorder(&mut ring, 8, true, low, job).0);
        assert_eq!(&ring.entries[1..4], &[1, 2, 3]);
        state.pops = 10;
        assert!(!state.reorder(&mut ring, 8, false, low, job).0);
        assert_eq!(&ring.entries[1..4], &[1, 2, 3]);
    }

    // 2. Retail 20% headroom on 32-page pool (unreserved=5, min=4): lookahead=24;
    //    skips unreserved jobs 10 & 11 and hoists reserved task 12 within lookahead 24.
    let tight_reserved = Headroom {
        page_count: 32,
        unreserved: 5,
    };
    let mut state = State::default();
    let mut entries = [0; CAP];
    for i in 0..32 {
        entries[1 + i] = i + 1;
    }
    let mut ring = Ring {
        entries: &mut entries,
        read: 0,
        count: 32,
        write: 32,
    };
    let job = |_: &State, task| match task {
        10 => Job {
            task,
            us: 9_000,
            part: Part::Whole,
            reserved_left: 0,
            go_flag: false,
            ready: true,
        },
        11 => Job {
            task,
            us: 8_000,
            part: Part::Whole,
            reserved_left: 0,
            go_flag: false,
            ready: true,
        },
        12 => Job {
            task,
            us: 4_000,
            part: Part::Whole,
            reserved_left: 2,
            go_flag: false,
            ready: true,
        },
        30 => Job {
            task,
            us: 12_000,
            part: Part::Whole,
            reserved_left: 2,
            go_flag: false,
            ready: true,
        },
        _ => Job {
            task,
            us: 50,
            part: Part::Whole,
            reserved_left: 2,
            go_flag: false,
            ready: true,
        },
    };
    state.reorder(&mut ring, 8, true, tight_reserved, job);
    assert_eq!(state.hoisted_len, 1);
    assert_eq!(state.hoisted[0], 12);
    assert_eq!((ring.entries[1], ring.entries[30]), (12, 30));

    // 3. Even with high unreserved headroom (lookahead=96), unreserved tasks 10 & 11 are never hoisted.
    let mut state_high = State::default();
    let mut entries_high = [0; CAP];
    for i in 0..32 {
        entries_high[1 + i] = i + 1;
    }
    let mut ring_high = Ring {
        entries: &mut entries_high,
        read: 0,
        count: 32,
        write: 32,
    };
    state_high.reorder(&mut ring_high, 8, true, HEALTHY, job);
    assert_eq!(state_high.hoisted_len, 2);
    assert_eq!(&state_high.hoisted[..2], &[30, 12]);

    // Late pop also refuses unreserved task 11 and hoists reserved task 12.
    state.hoisted_len = 0;
    state.promoted = 0;
    state.pops = 10;
    let mut entries2 = [0; CAP];
    entries2[1..4].copy_from_slice(&[1, 11, 12]);
    let mut ring2 = Ring {
        entries: &mut entries2,
        read: 0,
        count: 3,
        write: 3,
    };
    assert!(state.reorder(&mut ring2, 8, false, HEALTHY, job).0);
    assert_eq!(&ring2.entries[1..4], &[12, 1, 11]);
    state.pops = 10;
    ring2.entries[1..3].copy_from_slice(&[1, 11]);
    ring2.read = 0;
    ring2.count = 2;
    ring2.write = 2;
    assert!(!state.reorder(&mut ring2, 8, false, HEALTHY, job).0);
    assert_eq!(&ring2.entries[1..3], &[1, 11]);
}

#[test]
fn unmoved_head_does_not_burn_slots_and_pick_rejects_u32_max() {
    let min_plus_one = Headroom {
        page_count: 32,
        unreserved: 5,
    };
    let mut state = State::default();
    let mut entries = [0; CAP];
    entries[1..5].copy_from_slice(&[1, 2, 3, 4]);
    let mut ring = Ring {
        entries: &mut entries,
        read: 0,
        count: 4,
        write: 4,
    };
    let job = |_: &State, task| match task {
        1 => Job {
            task,
            us: 5_000,
            part: Part::Whole,
            reserved_left: 2,
            go_flag: false,
            ready: true,
        },
        2 => Job {
            task,
            us: 50,
            part: Part::Whole,
            reserved_left: 2,
            go_flag: false,
            ready: true,
        },
        3 => Job {
            task,
            us: 9_000,
            part: Part::Whole,
            reserved_left: 0,
            go_flag: false,
            ready: true,
        },
        _ => Job {
            task,
            us: 4_000,
            part: Part::Whole,
            reserved_left: 1,
            go_flag: false,
            ready: true,
        },
    };
    state.reorder(&mut ring, 8, true, min_plus_one, job);
    assert_eq!(&ring.entries[1..5], &[1, 4, 2, 3]);
    assert_eq!(state.hoisted_len, 1);
    assert_eq!(state.hoisted[0], 4);

    // Suffix at start > 0 with best == 0 must skip unreserved task 11 without hoisting.
    let mut suffix = vec![
        Job {
            task: 10,
            us: 5_000,
            part: Part::Whole,
            reserved_left: 1,
            go_flag: false,
            ready: true,
        },
        Job {
            task: 11,
            us: 8_000,
            part: Part::Whole,
            reserved_left: 0,
            go_flag: false,
            ready: true,
        },
        Job {
            task: 12,
            us: 4_000,
            part: Part::Whole,
            reserved_left: 1,
            go_flag: false,
            ready: true,
        },
    ];
    let mut out = [0usize; MAX_HOISTED];
    let res = prioritize(&mut suffix, 6, CAP, &[], &mut out);
    assert_eq!((res.added, res.rotated), (0, false));
    assert_eq!(order(&suffix), [10, 11, 12]);

    // pick() must reject best == 0 even when head.us == u32::MAX (with another u32::MAX later).
    let mut max_jobs = jobs(&[u32::MAX, u32::MAX]);
    assert!(pick(&mut max_jobs, CAP).is_none());
    let mut state_max = State::default();
    state_max.pops = 10;
    let mut max_entries = [0; CAP];
    max_entries[1..3].copy_from_slice(&[1, 2]);
    let mut max_ring = Ring {
        entries: &mut max_entries,
        read: 0,
        count: 2,
        write: 2,
    };
    let (promoted, _) = state_max.reorder(&mut max_ring, 8, false, HEALTHY, |_, task| Job {
        task,
        us: u32::MAX,
        part: Part::Whole,
        reserved_left: 2,
        go_flag: false,
        ready: true,
    });
    assert!(!promoted);
    assert_eq!(state_max.promoted, 0);
}

#[test]
fn overlapping_batch_early_returns_preserve_unpopped_hoisted_and_deduplicate() {
    let mut state = State::default();
    let mut entries = [0; CAP];
    entries[1..7].copy_from_slice(&[1, 2, 10, 11, 12, 13]);
    let mut ring = Ring {
        entries: &mut entries,
        read: 0,
        count: 6,
        write: 6,
    };
    let job = |_: &State, task| Job {
        task,
        us: match task {
            10 => 6_000,
            11 => 5_000,
            15 => 4_000,
            _ => 50,
        },
        part: Part::Whole,
        reserved_left: 2,
        go_flag: false,
        ready: true,
    };

    state.reorder(&mut ring, 8, true, HEALTHY, job);
    assert_eq!(state.hoisted_len, 2);
    assert_eq!(&state.hoisted[..2], &[10, 11]);

    // Pop task 10; task 11 remains unpopped in the ring.
    assert!(state.reorder(&mut ring, 8, false, HEALTHY, job).0);
    assert_eq!(pop_head(&mut ring), 10);
    assert_eq!(state.promoted, 1);
    assert_eq!(state.hoisted_len, 1);

    // 1. Overlapping batch with lookahead == 0 must retain unpopped task 11.
    let low = Headroom {
        page_count: 32,
        unreserved: 4,
    };
    state.reorder(&mut ring, 8, true, low, job);
    assert_eq!(state.hoisted_len, 1);
    assert_eq!(state.hoisted[0], 11);

    // 2. Overlapping batch with count == 1 (only task 11 left) retains task 11.
    let mut single_entries = [0; CAP];
    single_entries[1] = 11;
    let mut single_ring = Ring {
        entries: &mut single_entries,
        read: 0,
        count: 1,
        write: 1,
    };
    state.reorder(&mut single_ring, 8, true, HEALTHY, job);
    assert_eq!(state.hoisted_len, 1);
    assert_eq!(state.hoisted[0], 11);

    // 3. Overlapping batch with available_slots == 0 preserves unpopped task 11.
    state.promoted = 5;
    state.reorder(&mut ring, 8, true, HEALTHY, job);
    assert_eq!(state.hoisted_len, 1);
    assert_eq!(state.hoisted[0], 11);
    state.promoted = 1;

    // 4. Overlapping batch with invalid ring preserves hoisted; empty ring clears vanished tasks.
    let mut invalid_entries = [0; CAP];
    let mut invalid_ring = Ring {
        entries: &mut invalid_entries,
        read: 0,
        count: 3,
        write: 99,
    };
    state.reorder(&mut invalid_ring, 8, true, HEALTHY, job);
    assert_eq!(state.hoisted_len, 1);

    // 5. Overlapping batch on [1, 11, 2, 15] retains unpopped 11 (without duplicating) and adds 15.
    ring.entries[1..5].copy_from_slice(&[1, 11, 2, 15]);
    ring.read = 0;
    ring.count = 4;
    ring.write = 4;
    state.reorder(&mut ring, 8, true, HEALTHY, job);
    assert_eq!(state.hoisted_len, 2);
    assert_eq!(&state.hoisted[..2], &[11, 15]);
    assert_eq!(&ring.entries[1..5], &[11, 15, 1, 2]);
    assert!(state.reorder(&mut ring, 8, false, HEALTHY, job).0);
    assert_eq!(pop_head(&mut ring), 11);
    assert_eq!(state.promoted, 2);
    assert!(state.reorder(&mut ring, 8, false, HEALTHY, job).0);
    assert_eq!(pop_head(&mut ring), 15);
    assert_eq!((state.promoted, state.hoisted_len), (3, 0));

    // Empty ring drops any remaining unpopped hoisted markers.
    state.hoisted[0] = 99;
    state.hoisted_len = 1;
    let mut empty_ring = Ring {
        entries: &mut invalid_entries,
        read: 0,
        count: 0,
        write: 0,
    };
    state.reorder(&mut empty_ring, 8, true, HEALTHY, job);
    assert_eq!(state.hoisted_len, 0);
}

#[test]
fn headroom_boundary_cases_clamp_tiny_pools_negative_unreserved_and_oversized_counts() {
    for page_count in [0, 1, 2] {
        let tiny = Headroom {
            page_count,
            unreserved: page_count.max(10),
        };
        assert_eq!(tiny.min_unreserved(8), u32::MAX);
        assert_eq!(tiny.lookahead(8), 0);
    }

    // Signed underflow (-1 or i32::MIN) in UNRESERVED_BUDGET must clamp to 0, never u32::MAX.
    for raw in [-1, i32::MIN] {
        let decoded = patches::decode_headroom(64, raw);
        assert_eq!(decoded.unreserved, 0);
        assert_eq!(decoded.lookahead(8), 0);
    }

    // Oversized unreserved > page_count clamps to page_count.
    let oversized = Headroom {
        page_count: 32,
        unreserved: 500,
    };
    assert_eq!(oversized.unreserved(), 32);
    assert_eq!(oversized.lookahead(8), 96);

    // Retail 20% unreserved budgets across 32/64/128-page pools remain active for reserved hoists.
    assert_eq!(
        Headroom {
            page_count: 32,
            unreserved: 5,
        }
        .lookahead(8),
        24
    );
    assert_eq!(
        Headroom {
            page_count: 64,
            unreserved: 12,
        }
        .lookahead(8),
        96
    );
    assert_eq!(
        Headroom {
            page_count: 128,
            unreserved: 24,
        }
        .lookahead(8),
        96
    );
}

#[test]
fn sacred_go_flag_is_never_overtaken_by_pick_or_prioritize() {
    // 1. Go-flag at head cannot be popped/promoted or overtaken.
    let mut batch = jobs(&[50, 50, 9_000, 8_000]);
    batch[0].go_flag = true;
    assert!(pick(&mut batch, CAP).is_none());

    let mut hoisted = [0usize; MAX_HOISTED];
    let res = prioritize(&mut batch, 4, CAP, &[], &mut hoisted);
    assert_eq!(res.added, 2);
    assert!(res.rotated);
    assert_eq!(order(&batch), [1, 3, 4, 2]);
    assert_eq!(&hoisted[..2], &[3, 4]);

    // 2. Go-flag deeper in the ring also blocks later heavy tasks from jumping ahead of it.
    let mut inner = jobs(&[50, 50, 9_000]);
    inner[1].go_flag = true;
    assert!(pick(&mut inner, CAP).is_none());
    let res_inner = prioritize(&mut inner, 4, CAP, &[], &mut hoisted);
    assert_eq!((res_inner.added, res_inner.rotated), (0, false));
    assert_eq!(order(&inner), [1, 2, 3]);

    let mut state = State::default();
    let mut entries = [0; CAP];
    entries[1..5].copy_from_slice(&[1, 2, 3, 4]);
    let mut ring = Ring {
        entries: &mut entries,
        read: 0,
        count: 4,
        write: 4,
    };
    state.pops = 10;
    let job = |_: &State, task| Job {
        task,
        us: if task >= 3 { 8_000 } else { 50 },
        part: Part::Whole,
        reserved_left: 2,
        go_flag: task == 1,
        ready: true,
    };
    assert!(!state.reorder(&mut ring, 8, false, HEALTHY, job).0);
    assert_eq!(&ring.entries[1..5], &[1, 2, 3, 4]);
}

#[test]
fn telemetry_tracks_headroom_hoists_skips_and_resets_periodically() {
    let telemetry = Telemetry::new();
    let mut state = State::default();
    let mut entries = [0; CAP];
    // Queue: [light reserved, unreserved heavy 9ms, reserved heavy 5ms]
    entries[1..4].copy_from_slice(&[1, 2, 3]);
    let mut ring = Ring {
        entries: &mut entries,
        read: 0,
        count: 3,
        write: 3,
    };
    let job = |_: &State, task| match task {
        1 => Job {
            task,
            us: 50,
            part: Part::Whole,
            reserved_left: 1,
            go_flag: false,
            ready: true,
        },
        2 => Job {
            task,
            us: 9_000,
            part: Part::Whole,
            reserved_left: 0,
            go_flag: false,
            ready: true,
        },
        _ => Job {
            task,
            us: 5_000,
            part: Part::Whole,
            reserved_left: 2,
            go_flag: false,
            ready: true,
        },
    };

    // Frame before any sample should not log a bogus u32::MAX min.
    assert!(telemetry.poll_report().is_none());

    // Batch hoists task 3 (reserved), skips task 2 (unreserved), and records headroom 64/12.
    state.reorder_with(
        &mut ring,
        8,
        true,
        Headroom {
            page_count: 64,
            unreserved: 12,
        },
        &telemetry,
        job,
    );
    assert!(
        state
            .reorder_with(
                &mut ring,
                8,
                false,
                Headroom {
                    page_count: 64,
                    unreserved: 9,
                },
                &telemetry,
                job,
            )
            .0
    );
    pop_head(&mut ring);
    // Low headroom skip on next reorder.
    state.pops = 10;
    state.reorder_with(
        &mut ring,
        8,
        false,
        Headroom {
            page_count: 64,
            unreserved: 4,
        },
        &telemetry,
        job,
    );

    let first = telemetry.poll_report().expect("first sampled frame logs");
    assert_eq!(first.frames, 2);
    assert_eq!((first.min_page_count, first.max_page_count), (64, 64));
    assert_eq!((first.min_unreserved, first.max_unreserved), (4, 12));
    assert_eq!(first.reserved_hoists, 1);
    assert_eq!(first.unreserved_skips, 1);
    assert_eq!(first.headroom_skips, 1);
    assert_eq!(first.max_in_flight_promoted, 1);

    // Subsequent frames stay silent until the 1500-frame periodic report, which resets the window.
    for _ in 2..STATS_INTERVAL - 1 {
        assert!(telemetry.poll_report().is_none());
    }
    let periodic = telemetry.poll_report().expect("1500th frame logs");
    assert_eq!(periodic.frames, STATS_INTERVAL);
    assert_eq!(periodic.reserved_hoists, 1);
    let after_reset = telemetry.snapshot(STATS_INTERVAL, false);
    assert_eq!(
        (after_reset.min_page_count, after_reset.max_page_count),
        (0, 0)
    );
    assert_eq!(after_reset.reserved_hoists, 0);
}

// -----------------------------------------------------------------------------
// Consolidated faithful retail simulator (80/20 split, Bit-25 go-flag bypass,
// non-strict-FIFO +0x20 retirement passdown, slot reuse, wrapped ring, batches).
// -----------------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq, Eq)]
enum SimPolicy {
    PureFifo,
    Current,
    PreFix,
}

#[derive(Clone)]
struct RetailTask {
    rank: usize,
    need_pages: u8,
    used: u8,
    allowance: u8,
    borrowed: u8,
    bypass_pages: u8,
    part: Part,
    us: u32,
    go_flag: bool,
    retired: bool,
    pages_released: bool,
}

struct SimOutcome {
    completed: bool,
    released_count: usize,
    total_tasks: usize,
    unreserved_budget: u32,
    min_unreserved_budget: u32,
    expected_final_budget: u32,
    hoist_count: usize,
    saw_go_flag_bypass: bool,
    saw_completed_go_flag_before_release: bool,
    saw_recycled_slot: bool,
    saw_wrapped_ring: bool,
    saw_zero_unreserved: bool,
    deadlock_msg: Option<String>,
}

fn pre_fix_reorder(
    state: &mut State,
    ring: &mut Ring<'_>,
    workers: usize,
    batch: bool,
    job: impl Fn(&State, usize) -> Job,
) -> (bool, u64) {
    if batch {
        (state.pops, state.promoted) = (0, 0);
    }
    if !ring.valid() || !(2..=120).contains(&ring.count) {
        return (false, state.generation);
    }
    if !batch {
        state.pops += 1;
        if state.pops <= workers || state.promoted >= workers.saturating_sub(2) {
            return (false, state.generation);
        }
    }
    let mut jobs = [Job::default(); CAP];
    let mut len = 0;
    for (i, dst) in jobs.iter_mut().take(ring.count).enumerate() {
        let task = ring.entries[ring.slot(i)];
        if task == 0 {
            break;
        }
        *dst = job(state, task);
        len += 1;
    }
    let jobs = &mut jobs[..len];
    let rotate_best = |slice: &mut [Job], min_us: u32| -> bool {
        let Some((best, _)) = slice
            .iter()
            .enumerate()
            .take_while(|(_, j)| j.task != 0)
            .filter(|(_, j)| j.ready && j.us >= min_us)
            .max_by_key(|(i, j)| (j.us, std::cmp::Reverse(*i)))
        else {
            return false;
        };
        slice[..=best].rotate_right(1);
        true
    };
    let picked = if batch {
        for start in 0..workers.saturating_sub(2).min(jobs.len()) {
            if !rotate_best(&mut jobs[start..], 1_200) {
                break;
            }
        }
        false
    } else if let Some(head) = jobs.first() {
        let min = if head.ready {
            3_000u32.max(head.us.saturating_add(1))
        } else {
            1
        };
        if !rotate_best(jobs, min) {
            return (false, state.generation);
        }
        state.promoted += 1;
        true
    } else {
        return (false, state.generation);
    };
    for (i, job) in jobs.iter().enumerate() {
        ring.entries[ring.slot(i)] = job.task;
    }
    (picked, state.generation)
}

fn retail_rank_table(max_usable: u32, unreserved_cap: u32) -> [u8; 8] {
    let rank_pool = max_usable - unreserved_cap;
    let weights = [10u32, 8, 6, 5, 4, 3, 2, 2];
    let weight_sum: u32 = weights.iter().sum();
    let base_each = ((rank_pool * 3) / 10) / 8;
    let weighted_rem = rank_pool - base_each * 8;
    let mut table = [0u8; 8];
    let mut assigned = 0u32;
    for (i, slot) in table.iter_mut().enumerate() {
        let share = base_each + (weighted_rem * weights[i]) / weight_sum;
        *slot = share as u8;
        assigned += share;
    }
    for slot in &mut table {
        if assigned >= rank_pool {
            break;
        }
        *slot += 1;
        assigned += 1;
    }
    assert_eq!(table.iter().map(|&v| u32::from(v)).sum::<u32>(), rank_pool);
    table
}

fn pass_down_pages(
    tasks: &mut [RetailTask],
    start: usize,
    pool_free: &mut u32,
    unreserved_budget: &mut u32,
    unreserved_cap: u32,
    rank_budget: &[u8; 8],
    decrement_rank: bool,
) {
    // Models 0x050BB3F0 -> 0x04DEB640: skip tasks with +0x20 retirement set.
    for t in &mut tasks[start..] {
        if t.retired {
            continue;
        }
        if decrement_rank {
            t.rank = t.rank.saturating_sub(1);
        }
        if *pool_free == 0 {
            continue;
        }
        let cap = rank_budget.get(t.rank).copied().unwrap_or(0);
        let want = cap.saturating_sub(t.allowance.saturating_sub(t.borrowed));
        let grant = u32::from(want).min(*pool_free);
        if grant == 0 {
            continue;
        }
        let repay = grant
            .min(u32::from(t.borrowed))
            .min(unreserved_cap.saturating_sub(*unreserved_budget));
        t.borrowed -= repay as u8;
        *unreserved_budget += repay;
        t.allowance += (grant - repay) as u8;
        *pool_free -= grant;
    }
}

fn run_retail_sim(
    page_count: u32,
    policy: SimPolicy,
    waves: &[&[(usize, &[(u8, Part, u32)])]],
    zero_unreserved_mode: bool,
    initial_read: usize,
) -> SimOutcome {
    const WORKERS: usize = 8;
    const SLOT_BASE: usize = 0x1000;
    const SLOT_STRIDE: usize = 0x30;
    let max_usable = page_count.checked_sub(4).expect("page_count >= 4");
    let unreserved_cap = if zero_unreserved_mode {
        0
    } else {
        (max_usable * 2) / 10
    };
    let rank_budget = retail_rank_table(max_usable, unreserved_cap);
    let mut unreserved_budget = unreserved_cap;
    let mut min_unreserved_budget = unreserved_budget;
    let mut saw_zero_unreserved = unreserved_budget == 0;
    let mut state = State::default();
    let mut entries = [0usize; CAP];
    let mut ring = Ring {
        entries: &mut entries,
        read: initial_read % CAP,
        count: 0,
        write: initial_read % CAP,
    };
    let (mut total_tasks, mut released_total, mut hoist_count) = (0usize, 0usize, 0usize);
    let (mut saw_go_flag_bypass, mut saw_completed_go_flag_before_release) = (false, false);
    let (mut saw_recycled_slot, mut saw_wrapped_ring) = (false, false);
    let mut used_slots = [false; CAP];

    for (wave_idx, batches) in waves.iter().enumerate() {
        state.reset_frame(Frame::default());
        let mut surplus = 0u32;
        let mut tasks = Vec::<RetailTask>::new();
        let mut slot_to_idx = [usize::MAX; CAP];
        let mut workers = [(None::<usize>, false, 0u64); WORKERS];
        let (mut next_release_idx, mut next_batch_idx, mut wave_done) = (0usize, 0usize, false);

        let build_job = |s: &State, slice: &[RetailTask], slot_map: &[usize; CAP], ptr: usize| {
            let t = &slice[slot_map[(ptr - SLOT_BASE) / SLOT_STRIDE]];
            let reserved_left = t.allowance.saturating_sub(t.used);
            let ready = if policy == SimPolicy::PreFix {
                t.part != Part::WaterB || s.frame.water_ready
            } else {
                (t.part != Part::B || s.frame.past_46)
                    && (t.part != Part::WaterB || s.frame.water_ready)
            };
            Job {
                task: ptr,
                us: t.us,
                part: t.part,
                reserved_left,
                go_flag: policy != SimPolicy::PreFix && t.go_flag,
                ready,
            }
        };

        for tick in 0..10_000usize {
            while next_batch_idx < batches.len() && batches[next_batch_idx].0 == tick {
                let batch = batches[next_batch_idx].1;
                let base_idx = tasks.len();
                let active_unretired = tasks.iter().filter(|t| !t.retired).count();
                for (i, &(need_pages, part, us)) in batch.iter().enumerate() {
                    let global_i = base_idx + i;
                    let slot_idx = (wave_idx * 17 + global_i) % CAP;
                    saw_recycled_slot |= used_slots[slot_idx];
                    used_slots[slot_idx] = true;
                    let slot_ptr = SLOT_BASE + slot_idx * SLOT_STRIDE;
                    let rank = active_unretired + i;
                    slot_to_idx[slot_idx] = global_i;
                    let allowance = if base_idx == 0 {
                        rank_budget.get(i).copied().unwrap_or(0)
                    } else {
                        0
                    };
                    tasks.push(RetailTask {
                        rank,
                        need_pages,
                        used: 0,
                        allowance,
                        borrowed: 0,
                        bypass_pages: 0,
                        part,
                        us,
                        go_flag: global_i == 0,
                        retired: false,
                        pages_released: false,
                    });
                    assert!(ring.count < CAP, "ring overflow");
                    ring.entries[ring.slot(ring.count)] = slot_ptr;
                    ring.count += 1;
                    ring.write = (ring.write + 1) % CAP;
                }
                total_tasks += batch.len();
                saw_wrapped_ring |= ring.count > 0 && ring.read >= ring.write;
                let headroom = Headroom {
                    page_count,
                    unreserved: unreserved_budget,
                };
                if policy == SimPolicy::Current {
                    let before = state.hoisted_len;
                    state.reorder(&mut ring, WORKERS, true, headroom, |s, ptr| {
                        build_job(s, &tasks, &slot_to_idx, ptr)
                    });
                    hoist_count += state.hoisted_len.saturating_sub(before);
                } else if policy == SimPolicy::PreFix {
                    pre_fix_reorder(&mut state, &mut ring, WORKERS, true, |s, ptr| {
                        build_job(s, &tasks, &slot_to_idx, ptr)
                    });
                }
                next_batch_idx += 1;
            }

            // Release at most one completed FIFO head per tick so a completed task can become Bit-25 go-flag before release.
            let mut released_any = false;
            if next_release_idx < tasks.len() && tasks[next_release_idx].retired {
                let head = &mut tasks[next_release_idx];
                let (rel_allowance, rel_borrowed, part) =
                    (head.allowance, head.borrowed, head.part);
                (
                    head.pages_released,
                    head.go_flag,
                    head.allowance,
                    head.borrowed,
                ) = (true, false, 0, 0);
                let repay =
                    u32::from(rel_borrowed).min(unreserved_cap.saturating_sub(unreserved_budget));
                unreserved_budget += repay;
                let mut pool_free = u32::from(rel_allowance) - repay + surplus;
                pass_down_pages(
                    &mut tasks,
                    next_release_idx + 1,
                    &mut pool_free,
                    &mut unreserved_budget,
                    unreserved_cap,
                    &rank_budget,
                    false,
                );
                surplus = pool_free;
                state.frame.water_ready |= part == Part::WaterA;
                state.frame.past_46 |= part == Part::A2;
                next_release_idx += 1;
                released_total += 1;
                released_any = true;
                if let Some(next_head) = tasks.get_mut(next_release_idx) {
                    next_head.go_flag = true;
                    saw_completed_go_flag_before_release |=
                        next_head.retired && !next_head.pages_released;
                }
            }
            if next_release_idx == tasks.len() && next_batch_idx == batches.len() {
                wave_done = true;
                break;
            }

            for w in &mut workers {
                if w.0.is_some() || ring.count == 0 {
                    continue;
                }
                let headroom = Headroom {
                    page_count,
                    unreserved: unreserved_budget,
                };
                let (promoted, gen_id) = match policy {
                    SimPolicy::PureFifo => (false, state.generation),
                    SimPolicy::Current => {
                        let was_hoisted = state.hoisted[..state.hoisted_len]
                            .contains(&ring.entries[ring.slot(0)]);
                        let res = state.reorder(&mut ring, WORKERS, false, headroom, |s, ptr| {
                            build_job(s, &tasks, &slot_to_idx, ptr)
                        });
                        if !was_hoisted && res.0 {
                            hoist_count += 1;
                        }
                        res
                    }
                    SimPolicy::PreFix => {
                        pre_fix_reorder(&mut state, &mut ring, WORKERS, false, |s, ptr| {
                            build_job(s, &tasks, &slot_to_idx, ptr)
                        })
                    }
                };
                *w = (
                    Some(slot_to_idx[(pop_head(&mut ring) - SLOT_BASE) / SLOT_STRIDE]),
                    promoted,
                    gen_id,
                );
            }

            let (mut progress, mut blocked_pool) = (false, 0usize);
            for w in &mut workers {
                let Some(idx) = w.0 else { continue };
                let part = tasks[idx].part;
                if (part == Part::B && !state.frame.past_46)
                    || (part == Part::WaterB && !state.frame.water_ready)
                {
                    continue;
                }
                if tasks[idx].used < tasks[idx].allowance {
                    tasks[idx].used += 1;
                    progress = true;
                } else if tasks[idx].go_flag {
                    // Retail 0x000049E7: Bit-25 go-flag bypasses budget and never parks on unreserved.
                    tasks[idx].used += 1;
                    tasks[idx].bypass_pages += 1;
                    saw_go_flag_bypass = true;
                    progress = true;
                } else if unreserved_budget > 0 {
                    unreserved_budget -= 1;
                    min_unreserved_budget = min_unreserved_budget.min(unreserved_budget);
                    saw_zero_unreserved |= unreserved_budget == 0;
                    tasks[idx].borrowed += 1;
                    tasks[idx].used += 1;
                    tasks[idx].allowance += 1;
                    progress = true;
                } else {
                    blocked_pool += 1;
                    continue;
                }
                if tasks[idx].used == tasks[idx].need_pages {
                    tasks[idx].retired = true;
                    state.frame.past_46 |= part == Part::A2;
                    state.frame.water_ready |= part == Part::WaterA;
                    let budgeted_used = tasks[idx].used - tasks[idx].bypass_pages;
                    let unused = tasks[idx].allowance.saturating_sub(budgeted_used);
                    tasks[idx].allowance = budgeted_used;
                    let mut pool_free = u32::from(unused) + surplus;
                    pass_down_pages(
                        &mut tasks,
                        idx + 1,
                        &mut pool_free,
                        &mut unreserved_budget,
                        unreserved_cap,
                        &rank_budget,
                        true,
                    );
                    surplus = pool_free;
                    if policy == SimPolicy::Current {
                        state.finish_promoted(w.1, w.2);
                    } else if policy == SimPolicy::PreFix && w.1 {
                        state.promoted = state.promoted.saturating_sub(1);
                    }
                    *w = (None, false, 0);
                }
            }

            let unreleased: u32 = tasks[next_release_idx..]
                .iter()
                .map(|t| u32::from(t.allowance))
                .sum();
            assert_eq!(unreserved_budget + surplus + unreleased, max_usable);
            if !progress && !released_any && next_batch_idx == batches.len() {
                return SimOutcome {
                    completed: false,
                    released_count: released_total,
                    total_tasks,
                    unreserved_budget,
                    min_unreserved_budget,
                    expected_final_budget: unreserved_cap,
                    hoist_count,
                    saw_go_flag_bypass,
                    saw_completed_go_flag_before_release,
                    saw_recycled_slot,
                    saw_wrapped_ring,
                    saw_zero_unreserved,
                    deadlock_msg: Some(format!(
                        "wave={wave_idx} tick={tick} blocked_pool={blocked_pool} unreserved={unreserved_budget} next_release={next_release_idx} ring={}",
                        ring.count
                    )),
                };
            }
        }
        assert!(wave_done, "wave={wave_idx}: exceeded MAX_TICKS");
    }

    SimOutcome {
        completed: true,
        released_count: released_total,
        total_tasks,
        unreserved_budget,
        min_unreserved_budget,
        expected_final_budget: unreserved_cap,
        hoist_count,
        saw_go_flag_bypass,
        saw_completed_go_flag_before_release,
        saw_recycled_slot,
        saw_wrapped_ring,
        saw_zero_unreserved,
        deadlock_msg: None,
    }
}

#[test]
fn retail_simulator_completes_80_20_waves_and_kills_pre_fix_with_bit25_bypass() {
    let mut wave_splits = Vec::with_capacity(48);
    for i in 0..48 {
        match i {
            0..=4 => wave_splits.push((2, Part::Whole, 150)),
            5 => wave_splits.push((1, Part::Whole, 8_500)),
            6 => wave_splits.push((1, Part::Whole, 7_500)),
            7 => wave_splits.push((1, Part::Whole, 200)),
            8 => wave_splits.push((2, Part::A1, 5_000)),
            9 => wave_splits.push((2, Part::A2, 6_000)),
            10 => wave_splits.push((2, Part::B, 14_000)),
            11 => wave_splits.push((2, Part::C, 5_500)),
            12 => wave_splits.push((2, Part::WaterA, 4_800)),
            13 => wave_splits.push((2, Part::WaterB, 16_000)),
            _ if i % 2 == 0 => wave_splits.push((2, Part::Whole, 9_500)),
            _ => wave_splits.push((2, Part::Whole, 250)),
        }
    }
    let wave_whole: Vec<(u8, Part, u32)> = (0..48)
        .map(|i| match i {
            0..=4 => (2, Part::Whole, 150),
            5 => (1, Part::Whole, 8_500),
            6 => (1, Part::Whole, 7_500),
            _ if i % 2 == 0 => (2, Part::Whole, 9_500),
            _ => (2, Part::Whole, 250),
        })
        .collect();
    let overlap_tail: Vec<(u8, Part, u32)> = (0..16)
        .map(|i| (2, Part::Whole, if i % 2 == 0 { 9_000 } else { 150 }))
        .collect();

    for (label, wave) in [("splits", &wave_splits), ("whole_only", &wave_whole)] {
        let broken = run_retail_sim(32, SimPolicy::PreFix, &[&[(0, wave)]], false, 118);
        assert!(
            !broken.completed,
            "PreFix unexpectedly completed on 32-page {label}"
        );
    }

    for page_count in [32u32, 64, 128] {
        let waves: [&[(usize, &[(u8, Part, u32)])]; 2] = [
            &[(0, &wave_splits), (1, &overlap_tail)],
            &[(0, &wave_whole)],
        ];
        let fifo = run_retail_sim(page_count, SimPolicy::PureFifo, &waves, false, 118);
        assert!(fifo.completed, "{:?}", fifo.deadlock_msg);

        let cur = run_retail_sim(page_count, SimPolicy::Current, &waves, false, 118);
        assert!(cur.completed, "{:?}", cur.deadlock_msg);
        assert_eq!(cur.released_count, cur.total_tasks);
        assert_eq!(cur.unreserved_budget, cur.expected_final_budget);
        assert!(
            cur.hoist_count > 0,
            "expected active hoisting on {page_count}"
        );
        assert!(
            cur.saw_wrapped_ring
                && cur.saw_recycled_slot
                && cur.saw_completed_go_flag_before_release
        );
    }

    let overflow_wave: Vec<(u8, Part, u32)> = (0..24)
        .map(|i| {
            (
                8,
                Part::Whole,
                if i >= 8 && i % 2 == 0 { 9_000 } else { 150 },
            )
        })
        .collect();
    let zero_unres = run_retail_sim(32, SimPolicy::Current, &[&[(0, &overflow_wave)]], true, 120);
    assert!(zero_unres.completed, "{:?}", zero_unres.deadlock_msg);
    assert_eq!(
        (zero_unres.hoist_count, zero_unres.min_unreserved_budget),
        (0, 0)
    );
    assert!(zero_unres.saw_zero_unreserved && zero_unres.saw_go_flag_bypass);

    let drain_wave: Vec<(u8, Part, u32)> = (0..32)
        .map(|i| match i {
            0 | 2 | 3 => (2, Part::Whole, 100),
            1 => (7, Part::Whole, 100),
            4..=7 => (6, Part::Whole, 8_000),
            _ if i % 2 == 0 => (4, Part::Whole, 9_500),
            _ => (2, Part::Whole, 200),
        })
        .collect();
    let drained = run_retail_sim(32, SimPolicy::Current, &[&[(0, &drain_wave)]], false, 115);
    assert!(drained.completed, "{:?}", drained.deadlock_msg);
    assert_eq!(drained.min_unreserved_budget, 0);
    assert!(
        drained.hoist_count > 0 && drained.saw_zero_unreserved && drained.saw_go_flag_bypass,
        "hoist={} zero={} bypass={}",
        drained.hoist_count,
        drained.saw_zero_unreserved,
        drained.saw_go_flag_bypass
    );
}
