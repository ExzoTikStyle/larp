//! Regression tests for packed pixel-input interpolation.

use super::container::{self, Psv, SigElement};
use super::lower::match_unused_interpolation;

fn input(col: u8, usage: u8, interp: u8) -> SigElement {
    SigElement {
        name: "TEXCOORD".into(),
        index: 0,
        kind: 0,
        comp: 9,
        interp,
        row: Some(5),
        col,
        cols: 1,
        usage,
        half: false,
    }
}

#[test]
fn unused_float_sibling_follows_only_a_consistent_live_mode() {
    let mut fields = [input(0, 0, 2), input(3, 1, 1), input(2, 0, 2)];
    match_unused_interpolation(&mut fields);
    assert_eq!(fields.each_ref().map(|e| e.interp), [1, 1, 1]);

    let mut conflict = [input(0, 1, 1), input(1, 1, 2), input(2, 0, 4)];
    match_unused_interpolation(&mut conflict);
    assert_eq!(conflict.each_ref().map(|e| e.interp), [1, 2, 4]);
    let mut undefined_candidate = [input(0, 0, 0), input(3, 1, 1)];
    match_unused_interpolation(&mut undefined_candidate);
    assert_eq!(undefined_candidate.each_ref().map(|e| e.interp), [0, 1]);

    let mut undefined_live = [input(0, 0, 2), input(3, 1, 0)];
    match_unused_interpolation(&mut undefined_live);
    assert_eq!(undefined_live.each_ref().map(|e| e.interp), [2, 0]);

    let mut isolated = [
        input(0, 0, 2),
        SigElement {
            row: Some(6),
            ..input(1, 1, 1)
        },
        SigElement {
            row: None,
            ..input(2, 0, 4)
        },
    ];
    match_unused_interpolation(&mut isolated);
    assert_eq!(isolated.each_ref().map(|e| e.interp), [2, 1, 4]);
}

#[test]
fn integer_and_system_value_inputs_do_not_supply_float_interpolation() {
    for (kind, comp) in [(0, 4), (0, 5), (1, 9), (3, 9)] {
        let mut fields = [
            input(0, 0, 2),
            SigElement {
                kind,
                comp,
                ..input(1, 1, 1)
            },
        ];
        match_unused_interpolation(&mut fields);
        assert_eq!(fields[0].interp, 2, "kind={kind}, comp={comp}");
        assert_eq!(fields[1].interp, 1, "kind={kind}, comp={comp}");
    }

    for (kind, comp) in [(1, 9), (0, 4), (0, 5)] {
        let mut unread = [
            SigElement {
                kind,
                comp,
                ..input(0, 0, 2)
            },
            input(1, 1, 1),
        ];
        match_unused_interpolation(&mut unread);
        assert_eq!(unread[0].interp, 2, "kind={kind}, comp={comp}");
        assert_eq!(unread[1].interp, 1, "kind={kind}, comp={comp}");
    }
}

#[test]
fn packed_interpolation_survives_signature_and_psv0_serialization() {
    let mut fields = [input(0, 0, 2), input(3, 1, 1), input(2, 0, 2)];
    let isg1_before = container::signature(&fields, true);
    match_unused_interpolation(&mut fields);
    assert_eq!(fields.each_ref().map(|e| e.interp), [1, 1, 1]);

    let isg1 = container::signature(&fields, true);
    assert_eq!(isg1, isg1_before);
    let parsed = super::signature(&isg1).expect("ISG1 round-trip");
    assert_eq!(
        parsed
            .iter()
            .map(|e| (
                e.row,
                e.col,
                e.cols,
                e.kind,
                e.comp,
                ((1u8 << e.cols) - 1) << e.col
            ))
            .collect::<Vec<_>>(),
        [
            (Some(5), 0, 1, 0, 9, 1),
            (Some(5), 3, 1, 0, 9, 8),
            (Some(5), 2, 1, 0, 9, 4)
        ],
    );

    let psv0 = container::psv(&Psv {
        stage: 0,
        flag: false,
        inputs: &fields,
        outputs: &[],
        prims: &[],
        mesh: None,
        geometry: None,
        bindings: &[],
        threads: [0; 3],
        wave_size: None,
    });
    let interps = super::psv_interps(&psv0, true).expect("PSV0 round-trip");
    assert_eq!(interps.get(&(true, 5, 0, 0)), Some(&1));
    assert_eq!(interps.get(&(true, 5, 3, 0)), Some(&1));
    assert_eq!(interps.get(&(true, 5, 2, 0)), Some(&1));
}
