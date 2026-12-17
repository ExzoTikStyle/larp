use crate::modules::gameinput::{actions, mouse};

pub(super) struct Row {
    pub scene: &'static str,
    pub category: &'static str,
    pub label: &'static str,
    pub actions: &'static [usize],
    pub axis: Option<(usize, f32)>,
    pub double_tap: bool,
}

pub(super) const ROWS: &[Row] = &[
    Row { scene: "bindings.scene.general", category: "bindings.category.interaction", label: "bindings.action.interact", actions: &[101, 102, 122, 150, 153, 677], axis: None, double_tap: false },
    Row { scene: "bindings.scene.general", category: "bindings.category.interaction", label: "bindings.action.enter_exit", actions: &[50, 169], axis: None, double_tap: false },
    Row { scene: "bindings.scene.general", category: "bindings.category.interaction", label: "bindings.action.pickup", actions: &[77], axis: None, double_tap: false },
    Row { scene: "bindings.scene.general", category: "bindings.category.camera", label: "bindings.action.camera", actions: &[1], axis: None, double_tap: false },
    Row { scene: "bindings.scene.general", category: "bindings.category.camera", label: "bindings.action.behind", actions: &[55], axis: None, double_tap: false },
    Row { scene: "bindings.scene.general", category: "bindings.category.menus", label: "bindings.action.phone", actions: &[56], axis: None, double_tap: false },
    Row { scene: "bindings.scene.general", category: "bindings.category.menus", label: "bindings.action.map", actions: &[362], axis: None, double_tap: false },
    Row { scene: "bindings.scene.general", category: "bindings.category.menus", label: "bindings.action.character", actions: &[40], axis: None, double_tap: false },
    Row { scene: "bindings.scene.onfoot", category: "bindings.category.movement", label: "bindings.action.forward", actions: &[67], axis: Some((66, -1.0)), double_tap: false },
    Row { scene: "bindings.scene.onfoot", category: "bindings.category.movement", label: "bindings.action.backward", actions: &[68], axis: Some((66, 1.0)), double_tap: false },
    Row { scene: "bindings.scene.onfoot", category: "bindings.category.movement", label: "bindings.action.left", actions: &[69], axis: Some((65, -1.0)), double_tap: false },
    Row { scene: "bindings.scene.onfoot", category: "bindings.category.movement", label: "bindings.action.right", actions: &[70], axis: Some((65, 1.0)), double_tap: false },
    Row { scene: "bindings.scene.onfoot", category: "bindings.category.movement", label: "bindings.action.sprint", actions: &[48], axis: None, double_tap: true },
    Row { scene: "bindings.scene.onfoot", category: "bindings.category.movement", label: "bindings.action.jump", actions: &[49], axis: None, double_tap: false },
    Row { scene: "bindings.scene.onfoot", category: "bindings.category.movement", label: "bindings.action.crouch", actions: &[71], axis: None, double_tap: false },
    Row { scene: "bindings.scene.combat", category: "bindings.category.weapons", label: "bindings.action.attack", actions: &[51], axis: None, double_tap: false },
    Row { scene: "bindings.scene.combat", category: "bindings.category.weapons", label: "bindings.action.aim", actions: &[52], axis: None, double_tap: false },
    Row { scene: "bindings.scene.combat", category: "bindings.category.weapons", label: "bindings.action.focus", actions: &[59, 374], axis: None, double_tap: false },
    Row { scene: "bindings.scene.combat", category: "bindings.category.weapons", label: "bindings.action.scope", actions: &[84], axis: None, double_tap: false },
    Row { scene: "bindings.scene.combat", category: "bindings.category.weapons", label: "bindings.action.reload", actions: &[89], axis: None, double_tap: false },
    Row { scene: "bindings.scene.combat", category: "bindings.category.weapons", label: "bindings.action.wheel", actions: &[74], axis: None, double_tap: false },
    Row { scene: "bindings.scene.combat", category: "bindings.category.weapons", label: "bindings.action.next_weapon", actions: &[36], axis: None, double_tap: false },
    Row { scene: "bindings.scene.combat", category: "bindings.category.weapons", label: "bindings.action.prev_weapon", actions: &[37], axis: None, double_tap: false },
    Row { scene: "bindings.scene.combat", category: "bindings.category.weapons", label: "bindings.action.holster", actions: &[72], axis: None, double_tap: false },
    Row { scene: "bindings.scene.combat", category: "bindings.category.defence", label: "bindings.action.cover", actions: &[86], axis: None, double_tap: false },
    Row { scene: "bindings.scene.combat", category: "bindings.category.defence", label: "bindings.action.melee", actions: &[309, 310], axis: None, double_tap: false },
    Row { scene: "bindings.scene.combat", category: "bindings.category.defence", label: "bindings.action.melee_heavy", actions: &[311], axis: None, double_tap: false },
    Row { scene: "bindings.scene.combat", category: "bindings.category.defence", label: "bindings.action.block", actions: &[315], axis: None, double_tap: false },
    Row { scene: "bindings.scene.driving", category: "bindings.category.movement", label: "bindings.action.accelerate", actions: &[165, 156], axis: Some((155, -1.0)), double_tap: false },
    Row { scene: "bindings.scene.driving", category: "bindings.category.movement", label: "bindings.action.brake", actions: &[166, 157], axis: Some((155, 1.0)), double_tap: false },
    Row { scene: "bindings.scene.driving", category: "bindings.category.movement", label: "bindings.action.steer_left", actions: &[158], axis: Some((154, -1.0)), double_tap: false },
    Row { scene: "bindings.scene.driving", category: "bindings.category.movement", label: "bindings.action.steer_right", actions: &[159], axis: Some((154, 1.0)), double_tap: false },
    Row { scene: "bindings.scene.driving", category: "bindings.category.movement", label: "bindings.action.handbrake", actions: &[170], axis: None, double_tap: false },
    Row { scene: "bindings.scene.driving", category: "bindings.category.equipment", label: "bindings.action.horn", actions: &[177], axis: None, double_tap: false },
    Row { scene: "bindings.scene.driving", category: "bindings.category.equipment", label: "bindings.action.vehicle_menu", actions: &[actions::VEHICLE_MENU_INDEX], axis: None, double_tap: false },
    Row { scene: "bindings.scene.driving", category: "bindings.category.equipment", label: "bindings.action.lights", actions: &[851], axis: None, double_tap: false },
    Row { scene: "bindings.scene.driving", category: "bindings.category.weapons", label: "bindings.action.vehicle_fire", actions: &[163, 187], axis: None, double_tap: false },
    Row { scene: "bindings.scene.driving", category: "bindings.category.weapons", label: "bindings.action.vehicle_aim", actions: &[162, 186], axis: None, double_tap: false },
    Row { scene: "bindings.scene.flight", category: "bindings.category.movement", label: "bindings.action.throttle_up", actions: &[178], axis: None, double_tap: false },
    Row { scene: "bindings.scene.flight", category: "bindings.category.movement", label: "bindings.action.throttle_down", actions: &[179], axis: None, double_tap: false },
    Row { scene: "bindings.scene.flight", category: "bindings.category.movement", label: "bindings.action.yaw_left", actions: &[182, 184], axis: None, double_tap: false },
    Row { scene: "bindings.scene.flight", category: "bindings.category.movement", label: "bindings.action.yaw_right", actions: &[183, 185], axis: None, double_tap: false },
    Row { scene: "bindings.scene.flight", category: "bindings.category.movement", label: "bindings.action.roll_left", actions: &[219], axis: Some((218, -1.0)), double_tap: false },
    Row { scene: "bindings.scene.flight", category: "bindings.category.movement", label: "bindings.action.roll_right", actions: &[220], axis: Some((218, 1.0)), double_tap: false },
    Row { scene: "bindings.scene.flight", category: "bindings.category.movement", label: "bindings.action.pitch_up", actions: &[226], axis: Some((224, -1.0)), double_tap: false },
    Row { scene: "bindings.scene.flight", category: "bindings.category.movement", label: "bindings.action.pitch_down", actions: &[225], axis: Some((224, 1.0)), double_tap: false },
    Row { scene: "bindings.scene.flight", category: "bindings.category.weapons", label: "bindings.action.flight_fire", actions: &[230], axis: None, double_tap: false },
    Row { scene: "bindings.scene.flight", category: "bindings.category.equipment", label: "bindings.action.vtol", actions: &[237], axis: None, double_tap: false },
    Row { scene: "bindings.scene.water", category: "bindings.category.boat", label: "bindings.action.boat_accelerate", actions: &[277], axis: None, double_tap: false },
    Row { scene: "bindings.scene.water", category: "bindings.category.boat", label: "bindings.action.boat_brake", actions: &[280], axis: None, double_tap: false },
    Row { scene: "bindings.scene.water", category: "bindings.category.boat", label: "bindings.action.boat_left", actions: &[275], axis: Some((274, -1.0)), double_tap: false },
    Row { scene: "bindings.scene.water", category: "bindings.category.boat", label: "bindings.action.boat_right", actions: &[276], axis: Some((274, 1.0)), double_tap: false },
    Row { scene: "bindings.scene.water", category: "bindings.category.submarine", label: "bindings.action.ascend", actions: &[251], axis: None, double_tap: false },
    Row { scene: "bindings.scene.water", category: "bindings.category.submarine", label: "bindings.action.descend", actions: &[252], axis: None, double_tap: false },
    Row { scene: "bindings.scene.map", category: "bindings.category.navigation", label: "bindings.action.zoom_in", actions: &[436], axis: None, double_tap: false },
    Row { scene: "bindings.scene.map", category: "bindings.category.navigation", label: "bindings.action.zoom_out", actions: &[435], axis: None, double_tap: false },
    Row { scene: "bindings.scene.map", category: "bindings.category.navigation", label: "bindings.action.destination", actions: &[517], axis: None, double_tap: false },
    Row { scene: "bindings.scene.map", category: "bindings.category.navigation", label: "bindings.action.marker", actions: &[519], axis: None, double_tap: false },
    Row { scene: "bindings.scene.menus", category: "bindings.category.navigation", label: "bindings.action.accept", actions: &[396], axis: None, double_tap: false },
    Row { scene: "bindings.scene.menus", category: "bindings.category.navigation", label: "bindings.action.cancel", actions: &[397], axis: None, double_tap: false },
    Row { scene: "bindings.scene.menus", category: "bindings.category.navigation", label: "bindings.action.pause", actions: &[394], axis: None, double_tap: false },
    Row { scene: "bindings.scene.menus", category: "bindings.category.navigation", label: "bindings.action.skip", actions: &[39], axis: None, double_tap: false },
];

pub(super) fn same_binding(a: &str, b: &str) -> bool {
    match (actions::parse_sources(a), actions::parse_sources(b)) {
        (Ok(a), Ok(b)) => a.iter().all(|source| b.contains(source)) && b.iter().all(|source| a.contains(source)),
        _ => false,
    }
}

fn axis_part(value: &str, sign: f32) -> String {
    let parts: Vec<_> = value.split(',').map(str::trim).filter(|p| {
        !matches!(p.to_ascii_lowercase().as_str(), "none" | "unbound") && p.starts_with('-') == (sign < 0.0)
    }).collect();
    if parts.is_empty() { "none".into() } else { parts.join(", ") }
}

fn replace_axis(value: &str, sign: f32, replacement: &str) -> String {
    let mut parts = Vec::new();
    for (part, selected) in [(value, false), (replacement, true)] {
        for p in part.split(',').map(str::trim).filter(|p| !matches!(p.to_ascii_lowercase().as_str(), "none" | "unbound")) {
            if selected || p.starts_with('-') != (sign < 0.0) { parts.push(p.to_owned()); }
        }
    }
    if parts.is_empty() { "none".into() } else { parts.join(", ") }
}

impl Row {
    pub fn changed_with(&self, get: impl Fn(usize) -> String) -> bool {
        self.actions.iter().any(|&i| !same_binding(&get(i), actions::binding_default(i)))
            || self.axis.is_some_and(|(i, sign)| !same_binding(&axis_part(&get(i), sign), &axis_part(actions::binding_default(i), sign)))
    }

    pub fn changed(&self) -> bool { self.changed_with(mouse::action_binding) }

    pub fn display_with(&self, get: impl Fn(usize) -> String) -> String {
        let mut values = Vec::new();
        for &i in self.actions {
            let raw = get(i);
            let text = if self.double_tap {
                raw.split(',').map(str::trim).map(|key| {
                    if mouse::parse_vk(key).is_some() { format!("{key} + {key}") } else { key.to_owned() }
                }).collect::<Vec<_>>().join(" / ")
            } else { raw };
            if !values.contains(&text) { values.push(text); }
        }
        values.join(" / ")
    }

    pub fn display(&self) -> String { self.display_with(mouse::action_binding) }

    pub fn edits(&self, key: Option<&str>, get: impl Fn(usize) -> String) -> Vec<(usize, String)> {
        let mut edits: Vec<_> = self.actions.iter().map(|&i| (i, key.unwrap_or(actions::binding_default(i)).to_owned())).collect();
        if let Some((i, sign)) = self.axis {
            let replacement = match key {
                Some(key) => format!("{}{key}", if sign < 0.0 { "-" } else { "" }),
                None => axis_part(actions::binding_default(i), sign),
            };
            edits.push((i, replace_axis(&get(i), sign, &replacement)));
        }
        edits
    }

    pub fn apply(&self, key: Option<&str>) -> Result<std::path::PathBuf, String> {
        mouse::set_action_values(&self.edits(key, mouse::action_binding))
    }
}

pub(super) fn capture_key(keys: &[u8], clicked: Option<u8>) -> Option<u8> {
    if keys.contains(&0x1b) { return Some(0x1b); }
    clicked.or_else(|| keys.iter().copied().find(|vk| !matches!(vk, 0x10..=0x12 | 0xa0..=0xa5)))
        .or_else(|| keys.first().copied())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn curated_rows_are_grouped_without_duplicate_actions() {
        assert!(ROWS.len() < 80);
        let mut assigned = std::collections::BTreeSet::new();
        for row in ROWS {
            for i in row.actions.iter().copied().chain(row.axis.map(|(i, _)| i)) {
                assert!(i <= actions::VEHICLE_MENU_INDEX);
            }
            for &i in row.actions { assert!(assigned.insert(i)); }
            assert!(!row.changed_with(|i| actions::binding_default(i).into()));
        }
        let interact = ROWS.iter().find(|r| r.label == "bindings.action.interact").unwrap();
        assert!(interact.actions.contains(&122));
        assert!(interact.actions.contains(&677));
    }

    #[test]
    fn melee_and_vehicle_menu_have_separate_editable_defaults() {
        for (label, indices, key) in [
            ("bindings.action.melee", & [309, 310][..], "R"),
            ("bindings.action.melee_heavy", & [311][..], "O"),
            ("bindings.action.vehicle_menu", & [actions::VEHICLE_MENU_INDEX][..], "Left"),
        ] {
            let row = ROWS.iter().find(|row| row.label == label).unwrap();
            assert_eq!(row.actions, indices);
            assert_eq!(row.display_with(|i| actions::binding_default(i).into()), key);
            assert!(row.edits(Some("K"), |_| String::new()).iter().all(|(_, value)| value == "K"));
        }
        assert!(ROWS.iter().all(|row| !matches!(row.label, "bindings.action.radio_next" | "bindings.action.radio_prev")));
        assert_eq!(actions::binding_default(77), "E");
        for index in [101, 102, 122, 150, 153, 677] { assert_eq!(actions::binding_default(index), "F"); }
    }

    #[test]
    fn directional_rebind_and_restore_preserve_the_other_axis_half() {
        let forward = ROWS.iter().find(|r| r.actions == [67]).unwrap();
        let edits = forward.edits(Some("I"), |i| actions::binding_default(i).into());
        assert_eq!(edits, vec![(67, "I".into()), (66, "S, -I".into())]);
        let restored = forward.edits(None, |i| if i == 66 { "K, -I".into() } else { "I".into() });
        assert_eq!(restored, vec![(67, "W".into()), (66, "K, -W".into())]);
        assert!(!same_binding("D, -A", "D, -J"));
        assert!(same_binding("Shift", "shift"));
    }

    #[test]
    fn interaction_edits_all_context_actions_and_sprint_shows_double_tap() {
        let interact = ROWS.iter().find(|r| r.actions.contains(&122)).unwrap();
        assert_eq!(interact.display_with(|i| actions::binding_default(i).into()), "F");
        let edits = interact.edits(Some("E"), |_| "F".into());
        assert!(edits.contains(&(677, "E".into())));
        assert!(edits.iter().all(|(_, v)| v == "E"));
        assert!(interact.edits(None, |_| "E".into()).contains(&(677, "F".into())));
        let sprint = ROWS.iter().find(|r| r.double_tap).unwrap();
        assert_eq!(sprint.display_with(|_| "Shift".into()), "Shift + Shift");
        assert_eq!(sprint.display_with(|_| "K".into()), "K + K");
        assert!(sprint.changed_with(|_| "K".into()));
        assert!(!sprint.changed_with(|_| "Shift".into()));
    }

    #[test]
    fn escape_cancels_but_delete_and_function_keys_are_bindable() {
        assert_eq!(capture_key(&[0x1b, 0x41], Some(1)), Some(0x1b));
        assert_eq!(capture_key(&[0x2e], None), Some(0x2e));
        assert_eq!(capture_key(&[0x79], None), Some(0x79));
        assert_eq!(capture_key(&[0xa0], None), Some(0xa0));
        assert_eq!(capture_key(&[0x10, 0x4b], None), Some(0x4b));
        for (vk, name) in [(0x01, "Mouse1"), (0x02, "Mouse2"), (0x04, "Mouse3"), (0x07, "WheelUp"), (0x0a, "WheelDown")] {
            let captured = capture_key(&[], Some(vk)).unwrap();
            assert_eq!(mouse::vk_name(captured), name);
            assert!(actions::parse_sources(name).is_ok());
        }
    }

    #[test]
    fn focus_scope_radio_and_flight_use_the_requested_defaults() {
        let defaults = |i: usize| actions::binding_default(i).to_owned();
        let focus = ROWS.iter().find(|r| r.label == "bindings.action.focus").unwrap();
        assert_eq!(focus.actions, &[59, 374]);
        assert_eq!(focus.display_with(defaults), "Mouse3");
        let scope = ROWS.iter().find(|r| r.label == "bindings.action.scope").unwrap();
        assert_eq!(scope.display_with(defaults), "WheelUp");
        assert_eq!(defaults(174), "Q");
        assert_eq!(defaults(173), "E");
        assert_eq!(defaults(218), "L, -J");
        assert_eq!(defaults(224), "K, -I");
        assert_eq!(defaults(219), "J");
        assert_eq!(defaults(220), "L");
        assert_eq!(defaults(225), "K");
        assert_eq!(defaults(226), "I");
        for (label, indices, value) in [("bindings.action.yaw_left", &[182, 184][..], "A"), ("bindings.action.yaw_right", &[183, 185][..], "D")] {
            let row = ROWS.iter().find(|row| row.label == label).unwrap();
            assert_eq!(row.actions, indices);
            assert!(indices.iter().all(|&index| defaults(index) == value));
            assert_eq!(row.edits(Some("K"), defaults), indices.iter().map(|&index| (index, "K".to_owned())).collect::<Vec<_>>());
        }
    }
}
