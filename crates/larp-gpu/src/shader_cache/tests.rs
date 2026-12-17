use std::collections::HashMap;
use std::ffi::OsString;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Mutex, MutexGuard};

use super::*;

#[path = "../../../larp-shader/tests/page_boundaries/dispatch.rs"]
mod page_boundary;

/// Serializes tests that exercise `cached()` so assertions on the module's
/// `HITS` and `MISSES` counters (`counts()`) are deterministic across parallel
/// test threads.
static CACHED_COUNTS_LOCK: Mutex<()> = Mutex::new(());

fn lock_cached() -> MutexGuard<'static, ()> {
    CACHED_COUNTS_LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

struct TempCacheDir(PathBuf);

impl TempCacheDir {
    fn new() -> Self {
        static NEXT_ID: AtomicU64 = AtomicU64::new(0);
        let seq = NEXT_ID.fetch_add(1, Ordering::Relaxed);
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("clock after epoch")
            .as_nanos();
        let path = std::env::temp_dir().join(format!(
            "larp-shader-cache-test-{}-{nanos}-{seq}",
            std::process::id()
        ));
        fs::create_dir_all(&path).expect("create temp shader cache dir");
        Self(path)
    }
}

impl Drop for TempCacheDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

static EMPTY_SWITCHES: BTreeMap<&str, Vec<u8>> = BTreeMap::new();

pub(crate) fn live_key() -> [u8; 32] {
    *build()
}

pub(crate) fn key_for_sources(sources: &[&str]) -> [u8; 32] {
    with_current_settings(|settings| {
        build_digest(&BuildKeyInputs {
            sources_digest: sources_digest_from(sources.iter().copied()),
            settings: *settings,
        })
    })
}

pub(crate) fn assert_key_reuse(initial: &[u8; 32], candidate: &[u8; 32], expected: bool) {
    let _guard = lock_cached();
    let dir = TempCacheDir::new();
    let cache = Cache::open(&dir.0).expect("open shader cache");
    let read = |key, dxil| {
        cached(&cache, "shader.dxil", key, false, false, &[0; 32], b"translation-key-matrix", |_| {
            let mut shader = minimal_shader();
            shader.dxil = vec![dxil];
            Ok(shader)
        }).expect("translate shader").dxil
    };
    assert_eq!(read(initial, 1), [1]);
    assert_eq!(read(candidate, 2), [if expected { 1 } else { 2 }]);
}

fn base_settings() -> SettingsKeyInputs<'static> {
    SettingsKeyInputs {
        loop_limit: larp_shader::emit::DEFAULT_LOOP_LIMIT,
        view_heap_limit: 1_000_000,
        view_title_limit: 524_288,
        host_uses_wave32: true,
        bvh_fences_enabled: false,
        heap_first_lane_enabled: false,
        coherent_views_enabled: false,
        loop_exit: false,
        join_edges: false,
        defer_pixel_discards: false,
        single_return: false,
        no_live_quads: None,
        host_float_bits: 0,
        host_nvidia: true,
        shader_opt: 0x7f,
        shader_d2: false,
        loop_report: false,
        mesh_edge_flags: false,
        ps_keep_waterfall_enabled: false,
        native_f16: false,
        barycentrics_emulated: false,
        host_is_intel: false,
        intel_forms: 0,
        extra_switches: &EMPTY_SWITCHES,
    }
}

fn base_inputs() -> BuildKeyInputs<'static> {
    BuildKeyInputs {
        sources_digest: [0x42; 32],
        settings: base_settings(),
    }
}

fn assert_pairwise_distinct(cases: &[(&str, [u8; 32])]) {
    for (i, (name_a, digest_a)) in cases.iter().enumerate() {
        for (name_b, digest_b) in &cases[i + 1..] {
            assert_ne!(
                digest_a, digest_b,
                "expected distinct digests for `{name_a}` and `{name_b}`"
            );
        }
    }
}

fn minimal_shader() -> HostShader {
    HostShader {
        stage: HwStage::Cs,
        dxil: Vec::new(),
        user_data: Vec::new(),
        samplers: Vec::new(),
        static_samplers: Vec::new(),
        root_cbvs: Vec::new(),
        root_srvs: Vec::new(),
        root_uavs: Vec::new(),
        root_indexed_views: Vec::new(),
        half_views: Vec::new(),
        half_accesses: 0,
        lds_meetings: [0, 0],
        constant_reads: Vec::new(),
        slot_views: Vec::new(),
    }
}

fn sample_shader(seed: u8) -> HostShader {
    let s = u32::from(seed);
    HostShader {
        stage: STAGES[usize::from(seed) % STAGES.len()],
        dxil: vec![0x44, 0x58, 0x42, 0x43, seed, seed.wrapping_add(1)],
        user_data: vec![UserData {
            index: s,
            slot: seed,
            root: RootType::Table,
            dword: s + 3,
        }],
        samplers: vec![[1 + s, 2 + s, 3 + s, 4 + s]],
        static_samplers: vec![StaticSampler {
            filter: 0x55,
            address: [1, 2, 3],
            mip_lod_bias: -0.5 + f32::from(seed) * 0.25,
            max_anisotropy: 16,
            comparison: 4,
            border: 1,
            min_lod: 0.25,
            max_lod: 12.75,
        }],
        root_cbvs: vec![seed],
        root_srvs: vec![seed.wrapping_add(2)],
        root_uavs: vec![seed.wrapping_add(4)],
        root_indexed_views: vec![RootIndexedView {
            table_slot: seed,
            constant_slot: seed.wrapping_add(1),
            constant_dword: 7 + s,
            byte_offset: 32 + s,
            shift: seed % 32,
        }],
        half_views: vec![(seed, 10 + s)],
        half_accesses: 5 + s,
        lds_meetings: [2 + s, 1 + s],
        constant_reads: vec![(seed, 4, 64 + s, 1)],
        slot_views: vec![(seed, larp_shader::emit::EVERY_ENTRY)],
    }
}

fn cached_files(root: &Path) -> Vec<PathBuf> {
    let mut files = Vec::new();
    let mut stack = vec![root.to_path_buf()];
    while let Some(dir) = stack.pop() {
        let Ok(entries) = fs::read_dir(dir) else {
            continue;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_dir() {
                stack.push(path);
            } else if path.is_file() {
                files.push(path);
            }
        }
    }
    files.sort();
    files
}

// ============================================================================
// A. Stability / MUST-REUSE Tests
// ============================================================================

#[test]
fn shader_cache_source_contains_no_inline_tests() {
    let source = include_str!("../shader_cache.rs");
    assert!(
        !source.contains("#[test]"),
        "inline #[test] items in shader_cache.rs would perturb sources_digest() on test edits"
    );
}

#[test]
fn unset_extra_switches_preserve_settings_digest_while_present_empty_differs() {
    let base = base_inputs();
    let base_extra = collect_extra_switches(larp_shader::SWITCHES, |_| None);
    assert!(base_extra.is_empty());
    let expected_settings = settings_digest_from(&SettingsKeyInputs {
        extra_switches: &base_extra,
        ..base.settings
    });
    let expected = build_digest(&BuildKeyInputs {
        settings: SettingsKeyInputs {
            extra_switches: &base_extra,
            ..base.settings
        },
        ..base
    });

    let extended_switches = [
        "LARP_LOOP_REPORT",
        "LARP_MESH_EDGE_FLAGS",
        "LARP_SHADER_LOOP_LIMIT",
        "LARP_SHADER_OPT",
        "TEST_EXTRA_A",
        "TEST_EXTRA_B",
    ];

    let unset_extra = collect_extra_switches(&extended_switches, |_| None);
    assert!(unset_extra.is_empty());
    assert_eq!(
        settings_digest_from(&SettingsKeyInputs {
            extra_switches: &unset_extra,
            ..base.settings
        }),
        expected_settings
    );
    assert_eq!(
        build_digest(&BuildKeyInputs {
            settings: SettingsKeyInputs {
                extra_switches: &unset_extra,
                ..base.settings
            },
            ..base
        }),
        expected
    );

    // Present-empty `Some("")` must be retained (since `!= "0"` switches treat
    // empty `""` as enabled) and must strictly differ from `None`, `Some("0")`,
    // and `Some("1")`.
    let single_switch = ["TEST_EXTRA_A"];
    let cases: Vec<(&str, [u8; 32])> = [
        ("None", None),
        ("Some(\"\")", Some("")),
        ("Some(\"0\")", Some("0")),
        ("Some(\"1\")", Some("1")),
    ]
    .into_iter()
    .map(|(label, raw)| {
        let extra = collect_extra_switches(&single_switch, |_| raw.map(OsString::from));
        if raw.is_none() {
            assert!(extra.is_empty());
        } else {
            assert_eq!(
                extra.get("TEST_EXTRA_A").map(Vec::as_slice),
                raw.map(str::as_bytes)
            );
        }
        let settings_digest = settings_digest_from(&SettingsKeyInputs {
            extra_switches: &extra,
            ..base.settings
        });
        let digest = build_digest(&BuildKeyInputs {
            settings: SettingsKeyInputs {
                extra_switches: &extra,
                ..base.settings
            },
            ..base
        });
        if raw.is_none() {
            assert_eq!(settings_digest, expected_settings);
            assert_eq!(digest, expected);
        }
        (label, digest)
    })
    .collect();
    assert_pairwise_distinct(&cases);
}

#[test]
fn switch_order_and_duplicates_preserve_build_digest() {
    let base = base_inputs();
    let env_map = HashMap::from([
        ("TEST_EXTRA_ALPHA", OsString::from("on")),
        ("TEST_EXTRA_BETA", OsString::from("42")),
        ("TEST_EXTRA_EMPTY", OsString::new()),
        ("LARP_MESH_EDGE_FLAGS", OsString::from("1")),
    ]);

    let order_one = [
        "TEST_EXTRA_BETA",
        "TEST_EXTRA_UNSET_X",
        "TEST_EXTRA_EMPTY",
        "LARP_MESH_EDGE_FLAGS",
        "TEST_EXTRA_ALPHA",
    ];
    let order_two = [
        "TEST_EXTRA_UNSET_Y",
        "TEST_EXTRA_ALPHA",
        "TEST_EXTRA_BETA",
        "LARP_MESH_EDGE_FLAGS",
        "TEST_EXTRA_EMPTY",
        "TEST_EXTRA_UNSET_X",
    ];
    let with_dups = [
        "TEST_EXTRA_BETA",
        "TEST_EXTRA_ALPHA",
        "TEST_EXTRA_EMPTY",
        "TEST_EXTRA_BETA",
        "LARP_MESH_EDGE_FLAGS",
        "TEST_EXTRA_ALPHA",
    ];

    let extra_1 = collect_extra_switches(&order_one, |k| env_map.get(k).cloned());
    let extra_2 = collect_extra_switches(&order_two, |k| env_map.get(k).cloned());
    let extra_3 = collect_extra_switches(&with_dups, |k| env_map.get(k).cloned());
    assert_eq!(extra_1, extra_2);
    assert_eq!(extra_1, extra_3);

    let digest_1 = build_digest(&BuildKeyInputs {
        settings: SettingsKeyInputs {
            mesh_edge_flags: true,
            extra_switches: &extra_1,
            ..base.settings
        },
        ..base
    });
    let digest_2 = build_digest(&BuildKeyInputs {
        settings: SettingsKeyInputs {
            mesh_edge_flags: true,
            extra_switches: &extra_2,
            ..base.settings
        },
        ..base
    });
    let digest_3 = build_digest(&BuildKeyInputs {
        settings: SettingsKeyInputs {
            mesh_edge_flags: true,
            extra_switches: &extra_3,
            ..base.settings
        },
        ..base
    });
    assert_eq!(digest_1, digest_2);
    assert_eq!(digest_1, digest_3);

    // Duplicate names with changing lookups resolve deterministically to the
    // final state (updating to a new value, updating to empty, or removing on
    // `None`).
    let mut seq = std::collections::VecDeque::from([
        Some(OsString::from("old")),
        Some(OsString::from("1")),
        Some(OsString::from("stale")),
        Some(OsString::from("final")),
        None,
    ]);
    let resolved = collect_extra_switches(
        &["TEST_EXTRA_Z", "TEST_EXTRA_A", "TEST_EXTRA_GONE", "TEST_EXTRA_Z", "TEST_EXTRA_GONE"],
        |_| seq.pop_front().unwrap(),
    );
    let canonical = BTreeMap::from([("TEST_EXTRA_A", b"1".to_vec()), ("TEST_EXTRA_Z", b"final".to_vec())]);
    assert_eq!(resolved, canonical);
    assert_eq!(
        build_digest(&BuildKeyInputs {
            settings: SettingsKeyInputs {
                extra_switches: &resolved,
                ..base.settings
            },
            ..base
        }),
        build_digest(&BuildKeyInputs {
            settings: SettingsKeyInputs {
                extra_switches: &canonical,
                ..base.settings
            },
            ..base
        })
    );
}

#[test]
fn typed_switches_are_skipped_by_extra_switch_collection() {
    let base = base_inputs();
    let baseline = build_digest(&base);

    let typed_switches = [
        "LARP_SHADER_LOOP_LIMIT",
        "LARP_SHADER_OPT",
        "LARP_SHADER_D2",
        "LARP_LOOP_REPORT",
        "LARP_MESH_EDGE_FLAGS",
        "LARP_HOST_NATIVE16",
    ];

    for sw in typed_switches {
        assert!(
            larp_shader::SWITCHES.contains(&sw),
            "typed switch `{sw}` must be listed in `larp_shader::SWITCHES`"
        );
    }

    // All typed-accessor switches are skipped by collect_extra_switches in
    // favor of the canonical typed fields on SettingsKeyInputs/BuildKeyInputs,
    // and unrelated LARP_* env vars not in `names` are ignored completely.
    for raw_env in [
        HashMap::new(),
        HashMap::from([
            ("LARP_SHADER_LOOP_LIMIT", OsString::from("1048576")),
            ("LARP_SHADER_OPT", OsString::from("0x7f")),
            ("LARP_SHADER_D2", OsString::from("on")),
            ("LARP_LOOP_REPORT", OsString::from("0")),
            ("LARP_MESH_EDGE_FLAGS", OsString::from("0")),
            ("LARP_HOST_NATIVE16", OsString::from("0")),
            ("TEST_UNRELATED_VAR", OsString::from("anything")),
            ("LARP_PIPELINE_BLOBS", OsString::from("0")),
        ]),
        HashMap::from([
            ("LARP_SHADER_LOOP_LIMIT", OsString::from("0x100000")),
            ("LARP_SHADER_OPT", OsString::from("  127  ")),
            ("LARP_SHADER_D2", OsString::from("off")),
            ("LARP_LOOP_REPORT", OsString::from("1")),
            ("LARP_MESH_EDGE_FLAGS", OsString::from("1")),
            ("LARP_HOST_NATIVE16", OsString::from("1")),
            ("LARP_GAME_DIR", OsString::from("unused-test-directory")),
        ]),
        HashMap::from([
            ("LARP_SHADER_LOOP_LIMIT", OsString::new()),
            ("LARP_SHADER_OPT", OsString::new()),
            ("LARP_SHADER_D2", OsString::new()),
            ("LARP_LOOP_REPORT", OsString::new()),
            ("LARP_MESH_EDGE_FLAGS", OsString::new()),
            ("LARP_HOST_NATIVE16", OsString::new()),
        ]),
    ] {
        for names in [&typed_switches[..], larp_shader::SWITCHES] {
            let extra = collect_extra_switches(names, |name| raw_env.get(name).cloned());
            assert!(
                extra.is_empty(),
                "typed switches must be skipped (and unset extra switches omitted): got {extra:?}"
            );
            assert_eq!(
                build_digest(&BuildKeyInputs {
                    settings: SettingsKeyInputs {
                        extra_switches: &extra,
                        ..base.settings
                    },
                    ..base
                }),
                baseline
            );
        }
    }

    // The per-program rule must not invalidate unrelated translations.
    let scoped = "LARP_WIDE_JOINS_ANY_GROUP";
    assert!(larp_shader::SWITCHES.contains(&scoped));
    let all_set = collect_extra_switches(larp_shader::SWITCHES, |_| Some(OsString::from("1")));
    for &sw in larp_shader::SWITCHES {
        if typed_switches.contains(&sw) || sw == scoped {
            assert!(
                !all_set.contains_key(sw),
                "typed or scoped switch `{sw}` must not be collected into extra_switches"
            );
        } else {
            assert_eq!(
                all_set.get(sw).map(Vec::as_slice),
                Some(&b"1"[..]),
                "extra switch `{sw}` in `larp_shader::SWITCHES` must be collected when set"
            );
        }
    }
}

#[test]
fn per_hash_rule_change_invalidates_only_affected_container() {
    let _guard = lock_cached();
    let dir = TempCacheDir::new();
    let cache = Cache::open(&dir.0).expect("open cache");

    let build_key = [0x33; 32];
    let container_a = b"console-dxbc-container-A";
    let container_b = b"console-dxbc-container-B";
    let rules_a = [0xA0; 32];
    let rules_b_v1 = [0xB1; 32];
    let rules_b_v2 = [0xB2; 32];

    let shader_a = sample_shader(1);
    let shader_b_v1 = sample_shader(2);
    let shader_b_v2 = sample_shader(3);

    let calls_a = AtomicUsize::new(0);
    let calls_b = AtomicUsize::new(0);

    let got_a = cached(
        &cache,
        "shader.dxil",
        &build_key,
        true,
        false,
        &rules_a,
        container_a,
        |_| {
            calls_a.fetch_add(1, Ordering::Relaxed);
            Ok(shader_a.clone())
        },
    )
    .expect("cache A");
    assert_eq!(got_a, shader_a);
    assert_eq!(calls_a.load(Ordering::Relaxed), 1);

    let got_b_v1 = cached(
        &cache,
        "shader.dxil",
        &build_key,
        true,
        false,
        &rules_b_v1,
        container_b,
        |_| {
            calls_b.fetch_add(1, Ordering::Relaxed);
            Ok(shader_b_v1.clone())
        },
    )
    .expect("cache B v1");
    assert_eq!(got_b_v1, shader_b_v1);
    assert_eq!(calls_b.load(Ordering::Relaxed), 1);

    // Reopen on-disk cache and update rules ONLY for container B.
    let reopened = Cache::open(&dir.0).expect("reopen cache");
    calls_a.store(0, Ordering::Relaxed);
    calls_b.store(0, Ordering::Relaxed);

    let warm_a = cached(
        &reopened,
        "shader.dxil",
        &build_key,
        true,
        false,
        &rules_a,
        container_a,
        |_| {
            calls_a.fetch_add(1, Ordering::Relaxed);
            panic!("container A must hit disk when only B's rules changed");
        },
    )
    .expect("warm hit A");
    assert_eq!(warm_a, shader_a);
    assert_eq!(calls_a.load(Ordering::Relaxed), 0);

    let updated_b = cached(
        &reopened,
        "shader.dxil",
        &build_key,
        true,
        false,
        &rules_b_v2,
        container_b,
        |_| {
            calls_b.fetch_add(1, Ordering::Relaxed);
            Ok(shader_b_v2.clone())
        },
    )
    .expect("retranslate B v2");
    assert_eq!(updated_b, shader_b_v2);
    assert_eq!(calls_b.load(Ordering::Relaxed), 1);
}

#[test]
fn cold_then_warm_reopen_hits_disk() {
    let _guard = lock_cached();
    let dir = TempCacheDir::new();
    let build_key = build_digest(&base_inputs());
    let rules = [0x77; 32];
    let container = b"shared-non-diagnostics-container";
    let expected = sample_shader(9);

    let (hits_before, misses_before) = counts();
    let cold_calls = AtomicUsize::new(0);
    {
        let cache = Cache::open(&dir.0).expect("open cold cache");
        let cold = cached(
            &cache,
            "shader.dxil",
            &build_key,
            true,
            false,
            &rules,
            container,
            |c| {
                assert_eq!(c, container);
                cold_calls.fetch_add(1, Ordering::Relaxed);
                Ok(expected.clone())
            },
        )
        .expect("cold translate");
        assert_eq!(cold, expected);
    }
    assert_eq!(cold_calls.load(Ordering::Relaxed), 1);
    assert_eq!(counts(), (hits_before, misses_before + 1));

    let warm_calls = AtomicUsize::new(0);
    let reopened = Cache::open(&dir.0).expect("reopen warm cache");
    let warm = cached(
        &reopened,
        "shader.dxil",
        &build_key,
        true,
        false,
        &rules,
        container,
        |_| {
            warm_calls.fetch_add(1, Ordering::Relaxed);
            Err("warm lookup must not invoke translate".to_owned())
        },
    )
    .expect("warm disk hit");
    assert_eq!(warm, expected);
    assert_eq!(warm_calls.load(Ordering::Relaxed), 0);
    assert_eq!(counts(), (hits_before + 1, misses_before + 1));
}

// ============================================================================
// B. Invalidation / MUST-MISS Tests
// ============================================================================

#[test]
fn every_build_key_dimension_independently_invalidates() {
    let base = base_inputs();
    let base_digest = build_digest(&base);

    let mut alt_sources = base.sources_digest;
    alt_sources[31] ^= 0x01;
    assert_ne!(
        build_digest(&BuildKeyInputs {
            sources_digest: alt_sources,
            ..base
        }),
        base_digest
    );

    assert_ne!(
        build_digest(&BuildKeyInputs {
            settings: SettingsKeyInputs {
                loop_limit: 4096,
                ..base.settings
            },
            ..base
        }),
        base_digest
    );

    assert_ne!(
        build_digest(&BuildKeyInputs {
            settings: SettingsKeyInputs {
                view_heap_limit: base.settings.view_heap_limit + 1,
                ..base.settings
            },
            ..base
        }),
        base_digest
    );

    assert_ne!(
        build_digest(&BuildKeyInputs {
            settings: SettingsKeyInputs {
                view_title_limit: base.settings.view_title_limit + 1,
                ..base.settings
            },
            ..base
        }),
        base_digest
    );

    assert_ne!(
        build_digest(&BuildKeyInputs {
            settings: SettingsKeyInputs {
                host_uses_wave32: !base.settings.host_uses_wave32,
                ..base.settings
            },
            ..base
        }),
        base_digest
    );

    assert_ne!(
        build_digest(&BuildKeyInputs {
            settings: SettingsKeyInputs {
                shader_opt: 0,
                ..base.settings
            },
            ..base
        }),
        base_digest
    );

    assert_ne!(
        build_digest(&BuildKeyInputs {
            settings: SettingsKeyInputs {
                loop_report: true,
                ..base.settings
            },
            ..base
        }),
        base_digest
    );

    assert_ne!(
        build_digest(&BuildKeyInputs {
            settings: SettingsKeyInputs {
                mesh_edge_flags: true,
                ..base.settings
            },
            ..base
        }),
        base_digest
    );

    let extra_names = ["TEST_EXTRA_MODE"];
    let extra_cases: Vec<(&str, [u8; 32])> = [
        ("None", None),
        ("empty", Some("")),
        ("0", Some("0")),
        ("1", Some("1")),
        ("2", Some("2")),
    ]
    .into_iter()
    .map(|(label, val)| {
        let extra = collect_extra_switches(&extra_names, |_| val.map(OsString::from));
        let digest = build_digest(&BuildKeyInputs {
            settings: SettingsKeyInputs {
                extra_switches: &extra,
                ..base.settings
            },
            ..base
        });
        (label, digest)
    })
    .collect();
    assert_pairwise_distinct(&extra_cases);
}

#[test]
fn settings_digest_tracks_every_setting_without_sources_digest() {
    let base = base_inputs();
    let base_settings_digest = settings_digest_from(&base.settings);
    assert_ne!(base_settings_digest, build_digest(&base));

    // Changing only `sources_digest` in `BuildKeyInputs` flips `build_digest`
    // while preserving `settings_digest_from` byte-identically.
    let mut alt_sources = base.sources_digest;
    alt_sources[0] ^= 0xff;
    let with_alt_sources = BuildKeyInputs {
        sources_digest: alt_sources,
        ..base
    };
    assert_ne!(build_digest(&with_alt_sources), build_digest(&base));
    assert_eq!(
        settings_digest_from(&with_alt_sources.settings),
        base_settings_digest
    );

    assert_ne!(
        settings_digest_from(&SettingsKeyInputs {
            loop_limit: 4096,
            ..base.settings
        }),
        base_settings_digest
    );
    assert_ne!(
        settings_digest_from(&SettingsKeyInputs {
            view_heap_limit: base.settings.view_heap_limit + 1,
            ..base.settings
        }),
        base_settings_digest
    );
    assert_ne!(
        settings_digest_from(&SettingsKeyInputs {
            view_title_limit: base.settings.view_title_limit + 1,
            ..base.settings
        }),
        base_settings_digest
    );
    assert_ne!(
        settings_digest_from(&SettingsKeyInputs {
            host_uses_wave32: !base.settings.host_uses_wave32,
            ..base.settings
        }),
        base_settings_digest
    );
    assert_ne!(
        settings_digest_from(&SettingsKeyInputs {
            shader_opt: 0,
            ..base.settings
        }),
        base_settings_digest
    );
    assert_ne!(
        settings_digest_from(&SettingsKeyInputs {
            loop_report: true,
            ..base.settings
        }),
        base_settings_digest
    );
    assert_ne!(
        settings_digest_from(&SettingsKeyInputs {
            mesh_edge_flags: true,
            ..base.settings
        }),
        base_settings_digest
    );

    let extra_names = ["TEST_EXTRA_MODE"];
    let switch_cases: Vec<(&str, [u8; 32])> = [
        ("None", None),
        ("Some(\"\")", Some("")),
        ("Some(\"0\")", Some("0")),
        ("Some(\"1\")", Some("1")),
    ]
    .into_iter()
    .map(|(label, val)| {
        let extra = collect_extra_switches(&extra_names, |_| val.map(OsString::from));
        let digest = settings_digest_from(&SettingsKeyInputs {
            extra_switches: &extra,
            ..base.settings
        });
        if val.is_none() {
            assert_eq!(digest, base_settings_digest);
        }
        (label, digest)
    })
    .collect();
    assert_pairwise_distinct(&switch_cases);
}

#[test]
fn switch_and_option_framing_prevents_domain_or_boundary_collisions() {
    let base = base_inputs();

    let sw_empty = BTreeMap::from([("A", Vec::new())]);
    let sw_a_bc = BTreeMap::from([("A", b"B=C".to_vec())]);
    let sw_ab_c = BTreeMap::from([("A=B", b"C".to_vec())]);
    let sw_two = BTreeMap::from([("A", b"B".to_vec()), ("C", b"1".to_vec())]);
    let sw_nul = BTreeMap::from([("A", b"B\0C=1".to_vec())]);

    let sw_fake_loop_report = BTreeMap::from([("loop_report", vec![1])]);
    let sw_fake_mesh = BTreeMap::from([("mesh_edge_flags", vec![1])]);

    let cases = [
        ("baseline (no extra switches)", build_digest(&base)),
        (
            "switch A -> empty",
            build_digest(&BuildKeyInputs {
                settings: SettingsKeyInputs {
                    extra_switches: &sw_empty,
                    ..base.settings
                },
                ..base
            }),
        ),
        (
            "switch A -> B=C",
            build_digest(&BuildKeyInputs {
                settings: SettingsKeyInputs {
                    extra_switches: &sw_a_bc,
                    ..base.settings
                },
                ..base
            }),
        ),
        (
            "switch A=B -> C",
            build_digest(&BuildKeyInputs {
                settings: SettingsKeyInputs {
                    extra_switches: &sw_ab_c,
                    ..base.settings
                },
                ..base
            }),
        ),
        (
            "switches A->B, C->1",
            build_digest(&BuildKeyInputs {
                settings: SettingsKeyInputs {
                    extra_switches: &sw_two,
                    ..base.settings
                },
                ..base
            }),
        ),
        (
            "switch A -> B\\0C=1",
            build_digest(&BuildKeyInputs {
                settings: SettingsKeyInputs {
                    extra_switches: &sw_nul,
                    ..base.settings
                },
                ..base
            }),
        ),
        (
            "opt loop_report=true",
            build_digest(&BuildKeyInputs {
                settings: SettingsKeyInputs {
                    loop_report: true,
                    ..base.settings
                },
                ..base
            }),
        ),
        (
            "switch loop_report=[1]",
            build_digest(&BuildKeyInputs {
                settings: SettingsKeyInputs {
                    extra_switches: &sw_fake_loop_report,
                    ..base.settings
                },
                ..base
            }),
        ),
        (
            "opt mesh_edge_flags=true",
            build_digest(&BuildKeyInputs {
                settings: SettingsKeyInputs {
                    mesh_edge_flags: true,
                    ..base.settings
                },
                ..base
            }),
        ),
        (
            "switch mesh_edge_flags=[1]",
            build_digest(&BuildKeyInputs {
                settings: SettingsKeyInputs {
                    extra_switches: &sw_fake_mesh,
                    ..base.settings
                },
                ..base
            }),
        ),
    ];

    assert_pairwise_distinct(&cases);
}

#[test]
fn cached_isolates_all_per_entry_dimensions_on_disk() {
    let _guard = lock_cached();
    let dir = TempCacheDir::new();
    let cache = Cache::open(&dir.0).expect("open cache");

    let base_id: &'static str = "shader.dxil";
    let base_build = [0x10; 32];
    let base_wave32 = true;
    let base_diag = false;
    let base_rules = [0x20; 32];
    let base_container = b"dxbc-container-bytes-0000".to_vec();
    let base_shader = sample_shader(10);

    let base_calls = AtomicUsize::new(0);
    let got_base = cached(
        &cache,
        base_id,
        &base_build,
        base_wave32,
        base_diag,
        &base_rules,
        &base_container,
        |_| {
            base_calls.fetch_add(1, Ordering::Relaxed);
            Ok(base_shader.clone())
        },
    )
    .expect("populate base entry");
    assert_eq!(got_base, base_shader);
    assert_eq!(base_calls.load(Ordering::Relaxed), 1);
    assert_eq!(cached_files(&dir.0).len(), 1);

    // Two calls with `diagnostics: false` (e.g. non-diagnostics and diagnostics
    // builds translating a container whose output does not differ by
    // diagnostics) must share the exact same on-disk entry.
    let reopened = Cache::open(&dir.0).expect("reopen cache");
    let (hits_before, misses_before) = counts();
    let shared_non_diag = cached(
        &reopened,
        base_id,
        &base_build,
        base_wave32,
        false,
        &base_rules,
        &base_container,
        |_| panic!("second `diagnostics: false` lookup must hit shared on-disk entry"),
    )
    .expect("shared `diagnostics: false` warm hit");
    assert_eq!(shared_non_diag, base_shader);
    assert_eq!(counts(), (hits_before + 1, misses_before));
    assert_eq!(cached_files(&dir.0).len(), 1);

    let mut alt_build = base_build;
    alt_build[0] ^= 1;
    let mut alt_rules = base_rules;
    alt_rules[31] ^= 1;
    let mut alt_container = base_container.clone();
    *alt_container.last_mut().expect("non-empty") ^= 1;

    type EntryCase = (&'static str, &'static str, [u8; 32], bool, bool, [u8; 32], Vec<u8>, u8);
    let variants: Vec<EntryCase> = vec![
        ("build", base_id, alt_build, base_wave32, base_diag, base_rules, base_container.clone(), 11),
        ("wave32", base_id, base_build, !base_wave32, base_diag, base_rules, base_container.clone(), 12),
        ("diagnostics", base_id, base_build, base_wave32, !base_diag, base_rules, base_container.clone(), 13),
        ("rules", base_id, base_build, base_wave32, base_diag, alt_rules, base_container.clone(), 14),
        ("id", "shader-quad-mask.dxil", base_build, base_wave32, base_diag, base_rules, base_container.clone(), 15),
        ("container", base_id, base_build, base_wave32, base_diag, base_rules, alt_container, 16),
    ];

    for (dim, id, build_k, wave32, diag, rules, container, seed) in &variants {
        let expected = sample_shader(*seed);
        let calls = AtomicUsize::new(0);
        let got = cached(
            &cache,
            id,
            build_k,
            *wave32,
            *diag,
            rules,
            container,
            |c| {
                assert_eq!(c, container.as_slice());
                calls.fetch_add(1, Ordering::Relaxed);
                Ok(expected.clone())
            },
        )
        .unwrap_or_else(|e| panic!("variant `{dim}` failed: {e}"));
        assert_eq!(calls.load(Ordering::Relaxed), 1, "variant `{dim}` must miss initially");
        assert_eq!(got, expected);
        assert_ne!(got, base_shader);

        // Warm hit on the newly cached variant.
        let warm = cached(&cache, id, build_k, *wave32, *diag, rules, container, |_| {
            panic!("variant `{dim}` must hit disk on second lookup")
        })
        .expect("variant warm hit");
        assert_eq!(warm, expected);

        // Baseline entry must remain intact and unclobbered on disk.
        let intact_base = cached(
            &cache,
            base_id,
            &base_build,
            base_wave32,
            base_diag,
            &base_rules,
            &base_container,
            |_| panic!("base entry was clobbered by variant `{dim}`"),
        )
        .expect("base entry still warm");
        assert_eq!(intact_base, base_shader);
    }
}

#[test]
fn encode_decode_full_roundtrip_all_fields_and_variants() {
    let all_roots = [
        RootType::Constants,
        RootType::Descriptor,
        RootType::Table,
        RootType::ImmediateSampler,
        RootType::ResourceHeap,
        RootType::SamplerHeap,
        RootType::Other(0),
        RootType::Other(260),
    ];

    for stage in STAGES {
        let empty = HostShader {
            stage,
            ..minimal_shader()
        };
        assert_eq!(decode(&encode(&empty)), Some(empty));

        let rich = HostShader {
            stage,
            dxil: (0u8..=255).collect(),
            user_data: all_roots
                .iter()
                .enumerate()
                .map(|(i, &root)| UserData {
                    index: i as u32 * 4,
                    slot: (i as u8).saturating_mul(31),
                    root,
                    dword: u32::MAX - i as u32,
                })
                .collect(),
            samplers: vec![
                [0, 1, 2, 3],
                [0xDEAD_BEEF, 0xCAFE_BABE, 0x0123_4567, u32::MAX],
            ],
            static_samplers: vec![
                StaticSampler {
                    filter: 0x15,
                    address: [1, 2, 3],
                    mip_lod_bias: -3.875,
                    max_anisotropy: 16,
                    comparison: 5,
                    border: 2,
                    min_lod: -0.0,
                    max_lod: 15.996_094,
                },
                StaticSampler {
                    filter: 0x155,
                    address: [4, 5, 1],
                    mip_lod_bias: 2.003_906_3,
                    max_anisotropy: 1,
                    comparison: 0,
                    border: 0,
                    min_lod: 0.125,
                    max_lod: 1000.5,
                },
            ],
            root_cbvs: vec![0, 7, 255],
            root_srvs: vec![1, 64, 252, 254],
            root_uavs: vec![2, 128, 253],
            root_indexed_views: (0u8..=31)
                .map(|shift| RootIndexedView {
                    table_slot: shift,
                    constant_slot: 255 - shift,
                    constant_dword: u32::from(shift) * 3,
                    byte_offset: u32::from(shift) * 32,
                    shift,
                })
                .collect(),
            half_views: vec![(0, 0), (127, 4096), (255, u32::MAX)],
            half_accesses: 0x1234_5678,
            lds_meetings: [42, 19],
            constant_reads: vec![
                (0, 0, 16, 0),
                (252, 12, 256, 7),
                (255, u32::MAX, u32::MAX - 1, 99),
            ],
            slot_views: vec![(0, 0), (12, 34), (255, larp_shader::emit::EVERY_ENTRY)],
        };

        let encoded = encode(&rich);
        let decoded = decode(&encoded).expect("decode valid HostShader");
        assert_eq!(decoded, rich);
        // Confirm exact f32 bit preservation (including -0.0f32).
        assert_eq!(
            decoded.static_samplers[0].min_lod.to_bits(),
            (-0.0f32).to_bits()
        );
        assert_eq!(
            decoded.static_samplers[0].mip_lod_bias.to_bits(),
            rich.static_samplers[0].mip_lod_bias.to_bits()
        );
    }
}

fn single_byte_diff_offset(a: &HostShader, b: &HostShader) -> usize {
    let ea = encode(a);
    let eb = encode(b);
    assert_eq!(ea.len(), eb.len());
    let diffs: Vec<usize> = ea
        .iter()
        .zip(&eb)
        .enumerate()
        .filter_map(|(idx, (x, y))| (x != y).then_some(idx))
        .collect();
    assert_eq!(diffs.len(), 1, "expected exactly 1 differing byte");
    diffs[0]
}

#[test]
fn decode_rejects_corrupt_truncated_trailing_and_out_of_range_inputs() {
    // 1. Empty slice.
    assert_eq!(decode(&[]), None);

    let full = sample_shader(5);
    let encoded = encode(&full);
    assert_eq!(decode(&encoded), Some(full.clone()));

    // 2. Wrong magic.
    let mut bad_magic = encoded.clone();
    bad_magic[..4].copy_from_slice(b"VSH1");
    assert_eq!(decode(&bad_magic), None);

    // 3. Invalid stage (8 and u32::MAX).
    for invalid_stage in [8u32, u32::MAX] {
        let mut bad_stage = encoded.clone();
        bad_stage[4..8].copy_from_slice(&invalid_stage.to_le_bytes());
        assert_eq!(decode(&bad_stage), None);
    }

    // 4. Every truncated prefix length 0..encoded.len().
    for len in 0..encoded.len() {
        assert_eq!(
            decode(&encoded[..len]),
            None,
            "truncated prefix of length {len}/{} must be rejected",
            encoded.len()
        );
    }

    // 5. Trailing byte.
    let mut with_trailing = encoded.clone();
    with_trailing.push(0);
    assert_eq!(decode(&with_trailing), None);

    // 6. Out-of-range u8 slots (`slot = 256`) on every u8-encoded word field.
    let mut ud_1 = minimal_shader();
    ud_1.user_data.push(UserData {
        index: 0,
        slot: 1,
        root: RootType::Constants,
        dword: 0,
    });
    let mut ud_2 = ud_1.clone();
    ud_2.user_data[0].slot = 2;
    let offset = single_byte_diff_offset(&ud_1, &ud_2);
    let mut bad_ud_slot = encode(&ud_1);
    bad_ud_slot[offset..offset + 4].copy_from_slice(&256u32.to_le_bytes());
    assert_eq!(decode(&bad_ud_slot), None);

    let mut riv_base = minimal_shader();
    riv_base.root_indexed_views.push(RootIndexedView {
        table_slot: 1,
        constant_slot: 1,
        constant_dword: 0,
        byte_offset: 0,
        shift: 1,
    });
    let mut riv_table_2 = riv_base.clone();
    riv_table_2.root_indexed_views[0].table_slot = 2;
    let table_offset = single_byte_diff_offset(&riv_base, &riv_table_2);
    let mut bad_table_slot = encode(&riv_base);
    bad_table_slot[table_offset..table_offset + 4].copy_from_slice(&256u32.to_le_bytes());
    assert_eq!(decode(&bad_table_slot), None);

    let mut riv_const_2 = riv_base.clone();
    riv_const_2.root_indexed_views[0].constant_slot = 2;
    let const_offset = single_byte_diff_offset(&riv_base, &riv_const_2);
    let mut bad_const_slot = encode(&riv_base);
    bad_const_slot[const_offset..const_offset + 4].copy_from_slice(&256u32.to_le_bytes());
    assert_eq!(decode(&bad_const_slot), None);

    // 7. Out-of-range shift (`shift = 32` and `shift = 256`).
    let mut riv_shift_2 = riv_base.clone();
    riv_shift_2.root_indexed_views[0].shift = 2;
    let shift_offset = single_byte_diff_offset(&riv_base, &riv_shift_2);
    for invalid_shift in [32u32, 256u32] {
        let mut bad_shift = encode(&riv_base);
        bad_shift[shift_offset..shift_offset + 4].copy_from_slice(&invalid_shift.to_le_bytes());
        assert_eq!(decode(&bad_shift), None);
    }

    let mut hv_1 = minimal_shader();
    hv_1.half_views.push((1, 0));
    let mut hv_2 = hv_1.clone();
    hv_2.half_views[0].0 = 2;
    let hv_offset = single_byte_diff_offset(&hv_1, &hv_2);
    let mut bad_hv_slot = encode(&hv_1);
    bad_hv_slot[hv_offset..hv_offset + 4].copy_from_slice(&256u32.to_le_bytes());
    assert_eq!(decode(&bad_hv_slot), None);

    let mut cr_1 = minimal_shader();
    cr_1.constant_reads.push((1, 0, 16, 0));
    let mut cr_2 = cr_1.clone();
    cr_2.constant_reads[0].0 = 2;
    let cr_offset = single_byte_diff_offset(&cr_1, &cr_2);
    let mut bad_cr_slot = encode(&cr_1);
    bad_cr_slot[cr_offset..cr_offset + 4].copy_from_slice(&256u32.to_le_bytes());
    assert_eq!(decode(&bad_cr_slot), None);

    let mut sv_1 = minimal_shader();
    sv_1.slot_views.push((1, 0));
    let mut sv_2 = sv_1.clone();
    sv_2.slot_views[0].0 = 2;
    let sv_offset = single_byte_diff_offset(&sv_1, &sv_2);
    let mut bad_sv_slot = encode(&sv_1);
    bad_sv_slot[sv_offset..sv_offset + 4].copy_from_slice(&256u32.to_le_bytes());
    assert_eq!(decode(&bad_sv_slot), None);

    // 8. Huge count `u32::MAX` across every length-prefixed list/vector in the
    // 104-byte minimal encoding must fail fast without panic or OOM.
    let minimal_bytes = encode(&minimal_shader());
    assert_eq!(minimal_bytes.len(), 104);
    for count_offset in [8usize, 12, 16, 20, 24, 28, 32, 36, 40, 56, 60, 100] {
        let mut huge = minimal_bytes.clone();
        huge[count_offset..count_offset + 4].copy_from_slice(&u32::MAX.to_le_bytes());
        assert_eq!(
            decode(&huge),
            None,
            "u32::MAX count at byte offset {count_offset} must return None cleanly"
        );
    }
}

#[test]
fn corrupt_on_disk_entry_self_heals_and_re_caches() {
    let _guard = lock_cached();
    let dir = TempCacheDir::new();
    let cache = Cache::open(&dir.0).expect("open cache");

    let build_key = [0x99; 32];
    let rules = [0x88; 32];
    let container = b"self-healing-dxbc-container";
    let initial = sample_shader(21);

    let init_calls = AtomicUsize::new(0);
    let got = cached(
        &cache,
        "shader.dxil",
        &build_key,
        true,
        false,
        &rules,
        container,
        |_| {
            init_calls.fetch_add(1, Ordering::Relaxed);
            Ok(initial.clone())
        },
    )
    .expect("initial populate");
    assert_eq!(got, initial);
    assert_eq!(init_calls.load(Ordering::Relaxed), 1);

    let files = cached_files(&dir.0);
    assert_eq!(files.len(), 1);
    let entry_path = &files[0];

    let corruptions: [(&str, fn(&mut Vec<u8>)); 3] = [
        ("wrong magic", |bytes| bytes[..4].copy_from_slice(b"VSH1")),
        ("truncated", |bytes| bytes.truncate(10)),
        ("trailing byte", |bytes| bytes.push(0xEE)),
    ];

    for (idx, (kind, corrupt)) in corruptions.into_iter().enumerate() {
        let mut damaged = fs::read(entry_path).expect("read cached entry");
        corrupt(&mut damaged);
        fs::write(entry_path, &damaged).expect("write damaged entry");

        let healed_shader = sample_shader(30 + idx as u8);
        let heal_calls = AtomicUsize::new(0);
        let (hits_before, misses_before) = counts();

        let healed = cached(
            &cache,
            "shader.dxil",
            &build_key,
            true,
            false,
            &rules,
            container,
            |_| {
                heal_calls.fetch_add(1, Ordering::Relaxed);
                Ok(healed_shader.clone())
            },
        )
        .unwrap_or_else(|e| panic!("self-heal failed for `{kind}`: {e}"));
        assert_eq!(
            heal_calls.load(Ordering::Relaxed),
            1,
            "`{kind}` corruption must re-translate once"
        );
        assert_eq!(healed, healed_shader);
        assert_eq!(counts(), (hits_before, misses_before + 1));

        // Subsequent lookup hits the healed on-disk entry with 0 translate calls.
        let warm = cached(
            &cache,
            "shader.dxil",
            &build_key,
            true,
            false,
            &rules,
            container,
            |_| panic!("healed `{kind}` entry must hit disk cleanly"),
        )
        .expect("warm hit after self-heal");
        assert_eq!(warm, healed_shader);
        assert_eq!(counts(), (hits_before + 1, misses_before + 1));
    }
}

#[test]
fn translate_error_does_not_poison_cache() {
    let _guard = lock_cached();
    let dir = TempCacheDir::new();
    let cache = Cache::open(&dir.0).expect("open cache");

    let build_key = [0xC1; 32];
    let rules = [0xD2; 32];
    let container = b"container-failing-then-succeeding";

    let fail_calls = AtomicUsize::new(0);
    let err = cached(
        &cache,
        "shader.dxil",
        &build_key,
        true,
        false,
        &rules,
        container,
        |_| {
            fail_calls.fetch_add(1, Ordering::Relaxed);
            Err("GFX10 code at 0x10: synthetic test failure".to_owned())
        },
    )
    .expect_err("translate failure must propagate");
    assert!(
        err.contains("synthetic test failure"),
        "unexpected error text: {err}"
    );
    assert_eq!(fail_calls.load(Ordering::Relaxed), 1);
    assert!(
        cached_files(&dir.0).is_empty(),
        "failed translation must not publish any file in cache directory"
    );

    let expected = sample_shader(40);
    let ok_calls = AtomicUsize::new(0);
    let (hits_before, misses_before) = counts();
    let populated = cached(
        &cache,
        "shader.dxil",
        &build_key,
        true,
        false,
        &rules,
        container,
        |_| {
            ok_calls.fetch_add(1, Ordering::Relaxed);
            Ok(expected.clone())
        },
    )
    .expect("subsequent valid translation succeeds");
    assert_eq!(populated, expected);
    assert_eq!(ok_calls.load(Ordering::Relaxed), 1);
    assert_eq!(cached_files(&dir.0).len(), 1);
    assert_eq!(counts(), (hits_before, misses_before + 1));

    let warm = cached(
        &cache,
        "shader.dxil",
        &build_key,
        true,
        false,
        &rules,
        container,
        |_| panic!("cached translation must hit disk"),
    )
    .expect("warm hit after recovery");
    assert_eq!(warm, expected);
    assert_eq!(counts(), (hits_before + 1, misses_before + 1));
}

#[test]
#[ignore = "requires D3D12 with shader model 6.6"]
fn page_boundary_shader_cache_replays_dispatch() {
    use larp_shader::emit::{self, host::Host};

    let _guard = lock_cached();
    let host = Host::new().expect("D3D12 host");
    let unique = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("larp-shader-boundary-{}-{unique}", std::process::id()));
    let cache = Cache::open(&dir).expect("create empty shader cache");
    let lookup = |cache: &Cache, container: &[u8], translate_fn: fn(&[u8]) -> Result<HostShader, String>| {
        let build = build();
        let c = Container::parse(container).unwrap();
        let h = emit::container_hash(&c);
        cached_with(
            cache,
            "shader.dxil",
            build,
            emit::host_uses_wave32(),
            emit::differs_by_diagnostics_hash(h),
            &c,
            h,
            container,
            || {
                let shader = translate_fn(container)?;
                let meta = NativeMeta {
                    used: Vec::new(),
                    stores: false,
                    stores_by_address: false,
                    stores_images: false,
                    threads: None,
                    depth_first: false,
                    diag: None,
                };
                let facts = emit::ProgramFacts::from_bits(0).expect("no facts");
                Ok((shader, meta, None, facts, emit::rules_for_with_code(&c, h, None, facts)))
            },
        )
        .expect("load shader translation")
        .0
    };

    let before = counts();
    page_boundary::resident_boundary_load(&host, |container| {
        lookup(&cache, container, |bytes| emit::translate(bytes).map_err(|e| e.to_string()))
    });
    assert_eq!(counts(), (before.0, before.1 + 1), "cold dispatch must translate");

    cache.wait_for_writes_for_test();
    let cache = Cache::open(&dir).expect("reopen populated shader cache");
    page_boundary::resident_boundary_load(&host, |container| {
        lookup(&cache, container, |_| panic!("disk cache did not serve the translation"))
    });
    assert_eq!(counts(), (before.0 + 1, before.1 + 1), "warm dispatch must load from disk");
    std::fs::remove_dir_all(dir).expect("remove test shader cache");
}

#[test]
fn scoped_rules_invalidation_preserves_unaffected_cache_entries() {
    let _guard = lock_cached();

    let unique = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("larp-shader-scoped-{}-{unique}", std::process::id()));
    let cache = Cache::open(&dir).expect("open scoped cache");

    let stub = |tag: u8| -> HostShader {
        HostShader {
            stage: HwStage::Cs,
            dxil: vec![0x44, 0x58, 0x42, 0x43, tag],
            user_data: Vec::new(),
            samplers: Vec::new(),
            static_samplers: Vec::new(),
            root_cbvs: Vec::new(),
            root_srvs: Vec::new(),
            root_uavs: Vec::new(),
            root_indexed_views: Vec::new(),
            half_views: Vec::new(),
            half_accesses: 0,
            lds_meetings: [0, 0],
            constant_reads: Vec::new(),
            slot_views: Vec::new(),
        }
    };

    let build_digest = [0xAAu8; 32];
    let containers: [&[u8]; 4] = [
        b"bucket-rayquery",
        b"bucket-alike",
        b"bucket-own-bits",
        b"bucket-plain",
    ];
    let base_rules: [[u8; 32]; 4] = [[1u8; 32], [2u8; 32], [3u8; 32], [0u8; 32]];

    let run_pass = |rules: &[[u8; 32]; 4]| -> usize {
        let misses = AtomicUsize::new(0);
        for (i, &c) in containers.iter().enumerate() {
            let tag = i as u8;
            let got = cached(&cache, "shader.dxil", &build_digest, true, false, &rules[i], c, |_| {
                misses.fetch_add(1, Ordering::Relaxed);
                Ok(stub(tag))
            })
            .expect("cached lookup");
            assert_eq!(got.dxil, vec![0x44, 0x58, 0x42, 0x43, tag]);
        }
        misses.load(Ordering::Relaxed)
    };

    // Cold pass: all 4 entries miss.
    assert_eq!(run_pass(&base_rules), 4);
    // Warm pass: all 4 hit on disk.
    assert_eq!(run_pass(&base_rules), 0);

    // Independent change in each scoped bucket invalidates only that 1 entry; 3 remain warm.
    for bucket in 0..3 {
        let mut mutated = base_rules;
        mutated[bucket][0] ^= 0xFF;
        assert_eq!(run_pass(&mutated), 1, "bucket {bucket} flip must miss exactly 1 entry");
        // Immediate replay with the mutated rules is 100% warm again.
        assert_eq!(run_pass(&mutated), 0);
    }

    // Aux-only edit leaves both `build_digest` and `rules` unchanged: 0 misses.
    assert_eq!(run_pass(&base_rules), 0);
    std::fs::remove_dir_all(dir).expect("remove test scoped cache");
}

#[test]
fn a_host_float_mode_changes_the_translation_identity() {
    let base = base_inputs();
    let digests = |host_float_bits| {
        let settings = SettingsKeyInputs { host_float_bits, ..base.settings };
        (
            settings_digest_from(&settings),
            build_digest(&BuildKeyInputs { settings, ..base }),
        )
    };
    let (settings_zero, build_zero) = digests(0);
    let (settings_one, build_one) = digests(1);
    let (settings_all, build_all) = digests(0b111);
    assert_ne!(settings_zero, settings_one);
    assert_ne!(settings_one, settings_all);
    assert_ne!(build_zero, build_one);
    assert_ne!(build_one, build_all);
    assert_eq!(digests(0b101), digests(0b101));
}

#[test]
fn host_vendor_changes_both_translation_digests() {
    let base = base_inputs();
    let settings = SettingsKeyInputs { host_nvidia: !base.settings.host_nvidia, ..base.settings };
    assert_ne!(settings_digest_from(&settings), settings_digest_from(&base.settings));
    assert_ne!(build_digest(&BuildKeyInputs { settings, ..base }), build_digest(&base));
}

#[test]
fn native_f16_changes_both_translation_digests() {
    let base = base_inputs();
    let settings = SettingsKeyInputs { native_f16: true, ..base.settings };
    assert_ne!(settings_digest_from(&settings), settings_digest_from(&base.settings));
    assert_ne!(build_digest(&BuildKeyInputs { settings, ..base }), build_digest(&base));
}

#[test]
fn resolved_host_settings_change_both_keys() {
    let base = base_inputs();
    let check = |settings| {
        assert_ne!(settings_digest_from(&settings), settings_digest_from(&base.settings));
        assert_ne!(build_digest(&BuildKeyInputs { settings, ..base }), build_digest(&base));
    };
    check(SettingsKeyInputs { bvh_fences_enabled: true, ..base.settings });
    check(SettingsKeyInputs { heap_first_lane_enabled: true, ..base.settings });
    check(SettingsKeyInputs { coherent_views_enabled: true, ..base.settings });
    check(SettingsKeyInputs { loop_exit: true, ..base.settings });
    check(SettingsKeyInputs { join_edges: true, ..base.settings });
    check(SettingsKeyInputs { defer_pixel_discards: true, ..base.settings });
    check(SettingsKeyInputs { single_return: true, ..base.settings });
    check(SettingsKeyInputs { shader_d2: true, ..base.settings });
    check(SettingsKeyInputs { no_live_quads: Some("all"), ..base.settings });
    check(SettingsKeyInputs { barycentrics_emulated: true, ..base.settings });
    check(SettingsKeyInputs { host_is_intel: true, ..base.settings });
    check(SettingsKeyInputs { intel_forms: 1, ..base.settings });
}

#[allow(dead_code)]
#[path = "../../../larp-shader/tests/page_boundaries/page_boundary_input.rs"]
mod test_input;

struct ScratchDir(PathBuf);

impl ScratchDir {
    fn new(tag: &str) -> Self {
        static SEQ: AtomicUsize = AtomicUsize::new(0);
        let n = SEQ.fetch_add(1, Ordering::Relaxed);
        let nonce = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "larp-vsh2-{tag}-{}-{nonce}-{n}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }
}

impl Drop for ScratchDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn corrupt_xbch_container(unpacked: u64) -> Vec<u8> {
    let write_u32 = |buf: &mut [u8], at: usize, v: u32| {
        buf[at..at + 4].copy_from_slice(&v.to_le_bytes());
    };
    const DXIL_PART: usize = 36;
    const PART_DATA: usize = DXIL_PART + 8;
    const XDAT: usize = PART_DATA + 24;
    const NATIVE_BLOB: usize = XDAT + 24;
    let junk_zlib = [0xFFu8; 16];
    let mut c = vec![0u8; NATIVE_BLOB];
    c[..4].copy_from_slice(b"DXBC");
    write_u32(&mut c, 20, 1);
    write_u32(&mut c, 28, 1);
    write_u32(&mut c, 32, DXIL_PART as u32);
    c[DXIL_PART..DXIL_PART + 4].copy_from_slice(b"DXIL");
    write_u32(&mut c, PART_DATA, 0x50066);
    c[PART_DATA + 8..PART_DATA + 12].copy_from_slice(b"DXIL");
    write_u32(&mut c, PART_DATA + 12, 0x106);
    c[XDAT..XDAT + 4].copy_from_slice(b"XDAT");
    write_u32(&mut c, XDAT + 4, 1);
    write_u32(&mut c, XDAT + 8, 0x24);
    write_u32(&mut c, XDAT + 12, 0x0d);
    write_u32(&mut c, XDAT + 16, (NATIVE_BLOB - PART_DATA) as u32);
    write_u32(&mut c, XDAT + 20, (24 + junk_zlib.len()) as u32);
    c.extend(b"XBCH");
    c.extend(3_u32.to_le_bytes());
    c.extend((junk_zlib.len() as u64).to_le_bytes());
    c.extend(unpacked.to_le_bytes());
    c.extend_from_slice(&junk_zlib);
    let size = c.len().next_multiple_of(4);
    c.resize(size, 0);
    write_u32(&mut c, 24, size as u32);
    write_u32(&mut c, DXIL_PART + 4, (size - PART_DATA) as u32);
    write_u32(&mut c, PART_DATA + 4, ((size - PART_DATA) / 4) as u32);
    c
}

fn sample_shader_and_meta() -> (HostShader, NativeMeta) {
    let shader = HostShader {
        stage: HwStage::Ps,
        dxil: vec![1, 2, 3, 4, 5],
        user_data: vec![
            UserData { index: 0, slot: 1, root: RootType::Constants, dword: 2 },
            UserData { index: 3, slot: 2, root: RootType::Other(7), dword: 0 },
        ],
        samplers: vec![[1, 2, 3, 4]],
        static_samplers: vec![StaticSampler::from_words([0x1122_3344, 0x5566_7788, 0, 0])],
        root_cbvs: vec![0, 2],
        root_srvs: vec![1],
        root_uavs: vec![3],
        root_indexed_views: vec![RootIndexedView {
            table_slot: 1,
            constant_slot: 0,
            constant_dword: 4,
            byte_offset: 32,
            shift: 5,
        }],
        half_views: vec![(2, 8)],
        half_accesses: 3,
        lds_meetings: [4, 2],
        constant_reads: vec![(0, 1, 64, 1)],
        slot_views: vec![(1, 0), (2, u32::MAX)],
    };
    let meta = NativeMeta {
        used: vec![
            UsedResource {
                kind: ResourceType::Srv,
                root: RootType::Table,
                table_offset_dwords: 4,
                lower_bound: 0,
                stride: 16,
                dwords: 8,
                user_data: 2,
                slot: 1,
            },
            UsedResource {
                kind: ResourceType::Other(9),
                root: RootType::ResourceHeap,
                table_offset_dwords: 0,
                lower_bound: 3,
                stride: 0,
                dwords: 4,
                user_data: 0,
                slot: 5,
            },
        ],
        stores: true,
        stores_by_address: false,
        stores_images: true,
        threads: Some([8, 8, 1]),
        depth_first: true,
        diag: Some((7, [1, 2, 3])),
    };
    (shader, meta)
}

#[test]
fn vsh2_encode_decode_round_trips_all_fields() {
    let _guard = lock_cached();
    let (shader, meta) = sample_shader_and_meta();
    let code_key = Some((704, 0x38bf_6bf8_a176_2414));
    let rules = [0x5Au8; 32];
    let facts = emit::ProgramFacts::from_bits(0b110_0101).expect("valid facts");
    let encoded = encode_entry(&shader, &meta, code_key, facts, &rules);
    assert_eq!(&encoded[..4], b"VSH2");

    let decoded = decode_entry(&encoded).expect("valid VSH2 must decode");
    assert_eq!(decoded.shader, shader);
    assert_eq!(decoded.meta, meta);
    assert_eq!(decoded.code_key, code_key);
    assert_eq!(decoded.facts, facts);
    assert_eq!(decoded.rules, rules);

    let rules_pos = encoded
        .windows(32)
        .position(|w| w == rules)
        .expect("rules bytes in VSH2");
    let flags_pos = rules_pos - 44;
    let mut bad_flags = encoded.clone();
    let raw_flags = u32::from_le_bytes(bad_flags[flags_pos..flags_pos + 4].try_into().unwrap());
    assert_eq!(raw_flags >> 8, 0b110_0101);
    bad_flags[flags_pos..flags_pos + 4].copy_from_slice(&(raw_flags | ((1u32 << 7) << 8)).to_le_bytes());
    assert!(decode_entry(&bad_flags).is_none());

    // Corruptions / older headers must be rejected cleanly.
    let mut bad_magic = encoded.clone();
    bad_magic[3] = b'1';
    assert!(decode_entry(&bad_magic).is_none());
    assert!(decode_entry(&encoded[..encoded.len() - 1]).is_none());
    let mut trailing = encoded.clone();
    trailing.push(0);
    assert!(decode_entry(&trailing).is_none());
}

#[test]
fn vsh2_warm_hit_skips_decompression_and_isa_decode() {
    let _guard = lock_cached();
    let dir = ScratchDir::new("warm-hit");
    let cache = Cache::open(&dir.0).unwrap();

    // 1) Real compute container with s_endpgm: cold miss -> flush -> warm hit without calling translate.
    let container = test_input::boundary_container(&[0xBF81_0000], 4, 0, [8, 8, 1]);
    let c = Container::parse(&container).unwrap();
    let h = emit::container_hash(&c);
    let b = [0x11u8; 32];

    let before = counts();
    let (shader1, meta1) = cached_with(
        &cache,
        "shader.dxil",
        &b,
        true,
        false,
        &c,
        h,
        &container,
        || translate_cold(&c, h, false, false),
    )
    .unwrap();
    assert_eq!(counts().1, before.1 + 1);
    assert_eq!(meta1.threads, Some([8, 8, 1]));
    assert!(!meta1.stores);

    cache.wait_for_writes_for_test();
    let reopened = Cache::open(&dir.0).unwrap();
    let (shader2, meta2) = cached_with(
        &reopened,
        "shader.dxil",
        &b,
        true,
        false,
        &c,
        h,
        &container,
        || panic!("warm hit must not invoke translate"),
    )
    .unwrap();
    assert_eq!(counts().0, before.0 + 1);
    assert_eq!(shader2, shader1);
    assert_eq!(meta2, meta1);

    // 2) Corrupt-XBCH container with unpacked = 16384 >= 704: any zlib_rs or gfx10::decode call would fail.
    let corrupt = corrupt_xbch_container(16384);
    let cc = Container::parse(&corrupt).unwrap();
    let ch = emit::container_hash(&cc);
    let ck = Some((2048u32, 0xCAFE_BABEu64));
    let facts = emit::ProgramFacts::from_bits(0).expect("no facts");
    let expected_rules = emit::rules_for_with_code(&cc, ch, ck, facts);
    let (sample_shader, sample_meta) = sample_shader_and_meta();
    let vsh2 = encode_entry(&sample_shader, &sample_meta, ck, facts, &expected_rules);

    let key = CacheKey::from_parts(
        &KeyConverter { id: "shader.dxil" },
        &[&b, &[1u8], &[0u8], &emit::static_rules_for(&cc, ch), &corrupt],
    );
    let path = reopened.path_for(&key);
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    std::fs::write(&path, &vsh2).unwrap();

    let (warm_shader, warm_meta) = cached_with(
        &reopened,
        "shader.dxil",
        &b,
        true,
        false,
        &cc,
        ch,
        &corrupt,
        || panic!("warm VSH2 hit touched XBCH or translate"),
    )
    .unwrap();
    assert_eq!(warm_shader, sample_shader);
    assert_eq!(warm_meta, sample_meta);

    // 3) Stale stored rules digest invalidates the entry even on warm path.
    let stale = encode_entry(&sample_shader, &sample_meta, ck, facts, &[0x99u8; 32]);
    std::fs::write(&path, &stale).unwrap();
    let translated = AtomicUsize::new(0);
    let (updated_shader, _) = cached_with(
        &reopened,
        "shader.dxil",
        &b,
        true,
        false,
        &cc,
        ch,
        &corrupt,
        || {
            translated.fetch_add(1, Ordering::Relaxed);
            Ok((sample_shader.clone(), sample_meta.clone(), ck, facts, expected_rules))
        },
    )
    .unwrap();
    assert_eq!(translated.load(Ordering::Relaxed), 1);
    assert_eq!(updated_shader, sample_shader);
    reopened.wait_for_writes_for_test();
}

#[test]
fn vsh2_cold_miss_returns_in_memory_and_persists_in_background() {
    let _guard = lock_cached();
    let dir = ScratchDir::new("cold-async");
    let cache = Cache::open(&dir.0).unwrap();
    let container = test_input::boundary_container(&[0xBF81_0000], 2, 0, [4, 4, 1]);
    let c = Container::parse(&container).unwrap();
    let h = emit::container_hash(&c);
    let b = [0x22u8; 32];
    let static_rules = emit::static_rules_for(&c, h);
    let key = CacheKey::from_parts(
        &KeyConverter { id: "shader.dxil" },
        &[&b, &[1u8], &[0u8], &static_rules, &container],
    );
    let path = cache.path_for(&key);

    let (shader, meta) = cached_with(
        &cache,
        "shader.dxil",
        &b,
        true,
        false,
        &c,
        h,
        &container,
        || translate_cold(&c, h, false, false),
    )
    .unwrap();
    assert_eq!(meta.threads, Some([4, 4, 1]));

    // Second lookup immediately succeeds without re-translating (pending map or disk).
    let (shader2, meta2) = cached_with(
        &cache,
        "shader.dxil",
        &b,
        true,
        false,
        &c,
        h,
        &container,
        || panic!("must be served from pending memory or disk"),
    )
    .unwrap();
    assert_eq!(shader2, shader);
    assert_eq!(meta2, meta);

    cache.wait_for_writes_for_test();
    assert!(path.is_file(), "background writer must persist VSH2 file on flush");
    let reopened = Cache::open(&dir.0).unwrap();
    let (disk_shader, disk_meta) = cached_with(
        &reopened,
        "shader.dxil",
        &b,
        true,
        false,
        &c,
        h,
        &container,
        || panic!("must read persisted VSH2 entry from disk"),
    )
    .unwrap();
    assert_eq!(disk_shader, shader);
    assert_eq!(disk_meta, meta);
}

fn empty_meta() -> NativeMeta {
    NativeMeta {
        used: Vec::new(),
        stores: false,
        stores_by_address: false,
        stores_images: false,
        threads: None,
        depth_first: false,
        diag: None,
    }
}

fn encode(shader: &HostShader) -> Vec<u8> {
    encode_entry(shader, &empty_meta(), None, emit::ProgramFacts::from_bits(0).unwrap(), &[0; 32])
}

fn decode(bytes: &[u8]) -> Option<HostShader> {
    decode_entry(bytes).map(|entry| entry.shader)
}

// Inject static rule digests for synthetic containers. The VSH2 tests above
// exercise dynamic rule validation with real container headers.
#[allow(clippy::too_many_arguments)]
fn cached(
    cache: &Cache,
    id: &'static str,
    build: &[u8; 32],
    wave32: bool,
    diagnostics: bool,
    rules: &[u8; 32],
    container: &[u8],
    translate: impl FnOnce(&[u8]) -> Result<HostShader, String>,
) -> Result<HostShader, String> {
    let mut translated = false;
    let result = cached_entry(
        cache, id, build, wave32, diagnostics, rules, container,
        |_| *rules,
        || {
            let shader = translate(container)?;
            translated = true;
            Ok((shader, empty_meta(), None, emit::ProgramFacts::from_bits(0).unwrap(), *rules))
        },
    );
    // These tests inspect files or reopen the cache immediately after each call.
    if translated {
        cache.wait_for_writes_for_test();
    }
    result.map(|(shader, _)| shader)
}
