#[path = "../build_support/shader_sources.rs"]
mod shader_sources;

#[test]
fn missing_replacement_sources_are_an_error() {
    let root = std::env::temp_dir().join(format!(
        "larp-build-test-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("system clock after Unix epoch")
            .as_nanos()
    ));
    std::fs::create_dir_all(&root).expect("temporary test directory");
    let missing = root.join("missing-replacement-sources");
    let error = shader_sources::source_files(&missing).unwrap_err();
    let _ = std::fs::remove_dir_all(&root);
    assert!(error.contains("cannot read replacement shader sources"));
    assert!(error.contains(&*missing.to_string_lossy()));
}

#[test]
fn an_error_while_listing_is_an_error() {
    let sources = std::path::Path::new("shaders/replace");
    let entries = vec![
        Ok(sources.join("0123456789abcdef.compute.views")),
        Err(std::io::Error::other("injected read error")),
        Ok(sources.join("fedcba9876543210.pixel.hlsl")),
    ];
    let error = shader_sources::collect_paths(sources, entries.into_iter()).unwrap_err();
    assert!(error.contains("cannot enumerate replacement shader sources"));
    assert!(error.contains("injected read error"));
}

#[test]
fn a_full_listing_keeps_every_path() {
    let sources = std::path::Path::new("shaders/replace");
    let paths = vec![
        sources.join("0123456789abcdef.compute.views"),
        sources.join("fedcba9876543210.pixel.hlsl"),
    ];
    let listed = shader_sources::collect_paths(sources, paths.clone().into_iter().map(Ok)).unwrap();
    assert_eq!(listed, paths);
}

#[test]
fn a_define_is_found_through_quoted_includes_and_nowhere_else() {
    use std::path::{Path, PathBuf};
    let dir = Path::new("shaders/replace");
    let files = [
        (dir.join("counts.hlsli"), "#ifdef LARP_RT_COUNTS\nRWByteAddressBuffer c : register(u252, space1);\n#endif\n"),
        (dir.join("outer.hlsli"), "  #include \"counts.hlsli\"\n"),
        (dir.join("loop.hlsli"), "#include \"loop.hlsli\"\n"),
        (dir.join("plain.hlsli"), "float f;\n"),
    ];
    let reads: std::cell::RefCell<Vec<PathBuf>> = std::cell::RefCell::default();
    let mut read = |path: &Path| {
        reads.borrow_mut().push(path.to_owned());
        files.iter().find(|(p, _)| p == path).map(|(_, text)| (*text).to_owned())
    };
    let needle = "LARP_RT_COUNTS";
    assert!(shader_sources::mentions("#ifdef LARP_RT_COUNTS\n#endif\n", dir, needle, &mut read));
    assert!(shader_sources::mentions("#include \"counts.hlsli\"\nvoid main() {}\n", dir, needle, &mut read));
    // Two levels down.
    assert!(shader_sources::mentions("#include \"outer.hlsli\"\n", dir, needle, &mut read));
    // An include of itself is read once, and a file that does not read holds nothing.
    reads.borrow_mut().clear();
    assert!(!shader_sources::mentions(
        "#include \"loop.hlsli\"\n#include \"missing.hlsli\"\n#include \"plain.hlsli\"\n",
        dir,
        needle,
        &mut read
    ));
    assert_eq!(*reads.borrow(), vec![dir.join("loop.hlsli"), dir.join("missing.hlsli"), dir.join("plain.hlsli")]);
    // A system include (<...>) is not one of ours.
    assert!(!shader_sources::mentions("#include <counts.hlsli>\n", dir, needle, &mut read));
}

/// AMD's Windows driver removes the device (0x887A0020) when it compiles a program with a
/// function call left in its DXIL, and the pipeline workers share that device with the title.
#[test]
fn replacement_sources_do_not_use_noinline() {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../shaders/replace");
    let sources: Vec<_> = shader_sources::source_files(&dir)
        .unwrap()
        .into_iter()
        .filter(|path| path.extension().is_some_and(|e| e == "hlsl" || e == "hlsli"))
        .collect();
    assert!(!sources.is_empty());
    for path in sources {
        let source = normalized(&std::fs::read_to_string(&path).unwrap());
        assert!(!source.contains("noinline"), "{}", path.display());
    }
}

const SHADOWS: [(&str, &str, &str); 3] = [
    (
        "1250dc0656b3c091",
        include_str!("../../../shaders/replace/1250dc0656b3c091.compute.hlsl"),
        include_str!("shadow_queries/1250dc0656b3c091.txt"),
    ),
    (
        "fb515ca95d694c18",
        include_str!("../../../shaders/replace/fb515ca95d694c18.compute.hlsl"),
        include_str!("shadow_queries/fb515ca95d694c18.txt"),
    ),
    (
        "ffd9788ba9fec033",
        include_str!("../../../shaders/replace/ffd9788ba9fec033.compute.hlsl"),
        include_str!("shadow_queries/ffd9788ba9fec033.txt"),
    ),
];

fn normalized(source: &str) -> String {
    source
        .lines()
        .flat_map(|line| line.split("//").next().unwrap().split_whitespace())
        .collect::<Vec<_>>()
        .join(" ")
}

// Fixtures are from the inline walks at b20145818, in comp_main order. Use the first N with an
// identical siteN_commits signature + body, then prefix near/far from scene0/scene1.
// The first section records helper, typed payload and BLAKE3 of the normalized candidate
// from its opening parenthesis through the closing brace, excluding the function name.
fn check_walk(hash: &str, helpers: &str, row: &str) {
    let [name, params, digest]: [&str; 3] = row.split('|').collect::<Vec<_>>().try_into().unwrap();
    let (scene, candidate) = name.split_once('_').unwrap();
    let candidate = format!("site{candidate}_commits");
    let body = helpers.split_once(&format!("bool {candidate}")).unwrap().1;
    // These predicates have one final return after all nested branches.
    let end = body.find(" return ").unwrap();
    let body = &body[..end + body[end..].find(" }").unwrap() + 2];
    assert_eq!(
        blake3::hash(body.as_bytes()).to_hex().as_str(),
        digest,
        "{hash} {candidate}"
    );

    let (flags, trace) = match scene {
        "near" => (
            "",
            "scene0, RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH | RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES, 0xE5u",
        ),
        "far" => ("uint flags, ", "scene1, flags, 0xA0u"),
        _ => panic!("unknown scene {scene}"),
    };
    let args = params
        .split(", ")
        .map(|p| p.split_once(' ').unwrap().1)
        .collect::<Vec<_>>()
        .join(", ");
    let expected = format!(
        r#"
bool trace_{name}(float ox, float oy, float oz, float tmin, float dx, float dy, float dz, float tmax,
    out float t, out float u, out float v, out bool front, out uint count,
    out uint contribution, out uint geometry, out uint primitive,
    {flags}{params})
{{
    RayDesc rq_ray = {{ float3(ox, oy, oz), tmin, float3(dx, dy, dz), tmax }};
    t = u = v = 0.0f;
    front = false;
    count = contribution = geometry = primitive = 0u;
    RayQuery<RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH | RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES> rq;
    rq.TraceRayInline({trace}, rq_ray);
    while (rq.Proceed())
    {{
        if (!(65535u > count))
        {{
            rq.Abort();
            break;
        }}
        count = count + 1u;
        if ((rq.CandidateType() == CANDIDATE_NON_OPAQUE_TRIANGLE) && {candidate}(rq.CandidateTriangleRayT(),
            rq.CandidateInstanceID(), rq.CandidateInstanceContributionToHitGroupIndex(), rq.CandidateGeometryIndex(), {args}, _68))
        {{
            rq.CommitNonOpaqueTriangleHit();
            break;
        }}
    }}
    if (rq.CommittedStatus() == COMMITTED_TRIANGLE_HIT)
    {{
        t = rq.CommittedRayT();
        float2 bary = rq.CommittedTriangleBarycentrics();
        u = bary.x;
        v = bary.y;
        front = rq.CommittedTriangleFrontFace();
        contribution = rq.CommittedInstanceContributionToHitGroupIndex();
        geometry = rq.CommittedGeometryIndex();
        primitive = rq.CommittedPrimitiveIndex();
        return true;
    }}
    return false;
}}
"#
    );
    assert!(
        helpers.contains(&normalized(&expected)),
        "{hash} trace_{name} walk changed"
    );
}

#[test]
fn shadow_queries_preserve_inline_walks_and_site_arguments() {
    for (hash, source, fixture) in SHADOWS {
        let source = normalized(source);
        let (helpers, main) = source.split_once("void comp_main()").unwrap();
        let fixture = fixture.replace("\r\n", "\n");
        let (walks, rows) = fixture.split_once("\n\n").unwrap();
        assert_eq!(helpers.matches("bool trace_").count(), walks.lines().count());
        assert_eq!(
            source.matches(".TraceRayInline(").count(),
            walks.lines().count()
        );
        for walk in walks.lines() {
            check_walk(hash, helpers, walk);
        }

        // Per site: helper, origin, direction, unclamped minimum, payload (far flags first),
        // then the original hit/miss register assignments including the continuation values.
        let sites = main.split("float3 rq_origin = ").skip(1);
        assert_eq!(sites.clone().count(), 36);
        assert_eq!(rows.lines().count(), 36);
        assert_eq!(main.matches("trace_").count(), 36);
        for (i, (site, row)) in sites.zip(rows.lines()).enumerate() {
            let [name, origin, direction, min, args, outputs]: [&str; 6] =
                row.split('|').collect::<Vec<_>>().try_into().unwrap();
            let expected = format!(
                r#"
{origin};
float3 rq_direction = {direction};
float rq_tmin = max({min}, 0.0f);
float rq_tmax = asfloat(1166016512u);
bool rq_hit = false;
float rq_t = 0.0f;
float2 rq_bary = 0.0f.xx;
bool rq_front = false;
uint rq_count = 0u;
if ((rq_tmin < rq_tmax) && !isnan({min}) && !any(isnan(rq_origin)) && !any(isnan(rq_direction)))
{{
    uint contribution, geometry, primitive;
    rq_hit = trace_{name}(rq_origin.x, rq_origin.y, rq_origin.z, rq_tmin,
        rq_direction.x, rq_direction.y, rq_direction.z, rq_tmax,
        rq_t, rq_bary.x, rq_bary.y, rq_front, rq_count, contribution, geometry, primitive,
        {args});
    if (rq_hit)
    {{
        rt_contribution = contribution;
        rt_geometry = geometry;
        rt_primitive = primitive;
    }}
}}
{outputs}
"#
            );
            let expected = normalized(&expected);
            assert_eq!(
                site.get(..expected.len()),
                Some(expected.as_str()),
                "{hash} site {i}"
            );
        }
    }
}

// The loader caches its folder and emitter settings are process-wide. Run in a child
// so overrides and nonstandard Cargo target directories cannot change the inputs.
#[test]
fn shadow_replacements_keep_wave32_on_both_host_profiles() {
    use larp_gpu::shader_replace;
    use larp_shader::emit::{
        self, HostShader, SLOT_SHIFTS, SLOT_STRIDES, SLOT_TABLES, StaticSampler, UserData,
    };
    use larp_shader::{HwStage, RootType};

    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/shader-replace");
    if std::env::var_os("LARP_SHADER_REPLACE").as_deref() != Some(dir.as_os_str()) {
        let status = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "shadow_replacements_keep_wave32_on_both_host_profiles"])
            .env("LARP_SHADER_REPLACE", &dir)
            .status()
            .unwrap();
        assert!(status.success());
        return;
    }
    shader_replace::open(include_str!(concat!(
        env!("OUT_DIR"),
        "/shader-replacements.txt"
    )))
    .unwrap();
    // Only the interface consumed by the loader. The .views sidecars add the two structures.
    let interface = HostShader {
        stage: HwStage::Cs,
        dxil: vec![],
        user_data: vec![UserData {
            index: 0,
            slot: 0,
            root: RootType::Constants,
            dword: 0,
        }],
        samplers: vec![],
        static_samplers: vec![StaticSampler::from_words([0; 4]); 4],
        root_cbvs: vec![],
        root_srvs: vec![SLOT_TABLES, SLOT_SHIFTS, SLOT_STRIDES],
        root_uavs: vec![],
        root_indexed_views: vec![],
        half_views: vec![],
        half_accesses: 0,
        lds_meetings: [0; 2],
        constant_reads: vec![],
        slot_views: vec![],
    };
    for (lanes, amd) in [(32, false), (64, true)] {
        emit::set_host_amd(amd);
        emit::set_host_nvidia(!amd);
        emit::set_host_max_wave(lanes);
        assert_eq!(emit::host_uses_wave32(), lanes == 32);
        for (limit, folder) in [(999_999, ""), (2_097_151, "heap-2097152")] {
            emit::set_view_heap_limit(limit);
            for (hash, source, _) in SHADOWS {
                assert!(
                    normalized(source).contains("[WaveSize(32)] [numthreads(32, 1, 1)] void main(")
                );
                let mut host = interface.clone();
                let path = shader_replace::apply(hash, "compute", &mut host).unwrap_or_else(|| {
                    panic!("{hash} missing for {lanes} lanes, heap limit {limit}")
                });
                let expected = dir.join(folder).join(format!("{hash}.compute.dxil"));
                assert_eq!(path, expected);
                assert!(
                    host.dxil == std::fs::read(expected).unwrap(),
                    "{hash} profile {lanes}"
                );
            }
        }
    }
}

#[test]
fn collect_shader_inputs_tracks_subdirectories_files_and_includes() {
    let nonce = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .expect("clock after epoch")
        .as_nanos();
    let root = std::env::temp_dir().join(format!("larp-shader-inputs-{}-{nonce}", std::process::id()));
    let replace = root.join("replace");
    std::fs::create_dir_all(&replace).unwrap();
    let header = root.join("common.hlsli");
    let header_h = root.join("defs.h");
    let hlsl = replace.join("0123456789abcdef.compute.hlsl");
    let views = replace.join("0123456789abcdef.compute.views");
    let iface = replace.join("0123456789abcdef.compute.interface");
    let decoy = replace.join("notes.txt");
    for p in [&header, &header_h, &hlsl, &views, &iface, &decoy] {
        std::fs::write(p, b"test").unwrap();
    }

    let got = shader_sources::collect_shader_inputs(&root).unwrap();
    let _ = std::fs::remove_dir_all(&root);

    assert_eq!(got.dirs, vec![root, replace]);
    assert!(got.files.contains(&header));
    assert!(got.files.contains(&header_h));
    assert!(got.files.contains(&hlsl));
    assert!(got.files.contains(&views));
    assert!(got.files.contains(&iface));
    assert!(!got.files.contains(&decoy));
    assert_eq!(got.includes, vec![header, header_h]);
}

#[test]
fn sync_sidecar_updates_changed_bytes_even_when_destination_is_newer() {
    use std::time::{Duration, SystemTime};

    let nonce = SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .expect("clock after epoch")
        .as_nanos();
    let root = std::env::temp_dir().join(format!("larp-sync-sidecar-{}-{nonce}", std::process::id()));
    std::fs::create_dir_all(&root).unwrap();
    let src = root.join("e4a9f58e3acfcf7b.compute.interface");
    let dst = root.join("out.interface");
    std::fs::write(&src, b"new-interface-bytes").unwrap();

    // Copies missing destination and leaves no leftover temp dir or files.
    assert!(shader_sources::sync_sidecar(&src, &dst).unwrap());
    assert_eq!(std::fs::read(&dst).unwrap(), b"new-interface-bytes");
    assert!(!root.join(".sync-tmp").exists());

    // Matching bytes keep the destination untouched (including its mtime).
    let older = SystemTime::UNIX_EPOCH + Duration::from_secs(1_700_000_000);
    std::fs::OpenOptions::new().write(true).open(&dst).unwrap().set_modified(older).unwrap();
    assert!(!shader_sources::sync_sidecar(&src, &dst).unwrap());
    assert_eq!(std::fs::metadata(&dst).unwrap().modified().unwrap(), older);

    // Blind spot: stale destination with a NEWER mtime than source must still update when bytes differ.
    let newer = SystemTime::UNIX_EPOCH + Duration::from_secs(1_700_005_000);
    std::fs::write(&dst, b"stale-interface-bytes").unwrap();
    std::fs::OpenOptions::new().write(true).open(&src).unwrap().set_modified(older).unwrap();
    std::fs::OpenOptions::new().write(true).open(&dst).unwrap().set_modified(newer).unwrap();
    assert!(shader_sources::sync_sidecar(&src, &dst).unwrap());
    assert_eq!(std::fs::read(&dst).unwrap(), b"new-interface-bytes");
    assert!(!root.join(".sync-tmp").exists());

    // Missing source returns an error instead of touching destination or leaving temp files.
    let missing = root.join("missing.views");
    assert!(shader_sources::sync_sidecar(&missing, &dst).is_err());
    assert!(!root.join(".sync-tmp").exists());

    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn sync_sidecar_handles_concurrent_writers() {
    use std::time::{Duration, SystemTime};

    let nonce = SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .expect("clock after epoch")
        .as_nanos();
    let root = std::env::temp_dir().join(format!("larp-sync-concurrent-{}-{nonce}", std::process::id()));
    let out_dir = root.join("out");
    std::fs::create_dir_all(&out_dir).unwrap();
    let src = root.join("e4a9f58e3acfcf7b.compute.interface");
    let dst = out_dir.join("e4a9f58e3acfcf7b.compute.interface");
    let expected = b"concurrent-interface-payload-v1";
    std::fs::write(&src, expected).unwrap();

    const WORKERS: usize = 8;
    for case in ["missing_dst", "stale_newer_dst"] {
        if case == "stale_newer_dst" {
            std::fs::write(&dst, b"stale").unwrap();
            let future = SystemTime::UNIX_EPOCH + Duration::from_secs(1_800_000_000);
            std::fs::OpenOptions::new().write(true).open(&dst).unwrap().set_modified(future).unwrap();
        }
        let barrier = std::sync::Barrier::new(WORKERS);
        let outcomes: Vec<Result<bool, String>> = std::thread::scope(|s| {
            let handles: Vec<_> = (0..WORKERS)
                .map(|_| {
                    s.spawn(|| {
                        barrier.wait();
                        shader_sources::sync_sidecar(&src, &dst)
                    })
                })
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });
        for outcome in outcomes {
            outcome.unwrap_or_else(|e| panic!("{case}: concurrent sync_sidecar failed: {e}"));
        }
        assert_eq!(std::fs::read(&dst).unwrap(), expected, "{case}");
        let entries: Vec<_> = std::fs::read_dir(&out_dir)
            .unwrap()
            .map(|e| e.unwrap().file_name())
            .collect();
        assert_eq!(entries, vec![std::ffi::OsString::from("e4a9f58e3acfcf7b.compute.interface")], "{case}: stray files left");
    }

    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn sync_sidecar_handles_concurrent_multi_file_batches() {
    use std::time::{Duration, SystemTime};

    let nonce = SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .expect("clock after epoch")
        .as_nanos();
    let root = std::env::temp_dir().join(format!("larp-sync-batch-{}-{nonce}", std::process::id()));
    let src_dir = root.join("src");
    let out_dir = root.join("out");
    std::fs::create_dir_all(&src_dir).unwrap();
    std::fs::create_dir_all(&out_dir).unwrap();

    const FILES: usize = 64;
    const WORKERS: usize = 4;
    let sources: Vec<(std::path::PathBuf, std::path::PathBuf, Vec<u8>)> = (0..FILES)
        .map(|i| {
            let name = format!("{i:016x}.compute.views");
            let src = src_dir.join(&name);
            let dst = out_dir.join(&name);
            let payload = format!("sidecar-batch-{i}").into_bytes();
            std::fs::write(&src, &payload).unwrap();
            (src, dst, payload)
        })
        .collect();

    for pass in ["initial_create", "overwrite_stale"] {
        if pass == "overwrite_stale" {
            let future = SystemTime::UNIX_EPOCH + Duration::from_secs(1_800_000_000);
            for (_, dst, _) in &sources {
                std::fs::write(dst, b"stale").unwrap();
                std::fs::OpenOptions::new()
                    .write(true)
                    .open(dst)
                    .unwrap()
                    .set_modified(future)
                    .unwrap();
            }
        }
        let barrier = std::sync::Barrier::new(WORKERS);
        let outcomes: Vec<Result<(), String>> = std::thread::scope(|s| {
            let handles: Vec<_> = (0..WORKERS)
                .map(|_| {
                    s.spawn(|| {
                        barrier.wait();
                        for (src, dst, _) in &sources {
                            shader_sources::sync_sidecar(src, dst)?;
                        }
                        Ok(())
                    })
                })
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });
        for outcome in outcomes {
            outcome.unwrap_or_else(|e| panic!("{pass}: concurrent batch failed: {e}"));
        }
        for (_, dst, expected) in &sources {
            assert_eq!(std::fs::read(dst).unwrap(), *expected, "{pass}");
        }
        let mut names: Vec<_> = std::fs::read_dir(&out_dir)
            .unwrap()
            .map(|e| e.unwrap().file_name().into_string().unwrap())
            .collect();
        names.sort();
        let expected_names: Vec<_> = (0..FILES).map(|i| format!("{i:016x}.compute.views")).collect();
        assert_eq!(names, expected_names, "{pass}: stray entries left in out_dir");
    }

    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn output_publisher_prunes_only_recorded_outputs_and_preserves_sentinels() {
    use std::collections::BTreeSet;
    use std::path::PathBuf;
    use std::time::{Duration, SystemTime};

    let nonce = SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .expect("clock after epoch")
        .as_nanos();
    let base =
        std::env::temp_dir().join(format!("larp-prune-outputs-{}-{nonce}", std::process::id()));
    let root = base.join("out");
    std::fs::create_dir_all(&root).unwrap();

    // Unowned files already present before any build manifest exists must never be deleted.
    let pre_unowned = root.join("preexisting_unowned.dxil");
    let sentinel = root.join("sentinel.txt");
    let custom_dir_file = root.join("custom-notes").join("keep.txt");
    let staging = root.join(".sync-tmp").join("staging.tmp");
    std::fs::create_dir_all(custom_dir_file.parent().unwrap()).unwrap();
    std::fs::create_dir_all(staging.parent().unwrap()).unwrap();
    std::fs::write(&pre_unowned, b"preexisting").unwrap();
    std::fs::write(&sentinel, b"do-not-delete").unwrap();
    std::fs::write(&custom_dir_file, b"user-note").unwrap();
    std::fs::write(&staging, b"in-flight").unwrap();

    let kept_root_dxil = PathBuf::from("0123456789abcdef.compute.dxil");
    let kept_root_iface = PathBuf::from("0123456789abcdef.compute.interface");
    let kept_intel = PathBuf::from("intel").join("0123456789abcdef.compute.dxil");
    let kept_intel_2m = PathBuf::from("intel")
        .join("heap-2097152")
        .join("0123456789abcdef.compute.dxil");
    let stale = [
        PathBuf::from("deadbeefdeadbeef.compute.dxil"),
        PathBuf::from("deadbeefdeadbeef.compute.interface"),
        PathBuf::from("deadbeefdeadbeef.compute.views"),
        PathBuf::from("intel").join("deadbeefdeadbeef.compute.dxil"),
        PathBuf::from("nvidia-od").join("191ecaed66eea3b1.compute.dxil"),
        PathBuf::from("nvidia-od")
            .join("heap-2097152")
            .join("191ecaed66eea3b1.compute.dxil"),
    ];

    let mut v1_keep: BTreeSet<PathBuf> = [
        kept_root_dxil.clone(),
        kept_root_iface.clone(),
        kept_intel.clone(),
        kept_intel_2m.clone(),
    ]
    .into_iter()
    .collect();
    v1_keep.extend(stale.iter().cloned());

    {
        let mut pub1 = shader_sources::OutputPublisher::open(&base, &root).unwrap();
        pub1.prepare_targets(&v1_keep).unwrap();
        for rel in &v1_keep {
            let p = root.join(rel);
            std::fs::write(&p, b"v1-bytes").unwrap();
        }
        let removed1 = pub1.commit(&v1_keep).unwrap();
        assert!(removed1.is_empty());
    }
    assert!(pre_unowned.is_file());
    assert!(sentinel.is_file());
    assert!(custom_dir_file.is_file());

    let kept_mtime = SystemTime::UNIX_EPOCH + Duration::from_secs(1_700_000_000);
    std::fs::OpenOptions::new()
        .write(true)
        .open(root.join(&kept_root_dxil))
        .unwrap()
        .set_modified(kept_mtime)
        .unwrap();

    // v2 drops all `stale` entries. Only previously recorded `stale` files should be pruned.
    let v2_keep: BTreeSet<PathBuf> = [
        kept_root_dxil.clone(),
        kept_root_iface.clone(),
        kept_intel.clone(),
        kept_intel_2m.clone(),
    ]
    .into_iter()
    .collect();
    let mut removed2 = {
        let mut pub2 = shader_sources::OutputPublisher::open(&base, &root).unwrap();
        pub2.prepare_targets(&v2_keep).unwrap();
        pub2.commit(&v2_keep).unwrap()
    };
    removed2.sort();

    let mut expected_removed = stale.to_vec();
    expected_removed.sort();
    assert_eq!(removed2, expected_removed);

    for rel in &v2_keep {
        assert_eq!(std::fs::read(root.join(rel)).unwrap(), b"v1-bytes");
    }
    assert_eq!(
        std::fs::metadata(root.join(&kept_root_dxil))
            .unwrap()
            .modified()
            .unwrap(),
        kept_mtime
    );
    assert_eq!(std::fs::read(&pre_unowned).unwrap(), b"preexisting");
    assert_eq!(std::fs::read(&sentinel).unwrap(), b"do-not-delete");
    assert_eq!(std::fs::read(&custom_dir_file).unwrap(), b"user-note");
    assert!(
        staging.is_file(),
        ".sync-tmp must not be touched by pruning"
    );
    assert!(
        !root.join("nvidia-od").exists(),
        "empty stale variant subdirs must be removed"
    );
    for rel in &stale {
        assert!(
            !root.join(rel).exists(),
            "stale recorded output {} must be pruned",
            rel.display()
        );
    }

    // Corrupted or foreign manifest header is refused rather than guessing what to delete.
    let manifest = root.join(".build-state").join("generated-manifest");
    std::fs::write(&manifest, b"foreign-file\ndeadbeefdeadbeef.compute.dxil\n").unwrap();
    assert!(shader_sources::OutputPublisher::open(&base, &root).is_err());

    let _ = std::fs::remove_dir_all(&base);
}

fn create_dir_redirect(link: &std::path::Path, target: &std::path::Path) -> Result<(), String> {
    #[cfg(windows)]
    {
        let status = std::process::Command::new("cmd")
            .args(["/c", "mklink", "/J"])
            .arg(link)
            .arg(target)
            .output()
            .map_err(|e| format!("mklink /J failed to start: {e}"))?;
        if !status.status.success() {
            return Err(format!(
                "mklink /J failed: {}",
                String::from_utf8_lossy(&status.stderr)
            ));
        }
        Ok(())
    }
    #[cfg(unix)]
    {
        std::os::unix::fs::symlink(target, link).map_err(|e| format!("symlink failed: {e}"))
    }
}

#[test]
fn output_publisher_rejects_redirected_roots_and_link_traversal() {
    use std::collections::BTreeSet;
    use std::path::PathBuf;
    use std::time::SystemTime;

    let nonce = SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .expect("clock after epoch")
        .as_nanos();
    let base =
        std::env::temp_dir().join(format!("larp-redirect-test-{}-{nonce}", std::process::id()));
    let victim = base.join("victim");
    let victim_state = victim.join(".build-state");
    std::fs::create_dir_all(&victim_state).unwrap();
    let victim_dxil = victim.join("0123456789abcdef.compute.dxil");
    let victim_sentinel = victim.join("sentinel.txt");
    let victim_manifest = victim_state.join("generated-manifest");
    std::fs::write(&victim_dxil, b"victim-dxil").unwrap();
    std::fs::write(&victim_sentinel, b"victim-sentinel").unwrap();
    std::fs::write(
        &victim_manifest,
        b"# larp-shader-replace-manifest-v1\n0123456789abcdef.compute.dxil\n",
    )
    .unwrap();

    // 1. Redirected output root directly to victim.
    let redirected_root = base.join("redirected_out");
    create_dir_redirect(&redirected_root, &victim).expect("create redirected output root");
    let err_root = shader_sources::OutputPublisher::open(&base, &redirected_root)
        .err()
        .unwrap();
    assert!(
        err_root.contains("symlink")
            || err_root.contains("junction")
            || err_root.contains("reparse"),
        "unexpected error: {err_root}"
    );

    // 2. Redirected ancestor directory above output root.
    let redirected_parent = base.join("redirected_parent");
    create_dir_redirect(&redirected_parent, &victim).expect("create redirected ancestor");
    assert!(
        shader_sources::OutputPublisher::open(&base, &redirected_parent.join("nested").join("out"))
            .is_err()
    );

    // 3. Output root outside expected base or escaping via `..`.
    assert!(shader_sources::OutputPublisher::open(&base.join("sandbox"), &victim).is_err());
    assert!(
        shader_sources::OutputPublisher::open(
            &base,
            &base.join("sandbox").join("..").join("victim")
        )
        .is_err()
    );

    // 4. Redirected variant subdirectory inside a valid output root.
    let real_out = base.join("real_out");
    std::fs::create_dir_all(&real_out).unwrap();
    create_dir_redirect(&real_out.join("intel"), &victim)
        .expect("create redirected variant subdir");
    let keep: BTreeSet<PathBuf> = [PathBuf::from("intel").join("0123456789abcdef.compute.dxil")]
        .into_iter()
        .collect();
    {
        let pub_real = shader_sources::OutputPublisher::open(&base, &real_out).unwrap();
        let err_sub = pub_real.prepare_targets(&keep).unwrap_err();
        assert!(
            err_sub.contains("symlink")
                || err_sub.contains("junction")
                || err_sub.contains("reparse"),
            "unexpected subpath error: {err_sub}"
        );
    }

    // 5. Redirected `.build-state` inside an otherwise real output root.
    let link_state_out = base.join("link_state_out");
    std::fs::create_dir_all(&link_state_out).unwrap();
    create_dir_redirect(&link_state_out.join(".build-state"), &victim_state)
        .expect("create redirected .build-state");
    assert!(shader_sources::OutputPublisher::open(&base, &link_state_out).is_err());

    // 6. Redirected `.sync-tmp` inside an otherwise real output root.
    let link_staging_out = base.join("link_staging_out");
    std::fs::create_dir_all(&link_staging_out).unwrap();
    create_dir_redirect(&link_staging_out.join(".sync-tmp"), &victim)
        .expect("create redirected .sync-tmp");
    assert!(shader_sources::OutputPublisher::open(&base, &link_staging_out).is_err());

    // Victim directory contents must remain completely untouched across every rejected attempt.
    assert_eq!(std::fs::read(&victim_dxil).unwrap(), b"victim-dxil");
    assert_eq!(std::fs::read(&victim_sentinel).unwrap(), b"victim-sentinel");
    assert_eq!(
        std::fs::read_to_string(&victim_manifest).unwrap(),
        "# larp-shader-replace-manifest-v1\n0123456789abcdef.compute.dxil\n"
    );

    let _ = std::fs::remove_dir(&redirected_root);
    let _ = std::fs::remove_dir(&redirected_parent);
    let _ = std::fs::remove_dir(real_out.join("intel"));
    let _ = std::fs::remove_dir(link_state_out.join(".build-state"));
    let _ = std::fs::remove_dir(link_staging_out.join(".sync-tmp"));
    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn output_publisher_preserves_prior_outputs_and_manifest_on_failed_compile() {
    use std::collections::BTreeSet;
    use std::path::PathBuf;
    use std::time::SystemTime;

    let nonce = SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .expect("clock after epoch")
        .as_nanos();
    let base = std::env::temp_dir().join(format!(
        "larp-failed-compile-{}-{nonce}",
        std::process::id()
    ));
    std::fs::create_dir_all(&base).unwrap();
    let root = base.join("out");

    let a_dxil = PathBuf::from("0123456789abcdef.compute.dxil");
    let b_dxil = PathBuf::from("deadbeefdeadbeef.compute.dxil");
    let a_iface = PathBuf::from("0123456789abcdef.compute.interface");
    let v1_keep: BTreeSet<PathBuf> = [a_dxil.clone(), b_dxil.clone(), a_iface.clone()]
        .into_iter()
        .collect();

    let manifest_path = {
        let mut p1 = shader_sources::OutputPublisher::open(&base, &root).unwrap();
        p1.prepare_targets(&v1_keep).unwrap();
        std::fs::write(root.join(&a_dxil), b"a-v1").unwrap();
        std::fs::write(root.join(&b_dxil), b"b-v1").unwrap();
        std::fs::write(root.join(&a_iface), b"iface-v1").unwrap();
        p1.commit(&v1_keep).unwrap();
        p1.manifest_path().to_path_buf()
    };
    let sentinel = root.join("sentinel.txt");
    std::fs::write(&sentinel, b"keep-me").unwrap();
    let v1_manifest_bytes = std::fs::read(&manifest_path).unwrap();

    // v2 drops `b_dxil` and intends to rebuild `a_dxil`, but compilation fails before commit.
    let v2_keep: BTreeSet<PathBuf> = [a_dxil.clone(), a_iface.clone()].into_iter().collect();
    let failed_result: Result<(), String> = (|| {
        let p2 = shader_sources::OutputPublisher::open(&base, &root)?;
        p2.prepare_targets(&v2_keep)?;
        Err("injected dxc compile error".to_owned())
    })();
    assert!(failed_result.is_err());

    // Prior outputs (including stale `b_dxil`), sentinel, and manifest must remain intact.
    assert_eq!(std::fs::read(root.join(&a_dxil)).unwrap(), b"a-v1");
    assert_eq!(std::fs::read(root.join(&b_dxil)).unwrap(), b"b-v1");
    assert_eq!(std::fs::read(root.join(&a_iface)).unwrap(), b"iface-v1");
    assert_eq!(std::fs::read(&sentinel).unwrap(), b"keep-me");
    assert_eq!(std::fs::read(&manifest_path).unwrap(), v1_manifest_bytes);

    // Subsequent successful build commits v2 and prunes `b_dxil`.
    {
        let mut p3 = shader_sources::OutputPublisher::open(&base, &root).unwrap();
        p3.prepare_targets(&v2_keep).unwrap();
        std::fs::write(root.join(&a_dxil), b"a-v2").unwrap();
        let pruned = p3.commit(&v2_keep).unwrap();
        assert_eq!(pruned, vec![b_dxil.clone()]);
    }
    assert_eq!(std::fs::read(root.join(&a_dxil)).unwrap(), b"a-v2");
    assert!(!root.join(&b_dxil).exists());
    assert_eq!(std::fs::read(&sentinel).unwrap(), b"keep-me");

    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn output_publisher_serializes_concurrent_publishers() {
    use std::collections::BTreeSet;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::{Barrier, Mutex};
    use std::time::SystemTime;

    let nonce = SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .expect("clock after epoch")
        .as_nanos();
    let base = std::env::temp_dir().join(format!(
        "larp-concurrent-pub-{}-{nonce}",
        std::process::id()
    ));
    let root = base.join("out");
    std::fs::create_dir_all(&root).unwrap();
    let sentinel = root.join("sentinel.txt");
    std::fs::write(&sentinel, b"shared-sentinel").unwrap();

    const WORKERS: usize = 6;
    let barrier = Barrier::new(WORKERS);
    let in_flight = AtomicUsize::new(0);
    let last_winner = Mutex::new(None::<usize>);

    let (base_ref, root_ref, barrier_ref, in_flight_ref, last_winner_ref) =
        (&base, &root, &barrier, &in_flight, &last_winner);
    let outcomes: Vec<Result<(), String>> = std::thread::scope(|s| {
        let handles: Vec<_> = (0..WORKERS)
            .map(|id| {
                s.spawn(move || {
                    barrier_ref.wait();
                    let mut publisher = shader_sources::OutputPublisher::open(base_ref, root_ref)?;
                    assert_eq!(
                        in_flight_ref.fetch_add(1, Ordering::SeqCst),
                        0,
                        "concurrent publishers overlapped inside critical section"
                    );
                    let common = PathBuf::from("0123456789abcdef.compute.dxil");
                    let specific = if id % 2 == 0 {
                        PathBuf::from("intel").join("aaaaaaaaaaaaaaaa.compute.dxil")
                    } else {
                        PathBuf::from("nvidia-od").join("bbbbbbbbbbbbbbbb.compute.dxil")
                    };
                    let keep: BTreeSet<PathBuf> =
                        [common.clone(), specific.clone()].into_iter().collect();
                    publisher.prepare_targets(&keep)?;
                    std::fs::write(root_ref.join(&common), format!("common-{id}"))
                        .map_err(|e| e.to_string())?;
                    std::fs::write(root_ref.join(&specific), format!("specific-{id}"))
                        .map_err(|e| e.to_string())?;
                    let _ = publisher.commit(&keep)?;
                    *last_winner_ref.lock().unwrap() = Some(id);
                    in_flight_ref.fetch_sub(1, Ordering::SeqCst);
                    Ok(())
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });

    for outcome in outcomes {
        outcome.unwrap_or_else(|e| panic!("concurrent publisher failed: {e}"));
    }
    let winner = last_winner
        .into_inner()
        .unwrap()
        .expect("at least one publisher committed");
    let expected_common =
        std::fs::read_to_string(root.join("0123456789abcdef.compute.dxil")).unwrap();
    assert_eq!(expected_common, format!("common-{winner}"));
    if winner % 2 == 0 {
        assert_eq!(
            std::fs::read_to_string(root.join("intel").join("aaaaaaaaaaaaaaaa.compute.dxil"))
                .unwrap(),
            format!("specific-{winner}")
        );
        assert!(
            !root.join("nvidia-od").exists(),
            "stale odd variant dir should be pruned"
        );
    } else {
        assert_eq!(
            std::fs::read_to_string(root.join("nvidia-od").join("bbbbbbbbbbbbbbbb.compute.dxil"))
                .unwrap(),
            format!("specific-{winner}")
        );
        assert!(
            !root.join("intel").exists(),
            "stale even variant dir should be pruned"
        );
    }
    assert_eq!(std::fs::read(&sentinel).unwrap(), b"shared-sentinel");

    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn write_if_changed_skips_matching_bytes_and_updates_stale() {
    use std::time::{Duration, SystemTime};

    let nonce = SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .expect("clock after epoch")
        .as_nanos();
    let root = std::env::temp_dir().join(format!("larp-write-changed-{}-{nonce}", std::process::id()));
    std::fs::create_dir_all(&root).unwrap();
    let dst = root.join("shader-replacements.txt");

    assert!(shader_sources::write_if_changed(&dst, b"aaa\nbbb").unwrap());
    assert_eq!(std::fs::read(&dst).unwrap(), b"aaa\nbbb");

    let fixed_mtime = SystemTime::UNIX_EPOCH + Duration::from_secs(1_700_000_000);
    std::fs::OpenOptions::new()
        .write(true)
        .open(&dst)
        .unwrap()
        .set_modified(fixed_mtime)
        .unwrap();
    assert!(!shader_sources::write_if_changed(&dst, b"aaa\nbbb").unwrap());
    assert_eq!(std::fs::metadata(&dst).unwrap().modified().unwrap(), fixed_mtime);

    assert!(shader_sources::write_if_changed(&dst, b"bbb").unwrap());
    assert_eq!(std::fs::read(&dst).unwrap(), b"bbb");
    assert!(!root.join(".sync-tmp").exists());

    let _ = std::fs::remove_dir_all(&root);
}
