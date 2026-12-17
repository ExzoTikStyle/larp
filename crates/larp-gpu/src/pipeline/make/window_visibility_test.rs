use super::*;

/// Both dispatch paths of `crate::draw` record the window visibility wait after a dispatch of
/// CS_DistanceWindowEmissivesCulling: a stand-in compute pipeline carrying its hash goes
/// through `State::dispatch` and `State::execute_indirect` on a real host list. Lives under
/// `pipeline::make` so it can construct private `Pipeline`/`Pending` fields while staying
/// outside `tests/pipeline_sources.rs` via its `_test.rs` suffix. (Run on a D3D12 device
/// with diagnostics.)
#[test]
#[ignore = "requires D3D12 with enhanced barriers; diagnostics feature"]
fn window_visibility_dispatch_records_its_wait() {
    const CHILD_ENV: &str = "TEST_WINDOW_VISIBILITY_CHILD";
    const TEST_NAME: &str = "pipeline::make::window_visibility_test::window_visibility_dispatch_records_its_wait";

    // Run the body in its own process so parallel ignored tests cannot reset process-wide barrier stats
    // via `stats::report` between dispatch and assertion, and so the leaked guest buffer stays isolated.
    let child_args: Vec<String> = std::env::args().skip(1).collect();
    if std::env::var_os(CHILD_ENV).is_none()
        || child_args.as_slice() != ["--exact", TEST_NAME, "--ignored", "--nocapture"]
    {
        struct RemoveOnDrop(std::path::PathBuf);
        impl Drop for RemoveOnDrop {
            fn drop(&mut self) {
                let _ = std::fs::remove_file(&self.0);
            }
        }
        let exe = std::env::current_exe().expect("current test executable");
        let (log_path, out) = (0u32..1000)
            .find_map(|n| {
                let p = std::env::temp_dir().join(format!(
                    "larp-window-visibility-test-{}-{n}.log",
                    std::process::id()
                ));
                match std::fs::File::create_new(&p) {
                    Ok(f) => Some((p, f)),
                    Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => None,
                    Err(e) => panic!("create isolated hardware test log {p:?}: {e}"),
                }
            })
            .expect("create unique isolated hardware test log");
        let _cleanup = RemoveOnDrop(log_path.clone());
        let err = out.try_clone().expect("clone isolated hardware test log");
        let mut child = std::process::Command::new(&exe)
            .args(["--exact", TEST_NAME, "--ignored", "--nocapture"])
            .env(CHILD_ENV, "1")
            .env_remove("LARP_SKIP_PIPELINES")
            .stdout(std::process::Stdio::from(out))
            .stderr(std::process::Stdio::from(err))
            .spawn()
            .expect("spawn isolated window visibility hardware test");
        let timeout = std::time::Duration::from_secs(60);
        let began = std::time::Instant::now();
        let status = loop {
            if let Some(status) = child.try_wait().expect("poll isolated hardware test") {
                break status;
            }
            if began.elapsed() >= timeout {
                if let Some(status) = child.try_wait().expect("recheck isolated hardware test") {
                    break status;
                }
                let kill_err = child.kill().err();
                let reap_began = std::time::Instant::now();
                while reap_began.elapsed() < std::time::Duration::from_secs(5) {
                    if matches!(child.try_wait(), Ok(Some(_))) {
                        break;
                    }
                    std::thread::sleep(std::time::Duration::from_millis(10));
                }
                let output = std::fs::read_to_string(&log_path).unwrap_or_default();
                panic!(
                    "isolated window visibility hardware test exceeded {timeout:?} (kill_err={kill_err:?})\n{output}"
                );
            }
            std::thread::sleep(std::time::Duration::from_millis(10));
        };
        let output = std::fs::read_to_string(&log_path).unwrap_or_default();
        assert!(status.success(), "isolated window visibility hardware test failed: {status}\n{output}");
        assert!(
            output.contains("test result: ok. 1 passed;"),
            "isolated hardware test did not run exactly one passing test:\n{output}"
        );
        for line in output.lines().filter(|l| l.starts_with("skipped:")) {
            eprintln!("{line}");
        }
        return;
    }

    use crate::barriers::stats::{SITE_WINDOW_VISIBILITY, count};
    use crate::pipeline::host::{Plan, Stage};
    use windows::Win32::Graphics::Direct3D12::*;
    const CS: &str = "RWByteAddressBuffer o : register(u0); [numthreads(64, 1, 1)] void main(uint3 i : SV_DispatchThreadID) {}";

    let Some(host) = crate::host::host() else {
        eprintln!("skipped: no D3D12 host with enhanced barriers here");
        return;
    };
    let root = crate::host::root_signature_from_params(&host.device, &[]).unwrap();
    let dxbc = crate::host::compile(CS, windows::core::s!("main"), windows::core::s!("cs_5_1")).unwrap();
    let desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
        pRootSignature: std::mem::ManuallyDrop::new(Some(root.clone())),
        CS: D3D12_SHADER_BYTECODE { pShaderBytecode: dxbc.as_ptr().cast(), BytecodeLength: dxbc.len() },
        ..Default::default()
    };
    // SAFETY: the root signature and code stay live through the call.
    let pso: windows::core::Result<ID3D12PipelineState> = unsafe { host.device.CreateComputePipelineState(&desc) };
    drop(std::mem::ManuallyDrop::into_inner(desc.pRootSignature));
    let pso = pso.unwrap();

    // The title's program, as far as the dispatch paths look: its hash and a translation
    // that binds nothing.
    let mut host_shader = larp_shader::emit::HostShader {
        stage: larp_shader::HwStage::Cs,
        dxil: dxbc,
        user_data: Vec::new(),
        samplers: Vec::new(),
        static_samplers: Vec::new(),
        root_cbvs: Vec::new(),
        root_srvs: Vec::new(),
        root_uavs: Vec::new(),
        root_indexed_views: Vec::new(),
        half_views: Vec::new(),
        half_accesses: 0,
        lds_meetings: [0; 2],
        constant_reads: Vec::new(),
        slot_views: Vec::new(),
    };
    let translated = super::super::Translated {
        code: super::super::Code::take(&mut host_shader),
        host: host_shader,
        used: Vec::new(),
        stores: true,
        stores_by_address: false,
        stores_images: false,
        threads: Some([64, 1, 1]),
        depth_first: false,
        diag: None,
        replaced: false,
    };
    let shader = Shader::for_test("compute", "a1f6cdf8874960a9", translated, None);
    let made = HostPipeline {
        compute: true,
        mesh: false,
        pso,
        root,
        stages: vec![Stage {
            shader: shader.clone(),
            user_data: None,
            root_cbvs: Vec::new(),
            root_srvs: Vec::new(),
            root_uavs: Vec::new(),
            walks_listed: false,
            heap_structures: false,
            quad: false,
            fallback: false,
            plan: Plan {
                lists: false,
                memory: false,
                structures: false,
                biased: [0; 4],
                structure_user: [None; larp_shader::emit::sites::RTAS_VIEWS as usize],
                table_used: Vec::new(),
                tables: Vec::new(),
            },
        }],
        slots: 0,
        inputs: Vec::new(),
        rects: false,
        name: "stand-in CS_DistanceWindowEmissivesCulling".to_owned(),
        state: String::new(),
        samples: 1,
        sample_mask: u32::MAX,
        quad_stage: false,
        card_name: OnceLock::new(),
    };
    let pending = Pending::new(vec![shader.clone()], None);
    assert!(pending.made.set(Some(made)).is_ok());
    let mut title = Box::new(super::super::Pipeline {
        object: crate::object::Object::new(&super::super::FUNCTIONS),
        packet: [0; 8],
        shaders: vec![shader],
        bound: AtomicBool::new(false),
        host: Arc::new(pending),
        quad: OnceLock::new(),
        builder: false,
    });

    let list = host.new_list().unwrap();
    let mut state = Box::<crate::draw::State>::default();
    state.set_pipeline((&mut *title as *mut super::super::Pipeline).cast());
    let before = count(SITE_WINDOW_VISIBILITY);
    state.dispatch(&list, 1, 1, 1, false);
    assert_eq!(count(SITE_WINDOW_VISIBILITY), before + 1, "direct dispatch: no window visibility wait");

    // The indirect path: one dispatch record (1, 1, 1) in a title buffer, set up as
    // `copyback/readbacks/tests.rs` makes its guest buffer.
    struct ReleaseOnDrop(usize);
    impl Drop for ReleaseOnDrop {
        fn drop(&mut self) {
            crate::wcheap::released(self.0, 2);
        }
    }
    const SIZE: usize = 64 * 1024;
    let guest: &'static mut [u32] = Box::leak(vec![0u32; SIZE / 4].into_boxed_slice());
    guest[..3].copy_from_slice(&[1, 1, 1]);
    let address = guest.as_ptr() as usize;
    crate::regions::reserved(address, SIZE, 0x2000, 0x183, 0x22004, false);
    crate::wcheap::creating(0x80, 0x10, true, false);
    crate::shadow::register(1, address as u64, SIZE as u64);
    crate::wcheap::create_ended(true);
    let _release = ReleaseOnDrop(address);
    let before = count(SITE_WINDOW_VISIBILITY);
    assert!(
        state.execute_indirect(&list, (2, 12, 1), address as u64, None) == crate::draw::Prepare::Ready,
        "indirect dispatch: not executed"
    );
    assert_eq!(count(SITE_WINDOW_VISIBILITY), before + 1, "indirect dispatch: no window visibility wait");
    list.close();
    list.release();
    drop(title);
}
